"""Baseline: TRT-LLM's copyBatchBlockOffsetsToDeviceKernel (batch_manager/kvCacheManagerV2Utils.cu), verbatim, with
its host launcher (grid (pools, seqs), 128 threads, all max_blocks_per_seq columns, every input in pinned host memory)."""
from kbench import cuda

CUDA_SRC = r"""
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cassert>
using SizeType32 = int32_t;
constexpr int32_t BAD_PAGE_INDEX = -1;
constexpr uint32_t copyBlockCtaSize = 128;
constexpr uint32_t copyBlocknbBufs = 2;
using PackedInt = union { int4 packed; int32_t unpacked[4]; };
template <typename T> __host__ __device__ T divUp(T a, T b) { return (a + b - 1) / b; }

__global__ void copyBatchBlockOffsetsToDeviceKernel(SizeType32 const* __restrict__ srcPtr,
    SizeType32* __restrict__ dstPtr, SizeType32 const srcMaxNumSequences, SizeType32 const dstMaxNumSequences,
    SizeType32 numBlocksPerSeq, SizeType32 const* __restrict__ copyIndex, SizeType32 const* __restrict__ indexScales,
    SizeType32 const* __restrict__ kvOffset)
{
    constexpr uint32_t kvFactor = 2;
    constexpr auto elemPerAccess = sizeof(PackedInt) / sizeof(SizeType32);
    __shared__ PackedInt data[copyBlocknbBufs][copyBlockCtaSize];
    auto const iterPerSeq = divUp<size_t>(numBlocksPerSeq * sizeof(SizeType32), sizeof(PackedInt) * copyBlockCtaSize);
    auto const tid = threadIdx.x;
    auto const poolIdx = blockIdx.x;
    auto const seqIdx = blockIdx.y;
    auto const seqDimStride = kvFactor * numBlocksPerSeq;
    uint32_t const srcIdxBeg = tid * elemPerAccess + (poolIdx * srcMaxNumSequences + copyIndex[seqIdx]) * seqDimStride;
    uint32_t const dstIdxKBeg = tid * elemPerAccess + (poolIdx * dstMaxNumSequences + seqIdx) * seqDimStride;
    uint32_t const dstIdxVBeg = dstIdxKBeg + numBlocksPerSeq;
    uint32_t const srcIdxEnd = (poolIdx * srcMaxNumSequences + copyIndex[seqIdx]) * seqDimStride + numBlocksPerSeq;
    for (uint32_t i = 0; i < iterPerSeq + copyBlocknbBufs; i++)
    {
        uint32_t const idxBuf = i % copyBlocknbBufs;
        if (i >= copyBlocknbBufs)
        {
            uint32_t const stIter = i - copyBlocknbBufs;
            auto const offset = copyBlockCtaSize * stIter * elemPerAccess;
            SizeType32 const srcIdx = srcIdxBeg + offset;
            SizeType32 const dstIdxK = dstIdxKBeg + offset;
            SizeType32 const dstIdxV = dstIdxVBeg + offset;
            PackedInt const& src = data[idxBuf][tid];
            PackedInt& dstK = *reinterpret_cast<PackedInt*>(dstPtr + dstIdxK);
            PackedInt& dstV = *reinterpret_cast<PackedInt*>(dstPtr + dstIdxV);
            asm volatile("cp.async.wait_group %0;\n" ::"n"(copyBlocknbBufs - 1) : "memory");
            if (srcIdx < srcIdxEnd)
            {
#pragma unroll
                for (uint32_t j = 0; j < elemPerAccess; j++)
                {
                    auto const val = src.unpacked[j];
                    dstK.unpacked[j] = (val == BAD_PAGE_INDEX) ? 0 : (indexScales[poolIdx] * val);
                    dstV.unpacked[j] = (val == BAD_PAGE_INDEX) ? 0 : (indexScales[poolIdx] * val + kvOffset[poolIdx]);
                }
            }
        }
        uint32_t const ldIter = i;
        PackedInt* const dst = &data[idxBuf][tid];
        uint32_t const srcIdx = srcIdxBeg + copyBlockCtaSize * ldIter * elemPerAccess;
        PackedInt const* const src = reinterpret_cast<PackedInt const*>(srcPtr + srcIdx);
        if (srcIdx < srcIdxEnd)
        {
            uint32_t const size = sizeof(PackedInt);
            asm volatile("cp.async.cg.shared.global [%0], [%1], %2, %3;\n" ::"l"(__cvta_generic_to_shared(dst)),
                         "l"(src), "n"(size), "r"(size) : "memory");
        }
        asm volatile("cp.async.commit_group;\n" : : : "memory");
    }
}

torch::Tensor run(torch::Tensor src, torch::Tensor dst, torch::Tensor copy_idx, torch::Tensor scales, torch::Tensor kv_off)
{
    int numPools = src.size(0), srcMax = src.size(1), dstMax = dst.size(1), nb = src.size(3), ns = copy_idx.size(0);
    if (ns == 0) return dst;
    dim3 grid(numPools, ns, 1);
    copyBatchBlockOffsetsToDeviceKernel<<<grid, copyBlockCtaSize, 0, at::cuda::getCurrentCUDAStream()>>>(
        (int const*) src.data_ptr(), (int*) dst.data_ptr(), srcMax, dstMax, nb, (int const*) copy_idx.data_ptr(),
        (int const*) scales.data_ptr(), (int const*) kv_off.data_ptr());
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return dst;
}
"""
CPP_SRC = "torch::Tensor run(torch::Tensor src, torch::Tensor dst, torch::Tensor copy_idx, torch::Tensor scales, torch::Tensor kv_off);"
_ext = cuda.load("blkoff_prod", CUDA_SRC, CPP_SRC, ["run"])


def kernel_fn(i):
    return _ext.run(i["host"]["src"], i["dst"], i["host"]["copy_idx"], i["host"]["scale"], i["host"]["kv_off"])
