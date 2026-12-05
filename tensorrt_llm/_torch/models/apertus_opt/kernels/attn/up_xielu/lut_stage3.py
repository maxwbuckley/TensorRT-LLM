# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# Vendored from ApertusBench origin/agent/codex-fusion:kbench/problems/up_xielu/lut_stage3.py (sha256 0e80137704c0).
"""Standalone three-stage exact BF16 lookup epilogue using TRT's CUTLASS 4.4.2 headers.

BF16 intermediate rounding is mandatory. The LUT is initialized by the current
PR19737 CUDA activation in worker-only prepare(), and immutable during inference.
No dispatcher registration is needed for this benchmark-only pybind adapter.
"""
from kbench import cuda
from pathlib import Path
import torch
import torch.nn.functional as F
CUDA_SRC = r"""


#include <algorithm>
#include <cstdint>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <type_traits>
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>

struct XieluParams
{
    float alphaP;
    float alphaN;
    float beta;
    float eps;
};

__device__ __forceinline__ float xielu_f32(float x, XieluParams const& p)
{
    float const betaX = __fmul_rn(p.beta, x);
    if (x > 0.0f)
    {
        return __fadd_rn(__fmul_rn(__fmul_rn(p.alphaP, x), x), betaX);
    }
    float const clamped = x > p.eps ? p.eps : x;
    return __fadd_rn(__fmul_rn(__fsub_rn(expm1f(clamped), x), p.alphaN), betaX);
}

template <typename T>
__device__ __forceinline__ T float_to_native(float x)
{
    if constexpr (std::is_same_v<T, half>)
    {
        return __float2half_rn(x);
    }
    else
    {
        return __float2bfloat16_rn(x);
    }
}

template <typename T>
__global__ void xieluKernel(
    T const* __restrict__ input, T* __restrict__ output, int64_t numel, XieluParams params, bool vectorized)
{
    constexpr int kVecSize = sizeof(uint4) / sizeof(T);
    int64_t const stride = static_cast<int64_t>(gridDim.x) * blockDim.x;
    int64_t const tid = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;

    int64_t numVecs = 0;
    if (vectorized)
    {
        numVecs = numel / kVecSize;
        for (int64_t v = tid; v < numVecs; v += stride)
        {
            uint4 const in = reinterpret_cast<uint4 const*>(input)[v];
            T const* inVals = reinterpret_cast<T const*>(&in);
            uint4 out;
            T* outVals = reinterpret_cast<T*>(&out);
#pragma unroll
            for (int i = 0; i < kVecSize; i++)
            {
                outVals[i] = float_to_native<T>(xielu_f32(static_cast<float>(inVals[i]), params));
            }
            reinterpret_cast<uint4*>(output)[v] = out;
        }
    }

    for (int64_t i = numVecs * kVecSize + tid; i < numel; i += stride)
    {
        output[i] = float_to_native<T>(xielu_f32(static_cast<float>(input[i]), params));
    }
}

template <typename T>
void invokeXielu(T const* input, T* output, int64_t numel, XieluParams params, cudaStream_t stream)
{
    if (numel == 0)
    {
        return;
    }
    constexpr int kVecSize = sizeof(uint4) / sizeof(T);
    constexpr int kThreadsPerBlock = 256;
    bool const vectorized = reinterpret_cast<uintptr_t>(input) % sizeof(uint4) == 0
        && reinterpret_cast<uintptr_t>(output) % sizeof(uint4) == 0;
    int64_t const work = vectorized ? (numel + kVecSize - 1) / kVecSize : numel;
    int device = 0, sms = 0;
    cudaGetDevice(&device);
    cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, device);
    int const maxBlocks = sms * 32;
    int const numBlocks
        = static_cast<int>(std::min<int64_t>((work + kThreadsPerBlock - 1) / kThreadsPerBlock, maxBlocks));
    xieluKernel<T><<<numBlocks, kThreadsPerBlock, 0, stream>>>(input, output, numel, params, vectorized);
}

torch::Tensor xielu(torch::Tensor input, double a_p, double a_n, double beta, double eps)
{
    TORCH_CHECK(input.is_cuda(), "xielu: input must be CUDA");
    c10::cuda::CUDAGuard const deviceGuard(input.device());
    torch::Tensor const in = input.contiguous();
    torch::Tensor output = torch::empty(in.sizes(), in.options());
    XieluParams const params{
        static_cast<float>(a_p), static_cast<float>(a_n), static_cast<float>(beta), static_cast<float>(eps)};
    auto stream = at::cuda::getCurrentCUDAStream(in.get_device());
    if (in.scalar_type() == at::ScalarType::Half)
    {
        invokeXielu<half>(reinterpret_cast<half const*>(in.data_ptr()),
            reinterpret_cast<half*>(output.data_ptr()), in.numel(), params, stream);
    }
    else if (in.scalar_type() == at::ScalarType::BFloat16)
    {
        invokeXielu<__nv_bfloat16>(reinterpret_cast<__nv_bfloat16 const*>(in.data_ptr()),
            reinterpret_cast<__nv_bfloat16*>(output.data_ptr()), in.numel(), params, stream);
    }
    else
    {
        TORCH_CHECK(false, "xielu only supports fp16/bf16.");
    }
    return output;
}


// SPDX-License-Identifier: Apache-2.0
#include "tensorrt_llm/common/config.h"
#include <cuda_runtime.h>
#include <cutlass/gemm/device/gemm.h>
#include <cutlass/epilogue/thread/linear_combination.h>
TRTLLM_NAMESPACE_BEGIN
namespace kernels {

struct LutEpilogue {
  using ElementOutput=cutlass::bfloat16_t;
  using ElementAccumulator=float;
  using ElementCompute=float;
  static int const kCount=8;
  using FragmentOutput=cutlass::Array<ElementOutput,kCount>;
  using FragmentAccumulator=cutlass::Array<float,kCount>;
  struct Params { ElementOutput const* table; };
  Params p;
  CUTLASS_HOST_DEVICE LutEpilogue(Params const &params):p(params) {}
  CUTLASS_HOST_DEVICE bool is_source_needed() const { return false; }
  CUTLASS_HOST_DEVICE void set_k_partition(int,int) {}
  CUTLASS_DEVICE FragmentOutput operator()(FragmentAccumulator const &a) const {
    FragmentOutput out;
    CUTLASS_PRAGMA_UNROLL
    for(int i=0;i<kCount;i++) {
      auto rounded=cutlass::bfloat16_t(a[i]);
      out[i]=p.table[rounded.raw()];
    }
    return out;
  }
  CUTLASS_DEVICE FragmentOutput operator()(FragmentAccumulator const &a,FragmentOutput const &) const {
    return (*this)(a);
  }
};

int invokeApertusUpXieluLut(const void* x,const void* w,const void* table,void* out,int m,cudaStream_t stream) {
    using B=cutlass::bfloat16_t;
    using Gemm=cutlass::gemm::device::Gemm<B,cutlass::layout::RowMajor,
        B,cutlass::layout::ColumnMajor,B,cutlass::layout::RowMajor,float,
        cutlass::arch::OpClassTensorOp,cutlass::arch::Sm80,
        cutlass::gemm::GemmShape<128,128,32>,cutlass::gemm::GemmShape<64,64,32>,
        cutlass::gemm::GemmShape<16,8,16>,LutEpilogue,
        cutlass::gemm::threadblock::GemmIdentityThreadblockSwizzle<>,3,8,8>;
    constexpr int n=21504,k=4096;
    typename Gemm::Arguments args({m,n,k},{static_cast<const B*>(x),k},
        {static_cast<const B*>(w),k},{static_cast<B*>(out),n},{static_cast<B*>(out),n},
        {static_cast<const B*>(table)});
    Gemm op;
    auto status=op.can_implement(args);
    if(status!=cutlass::Status::kSuccess) return static_cast<int>(status);
    return static_cast<int>(op(args,nullptr,stream));
}
} // namespace kernels
TRTLLM_NAMESPACE_END
// SPDX-License-Identifier: Apache-2.0
#include "tensorrt_llm/common/config.h"
#include "tensorrt_llm/thop/thUtils.h"
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAException.h>
#include <torch/extension.h>
TRTLLM_NAMESPACE_BEGIN
namespace kernels {
int invokeApertusUpXieluLut(const void*,const void*,const void*,void*,int,cudaStream_t);
}
namespace torch_ext {
torch::Tensor apertusUpXieluLut(torch::Tensor x,torch::Tensor w,torch::Tensor table) {
    CHECK_INPUT(x,torch::kBFloat16);
    CHECK_INPUT(w,torch::kBFloat16);
    CHECK_INPUT(table,torch::kBFloat16);
    TORCH_CHECK(x.dim()==2 && x.size(1)==4096 && x.size(0)>=256 && x.size(0)<=8192,
                "expected BF16 [M,4096], 256<=M<=8192");
    TORCH_CHECK(w.dim()==2 && w.size(0)==21504 && w.size(1)==4096,"expected [21504,4096] weights");
    TORCH_CHECK(table.dim()==1 && table.numel()==65536,"expected 65536-entry BF16 table");
    TORCH_CHECK(x.device()==w.device() && x.device()==table.device(),"device mismatch");
    c10::cuda::CUDAGuard guard(x.device());
    auto out=torch::empty({x.size(0),21504},x.options());
    int status=kernels::invokeApertusUpXieluLut(x.data_ptr(),w.data_ptr(),table.data_ptr(),out.data_ptr(),
        static_cast<int>(x.size(0)),at::cuda::getCurrentCUDAStream());
    TORCH_CHECK(status==0,"CUTLASS Apertus LUT GEMM failed, status=",status);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return out;
}
} // namespace torch_ext
TRTLLM_NAMESPACE_END

torch::Tensor patch_adapter(torch::Tensor x,torch::Tensor w,torch::Tensor lut) {
    return tensorrt_llm::torch_ext::apertusUpXieluLut(x,w,lut);
}

// CUTLASS version 659bd860929a2f17dabcae5a945a6a613282973d4dc80f153ca66a0682767497

"""
CPP_SRC="torch::Tensor xielu(torch::Tensor,double,double,double,double); torch::Tensor patch_adapter(torch::Tensor,torch::Tensor,torch::Tensor);"
from tensorrt_llm._torch.models.apertus_opt import paths as _apertus_paths  # vendored: path constants
ROOT=_apertus_paths.trt_cpp_dir().parent
headers=_apertus_paths.trt_cutlass_include()
ext=cuda.load("apertus_lut_stage3",CUDA_SRC,CPP_SRC,["xielu","patch_adapter"],
              extra_cuda_cflags=[f"-I{ROOT}/cpp",f"-I{ROOT}/cpp/include",f"-I{headers}","-DENABLE_BF16=1"])


def prepare(state):
    if "activation_lut" not in state:
        bits=torch.arange(65536,device="cuda",dtype=torch.int32).to(torch.int16)
        table=ext.xielu(bits.view(torch.bfloat16),state["a_p"],state["a_n"],state["beta"],state["eps"])
        state["activation_lut"]=(table,)


def kernel_fn(i):
    x,w=i["x"],i["w"]
    if x.shape[0]<256 or x.shape[0]>8192 or w.shape!=(21504,4096):
        return ext.xielu(F.linear(x,w),i["a_p"],i["a_n"],i["beta"],i["eps"])
    return ext.patch_adapter(x,w,i["activation_lut"][0])
