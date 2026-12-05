"""Vendored PR19737 xIELU plus CUTLASS 2.x SM80 BF16 GEMM epilogue experiment."""
from kbench import cuda
from pathlib import Path
import importlib.util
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

#include <cutlass/gemm/device/gemm.h>
#include <cutlass/epilogue/thread/linear_combination.h>
// Deliberately round the GEMM accumulator to bf16 BEFORE xIELU. Keeping the
// accumulator in fp32 through activation changes the current path's contract.
struct XieluEpilogue {
  using ElementOutput = cutlass::bfloat16_t;
  using ElementAccumulator = float;
  using ElementCompute = float;
  static int const kCount = 8;
  using FragmentOutput = cutlass::Array<ElementOutput, kCount>;
  using FragmentAccumulator = cutlass::Array<float, kCount>;
  struct Params { float ap, an, beta, eps; };
  Params p;
  CUTLASS_HOST_DEVICE XieluEpilogue(Params const &params): p(params) {}
  CUTLASS_HOST_DEVICE bool is_source_needed() const { return false; }
  CUTLASS_HOST_DEVICE void set_k_partition(int, int) {}
  CUTLASS_DEVICE FragmentOutput operator()(FragmentAccumulator const &a) const {
    FragmentOutput out;
    XieluParams xp{p.ap,p.an,p.beta,p.eps};
    CUTLASS_PRAGMA_UNROLL
    for(int i=0;i<kCount;i++) {
      float rounded = float(cutlass::bfloat16_t(a[i]));
      out[i] = cutlass::bfloat16_t(xielu_f32(rounded,xp));
    }
    return out;
  }
  CUTLASS_DEVICE FragmentOutput operator()(FragmentAccumulator const &a, FragmentOutput const &) const {
    return (*this)(a);
  }
};
template<bool Fuse>
torch::Tensor cutlass_up(torch::Tensor x, torch::Tensor w, double ap, double an, double beta, double eps) {
  c10::cuda::CUDAGuard guard(x.device());
  using B = cutlass::bfloat16_t;
  using Epi = typename std::conditional<Fuse,XieluEpilogue,
    cutlass::epilogue::thread::LinearCombination<B,8,float,float>>::type;
  using Gemm = cutlass::gemm::device::Gemm<B,cutlass::layout::RowMajor,
    B,cutlass::layout::ColumnMajor,B,cutlass::layout::RowMajor,float,
    cutlass::arch::OpClassTensorOp,cutlass::arch::Sm80,
    cutlass::gemm::GemmShape<64,256,32>,cutlass::gemm::GemmShape<64,64,32>,
    cutlass::gemm::GemmShape<16,8,16>,Epi,
    cutlass::gemm::threadblock::GemmIdentityThreadblockSwizzle<>,4,8,8>;
  int m=x.size(0), k=x.size(1), n=w.size(0);
  auto out=torch::empty({m,n},x.options());
  typename Epi::Params ep;
  if constexpr(Fuse) ep={float(ap),float(an),float(beta),float(eps)};
  else ep=typename Epi::Params(1.0f,0.0f);
  typename Gemm::Arguments args({m,n,k}, {(B*)x.data_ptr(),k}, {(B*)w.data_ptr(),k},
    {(B*)out.data_ptr(),n}, {(B*)out.data_ptr(),n},ep);
  Gemm op;
  TORCH_CHECK(op.can_implement(args)==cutlass::Status::kSuccess,"CUTLASS can_implement");
  auto stream=at::cuda::getCurrentCUDAStream();
  TORCH_CHECK(op(args,nullptr,stream)==cutlass::Status::kSuccess,"CUTLASS launch");
  if constexpr(Fuse) return out;
  else return xielu(out,ap,an,beta,eps);
}
torch::Tensor fused_up(torch::Tensor x,torch::Tensor w,double a,double b,double c,double d) {
 return cutlass_up<true>(x,w,a,b,c,d);
}
torch::Tensor unfused_up(torch::Tensor x,torch::Tensor w,double a,double b,double c,double d) {
 return cutlass_up<false>(x,w,a,b,c,d);
}

"""
CPP_SRC = "torch::Tensor xielu(torch::Tensor input, double a_p, double a_n, double beta, double eps); torch::Tensor fused_up(torch::Tensor,torch::Tensor,double,double,double,double); torch::Tensor unfused_up(torch::Tensor,torch::Tensor,double,double,double,double);"
# The owner's TRT checkout has no cutlass submodule; use the installed flashinfer
# CUTLASS headers, still compiled for SM120 with FP32 accumulators and BF16 I/O.
headers = Path(importlib.util.find_spec("flashinfer").origin).parent / "data/cutlass/include"
ext = cuda.load("up_xielu", CUDA_SRC, CPP_SRC, ["xielu","fused_up","unfused_up"],
                extra_cuda_cflags=[f"-I{headers}"])
