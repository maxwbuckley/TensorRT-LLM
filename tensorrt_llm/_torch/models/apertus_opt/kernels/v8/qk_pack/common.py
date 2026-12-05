"""Packed BF16 Q/K norm, using the FlashInfer CUDA D128 vec8 arithmetic."""
from kbench import cuda
CUDA_SRC = r"""
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <cuda_bf16.h>
#include <limits>
#include <cmath>
#include <c10/cuda/CUDAException.h>
using B = __nv_bfloat16;
// Four warps per CTA; one warp owns one packed Q/K/V head. Preserve the
// FlashInfer CUDA RMSNormKernel<8> reduction and multiply order, with no global
// intermediate for copies or normalized Q and K.
template<bool Rope>
__global__ void packed_norm(const B* __restrict__ src, B* __restrict__ dst,
 const B* __restrict__ qw, const B* __restrict__ kw, const float2* __restrict__ table,
 const int* __restrict__ pos, int m, float eps) {
 int lane=threadIdx.x%32;
 int job=(blockIdx.x*blockDim.x+threadIdx.x)/32;
 if(job>=m*48) return;
 int token=job/48, head=job%48;
 size_t base=size_t(token)*6144+head*128;
 uint4 data{};
 if(lane<16) data=reinterpret_cast<const uint4*>(src+base)[lane];
 if(head>=40) {
   if(lane<16) reinterpret_cast<uint4*>(dst+base)[lane]=data;
   return;
 }
 B* v=reinterpret_cast<B*>(&data);
 float sum=0.f;
 #pragma unroll
 for(int i=0;i<8;i++) { float x=__bfloat162float(v[i]); sum += x*x; }
 #pragma unroll
 for(int off=16;off>0;off/=2) sum += __shfl_xor_sync(0xffffffff,sum,off);
 float r;
 float arg=sum*(1.f/128.f)+eps;
 asm volatile("rsqrt.approx.ftz.f32 %0, %1;" : "=f"(r) : "f"(arg));
 uint4 weights{};
 if(lane<16) weights=reinterpret_cast<const uint4*>(head<32?qw:kw)[lane];
 B* w=reinterpret_cast<B*>(&weights);
 #pragma unroll
 for(int i=0;i<8;i++) v[i]=__float2bfloat16_rn((__bfloat162float(v[i])*r)*__bfloat162float(w[i]));
 if constexpr(Rope) {
   // Lanes 0..7 own first 64 dimensions and 8..15 own the second half.
   // Exchange BF16-rounded norm results before rotation, matching the current
   // two-stage path, rather than keeping normalized values in FP32.
   #pragma unroll
   for(int i=0;i<8;i++) {
     float a=__bfloat162float(v[i]);
     float b=__shfl_xor_sync(0xffffffff,a,8);
     if(lane<16) {
       int d=(lane%8)*8+i;
       float2 cs=table[size_t(pos[token])*64+d];
       float s=lane<8?-cs.y:cs.y;
       v[i]=__float2bfloat16_rn(__fadd_rn(__fmul_rn(a,cs.x),__fmul_rn(b,s)));
     }
   }
 }
 if(lane<16) reinterpret_cast<uint4*>(dst+base)[lane]=data;
}
torch::Tensor packed(torch::Tensor x, torch::Tensor qw, torch::Tensor kw,
 torch::Tensor table, torch::Tensor pos, double eps, bool rope, int warps) {
 TORCH_CHECK(x.is_cuda() && x.scalar_type()==at::kBFloat16 && x.dim()==2 && x.size(1)==6144 && x.is_contiguous(),"packed BF16 [M,6144] required");
 TORCH_CHECK(qw.numel()==128 && kw.numel()==128 && qw.is_contiguous() && kw.is_contiguous(),"D128 norm weights required");
 TORCH_CHECK(qw.scalar_type()==at::kBFloat16 && kw.scalar_type()==at::kBFloat16 && qw.dim()==1 && kw.dim()==1,"BF16 vector weights required");
 TORCH_CHECK(qw.device()==x.device() && kw.device()==x.device(),"weight device mismatch");
 TORCH_CHECK(x.size(0)<=std::numeric_limits<int>::max()/48,"too many tokens");
 TORCH_CHECK(eps>0 && std::isfinite(eps),"positive finite epsilon required");
 if(rope) {
   TORCH_CHECK(table.device()==x.device() && table.scalar_type()==at::kFloat && table.is_contiguous() && table.numel()==262144*128,"FP32 coefficient table required");
   TORCH_CHECK(pos.device()==x.device() && pos.scalar_type()==at::kInt && pos.is_contiguous() && pos.numel()==x.size(0),"one int32 position per token required");
 }
 TORCH_CHECK(warps==4 || warps==8,"4 or 8 warps");
 c10::cuda::CUDAGuard guard(x.device());
 auto out=torch::empty_like(x);
 int m=x.size(0), blocks=(m*48+warps-1)/warps;
 if(m) {
  auto stream=at::cuda::getCurrentCUDAStream();
  if(rope) packed_norm<true><<<blocks,warps*32,0,stream>>>((B*)x.data_ptr(),(B*)out.data_ptr(),(B*)qw.data_ptr(),(B*)kw.data_ptr(),(float2*)table.data_ptr(),(int*)pos.data_ptr(),m,eps);
  else packed_norm<false><<<blocks,warps*32,0,stream>>>((B*)x.data_ptr(),(B*)out.data_ptr(),(B*)qw.data_ptr(),(B*)kw.data_ptr(),nullptr,nullptr,m,eps);
 }
 C10_CUDA_KERNEL_LAUNCH_CHECK();
 return out;
}
"""
CPP_SRC = "torch::Tensor packed(torch::Tensor,torch::Tensor,torch::Tensor,torch::Tensor,torch::Tensor,double,bool,int);"
ext = cuda.load("apertus_qk_pack", CUDA_SRC, CPP_SRC, ["packed"])
