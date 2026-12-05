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
# Vendored from ApertusBench origin/agent/codex-fusion:kbench/problems/qk_pack/packed_best.py (sha256 7369afe93f95).
"""Standalone winning BF16 packed norm; suitable for kbench promotion.

Generated from common_cute_math.py without changing CUDA or launch geometry.
The full integration patch is separately checked against the same primitive.
"""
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
// CPU-compiled FlashInfer CuTe PTX: eight sequential BF16-input FP32 FMAs,
// then half-warp XOR butterflies 1,2,4,8, then FMA(sum,1/128,eps).
// Two heads per warp; uint4 loads/stores, with no global intermediate.
template<bool Rope>
__global__ void packed_norm(const B* __restrict__ src, B* __restrict__ dst,
 const B* __restrict__ qw, const B* __restrict__ kw, const float2* __restrict__ table,
 const int* __restrict__ pos, int m, float eps) {
 int lane=threadIdx.x%16;
 int job=(blockIdx.x*blockDim.x+threadIdx.x)/16;
 if(job>=m*48) return;
 int token=job/48, head=job%48;
 size_t base=size_t(token)*6144+head*128;
 uint4 data{};
 data=reinterpret_cast<const uint4*>(src+base)[lane];
 if(head>=40) {
   reinterpret_cast<uint4*>(dst+base)[lane]=data;
   return;
 }
 B* v=reinterpret_cast<B*>(&data);
 float sum=0.f;
 #pragma unroll
 for(int i=0;i<8;i++) { float x=__bfloat162float(v[i]); sum = __fmaf_rn(x,x,sum); }
 #pragma unroll
 for(int off=1;off<16;off*=2) sum += __shfl_xor_sync(0xffffffff,sum,off);
 float r;
 float arg=__fmaf_rn(sum,1.f/128.f,eps);
 asm volatile("rsqrt.approx.ftz.f32 %0, %1;" : "=f"(r) : "f"(arg));
 uint4 weights{};
 weights=reinterpret_cast<const uint4*>(head<32?qw:kw)[lane];
 B* w=reinterpret_cast<B*>(&weights);
 #pragma unroll
 for(int i=0;i<8;i++) v[i]=__float2bfloat16_rn((__bfloat162float(v[i])*r)*__fadd_rn(__bfloat162float(w[i]),0.f));
 if constexpr(Rope) {
   // Each half warp owns a head: lanes 0..7 are first-half dimensions.
   // Exchange BF16-rounded norm results before rotation, matching the current
   // two-stage path, rather than keeping normalized values in FP32.
   #pragma unroll
   for(int i=0;i<8;i++) {
     float a=__bfloat162float(v[i]);
     float b=__shfl_xor_sync(0xffffffff,a,8);
     {
       int d=(lane%8)*8+i;
       float2 cs=table[size_t(pos[token])*64+d];
       float s=lane<8?-cs.y:cs.y;
       v[i]=__float2bfloat16_rn(cs.x*a + s*b);
     }
   }
 }
 reinterpret_cast<uint4*>(dst+base)[lane]=data;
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
 int m=x.size(0), blocks=(m*48+warps*2-1)/(warps*2);
 if(m) {
  auto stream=at::cuda::getCurrentCUDAStream();
  if(rope) packed_norm<true><<<blocks,warps*32,0,stream>>>((B*)x.data_ptr(),(B*)out.data_ptr(),(B*)qw.data_ptr(),(B*)kw.data_ptr(),(float2*)table.data_ptr(),(int*)pos.data_ptr(),m,eps);
  else packed_norm<false><<<blocks,warps*32,0,stream>>>((B*)x.data_ptr(),(B*)out.data_ptr(),(B*)qw.data_ptr(),(B*)kw.data_ptr(),nullptr,nullptr,m,eps);
 }
 C10_CUDA_KERNEL_LAUNCH_CHECK();
 return out;
}

"""
CPP_SRC = 'torch::Tensor packed(torch::Tensor,torch::Tensor,torch::Tensor,torch::Tensor,torch::Tensor,double,bool,int);'
ext=cuda.load("apertus_qk_cute_math",CUDA_SRC,CPP_SRC,["packed"])


def kernel_fn(i):
    return ext.packed(i["qkv"],i["qw"],i["kw"],i["qw"],i["qw"],i["eps"],False,4)
