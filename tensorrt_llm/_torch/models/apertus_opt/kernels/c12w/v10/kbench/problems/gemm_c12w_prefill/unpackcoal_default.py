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
# Vendored from ApertusBench origin/agent/codex-fusion@2109d09010:agents/task11/vendor/kbench/problems/gemm_c12w_prefill/unpackcoal_default.py
import torch
from kbench import cuda
CUDA_SRC='\n#include <torch/extension.h>\n#include <ATen/cuda/CUDAContext.h>\n#include <c10/cuda/CUDAGuard.h>\n#include <c10/cuda/CUDAException.h>\n#include <stdint.h>\n__device__ __forceinline__ void store_pair(uint16_t* out,uint32_t value,int r,int c,int N,int K){\n  if(r<N){if(c+1<K && K%2==0)*reinterpret_cast<uint32_t*>(out+int64_t(r)*K+c)=value;\n    else{if(c<K)out[int64_t(r)*K+c]=uint16_t(value);if(c+1<K)out[int64_t(r)*K+c+1]=uint16_t(value>>16);}}}\n__global__ void __launch_bounds__(UNPACK_THREADS_,1) decode(uint32_t const* words,uint32_t const* header,uint4 const* payload,uint32_t const* bias,\n    uint16_t* out,int N,int K){\n  int kt=((K+31)/32)*2,nt=(N+15)/16;\n  for(int i=blockIdx.x*blockDim.x+threadIdx.x;i<nt*kt*32;i+=gridDim.x*blockDim.x){\n  int lane=i%32,tile=i/32,r=(tile/kt)*16+lane/4,c=(tile%kt)*16+2*(lane%4);\n  auto h=header+(tile/2)*4+(tile%2)*2;uint32_t mask=h[0],a[4];\n  if(mask&(1u<<lane)){uint4 raw=payload[h[1]+__popc(mask&((1u<<lane)-1))];a[0]=raw.x;a[1]=raw.y;a[2]=raw.z;a[3]=raw.w;}\n  else{auto w=words+int64_t(tile)*96+lane;uint32_t w0=w[0],w1=w[32],w2=w[64];\n    a[0]=(w0&0x87ff87ffu)+bias[r];a[1]=(w1&0x87ff87ffu)+bias[r+8];a[2]=(w2&0x87ff87ffu)+bias[r];\n    a[3]=(((w0>>11)&0x000f000fu)|((w1>>7)&0x00f000f0u)|((w2>>3)&0x07000700u)|((w2<<1)&0x80008000u))+bias[r+8];}\n  // Same16x16 fragment, four full32B row sectors per warp/store.\n  // Uniform warp iteration count (padded nt*kt*32), so all32 shuffle lanes\n  // participate, including ragged N/K proofs. No floating-point conversion.\n#pragma unroll\n  for(int pass=0;pass<4;++pass){\n   int src=(((pass&1)*4+lane/8)*4)+(lane%4);\n   uint32_t lo=__shfl_sync(0xffffffffu,a[pass>=2?1:0],src);\n   uint32_t hi=__shfl_sync(0xffffffffu,a[pass>=2?3:2],src);\n   uint32_t value=(lane&4)?hi:lo;\n   store_pair(out,value,(tile/kt)*16+pass*4+lane/8,(tile%kt)*16+2*(lane%8),N,K);\n  }\n  }\n}\nvoid unpack_into(torch::Tensor words,torch::Tensor header,torch::Tensor payload,torch::Tensor bias,torch::Tensor out,int64_t n,int64_t k,int64_t grid){\n  c10::cuda::CUDAGuard guard(words.device());auto stream=at::cuda::getCurrentCUDAStream(words.get_device());\n  int64_t size=((n+15)/16)*((k+31)/32*2)*32;\n  decode<<<grid,UNPACK_THREADS_,0,stream>>>((uint32_t*)words.data_ptr(),(uint32_t*)header.data_ptr(),\n    (uint4*)payload.data_ptr(),(uint32_t*)bias.data_ptr(),(uint16_t*)out.data_ptr(),n,k);\n  C10_CUDA_KERNEL_LAUNCH_CHECK();\n}\n'
CONFIG={"UNPACK_THREADS":128}
_ext=cuda.load('c12w_unpacklook',CUDA_SRC,'void unpack_into(torch::Tensor words,torch::Tensor header,torch::Tensor payload,torch::Tensor bias,torch::Tensor out,int64_t n,int64_t k,int64_t grid);',['unpack_into'],extra_cuda_cflags=[f'-D{k}_={v}' for k,v in CONFIG.items()])
def unpack_into(inputs,out,grid):
 _ext.unpack_into(inputs['words'],inputs['header'],inputs['payload'],inputs['bias'],out,inputs['n'],inputs['k'],grid)
 return out
def kernel_fn(inputs):
 # Utility-only module: script jobs validate reconstructed weight bits.
 out=torch.empty((inputs['n'],inputs['k']),device=inputs['words'].device,dtype=torch.bfloat16)
 return unpack_into(inputs,out,170)
