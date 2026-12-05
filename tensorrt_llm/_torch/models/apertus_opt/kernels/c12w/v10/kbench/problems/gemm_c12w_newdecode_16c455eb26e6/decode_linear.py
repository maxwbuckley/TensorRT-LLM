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
# Vendored from ApertusBench origin/agent/codex-fusion@2109d09010:agents/task11/vendor/kbench/problems/gemm_c12w_newdecode_16c455eb26e6/decode_linear.py
"""Exact GPU reconstruction of register-layout c12w, then native F.linear.

No floating-point work occurs in the decoder. Sparse groups replace all four
original bf16 pairs. The shared validation workspace is overwritten each call.
"""
import torch
import torch.nn.functional as F
try:
    from kbench import cuda
except ModuleNotFoundError as error:
    if error.name!='kbench':raise
    from runtime import cuda

CUDA_SRC=r'''
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAException.h>
#include <stdint.h>
__device__ __forceinline__ void store_pair(uint16_t* out,uint32_t value,int r,int c,int N,int K){
  if(r<N){if(c+1<K && K%2==0)*reinterpret_cast<uint32_t*>(out+int64_t(r)*K+c)=value;
    else{if(c<K)out[int64_t(r)*K+c]=uint16_t(value);if(c+1<K)out[int64_t(r)*K+c+1]=uint16_t(value>>16);}}}
__global__ void decode(uint32_t const* words,uint32_t const* header,uint4 const* payload,uint32_t const* bias,
    uint16_t* out,int N,int K){
  int i=blockIdx.x*blockDim.x+threadIdx.x,kt=((K+31)/32)*2,nt=(N+15)/16;
  if(i>=nt*kt*32)return;
  int lane=i%32,tile=i/32,r=(tile/kt)*16+lane/4,c=(tile%kt)*16+2*(lane%4);
  auto h=header+(tile/2)*4+(tile%2)*2;uint32_t mask=h[0],a[4];
  if(mask&(1u<<lane)){uint4 raw=payload[h[1]+__popc(mask&((1u<<lane)-1))];a[0]=raw.x;a[1]=raw.y;a[2]=raw.z;a[3]=raw.w;}
  else{auto w=words+int64_t(tile)*96+lane;uint32_t w0=w[0],w1=w[32],w2=w[64];
    a[0]=(w0&0x87ff87ffu)+bias[r];a[1]=(w1&0x87ff87ffu)+bias[r+8];a[2]=(w2&0x87ff87ffu)+bias[r];
    a[3]=(((w0>>11)&0x000f000fu)|((w1>>7)&0x00f000f0u)|((w2>>3)&0x07000700u)|((w2<<1)&0x80008000u))+bias[r+8];}
  store_pair(out,a[0],r,c,N,K);store_pair(out,a[1],r+8,c,N,K);
  store_pair(out,a[2],r,c+8,N,K);store_pair(out,a[3],r+8,c+8,N,K);
}
void unpack_into(torch::Tensor words,torch::Tensor header,torch::Tensor payload,torch::Tensor bias,torch::Tensor out,int64_t n,int64_t k){
  c10::cuda::CUDAGuard guard(words.device());auto stream=at::cuda::getCurrentCUDAStream(words.get_device());
  int64_t size=((n+15)/16)*((k+31)/32*2)*32;
  decode<<<(size+255)/256,256,0,stream>>>((uint32_t*)words.data_ptr(),(uint32_t*)header.data_ptr(),
    (uint4*)payload.data_ptr(),(uint32_t*)bias.data_ptr(),(uint16_t*)out.data_ptr(),n,k);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}
'''
_ext=cuda.load('c12w_mma_decode',CUDA_SRC,
    'void unpack_into(torch::Tensor words,torch::Tensor header,torch::Tensor payload,torch::Tensor bias,torch::Tensor out,int64_t n,int64_t k);',['unpack_into'])
_scratch=None


def prepare(state):
    global _scratch
    if 'c12w_decode_scratch' not in state:
        state['c12w_decode_scratch']=torch.empty(max(w.numel() for w in state['weights'].values()),device='cuda',dtype=torch.bfloat16)
    _scratch=state['c12w_decode_scratch']


def unpack(inputs):
    n,k=inputs['n'],inputs['k']
    out=_scratch[:n*k].view(n,k) if _scratch is not None else torch.empty((n,k),device=inputs['words'].device,dtype=torch.bfloat16)
    _ext.unpack_into(inputs['words'],inputs['header'],inputs['payload'],inputs['bias'],out,n,k)
    return out


def kernel_fn(inputs):
    w=unpack(inputs)
    previous=(torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction,
              torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction_split_k)
    tf32=torch.backends.cuda.matmul.allow_tf32
    try:
        torch.backends.cuda.matmul.allow_tf32=False
        torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction=(False,True)
        return F.linear(inputs['x'],w)
    finally:
        torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction=previous
        torch.backends.cuda.matmul.allow_tf32=tf32
