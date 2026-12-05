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
# Vendored from ApertusBench origin/agent/claude-attn:kbench/problems/gemm_decode_big/sweep_winners_helper4.py (sha256 4965953fae66).
"""Frozen search selection; requires independent full decision before adoption.

Helper ABI: _plans[(M,N,K)]=[id,split], _ext.execute(x,w,y,scratch,id,split).
Scratch is persistent and private to this runtime; fp32 split-K partials only.
"""
import importlib.util
from pathlib import Path
import torch
from kbench import cuda
CUDA_SRC = '#include <cuda_bf16.h>\n#include <type_traits>\n#include <torch/extension.h>\n#include <ATen/cuda/CUDAContext.h>\n#include <c10/cuda/CUDAGuard.h>\n#include <c10/cuda/CUDAException.h>\nnamespace variant_0 {\nconstexpr int V=8, WARPS=16, ROWS=2, MB=1, SPLIT=1;\nusing O=std::conditional_t<SPLIT==1,__nv_bfloat16,float>;\n\nstruct alignas(V*2) Pack { __nv_bfloat16 v[V]; };\nextern "C" __global__ __launch_bounds__(WARPS*32) void sweep_kernel_0(__nv_bfloat16 const* __restrict__ x,\n    __nv_bfloat16 const* __restrict__ w,O* __restrict__ y,int M,int N,int K) {\n  int lane=threadIdx.x%32,warp=threadIdx.x/32;\n  int row=(blockIdx.x*WARPS+warp)*ROWS, base=blockIdx.y*MB;\n  int chunk=((K+32*V-1)/(32*V)+SPLIT-1)/SPLIT*(32*V);\n  int end=min(K,(int(blockIdx.z)+1)*chunk);\n  float sums[MB][ROWS]={};\n  for(int k=blockIdx.z*chunk+lane*V;k<end;k+=32*V) {\n    Pack a[MB],b[ROWS];\n    if(k+V<=end && K%V==0) {\n      #pragma unroll\n      for(int m=0;m<MB;++m) if(base+m<M)\n        a[m]=*reinterpret_cast<Pack const*>(x+(base+m)*K+k);\n      #pragma unroll\n      for(int r=0;r<ROWS;++r) if(row+r<N)\n        b[r]=*reinterpret_cast<Pack const*>(w+(row+r)*K+k);\n    } else {\n      #pragma unroll\n      for(int v=0;v<V;++v) {\n        #pragma unroll\n        for(int m=0;m<MB;++m)\n          a[m].v[v]=base+m<M && k+v<end ? x[(base+m)*K+k+v] : __float2bfloat16(0.f);\n        #pragma unroll\n        for(int r=0;r<ROWS;++r)\n          b[r].v[v]=row+r<N && k+v<end ? w[(row+r)*K+k+v] : __float2bfloat16(0.f);\n      }\n    }\n    #pragma unroll\n    for(int v=0;v<V;++v) {\n      #pragma unroll\n      for(int m=0;m<MB;++m) if(base+m<M) {\n        float av=__bfloat162float(a[m].v[v]);\n        #pragma unroll\n        for(int r=0;r<ROWS;++r) if(base+m<M && row+r<N)\n          sums[m][r]=fmaf(av,__bfloat162float(b[r].v[v]),sums[m][r]);\n      }\n    }\n  }\n  #pragma unroll\n  for(int m=0;m<MB;++m) {\n    #pragma unroll\n    for(int r=0;r<ROWS;++r) {\n      #pragma unroll\n      for(int d=16;d;d/=2) sums[m][r]+=__shfl_down_sync(0xffffffff,sums[m][r],d);\n      if(lane==0 && base+m<M && row+r<N)\n        y[(int64_t(blockIdx.z)*M+base+m)*N+row+r]=O(sums[m][r]);\n    }\n  }\n}\nextern "C" __global__ void sweep_reduce_0(float const* partial,__nv_bfloat16* y,int size) {\n  int i=blockIdx.x*blockDim.x+threadIdx.x;\n  if(i<size) {\n    float sum=0.f;\n    #pragma unroll\n    for(int s=0;s<SPLIT;++s) sum+=partial[int64_t(s)*size+i];\n    y[i]=__float2bfloat16_rn(sum);\n  }\n}\n\nvoid run(torch::Tensor x,torch::Tensor w,torch::Tensor y,torch::Tensor workspace) {\n  c10::cuda::CUDAGuard guard(x.device());\n  int m=x.size(0),n=w.size(0),k=x.size(1);\n\n  auto tmp = SPLIT==1 ? y : workspace;\n  auto stream=at::cuda::getCurrentCUDAStream(x.get_device());\n  sweep_kernel_0<<<dim3((n+WARPS*ROWS-1)/(WARPS*ROWS),(m+MB-1)/MB,SPLIT),WARPS*32,0,stream>>>(\n    (__nv_bfloat16 const*)x.data_ptr(),(__nv_bfloat16 const*)w.data_ptr(),(O*)tmp.data_ptr(),m,n,k);\n  if constexpr(SPLIT>1)\n    sweep_reduce_0<<<(m*n+255)/256,256,0,stream>>>((float*)tmp.data_ptr(),(__nv_bfloat16*)y.data_ptr(),m*n);\n  C10_CUDA_KERNEL_LAUNCH_CHECK();\n  return;\n}\n}\nvoid execute(torch::Tensor x,torch::Tensor w,torch::Tensor y,torch::Tensor workspace,int id,int split) {\n  switch(id) {\ncase 0: variant_0::run(x,w,y,workspace); break;\n  default: TORCH_CHECK(false,"unknown sweep plan");\n  }\n}\n'
_ext = cuda.load('sweep_decode_table', CUDA_SRC, 'void execute(torch::Tensor x,torch::Tensor w,torch::Tensor y,torch::Tensor workspace,int id,int split);', ['execute'], extra_cuda_cflags=['--expt-relaxed-constexpr'])
_plans = {(2, 4096, 4096): [0, 1], (2, 4096, 21504): [0, 1]}
_WORKSPACE_BYTES = 1
_workspace = None
_incumbent = None

def prepare(state):
    global _workspace
    _workspace = torch.empty(_WORKSPACE_BYTES, device='cuda', dtype=torch.uint8)

def kernel_fn(inputs):
    x, w = (inputs['x'], inputs['w'])
    key = (x.shape[0], w.shape[0], x.shape[1])
    plan = _plans.get(key)
    if plan is None:
        raise KeyError(key)
    y = torch.empty((key[0], key[1]), device=x.device, dtype=x.dtype)
    _ext.execute(x, w, y, _workspace, *plan)
    return y
