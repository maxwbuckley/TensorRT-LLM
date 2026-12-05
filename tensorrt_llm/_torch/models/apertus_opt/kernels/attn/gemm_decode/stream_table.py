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
# Vendored from ApertusBench origin/agent/claude-attn:kbench/problems/gemm_decode_big/stream_table.py (sha256 741f6c68d7a5).
"""Frozen handwritten bf16 WMMA tactics from the first streaming screen.

Four warps reuse weights across 16/32 rows; split-K intermediates are fp32.
"""
import json
from pathlib import Path
from statistics import median

import torch
import torch.nn.functional as F


def _linear(x, w):
    # Capture the fp32 reduction contract, then restore the worker's setting.
    previous = (torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction,
                torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction_split_k)
    try:
        torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = (False, True)
        return F.linear(x, w)
    finally:
        torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = previous


def _reference_terms(x, w):
    previous = torch.backends.cuda.matmul.allow_tf32
    try:
        torch.backends.cuda.matmul.allow_tf32 = False
        xf, wf = x.float(), w.float()
        return xf @ wf.T, xf.abs() @ wf.abs().T
    finally:
        torch.backends.cuda.matmul.allow_tf32 = previous
from kbench.cuda import load

TILES = [(16,64,128,3), (16,128,64,3), (16,128,128,2), (16,256,64,2),
         (32,64,128,3), (32,128,64,3), (32,128,64,4), (32,256,64,2),
         (16,64,64,3), (16,64,64,4), (16,64,64,5),
         (32,64,64,3), (32,64,64,4)]
CPP = r"""
#include <torch/extension.h>
void execute(torch::Tensor x, torch::Tensor w, torch::Tensor y, torch::Tensor workspace, int id, int split);
"""
CUDA = r"""
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cuda_bf16.h>
#include <mma.h>
namespace {
namespace wm = nvcuda::wmma;
__device__ inline void copy16(void* dst, const void* src, bool valid) {
  unsigned address = __cvta_generic_to_shared(dst);
  int bytes = valid ? 16 : 0;
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;" :: "r"(address), "l"(src), "r"(bytes));
}
template<int TM,int TN,int TK,int S>
__global__ void matmul(const __nv_bfloat16* x, const __nv_bfloat16* w,
                       __nv_bfloat16* y, float* partial, int m, int n, int k, int split) {
  extern __shared__ __align__(128) unsigned char shared[];
  auto sx = reinterpret_cast<__nv_bfloat16*>(shared);
  int tid=threadIdx.x, warp=tid/32;
  int bm=blockIdx.y*TM, bn=blockIdx.x*TN;
  int chunk0=(k/TK)*blockIdx.z/split, chunk1=(k/TK)*(blockIdx.z+1)/split;
  auto prefetch = [&](int c) {
    int slot=(c-chunk0)%S;
    auto ax=sx+slot*(TM+TN)*TK;
    auto bw=ax+TM*TK;
    for(int i=tid*8; i<TM*TK; i+=128*8) {
      int row=i/TK, col=i%TK;
      bool valid=bm+row<m && c<chunk1;
      copy16(ax+i, x+(valid ? (bm+row)*k+c*TK+col : 0), valid);
    }
    for(int i=tid*8; i<TN*TK; i+=128*8) {
      int row=i/TK, col=i%TK;
      bool valid=bn+row<n && c<chunk1;
      copy16(bw+i, w+(valid ? (bn+row)*k+c*TK+col : 0), valid);
    }
    asm volatile("cp.async.commit_group;");
  };
  wm::fragment<wm::accumulator,16,16,16,float> acc[TM/16][TN/64];
  for(int a=0;a<TM/16;a++) for(int b=0;b<TN/64;b++) wm::fill_fragment(acc[a][b],0.f);
  for(int j=0;j<S-1;j++) prefetch(chunk0+j);
  for(int c=chunk0;c<chunk1;c++) {
    prefetch(c+S-1);
    asm volatile("cp.async.wait_group %0;" :: "n"(S-1));
    __syncthreads();
    int slot=(c-chunk0)%S;
    auto ax=sx+slot*(TM+TN)*TK;
    auto bw=ax+TM*TK;
    #pragma unroll
    for(int kk=0;kk<TK;kk+=16) {
      wm::fragment<wm::matrix_a,16,16,16,__nv_bfloat16,wm::row_major> a[TM/16];
      wm::fragment<wm::matrix_b,16,16,16,__nv_bfloat16,wm::col_major> b[TN/64];
      #pragma unroll
      for(int i=0;i<TM/16;i++) wm::load_matrix_sync(a[i],ax+i*16*TK+kk,TK);
      #pragma unroll
      for(int j=0;j<TN/64;j++) wm::load_matrix_sync(b[j],bw+(warp*16+j*64)*TK+kk,TK);
      #pragma unroll
      for(int i=0;i<TM/16;i++) {
        #pragma unroll
        for(int j=0;j<TN/64;j++) wm::mma_sync(acc[i][j],a[i],b[j],acc[i][j]);
      }
    }
    __syncthreads();
  }
  asm volatile("cp.async.wait_group 0;");
  __syncthreads();
  auto tmp=reinterpret_cast<float*>(shared);
  for(int i=0;i<TM/16;i++) for(int j=0;j<TN/64;j++)
    wm::store_matrix_sync(tmp+i*16*TN+warp*16+j*64,acc[i][j],TN,wm::mem_row_major);
  __syncthreads();
  for(int i=tid;i<TM*TN;i+=128) {
    int row=bm+i/TN, col=bn+i%TN;
    if(row<m && col<n) {
      if(split==1) y[row*n+col]=__float2bfloat16_rn(tmp[i]);
      else partial[(blockIdx.z*m+row)*n+col]=tmp[i];
    }
  }
}
__global__ void reduce(const float* partial,__nv_bfloat16* y,int count,int split) {
  int i=blockIdx.x*256+threadIdx.x;
  if(i<count) {float sum=0.f; for(int j=0;j<split;j++) sum+=partial[j*count+i]; y[i]=__float2bfloat16_rn(sum);}
}
template<int TM,int TN,int TK,int S>
void launch(torch::Tensor x,torch::Tensor w,torch::Tensor y,torch::Tensor workspace,int split) {
  constexpr int smem=S*(TM+TN)*TK*2;
  static bool ready=[] {auto err=cudaFuncSetAttribute(matmul<TM,TN,TK,S>,cudaFuncAttributeMaxDynamicSharedMemorySize,smem);
                       TORCH_CHECK(err==cudaSuccess,"shared memory attribute ",cudaGetErrorString(err));return true;}();
  int m=x.size(0),n=w.size(0),k=x.size(1);
  auto stream=at::cuda::getCurrentCUDAStream();
  matmul<TM,TN,TK,S><<<dim3((n+TN-1)/TN,(m+TM-1)/TM,split),128,smem,stream>>>(
    (const __nv_bfloat16*)x.data_ptr(),(const __nv_bfloat16*)w.data_ptr(),(__nv_bfloat16*)y.data_ptr(),
    (float*)workspace.data_ptr(),m,n,k,split);
  if(split>1) reduce<<<(m*n+255)/256,256,0,stream>>>((const float*)workspace.data_ptr(),(__nv_bfloat16*)y.data_ptr(),m*n,split);
}
}
void execute(torch::Tensor x, torch::Tensor w, torch::Tensor y, torch::Tensor workspace, int id, int split) {
  switch(id) {
CASES
  default: TORCH_CHECK(false,"unknown tile");
  }
}
"""
cases=[]
for i,tile in enumerate(TILES):
    cases.append(f"case {i}: launch<{','.join(map(str,tile))}>(x,w,y,workspace,split); break;")
_ext=load("gemm_stream",CUDA.replace("CASES","\n".join(cases)),CPP,["execute"],
          extra_cuda_cflags=["--extended-lambda"])
_plans = {}
_workspace = None


def kernel_fn(inputs):
    x, w = inputs["x"], inputs["w"]
    key = (x.shape[0], w.shape[0], x.shape[1])
    plan = _plans.get(key)
    if plan is None:
        return _linear(x, w)
    out = torch.empty((x.shape[0], w.shape[0]), device=x.device, dtype=x.dtype)
    _ext.execute(x, w, out, _workspace, *plan)
    return out


# Frozen from screen 20261029-194924-codex-gemm-0650.
_plans = {(16, 6144, 4096): [0, 1], (16, 4096, 4096): [3, 8], (16, 21504, 4096): [1, 1], (16, 4096, 21504): [2, 4], (32, 4096, 21504): [7, 8]}


def prepare(state):
    global _workspace
    _workspace = torch.empty(8*1024*1024, dtype=torch.uint8, device="cuda")
    if torch.cuda.get_device_capability() != (12, 0):
        _plans.clear()
