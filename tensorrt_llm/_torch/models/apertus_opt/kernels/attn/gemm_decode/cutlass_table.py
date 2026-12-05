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
# Vendored from ApertusBench origin/agent/claude-attn:kbench/problems/gemm_decode_big/cutlass_table.py (sha256 717cc6743fda).
"""Frozen CUTLASS SM80 / fp32 parallel split-K / Stream-K tactics.

TRT-LLM's 3rdparty/cutlass directory is absent in this checkout; use the installed
FlashInfer vendored CUTLASS headers instead (read-only).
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

from tensorrt_llm._torch.models.apertus_opt import paths as _apertus_paths  # vendored: path constants
CUTLASS = str(_apertus_paths.flashinfer_cutlass_include())
TILES = [(16,128,64,16,32,3), (16,256,64,16,64,2),
         (32,64,64,16,32,4), (32,128,64,32,32,3),
         (32,128,64,32,32,4), (32,256,32,32,64,4),
         (64,64,64,32,32,4), (64,128,32,32,64,4),
         (64,128,64,32,64,3), (64,256,32,32,64,3),
         (128,64,64,64,32,3), (128,128,32,64,32,4)]
CPP = r"""
#include <torch/extension.h>
void execute(torch::Tensor x, torch::Tensor w, torch::Tensor y, torch::Tensor workspace, int id, int split);
"""
CUDA = r"""
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include "cutlass/cutlass.h"
#include "cutlass/gemm/device/gemm.h"
#include "cutlass/gemm/device/gemm_splitk_parallel.h"
#include "cutlass/gemm/device/gemm_universal.h"
#include "cutlass/gemm/threadblock/threadblock_swizzle_streamk.h"
#include "cutlass/epilogue/thread/linear_combination.h"

namespace {
using E = cutlass::bfloat16_t;
using R = cutlass::layout::RowMajor;
using C = cutlass::layout::ColumnMajor;
using Ep = cutlass::epilogue::thread::LinearCombination<E,8,float,float>;
template<int M,int N,int K,int WM,int WN,int S, bool Stream=false>
void launch(torch::Tensor x, torch::Tensor w, torch::Tensor y, torch::Tensor workspace, int split) {
  using TB = cutlass::gemm::GemmShape<M,N,K>;
  using Warp = cutlass::gemm::GemmShape<WM,WN,K>;
  using Inst = cutlass::gemm::GemmShape<16,8,16>;
  auto a = (E*)x.data_ptr(); auto b = (E*)w.data_ptr(); auto out = (E*)y.data_ptr();
  int m=x.size(0), n=w.size(0), k=x.size(1);
  cutlass::Status status;
  if constexpr(Stream) {
    using G = cutlass::gemm::device::GemmUniversal<E,R,E,C,E,R,float,
      cutlass::arch::OpClassTensorOp,cutlass::arch::Sm80,TB,Warp,Inst,Ep,
      cutlass::gemm::threadblock::ThreadblockSwizzleStreamK,S,8,8>;
    typename G::Arguments args(cutlass::gemm::GemmUniversalMode::kGemm,
      {m,n,k}, 1, {1.f,0.f}, a,b,out,out,0,0,0,0,k,k,n,n);
    TORCH_CHECK(G::get_workspace_size(args)<=workspace.numel(),"workspace too small");
    G g; status=g(args,workspace.data_ptr(),at::cuda::getCurrentCUDAStream());
  } else if(split==1) {
    using G = cutlass::gemm::device::Gemm<E,R,E,C,E,R,float,
      cutlass::arch::OpClassTensorOp,cutlass::arch::Sm80,TB,Warp,Inst,Ep,
      cutlass::gemm::threadblock::GemmIdentityThreadblockSwizzle<>,S,8,8>;
    typename G::Arguments args({m,n,k},{a,k},{b,k},{out,n},{out,n},{1.f,0.f});
    G g; status=g(args,nullptr,at::cuda::getCurrentCUDAStream());
  } else {
    using G = cutlass::gemm::device::GemmSplitKParallel<E,R,E,C,E,R,float,
      cutlass::arch::OpClassTensorOp,cutlass::arch::Sm80,TB,Warp,Inst,Ep,
      cutlass::epilogue::thread::Convert<float,8,float>,
      cutlass::reduction::thread::ReduceAdd<float,float,8>,
      cutlass::gemm::threadblock::GemmSplitKHorizontalThreadblockSwizzle,S,8,8>;
    typename G::Arguments args({m,n,k},{a,k},{b,k},{out,n},{out,n},{1.f,0.f},split);
    TORCH_CHECK(G::get_workspace_size(args)<=workspace.numel(),"workspace too small");
    G g; status=g(args,workspace.data_ptr(),at::cuda::getCurrentCUDAStream());
  }
  TORCH_CHECK(status==cutlass::Status::kSuccess,"CUTLASS status ",int(status));
}
}
void execute(torch::Tensor x, torch::Tensor w, torch::Tensor y, torch::Tensor workspace, int id, int split) {
  switch(id) {
CASES
  default: TORCH_CHECK(false,"unknown tile");
  }
}
"""
cases = []
for i, tile in enumerate(TILES):
    params = ",".join(map(str,tile))
    cases.append(f"case {i}: launch<{params}>(x,w,y,workspace,split); break;")
    cases.append(f"case {i+len(TILES)}: launch<{params},true>(x,w,y,workspace,split); break;")
_ext = load("gemm_cutlass", CUDA.replace("CASES", "\n".join(cases)), CPP, ["execute"],
            extra_cuda_cflags=[f"-I{CUTLASS}", "--expt-relaxed-constexpr"])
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


# Frozen from screen 20261029-202037-codex-gemm-7321.
_plans = {(16, 21504, 4096): [2, 1], (128, 6144, 4096): [18, 1], (128, 4096, 21504): [11, 5], (256, 6144, 4096): [19, 1], (256, 4096, 4096): [19, 1], (256, 21504, 4096): [11, 1], (256, 4096, 21504): [22, 1]}


def prepare(state):
    global _workspace
    _workspace = torch.empty(64*1024*1024, dtype=torch.uint8, device="cuda")
    if torch.cuda.get_device_capability() != (12, 0):
        _plans.clear()
