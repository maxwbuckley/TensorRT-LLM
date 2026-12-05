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
# Vendored from ApertusBench origin/agent/claude-attn:kbench/problems/gemm_decode_big/lt_table.py (sha256 b0d46ab1bddc).
"""Frozen SM120 bf16 cuBLASLt tactics, with no runtime search.

Reconstruct decoded attributes and AlgoCheck before graph capture; retain
F.linear for all unsupported or unselected cases, including every M=1 shape.
"""
import json
from pathlib import Path

import torch
import torch.nn.functional as F
from kbench.cuda import load

WORKSPACE = 32 * 1024 * 1024

def _linear(x, w):
    # Capture the fp32 reduction contract, then restore the worker's setting.
    previous = (torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction,
                torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction_split_k)
    try:
        torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = (False, True)
        return F.linear(x, w)
    finally:
        torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = previous


CPP = r"""
#include <torch/extension.h>
void execute(torch::Tensor x, torch::Tensor w, torch::Tensor y, torch::Tensor workspace,
             std::vector<int64_t> raw);
std::vector<int64_t> configure_algo(int m, int n, int k, std::vector<int64_t> config);
int64_t lt_version();
"""
CUDA = r"""
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cublasLt.h>
#include <map>
#include <memory>
#include <cstring>

namespace {
constexpr size_t workspace_limit = 32 * 1024 * 1024;
void ck(cublasStatus_t s) { TORCH_CHECK(s == CUBLAS_STATUS_SUCCESS, "cuBLASLt status ", int(s)); }
cublasLtHandle_t handle() { static cublasLtHandle_t h = [] {cublasLtHandle_t v; ck(cublasLtCreate(&v)); return v;}(); return h; }
struct Layouts {
  cublasLtMatmulDesc_t op;
  cublasLtMatrixLayout_t a, b, c;
  Layouts(int m, int n, int k) {
    ck(cublasLtMatmulDescCreate(&op, CUBLAS_COMPUTE_32F, CUDA_R_32F));
    cublasOperation_t t = CUBLAS_OP_T;
    ck(cublasLtMatmulDescSetAttribute(op, CUBLASLT_MATMUL_DESC_TRANSA, &t, sizeof(t)));
    // Column-major view: Y^T[N,M] = W[N,K] * X^T[K,M].
    ck(cublasLtMatrixLayoutCreate(&a, CUDA_R_16BF, k, n, k));
    ck(cublasLtMatrixLayoutCreate(&b, CUDA_R_16BF, k, m, k));
    ck(cublasLtMatrixLayoutCreate(&c, CUDA_R_16BF, n, m, n));
  }
  ~Layouts() {cublasLtMatrixLayoutDestroy(a); cublasLtMatrixLayoutDestroy(b); cublasLtMatrixLayoutDestroy(c); cublasLtMatmulDescDestroy(op);}
};
Layouts& layouts(int m, int n, int k) {
  static std::map<std::tuple<int,int,int>, std::unique_ptr<Layouts>> cache;
  auto key = std::make_tuple(m,n,k);
  if (!cache.count(key)) cache[key] = std::make_unique<Layouts>(m,n,k);
  return *cache[key];
}
std::vector<int64_t> pack(const cublasLtMatmulAlgo_t& a) {
  std::vector<int64_t> v((sizeof(a)+7)/8, 0); std::memcpy(v.data(), &a, sizeof(a)); return v;
}
cublasLtMatmulAlgo_t unpack(const std::vector<int64_t>& v) {
  cublasLtMatmulAlgo_t a; TORCH_CHECK(v.size()*8 >= sizeof(a)); std::memcpy(&a, v.data(), sizeof(a)); return a;
}
}

std::vector<int64_t> configure_algo(int m, int n, int k, std::vector<int64_t> cfg) {
  auto h=handle(); auto& d=layouts(m,n,k);
  cublasLtMatmulAlgo_t a;
  if(cfg.size()<7 || cublasLtMatmulAlgoInit(h,CUBLAS_COMPUTE_32F,CUDA_R_32F,
      CUDA_R_16BF,CUDA_R_16BF,CUDA_R_16BF,CUDA_R_16BF,cfg[0],&a)!=CUBLAS_STATUS_SUCCESS) return {};
  for(int attr=1;attr<=6;attr++) {
    int value=cfg[attr];
    if(cublasLtMatmulAlgoConfigSetAttribute(&a,cublasLtMatmulAlgoConfigAttributes_t(attr),
        &value,sizeof(value))!=CUBLAS_STATUS_SUCCESS) return {};
  }
  cublasLtMatmulHeuristicResult_t checked;
  if(cublasLtMatmulAlgoCheck(h,d.op,d.a,d.b,d.c,d.c,&a,&checked)!=CUBLAS_STATUS_SUCCESS ||
      checked.state!=CUBLAS_STATUS_SUCCESS || checked.workspaceSize>workspace_limit) return {};
  return pack(a);
}
int64_t lt_version() {return cublasLtGetVersion();}

void execute(torch::Tensor x, torch::Tensor w, torch::Tensor y, torch::Tensor workspace,
             std::vector<int64_t> raw) {
  auto& d=layouts(x.size(0),w.size(0),x.size(1)); auto a=unpack(raw);
  const float alpha=1.f,beta=0.f;
  ck(cublasLtMatmul(handle(),d.op,&alpha,w.data_ptr(),d.a,x.data_ptr(),d.b,&beta,y.data_ptr(),d.c,
                   y.data_ptr(),d.c,&a,workspace.data_ptr(),workspace.numel(),at::cuda::getCurrentCUDAStream()));
}
"""

_ext = load("gemm_lt_table", CUDA, CPP, ["execute", "configure_algo", "lt_version"])
_plans = {}
_workspace = None


def kernel_fn(inputs):
    x, w = inputs["x"], inputs["w"]
    key = (x.shape[0], w.shape[0], x.shape[1])
    algo = _plans.get(key)
    if algo is None:
        return _linear(x, w)
    out = torch.empty((x.shape[0], w.shape[0]), device=x.device, dtype=x.dtype)
    _ext.execute(x, w, out, _workspace, algo)
    return out


# Frozen from heuristic-screen job 20261029-194041-codex-gemm-1735.
# id, tile, split-K, reduction, swizzle, custom option, stages.
_TACTICS = {(16, 21504, 4096): [21, 5, 1, 0, 0, 0, 19], (16, 4096, 21504): [21, 5, 9, 2, 0, 0, 20], (128, 4096, 21504): [21, 15, 1, 0, 0, 0, 18], (256, 6144, 4096): [21, 15, 1, 0, 0, 0, 18]}
_EXPECTED_LT_VERSION = 130101


def prepare(state):
    global _workspace
    _plans.clear()
    _workspace = torch.empty(WORKSPACE, dtype=torch.uint8, device="cuda")
    version = _ext.lt_version()
    if torch.cuda.get_device_capability() != (12, 0) or version != _EXPECTED_LT_VERSION:
        print(f"[lt_table] unsupported GPU/library (Lt {version}); use F.linear")
        return
    accepted = []
    for key, config in _TACTICS.items():
        raw = _ext.configure_algo(*key, config)
        if raw:
            _plans[key] = raw
            accepted.append({"shape": key, "config": config, "raw": raw})
    Path(__file__).with_suffix(".tactics.json").write_text(json.dumps(
        {"lt_version": version, "accepted": accepted}, indent=2))
