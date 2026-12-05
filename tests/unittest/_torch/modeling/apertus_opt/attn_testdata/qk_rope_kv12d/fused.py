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
# Vendored from ApertusBench origin/agent/claude-attn:kbench/problems/qk_rope_kv12d/fused.py (sha256 60b2ad62e495).
"""Fused QK-norm + RoPE + KV append: one kernel instead of packed_norm + applyBiasRopeUpdateKVCacheV2.

Half a warp per (token, head) job, 48 jobs per token (q 0-31, k 32-39, v 40-47), 8 bf16 per lane (uint4), as
packed_norm; the norm is packed_norm's arithmetic verbatim (same lane mapping, so the same fp32 summation order).
RoPE pairs (d, d+64) sit in lanes l and l^8 of the half warp: the bf16-rounded normed value is exchanged with one
shuffle, then bf16(fma(n, cos, s * pair)) as TRT-LLM. q goes to q_out, k/v rows into the paged cache.
Only the norm weights are read before griddepcontrol.wait (a PDL launch may start before the qkv GEMM ends; under
a chain of PDL launches nothing older than the previous kernel is guaranteed complete, so seq_lens and the block
table are read after it, as in TRT-LLM's kernel); launch_dependents is issued at entry so a PDL-launched attention
kernel can start its prologue while this one runs (it waits for our completion). Without a PDL launch attribute
both instructions are no-ops.
"""
import os

from kbench import cuda

WARPS = int(os.environ.get("QRK_WARPS", "4"))

CUDA_SRC = r"""
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <cuda_bf16.h>
using B = __nv_bfloat16;

template <int WARPS>
__global__ void __launch_bounds__(WARPS * 32) qk_rope_kv(const B* __restrict__ qkv, B* __restrict__ q_out,
    const B* __restrict__ qw, const B* __restrict__ kw, const float2* __restrict__ table,
    const int* __restrict__ seq_lens, const int* __restrict__ page_table, int max_pages, B* __restrict__ pool,
    int m, float eps)
{
    asm volatile("griddepcontrol.launch_dependents;");
    int const lane = threadIdx.x % 16;
    int const job = (blockIdx.x * blockDim.x + threadIdx.x) / 16;
    if (job >= m * 48) return;  // m * 48 is even: whole warps leave together
    int const token = job / 48, head = job % 48;
    bool const is_q = head < 32, is_v = head >= 40;
    int const kvh = is_v ? head - 40 : head - 32;
    uint4 weights{};
    if (!is_v) weights = reinterpret_cast<const uint4*>(is_q ? qw : kw)[lane];  // static parameters
    // Everything else (seq_lens and the block table included) is read after griddepcontrol.wait, like TRT-LLM's
    // kernel: under a chain of PDL launches nothing older than the previous kernel is guaranteed complete.
    asm volatile("griddepcontrol.wait;" ::: "memory");
    int const pos = seq_lens[token] - 1;
    uint4 data = reinterpret_cast<const uint4*>(qkv + size_t(token) * 6144 + head * 128)[lane];
    float2 cs[8];
    B* dst;
    if (!is_v)
    {
        float2 const* row = table + size_t(pos) * 64 + (lane % 8) * 8;
        #pragma unroll
        for (int i = 0; i < 8; i++) cs[i] = row[i];
    }
    if (is_q)
        dst = q_out + size_t(token) * 4096 + head * 128;
    else
    {
        int const page = page_table[(size_t(token) * 2 + (is_v ? 1 : 0)) * max_pages + (pos >> 5)] & 0x7fffffff;
        dst = pool + size_t(page) * 32768 + (size_t(kvh) * 32 + (pos & 31)) * 128;
    }
    if (is_v)
    {
        reinterpret_cast<uint4*>(dst)[lane] = data;
        return;  // v jobs pair with v jobs (40/41, ..., 46/47): no shuffle partner left behind
    }
    B* v = reinterpret_cast<B*>(&data);
    // ---- packed_norm (codex-fusion qk_pack, verbatim arithmetic) ----
    float sum = 0.f;
    #pragma unroll
    for (int i = 0; i < 8; i++) { float x = __bfloat162float(v[i]); sum = __fmaf_rn(x, x, sum); }
    #pragma unroll
    for (int off = 1; off < 16; off *= 2) sum += __shfl_xor_sync(0xffffffff, sum, off);
    float r;
    float arg = __fmaf_rn(sum, 1.f / 128.f, eps);
    asm volatile("rsqrt.approx.ftz.f32 %0, %1;" : "=f"(r) : "f"(arg));
    B* w = reinterpret_cast<B*>(&weights);
    #pragma unroll
    for (int i = 0; i < 8; i++)
        v[i] = __float2bfloat16_rn((__bfloat162float(v[i]) * r) * __fadd_rn(__bfloat162float(w[i]), 0.f));
    // ---- GPT-NeoX RoPE on the bf16-rounded normed values (TRT-LLM: fma(x, cos, s * pair)) ----
    bool const first = lane < 8;
    #pragma unroll
    for (int i = 0; i < 8; i++)
    {
        float a = __bfloat162float(v[i]);
        float b = __shfl_xor_sync(0xffffffff, a, 8);
        float s = first ? -cs[i].y : cs[i].y;
        v[i] = __float2bfloat16_rn(__fmaf_rn(a, cs[i].x, __fmul_rn(s, b)));
    }
    reinterpret_cast<uint4*>(dst)[lane] = data;
}

template <int WARPS>
void launch(torch::Tensor const& qkv, torch::Tensor const& q_out, torch::Tensor const& qw, torch::Tensor const& kw,
    double eps, torch::Tensor const& table, torch::Tensor const& seq_lens, int64_t page_table_ptr, int64_t max_pages,
    int64_t pool_ptr, bool pdl)
{
    int const m = qkv.size(0);
    if (!m) return;
    cudaLaunchConfig_t cfg{};
    cfg.gridDim = dim3((m * 48 + WARPS * 2 - 1) / (WARPS * 2));
    cfg.blockDim = dim3(WARPS * 32);
    cfg.dynamicSmemBytes = 0;
    cfg.stream = at::cuda::getCurrentCUDAStream();
    cudaLaunchAttribute attr[1];
    attr[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
    attr[0].val.programmaticStreamSerializationAllowed = pdl ? 1 : 0;
    cfg.attrs = attr;
    cfg.numAttrs = 1;
    C10_CUDA_CHECK(cudaLaunchKernelEx(&cfg, qk_rope_kv<WARPS>, (B const*) qkv.data_ptr(), (B*) q_out.data_ptr(),
        (B const*) qw.data_ptr(), (B const*) kw.data_ptr(), (float2 const*) table.data_ptr(),
        (int const*) seq_lens.data_ptr(), (int const*) page_table_ptr, (int) max_pages, (B*) pool_ptr, m, (float) eps));
}

// Engine entry: q_out preallocated [m, 32, 128]; page_table_ptr = &kv_cache_block_offsets[pool, seq_offset, 0, 0];
// pool_ptr = the layer's primary pool base (page p of this layer at pool_ptr + p * 64 KB).
void fused_into(torch::Tensor qkv, torch::Tensor q_out, torch::Tensor qw, torch::Tensor kw, double eps,
    torch::Tensor table, torch::Tensor seq_lens, int64_t page_table_ptr, int64_t max_pages, int64_t pool_ptr,
    bool pdl, int64_t warps)
{
    TORCH_CHECK(qkv.is_cuda() && qkv.scalar_type() == at::kBFloat16 && qkv.dim() == 2 && qkv.size(1) == 6144
        && qkv.is_contiguous(), "qkv [M, 6144] bf16 contiguous");
    TORCH_CHECK(q_out.is_contiguous() && q_out.scalar_type() == at::kBFloat16 && q_out.numel() == qkv.size(0) * 4096);
    TORCH_CHECK(qw.numel() == 128 && kw.numel() == 128 && qw.scalar_type() == at::kBFloat16
        && kw.scalar_type() == at::kBFloat16 && qw.is_contiguous() && kw.is_contiguous());
    TORCH_CHECK(table.scalar_type() == at::kFloat && table.is_contiguous() && table.numel() % 128 == 0);
    TORCH_CHECK(seq_lens.scalar_type() == at::kInt && seq_lens.numel() >= qkv.size(0));
    c10::cuda::CUDAGuard guard(qkv.device());
    switch (warps)
    {
    case 2: launch<2>(qkv, q_out, qw, kw, eps, table, seq_lens, page_table_ptr, max_pages, pool_ptr, pdl); break;
    case 4: launch<4>(qkv, q_out, qw, kw, eps, table, seq_lens, page_table_ptr, max_pages, pool_ptr, pdl); break;
    case 8: launch<8>(qkv, q_out, qw, kw, eps, table, seq_lens, page_table_ptr, max_pages, pool_ptr, pdl); break;
    default: TORCH_CHECK(false, "warps must be 2, 4 or 8");
    }
}

std::vector<torch::Tensor> run(torch::Tensor qkv, torch::Tensor qw, torch::Tensor kw, double eps, torch::Tensor table,
    torch::Tensor seq_lens, torch::Tensor page_table, torch::Tensor pool, int64_t warps, bool pdl)
{
    TORCH_CHECK(page_table.dim() == 3 && page_table.size(1) == 2 && page_table.is_contiguous()
        && page_table.scalar_type() == at::kInt);
    auto q_out = torch::empty({qkv.size(0), 32, 128}, qkv.options());
    fused_into(qkv, q_out, qw, kw, eps, table, seq_lens, (int64_t) page_table.data_ptr(), page_table.size(2),
        (int64_t) pool.data_ptr(), pdl, warps);
    return {q_out, pool};
}
"""
CPP_SRC = ("void fused_into(torch::Tensor qkv, torch::Tensor q_out, torch::Tensor qw, torch::Tensor kw, double eps, "
           "torch::Tensor table, torch::Tensor seq_lens, int64_t page_table_ptr, int64_t max_pages, int64_t pool_ptr, "
           "bool pdl, int64_t warps);\n"
           "std::vector<torch::Tensor> run(torch::Tensor qkv, torch::Tensor qw, torch::Tensor kw, double eps, "
           "torch::Tensor table, torch::Tensor seq_lens, torch::Tensor page_table, torch::Tensor pool, int64_t warps, "
           "bool pdl);")
FUNCTIONS = ["fused_into", "run"]
_ext = cuda.load("qk_rope_kv_fused", CUDA_SRC, CPP_SRC, FUNCTIONS)
PDL = os.environ.get("QRK_PDL", "0") == "1"


def kernel_fn(i):
    return _ext.run(i["qkv"], i["qw"], i["kw"], i["eps"], i["table"], i["seq_lens"], i["page_table"], i["kv_pool"],
                    WARPS, PDL)
