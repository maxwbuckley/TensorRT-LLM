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
# Vendored from ApertusBench origin/agent/claude-attn:kbench/problems/qk_rope_kv12/fused12c.py (sha256 fe4bb0b4ea90).
"""fused12c (claude-attn t15): fused12b with all loads except the qkv row (seq_lens, RoPE row, page id, mode byte,
escape count) issued before griddepcontrol.wait, overlapping the qkv GEMM under PDL (ncu, cold L2: the metadata chain
costs fused12 ~1.5 us over the bf16 kernel).

fused12b (claude-attn t15): fused12 with a shorter dependency chain: the exponent base is loaded at kernel entry
(static parameter, before griddepcontrol.wait), the half's mode byte and escape count are loaded right after the page
id (before the norm/RoPE math), rows without escapes (a half-warp vote) skip the prefix scan, and the overflow
conversion needs no local array (rows 12..rih-1 in registers, rows below converted in place in descending order: raw
row r only overlaps packed rows >= r). Format, contract and every output byte are fused12's.

fused12 (claude-attn t15): qk_rope_kv's fused QK-norm + RoPE + KV append, writing the KV row in kv12 v1.

Device arithmetic for q/k (norm, RoPE) is fused.py's verbatim (sha 60b2ad62e495, the accepted t13 kernel); the only
change is the K/V store: instead of 256 B of bf16 the row is encoded into its (page, head) slot (format kv12 v1, see
kbench/problems/attn_decode_kv12/problem.py). The 16 lanes of a row's half warp hold 8 values each (columns 8l..8l+7):
  packed (mode 0): sign|mantissa bytes (uint2) and exponent nibbles (u32) at R + 192 rih; escapes (exponent field
      outside [base, base + 15]) appended to the half's list at T + 4 (1 + count + prefix), count updated by lane 0.
      Row 0 of a half (rih = 0) starts a fresh half: count and mode are stored, not read (pages are recycled, so the
      old bytes are stale).
  raw (mode 1, half already raw): the bf16 row verbatim at R + 256 rih (rih < 12) or T + 256 (rih - 12).
  overflow (count + this row's escapes > 255): the half converts itself to raw: rows 0..rih-1 are decoded (packed +
      escapes) into registers, the half warp synchronises, then all rows are written raw and the mode byte set to 1.
Readers clamp the count to 255, so even a racy writer (two batch slots sharing a dummy page) cannot address outside
its slot.

Also here: kv12_ctx_encode, the context (prefill) encoder: one CTA per (sequence, half of 16 positions), 16 half
warps = 8 KV heads x K|V; reads the post-RoPE K and V rows from the packed qkv buffer the context preprocess leaves
behind (paged_context_fmha = False) and writes whole halves (count, mode; raw if a half has > 255 escapes).
NORM=false entry (rope_kv12_into): the same kernel without the RMSNorm, for the generation part of mixed batches,
whose qkv the stock path has already normed.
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

namespace {
// 8 bf16 values (one lane's columns 8l..8l+7) -> sign|mantissa bytes (a0: values 0-3, a1: 4-7), nibbles, escape mask
__device__ __forceinline__ void kv12_pack(uint4 const& d, int base, uint32_t& a0, uint32_t& a1, uint32_t& nib,
                                          uint32_t& esc)
{
    uint32_t const w[4] = {d.x, d.y, d.z, d.w};
    a0 = a1 = nib = esc = 0u;
#pragma unroll
    for (int i = 0; i < 8; i++)
    {
        uint32_t const bits = (w[i >> 1] >> (16 * (i & 1))) & 0xFFFFu;
        int const off = static_cast<int>((bits >> 7) & 0xFFu) - base;
        bool const e = static_cast<unsigned>(off) > 15u;
        uint32_t const a = e ? 0u : (((bits >> 8) & 0x80u) | (bits & 0x7Fu));
        uint32_t const n = e ? 0u : static_cast<uint32_t>(off);
        if (i < 4) a0 |= a << (8 * i);
        else a1 |= a << (8 * (i - 4));
        nib |= n << (4 * i);
        esc |= (e ? 1u : 0u) << i;
    }
}

__device__ __forceinline__ uint32_t kv12_val(uint4 const& d, int i)
{
    uint32_t const w = i < 2 ? d.x : i < 4 ? d.y : i < 6 ? d.z : d.w;
    return (w >> (16 * (i & 1))) & 0xFFFFu;
}

// inclusive prefix sum over the 16 lanes of this half warp
__device__ __forceinline__ int seg_scan(int x, int lane, unsigned gmask)
{
#pragma unroll
    for (int d = 1; d < 16; d <<= 1)
    {
        int const y = __shfl_up_sync(gmask, x, d, 16);
        if (lane >= d) x += y;
    }
    return x;
}

__device__ __forceinline__ uint8_t* raw_row(uint8_t* R, uint8_t* T, int r)
{
    return r < 12 ? R + r * 256 : T + (r - 12) * 256;
}

// append row rih of half hf of a (page, head) slot; called by all 16 lanes of a half warp
__device__ __forceinline__ uint4 kv12_dec_row(uint8_t const* R, int r, int lane, uint32_t b2)
{
    uint2 const a = *reinterpret_cast<uint2 const*>(R + r * 192 + 8 * lane);
    uint32_t const n = *reinterpret_cast<uint32_t const*>(R + r * 192 + 128 + 4 * lane);
    uint32_t v[4];
#pragma unroll
    for (int p = 0; p < 4; ++p)
    {
        uint32_t const aw = ((p < 2 ? a.x : a.y) >> (16 * (p & 1))) & 0xFFFFu;
        uint32_t const pw = (aw & 0xFFu) | ((aw & 0xFF00u) << 8);
        uint32_t const t = n >> (8 * p);
        uint32_t const n2 = (t & 0xFu) | ((t << 12) & 0xF0000u);
        v[p] = ((pw & 0x00800080u) << 8) | (pw & 0x007F007Fu) | ((n2 << 7) + b2);
    }
    return make_uint4(v[0], v[1], v[2], v[3]);
}

__device__ __forceinline__ void kv12_patch(uint4& v, uint32_t const* T, uint32_t cnt, int r, int lane)
{
    uint32_t w[4] = {v.x, v.y, v.z, v.w};
    for (uint32_t j = 0; j < cnt; j++)
    {
        uint32_t const e = T[1 + j];
        int const row = (e & 0x7FFu) >> 7, col = e & 127u;
        if (row == r && (col >> 3) == lane)
        {
            int const i = col & 7, sh = 16 * (i & 1);
            w[i >> 1] = (w[i >> 1] & ~(0xFFFFu << sh)) | ((e >> 16) << sh);
        }
    }
    v = make_uint4(w[0], w[1], w[2], w[3]);
}

// m0 / t0: the half's mode byte and escape-count word, loaded by the caller (ignored when rih == 0)
__device__ __forceinline__ void kv12_put_row(uint4 const data, int lane, unsigned gmask, uint8_t* slot, int hf,
                                             int rih, int base, uint8_t* flag, uint32_t m0, uint32_t t0)
{
    uint8_t* R = slot + hf * 3072;
    uint8_t* T8 = slot + 6144 + hf * 1024;
    uint32_t* T = reinterpret_cast<uint32_t*>(T8);
    uint32_t const mode = rih > 0 ? m0 : 0u;
    uint32_t const old = (rih > 0 && !m0) ? min(t0, 255u) : 0u;
    if (mode)
    {
        reinterpret_cast<uint4*>(raw_row(R, T8, rih))[lane] = data;
        return;
    }
    uint32_t a0, a1, nib, esc;
    kv12_pack(data, base, a0, a1, nib, esc);
    if (!__any_sync(gmask, esc))
    {   // common case: no escapes in this row
        uint8_t* row = R + rih * 192;
        *reinterpret_cast<uint2*>(row + 8 * lane) = make_uint2(a0, a1);
        *reinterpret_cast<uint32_t*>(row + 128 + 4 * lane) = nib;
        if (lane == 0 && rih == 0)
        {
            *T = 0u;
            *flag = 0;
        }
        return;
    }
    int const c = __popc(esc);
    int const incl = seg_scan(c, lane, gmask);
    uint32_t const total = static_cast<uint32_t>(__shfl_sync(gmask, incl, 15, 16));
    if (old + total <= 255u)
    {
        uint8_t* row = R + rih * 192;
        *reinterpret_cast<uint2*>(row + 8 * lane) = make_uint2(a0, a1);
        *reinterpret_cast<uint32_t*>(row + 128 + 4 * lane) = nib;
        uint32_t k = old + static_cast<uint32_t>(incl - c);
#pragma unroll
        for (int i = 0; i < 8; i++)
            if ((esc >> i) & 1u) T[1 + k++] = static_cast<uint32_t>(rih * 128 + 8 * lane + i) | (kv12_val(data, i) << 16);
        if (lane == 0)
        {
            *T = old + total;
            if (rih == 0) *flag = 0;
        }
        return;
    }
    // overflow (rare): rewrite the whole half raw. Rows 12..rih-1 go to registers first (their raw home is T, which
    // still holds the escapes); rows below 12 are converted in place in descending order (raw row r covers bytes
    // [256 r, 256 r + 256) of R, which only overlap packed rows >= r, all already read).
    uint32_t const b2 = ((static_cast<uint32_t>(base) | (static_cast<uint32_t>(base) << 16)) << 7);
    uint4 hi[4];
#pragma unroll
    for (int k = 0; k < 4; k++)
        if (12 + k < rih)
        {
            hi[k] = kv12_dec_row(R, 12 + k, lane, b2);
            kv12_patch(hi[k], T, old, 12 + k, lane);
        }
    for (int r = min(rih, 12) - 1; r >= 0; r--)
    {
        uint4 v = kv12_dec_row(R, r, lane, b2);
        kv12_patch(v, T, old, r, lane);
        __syncwarp(gmask);
        reinterpret_cast<uint4*>(R + r * 256)[lane] = v;
        __syncwarp(gmask);
    }
#pragma unroll
    for (int k = 0; k < 4; k++)
        if (12 + k < rih) reinterpret_cast<uint4*>(T8 + k * 256)[lane] = hi[k];
    reinterpret_cast<uint4*>(raw_row(R, T8, rih))[lane] = data;
    if (lane == 0) *flag = 1;
}

template <int WARPS, bool NORM>
__global__ void __launch_bounds__(WARPS * 32) qk_rope_kv12(const B* __restrict__ qkv, B* __restrict__ q_out,
    const B* __restrict__ qw, const B* __restrict__ kw, const float2* __restrict__ table,
    const int* __restrict__ seq_lens, const int* __restrict__ page_table, int max_pages, uint8_t* __restrict__ pool,
    const int* __restrict__ base, uint8_t* __restrict__ flags, int m, float eps)
{
    asm volatile("griddepcontrol.launch_dependents;");
    int const lane = threadIdx.x % 16;
    unsigned const gmask = 0xFFFFu << (threadIdx.x & 16);
    int const job = (blockIdx.x * blockDim.x + threadIdx.x) / 16;
    if (job >= m * 48) return;  // m * 48 is even: whole warps leave together
    int const token = job / 48, head = job % 48;
    bool const is_q = head < 32, is_v = head >= 40;
    int const kvh = is_v ? head - 40 : head - 32;
    uint4 weights{};
    if (NORM && !is_v) weights = reinterpret_cast<const uint4*>(is_q ? qw : kw)[lane];  // static parameters
    int const bse = is_q ? 0 : base[kvh * 2 + (is_v ? 1 : 0)];                       // static parameter
    // step metadata before the PDL wait: written before the step's first kernel or one step earlier, never by a
    // kernel of this PDL chain (consecutive layers use different pools)
    int const pos = seq_lens[token] - 1;
    float2 cs[8];
    uint8_t* slot = nullptr;
    uint8_t* flag = nullptr;
    uint32_t m0 = 0u, t0 = 0u;
    int const hf = (pos >> 4) & 1, rih = pos & 15;
    if (!is_v)
    {
        float2 const* row = table + size_t(pos) * 64 + (lane % 8) * 8;
#pragma unroll
        for (int i = 0; i < 8; i++) cs[i] = row[i];
    }
    if (!is_q)
    {
        int const page = page_table[(size_t(token) * 2 + (is_v ? 1 : 0)) * max_pages + (pos >> 5)] & 0x7fffffff;
        slot = pool + (size_t(page) * 8 + kvh) * 8192;
        flag = flags + (size_t(page) * 8 + kvh) * 2 + hf;
        if (rih > 0)
        {   // issued now, consumed after the norm / RoPE math
            m0 = *flag;
            t0 = *reinterpret_cast<uint32_t const*>(slot + 6144 + hf * 1024);
        }
    }
    asm volatile("griddepcontrol.wait;" ::: "memory");
    uint4 data = reinterpret_cast<const uint4*>(qkv + size_t(token) * 6144 + head * 128)[lane];
    if (is_v)
    {
        kv12_put_row(data, lane, gmask, slot, hf, rih, bse, flag, m0, t0);
        return;  // v jobs pair with v jobs (40/41, ..., 46/47): no shuffle partner left behind
    }
    B* v = reinterpret_cast<B*>(&data);
    if (NORM)
    {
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
    }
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
    if (is_q)
        reinterpret_cast<uint4*>(q_out + size_t(token) * 4096 + head * 128)[lane] = data;
    else
        kv12_put_row(data, lane, gmask, slot, hf, rih, bse, flag, m0, t0);
}

// context encoder: one CTA per (sequence, half hs of 16 positions); half warp g = (KV head g >> 1, K|V g & 1)
__global__ void __launch_bounds__(256) kv12_ctx_encode(const B* __restrict__ qkv, const int* __restrict__ jobs,
    const int* __restrict__ cu, const int* __restrict__ page_table, int max_pages, uint8_t* __restrict__ pool,
    const int* __restrict__ base, uint8_t* __restrict__ flags)
{
    int const grp = threadIdx.x >> 4, lane = threadIdx.x & 15;
    unsigned const gmask = 0xFFFFu << (threadIdx.x & 16);
    int const kvh = grp >> 1, kv = grp & 1;
    int const seq = jobs[2 * blockIdx.x], hs = jobs[2 * blockIdx.x + 1];
    int const t0 = cu[seq], L = cu[seq + 1] - t0;
    int const nrows = min(16, L - hs * 16);
    if (nrows <= 0) return;   // whole half warps (the condition is uniform per CTA)
    int const page = page_table[(size_t(seq) * 2 + kv) * max_pages + (hs >> 1)] & 0x7fffffff;
    int const hf = hs & 1;
    uint8_t* slot = pool + (size_t(page) * 8 + kvh) * 8192;
    uint8_t* R = slot + hf * 3072;
    uint8_t* T8 = slot + 6144 + hf * 1024;
    uint32_t* T = reinterpret_cast<uint32_t*>(T8);
    uint8_t* flag = flags + (size_t(page) * 8 + kvh) * 2 + hf;
    int const bs = base[kvh * 2 + kv];
    const B* src = qkv + size_t(t0 + hs * 16) * 6144 + 4096 + kv * 1024 + kvh * 128;
    int tot = 0;
    for (int r = 0; r < nrows; r++)
    {
        uint4 const d = reinterpret_cast<const uint4*>(src + size_t(r) * 6144)[lane];
        uint32_t a0, a1, nib, esc;
        kv12_pack(d, bs, a0, a1, nib, esc);
        tot += __popc(esc);
    }
#pragma unroll
    for (int off = 1; off < 16; off <<= 1) tot += __shfl_xor_sync(gmask, tot, off, 16);
    if (tot > 255)
    {
        for (int r = 0; r < nrows; r++)
            reinterpret_cast<uint4*>(raw_row(R, T8, r))[lane] = reinterpret_cast<const uint4*>(src + size_t(r) * 6144)[lane];
        if (lane == 0) *flag = 1;
        return;
    }
    uint32_t k0 = 0u;
    for (int r = 0; r < nrows; r++)
    {
        uint4 const d = reinterpret_cast<const uint4*>(src + size_t(r) * 6144)[lane];
        uint32_t a0, a1, nib, esc;
        kv12_pack(d, bs, a0, a1, nib, esc);
        uint8_t* row = R + r * 192;
        *reinterpret_cast<uint2*>(row + 8 * lane) = make_uint2(a0, a1);
        *reinterpret_cast<uint32_t*>(row + 128 + 4 * lane) = nib;
        int const c = __popc(esc);
        int const incl = seg_scan(c, lane, gmask);
        uint32_t k = k0 + static_cast<uint32_t>(incl - c);
#pragma unroll
        for (int i = 0; i < 8; i++)
            if ((esc >> i) & 1u) T[1 + k++] = static_cast<uint32_t>(r * 128 + 8 * lane + i) | (kv12_val(d, i) << 16);
        k0 += static_cast<uint32_t>(__shfl_sync(gmask, incl, 15, 16));
    }
    if (lane == 0)
    {
        *T = k0;
        *flag = 0;
    }
}

template <int WARPS, bool NORM>
void launch(torch::Tensor const& qkv, torch::Tensor const& q_out, torch::Tensor const& qw, torch::Tensor const& kw,
    double eps, torch::Tensor const& table, torch::Tensor const& seq_lens, int64_t page_table_ptr, int64_t max_pages,
    int64_t pool_ptr, torch::Tensor const& base, int64_t flags_ptr, bool pdl)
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
    C10_CUDA_CHECK(cudaLaunchKernelEx(&cfg, qk_rope_kv12<WARPS, NORM>, (B const*) qkv.data_ptr(),
        (B*) q_out.data_ptr(), NORM ? (B const*) qw.data_ptr() : nullptr, NORM ? (B const*) kw.data_ptr() : nullptr,
        (float2 const*) table.data_ptr(), (int const*) seq_lens.data_ptr(), (int const*) page_table_ptr,
        (int) max_pages, (uint8_t*) pool_ptr, (int const*) base.data_ptr(), (uint8_t*) flags_ptr, m, (float) eps));
}
}  // namespace

static void common_checks(torch::Tensor const& qkv, torch::Tensor const& q_out, torch::Tensor const& table,
    torch::Tensor const& seq_lens, torch::Tensor const& base, int64_t pool_ptr, int64_t flags_ptr)
{
    TORCH_CHECK(qkv.is_cuda() && qkv.scalar_type() == at::kBFloat16 && qkv.dim() == 2 && qkv.size(1) == 6144
        && qkv.is_contiguous(), "qkv [M, 6144] bf16 contiguous");
    TORCH_CHECK(q_out.is_contiguous() && q_out.scalar_type() == at::kBFloat16 && q_out.numel() == qkv.size(0) * 4096);
    TORCH_CHECK(table.scalar_type() == at::kFloat && table.is_contiguous() && table.numel() % 128 == 0);
    TORCH_CHECK(seq_lens.scalar_type() == at::kInt && seq_lens.numel() >= qkv.size(0));
    TORCH_CHECK(base.scalar_type() == at::kInt && base.is_contiguous() && base.numel() == 16 && base.is_cuda(),
        "base [8, 2] int32 cuda");
    TORCH_CHECK(pool_ptr != 0 && pool_ptr % 256 == 0 && flags_ptr != 0, "bad pool / flags pointer");
}

// Engine entry (decode): q_out [m, 32, 128]; page_table_ptr = &kv_cache_block_offsets[pool, seq_offset, 0, 0];
// pool_ptr = the layer's pool base (page p at pool_ptr + p * 64 KB); base = this layer's [8, 2] exponent bases;
// flags_ptr = this layer's mode-byte table (byte (p * 8 + head) * 2 + half for page p).
void fused12_into(torch::Tensor qkv, torch::Tensor q_out, torch::Tensor qw, torch::Tensor kw, double eps,
    torch::Tensor table, torch::Tensor seq_lens, int64_t page_table_ptr, int64_t max_pages, int64_t pool_ptr,
    torch::Tensor base, int64_t flags_ptr, bool pdl, int64_t warps)
{
    common_checks(qkv, q_out, table, seq_lens, base, pool_ptr, flags_ptr);
    TORCH_CHECK(qw.numel() == 128 && kw.numel() == 128 && qw.scalar_type() == at::kBFloat16
        && kw.scalar_type() == at::kBFloat16 && qw.is_contiguous() && kw.is_contiguous());
    c10::cuda::CUDAGuard guard(qkv.device());
    switch (warps)
    {
    case 4: launch<4, true>(qkv, q_out, qw, kw, eps, table, seq_lens, page_table_ptr, max_pages, pool_ptr, base, flags_ptr, pdl); break;
    default: TORCH_CHECK(false, "warps must be 4");
    }
}

// Same without the QK RMSNorm (qkv already normed): generation tokens of mixed batches.
void rope_kv12_into(torch::Tensor qkv, torch::Tensor q_out, torch::Tensor table, torch::Tensor seq_lens,
    int64_t page_table_ptr, int64_t max_pages, int64_t pool_ptr, torch::Tensor base, int64_t flags_ptr, bool pdl)
{
    common_checks(qkv, q_out, table, seq_lens, base, pool_ptr, flags_ptr);
    c10::cuda::CUDAGuard guard(qkv.device());
    launch<4, false>(qkv, q_out, qkv, qkv, 0.0, table, seq_lens, page_table_ptr, max_pages, pool_ptr, base, flags_ptr, pdl);
}

// Context encoder: qkv [T, 6144] post-RoPE packed context tokens; jobs [n, 2] int32 (sequence, half index);
// cu [nseq + 1] int32 token offsets; page_table_ptr = &kv_cache_block_offsets[pool, 0, 0, 0] (context sequences
// first); positions start at 0 (no cached prefix).
void kv12_ctx_encode_into(torch::Tensor qkv, torch::Tensor jobs, torch::Tensor cu, int64_t page_table_ptr,
    int64_t max_pages, int64_t pool_ptr, torch::Tensor base, int64_t flags_ptr)
{
    TORCH_CHECK(qkv.is_cuda() && qkv.scalar_type() == at::kBFloat16 && qkv.dim() == 2 && qkv.size(1) == 6144
        && qkv.is_contiguous(), "qkv [T, 6144] bf16 contiguous");
    TORCH_CHECK(jobs.is_cuda() && jobs.scalar_type() == at::kInt && jobs.is_contiguous() && jobs.dim() == 2
        && jobs.size(1) == 2);
    TORCH_CHECK(cu.is_cuda() && cu.scalar_type() == at::kInt && cu.is_contiguous());
    TORCH_CHECK(base.scalar_type() == at::kInt && base.is_contiguous() && base.numel() == 16 && base.is_cuda());
    TORCH_CHECK(pool_ptr != 0 && pool_ptr % 256 == 0 && flags_ptr != 0, "bad pool / flags pointer");
    int const n = jobs.size(0);
    if (!n) return;
    c10::cuda::CUDAGuard guard(qkv.device());
    kv12_ctx_encode<<<n, 256, 0, at::cuda::getCurrentCUDAStream()>>>((B const*) qkv.data_ptr(),
        jobs.data_ptr<int>(), cu.data_ptr<int>(), (int const*) page_table_ptr, (int) max_pages, (uint8_t*) pool_ptr,
        base.data_ptr<int>(), (uint8_t*) flags_ptr);
    C10_CUDA_CHECK(cudaGetLastError());
}

std::vector<torch::Tensor> run(torch::Tensor qkv, torch::Tensor qw, torch::Tensor kw, double eps, torch::Tensor table,
    torch::Tensor seq_lens, torch::Tensor page_table, torch::Tensor pool, torch::Tensor base, torch::Tensor flags,
    bool pdl)
{
    TORCH_CHECK(page_table.dim() == 3 && page_table.size(1) == 2 && page_table.is_contiguous()
        && page_table.scalar_type() == at::kInt);
    TORCH_CHECK(pool.scalar_type() == at::kByte && flags.scalar_type() == at::kByte
        && flags.numel() * 4096 >= pool.numel(), "pool uint8, flags uint8 (16 per 64 KB page)");
    auto q_out = torch::empty({qkv.size(0), 32, 128}, qkv.options());
    fused12_into(qkv, q_out, qw, kw, eps, table, seq_lens, (int64_t) page_table.data_ptr(), page_table.size(2),
        (int64_t) pool.data_ptr(), base, (int64_t) flags.data_ptr(), pdl, 4);
    return {q_out, pool, flags};
}
"""
CPP_SRC = ("void fused12_into(torch::Tensor qkv, torch::Tensor q_out, torch::Tensor qw, torch::Tensor kw, double eps, "
           "torch::Tensor table, torch::Tensor seq_lens, int64_t page_table_ptr, int64_t max_pages, int64_t pool_ptr, "
           "torch::Tensor base, int64_t flags_ptr, bool pdl, int64_t warps);\n"
           "void rope_kv12_into(torch::Tensor qkv, torch::Tensor q_out, torch::Tensor table, torch::Tensor seq_lens, "
           "int64_t page_table_ptr, int64_t max_pages, int64_t pool_ptr, torch::Tensor base, int64_t flags_ptr, "
           "bool pdl);\n"
           "void kv12_ctx_encode_into(torch::Tensor qkv, torch::Tensor jobs, torch::Tensor cu, int64_t page_table_ptr, "
           "int64_t max_pages, int64_t pool_ptr, torch::Tensor base, int64_t flags_ptr);\n"
           "std::vector<torch::Tensor> run(torch::Tensor qkv, torch::Tensor qw, torch::Tensor kw, double eps, "
           "torch::Tensor table, torch::Tensor seq_lens, torch::Tensor page_table, torch::Tensor pool, "
           "torch::Tensor base, torch::Tensor flags, bool pdl);")
FUNCTIONS = ["fused12_into", "rope_kv12_into", "kv12_ctx_encode_into", "run"]
_ext = cuda.load("qk_rope_kv12_fused12c", CUDA_SRC, CPP_SRC, FUNCTIONS)
PDL = os.environ.get("QRK_PDL", "0") == "1"


def kernel_fn(i):
    pool = i["kv_pool12"]
    flags = i["kv_flags"]
    return _ext.run(i["qkv"], i["qw"], i["kw"], i["eps"], i["table"], i["seq_lens"], i["page_table"], pool,
                    i["kv_base"], flags, PDL)
