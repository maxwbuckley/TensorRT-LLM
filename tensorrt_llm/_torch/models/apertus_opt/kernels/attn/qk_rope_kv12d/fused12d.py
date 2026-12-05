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
# Vendored from ApertusBench origin/agent/claude-attn:kbench/problems/qk_rope_kv12d/fused12d.py (sha256 fa23f21e4875).
"""fused12d (claude-attn t16): fused12 (qk-norm + RoPE + KV append) and the context encoder for the dense kv12 v2
cache (format: kv12d.py): 6,656 B (page, head) slots, half hf at + hf * 3,328 = 16 rows x 192 B + X (256 B); one u32
side-table entry per half (mode | spill slot << 16); P bases at base[0:16], W bases at base[16:32].

Decode append (a half warp per K or V row; lane l holds values 8l..8l+7):
  P half: pack against base; escapes appended to X's list while count + new <= 63 (as fused12, cap 63).
      Row 0 of a half starts it fresh (count and entry stored, not read; if the old entry held a spill slot, it is
      freed first).
  P overflow: rows 0..rih-1 are decoded (packed + escapes) into registers; if every value of those rows and the
      new one fits the W window (exponent field 0 or in (wb, wb + 31]) the half converts to W in place (rows
      rewritten with 5-bit codes, hi bits in X); otherwise it moves to a spill slot (all rows raw).
  W half: the row is appended in W if it fits, otherwise the half moves to a spill slot (rows decoded first).
  S half: the row is stored raw in the half's spill slot.
  Spill slots: a bitmap allocator (meta[16 ..], atomics, lane 0); exhaustion stores entry mode 3 and counts it in
  meta[0], which the engine checks every step (fail closed). meta[1..6]: allocs, frees, decode P->W, decode ->S,
  context W halves, context S halves.
Context encoder (one CTA per (sequence, 16 positions), 16 half warps = 8 KV heads x K|V): whole halves, P if
<= 63 escapes, else W if every value fits, else S; frees the slot an S entry held before.
NORM=false entry (rope_kv12d_into) for the generation part of mixed batches, as fused12's rope_kv12_into.

Base kernel (fused12):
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

constexpr int SLOTB = 6656, HALFB = 3328;
constexpr uint32_t MAXESC = 63u;

// 8 values -> W fields (sign|mantissa bytes, low code nibbles, hi code bits); fit = all representable in W
__device__ __forceinline__ void kv12_packw(uint4 const& d, int wb, uint32_t& a0, uint32_t& a1, uint32_t& nib,
                                           uint32_t& hb, bool& fit)
{
    uint32_t const w[4] = {d.x, d.y, d.z, d.w};
    a0 = a1 = nib = hb = 0u;
    fit = true;
#pragma unroll
    for (int i = 0; i < 8; i++)
    {
        uint32_t const bits = (w[i >> 1] >> (16 * (i & 1))) & 0xFFFFu;
        int const e = static_cast<int>((bits >> 7) & 0xFFu);
        int const c = e - wb;
        bool const ok = e == 0 || static_cast<unsigned>(c - 1) < 31u;
        uint32_t const code = (e == 0 || !ok) ? 0u : static_cast<uint32_t>(c);
        fit = fit && ok;
        uint32_t const a = ((bits >> 8) & 0x80u) | (bits & 0x7Fu);
        if (i < 4) a0 |= a << (8 * i);
        else a1 |= a << (8 * (i - 4));
        nib |= (code & 15u) << (4 * i);
        hb |= (code >> 4) << i;
    }
}

__device__ __forceinline__ bool kv12_wfit(uint4 const& d, int wb)
{
    uint32_t a0, a1, nib, hb;
    bool fit;
    kv12_packw(d, wb, a0, a1, nib, hb, fit);
    return fit;
}

// packed row fields (sign|mantissa uint2, nibbles) + exponent base -> 8 bf16 values (escaped values not patched)
__device__ __forceinline__ uint4 kv12_unpackp(uint2 a, uint32_t n, int base)
{
    uint32_t const b2 = ((static_cast<uint32_t>(base) | (static_cast<uint32_t>(base) << 16)) << 7);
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

__device__ __forceinline__ uint4 kv12_unpackw(uint2 a, uint32_t n, uint32_t hb, int wb)
{
    uint4 d = kv12_unpackp(a, n, wb);
    uint32_t* w = reinterpret_cast<uint32_t*>(&d);
#pragma unroll
    for (int i = 0; i < 8; ++i)
    {
        int const sh = 16 * (i & 1);
        uint32_t const val = (w[i >> 1] >> sh) & 0xFFFFu;
        uint32_t e = (val >> 7) & 0xFFu;
        e = ((hb >> i) & 1u) ? e + 16u : (e == static_cast<uint32_t>(wb) ? 0u : e);
        w[i >> 1] = (w[i >> 1] & ~(0xFFFFu << sh)) | (((val & 0x807Fu) | (e << 7)) << sh);
    }
    return d;
}

__device__ __forceinline__ void put_w(uint8_t* H, int r, int lane, uint4 const& d, int wb)
{
    uint32_t a0, a1, nib, hb;
    bool fit;
    kv12_packw(d, wb, a0, a1, nib, hb, fit);
    *reinterpret_cast<uint2*>(H + r * 192 + 8 * lane) = make_uint2(a0, a1);
    *reinterpret_cast<uint32_t*>(H + r * 192 + 128 + 4 * lane) = nib;
    H[3072 + r * 16 + lane] = static_cast<uint8_t>(hb);
}

// meta: [0] lost (spill pool exhausted), [1] allocs, [2] frees, [3] decode P->W, [4] decode ->S, [5] ctx W halves,
// [6] ctx S halves; bitmap of spill_n slots from meta[16]
__device__ int spill_alloc(uint32_t* meta, int spill_n, uint32_t hint)
{
    uint32_t* bm = meta + 16;
    int const nw = spill_n >> 5;
    for (int i = 0; i < nw; ++i)
    {
        int const w = static_cast<int>((hint + static_cast<uint32_t>(i)) % static_cast<uint32_t>(nw));
        uint32_t cur = atomicOr(bm + w, 0u);
        while (~cur)
        {
            int const b = __ffs(~cur) - 1;
            uint32_t const old = atomicOr(bm + w, 1u << b);
            if (!(old & (1u << b)))
            {
                atomicAdd(meta + 1, 1u);
                return w * 32 + b;
            }
            cur = old | (1u << b);
        }
    }
    atomicAdd(meta, 1u);
    return -1;
}

__device__ __forceinline__ void spill_free(uint32_t* meta, int spill_n, uint32_t slot)
{
    if (slot >= static_cast<uint32_t>(spill_n)) return;
    atomicAnd(meta + 16 + (slot >> 5), ~(1u << (slot & 31u)));
    atomicAdd(meta + 2, 1u);
}

struct Spill
{
    uint8_t* pool;
    uint32_t* meta;
    int n;
};

// rows 0..nr-1 of a half (prev[], this lane's columns) -> a fresh spill slot; called by all 16 lanes
__device__ __forceinline__ void to_spill(uint4 const* prev, int nr, int lane, unsigned gmask, uint8_t* H,
                                         uint32_t* ent, Spill const& sp, int stat)
{
    int sl = 0;
    if (lane == 0)
    {
        sl = spill_alloc(sp.meta, sp.n, static_cast<uint32_t>(reinterpret_cast<size_t>(H) >> 8) * 2654435761u);
        if (sl >= 0) atomicAdd(sp.meta + stat, 1u);
    }
    sl = __shfl_sync(gmask, sl, 0, 16);
    if (sl < 0)
    {
        if (lane == 0) *ent = 3u;   // data lost: the engine raises before the next step (meta[0])
        return;
    }
    uint8_t* S = sp.pool + static_cast<size_t>(sl) * 4096;
    for (int r = 0; r < nr; r++) reinterpret_cast<uint4*>(S + r * 256)[lane] = prev[r];
    if (lane == 0) *ent = 2u | (static_cast<uint32_t>(sl) << 16);
}

// append row rih of half hf of a (page, head) slot; called by all 16 lanes of a half warp
__device__ __forceinline__ void kv12_put_row(uint4 const data, int lane, unsigned gmask, uint8_t* slot, int hf,
                                             int rih, int base, int wb, uint32_t* ent, Spill const& sp)
{
    uint8_t* H = slot + hf * HALFB;
    uint32_t* X = reinterpret_cast<uint32_t*>(H + 3072);
    uint32_t const e0 = *ent;   // both loads issued together (they only depend on the page id)
    uint32_t const t0 = *X;
    uint32_t mode, old;
    if (rih == 0)
    {
        if ((e0 & 3u) == 2u && lane == 0) spill_free(sp.meta, sp.n, e0 >> 16);
        mode = 0u;
        old = 0u;
    }
    else
    {
        mode = e0 & 3u;
        if (mode == 3u) mode = 0u;
        old = mode == 0u ? min(t0, MAXESC) : 0u;
    }
    if (mode == 2u)
    {
        uint8_t* S = sp.pool + static_cast<size_t>(min(e0 >> 16, static_cast<uint32_t>(sp.n - 1))) * 4096;
        reinterpret_cast<uint4*>(S + rih * 256)[lane] = data;
        return;
    }
    uint4 prev[16];
    if (mode == 1u)
    {
        if (__all_sync(gmask, kv12_wfit(data, wb)))
        {
            put_w(H, rih, lane, data, wb);
            return;
        }
        for (int r = 0; r < rih; r++)
            prev[r] = kv12_unpackw(*reinterpret_cast<uint2 const*>(H + r * 192 + 8 * lane),
                                   *reinterpret_cast<uint32_t const*>(H + r * 192 + 128 + 4 * lane),
                                   H[3072 + r * 16 + lane], wb);
        prev[rih] = data;
        to_spill(prev, rih + 1, lane, gmask, H, ent, sp, 4);
        return;
    }
    uint32_t a0, a1, nib, esc;
    kv12_pack(data, base, a0, a1, nib, esc);
    int const c = __popc(esc);
    int const incl = seg_scan(c, lane, gmask);
    uint32_t const total = static_cast<uint32_t>(__shfl_sync(gmask, incl, 15, 16));
    if (old + total <= MAXESC)
    {
        uint8_t* row = H + rih * 192;
        *reinterpret_cast<uint2*>(row + 8 * lane) = make_uint2(a0, a1);
        *reinterpret_cast<uint32_t*>(row + 128 + 4 * lane) = nib;
        uint32_t k = old + static_cast<uint32_t>(incl - c);
#pragma unroll
        for (int i = 0; i < 8; i++)
            if ((esc >> i) & 1u) X[1 + k++] = static_cast<uint32_t>(rih * 128 + 8 * lane + i) | (kv12_val(data, i) << 16);
        if (lane == 0)
        {
            *X = old + total;
            if (rih == 0) *ent = 0u;
        }
        return;
    }
    // overflow (rare): decode rows 0..rih-1 (packed + escapes), then W in place if everything fits, else spill
    for (int r = 0; r < rih; r++)
        prev[r] = kv12_unpackp(*reinterpret_cast<uint2 const*>(H + r * 192 + 8 * lane),
                               *reinterpret_cast<uint32_t const*>(H + r * 192 + 128 + 4 * lane), base);
    for (uint32_t j = 0; j < old; j++)
    {
        uint32_t const e = X[1 + j];
        int const r = (e & 0x7FFu) >> 7, col = e & 127u;
        if ((col >> 3) == lane && r < rih)
        {
            uint32_t* pw = reinterpret_cast<uint32_t*>(&prev[r]);
            int const i = col & 7, sh = 16 * (i & 1);
            pw[i >> 1] = (pw[i >> 1] & ~(0xFFFFu << sh)) | ((e >> 16) << sh);
        }
    }
    prev[rih] = data;
    bool fit = true;
    for (int r = 0; r <= rih; r++) fit = fit && kv12_wfit(prev[r], wb);
    if (__all_sync(gmask, fit))
    {
        __syncwarp(gmask);   // every lane has read the escape list before the hi bits overwrite X
        for (int r = 0; r <= rih; r++) put_w(H, r, lane, prev[r], wb);
        if (lane == 0)
        {
            *ent = 1u;
            atomicAdd(sp.meta + 3, 1u);
        }
        return;
    }
    to_spill(prev, rih + 1, lane, gmask, H, ent, sp, 4);
}

template <int WARPS, bool NORM>
__global__ void __launch_bounds__(WARPS * 32) qk_rope_kv12(const B* __restrict__ qkv, B* __restrict__ q_out,
    const B* __restrict__ qw, const B* __restrict__ kw, const float2* __restrict__ table,
    const int* __restrict__ seq_lens, const int* __restrict__ page_table, int max_pages, uint8_t* __restrict__ pool,
    const int* __restrict__ base, uint32_t* __restrict__ flags, Spill sp, int m, float eps)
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
    asm volatile("griddepcontrol.wait;" ::: "memory");
    int const pos = seq_lens[token] - 1;
    uint4 data = reinterpret_cast<const uint4*>(qkv + size_t(token) * 6144 + head * 128)[lane];
    float2 cs[8];
    uint8_t* slot = nullptr;
    uint32_t* flag = nullptr;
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
        slot = pool + (size_t(page) * 8 + kvh) * SLOTB;
        flag = flags + (size_t(page) * 8 + kvh) * 2 + hf;
    }
    if (is_v)
    {
        kv12_put_row(data, lane, gmask, slot, hf, rih, base[kvh * 2 + 1], base[16 + kvh * 2 + 1], flag, sp);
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
        kv12_put_row(data, lane, gmask, slot, hf, rih, base[kvh * 2], base[16 + kvh * 2], flag, sp);
}

// context encoder: one CTA per (sequence, half hs of 16 positions); half warp g = (KV head g >> 1, K|V g & 1)
__global__ void __launch_bounds__(256) kv12_ctx_encode(const B* __restrict__ qkv, const int* __restrict__ jobs,
    const int* __restrict__ cu, const int* __restrict__ page_table, int max_pages, uint8_t* __restrict__ pool,
    const int* __restrict__ base, uint32_t* __restrict__ flags, Spill sp)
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
    uint8_t* H = pool + (size_t(page) * 8 + kvh) * SLOTB + hf * HALFB;
    uint32_t* X = reinterpret_cast<uint32_t*>(H + 3072);
    uint32_t* ent = flags + (size_t(page) * 8 + kvh) * 2 + hf;
    int const bs = base[kvh * 2 + kv], wb = base[16 + kvh * 2 + kv];
    const B* src = qkv + size_t(t0 + hs * 16) * 6144 + 4096 + kv * 1024 + kvh * 128;
    if (lane == 0)
    {
        uint32_t const e0 = *ent;
        if ((e0 & 3u) == 2u) spill_free(sp.meta, sp.n, e0 >> 16);
    }
    int tot = 0;
    bool fit = true;
    for (int r = 0; r < nrows; r++)
    {
        uint4 const d = reinterpret_cast<const uint4*>(src + size_t(r) * 6144)[lane];
        uint32_t a0, a1, nib, esc;
        kv12_pack(d, bs, a0, a1, nib, esc);
        tot += __popc(esc);
        fit = fit && kv12_wfit(d, wb);
    }
#pragma unroll
    for (int off = 1; off < 16; off <<= 1) tot += __shfl_xor_sync(gmask, tot, off, 16);
    if (tot > static_cast<int>(MAXESC))
    {
        if (__all_sync(gmask, fit))
        {
            for (int r = 0; r < nrows; r++)
                put_w(H, r, lane, reinterpret_cast<const uint4*>(src + size_t(r) * 6144)[lane], wb);
            if (lane == 0)
            {
                *ent = 1u;
                atomicAdd(sp.meta + 5, 1u);
            }
            return;
        }
        uint4 rows[16];
        for (int r = 0; r < nrows; r++) rows[r] = reinterpret_cast<const uint4*>(src + size_t(r) * 6144)[lane];
        to_spill(rows, nrows, lane, gmask, H, ent, sp, 6);
        return;
    }
    uint32_t k0 = 0u;
    for (int r = 0; r < nrows; r++)
    {
        uint4 const d = reinterpret_cast<const uint4*>(src + size_t(r) * 6144)[lane];
        uint32_t a0, a1, nib, esc;
        kv12_pack(d, bs, a0, a1, nib, esc);
        uint8_t* row = H + r * 192;
        *reinterpret_cast<uint2*>(row + 8 * lane) = make_uint2(a0, a1);
        *reinterpret_cast<uint32_t*>(row + 128 + 4 * lane) = nib;
        int const c = __popc(esc);
        int const incl = seg_scan(c, lane, gmask);
        uint32_t k = k0 + static_cast<uint32_t>(incl - c);
#pragma unroll
        for (int i = 0; i < 8; i++)
            if ((esc >> i) & 1u) X[1 + k++] = static_cast<uint32_t>(r * 128 + 8 * lane + i) | (kv12_val(d, i) << 16);
        k0 += static_cast<uint32_t>(__shfl_sync(gmask, incl, 15, 16));
    }
    if (lane == 0)
    {
        *X = k0;
        *ent = 0u;
    }
}

template <int WARPS, bool NORM>
void launch(torch::Tensor const& qkv, torch::Tensor const& q_out, torch::Tensor const& qw, torch::Tensor const& kw,
    double eps, torch::Tensor const& table, torch::Tensor const& seq_lens, int64_t page_table_ptr, int64_t max_pages,
    int64_t pool_ptr, torch::Tensor const& base, int64_t flags_ptr, Spill sp, bool pdl)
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
        (int) max_pages, (uint8_t*) pool_ptr, (int const*) base.data_ptr(), (uint32_t*) flags_ptr, sp, m, (float) eps));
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
    TORCH_CHECK(base.scalar_type() == at::kInt && base.is_contiguous() && base.numel() == 32 && base.is_cuda(),
        "base [32] int32 cuda (P bases [8, 2], W bases [8, 2])");
    TORCH_CHECK(pool_ptr != 0 && pool_ptr % 256 == 0 && flags_ptr != 0 && flags_ptr % 4 == 0, "bad pool / flags pointer");
}

static Spill make_spill(int64_t spill_ptr, int64_t meta_ptr, int64_t spill_n)
{
    TORCH_CHECK(spill_ptr != 0 && meta_ptr != 0 && meta_ptr % 4 == 0 && spill_n >= 32 && spill_n % 32 == 0
        && spill_n <= 65536, "bad spill pool / meta / count");
    return Spill{(uint8_t*) spill_ptr, (uint32_t*) meta_ptr, (int) spill_n};
}

// Engine entry (decode): q_out [m, 32, 128]; page_table_ptr = &kv_cache_block_offsets[pool, seq_offset, 0, 0];
// pool_ptr = the layer's pool base (page p at pool_ptr + p * 64 KB); base = this layer's [8, 2] exponent bases;
// flags_ptr = this layer's mode-byte table (byte (p * 8 + head) * 2 + half for page p).
void fused12_into(torch::Tensor qkv, torch::Tensor q_out, torch::Tensor qw, torch::Tensor kw, double eps,
    torch::Tensor table, torch::Tensor seq_lens, int64_t page_table_ptr, int64_t max_pages, int64_t pool_ptr,
    torch::Tensor base, int64_t flags_ptr, int64_t spill_ptr, int64_t meta_ptr, int64_t spill_n, bool pdl, int64_t warps)
{
    common_checks(qkv, q_out, table, seq_lens, base, pool_ptr, flags_ptr);
    TORCH_CHECK(qw.numel() == 128 && kw.numel() == 128 && qw.scalar_type() == at::kBFloat16
        && kw.scalar_type() == at::kBFloat16 && qw.is_contiguous() && kw.is_contiguous());
    c10::cuda::CUDAGuard guard(qkv.device());
    switch (warps)
    {
    case 4: launch<4, true>(qkv, q_out, qw, kw, eps, table, seq_lens, page_table_ptr, max_pages, pool_ptr, base, flags_ptr, make_spill(spill_ptr, meta_ptr, spill_n), pdl); break;
    default: TORCH_CHECK(false, "warps must be 4");
    }
}

// Same without the QK RMSNorm (qkv already normed): generation tokens of mixed batches.
void rope_kv12_into(torch::Tensor qkv, torch::Tensor q_out, torch::Tensor table, torch::Tensor seq_lens,
    int64_t page_table_ptr, int64_t max_pages, int64_t pool_ptr, torch::Tensor base, int64_t flags_ptr, int64_t spill_ptr, int64_t meta_ptr, int64_t spill_n, bool pdl)
{
    common_checks(qkv, q_out, table, seq_lens, base, pool_ptr, flags_ptr);
    c10::cuda::CUDAGuard guard(qkv.device());
    launch<4, false>(qkv, q_out, qkv, qkv, 0.0, table, seq_lens, page_table_ptr, max_pages, pool_ptr, base, flags_ptr, make_spill(spill_ptr, meta_ptr, spill_n), pdl);
}

// Context encoder: qkv [T, 6144] post-RoPE packed context tokens; jobs [n, 2] int32 (sequence, half index);
// cu [nseq + 1] int32 token offsets; page_table_ptr = &kv_cache_block_offsets[pool, 0, 0, 0] (context sequences
// first); positions start at 0 (no cached prefix).
void kv12_ctx_encode_into(torch::Tensor qkv, torch::Tensor jobs, torch::Tensor cu, int64_t page_table_ptr,
    int64_t max_pages, int64_t pool_ptr, torch::Tensor base, int64_t flags_ptr, int64_t spill_ptr, int64_t meta_ptr,
    int64_t spill_n)
{
    TORCH_CHECK(qkv.is_cuda() && qkv.scalar_type() == at::kBFloat16 && qkv.dim() == 2 && qkv.size(1) == 6144
        && qkv.is_contiguous(), "qkv [T, 6144] bf16 contiguous");
    TORCH_CHECK(jobs.is_cuda() && jobs.scalar_type() == at::kInt && jobs.is_contiguous() && jobs.dim() == 2
        && jobs.size(1) == 2);
    TORCH_CHECK(cu.is_cuda() && cu.scalar_type() == at::kInt && cu.is_contiguous());
    TORCH_CHECK(base.scalar_type() == at::kInt && base.is_contiguous() && base.numel() == 32 && base.is_cuda());
    TORCH_CHECK(pool_ptr != 0 && pool_ptr % 256 == 0 && flags_ptr != 0 && flags_ptr % 4 == 0, "bad pool / flags pointer");
    Spill const sp = make_spill(spill_ptr, meta_ptr, spill_n);
    int const n = jobs.size(0);
    if (!n) return;
    c10::cuda::CUDAGuard guard(qkv.device());
    kv12_ctx_encode<<<n, 256, 0, at::cuda::getCurrentCUDAStream()>>>((B const*) qkv.data_ptr(),
        jobs.data_ptr<int>(), cu.data_ptr<int>(), (int const*) page_table_ptr, (int) max_pages, (uint8_t*) pool_ptr,
        base.data_ptr<int>(), (uint32_t*) flags_ptr, sp);
    C10_CUDA_CHECK(cudaGetLastError());
}

std::vector<torch::Tensor> run(torch::Tensor qkv, torch::Tensor qw, torch::Tensor kw, double eps, torch::Tensor table,
    torch::Tensor seq_lens, torch::Tensor page_table, torch::Tensor pool, torch::Tensor base, torch::Tensor flags,
    torch::Tensor spill, torch::Tensor meta, bool pdl)
{
    TORCH_CHECK(page_table.dim() == 3 && page_table.size(1) == 2 && page_table.is_contiguous()
        && page_table.scalar_type() == at::kInt);
    TORCH_CHECK(pool.scalar_type() == at::kByte && flags.scalar_type() == at::kInt && pool.numel() % 53248 == 0
        && flags.numel() * 3328 >= pool.numel(), "pool uint8 [pages, 8, 6656], flags int32 (16 per page)");
    TORCH_CHECK(spill.scalar_type() == at::kByte && spill.numel() % 4096 == 0 && meta.scalar_type() == at::kInt
        && meta.numel() >= 16 + spill.numel() / 4096 / 32);
    auto q_out = torch::empty({qkv.size(0), 32, 128}, qkv.options());
    fused12_into(qkv, q_out, qw, kw, eps, table, seq_lens, (int64_t) page_table.data_ptr(), page_table.size(2),
        (int64_t) pool.data_ptr(), base, (int64_t) flags.data_ptr(), (int64_t) spill.data_ptr(), (int64_t) meta.data_ptr(),
        spill.numel() / 4096, pdl, 4);
    return {q_out, pool, flags, spill, meta};
}

void ctx_run(torch::Tensor qkv, torch::Tensor jobs, torch::Tensor cu, torch::Tensor page_table, torch::Tensor pool,
    torch::Tensor base, torch::Tensor flags, torch::Tensor spill, torch::Tensor meta)
{
    kv12_ctx_encode_into(qkv, jobs, cu, (int64_t) page_table.data_ptr(), page_table.size(2), (int64_t) pool.data_ptr(),
        base, (int64_t) flags.data_ptr(), (int64_t) spill.data_ptr(), (int64_t) meta.data_ptr(), spill.numel() / 4096);
}
"""
CPP_SRC = ("void fused12_into(torch::Tensor qkv, torch::Tensor q_out, torch::Tensor qw, torch::Tensor kw, double eps, "
           "torch::Tensor table, torch::Tensor seq_lens, int64_t page_table_ptr, int64_t max_pages, int64_t pool_ptr, "
           "torch::Tensor base, int64_t flags_ptr, int64_t spill_ptr, int64_t meta_ptr, int64_t spill_n, bool pdl, "
           "int64_t warps);\n"
           "void rope_kv12_into(torch::Tensor qkv, torch::Tensor q_out, torch::Tensor table, torch::Tensor seq_lens, "
           "int64_t page_table_ptr, int64_t max_pages, int64_t pool_ptr, torch::Tensor base, int64_t flags_ptr, "
           "int64_t spill_ptr, int64_t meta_ptr, int64_t spill_n, bool pdl);\n"
           "void kv12_ctx_encode_into(torch::Tensor qkv, torch::Tensor jobs, torch::Tensor cu, int64_t page_table_ptr, "
           "int64_t max_pages, int64_t pool_ptr, torch::Tensor base, int64_t flags_ptr, int64_t spill_ptr, "
           "int64_t meta_ptr, int64_t spill_n);\n"
           "std::vector<torch::Tensor> run(torch::Tensor qkv, torch::Tensor qw, torch::Tensor kw, double eps, "
           "torch::Tensor table, torch::Tensor seq_lens, torch::Tensor page_table, torch::Tensor pool, "
           "torch::Tensor base, torch::Tensor flags, torch::Tensor spill, torch::Tensor meta, bool pdl);\n"
           "void ctx_run(torch::Tensor qkv, torch::Tensor jobs, torch::Tensor cu, torch::Tensor page_table, "
           "torch::Tensor pool, torch::Tensor base, torch::Tensor flags, torch::Tensor spill, torch::Tensor meta);")
FUNCTIONS = ["fused12_into", "rope_kv12_into", "kv12_ctx_encode_into", "run", "ctx_run"]
_ext = cuda.load("qk_rope_kv12_fused12d", CUDA_SRC, CPP_SRC, FUNCTIONS)
PDL = os.environ.get("QRK_PDL", "0") == "1"


def kernel_fn(i):
    return _ext.run(i["qkv"], i["qw"], i["kw"], i["eps"], i["table"], i["seq_lens"], i["page_table"], i["kv_poold"],
                    i["kv_based"], i["kv_ents"], i["kv_spill"], i["kv_meta"], PDL)
