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
# Vendored from ApertusBench origin/agent/claude-attn:kbench/problems/kv12_spec/spec12.py (sha256 3135a93bd585).
"""kv12_spec (claude-attn t19): the dense kv12 decode writer for linear speculative verify steps (1 + k tokens per
request, SADecodingConfig), spec12_into.

fused12d's qk_rope_kv12 appends one row per sequence; its half state (P escape count) assumes rows only ever grow.
Under speculation a verify step writes rows past..past+k, the verifier accepts some, and the next step rewrites the
rejected positions: a P half would keep the rejected rows' escape entries, and a stale entry for (row, column)
would overwrite the rewritten value at decode. This kernel (a) handles a request's 1 + k rows in order inside one half
warp per (request, head), so rows of one half are appended sequentially, and (b) before writing row rih > 0 of a P
half, truncates the escape list to the entries of rows < rih (kv12_truncate: entries are appended in row order, so
they are a prefix). W and S halves rewrite the row in place; a half that a rejected row converted to W or S stays
lossless. Device code otherwise verbatim from qk_rope_kv12d/fused12d.py (pack / unpack / put_row / spill, norm and
RoPE arithmetic), so a step without rejections writes exactly the bytes fused12d would, row by row.
"""
from kbench import cuda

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

// t19: rewriting row rih of a P half drops the escape entries of rows >= rih (rows a speculative step wrote and the
// verifier rejected; they are rewritten now). Entries are appended in row order, so the kept ones are a prefix.
__device__ __forceinline__ void kv12_truncate(uint8_t* slot, int hf, int rih, uint32_t* ent, int lane, unsigned gmask)
{
    if (rih == 0) return;   // the writer starts the half fresh
    uint32_t const e0 = *ent;
    if ((e0 & 3u) != 0u) return;   // W / S rows are rewritten in place; mode 3 (lost) raises in the engine
    uint32_t* X = reinterpret_cast<uint32_t*>(slot + hf * HALFB + 3072);
    uint32_t const n = min(*X, MAXESC);
    int c = 0;
    for (uint32_t k = lane; k < n; k += 16) c += (((X[1 + k] & 0x7FFu) >> 7) < static_cast<uint32_t>(rih)) ? 1 : 0;
#pragma unroll
    for (int off = 1; off < 16; off <<= 1) c += __shfl_xor_sync(gmask, c, off, 16);
    __syncwarp(gmask);
    if (lane == 0 && static_cast<uint32_t>(c) != n) *X = static_cast<uint32_t>(c);
    __syncwarp(gmask);
}

// one half warp per (request, head of 48): the request's Q tokens (rows req * Q + j, positions seq_lens[req] - Q + j)
// in order, so rows of one half are appended sequentially; norm / RoPE / encode as qk_rope_kv12 (verbatim).
template <int WARPS, bool NORM>
__global__ void __launch_bounds__(WARPS * 32) qk_rope_kv12s(const B* __restrict__ qkv, B* __restrict__ q_out,
    const B* __restrict__ qw, const B* __restrict__ kw, const float2* __restrict__ table,
    const int* __restrict__ seq_lens, const int* __restrict__ page_table, int max_pages, uint8_t* __restrict__ pool,
    const int* __restrict__ base, uint32_t* __restrict__ flags, Spill sp, int nreq, int Q, float eps)
{
    asm volatile("griddepcontrol.launch_dependents;");
    int const lane = threadIdx.x % 16;
    unsigned const gmask = 0xFFFFu << (threadIdx.x & 16);
    int const job = (blockIdx.x * blockDim.x + threadIdx.x) / 16;
    if (job >= nreq * 48) return;  // nreq * 48 is even: whole warps leave together
    int const req = job / 48, head = job % 48;
    bool const is_q = head < 32, is_v = head >= 40;
    int const kvh = is_v ? head - 40 : head - 32;
    uint4 weights{};
    if (NORM && !is_v) weights = reinterpret_cast<const uint4*>(is_q ? qw : kw)[lane];  // static parameters
    asm volatile("griddepcontrol.wait;" ::: "memory");
    int const pos0 = seq_lens[req] - Q;
    for (int j = 0; j < Q; ++j)
    {
        int const token = req * Q + j, pos = pos0 + j;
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
            int const page = page_table[(size_t(req) * 2 + (is_v ? 1 : 0)) * max_pages + (pos >> 5)] & 0x7fffffff;
            slot = pool + (size_t(page) * 8 + kvh) * SLOTB;
            flag = flags + (size_t(page) * 8 + kvh) * 2 + hf;
        }
        if (is_v)
        {
            kv12_truncate(slot, hf, rih, flag, lane, gmask);
            kv12_put_row(data, lane, gmask, slot, hf, rih, base[kvh * 2 + 1], base[16 + kvh * 2 + 1], flag, sp);
            __syncwarp(gmask);
            continue;
        }
        B* v = reinterpret_cast<B*>(&data);
        if (NORM)
        {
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
        {
            kv12_truncate(slot, hf, rih, flag, lane, gmask);
            kv12_put_row(data, lane, gmask, slot, hf, rih, base[kvh * 2], base[16 + kvh * 2], flag, sp);
            __syncwarp(gmask);
        }
    }
}

template <bool NORM>
void launch_s(torch::Tensor const& qkv, torch::Tensor const& q_out, torch::Tensor const& qw, torch::Tensor const& kw,
    double eps, torch::Tensor const& table, torch::Tensor const& seq_lens, int64_t page_table_ptr, int64_t max_pages,
    int64_t pool_ptr, torch::Tensor const& base, int64_t flags_ptr, Spill sp, int nreq, int Q, bool pdl)
{
    if (!nreq) return;
    cudaLaunchConfig_t cfg{};
    cfg.gridDim = dim3((nreq * 48 + 4 * 2 - 1) / (4 * 2));
    cfg.blockDim = dim3(4 * 32);
    cfg.dynamicSmemBytes = 0;
    cfg.stream = at::cuda::getCurrentCUDAStream();
    cudaLaunchAttribute attr[1];
    attr[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
    attr[0].val.programmaticStreamSerializationAllowed = pdl ? 1 : 0;
    cfg.attrs = attr;
    cfg.numAttrs = 1;
    C10_CUDA_CHECK(cudaLaunchKernelEx(&cfg, qk_rope_kv12s<4, NORM>, (B const*) qkv.data_ptr(),
        (B*) q_out.data_ptr(), NORM ? (B const*) qw.data_ptr() : nullptr, NORM ? (B const*) kw.data_ptr() : nullptr,
        (float2 const*) table.data_ptr(), (int const*) seq_lens.data_ptr(), (int const*) page_table_ptr,
        (int) max_pages, (uint8_t*) pool_ptr, (int const*) base.data_ptr(), (uint32_t*) flags_ptr, sp, nreq, Q,
        (float) eps));
}
}  // namespace

// Engine entry (speculative verify step): qkv [nreq * Q, 6144] (request-major), q_out [nreq * Q, 32, 128],
// seq_lens [nreq] = KV length including the Q new tokens (device), page_table_ptr = the requests' block tables
// [nreq, 2, max_pages]; norm = false: qkv already normed (generation part of a mixed batch).
void spec12_into(torch::Tensor qkv, torch::Tensor q_out, torch::Tensor qw, torch::Tensor kw, double eps,
    torch::Tensor table, torch::Tensor seq_lens, int64_t page_table_ptr, int64_t max_pages, int64_t pool_ptr,
    torch::Tensor base, int64_t flags_ptr, int64_t spill_ptr, int64_t meta_ptr, int64_t spill_n, int64_t Q, bool norm,
    bool pdl)
{
    TORCH_CHECK(qkv.is_cuda() && qkv.scalar_type() == at::kBFloat16 && qkv.dim() == 2 && qkv.size(1) == 6144
        && qkv.is_contiguous(), "qkv [M, 6144] bf16 contiguous");
    TORCH_CHECK(Q >= 1 && Q <= 16 && qkv.size(0) % Q == 0, "Q");
    int const nreq = qkv.size(0) / Q;
    TORCH_CHECK(q_out.is_contiguous() && q_out.scalar_type() == at::kBFloat16 && q_out.numel() == qkv.size(0) * 4096);
    TORCH_CHECK(table.scalar_type() == at::kFloat && table.is_contiguous() && table.numel() % 128 == 0);
    TORCH_CHECK(seq_lens.scalar_type() == at::kInt && seq_lens.numel() >= nreq && seq_lens.is_cuda());
    TORCH_CHECK(base.scalar_type() == at::kInt && base.is_contiguous() && base.numel() == 32 && base.is_cuda());
    TORCH_CHECK(pool_ptr != 0 && pool_ptr % 256 == 0 && flags_ptr != 0 && flags_ptr % 4 == 0, "bad pool / flags");
    TORCH_CHECK(spill_ptr != 0 && meta_ptr != 0 && meta_ptr % 4 == 0 && spill_n >= 32 && spill_n % 32 == 0
        && spill_n <= 65536, "bad spill pool / meta / count");
    Spill const sp{(uint8_t*) spill_ptr, (uint32_t*) meta_ptr, (int) spill_n};
    if (norm)
        TORCH_CHECK(qw.numel() == 128 && kw.numel() == 128 && qw.scalar_type() == at::kBFloat16
            && kw.scalar_type() == at::kBFloat16 && qw.is_contiguous() && kw.is_contiguous());
    c10::cuda::CUDAGuard guard(qkv.device());
    if (norm)
        launch_s<true>(qkv, q_out, qw, kw, eps, table, seq_lens, page_table_ptr, max_pages, pool_ptr, base, flags_ptr,
            sp, nreq, (int) Q, pdl);
    else
        launch_s<false>(qkv, q_out, qkv, qkv, 0.0, table, seq_lens, page_table_ptr, max_pages, pool_ptr, base,
            flags_ptr, sp, nreq, (int) Q, pdl);
}
"""

CPP_SRC = ("void spec12_into(torch::Tensor qkv, torch::Tensor q_out, torch::Tensor qw, torch::Tensor kw, double eps, "
           "torch::Tensor table, torch::Tensor seq_lens, int64_t page_table_ptr, int64_t max_pages, int64_t pool_ptr, "
           "torch::Tensor base, int64_t flags_ptr, int64_t spill_ptr, int64_t meta_ptr, int64_t spill_n, int64_t Q, "
           "bool norm, bool pdl);")
FUNCTIONS = ["spec12_into"]

_ext = cuda.load("kv12_spec12", CUDA_SRC, CPP_SRC, FUNCTIONS)


def kernel_fn(inputs):
    """problem.py: the verify-step sequence (writes with rewinds) on copies of the cache state; only top-level input
    tensors are read (kbench replays the captured graph on another seed's tensors)."""
    import torch
    i = inputs
    p, e, sp, me = i["pool"].clone(), i["ents"].clone(), i["spill"].clone(), i["meta"].clone()
    B, qs, off = i["B"], [], 0
    for s, q in enumerate(i["steps"]):
        x = i["qkv_all"][off * B:(off + q) * B]
        qo = torch.empty(B * q, 32, 128, dtype=torch.bfloat16, device=x.device)
        _ext.spec12_into(x, qo, i["qw"], i["kw"], i["eps"], i["table"], i["sl_all"][s * B:(s + 1) * B], i["pt"].data_ptr(),
                         i["maxp"], p.data_ptr(), i["base"], e.data_ptr(), sp.data_ptr(), me.data_ptr(), sp.size(0), q,
                         True, False)
        qs.append(qo)
        off += q
    return {"q": qs, "pool": p, "ents": e, "spill": sp, "meta": me}
