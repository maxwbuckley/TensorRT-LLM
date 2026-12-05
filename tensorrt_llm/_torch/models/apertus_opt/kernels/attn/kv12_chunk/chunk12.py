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
# Vendored from ApertusBench origin/agent/claude-attn:kbench/problems/kv12_chunk/chunk12.py (sha256 f69de3551f44).
"""Chunked prefill over a kv12 cache (claude-attn t19): gather (decode the cached prefix, copy the chunk) + fa2c.

A context chunk of a sequence covers positions [p, L): p = tokens already in the KV cache (earlier chunks), L = the
sequence's KV length after this chunk. Two kernels:

  kv12c_gather: builds a contiguous bf16 K/V buffer kvbuf [sum L, 2048] (per token 8 K heads then 8 V heads) for the
      step's context sequences. One CTA per (sequence, half of 16 positions), 16 half warps = 8 KV heads x K|V, as
      kv12_ctx_encode. A half below p is decoded from the paged kv12 cache (template DENSE: kv12 v2 dense, modes
      P / W / S, u32 side table; or kv12 v1, packed / raw, mode bytes); a half at or above p is copied from the
      chunk's post-RoPE packed qkv, row by row (a half may be part prefix, part chunk; the kv12 engine path still
      requires p % 32 == 0 because its encoder writes whole halves). Layout 2 reads TRT-LLM's bf16 pages (the native
      cache: fa2_prefill's chunked path). Decoding uses the
      device functions of the pinned writer (kv12_unpackp / kv12_unpackw, copied verbatim from fused12d.py) and
      the reference decoder's rules (kv12d.decode_halves: P count clamped to 63 (v1: 255), index bits 0x7FF, spill
      slot modulo the pool size, mode 3 read as P).
  fa2c: fa2ws (attn_prefill/var/ws_m128_n64_s2_b1_qs_inj.py, promoted, decision 5d3d) with Q taken from the chunk's
      packed qkv (cu_q) and K/V from kvbuf (cu_kv); query row i of a chunk sits at absolute position off + i,
      off = L - n. KV tiles stay at absolute multiples of BN, the mask compares absolute positions, and a KV tile
      that is fully masked for a row is an exact no-op on that row (alpha = 1, p = 0), so every output row is
      bit-identical to fa2ws over the whole unchunked sequence, whatever the chunking (contract of problem.py).
      Device code otherwise unchanged (same MMAs, same online softmax, same epilogue).
"""

from kbench import cuda

BM, BN, STAGES, MIN_BLOCKS, Q_SMEM = 128, 64, 2, 1, 1

CUDA_SRC = r"""
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <cuda.h>
#include <cuda_bf16.h>
#include <cstdint>

namespace {
using B = __nv_bfloat16;

// ------------------------------------------------------------------ kv12 decode (verbatim from fused12d.py)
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

// kvbuf row stride (elements): 8 K heads then 8 V heads of 128
constexpr int KVROW = 2048, QROW = 6144;

// one CTA per job (sequence, half hs); half warp g = (KV head g >> 1, K|V g & 1). Rows of the half below p are read
// from the cache (LAYOUT 0: kv12 v1, 1: kv12 v2 dense, 2: TRT-LLM's bf16 pages), rows at or above p are copied from
// the chunk's qkv (row granular: a half may be part prefix, part chunk).
template <int LAYOUT>
__global__ void __launch_bounds__(256) kv12c_gather(const B* __restrict__ qkv, const int* __restrict__ jobs,
    const int* __restrict__ cu_q, const int* __restrict__ cu_kv, const int* __restrict__ page_table, int max_pages,
    const uint8_t* __restrict__ pool, const int* __restrict__ base, const void* __restrict__ flags,
    const uint8_t* __restrict__ spill, int spill_n, B* __restrict__ kvbuf)
{
    int const grp = threadIdx.x >> 4, lane = threadIdx.x & 15;
    unsigned const gmask = 0xFFFFu << (threadIdx.x & 16);
    int const kvh = grp >> 1, kv = grp & 1;
    int const seq = jobs[2 * blockIdx.x], hs = jobs[2 * blockIdx.x + 1];
    int const kv0 = cu_kv[seq], L = cu_kv[seq + 1] - kv0;
    int const q0 = cu_q[seq], p = L - (cu_q[seq + 1] - q0);
    int const r0 = hs * 16;
    int const nrows = min(16, L - r0);
    if (nrows <= 0) return;
    int const np = max(0, min(nrows, p - r0));   // rows of this half already in the cache
    B* dst = kvbuf + size_t(kv0 + r0) * KVROW + kv * 1024 + kvh * 128;
    {
        const B* src = qkv + size_t(q0 + r0 - p) * QROW + 4096 + kv * 1024 + kvh * 128;
        for (int r = np; r < nrows; r++)
            reinterpret_cast<uint4*>(dst + size_t(r) * KVROW)[lane] = reinterpret_cast<const uint4*>(src + size_t(r) * QROW)[lane];
    }
    if (np == 0) return;
    int const page = page_table[(size_t(seq) * 2 + kv) * max_pages + (hs >> 1)] & 0x7fffffff;
    int const hf = hs & 1;
    int const bs = base[kvh * 2 + kv];
    uint8_t const* R;
    uint32_t const* X;
    uint32_t mode, cmax;
    if (LAYOUT == 2)
    {
        R = pool + (size_t(page) * 8 + kvh) * 8192 + hf * 4096;
        for (int r = 0; r < np; r++)
            reinterpret_cast<uint4*>(dst + size_t(r) * KVROW)[lane] = reinterpret_cast<const uint4*>(R + r * 256)[lane];
        return;
    }
    if (LAYOUT == 1)
    {
        R = pool + (size_t(page) * 8 + kvh) * 6656 + hf * 3328;
        X = reinterpret_cast<uint32_t const*>(R + 3072);
        uint32_t const e = static_cast<uint32_t const*>(flags)[(size_t(page) * 8 + kvh) * 2 + hf];
        mode = e & 3u;
        cmax = 63u;
        if (mode == 2u)
        {
            uint8_t const* S = spill + size_t((e >> 16) % static_cast<uint32_t>(spill_n)) * 4096;
            for (int r = 0; r < np; r++)
                reinterpret_cast<uint4*>(dst + size_t(r) * KVROW)[lane] = reinterpret_cast<const uint4*>(S + r * 256)[lane];
            return;
        }
        if (mode == 1u)
        {
            int const wb = base[16 + kvh * 2 + kv];
            for (int r = 0; r < np; r++)
            {
                uint2 const a = *reinterpret_cast<uint2 const*>(R + r * 192 + 8 * lane);
                uint32_t const nb = *reinterpret_cast<uint32_t const*>(R + r * 192 + 128 + 4 * lane);
                uint32_t const hb = R[3072 + r * 16 + lane];
                reinterpret_cast<uint4*>(dst + size_t(r) * KVROW)[lane] = kv12_unpackw(a, nb, hb, wb);
            }
            return;
        }
    }
    else
    {
        uint8_t const* slot = pool + (size_t(page) * 8 + kvh) * 8192;
        R = slot + hf * 3072;
        uint8_t const* T8 = slot + 6144 + hf * 1024;
        X = reinterpret_cast<uint32_t const*>(T8);
        mode = static_cast<uint8_t const*>(flags)[(size_t(page) * 8 + kvh) * 2 + hf];
        cmax = 255u;
        if (mode == 1u)
        {
            for (int r = 0; r < np; r++)
            {
                uint8_t const* row = r < 12 ? R + r * 256 : T8 + (r - 12) * 256;
                reinterpret_cast<uint4*>(dst + size_t(r) * KVROW)[lane] = reinterpret_cast<const uint4*>(row)[lane];
            }
            return;
        }
    }
    // packed (P; dense mode 3 is read as P): rows, then the escape entries patched over them
    for (int r = 0; r < np; r++)
    {
        uint2 const a = *reinterpret_cast<uint2 const*>(R + r * 192 + 8 * lane);
        uint32_t const nb = *reinterpret_cast<uint32_t const*>(R + r * 192 + 128 + 4 * lane);
        reinterpret_cast<uint4*>(dst + size_t(r) * KVROW)[lane] = kv12_unpackp(a, nb, bs);
    }
    __syncwarp(gmask);
    uint32_t const cnt = min(X[0], cmax);
    for (uint32_t k = lane; k < cnt; k += 16)
    {
        uint32_t const e = X[1 + k];
        uint32_t const idx = e & 0x7FFu;
        if (static_cast<int>(idx >> 7) < np)
            reinterpret_cast<uint16_t*>(dst)[size_t(idx >> 7) * KVROW + (idx & 127u)] = static_cast<uint16_t>(e >> 16);
    }
}

// ------------------------------------------------------------------ fa2c (fa2ws with a causal offset)
constexpr int H = 32, HKV = 8, D = 128, GRP = H / HKV;
constexpr int NW = BM_ / 16, THREADS = (NW + 1) * 32;
constexpr int TILE_Q = BM_ * D * 2, TILE_KV = BN_ * D * 2;
constexpr int STAGE_BYTES = 2 * TILE_KV;
constexpr int Q_OFF = STAGES_ * STAGE_BYTES;
constexpr int BAR_OFF = Q_OFF + TILE_Q;
constexpr int SMEM = BAR_OFF + (2 * STAGES_ + 1) * 8 + 1024;

template <int ROWS>
__device__ __forceinline__ uint32_t swz(int r, int cc)
{
    return (cc >> 3) * (ROWS * 128) + r * 128 + (((cc & 7) ^ (r & 7)) << 4);
}
__device__ __forceinline__ void bar_init(uint32_t b, int n)
{
    asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;\n" ::"r"(b), "r"(n));
}
__device__ __forceinline__ void bar_expect(uint32_t b, int bytes)
{
    asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\n" ::"r"(b), "r"(bytes) : "memory");
}
__device__ __forceinline__ void bar_arrive(uint32_t b)
{
    asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];\n" ::"r"(b) : "memory");
}
__device__ __forceinline__ void bar_wait(uint32_t b, int parity)
{
    asm volatile(
        "{\n.reg .pred p;\nWAIT_%=:\n"
        "mbarrier.try_wait.parity.shared::cta.b64 p, [%0], %1;\n"
        "@!p bra WAIT_%=;\n}\n" ::"r"(b), "r"(parity) : "memory");
}
__device__ __forceinline__ void tma3(uint32_t dst, CUtensorMap const* map, int c0, int c1, int c2, uint32_t bar)
{
    asm volatile(
        "cp.async.bulk.tensor.3d.shared::cta.global.tile.mbarrier::complete_tx::bytes [%0], [%1, {%2, %3, %4}], [%5];\n"
        ::"r"(dst), "l"(reinterpret_cast<uint64_t>(map)), "r"(c0), "r"(c1), "r"(c2), "r"(bar) : "memory");
}
__device__ __forceinline__ void ldsm4(uint32_t& a, uint32_t& b, uint32_t& c, uint32_t& d, uint32_t addr)
{
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(a), "=r"(b), "=r"(c), "=r"(d) : "r"(addr));
}
__device__ __forceinline__ void ldsm4t(uint32_t& a, uint32_t& b, uint32_t& c, uint32_t& d, uint32_t addr)
{
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(a), "=r"(b), "=r"(c), "=r"(d) : "r"(addr));
}
__device__ __forceinline__ void mma(float* c, uint32_t const* a, uint32_t b0, uint32_t b1)
{
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, "
                 "{%0,%1,%2,%3};\n"
                 : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
__device__ __forceinline__ float ex2(float x)
{
    float y;
    asm("ex2.approx.ftz.f32 %0, %1;\n" : "=f"(y) : "f"(x));
    return y;
}
__device__ __forceinline__ uint32_t pack(float lo, float hi)
{
    __nv_bfloat162 v = __floats2bfloat162_rn(lo, hi);
    return reinterpret_cast<uint32_t&>(v);
}

__global__ void __launch_bounds__(THREADS, MIN_BLOCKS_)
fa2c_kernel(__grid_constant__ const CUtensorMap tq, __grid_constant__ const CUtensorMap tk,
    __grid_constant__ const CUtensorMap tv, int const* __restrict__ cu, int const* __restrict__ cukv,
    __nv_bfloat16* __restrict__ out, int n_qtiles, float scale_log2)
{
    extern __shared__ uint8_t smem_raw[];
    uint32_t const sraw = static_cast<uint32_t>(__cvta_generic_to_shared(smem_raw));
    uint32_t const sbase = (sraw + 1023) & ~1023u;
    int const h = blockIdx.x, b = blockIdx.z;
    int const qt = n_qtiles - 1 - blockIdx.y;
    int const seq0 = cu[b], n = cu[b + 1] - seq0;
    int const kv0 = cukv[b], off = cukv[b + 1] - kv0 - n;   // absolute position of chunk row 0
    int const q0 = qt * BM_;
    if (q0 >= n)
        return;
    int const tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    int const hk = h / GRP;
    int const q_end = min(q0 + BM_, n);
    int const n_kv = (q_end + off + BN_ - 1) / BN_;
    uint32_t const full = sbase + BAR_OFF, empty = full + 8 * STAGES_, qfull = empty + 8 * STAGES_;
    uint32_t const sq = sbase + Q_OFF;

    if (tid == 0)
    {
        for (int s = 0; s < STAGES_; ++s)
        {
            bar_init(full + 8 * s, 1);
            bar_init(empty + 8 * s, NW);
        }
        bar_init(qfull, 1);
        asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
    }
    __syncthreads();

    if (warp == NW)
    {
        if (lane == 0)
        {
            bar_expect(qfull, TILE_Q);
            tma3(sq, &tq, 0, h, seq0 + q0, qfull);
            tma3(sq + BM_ * 128, &tq, 64, h, seq0 + q0, qfull);
            for (int j = 0; j < n_kv; ++j)
            {
                int const s = j % STAGES_;
                if (j >= STAGES_)
                    bar_wait(empty + 8 * s, ((j / STAGES_) - 1) & 1);
                uint32_t const st = sbase + s * STAGE_BYTES;
                int const row = kv0 + j * BN_;
                bar_expect(full + 8 * s, STAGE_BYTES);
                tma3(st, &tk, 0, hk, row, full + 8 * s);
                tma3(st + BN_ * 128, &tk, 64, hk, row, full + 8 * s);
                tma3(st + TILE_KV, &tv, 0, hk, row, full + 8 * s);
                tma3(st + TILE_KV + BN_ * 128, &tv, 64, hk, row, full + 8 * s);
            }
        }
        return;
    }

    bar_wait(qfull, 0);
    int const q_row = warp * 16 + ((lane >> 3) & 1) * 8 + (lane & 7), q_hi = lane >> 4;
#if !Q_SMEM_
    uint32_t qf[D / 16][4];
#pragma unroll
    for (int kk = 0; kk < D / 16; ++kk)
        ldsm4(qf[kk][0], qf[kk][1], qf[kk][2], qf[kk][3], sq + swz<BM_>(q_row, kk * 2 + q_hi));
#endif

    float o[D / 8][4];
#pragma unroll
    for (int i = 0; i < D / 8; ++i)
        o[i][0] = o[i][1] = o[i][2] = o[i][3] = 0.f;
    float m[2] = {-INFINITY, -INFINITY}, l[2] = {0.f, 0.f};
    int const row0 = q0 + warp * 16 + (lane >> 2);           // chunk row (output index)
    int const arow0 = row0 + off;                             // absolute position (mask)
    int const warp_first = q0 + warp * 16 + off, warp_last = warp_first + 15;

    for (int j = 0; j < n_kv; ++j)
    {
        int const s = j % STAGES_;
        bar_wait(full + 8 * s, (j / STAGES_) & 1);
        int const k0 = j * BN_;
        if (k0 <= warp_last)
        {
            uint32_t const sk = sbase + s * STAGE_BYTES, sv = sk + TILE_KV;
            float sc[BN_ / 8][4];
#pragma unroll
            for (int i = 0; i < BN_ / 8; ++i)
                sc[i][0] = sc[i][1] = sc[i][2] = sc[i][3] = 0.f;
#pragma unroll
            for (int kk = 0; kk < D / 16; ++kk)
            {
#if Q_SMEM_
                uint32_t qk[4];
                ldsm4(qk[0], qk[1], qk[2], qk[3], sq + swz<BM_>(q_row, kk * 2 + q_hi));
#else
                uint32_t const* qk = qf[kk];
#endif
#pragma unroll
                for (int nn = 0; nn < BN_ / 16; ++nn)
                {
                    int const mi = lane >> 3;
                    int const r = nn * 16 + (mi >> 1) * 8 + (lane & 7);
                    uint32_t b0, b1, b2, b3;
                    ldsm4(b0, b1, b2, b3, sk + swz<BN_>(r, kk * 2 + (mi & 1)));
                    mma(sc[2 * nn], qk, b0, b1);
                    mma(sc[2 * nn + 1], qk, b2, b3);
                }
            }
            if (k0 + BN_ - 1 > warp_first)
            {
#pragma unroll
                for (int i = 0; i < BN_ / 8; ++i)
                {
                    int const c = k0 + i * 8 + 2 * (lane & 3);
                    if (c > arow0) sc[i][0] = -INFINITY;
                    if (c + 1 > arow0) sc[i][1] = -INFINITY;
                    if (c > arow0 + 8) sc[i][2] = -INFINITY;
                    if (c + 1 > arow0 + 8) sc[i][3] = -INFINITY;
                }
            }
            float mx[2] = {m[0], m[1]};
#pragma unroll
            for (int i = 0; i < BN_ / 8; ++i)
            {
                mx[0] = fmaxf(mx[0], fmaxf(sc[i][0], sc[i][1]));
                mx[1] = fmaxf(mx[1], fmaxf(sc[i][2], sc[i][3]));
            }
#pragma unroll
            for (int r = 0; r < 2; ++r)
            {
                mx[r] = fmaxf(mx[r], __shfl_xor_sync(0xffffffff, mx[r], 1));
                mx[r] = fmaxf(mx[r], __shfl_xor_sync(0xffffffff, mx[r], 2));
            }
            float alpha[2], ms[2], rs[2] = {0.f, 0.f};
#pragma unroll
            for (int r = 0; r < 2; ++r)
            {
                alpha[r] = ex2((m[r] - mx[r]) * scale_log2);
                m[r] = mx[r];
                ms[r] = mx[r] * scale_log2;
            }
            uint32_t pf[BN_ / 16][4];
#pragma unroll
            for (int i = 0; i < BN_ / 8; ++i)
            {
                float const p0 = ex2(fmaf(sc[i][0], scale_log2, -ms[0]));
                float const p1 = ex2(fmaf(sc[i][1], scale_log2, -ms[0]));
                float const p2 = ex2(fmaf(sc[i][2], scale_log2, -ms[1]));
                float const p3 = ex2(fmaf(sc[i][3], scale_log2, -ms[1]));
                rs[0] += p0 + p1;
                rs[1] += p2 + p3;
                pf[i / 2][(i & 1) * 2 + 0] = pack(p0, p1);
                pf[i / 2][(i & 1) * 2 + 1] = pack(p2, p3);
            }
#pragma unroll
            for (int r = 0; r < 2; ++r)
                l[r] = l[r] * alpha[r] + rs[r];
#pragma unroll
            for (int i = 0; i < D / 8; ++i)
            {
                o[i][0] *= alpha[0];
                o[i][1] *= alpha[0];
                o[i][2] *= alpha[1];
                o[i][3] *= alpha[1];
            }
#pragma unroll
            for (int kk = 0; kk < BN_ / 16; ++kk)
            {
#pragma unroll
                for (int dn = 0; dn < D / 16; ++dn)
                {
                    int const mi = lane >> 3;
                    int const r = kk * 16 + (mi & 1) * 8 + (lane & 7);
                    uint32_t b0, b1, b2, b3;
                    ldsm4t(b0, b1, b2, b3, sv + swz<BN_>(r, dn * 2 + (mi >> 1)));
                    mma(o[2 * dn], pf[kk], b0, b1);
                    mma(o[2 * dn + 1], pf[kk], b2, b3);
                }
            }
        }
        __syncwarp();
        if (lane == 0)
            bar_arrive(empty + 8 * s);
    }

#pragma unroll
    for (int r = 0; r < 2; ++r)
    {
        l[r] += __shfl_xor_sync(0xffffffff, l[r], 1);
        l[r] += __shfl_xor_sync(0xffffffff, l[r], 2);
    }
    float const inv0 = 1.f / l[0], inv1 = 1.f / l[1];
    __nv_bfloat16* go = out + (int64_t) seq0 * (H * D) + h * D + 2 * (lane & 3);
#pragma unroll
    for (int i = 0; i < D / 8; ++i)
    {
        if (row0 < n)
            *reinterpret_cast<uint32_t*>(go + (int64_t) row0 * (H * D) + i * 8) = pack(o[i][0] * inv0, o[i][1] * inv0);
        if (row0 + 8 < n)
            *reinterpret_cast<uint32_t*>(go + (int64_t) (row0 + 8) * (H * D) + i * 8)
                = pack(o[i][2] * inv1, o[i][3] * inv1);
    }
}

using EncodeFn = CUresult (*)(CUtensorMap*, CUtensorMapDataType, cuuint32_t, void*, cuuint64_t const*,
    cuuint64_t const*, cuuint32_t const*, cuuint32_t const*, CUtensorMapInterleave, CUtensorMapSwizzle,
    CUtensorMapL2promotion, CUtensorMapFloatOOBfill);

EncodeFn encode_fn()
{
    static EncodeFn fn = []() {
        void* p = nullptr;
        cudaDriverEntryPointQueryResult q;
        cudaGetDriverEntryPointByVersion("cuTensorMapEncodeTiled", &p, 12000, cudaEnableDefault, &q);
        TORCH_CHECK(p != nullptr, "cuTensorMapEncodeTiled unavailable");
        return reinterpret_cast<EncodeFn>(p);
    }();
    return fn;
}

CUtensorMap make_map(void* ptr, int heads, int64_t total, int box_rows, int64_t row_elems)
{
    CUtensorMap m;
    cuuint64_t dim[3] = {D, (cuuint64_t) heads, (cuuint64_t) total};
    cuuint64_t stride[2] = {D * 2, (cuuint64_t) row_elems * 2};
    cuuint32_t box[3] = {64, 1, (cuuint32_t) box_rows};
    cuuint32_t estr[3] = {1, 1, 1};
    CUresult r = encode_fn()(&m, CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, 3, ptr, dim, stride, box, estr,
        CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_128B, CU_TENSOR_MAP_L2_PROMOTION_L2_128B,
        CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
    TORCH_CHECK(r == CUDA_SUCCESS, "cuTensorMapEncodeTiled failed: ", int(r));
    return m;
}

} // namespace

// kvbuf [sum L, 2048] bf16 for the jobs (sequence, half) of the step; see the module docstring.
void kv12c_gather_into(torch::Tensor qkv, torch::Tensor jobs, torch::Tensor cu_q, torch::Tensor cu_kv,
    int64_t page_table_ptr, int64_t max_pages, int64_t pool_ptr, torch::Tensor base, int64_t flags_ptr,
    int64_t spill_ptr, int64_t spill_n, torch::Tensor kvbuf, int64_t layout)
{
    bool const dense = layout == 1;
    TORCH_CHECK(layout >= 0 && layout <= 2, "gather: layout 0 (v1) | 1 (dense) | 2 (bf16)");
    TORCH_CHECK(qkv.is_cuda() && qkv.scalar_type() == at::kBFloat16 && qkv.dim() == 2 && qkv.size(1) == QROW
        && qkv.is_contiguous(), "gather: qkv [T, 6144] bf16 contiguous");
    TORCH_CHECK(kvbuf.is_cuda() && kvbuf.scalar_type() == at::kBFloat16 && kvbuf.dim() == 2 && kvbuf.size(1) == KVROW
        && kvbuf.is_contiguous(), "gather: kvbuf [T, 2048] bf16 contiguous");
    TORCH_CHECK(jobs.is_cuda() && jobs.scalar_type() == at::kInt && jobs.is_contiguous() && jobs.dim() == 2
        && jobs.size(1) == 2);
    TORCH_CHECK(cu_q.is_cuda() && cu_q.scalar_type() == at::kInt && cu_kv.is_cuda() && cu_kv.scalar_type() == at::kInt);
    TORCH_CHECK(base.scalar_type() == at::kInt && base.is_contiguous() && base.is_cuda()
        && base.numel() == (dense ? 32 : 16));
    TORCH_CHECK(pool_ptr != 0 && (layout == 2 || flags_ptr != 0) && (!dense || (spill_ptr != 0 && spill_n > 0)),
        "bad pointers");
    int const n = jobs.size(0);
    if (!n) return;
    c10::cuda::CUDAGuard guard(qkv.device());
    auto* f = layout == 1 ? kv12c_gather<1> : layout == 2 ? kv12c_gather<2> : kv12c_gather<0>;
    f<<<n, 256, 0, at::cuda::getCurrentCUDAStream()>>>((B const*) qkv.data_ptr(), jobs.data_ptr<int>(),
        cu_q.data_ptr<int>(), cu_kv.data_ptr<int>(), (int const*) page_table_ptr, (int) max_pages,
        (uint8_t const*) pool_ptr, base.data_ptr<int>(), (void const*) flags_ptr, (uint8_t const*) spill_ptr,
        (int) spill_n, (B*) kvbuf.data_ptr());
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}

// out rows = the chunk tokens (cu_q); K/V from kvbuf rows (cu_kv); chunk row i of sequence b sits at absolute
// position (L_b - n_b) + i.
void fa2c_into(torch::Tensor qkv, torch::Tensor cu_q, torch::Tensor kvbuf, torch::Tensor cu_kv, int64_t batch,
    int64_t max_q, torch::Tensor out)
{
    c10::cuda::CUDAGuard guard(qkv.device());
    TORCH_CHECK(qkv.is_cuda() && qkv.dtype() == torch::kBFloat16 && qkv.dim() == 2 && qkv.size(1) == QROW
        && qkv.stride(1) == 1 && qkv.stride(0) == QROW, "fa2c: qkv must be [T, 6144] bf16 with row stride 6144");
    TORCH_CHECK(kvbuf.is_cuda() && kvbuf.dtype() == torch::kBFloat16 && kvbuf.dim() == 2 && kvbuf.size(1) == KVROW
        && kvbuf.is_contiguous(), "fa2c: kvbuf [Tkv, 2048] bf16 contiguous");
    TORCH_CHECK(out.is_cuda() && out.dtype() == torch::kBFloat16 && out.numel() == qkv.size(0) * H * D
        && out.is_contiguous(), "fa2c: out must be contiguous bf16 [T, 32 * 128]");
    TORCH_CHECK(cu_q.dtype() == torch::kInt32 && cu_q.is_cuda() && cu_q.numel() >= batch + 1);
    TORCH_CHECK(cu_kv.dtype() == torch::kInt32 && cu_kv.is_cuda() && cu_kv.numel() >= batch + 1);
    if (!batch) return;
    static bool const attr = []() {
        cudaFuncSetAttribute(fa2c_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, SMEM);
        return true;
    }();
    (void) attr;
    auto* base = reinterpret_cast<__nv_bfloat16*>(qkv.data_ptr());
    auto* kvb = reinterpret_cast<__nv_bfloat16*>(kvbuf.data_ptr());
    CUtensorMap const tq = make_map(base, H, qkv.size(0), BM_, QROW);
    CUtensorMap const tk = make_map(kvb, HKV, kvbuf.size(0), BN_, KVROW);
    CUtensorMap const tv = make_map(kvb + HKV * D, HKV, kvbuf.size(0), BN_, KVROW);
    int const n_qtiles = (max_q + BM_ - 1) / BM_;
    dim3 const grid(H, n_qtiles, batch);
    float const scale_log2 = 1.4426950408889634f / sqrtf(float(D));
    fa2c_kernel<<<grid, THREADS, SMEM, at::cuda::getCurrentCUDAStream()>>>(
        tq, tk, tv, cu_q.data_ptr<int>(), cu_kv.data_ptr<int>(), reinterpret_cast<__nv_bfloat16*>(out.data_ptr()),
        n_qtiles, scale_log2);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}
"""

CPP_SRC = ("void kv12c_gather_into(torch::Tensor qkv, torch::Tensor jobs, torch::Tensor cu_q, torch::Tensor cu_kv, "
           "int64_t page_table_ptr, int64_t max_pages, int64_t pool_ptr, torch::Tensor base, int64_t flags_ptr, "
           "int64_t spill_ptr, int64_t spill_n, torch::Tensor kvbuf, int64_t layout);\n"
           "void fa2c_into(torch::Tensor qkv, torch::Tensor cu_q, torch::Tensor kvbuf, torch::Tensor cu_kv, "
           "int64_t batch, int64_t max_q, torch::Tensor out);")

FLAGS = [f"-DBM_={BM}", f"-DBN_={BN}", f"-DSTAGES_={STAGES}", f"-DMIN_BLOCKS_={MIN_BLOCKS}", f"-DQ_SMEM_={Q_SMEM}"]
FUNCTIONS = ["kv12c_gather_into", "fa2c_into"]

_ext = cuda.load("kv12_chunk12", CUDA_SRC, CPP_SRC, FUNCTIONS, extra_cuda_cflags=FLAGS)


def kernel_fn(inputs):
    """-> (out [Tq, 4096], kvbuf [Tkv, 2048]); problem.py checks both bit for bit."""
    import torch
    qkv = inputs["qkv"]
    kvbuf = torch.empty(inputs["tkv"], 2048, dtype=torch.bfloat16, device=qkv.device)
    dense = inputs["layout"] == 1
    _ext.kv12c_gather_into(qkv, inputs["jobs"], inputs["cu_q"], inputs["cu_kv"], inputs["page_table"].data_ptr(),
                           inputs["page_table"].size(-1), inputs["pool"].data_ptr(), inputs["base"],
                           inputs["flags"].data_ptr(), inputs["spill"].data_ptr() if dense else 0,
                           inputs["spill"].size(0) if dense else 0, kvbuf, inputs["layout"])
    out = torch.empty(qkv.size(0), 4096, dtype=torch.bfloat16, device=qkv.device)
    _ext.fa2c_into(qkv, inputs["cu_q"], kvbuf, inputs["cu_kv"], len(inputs["lens"]), inputs["max_q"], out)
    return out, kvbuf
