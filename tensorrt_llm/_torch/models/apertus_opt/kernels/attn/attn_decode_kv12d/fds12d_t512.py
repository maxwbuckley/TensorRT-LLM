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
# Vendored from ApertusBench origin/agent/claude-attn:kbench/problems/attn_decode_kv12d/fds12d_t512.py (sha256 df7f1f43d54e).
"""fds12d (claude-attn t16): fds12rt reading the dense kv12 v2 cache (attn_decode_kv12d/kv12d.py): 6,656 B
(page, head) slots, half hf at + hf * 3,328 (rows, then the 256 B X region: P count + 63 escapes / W hi bits),
u32 side-table entries (mode | spill slot << 16), W halves (5-bit codes: decoded with the W base, then patched from
the hi bits), S halves copied from the spill pool. Staging, compute and numerics are fds12rt's (= fds12rs's).

fds12rt: two CTAs fit per SM (~42 KB, as bf16 fds) instead of one (~67 KB). At b2-b8 with short contexts 192-256 CTAs have
work: one per SM means two waves (attn_layer_kv12 2f34: b2 1k +33%, b4 1k +16% vs bf16).

Per unit and K|V: cp.async the 3,072 B of packed rows + 64 B escape head into bytes [960, 4096) of the 4 KB tile;
decode reads each lane's 8 items (and the head) into registers, the warp syncs, then writes the 16 bf16 rows (which
overlap the staging bytes, hence the sync). The next unit's load is issued after the compute (the tile is busy until
then), as in bf16 fds. Decoded values, compute and numerics are fds12rs's.

rs variant (claude-attn t15): the softmax row sum is taken over the bf16-rounded P that feeds the P.V MMA (as XQA's computeRowSum), so the weights are exactly normalised; otherwise identical.

fds12r (claude-attn t15): fds12e for the engine's kv12 v1 cache: per-half mode bytes (flags table, loaded with the
unit's packed loads), raw halves (mode 1) copied verbatim from global memory, escape count clamped to 255, page ids
masked with 0x7fffffff. Packed-half decode and all compute unchanged from fds12e.

fds12e (fds12 + next-unit load issued right after the decode, overlapping the compute). fds12 (t14 follow-on): fds_final reading the packed 12-bit KV copy (attn_decode_c12 format): per unit (16 rows of
one KV head) cp.async of 3072 B of packed rows + the 64 B escape head per K and V into shared memory, decode in
registers into the swizzled bf16 tile (2 values per 32-bit word: sign/mantissa byte, exponent nibble + base), patch
the escapes (first 15 from the head, any further ones straight from global), then fds' unchanged compute. The decoded
tile is bit-identical to the bf16 tile, so outputs equal fds on the bf16 pool bit for bit.

fds: split-KV (flash-decoding) decode attention for Apertus on SM120 (claude-attn t14).

bf16, GQA 32/8 (4 query heads per KV head), head 128, paged KV in XQA's layout (page = 32 tokens x 128 of one KV
head inside a [8, 32, 128] block, K and V pages from the page table). One CTA per (split s, KV head h, sequence b),
grid {S, 8, B}. S (the grid's split count) is fixed per launch (in the engine: per CUDA-graph batch size); each CTA
reads seq_lens itself and uses S_eff = min(S, ceil(pages / MINP)) splits for its sequence, CTA s taking pages
[s P / S_eff, (s+1) P / S_eff); CTAs with s >= S_eff exit at once. So one graph serves any context.

Inside a CTA, NW warps work independently: warp w takes units (TS tokens each) w, w + NW, ... of the CTA's range and
streams them through its own WST-stage ring (cp.async 16 B, zero-fill past the sequence end, XOR swizzle so the
ldmatrix reads are conflict-free); no CTA barrier until the end. Per unit: S = q K^T with mma m16n8k16 (the 4 query
heads as rows 0-3 of A), online softmax in fp32 (exp2, scale folded into the exponent), then O^T = V^T P^T with
mma m16n8k16 (A = V^T via ldmatrix.trans, B = P^T straight from S's accumulator registers, P rounded to bf16).
End of CTA: the NW warp states merge through shared memory; with S_eff = 1 the CTA writes the bf16 output, otherwise
an fp32 partial (normalised O, row max, row sum) and the last CTA of the (b, h) group (atomic counter, reset by
that CTA) merges the S_eff partials in fp32 and writes the output. One kernel per layer.

PDL: the launch carries the programmatic-stream-serialization attribute (as XQA's does in the engine); every CTA
issues griddepcontrol.launch_dependents at entry. EARLY=0: griddepcontrol.wait before any global read. EARLY=1:
a CTA whose range excludes the sequence's last page (the only one the preceding qk-norm/RoPE/KV-append kernel
writes this step) reads seq_lens and the page table and issues its first ring loads before griddepcontrol.wait;
q and everything else after it.

Numerics vs the contract: P rounded to bf16 before P.V (b), fp32 partials (c is then not even used), output rounded
to bf16 (a); ex2.approx as XQA.
"""

from kbench import cuda

import torch

NW = 4          # warps per CTA
WST = 1         # ring stages per warp
TS = 16         # tokens per unit (16 or 32)
EARLY = 1       # loads before griddepcontrol.wait (see above)
CLUSTER = 1     # batches B <= CLUSTER: the S CTAs of a (b, h) form one thread-block cluster (S <= 16) and merge
                # through DSMEM; larger batches use the last-CTA (atomic) combine
TARGET = 512    # desired CTAs per launch: S = clamp(ceil(TARGET / (8 B)), 1, SMAX)
SMAX = 64
MINP = 2        # minimum pages per CTA
BAL = 4         # >0: pages per CTA = max(MINP, ceil(batch's KV-head pages / TARGET)), grid S = ceil(BAL * TARGET / 8B)
PDL = True

CUDA_SRC = r"""
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <cuda_bf16.h>
#include <cstdint>
#include <cooperative_groups.h>
namespace cg = cooperative_groups;

namespace {
constexpr int NKV = 8, GRP = 4, D = 128, PAGE = 32, NQ = 32;
constexpr int SLOTB = 6656, HALFB = 3328;   // kv12 v2 dense
constexpr int STG = 4096 - (16 * 192 + 64);   // 960: packed staging offset inside a K|V tile
constexpr float SCALE_LOG2 = 0.08838834764831845f * 1.4426950408889634f;

__device__ __forceinline__ uint32_t smem_u32(void const* p)
{
    return static_cast<uint32_t>(__cvta_generic_to_shared(p));
}
__device__ __forceinline__ void cp_async16(uint32_t dst, void const* src, int src_bytes)
{
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" ::"r"(dst), "l"(src), "r"(src_bytes));
}
__device__ __forceinline__ void cp_async_commit() { asm volatile("cp.async.commit_group;\n" ::); }
template <int N>
__device__ __forceinline__ void cp_async_wait() { asm volatile("cp.async.wait_group %0;\n" ::"n"(N) : "memory"); }

__device__ __forceinline__ void ldsm_x4(uint32_t addr, uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3)
{
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(addr));
}
__device__ __forceinline__ void ldsm_x4_t(uint32_t addr, uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3)
{
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(addr));
}
// A rows 8-15 zero (a1 = a3 = 0)
__device__ __forceinline__ void mma_q(float* c, uint32_t a0, uint32_t a2, uint32_t b0, uint32_t b1)
{
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, "
                 "{%0,%1,%2,%3};\n"
                 : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
                 : "r"(a0), "r"(0u), "r"(a2), "r"(0u), "r"(b0), "r"(b1));
}
__device__ __forceinline__ void mma_full(float* c, uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint32_t b0,
                                         uint32_t b1)
{
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, "
                 "{%0,%1,%2,%3};\n"
                 : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
                 : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}
__device__ __forceinline__ uint32_t pack_bf16(float lo, float hi)
{
    __nv_bfloat162 v = __floats2bfloat162_rn(lo, hi);
    return *reinterpret_cast<uint32_t*>(&v);
}
__device__ __forceinline__ float ex2(float x)
{
    float y;
    asm("ex2.approx.ftz.f32 %0, %1;\n" : "=f"(y) : "f"(x));
    return y;
}
// byte offset of 16-byte chunk c (0..15) of row r in a swizzled [rows][128] bf16 tile
__device__ __forceinline__ uint32_t swz(int r, int c) { return r * 256 + ((c ^ (r & 7)) << 4); }

__device__ __forceinline__ void pdl_wait() { asm volatile("griddepcontrol.wait;\n" ::: "memory"); }
__device__ __forceinline__ void pdl_trigger() { asm volatile("griddepcontrol.launch_dependents;\n" ::: "memory"); }

template <int NW, int WST, int TS>
struct Smem
{
    alignas(128) uint8_t kv[NW][WST][2][TS * D * 2];
    float mo[NW][GRP][D];
    float mm[NW][GRP];
    float ml[NW][GRP];
    float po[GRP][D];      // cluster mode: this CTA's normalised partial
    float pm[GRP], pl[GRP];
    int flag;
};

template <int NW, int WST, int TS, bool EARLY, bool CLUSTER>
__global__ void __launch_bounds__(NW * 32) fds_kernel(__nv_bfloat16 const* __restrict__ q,
    __nv_bfloat16 const* __restrict__ pool, int const* __restrict__ c12base, uint32_t const* __restrict__ flags,
    uint8_t const* __restrict__ spill, int spill_n, int const* __restrict__ page_table, int const* __restrict__ seq_lens,
    int max_pages, __nv_bfloat16* __restrict__ out, float* __restrict__ ws_o, float* __restrict__ ws_ml,
    int* __restrict__ counters, int S, int minp, int bal_target)
{
    constexpr int UPP = PAGE / TS;           // units per page
    constexpr int NT = TS / 8;               // n8 tiles per unit
    constexpr int CH_PER_LANE = TS * 16 * 2 / 32;
    extern __shared__ __align__(128) uint8_t smem_raw[];
    auto& sm = *reinterpret_cast<Smem<NW, WST, TS>*>(smem_raw);
    int const tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, t = lane & 3;
    int const s = blockIdx.x, h = blockIdx.y, b = blockIdx.z;

    if constexpr (!EARLY) pdl_wait();
    pdl_trigger();

    int const len = seq_lens[b];
    int const P = (len + PAGE - 1) / PAGE;
    int ppc = minp;
    if (bal_target > 0)
    {   // balance over the whole batch: every CTA gets ~ (all KV-head pages) / bal_target pages
        int tot = 0;
        for (int i = 0; i < static_cast<int>(gridDim.z); ++i) tot += (seq_lens[i] + PAGE - 1) / PAGE;
        ppc = max(minp, (tot * NKV + bal_target - 1) / bal_target);
    }
    int const se = min(S, max(1, (P + ppc - 1) / ppc));
    bool const active = s < se && len > 0;
    if (!CLUSTER && !active) return;   // cluster mode: idle CTAs still take part in the cluster barriers
    int const p0 = active ? static_cast<int>((static_cast<long long>(s) * P) / se) : 0;
    int const p1 = active ? static_cast<int>((static_cast<long long>(s + 1) * P) / se) : 0;
    int const u0 = p0 * UPP;
    int const u1 = min(p1 * UPP, (len + TS - 1) / TS);
    int const nu = (active && u1 - u0 > warp) ? (u1 - u0 - warp + NW - 1) / NW : 0;
    int const* pt = page_table + static_cast<size_t>(b) * 2 * max_pages;

    static_assert(TS == 16, "c12: one unit = one 16-row half slot");
    uint8_t const* pool8 = reinterpret_cast<uint8_t const*>(pool);
    uint32_t entK[WST], entV[WST];
    auto load = [&](int st, int u)
    {
        int const pg = u / UPP, hf = u % UPP;
        int const kp = pt[pg] & 0x7fffffff, vp = pt[max_pages + pg] & 0x7fffffff;
        int const valid = min(TS, len - u * TS);
        entK[st] = __ldg(flags + (static_cast<size_t>(kp) * NKV + h) * 2 + hf);
        entV[st] = __ldg(flags + (static_cast<size_t>(vp) * NKV + h) * 2 + hf);
        uint32_t const base = smem_u32(sm.kv[warp][st][0]);   // staging in the tile's tail: [960, 4096) of K, of V
#pragma unroll
        for (int i = 0; i < 13; ++i)
        {
            int const id = i * 32 + lane;
            if (id < 392)
            {
                int const kv = id / 196, c = id % 196;
                size_t const page = kv ? vp : kp;
                uint8_t const* src = pool8 + (page * NKV + h) * SLOTB + hf * HALFB + c * 16;   // rows, then X's head
                cp_async16(base + kv * (TS * D * 2) + STG + c * 16, src, (c >= 192 || c / 12 < valid) ? 16 : 0);
            }
        }
    };
    uint32_t const bK = c12base[h * 2], bV = c12base[h * 2 + 1];
    uint32_t const wbK = c12base[16 + h * 2], wbV = c12base[16 + h * 2 + 1];
    auto decode = [&](int st, int u)
    {
        uint32_t hd[2][2];   // per K|V: escape count, and this lane's entry (lanes 0-14)
        uint32_t const mK = entK[st] & 3u, mV = entV[st] & 3u;   // 0 P, 1 W, 2 S, 3 (lost) read as P
#pragma unroll
        for (int kv = 0; kv < 2; ++kv)
        {
            uint8_t* tile = sm.kv[warp][st][kv];
            uint8_t const* stg = tile + STG;
            uint2 av[8];
            uint32_t nv[8];
#pragma unroll
            for (int i = 0; i < 8; ++i)
            {
                int const gi = i * 32 + lane, r = gi >> 4, g = gi & 15;
                av[i] = *reinterpret_cast<uint2 const*>(stg + r * 192 + g * 8);
                nv[i] = *reinterpret_cast<uint32_t const*>(stg + r * 192 + 128 + g * 4);
            }
            uint32_t const* head = reinterpret_cast<uint32_t const*>(stg + TS * 192);
            hd[kv][0] = head[0];
            hd[kv][1] = lane < 15 ? head[1 + lane] : 0u;
            __syncwarp();   // every lane has read its staging bytes before the rows overwrite them
            uint32_t const b = kv ? (mV == 1u ? wbV : bV) : (mK == 1u ? wbK : bK);
            uint32_t const b2 = (b | (b << 16)) << 7;
#pragma unroll
            for (int i = 0; i < 8; ++i)
            {
                int const gi = i * 32 + lane, r = gi >> 4, g = gi & 15;
                uint32_t w[4];
#pragma unroll
                for (int p = 0; p < 4; ++p)
                {
                    uint32_t const aw = ((p < 2 ? av[i].x : av[i].y) >> (16 * (p & 1))) & 0xFFFFu;
                    uint32_t const pw = (aw & 0xFFu) | ((aw & 0xFF00u) << 8);
                    uint32_t const t = nv[i] >> (8 * p);
                    uint32_t const n2 = (t & 0xFu) | ((t << 12) & 0xF0000u);
                    w[p] = ((pw & 0x00800080u) << 8) | (pw & 0x007F007Fu) | ((n2 << 7) + b2);
                }
                *reinterpret_cast<uint4*>(tile + swz(r, g)) = make_uint4(w[0], w[1], w[2], w[3]);
            }
        }
        __syncwarp();
        int const pg = u / UPP, hf = u % UPP;
#pragma unroll
        for (int kv = 0; kv < 2; ++kv)
        {
            uint32_t const m = kv ? mV : mK;
            if (m == 1u || m == 2u) continue;   // W / S half: patched / copied below
            uint32_t const cnt = min(hd[kv][0], 63u);
            uint8_t* tile = sm.kv[warp][st][kv];
            if (lane < 15 && lane < static_cast<int>(cnt))
            {
                uint32_t const e = hd[kv][1];
                int const row = (e & 0x7FFu) >> 7, col = e & 127u;
                *reinterpret_cast<uint16_t*>(tile + swz(row, col >> 3) + (col & 7) * 2) = static_cast<uint16_t>(e >> 16);
            }
            if (cnt > 15)
            {
                size_t const page = (kv ? pt[max_pages + pg] : pt[pg]) & 0x7fffffff;
                uint32_t const* ent = reinterpret_cast<uint32_t const*>(pool8 + (page * NKV + h) * SLOTB + hf * HALFB + 3072) + 1;
                for (int j = 15 + lane; j < static_cast<int>(cnt); j += 32)
                {
                    uint32_t const e = __ldg(ent + j);
                    int const row = (e & 0x7FFu) >> 7, col = e & 127u;
                    *reinterpret_cast<uint16_t*>(tile + swz(row, col >> 3) + (col & 7) * 2) = static_cast<uint16_t>(e >> 16);
                }
            }
        }
        if (((mK + 1u) & 2u) | ((mV + 1u) & 2u))
        {   // rare: a W half (hi bits from X) or an S half (16 raw rows from the spill pool)
            int const valid = min(TS, len - u * TS);
#pragma unroll
            for (int kv = 0; kv < 2; ++kv)
            {
                uint32_t const m = kv ? mV : mK;
                if (m != 1u && m != 2u) continue;
                size_t const page = (kv ? pt[max_pages + pg] : pt[pg]) & 0x7fffffff;
                uint8_t* tile = sm.kv[warp][st][kv];
                if (m == 1u)
                {
                    uint8_t const* X = pool8 + (page * NKV + h) * SLOTB + hf * HALFB + 3072;
                    uint32_t const wbx = kv ? wbV : wbK;
                    for (int c = lane; c < 256; c += 32)
                    {
                        int const r = c >> 4, g = c & 15;
                        if (r >= valid) continue;
                        uint32_t const hb = __ldg(X + r * 16 + g);
                        uint4* p = reinterpret_cast<uint4*>(tile + swz(r, g));
                        uint4 v = *p;
                        uint32_t w[4] = {v.x, v.y, v.z, v.w};
#pragma unroll
                        for (int i = 0; i < 8; ++i)
                        {
                            int const sh = 16 * (i & 1);
                            uint32_t const val = (w[i >> 1] >> sh) & 0xFFFFu;
                            uint32_t e = (val >> 7) & 0xFFu;
                            e = ((hb >> i) & 1u) ? e + 16u : (e == wbx ? 0u : e);
                            uint32_t const nv = (val & 0x807Fu) | (e << 7);
                            w[i >> 1] = (w[i >> 1] & ~(0xFFFFu << sh)) | (nv << sh);
                        }
                        *p = make_uint4(w[0], w[1], w[2], w[3]);
                    }
                }
                else
                {
                    uint32_t const sl = min((kv ? entV[st] : entK[st]) >> 16, static_cast<uint32_t>(spill_n - 1));
                    uint8_t const* S = spill + static_cast<size_t>(sl) * 4096;
                    for (int c = lane; c < 256; c += 32)
                    {
                        int const r = c >> 4, g = c & 15;
                        uint4 const v = r < valid ? __ldg(reinterpret_cast<uint4 const*>(S + r * 256 + g * 16)) : make_uint4(0u, 0u, 0u, 0u);
                        *reinterpret_cast<uint4*>(tile + swz(r, g)) = v;
                    }
                }
            }
        }
        __syncwarp();
    };

    bool const pre = EARLY && p1 < P;
    if (pre)
    {
#pragma unroll
        for (int st = 0; st < WST; ++st)
        {
            if (st < nu) load(st, u0 + warp + st * NW);
            cp_async_commit();
        }
    }
    if constexpr (EARLY) pdl_wait();
    if (!pre)
    {
#pragma unroll
        for (int st = 0; st < WST; ++st)
        {
            if (st < nu) load(st, u0 + warp + st * NW);
            cp_async_commit();
        }
    }

    // q fragments (rows 0-3 of A = the group's 4 query heads)
    uint32_t qa[8][2];
    {
        __nv_bfloat16 const* qr = q + (static_cast<size_t>(b) * NQ + h * GRP + (g & 3)) * D;
#pragma unroll
        for (int ks = 0; ks < 8; ++ks)
        {
            uint32_t const x0 = *reinterpret_cast<uint32_t const*>(qr + ks * 16 + 2 * t);
            uint32_t const x1 = *reinterpret_cast<uint32_t const*>(qr + ks * 16 + 8 + 2 * t);
            qa[ks][0] = g < GRP ? x0 : 0u;
            qa[ks][1] = g < GRP ? x1 : 0u;
        }
    }

    float m_run = -INFINITY, l_run = 0.f;
    float o[8][4];
#pragma unroll
    for (int j = 0; j < 8; ++j) o[j][0] = o[j][1] = o[j][2] = o[j][3] = 0.f;

    for (int i = 0; i < nu; ++i)
    {
        cp_async_wait<WST - 1>();
        __syncwarp();
        int const st = i % WST;
        int const u = u0 + warp + i * NW;
        decode(st, u);
        uint32_t const kbase = smem_u32(sm.kv[warp][st][0]);
        uint32_t const vbase = kbase + TS * D * 2;

        float sc[NT][4];
#pragma unroll
        for (int j = 0; j < NT; ++j)
        {
            sc[j][0] = sc[j][1] = sc[j][2] = sc[j][3] = 0.f;
#pragma unroll
            for (int kk = 0; kk < 4; ++kk)
            {
                uint32_t b0, b1, b2, b3;
                ldsm_x4(kbase + swz(8 * j + (lane & 7), 4 * kk + (lane >> 3)), b0, b1, b2, b3);
                mma_q(sc[j], qa[2 * kk][0], qa[2 * kk][1], b0, b1);
                mma_q(sc[j], qa[2 * kk + 1][0], qa[2 * kk + 1][1], b2, b3);
            }
        }
        int const tok0 = u * TS + 2 * t;
        float x[NT][2];
        float mx = -INFINITY;
#pragma unroll
        for (int j = 0; j < NT; ++j)
        {
            x[j][0] = tok0 + 8 * j < len ? sc[j][0] * SCALE_LOG2 : -INFINITY;
            x[j][1] = tok0 + 8 * j + 1 < len ? sc[j][1] * SCALE_LOG2 : -INFINITY;
            mx = fmaxf(mx, fmaxf(x[j][0], x[j][1]));
        }
        mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 1));
        mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 2));
        float const m_new = fmaxf(m_run, mx);
        float const m_use = m_new == -INFINITY ? 0.f : m_new;
        float const alpha = ex2(m_run - m_use);
        float psum = 0.f;
        uint32_t pp[NT];
#pragma unroll
        for (int j = 0; j < NT; ++j)
        {
            float const p0 = ex2(x[j][0] - m_use), p1 = ex2(x[j][1] - m_use);
            uint32_t const pk = pack_bf16(p0, p1);   // rs: row sum of the bf16-rounded P (XQA's computeRowSum)
            psum += __uint_as_float(pk << 16) + __uint_as_float(pk & 0xFFFF0000u);
            pp[j] = g < GRP ? pk : 0u;
        }
        l_run = l_run * alpha + psum;
        m_run = m_new;
        // alpha of heads 2t, 2t+1 (held by lanes 8t and 8t+4)
        float const a_lo = __shfl_sync(0xffffffffu, alpha, 8 * t);
        float const a_hi = __shfl_sync(0xffffffffu, alpha, (8 * t + 4) & 31);
#pragma unroll
        for (int mt = 0; mt < 8; ++mt)
        {
            o[mt][0] *= a_lo;
            o[mt][1] *= a_hi;
            o[mt][2] *= a_lo;
            o[mt][3] *= a_hi;
        }
#pragma unroll
        for (int kt = 0; kt < TS / 16; ++kt)
        {
#pragma unroll
            for (int mt = 0; mt < 8; ++mt)
            {
                uint32_t a0, a1, a2, a3;
                ldsm_x4_t(vbase + swz(16 * kt + ((lane >> 4) << 3) + (lane & 7), 2 * mt + ((lane >> 3) & 1)), a0,
                    a1, a2, a3);
                mma_full(o[mt], a0, a1, a2, a3, pp[2 * kt], pp[2 * kt + 1]);
            }
        }
        __syncwarp();
        if (i + WST < nu) load(st, u0 + warp + (i + WST) * NW);   // the tile (and its staging tail) is free again
        cp_async_commit();
    }
    cp_async_wait<0>();

    // ---- per-warp state -> smem
    float l_tot = l_run;
    l_tot += __shfl_xor_sync(0xffffffffu, l_tot, 1);
    l_tot += __shfl_xor_sync(0xffffffffu, l_tot, 2);
    if (g < GRP && t == 0)
    {
        sm.mm[warp][g] = m_run;
        sm.ml[warp][g] = l_tot;
    }
    if (t < 2)
    {
#pragma unroll
        for (int mt = 0; mt < 8; ++mt)
        {
            sm.mo[warp][2 * t][16 * mt + g] = o[mt][0];
            sm.mo[warp][2 * t + 1][16 * mt + g] = o[mt][1];
            sm.mo[warp][2 * t][16 * mt + g + 8] = o[mt][2];
            sm.mo[warp][2 * t + 1][16 * mt + g + 8] = o[mt][3];
        }
    }
    __syncthreads();

    size_t const grp_base = (static_cast<size_t>(b) * NKV + h) * S;   // partial slot of split 0
    for (int idx = tid; idx < GRP * 32; idx += NW * 32)
    {
        int const hd = idx >> 5, d0 = (idx & 31) * 4;
        float M = -INFINITY;
#pragma unroll
        for (int w = 0; w < NW; ++w) M = fmaxf(M, sm.mm[w][hd]);
        float L = 0.f, acc[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
        for (int w = 0; w < NW; ++w)
        {
            float const e = sm.mm[w][hd] == -INFINITY ? 0.f : ex2(sm.mm[w][hd] - M);
            L += e * sm.ml[w][hd];
            float4 const v = *reinterpret_cast<float4 const*>(&sm.mo[w][hd][d0]);
            acc[0] += e * v.x;
            acc[1] += e * v.y;
            acc[2] += e * v.z;
            acc[3] += e * v.w;
        }
        float const inv = 1.f / L;
        if constexpr (CLUSTER)
        {
            if (se > 1)
            {
                *reinterpret_cast<float4*>(&sm.po[hd][d0]) = active
                    ? make_float4(acc[0] * inv, acc[1] * inv, acc[2] * inv, acc[3] * inv)
                    : make_float4(0.f, 0.f, 0.f, 0.f);
                if (d0 == 0)
                {
                    sm.pm[hd] = active ? M : -INFINITY;
                    sm.pl[hd] = active ? L : 0.f;
                }
                continue;
            }
        }
        if (se == 1)
        {
            uint2 pk;
            pk.x = pack_bf16(acc[0] * inv, acc[1] * inv);
            pk.y = pack_bf16(acc[2] * inv, acc[3] * inv);
            *reinterpret_cast<uint2*>(out + (static_cast<size_t>(b) * NQ + h * GRP + hd) * D + d0) = pk;
        }
        else
        {
            size_t const slot = (grp_base + s) * GRP + hd;
            __stcg(reinterpret_cast<float4*>(ws_o + slot * D + d0),
                make_float4(acc[0] * inv, acc[1] * inv, acc[2] * inv, acc[3] * inv));
            if (d0 == 0) __stcg(reinterpret_cast<float2*>(ws_ml + slot * 2), make_float2(M, L));
        }
    }
    if (se == 1) return;   // uniform over a cluster (same sequence)
    if constexpr (CLUSTER)
    {
        cg::cluster_group cl = cg::this_cluster();
        cl.sync();
        // CTA s merges output elements [s * 512 / S, (s + 1) * 512 / S) over the se partials (remote smem)
        int const e0 = (s * GRP * D) / S, e1 = ((s + 1) * GRP * D) / S;
        for (int e = e0 + tid; e < e1; e += NW * 32)
        {
            int const hd = e / D, d = e % D;
            float M = -INFINITY;
            for (int s2 = 0; s2 < se; ++s2)
            {
                Smem<NW, WST, TS>* r = cl.map_shared_rank(&sm, s2);
                M = fmaxf(M, r->pm[hd]);
            }
            float L = 0.f, a = 0.f;
            for (int s2 = 0; s2 < se; ++s2)
            {
                Smem<NW, WST, TS>* r = cl.map_shared_rank(&sm, s2);
                float const m2 = r->pm[hd];
                float const w = m2 == -INFINITY ? 0.f : ex2(m2 - M) * r->pl[hd];
                L += w;
                a += w * r->po[hd][d];
            }
            out[(static_cast<size_t>(b) * NQ + h * GRP + hd) * D + d] = __float2bfloat16_rn(a / L);
        }
        cl.sync();   // keep every CTA's smem alive until all remote reads are done
        return;
    }
    __threadfence();
    __syncthreads();
    if (tid == 0)
    {
        int* ctr = counters + b * NKV + h;
        int const old = atomicAdd(ctr, 1);
        bool const last = old == se - 1;
        if (last) *ctr = 0;
        sm.flag = last;
    }
    __syncthreads();
    if (!sm.flag) return;
    __threadfence();
    for (int idx = tid; idx < GRP * 32; idx += NW * 32)
    {
        int const hd = idx >> 5, d0 = (idx & 31) * 4;
        float M = -INFINITY;
        for (int s2 = 0; s2 < se; ++s2)
            M = fmaxf(M, __ldcg(ws_ml + ((grp_base + s2) * GRP + hd) * 2));
        float L = 0.f, acc[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll 4
        for (int s2 = 0; s2 < se; ++s2)
        {
            size_t const slot = (grp_base + s2) * GRP + hd;
            float2 const ml = __ldcg(reinterpret_cast<float2 const*>(ws_ml + slot * 2));
            float4 const v = __ldcg(reinterpret_cast<float4 const*>(ws_o + slot * D + d0));
            float const e = ml.x == -INFINITY ? 0.f : ex2(ml.x - M) * ml.y;
            L += e;
            acc[0] += e * v.x;
            acc[1] += e * v.y;
            acc[2] += e * v.z;
            acc[3] += e * v.w;
        }
        float const inv = 1.f / L;
        uint2 pk;
        pk.x = pack_bf16(acc[0] * inv, acc[1] * inv);
        pk.y = pack_bf16(acc[2] * inv, acc[3] * inv);
        *reinterpret_cast<uint2*>(out + (static_cast<size_t>(b) * NQ + h * GRP + hd) * D + d0) = pk;
    }
}
}  // namespace

constexpr int K_NW = FDS_NW, K_WST = FDS_WST, K_TS = FDS_TS;
constexpr bool K_EARLY = FDS_EARLY;
constexpr int K_CLUSTER_MAXB = FDS_CLUSTER;

// q [B, 32, 128] bf16 (contiguous), pool_ptr = the layer's pool base (page p at + p * 64 KB), page_table
// [B, 2, max_pages] int32, seq_lens [>= B] int32, out like q. ws_o / ws_ml / counters: workspace (counters zeroed
// once; the kernel leaves them zero). S: grid split count; minp: minimum pages per CTA.
void fds_decode(torch::Tensor q, int64_t pool_ptr, torch::Tensor c12base, int64_t flags_ptr, int64_t spill_ptr,
                int64_t spill_n, torch::Tensor page_table,
                torch::Tensor seq_lens, torch::Tensor out, torch::Tensor ws_o, torch::Tensor ws_ml, torch::Tensor counters, int64_t S,
                int64_t minp, bool pdl, int64_t bal_target)
{
    int const B = q.size(0);
    TORCH_CHECK(q.is_contiguous() && q.size(1) == NQ && q.size(2) == D && q.scalar_type() == at::kBFloat16);
    TORCH_CHECK(out.is_contiguous() && out.numel() == q.numel());
    TORCH_CHECK(page_table.dim() == 3 && page_table.size(0) == B && page_table.size(1) == 2
                && page_table.is_contiguous());
    TORCH_CHECK(S >= 1 && minp >= 1);
    TORCH_CHECK(ws_o.numel() >= static_cast<int64_t>(B) * NKV * S * GRP * D, "ws_o too small");
    TORCH_CHECK(ws_ml.numel() >= static_cast<int64_t>(B) * NKV * S * GRP * 2, "ws_ml too small");
    TORCH_CHECK(counters.numel() >= B * NKV, "counters too small");
    TORCH_CHECK(pool_ptr != 0 && pool_ptr % 256 == 0, "bad pool pointer");
    TORCH_CHECK(flags_ptr != 0, "bad flags pointer");
    TORCH_CHECK(c12base.scalar_type() == at::kInt && c12base.is_contiguous() && c12base.numel() == NKV * 4, "c12base [32] int32 (P, W bases)");
    TORCH_CHECK(spill_ptr != 0 && spill_n >= 1 && spill_n <= 65536 && flags_ptr % 4 == 0, "bad spill pool / flags");
    using SmemT = Smem<K_NW, K_WST, K_TS>;
    bool const K_CLUSTER = B <= K_CLUSTER_MAXB;
    auto kern_a = fds_kernel<K_NW, K_WST, K_TS, K_EARLY, false>;
    auto kern_c = fds_kernel<K_NW, K_WST, K_TS, K_EARLY, true>;
    auto kern = K_CLUSTER ? kern_c : kern_a;
    static bool once = [&]()
    {
        cudaFuncSetAttribute(kern_a, cudaFuncAttributeMaxDynamicSharedMemorySize, sizeof(SmemT));
        cudaFuncSetAttribute(kern_c, cudaFuncAttributeMaxDynamicSharedMemorySize, sizeof(SmemT));
        cudaFuncSetAttribute(kern_c, cudaFuncAttributeNonPortableClusterSizeAllowed, 1);
        return true;
    }();
    (void) once;
    cudaLaunchConfig_t cfg = {};
    cfg.gridDim = dim3(S, NKV, B);
    cfg.blockDim = dim3(K_NW * 32);
    cfg.dynamicSmemBytes = sizeof(SmemT);
    cfg.stream = at::cuda::getCurrentCUDAStream();
    TORCH_CHECK(!K_CLUSTER || S <= 16, "cluster mode: S <= 16");
    cudaLaunchAttribute attr[2];
    int na = 0;
    if (pdl)
    {
        attr[na].id = cudaLaunchAttributeProgrammaticStreamSerialization;
        attr[na].val.programmaticStreamSerializationAllowed = 1;
        ++na;
    }
    if (K_CLUSTER)
    {
        attr[na].id = cudaLaunchAttributeClusterDimension;
        attr[na].val.clusterDim.x = S;
        attr[na].val.clusterDim.y = 1;
        attr[na].val.clusterDim.z = 1;
        ++na;
    }
    cfg.attrs = attr;
    cfg.numAttrs = na;
    auto err = cudaLaunchKernelEx(&cfg, kern, reinterpret_cast<__nv_bfloat16 const*>(q.data_ptr()),
        reinterpret_cast<__nv_bfloat16 const*>(pool_ptr), c12base.data_ptr<int>(), reinterpret_cast<uint32_t const*>(flags_ptr),
        reinterpret_cast<uint8_t const*>(spill_ptr), static_cast<int>(spill_n), page_table.data_ptr<int>(), seq_lens.data_ptr<int>(),
        static_cast<int>(page_table.size(2)), reinterpret_cast<__nv_bfloat16*>(out.data_ptr()),
        ws_o.data_ptr<float>(), ws_ml.data_ptr<float>(), counters.data_ptr<int>(), static_cast<int>(S),
        static_cast<int>(minp), static_cast<int>(bal_target));
    TORCH_CHECK(err == cudaSuccess, "fds launch: ", cudaGetErrorString(err));
}

int64_t fds_smem_bytes() { return sizeof(Smem<K_NW, K_WST, K_TS>); }
"""

CPP_SRC = ("void fds_decode(torch::Tensor q, int64_t pool_ptr, torch::Tensor c12base, int64_t flags_ptr, int64_t spill_ptr, "
           "int64_t spill_n, torch::Tensor page_table, "
           "torch::Tensor seq_lens, torch::Tensor out, torch::Tensor ws_o, torch::Tensor ws_ml, torch::Tensor counters, int64_t S, "
           "int64_t minp, bool pdl, int64_t bal_target);\nint64_t fds_smem_bytes();")
FLAGS = [f"-DFDS_NW={NW}", f"-DFDS_WST={WST}", f"-DFDS_TS={TS}", f"-DFDS_EARLY={EARLY}", f"-DFDS_CLUSTER={CLUSTER}"]
_ext = cuda.load("attn_fds12d", CUDA_SRC, CPP_SRC, ["fds_decode", "fds_smem_bytes"], extra_cuda_cflags=FLAGS)

# t14 engine-shaped call (PROXY=1): before each layer's attention a small normally-launched kernel produces that
# layer's q (a copy into a step buffer, as the fused qk-norm/RoPE/KV-append kernel does in the engine), issuing
# griddepcontrol.launch_dependents at entry. So a PDL-launched attention can start (and EARLY prefetch) only while
# this producer runs, not during the previous layer's attention. Identical in every kernel file of the problem.
PROXY = 1
PROXY_SRC = r"""
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
__global__ void t14_qproxy_kernel(uint4 const* __restrict__ src, uint4* __restrict__ dst, int n)
{
    asm volatile("griddepcontrol.launch_dependents;\n" ::: "memory");
    int const i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) dst[i] = src[i];
}
void t14_qproxy(torch::Tensor src, torch::Tensor dst)
{
    int const n = static_cast<int>(src.numel() * src.element_size() / 16);
    t14_qproxy_kernel<<<(n + 255) / 256, 256, 0, at::cuda::getCurrentCUDAStream()>>>(
        reinterpret_cast<uint4 const*>(src.data_ptr()), reinterpret_cast<uint4*>(dst.data_ptr()), n);
}
"""
_proxy = cuda.load("t14_qproxy", PROXY_SRC, "void t14_qproxy(torch::Tensor src, torch::Tensor dst);", ["t14_qproxy"])

_bufs = {}


def split_count(batch):
    return max(1, min(16 if batch <= CLUSTER else SMAX, -(-max(BAL, 1) * TARGET // (8 * batch))))


def bal_target():
    return TARGET if BAL > 0 else 0


def prepare(state=None):
    _bufs["ws_o"] = torch.empty(16 << 20, dtype=torch.float32, device="cuda")
    _bufs["ws_ml"] = torch.empty(1 << 18, dtype=torch.float32, device="cuda")
    _bufs["ctr"] = torch.zeros(1 << 14, dtype=torch.int32, device="cuda")


def kernel_fn(inputs):
    if not _bufs:
        prepare()
    q, pools, bases, flags = inputs["q"], inputs["kv_d"], inputs["kv_d_base"], inputs["kv_d_ents"]
    spill = inputs["kv_d_spill"]
    nl, b = q.shape[0], q.shape[1]
    out = torch.empty_like(q)
    S = split_count(int(b))
    qb = torch.empty_like(q[0]) if PROXY else None
    for l in range(nl):
        if PROXY:
            _proxy.t14_qproxy(q[l], qb)
        _ext.fds_decode(qb if PROXY else q[l], pools[l].data_ptr(), bases[l], flags[l].data_ptr(), spill.data_ptr(),
                        spill.shape[0], inputs["page_table"], inputs["seq_lens"], out[l],
                        _bufs["ws_o"], _bufs["ws_ml"], _bufs["ctr"], S, MINP, PDL, bal_target())
    return out
