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
# Vendored from ApertusBench origin/agent/claude-attn:kbench/problems/gemm_decode_big/dsk_frozen1.py (sha256 665162884beb).
"""Decode split-K bf16 GEMM for SM120 at M = 65..128: Y[M,N] = X[M,K] @ W[N,K]^T, fp32 accumulation, bf16 out.

Swapped operands: the weight rows are the mma M dimension (m16) and the tokens the N dimension (n8), so a
72-token batch pays for 72 columns, not two 64-row tiles. A CTA owns BW = 16*MW*WARPS weight rows x all tokens
(NF = ceil(M/8) n8 fragments, one instantiation per NF) over a K slice: grid = (N/BW) tiles x S splits.
A producer warp streams W (box BK x BW) and X (box BK x 8*NF, rows past M zero-filled) with
cp.async.bulk.tensor (64B swizzle at BK = 32, 128B at BK = 64) into a STAGES-deep ring; each consumer warp runs
ldmatrix + mma.sync m16n8k16 on its 16*MW weight rows x NF fragments, synchronised only through per-stage
mbarriers.

Split-K reduction is deterministic: every split writes its fp32 partial (fragment order, coalesced) to its
own workspace slot, then bumps the tile's counter; the last split to arrive sums the S partials in split
order 0..S-1 (its own from registers) and writes bf16 through shared memory with 16-byte stores. It resets
the counter, so the counters need zeroing once and the kernel is CUDA-graph safe. S = 1 stores directly.

Frozen route table v1 (task 9): per (M, N, K) config and split count picked from screens s3/s6
(jobs 20261030-130201-claude-attn-3026, 20261030-131020-claude-attn-5097); unlisted keys use F.linear.
"""

import os

import torch

from kbench import cuda

BASE = {"WARPS": 8, "MW": 1, "BK": 32, "KSUB": 1, "STAGES": 0, "CTAS_PER_SM": 1, "W_EVICT_FIRST": 0,
        "X_EVICT_LAST": 0}
CONFIGS = {'b': {'WARPS': 4, 'BK': 64, 'KSUB': 2}, 'c': {'WARPS': 8, 'BK': 64}, 'e': {'WARPS': 4, 'CTAS_PER_SM': 2}}  # name -> overrides of BASE; one instantiation each
ROUTES = {
    (72, 4096, 21504): ('b', 2),
    (72, 6144, 4096): ('b', 1),
    (72, 21504, 4096): ('c', 1),
    (80, 4096, 21504): ('b', 2),
    (80, 6144, 4096): ('b', 1),
    (80, 21504, 4096): ('c', 1),
    (88, 4096, 4096): ('b', 2),
    (88, 4096, 21504): ('b', 2),
    (88, 6144, 4096): ('b', 1),
    (88, 21504, 4096): ('c', 1),
    (96, 4096, 4096): ('b', 2),
    (96, 4096, 21504): ('b', 2),
    (96, 6144, 4096): ('b', 1),
    (96, 21504, 4096): ('c', 1),
    (104, 4096, 21504): ('b', 2),
    (104, 6144, 4096): ('b', 1),
    (104, 21504, 4096): ('c', 1),
    (112, 21504, 4096): ('b', 1),
    (120, 4096, 21504): ('e', 5),
    (120, 6144, 4096): ('e', 3),
    (128, 4096, 21504): ('c', 5),
    (128, 6144, 4096): ('e', 3),
}  # (M, N, K) -> (config, split-K S); other keys use F.linear

CUDA_SRC = r"""
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <cuda.h>
#include <cuda_bf16.h>
#include <cstdint>

namespace {

constexpr int BK = BK_, MW = MW_, NCW = WARPS_, BW = 16 * MW * NCW, NCT = NCW * 32, THREADS = NCT + 32;
constexpr int ROWB = BK * 2;  // bytes per smem tile row: 64 (64B swizzle) or 128 (128B swizzle)
static_assert(BK == 32 || BK == 64, "BK");
constexpr int KSUB = KSUB_, BKS = BK * KSUB;  // a stage holds KSUB swizzled sub-tiles of BK columns each
constexpr int W_SUB = BW * BK * 2, W_BYTES = KSUB * W_SUB;
constexpr int SMEM_CAP = (99 * 1024) / CTAS_PER_SM_ - 1024;

template <int NF> struct Cfg
{
    static constexpr int X_SUB = NF * 8 * BK * 2, X_BYTES = KSUB * X_SUB;
    static constexpr int STAGE_BYTES = W_BYTES + X_BYTES;
    static constexpr int MAXST = (SMEM_CAP - 1024 - 256) / STAGE_BYTES;
    static constexpr int ST = STAGES_ > 0 && STAGES_ < MAXST ? STAGES_ : MAXST;
    static constexpr int BAR_OFF = ST * STAGE_BYTES;
    static constexpr int OUT_LD = BW + 8;  // bf16 elements per staged output row (bank spread)
    static constexpr int SMEM = BAR_OFF + 2 * ST * 8 + 1024;
    static_assert(ST >= 2, "smem");
    static constexpr bool STAGE_OUT = NF * 8 * OUT_LD * 2 <= BAR_OFF;  // else direct 2-byte stores
};

// [rows][BK] bf16 tile in the TMA swizzle; cc = 16-byte chunk.
__device__ __forceinline__ uint32_t swz(int r, int cc)
{
    if constexpr (BK == 32)
        return r * 64 + ((cc ^ ((r >> 1) & 3)) << 4);
    else
        return r * 128 + ((cc ^ (r & 7)) << 4);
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
__device__ __forceinline__ void tma2(uint32_t dst, CUtensorMap const* map, int c0, int c1, uint32_t bar)
{
    asm volatile(
        "cp.async.bulk.tensor.2d.shared::cta.global.tile.mbarrier::complete_tx::bytes [%0], [%1, {%2, %3}], [%4];\n"
        ::"r"(dst), "l"(reinterpret_cast<uint64_t>(map)), "r"(c0), "r"(c1), "r"(bar) : "memory");
}
__device__ __forceinline__ void tma2_hint(uint32_t dst, CUtensorMap const* map, int c0, int c1, uint32_t bar,
    uint64_t pol)
{
    asm volatile(
        "cp.async.bulk.tensor.2d.shared::cta.global.tile.mbarrier::complete_tx::bytes.L2::cache_hint"
        " [%0], [%1, {%2, %3}], [%4], %5;\n"
        ::"r"(dst), "l"(reinterpret_cast<uint64_t>(map)), "r"(c0), "r"(c1), "r"(bar), "l"(pol) : "memory");
}
__device__ __forceinline__ void ldsm4(uint32_t& a, uint32_t& b, uint32_t& c, uint32_t& d, uint32_t addr)
{
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(a), "=r"(b), "=r"(c), "=r"(d) : "r"(addr) : "memory");
}
__device__ __forceinline__ void ldsm2(uint32_t& a, uint32_t& b, uint32_t addr)
{
    asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];\n" : "=r"(a), "=r"(b) : "r"(addr) : "memory");
}
__device__ __forceinline__ void mma(float* c, uint32_t const* a, uint32_t b0, uint32_t b1)
{
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, "
                 "{%0,%1,%2,%3};\n"
                 : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
__device__ __forceinline__ void consumer_sync() { asm volatile("bar.sync 1, %0;\n" ::"n"(NCT) : "memory"); }

template <int NF>
__global__ void __launch_bounds__(THREADS, CTAS_PER_SM_)
dsk_kernel(__grid_constant__ const CUtensorMap tw, __grid_constant__ const CUtensorMap tx,
    __nv_bfloat16* __restrict__ out, float* __restrict__ ws, int* __restrict__ counters, int M, int N, int iters,
    int S, int tiles)
{
    using C = Cfg<NF>;
    extern __shared__ uint8_t smem_raw[];
    uint32_t const sbase = (static_cast<uint32_t>(__cvta_generic_to_shared(smem_raw)) + 1023) & ~1023u;
    uint8_t* const sgen = smem_raw + (sbase - static_cast<uint32_t>(__cvta_generic_to_shared(smem_raw)));
    uint32_t const full = sbase + C::BAR_OFF, empty = full + 8 * C::ST;
    int const tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    int const tile = blockIdx.x % tiles, split = blockIdx.x / tiles;
    int const kb = int(int64_t(iters) * split / S), ke = int(int64_t(iters) * (split + 1) / S);
    int const n_it = ke - kb;
    __shared__ int last;

    if (tid == 0)
    {
        for (int i = 0; i < C::ST; ++i)
        {
            bar_init(full + 8 * i, 1);
            bar_init(empty + 8 * i, NCW);
        }
        asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
    }
    __syncthreads();

    if (warp == NCW)
    {
        // Producer warp: one elected lane streams the K slice through the ring.
        if (lane == 0)
        {
            uint64_t pol_w = 0, pol_x = 0;
#if W_EVICT_FIRST_
            asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;\n" : "=l"(pol_w));
#endif
#if X_EVICT_LAST_
            // X is re-read by every tile: keep it in L2 while the weights stream through.
            asm volatile("createpolicy.fractional.L2::evict_last.b64 %0, 1.0;\n" : "=l"(pol_x));
#endif
            for (int j = 0; j < n_it; ++j)
            {
                int const st = j % C::ST;
                if (j >= C::ST)
                    bar_wait(empty + 8 * st, ((j / C::ST) - 1) & 1);
                uint32_t const dst = sbase + st * C::STAGE_BYTES;
                bar_expect(full + 8 * st, C::STAGE_BYTES);
#pragma unroll
                for (int ks = 0; ks < KSUB; ++ks)
                {
                    int const k0 = (kb + j) * BKS + ks * BK;
#if W_EVICT_FIRST_
                    tma2_hint(dst + ks * W_SUB, &tw, k0, tile * BW, full + 8 * st, pol_w);
#else
                    tma2(dst + ks * W_SUB, &tw, k0, tile * BW, full + 8 * st);
#endif
#if X_EVICT_LAST_
                    tma2_hint(dst + W_BYTES + ks * C::X_SUB, &tx, k0, 0, full + 8 * st, pol_x);
#else
                    tma2(dst + W_BYTES + ks * C::X_SUB, &tx, k0, 0, full + 8 * st);
#endif
                }
            }
        }
        return;
    }

    float acc[MW][NF][4];
#pragma unroll
    for (int a = 0; a < MW; ++a)
#pragma unroll
        for (int f = 0; f < NF; ++f)
            acc[a][f][0] = acc[a][f][1] = acc[a][f][2] = acc[a][f][3] = 0.f;

    for (int j = 0; j < n_it; ++j)
    {
        int const st = j % C::ST;
        bar_wait(full + 8 * st, (j / C::ST) & 1);
#pragma unroll
        for (int q = 0; q < KSUB * BK / 16; ++q)
        {
            int const kk = q % (BK / 16);
            uint32_t const sa = sbase + st * C::STAGE_BYTES + (q / (BK / 16)) * W_SUB;
            uint32_t const sb = sbase + st * C::STAGE_BYTES + W_BYTES + (q / (BK / 16)) * C::X_SUB;
            uint32_t af[MW][4], bf[NF][2];
#pragma unroll
            for (int a = 0; a < MW; ++a)
                ldsm4(af[a][0], af[a][1], af[a][2], af[a][3],
                    sa + swz((warp * MW + a) * 16 + (lane & 15), 2 * kk + (lane >> 4)));
#pragma unroll
            for (int p = 0; p < NF / 2; ++p)
                ldsm4(bf[2 * p][0], bf[2 * p][1], bf[2 * p + 1][0], bf[2 * p + 1][1],
                    sb + swz(p * 16 + (lane >> 4) * 8 + (lane & 7), 2 * kk + ((lane >> 3) & 1)));
            if (NF % 2)
                ldsm2(bf[NF - 1][0], bf[NF - 1][1], sb + swz((NF - 1) * 8 + (lane & 7), 2 * kk + ((lane >> 3) & 1)));
#pragma unroll
            for (int a = 0; a < MW; ++a)
#pragma unroll
                for (int f = 0; f < NF; ++f)
                    mma(acc[a][f], af[a], bf[f][0], bf[f][1]);
        }
        __syncwarp();
        if (lane == 0)
            bar_arrive(empty + 8 * st);
    }

    if (S > 1)
    {
        // Partial to this CTA's slot in fragment order, then count; the last arrival reduces in split order.
        float4* const slot = reinterpret_cast<float4*>(ws) + int64_t(blockIdx.x) * MW * NF * NCT;
#pragma unroll
        for (int a = 0; a < MW; ++a)
#pragma unroll
            for (int f = 0; f < NF; ++f)
                __stcg(slot + (a * NF + f) * NCT + tid, make_float4(acc[a][f][0], acc[a][f][1], acc[a][f][2], acc[a][f][3]));
        __threadfence();
        consumer_sync();
        if (tid == 0)
        {
            int const old = atomicAdd(counters + tile, 1);
            last = old == S - 1;
            if (last)
                counters[tile] = 0;  // no other split touches it again in this launch
        }
        consumer_sync();
        if (!last)
            return;
        __threadfence();
        // Sum the S partials in split order (own one from registers): deterministic for any arrival order.
        float r[MW][NF][4];
#pragma unroll
        for (int a = 0; a < MW; ++a)
#pragma unroll
            for (int f = 0; f < NF; ++f)
            {
                float4 const* const src = reinterpret_cast<float4 const*>(ws) + int64_t(tile) * MW * NF * NCT
                    + (a * NF + f) * NCT + tid;
                int64_t const step = int64_t(tiles) * MW * NF * NCT;  // float4s between consecutive splits
                float4 v = split == 0 ? make_float4(acc[a][f][0], acc[a][f][1], acc[a][f][2], acc[a][f][3])
                                      : __ldcg(src);
                for (int s = 1; s < S; ++s)
                {
                    float4 const u = s == split ? make_float4(acc[a][f][0], acc[a][f][1], acc[a][f][2], acc[a][f][3])
                                                : __ldcg(src + s * step);
                    v.x += u.x; v.y += u.y; v.z += u.z; v.w += u.w;
                }
                r[a][f][0] = v.x; r[a][f][1] = v.y; r[a][f][2] = v.z; r[a][f][3] = v.w;
            }
#pragma unroll
        for (int a = 0; a < MW; ++a)
#pragma unroll
            for (int f = 0; f < NF; ++f)
            {
                acc[a][f][0] = r[a][f][0]; acc[a][f][1] = r[a][f][1];
                acc[a][f][2] = r[a][f][2]; acc[a][f][3] = r[a][f][3];
            }
    }

    int const g = lane >> 2, t = lane & 3;
    if constexpr (!C::STAGE_OUT)
    {
#pragma unroll
        for (int a = 0; a < MW; ++a)
#pragma unroll
            for (int f = 0; f < NF; ++f)
            {
                int const m = f * 8 + 2 * t, n = tile * BW + (warp * MW + a) * 16 + g;
#pragma unroll
                for (int e = 0; e < 4; ++e)
                {
                    int const mm = m + (e & 1), nn = n + 8 * (e >> 1);
                    if (mm < M && nn < N)
                        out[int64_t(mm) * N + nn] = __float2bfloat16_rn(acc[a][f][e]);
                }
            }
        return;
    }
    else
    {
        // Stage the bf16 tile as [token][weight row] in the ring, once every warp is done reading it, then
        // 16-byte coalesced stores.
        if (S == 1)
            consumer_sync();
        __nv_bfloat16* const so = reinterpret_cast<__nv_bfloat16*>(sgen);
#pragma unroll
        for (int a = 0; a < MW; ++a)
#pragma unroll
            for (int f = 0; f < NF; ++f)
            {
                int const m = f * 8 + 2 * t, n = (warp * MW + a) * 16 + g;
                so[m * C::OUT_LD + n] = __float2bfloat16_rn(acc[a][f][0]);
                so[(m + 1) * C::OUT_LD + n] = __float2bfloat16_rn(acc[a][f][1]);
                so[m * C::OUT_LD + n + 8] = __float2bfloat16_rn(acc[a][f][2]);
                so[(m + 1) * C::OUT_LD + n + 8] = __float2bfloat16_rn(acc[a][f][3]);
            }
        consumer_sync();
        int const n0 = tile * BW;
        constexpr int CH = BW / 8;  // 16-byte chunks per row
        for (int i = tid; i < NF * 8 * CH; i += NCT)
        {
            int const m = i / CH, c = i % CH, n = n0 + c * 8;
            if (m < M && n < N)
            {
                uint4 const v = *reinterpret_cast<uint4 const*>(so + m * C::OUT_LD + c * 8);
                if (n + 8 <= N)
                    *reinterpret_cast<uint4*>(out + int64_t(m) * N + n) = v;
                else
                    for (int e = 0; e < N - n; ++e)
                        out[int64_t(m) * N + n + e] = so[m * C::OUT_LD + c * 8 + e];
            }
        }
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

// [rows][k] bf16, k contiguous; box = BK x box_rows, 64B (BK 32) or 128B (BK 64) swizzle; rows past `rows` read 0.
CUtensorMap make_map(void const* ptr, int64_t rows, int64_t k, int box_rows, CUtensorMapL2promotion promo)
{
    CUtensorMap m;
    cuuint64_t dim[2] = {(cuuint64_t) k, (cuuint64_t) rows};
    cuuint64_t stride[1] = {(cuuint64_t) k * 2};
    cuuint32_t box[2] = {BK, (cuuint32_t) box_rows};
    cuuint32_t estr[2] = {1, 1};
    CUresult r = encode_fn()(&m, CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, 2, const_cast<void*>(ptr), dim, stride, box, estr,
        CU_TENSOR_MAP_INTERLEAVE_NONE, BK == 32 ? CU_TENSOR_MAP_SWIZZLE_64B : CU_TENSOR_MAP_SWIZZLE_128B, promo,
        CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
    TORCH_CHECK(r == CUDA_SUCCESS, "cuTensorMapEncodeTiled failed: ", int(r));
    return m;
}

template <int NF>
void launch(torch::Tensor const& x, torch::Tensor const& w, torch::Tensor& y, torch::Tensor& ws,
    torch::Tensor& counters, int S)
{
    using C = Cfg<NF>;
    int const M = int(x.size(0)), K = int(x.size(1)), N = int(w.size(0));
    static bool const attr = []() {
        cudaFuncSetAttribute(dsk_kernel<NF>, cudaFuncAttributeMaxDynamicSharedMemorySize, C::SMEM);
        return true;
    }();
    (void) attr;
    int const tiles = (N + BW - 1) / BW, iters = (K + BKS - 1) / BKS;
    TORCH_CHECK(S >= 1 && S <= iters, "bad split count");
    TORCH_CHECK(S == 1 || (ws.numel() >= int64_t(tiles) * S * MW * NF * NCT * 4 && counters.numel() >= tiles),
        "workspace too small");
    CUtensorMap const tw = make_map(w.data_ptr(), N, K, BW, W_PROMO_);
    CUtensorMap const tx = make_map(x.data_ptr(), M, K, NF * 8, CU_TENSOR_MAP_L2_PROMOTION_L2_256B);
    dsk_kernel<NF><<<tiles * S, THREADS, C::SMEM, at::cuda::getCurrentCUDAStream()>>>(tw, tx,
        reinterpret_cast<__nv_bfloat16*>(y.data_ptr()), ws.data_ptr<float>(), counters.data_ptr<int>(), M, N, iters,
        S, tiles);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}

} // namespace

int64_t dsk_workspace_floats(int64_t m, int64_t n, int64_t s)
{
    int64_t const nf = (m + 7) / 8, tiles = (n + BW - 1) / BW;
    return s > 1 ? tiles * s * MW * nf * NCT * 4 : 1;
}
int64_t dsk_tiles(int64_t n) { return (n + BW - 1) / BW; }
int64_t dsk_stages(int64_t m)
{
    switch ((m + 7) / 8)
    {
    case 9: return Cfg<9>::ST; case 10: return Cfg<10>::ST; case 11: return Cfg<11>::ST; case 12: return Cfg<12>::ST;
    case 13: return Cfg<13>::ST; case 14: return Cfg<14>::ST; case 15: return Cfg<15>::ST; case 16: return Cfg<16>::ST;
    }
    return 0;
}

// y = x @ w.T for 65 <= M <= 128. ws: dsk_workspace_floats fp32; counters: >= dsk_tiles int32, zero on first use.
void dsk(torch::Tensor x, torch::Tensor w, torch::Tensor y, torch::Tensor ws, torch::Tensor counters, int64_t s)
{
    c10::cuda::CUDAGuard guard(x.device());
    TORCH_CHECK(x.dtype() == torch::kBFloat16 && w.dtype() == torch::kBFloat16 && y.dtype() == torch::kBFloat16);
    TORCH_CHECK(x.is_contiguous() && w.is_contiguous() && y.is_contiguous() && w.size(1) == x.size(1));
    TORCH_CHECK(x.size(1) % 8 == 0, "TMA needs 16-byte rows");
    int const S = int(s);
    switch ((x.size(0) + 7) / 8)
    {
    case 9: launch<9>(x, w, y, ws, counters, S); break;
    case 10: launch<10>(x, w, y, ws, counters, S); break;
    case 11: launch<11>(x, w, y, ws, counters, S); break;
    case 12: launch<12>(x, w, y, ws, counters, S); break;
    case 13: launch<13>(x, w, y, ws, counters, S); break;
    case 14: launch<14>(x, w, y, ws, counters, S); break;
    case 15: launch<15>(x, w, y, ws, counters, S); break;
    case 16: launch<16>(x, w, y, ws, counters, S); break;
    default: TORCH_CHECK(false, "dsk: M must be in 65..128");
    }
}
"""

CPP_SRC = """
int64_t dsk_workspace_floats(int64_t m, int64_t n, int64_t s);
int64_t dsk_tiles(int64_t n);
int64_t dsk_stages(int64_t m);
void dsk(torch::Tensor x, torch::Tensor w, torch::Tensor y, torch::Tensor ws, torch::Tensor counters, int64_t s);
"""

W_PROMO = "CU_TENSOR_MAP_L2_PROMOTION_L2_256B"
FUNCTIONS = ["dsk_workspace_floats", "dsk_tiles", "dsk_stages", "dsk"]


def config(name):
    return {**BASE, **CONFIGS[name]}


def config_flags(name):
    c = config(name)
    return ([f"-D{key}_={c[key]}" for key in ("WARPS", "MW", "BK", "KSUB", "STAGES", "CTAS_PER_SM", "W_EVICT_FIRST",
                                               "X_EVICT_LAST")] + [f"-DW_PROMO_={W_PROMO}"])


def plan(m, n, k):
    return ROUTES.get((m, n, k))


_exts = {name: cuda.load("gemm_dsk", CUDA_SRC, CPP_SRC, FUNCTIONS, extra_cuda_cflags=config_flags(name))
         for name in CONFIGS}
_state = {"keep": []}


def _linear(x, w):
    previous = (torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction,
                torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction_split_k)
    try:
        torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = (False, True)
        return torch.nn.functional.linear(x, w)
    finally:
        torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = previous


def _buffers(floats, tiles):
    # Grown buffers stay alive: graphs captured earlier still point at the old ones.
    ws, cnt = _state.get("ws"), _state.get("cnt")
    if ws is None or ws.numel() < floats:
        ws = _state["ws"] = torch.empty(floats, device="cuda", dtype=torch.float32)
        _state["keep"].append(ws)
    if cnt is None or cnt.numel() < tiles:
        cnt = _state["cnt"] = torch.zeros(max(tiles, 1024), device="cuda", dtype=torch.int32)
        _state["keep"].append(cnt)
    return ws, cnt


def prepare(state=None):
    floats = max([1] + [int(_exts[c].dsk_workspace_floats(m, n, s)) for (m, n, k), (c, s) in ROUTES.items()])
    _buffers(floats, 1024)


def kernel_fn(inputs):
    x, w = inputs["x"], inputs["w"]
    p = plan(x.shape[0], w.shape[0], x.shape[1])
    if p is None:
        return _linear(x, w)
    name, s = p
    ext = _exts[name]
    ws, cnt = _buffers(int(ext.dsk_workspace_floats(x.shape[0], w.shape[0], s)), int(ext.dsk_tiles(w.shape[0])))
    y = torch.empty((x.shape[0], w.shape[0]), device=x.device, dtype=torch.bfloat16)
    ext.dsk(x, w, y, ws, cnt, s)
    return y
