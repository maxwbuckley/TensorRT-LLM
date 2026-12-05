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
# Vendored from ApertusBench origin/agent/codex-fusion@2109d09010:agents/task11/vendor/kbench/problems/gemm_c12w_prefill/bf16_ws.py
"""Persistent warp-specialized bf16 GEMM for SM120: Y[M,N] = X[M,K] @ W[N,K]^T, fp32 accumulation, bf16 out.

A STAGES-deep smem ring is filled with cp.async.bulk.tensor (64B swizzle, BK = 32) STAGES-1 k-iterations ahead;
eight warps (64x64 warp tiles) run ldmatrix + mma.sync m16n8k16 and sync only through per-stage mbarriers
(full: TMA transaction bytes; empty: one arrival per warp). The kernel is persistent (one CTA per SM), so the
loads of the next work item are in flight while the warps run the epilogue. There is no dedicated producer
warp: a ninth warp puts three warps on one SM sub-partition's register file, which caps every thread at 168
registers (spills); thread 0 issues the loads instead, so each thread may use 255.

Scheduling is data-parallel + stream-K. With T tiles on G CTAs (T = q*G + r): (q-1)*G tiles run as full
data-parallel waves (tile c + i*G), and the last G + r tiles (all T if q = 0) are split evenly in k-iterations
across the G CTAs, so no wave runs part-empty. A CTA's split tile segments run in this order: the segment that
does not reach the end of K first (its fp32 partial goes to the CTA's workspace slot, then a release flag),
then full tiles, and last the segment that ends a tile started by earlier CTAs: it adds their partials (in
CTA order, ready by then) and writes bf16.
Every CTA starts its stream-K range at the same time and runs at most two k-phases, so concurrent CTAs read
the same k-slices and L2 keeps the operand reuse of a data-parallel wave. Flags are reset by their reader,
so the workspace needs zeroing once, and the kernel is CUDA-graph safe. The summation order differs from a
single-pass GEMM only by the fp32 partial adds.
"""

import torch

from kbench import cuda

WARPS_M = 4      # CTA tile = (64*WARPS_M) x (64*WARPS_N)
WARPS_N = 2
STAGES = 4
GROUP_M = 16      # tile raster: GROUP_M row-blocks, then the next group
MIN_SK_ITERS = 8  # fewer CTAs than SMs when a tiny problem would give each one less than this

CUDA_SRC = r"""
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <cuda.h>
#include <cuda_bf16.h>
#include <cstdint>

namespace {

constexpr int BK = 32, MT = 4, NT = 8;
constexpr int BM = 64 * WARPS_M_, BN = 64 * WARPS_N_;
constexpr int NCW = WARPS_M_ * WARPS_N_, NCT = NCW * 32, THREADS = NCT;
constexpr int A_BYTES = BM * BK * 2, B_BYTES = BN * BK * 2, STAGE_BYTES = A_BYTES + B_BYTES;
constexpr int BAR_OFF = STAGES_ * STAGE_BYTES;
constexpr int SMEM = BAR_OFF + 2 * STAGES_ * 8 + 1024;
constexpr int ACC = MT * NT * 4;  // fp32 accumulators per consumer thread
static_assert(BM <= 256 && BN <= 256, "TMA box");
static_assert(SMEM <= 99 * 1024, "SM120 smem per block");

// [rows][32] bf16 tile with the TMA 64B swizzle; cc = 16-byte chunk 0..3.
__device__ __forceinline__ uint32_t swz(int r, int cc) { return r * 64 + ((cc ^ ((r >> 1) & 3)) << 4); }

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
__device__ __forceinline__ void ldsm4(uint32_t& a, uint32_t& b, uint32_t& c, uint32_t& d, uint32_t addr)
{
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(a), "=r"(b), "=r"(c), "=r"(d) : "r"(addr));
}
__device__ __forceinline__ void mma(float* c, uint32_t const* a, uint32_t b0, uint32_t b1)
{
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, "
                 "{%0,%1,%2,%3};\n"
                 : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
__device__ __forceinline__ uint32_t pack(float lo, float hi)
{
    __nv_bfloat162 v = __floats2bfloat162_rn(lo, hi);
    return reinterpret_cast<uint32_t&>(v);
}
__device__ __forceinline__ void consumer_sync() { asm volatile("bar.sync 1, %0;\n" ::"n"(NCT) : "memory"); }
__device__ __forceinline__ int ld_acquire(int const* p)
{
    int v;
    asm volatile("ld.acquire.gpu.global.b32 %0, [%1];\n" : "=r"(v) : "l"(p) : "memory");
    return v;
}
__device__ __forceinline__ void st_release(int* p, int v)
{
    asm volatile("st.release.gpu.global.b32 [%0], %1;\n" ::"l"(p), "r"(v) : "memory");
}

struct Sched
{
    int n_m, n_n, tiles, iters;  // row blocks, column blocks, tiles, k-iterations per tile
    int dp_tiles;                // tiles [0, dp_tiles) are data-parallel
    int64_t sk_iters;            // k-iterations of tiles [dp_tiles, tiles), split evenly over the grid
};

struct Item
{
    int tile, kb, ke;
};

__device__ __forceinline__ int64_t sk_start(Sched const& s, int c) { return s.sk_iters * c / gridDim.x; }

// Work items of CTA c, in execution order.
__device__ __forceinline__ int n_items(Sched const& s, int c)
{
    int const G = gridDim.x;
    int n = c < s.dp_tiles ? (s.dp_tiles - 1 - c) / G + 1 : 0;
    int64_t const s0 = sk_start(s, c), s1 = sk_start(s, c + 1);
    if (s1 > s0)
        n += int((s1 - 1) / s.iters - s0 / s.iters) + 1;
    return n;
}
__device__ __forceinline__ Item get_item(Sched const& s, int c, int i)
{
    int const G = gridDim.x;
    int const n_dp = c < s.dp_tiles ? (s.dp_tiles - 1 - c) / G + 1 : 0;
    if (i < n_dp)
        return {c + i * G, 0, s.iters};
    i -= n_dp;
    int64_t const s0 = sk_start(s, c), s1 = sk_start(s, c + 1);
    int const t0 = int(s0 / s.iters), t1 = int((s1 - 1) / s.iters);
    // Order: the segment that stops short of K first (its partial is then ready early), full tiles, and the
    // segment that ends a tile started by earlier CTAs last (their partials are ready by then).
    int t = t0;
    if (t1 > t0)
    {
        bool const head = s1 % s.iters != 0, tail = s0 % s.iters != 0;
        int const lo = t0 + tail;
        if (head && i-- == 0)
            t = t1;
        else
            t = i < t1 - head - lo + 1 ? lo + i : t0;
    }
    int64_t const tb = int64_t(t) * s.iters;
    int const kb = int(max(s0, tb) - tb), ke = int(min(s1, tb + s.iters) - tb);
    return {s.dp_tiles + t, kb, ke};
}
__device__ __forceinline__ void tile_coords(Sched const& s, int t, int& mb, int& nb)
{
    int const per_group = GROUP_M_ * s.n_n;
    int const g = t / per_group, first = g * GROUP_M_;
    int const gm = min(GROUP_M_, s.n_m - first);
    int const r = t - g * per_group;
    mb = first + r % gm;
    nb = r / gm;
}

struct Cursor
{
    int item, k, ke, mb, nb;
    uint32_t j;  // k-iterations issued so far
};
__device__ __forceinline__ void next_item(Cursor& p, Sched const& s, int c, int items)
{
    if (++p.item < items)
    {
        Item const w = get_item(s, c, p.item);
        p.k = w.kb;
        p.ke = w.ke;
        tile_coords(s, w.tile, p.mb, p.nb);
    }
}
__device__ __forceinline__ void produce(Cursor& p, Sched const& s, int c, int items, uint32_t sbase, uint32_t full,
    uint32_t empty, CUtensorMap const* ta, CUtensorMap const* tb)
{
    if (p.item >= items)
        return;
    int const st = p.j % STAGES_;
    if (p.j >= STAGES_)
        bar_wait(empty + 8 * st, ((p.j / STAGES_) - 1) & 1);
    uint32_t const dst = sbase + st * STAGE_BYTES;
    bar_expect(full + 8 * st, STAGE_BYTES);
    tma2(dst, ta, p.k * BK, p.mb * BM, full + 8 * st);
    tma2(dst + A_BYTES, tb, p.k * BK, p.nb * BN, full + 8 * st);
    ++p.j;
    if (++p.k == p.ke)
        next_item(p, s, c, items);
}

__global__ void __launch_bounds__(THREADS, 1)
gemm_ws_kernel(__grid_constant__ const CUtensorMap ta, __grid_constant__ const CUtensorMap tb,
    __nv_bfloat16* __restrict__ out, float* __restrict__ ws, int* __restrict__ flags, int M, int N, Sched s)
{
    extern __shared__ uint8_t smem_raw[];
    uint32_t const sbase = (static_cast<uint32_t>(__cvta_generic_to_shared(smem_raw)) + 1023) & ~1023u;
    uint32_t const full = sbase + BAR_OFF, empty = full + 8 * STAGES_;
    int const tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    int const c = blockIdx.x;
    int const items = n_items(s, c);

    if (tid == 0)
    {
        for (int i = 0; i < STAGES_; ++i)
        {
            bar_init(full + 8 * i, 1);
            bar_init(empty + 8 * i, NCW);
        }
        asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
    }
    __syncthreads();

    // Loads run STAGES-1 k-iterations ahead of the consumers, issued by thread 0 (its own cursor over the
    // same work items); before reusing a stage it waits for all warps to release it.
    Cursor pc{-1, 0, 0, 0, 0, 0u};
    if (tid == 0)
    {
        next_item(pc, s, c, items);
        for (int j = 0; j < STAGES_ - 1; ++j)
            produce(pc, s, c, items, sbase, full, empty, &ta, &tb);
    }

    int const wm = warp / WARPS_N_, wn = warp % WARPS_N_;
    uint32_t it = 0;
    for (int i = 0; i < items; ++i)
    {
        Item const w = get_item(s, c, i);
        int mb, nb;
        tile_coords(s, w.tile, mb, nb);
        float acc[MT][NT][4];
#pragma unroll
        for (int a = 0; a < MT; ++a)
#pragma unroll
            for (int b = 0; b < NT; ++b)
                acc[a][b][0] = acc[a][b][1] = acc[a][b][2] = acc[a][b][3] = 0.f;

        for (int k = w.kb; k < w.ke; ++k, ++it)
        {
            if (tid == 0)
                produce(pc, s, c, items, sbase, full, empty, &ta, &tb);
            int const st = it % STAGES_;
            bar_wait(full + 8 * st, (it / STAGES_) & 1);
            uint32_t const sa = sbase + st * STAGE_BYTES, sb = sa + A_BYTES;
#pragma unroll
            for (int kk = 0; kk < BK / 16; ++kk)
            {
                uint32_t af[MT][4], bf[NT][2];
#pragma unroll
                for (int a = 0; a < MT; ++a)
                    ldsm4(af[a][0], af[a][1], af[a][2], af[a][3],
                        sa + swz(wm * 64 + a * 16 + (lane & 15), 2 * kk + (lane >> 4)));
#pragma unroll
                for (int p = 0; p < NT / 2; ++p)
                    ldsm4(bf[2 * p][0], bf[2 * p][1], bf[2 * p + 1][0], bf[2 * p + 1][1],
                        sb + swz(wn * 64 + p * 16 + (lane >> 4) * 8 + (lane & 7), 2 * kk + ((lane >> 3) & 1)));
#pragma unroll
                for (int a = 0; a < MT; ++a)
#pragma unroll
                    for (int b = 0; b < NT; ++b)
                        mma(acc[a][b], af[a], bf[b][0], bf[b][1]);
            }
            __syncwarp();
            if (lane == 0)
                bar_arrive(empty + 8 * st);
        }

        bool const finishes = w.ke == s.iters;
        if (!finishes)
        {
            // Partial: fp32 accumulators in fragment order to this CTA's slot, then release the flag.
            float4* slot = reinterpret_cast<float4*>(ws + int64_t(c) * (ACC * NCT));
#pragma unroll
            for (int a = 0; a < MT; ++a)
#pragma unroll
                for (int b = 0; b < NT; ++b)
                    __stcg(slot + (a * NT + b) * NCT + tid, make_float4(acc[a][b][0], acc[a][b][1], acc[a][b][2], acc[a][b][3]));
            consumer_sync();
            if (tid == 0)
            {
                __threadfence();
                st_release(flags + c, 1);
            }
            continue;
        }
        if (w.kb > 0)
        {
            // Earlier segments of this tile belong to CTAs c-1, c-2, ...: add them in CTA order.
            int64_t const tile_first = int64_t(w.tile - s.dp_tiles) * s.iters;
            int first = c - 1;
            while (first > 0 && sk_start(s, first) > tile_first)
                --first;
            if (tid == 0)
                for (int p = first; p < c; ++p)
                    if (sk_start(s, p + 1) > sk_start(s, p))
                        while (ld_acquire(flags + p) == 0)
                            __nanosleep(64);
            consumer_sync();
            for (int p = c - 1; p >= first; --p)
            {
                if (sk_start(s, p + 1) == sk_start(s, p))
                    continue;
                float4 const* slot = reinterpret_cast<float4 const*>(ws + int64_t(p) * (ACC * NCT));
#pragma unroll
                for (int a = 0; a < MT; ++a)
#pragma unroll
                    for (int b = 0; b < NT; ++b)
                    {
                        float4 const v = __ldcg(slot + (a * NT + b) * NCT + tid);
                        acc[a][b][0] += v.x;
                        acc[a][b][1] += v.y;
                        acc[a][b][2] += v.z;
                        acc[a][b][3] += v.w;
                    }
            }
            consumer_sync();
            if (tid == 0)
                for (int p = first; p < c; ++p)
                    flags[p] = 0;
        }
        int const row0 = mb * BM + wm * 64 + (lane >> 2);
        int const col0 = nb * BN + wn * 64 + 2 * (lane & 3);
#pragma unroll
        for (int a = 0; a < MT; ++a)
        {
            int const r = row0 + a * 16;
#pragma unroll
            for (int b = 0; b < NT; ++b)
            {
                int const col = col0 + b * 8;
                if (col < N)
                {
                    if (r < M)
                        *reinterpret_cast<uint32_t*>(out + int64_t(r) * N + col) = pack(acc[a][b][0], acc[a][b][1]);
                    if (r + 8 < M)
                        *reinterpret_cast<uint32_t*>(out + int64_t(r + 8) * N + col) = pack(acc[a][b][2], acc[a][b][3]);
                }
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

// [rows][k] bf16, k contiguous; box = BK x box_rows with the 64B swizzle.
CUtensorMap make_map(void const* ptr, int64_t rows, int64_t k, int box_rows)
{
    CUtensorMap m;
    cuuint64_t dim[2] = {(cuuint64_t) k, (cuuint64_t) rows};
    cuuint64_t stride[1] = {(cuuint64_t) k * 2};
    cuuint32_t box[2] = {BK, (cuuint32_t) box_rows};
    cuuint32_t estr[2] = {1, 1};
    CUresult r = encode_fn()(&m, CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, 2, const_cast<void*>(ptr), dim, stride, box, estr,
        CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_64B, CU_TENSOR_MAP_L2_PROMOTION_L2_256B,
        CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
    TORCH_CHECK(r == CUDA_SUCCESS, "cuTensorMapEncodeTiled failed: ", int(r));
    return m;
}

} // namespace

int64_t gemm_ws_workspace_floats(int64_t sms) { return sms * ACC * NCT; }

// y = x @ w.T. ws: >= sms * BM * BN fp32; flags: >= sms int32, zero on first use (the kernel restores zero).
void gemm_ws(torch::Tensor x, torch::Tensor w, torch::Tensor y, torch::Tensor ws, torch::Tensor flags, int64_t sms)
{
    c10::cuda::CUDAGuard guard(x.device());
    int64_t const M = x.size(0), K = x.size(1), N = w.size(0);
    TORCH_CHECK(x.dtype() == torch::kBFloat16 && w.dtype() == torch::kBFloat16 && y.dtype() == torch::kBFloat16);
    TORCH_CHECK(x.is_contiguous() && w.is_contiguous() && y.is_contiguous() && w.size(1) == K);
    TORCH_CHECK(K % 8 == 0 && N % 8 == 0, "TMA needs 16-byte rows");
    static bool const attr = []() {
        cudaFuncSetAttribute(gemm_ws_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, SMEM);
        return true;
    }();
    (void) attr;
    Sched s;
    s.n_m = int((M + BM - 1) / BM);
    s.n_n = int((N + BN - 1) / BN);
    s.tiles = s.n_m * s.n_n;
    s.iters = int((K + BK - 1) / BK);
    int64_t const total = int64_t(s.tiles) * s.iters;
    int G = int(std::min<int64_t>(sms, std::max<int64_t>(1, total / MIN_SK_ITERS_)));
    if (G > s.tiles && s.iters < 2 * MIN_SK_ITERS_)
        G = s.tiles;
    TORCH_CHECK(ws.numel() >= int64_t(G) * ACC * NCT && flags.numel() >= G, "workspace too small");
    int const q = s.tiles / G, r = s.tiles % G;
    s.dp_tiles = r == 0 ? s.tiles : std::max(0, (q - 1) * G);
    s.sk_iters = int64_t(s.tiles - s.dp_tiles) * s.iters;
    CUtensorMap const ta = make_map(x.data_ptr(), M, K, BM);
    CUtensorMap const tb = make_map(w.data_ptr(), N, K, BN);
    gemm_ws_kernel<<<G, THREADS, SMEM, at::cuda::getCurrentCUDAStream()>>>(ta, tb,
        reinterpret_cast<__nv_bfloat16*>(y.data_ptr()), ws.data_ptr<float>(), flags.data_ptr<int>(), int(M), int(N), s);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}
"""

CPP_SRC = """
int64_t gemm_ws_workspace_floats(int64_t sms);
void gemm_ws(torch::Tensor x, torch::Tensor w, torch::Tensor y, torch::Tensor ws, torch::Tensor flags, int64_t sms);
"""

FLAGS = [f"-DWARPS_M_={WARPS_M}", f"-DWARPS_N_={WARPS_N}", f"-DSTAGES_={STAGES}", f"-DGROUP_M_={GROUP_M}",
         f"-DMIN_SK_ITERS_={MIN_SK_ITERS}"]

_ext = cuda.load("gemm_prefill_ws", CUDA_SRC, CPP_SRC, ["gemm_ws_workspace_floats", "gemm_ws"],
                 extra_cuda_cflags=FLAGS)
_state = {}


def _linear(x, w):
    previous = (torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction,
                torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction_split_k)
    try:
        torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = (False, True)
        return torch.nn.functional.linear(x, w)
    finally:
        torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = previous


def prepare(state=None):
    if not _state:
        sms = torch.cuda.get_device_properties(0).multi_processor_count
        _state["sms"] = sms
        _state["ws"] = torch.empty(_ext.gemm_ws_workspace_floats(sms), device="cuda", dtype=torch.float32)
        _state["flags"] = torch.zeros(sms, device="cuda", dtype=torch.int32)


def kernel_fn(inputs):
    x, w = inputs["x"], inputs["w"]
    if x.shape[1] % 8 or w.shape[0] % 8:
        return _linear(x, w)
    prepare()
    y = torch.empty((x.shape[0], w.shape[0]), device=x.device, dtype=torch.bfloat16)
    _ext.gemm_ws(x, w, y, _state["ws"], _state["flags"], _state["sms"])
    return y
