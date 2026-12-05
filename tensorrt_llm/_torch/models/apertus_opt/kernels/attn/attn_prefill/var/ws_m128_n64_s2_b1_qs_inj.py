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
# Vendored from ApertusBench origin/agent/claude-attn:kbench/problems/attn_prefill/var/ws_m128_n64_s2_b1_qs_inj.py (sha256 7c4dc7d20e4e).
"""FlashAttention-2 style causal prefill for SM120 with a TMA producer warp and per-stage mbarriers.

Injection build of ws_m128_n64_s2_b1_qs.py (promoted, job 20261030-025828-claude-attn-5d3d): device code
unchanged; adds fa2ws_prefill_into, which writes into a caller-provided output (the engine's buffer).

Same math and fragment layout as fa2.py (Q fragments in registers unless Q_SMEM, mma.sync m16n8k16, fp32 online
softmax with ex2.approx, bf16 P), but the K/V ring is filled by one producer warp with
cp.async.bulk.tensor (128B swizzle, two 64-column boxes per tile), and consumers synchronise only
through per-stage mbarriers (full: TMA transaction bytes; empty: one arrival per consumer warp).
There is no CTA-wide barrier inside the KV loop, so consumer warps drift apart and one warp's
softmax overlaps another's MMAs, which fa2.py's per-tile __syncthreads prevents.

Scheduling as in fa2.py: blockIdx.x = q head (KV groups adjacent), blockIdx.y = Q tile
heaviest-first, blockIdx.z = sequence. TMA zero-fills rows past the end of the packed tensor;
rows of the next sequence are masked by the causal test (their key index exceeds every valid row).
"""

from kbench import cuda

BM = 128         # query rows per CTA (16 per consumer warp)
BN = 64          # keys per KV tile
STAGES = 2       # K/V ring depth
MIN_BLOCKS = 1   # __launch_bounds__ min blocks per SM
Q_SMEM = 1       # 1: re-read Q fragments from smem every KV tile instead of holding them (-32 regs)

CUDA_SRC = r"""
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <cuda.h>
#include <cuda_bf16.h>
#include <cstdint>

namespace {

constexpr int H = 32, HKV = 8, D = 128, GRP = H / HKV;
constexpr int ROW = (H + 2 * HKV) * D;
constexpr int NW = BM_ / 16, THREADS = (NW + 1) * 32;
constexpr int TILE_Q = BM_ * D * 2, TILE_KV = BN_ * D * 2;
constexpr int STAGE_BYTES = 2 * TILE_KV;
constexpr int Q_OFF = STAGES_ * STAGE_BYTES;
constexpr int BAR_OFF = Q_OFF + TILE_Q;           // full[S], empty[S], qfull
constexpr int SMEM = BAR_OFF + (2 * STAGES_ + 1) * 8 + 1024;   // + alignment slack
static_assert(BM_ <= 256 && BN_ <= 256, "TMA box");

// [rows][128] bf16 tile stored as two [rows][64] halves with the TMA 128B swizzle;
// cc = 16-byte chunk index 0..15 along the 128 columns.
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
fa2ws_kernel(__grid_constant__ const CUtensorMap tq, __grid_constant__ const CUtensorMap tk,
    __grid_constant__ const CUtensorMap tv, int const* __restrict__ cu, __nv_bfloat16* __restrict__ out,
    int n_qtiles, float scale_log2)
{
    extern __shared__ uint8_t smem_raw[];
    uint32_t const sraw = static_cast<uint32_t>(__cvta_generic_to_shared(smem_raw));
    uint32_t const sbase = (sraw + 1023) & ~1023u;
    int const h = blockIdx.x, b = blockIdx.z;
    int const qt = n_qtiles - 1 - blockIdx.y;
    int const seq0 = cu[b], n = cu[b + 1] - seq0;
    int const q0 = qt * BM_;
    if (q0 >= n)
        return;
    int const tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    int const hk = h / GRP;
    int const q_end = min(q0 + BM_, n);
    int const n_kv = (q_end + BN_ - 1) / BN_;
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
        // Producer: one elected lane issues every TMA.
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
                int const row = seq0 + j * BN_;
                bar_expect(full + 8 * s, STAGE_BYTES);
                tma3(st, &tk, 0, hk, row, full + 8 * s);
                tma3(st + BN_ * 128, &tk, 64, hk, row, full + 8 * s);
                tma3(st + TILE_KV, &tv, 0, hk, row, full + 8 * s);
                tma3(st + TILE_KV + BN_ * 128, &tv, 64, hk, row, full + 8 * s);
            }
        }
        return;
    }

    // Consumers.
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
    int const row0 = q0 + warp * 16 + (lane >> 2);
    int const warp_first = q0 + warp * 16, warp_last = warp_first + 15;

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
                    if (c > row0) sc[i][0] = -INFINITY;
                    if (c + 1 > row0) sc[i][1] = -INFINITY;
                    if (c > row0 + 8) sc[i][2] = -INFINITY;
                    if (c + 1 > row0 + 8) sc[i][3] = -INFINITY;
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

// 3-D view (128 elements of one head, heads, tokens) of the packed qkv starting at `ptr`.
CUtensorMap make_map(void* ptr, int heads, int64_t total, int box_rows)
{
    CUtensorMap m;
    cuuint64_t dim[3] = {D, (cuuint64_t) heads, (cuuint64_t) total};
    cuuint64_t stride[2] = {D * 2, ROW * 2};
    cuuint32_t box[3] = {64, 1, (cuuint32_t) box_rows};
    cuuint32_t estr[3] = {1, 1, 1};
    CUresult r = encode_fn()(&m, CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, 3, ptr, dim, stride, box, estr,
        CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_128B, CU_TENSOR_MAP_L2_PROMOTION_L2_128B,
        CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
    TORCH_CHECK(r == CUDA_SUCCESS, "cuTensorMapEncodeTiled failed: ", int(r));
    return m;
}

} // namespace

// Writes into `out` (rows of H*D bf16, row stride H*D) for `batch` sequences given by cu_seqlens[0..batch];
// qkv rows (packed Q|K|V, row stride ROW elements) are the batch's tokens, sum of lengths == qkv.size(0).
// Used by the model injection (apertus_bench/inject/fa2_prefill.py) on the engine's own buffers.
void fa2ws_prefill_into(torch::Tensor qkv, torch::Tensor cu_seqlens, int64_t batch, int64_t max_seqlen, torch::Tensor out)
{
    c10::cuda::CUDAGuard guard(qkv.device());
    TORCH_CHECK(qkv.is_cuda() && qkv.dtype() == torch::kBFloat16 && qkv.dim() == 2 && qkv.size(1) == ROW
        && qkv.stride(1) == 1 && qkv.stride(0) == ROW, "fa2ws: qkv must be [T, 6144] bf16 with row stride 6144");
    TORCH_CHECK(out.is_cuda() && out.dtype() == torch::kBFloat16 && out.numel() == qkv.size(0) * H * D
        && out.is_contiguous(), "fa2ws: out must be contiguous bf16 [T, 32 * 128]");
    TORCH_CHECK(cu_seqlens.dtype() == torch::kInt32 && cu_seqlens.is_cuda() && cu_seqlens.numel() >= batch + 1);
    int64_t const total = qkv.size(0);
    static bool const attr = []() {
        cudaFuncSetAttribute(fa2ws_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, SMEM);
        return true;
    }();
    (void) attr;
    auto* base = reinterpret_cast<__nv_bfloat16*>(qkv.data_ptr());
    CUtensorMap const tq = make_map(base, H, total, BM_);
    CUtensorMap const tk = make_map(base + H * D, HKV, total, BN_);
    CUtensorMap const tv = make_map(base + (H + HKV) * D, HKV, total, BN_);
    int const n_qtiles = (max_seqlen + BM_ - 1) / BM_;
    dim3 const grid(H, n_qtiles, batch);
    float const scale_log2 = 1.4426950408889634f / sqrtf(float(D));
    fa2ws_kernel<<<grid, THREADS, SMEM, at::cuda::getCurrentCUDAStream()>>>(
        tq, tk, tv, cu_seqlens.data_ptr<int>(), reinterpret_cast<__nv_bfloat16*>(out.data_ptr()), n_qtiles, scale_log2);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}

torch::Tensor fa2ws_prefill(torch::Tensor qkv, torch::Tensor cu_seqlens, int64_t max_seqlen, int64_t total)
{
    TORCH_CHECK(qkv.size(0) == total);
    auto out = torch::empty({total, H * D}, qkv.options());
    fa2ws_prefill_into(qkv, cu_seqlens, cu_seqlens.size(0) - 1, max_seqlen, out);
    return out;
}
"""

CPP_SRC = ("torch::Tensor fa2ws_prefill(torch::Tensor qkv, torch::Tensor cu_seqlens, int64_t max_seqlen, int64_t total);\n"
           "void fa2ws_prefill_into(torch::Tensor qkv, torch::Tensor cu_seqlens, int64_t batch, int64_t max_seqlen, "
           "torch::Tensor out);")

FLAGS = [f"-DBM_={BM}", f"-DBN_={BN}", f"-DSTAGES_={STAGES}", f"-DMIN_BLOCKS_={MIN_BLOCKS}",
         f"-DQ_SMEM_={Q_SMEM}"]

FUNCTIONS = ["fa2ws_prefill", "fa2ws_prefill_into"]

_ext = cuda.load("attn_prefill_fa2ws", CUDA_SRC, CPP_SRC, FUNCTIONS, extra_cuda_cflags=FLAGS)


def kernel_fn(inputs):
    return _ext.fa2ws_prefill(inputs["qkv"], inputs["cu_seqlens"], inputs["max_seqlen"], inputs["total"])
