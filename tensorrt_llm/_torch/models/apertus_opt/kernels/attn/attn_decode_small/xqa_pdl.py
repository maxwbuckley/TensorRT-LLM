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
# Vendored from ApertusBench origin/agent/claude-attn:kbench/problems/attn_decode_small/xqa_pdl.py (sha256 8bc21931d612).
"""t13 variant of xqa_tab.py: same kernel_mha device code and per-batch split table, plus an engine entry
`xqa_decode_ptr` that takes the layer's KV pool as a raw device pointer (the fused qk-norm/RoPE/KV-append path no
longer calls TRT-LLM's generation preprocess, which used to hand over the pool tensor) and can launch with the
programmatic-stream-serialization (PDL) attribute, as TRT-LLM's own XQA launch does (ENABLE_PDL=2 in mha.cu:
kernel_mha initialises its shared-memory barriers, issues griddepcontrol.launch_dependents, then
griddepcontrol.wait before touching q or the cache, so it may start while the producer of q/KV is finishing and
still sees all of its writes). kbench timing uses kernel_fn (no PDL), identical to xqa_tab.py.

TRT-LLM's decode attention kernel (XQA `kernel_mha`), standalone.

This is the kernel the PyTorch backend runs for Apertus decode on SM120 (`kernel_mha` in the
nsys profiles, grid {multiBlock, 8, B}, block {128, 1, 2}). TRT-LLM JIT-compiles
cpp/kernels/xqa/mha.cu with NVRTC (decoderXQAImplJIT/nvrtcWrapper.cpp); here the same file
(read-only from /mnt/drive2/trtllm-build, v1.4.0rc1 + PRs 19735/19737) is compiled with nvcc
using the same macros:

    INPUT_FP16=0 DTYPE=__nv_bfloat16 HEAD_ELEMS=128 BEAM_WIDTH=1 CACHE_ELEM_ENUM=0
    TOKENS_PER_PAGE=32 HEAD_GRP_SIZE=4 M_TILESIZE=4 USE_CUSTOM_BARRIER=1 SLIDING_WINDOW=1
    LOW_PREC_OUTPUT=0 USE_INPUT_KV=0 ROPE_STYLE=0 IS_SPEC_DEC_TREE=0 SKIP_SOFTMAX_ATTN=0 NDEBUG
    --use_fast_math

Differences from the JIT build: nvcc instead of NVRTC, sm_120a instead of sm_120f, and no
GENERATE_CUBIN (that macro only swaps in NVRTC's std-header shims; device code is unchanged).
The launch mirrors DecoderXQARunner::runImpl: multi-block count from computeMultiBlockCount
(decoderXQARunnerUtils.h) with max_past_kv_length = the engine's max_seq_len (9216), which
reproduces the profiled grids (24/10/2/1 sub-sequences at batch 1/16/64/128), qScale =
q_scaling = 1 (the kernel applies 1/sqrt(128)), sliding window = max_seq_len, semaphores
zeroed once (the kernel's atom.inc wraps them back to 0), no PDL attribute.
"""

from kbench import cuda

import torch

from tensorrt_llm._torch.models.apertus_opt import paths as _apertus_paths  # vendored: path constants
XQA_DIR = str(_apertus_paths.trt_cpp_dir() / "kernels" / "xqa")

CUDA_SRC = r"""
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <cmath>
#include "mha.cu"

// decoderXQARunnerUtils.h computeMultiBlockCount (no env override).
static int trtllmMultiBlockCount(int batchSize, int numKVHeads, int historyLength, int sms)
{
    constexpr int kMinHistoryTokensPerBlock = 128, kTargetWaveFactor = 8, maxNbSubSeq = 6000;
    int mbc = historyLength / kMinHistoryTokensPerBlock;
    mbc = std::min(mbc, static_cast<int>(std::round(std::sqrt(mbc * 8.F))));
    mbc = std::max(mbc, 1);
    double wave = (double) batchSize * numKVHeads * mbc / (double) sms;
    double adj = wave / (double) kTargetWaveFactor;
    if (adj > 1.0)
        mbc = (int) std::floor(mbc / adj);
    mbc = std::max(mbc, 1);
    return std::max(std::min(mbc, maxNbSubSeq / batchSize), 1);
}

torch::Tensor xqa_decode(torch::Tensor q, torch::Tensor kv_pool, torch::Tensor page_table,
                         torch::Tensor seq_lens, int64_t max_seq_len, torch::Tensor semaphores,
                         torch::Tensor scratch, int64_t nbsub_override)
{
    c10::cuda::CUDAGuard guard(q.device());
    uint32_t const batch = q.size(0);
    uint32_t const nbKHeads = kv_pool.size(1);
    TORCH_CHECK(q.size(1) == nbKHeads * headGrpSize && q.size(2) == validElemsPerHead);
    TORCH_CHECK(kv_pool.size(2) == tokensPerPage && kv_pool.size(3) == validElemsPerHead);
    auto out = torch::empty_like(q);
    auto stream = at::cuda::getCurrentCUDAStream();

    static uint32_t const hostSmemSize = []()
    {
        uint32_t size;
        checkCuda(cudaMemcpyFromSymbol(&size, smemSize, sizeof(smemSize)));
        checkCuda(cudaFuncSetAttribute(kernel_mha, cudaFuncAttributeMaxDynamicSharedMemorySize, size));
        return size;
    }();
    static int const sms = []()
    {
        int dev, n;
        cudaGetDevice(&dev);
        cudaDeviceGetAttribute(&n, cudaDevAttrMultiProcessorCount, dev);
        return n;
    }();
    uint32_t const nbSubSeq = nbsub_override > 0 ? static_cast<uint32_t>(nbsub_override) : trtllmMultiBlockCount(batch, nbKHeads, max_seq_len, sms);
    TORCH_CHECK(semaphores.numel() >= batch * nbKHeads, "semaphores too small");

    KVCacheList<true> const cacheList{reinterpret_cast<GMemCacheHead const*>(kv_pool.data_ptr()),
        reinterpret_cast<KVCachePageIndex const*>(page_table.data_ptr()),
        reinterpret_cast<uint32_t const*>(seq_lens.data_ptr()), static_cast<uint32_t>(page_table.size(2))};
    dim3 const grid{nbSubSeq, nbKHeads, batch};
    dim3 const cta{warp_size * ctaShapeInWarps.x, ctaShapeInWarps.y, ctaShapeInWarps.z};
    auto const cfg = makeLaunchConfig(grid, cta, hostSmemSize, stream, false);
    float const qScale = 1.f;
    uint32_t const slidingWinSize = static_cast<uint32_t>(max_seq_len);
    checkCuda(cudaLaunchKernelEx(&cfg, kernel_mha, nbKHeads, slidingWinSize, qScale,
        reinterpret_cast<OutputHead*>(out.data_ptr()), reinterpret_cast<InputHead const*>(q.data_ptr()),
        static_cast<float const*>(nullptr), cacheList, batch, static_cast<float const*>(nullptr),
        reinterpret_cast<uint32_t*>(semaphores.data_ptr()), scratch.data_ptr()));
    return out;
}

// t12 injection entry: the engine's generation preprocess hands over q [B, 32, 128], the layer's KV pool (any view;
// only its base address is used, pages of [8, 32, 128] bf16 as in TRT-LLM's KVBlockArray) and the XQA page table
// [B, 2, maxPages] int32 (kv_cache_block_offsets[pool, seq_offset:+B]). nbsub = 0: TRT-LLM's heuristic on max_past_kv.
void xqa_decode_into(torch::Tensor q, torch::Tensor kv_pool, torch::Tensor page_table, torch::Tensor seq_lens,
                     int64_t max_past_kv, int64_t sliding_win, torch::Tensor semaphores, torch::Tensor scratch,
                     int64_t nbsub, torch::Tensor out)
{
    c10::cuda::CUDAGuard guard(q.device());
    uint32_t const batch = q.size(0);
    uint32_t const nbKHeads = 8;
    TORCH_CHECK(q.is_contiguous() && q.size(1) == nbKHeads * headGrpSize && q.size(2) == validElemsPerHead);
    TORCH_CHECK(out.is_contiguous() && out.numel() == q.numel());
    TORCH_CHECK(page_table.dim() == 3 && page_table.size(0) == batch && page_table.size(1) == 2
                && page_table.stride(2) == 1 && page_table.stride(1) == page_table.size(2)
                && page_table.stride(0) == 2 * page_table.size(2));
    TORCH_CHECK(seq_lens.numel() >= batch && seq_lens.is_contiguous());
    auto stream = at::cuda::getCurrentCUDAStream();
    static uint32_t const hostSmemSize = []()
    {
        uint32_t size;
        checkCuda(cudaMemcpyFromSymbol(&size, smemSize, sizeof(smemSize)));
        checkCuda(cudaFuncSetAttribute(kernel_mha, cudaFuncAttributeMaxDynamicSharedMemorySize, size));
        return size;
    }();
    static int const sms = []()
    {
        int dev, n;
        cudaGetDevice(&dev);
        cudaDeviceGetAttribute(&n, cudaDevAttrMultiProcessorCount, dev);
        return n;
    }();
    uint32_t const nbSubSeq = nbsub > 0 ? static_cast<uint32_t>(nbsub)
                                         : trtllmMultiBlockCount(batch, nbKHeads, max_past_kv, sms);
    TORCH_CHECK(semaphores.numel() >= batch * nbKHeads, "semaphores too small");
    KVCacheList<true> const cacheList{reinterpret_cast<GMemCacheHead const*>(kv_pool.data_ptr()),
        reinterpret_cast<KVCachePageIndex const*>(page_table.data_ptr()),
        reinterpret_cast<uint32_t const*>(seq_lens.data_ptr()), static_cast<uint32_t>(page_table.size(2))};
    dim3 const grid{nbSubSeq, nbKHeads, batch};
    dim3 const cta{warp_size * ctaShapeInWarps.x, ctaShapeInWarps.y, ctaShapeInWarps.z};
    auto const cfg = makeLaunchConfig(grid, cta, hostSmemSize, stream, false);
    float const qScale = 1.f;
    checkCuda(cudaLaunchKernelEx(&cfg, kernel_mha, nbKHeads, static_cast<uint32_t>(sliding_win), qScale,
        reinterpret_cast<OutputHead*>(out.data_ptr()), reinterpret_cast<InputHead const*>(q.data_ptr()),
        static_cast<float const*>(nullptr), cacheList, batch, static_cast<float const*>(nullptr),
        reinterpret_cast<uint32_t*>(semaphores.data_ptr()), scratch.data_ptr()));
}

// t13 engine entry: pool given as a device pointer (page p of the layer at pool_ptr + p * 64 KB), optional PDL.
void xqa_decode_ptr(torch::Tensor q, int64_t pool_ptr, torch::Tensor page_table, torch::Tensor seq_lens,
                    int64_t max_past_kv, int64_t sliding_win, torch::Tensor semaphores, torch::Tensor scratch,
                    int64_t nbsub, torch::Tensor out, bool pdl)
{
    c10::cuda::CUDAGuard guard(q.device());
    uint32_t const batch = q.size(0);
    uint32_t const nbKHeads = 8;
    TORCH_CHECK(q.is_contiguous() && q.size(1) == nbKHeads * headGrpSize && q.size(2) == validElemsPerHead);
    TORCH_CHECK(out.is_contiguous() && out.numel() == q.numel());
    TORCH_CHECK(page_table.dim() == 3 && page_table.size(0) == batch && page_table.size(1) == 2
                && page_table.stride(2) == 1 && page_table.stride(1) == page_table.size(2)
                && page_table.stride(0) == 2 * page_table.size(2));
    TORCH_CHECK(seq_lens.numel() >= batch && seq_lens.is_contiguous());
    TORCH_CHECK(pool_ptr != 0 && pool_ptr % 256 == 0, "bad pool pointer");
    auto stream = at::cuda::getCurrentCUDAStream();
    static uint32_t const hostSmemSize = []()
    {
        uint32_t size;
        checkCuda(cudaMemcpyFromSymbol(&size, smemSize, sizeof(smemSize)));
        checkCuda(cudaFuncSetAttribute(kernel_mha, cudaFuncAttributeMaxDynamicSharedMemorySize, size));
        return size;
    }();
    static int const sms = []()
    {
        int dev, n;
        cudaGetDevice(&dev);
        cudaDeviceGetAttribute(&n, cudaDevAttrMultiProcessorCount, dev);
        return n;
    }();
    uint32_t const nbSubSeq = nbsub > 0 ? static_cast<uint32_t>(nbsub)
                                         : trtllmMultiBlockCount(batch, nbKHeads, max_past_kv, sms);
    TORCH_CHECK(semaphores.numel() >= batch * nbKHeads, "semaphores too small");
    KVCacheList<true> const cacheList{reinterpret_cast<GMemCacheHead const*>(pool_ptr),
        reinterpret_cast<KVCachePageIndex const*>(page_table.data_ptr()),
        reinterpret_cast<uint32_t const*>(seq_lens.data_ptr()), static_cast<uint32_t>(page_table.size(2))};
    dim3 const grid{nbSubSeq, nbKHeads, batch};
    dim3 const cta{warp_size * ctaShapeInWarps.x, ctaShapeInWarps.y, ctaShapeInWarps.z};
    auto const cfg = makeLaunchConfig(grid, cta, hostSmemSize, stream, pdl);
    float const qScale = 1.f;
    checkCuda(cudaLaunchKernelEx(&cfg, kernel_mha, nbKHeads, static_cast<uint32_t>(sliding_win), qScale,
        reinterpret_cast<OutputHead*>(out.data_ptr()), reinterpret_cast<InputHead const*>(q.data_ptr()),
        static_cast<float const*>(nullptr), cacheList, batch, static_cast<float const*>(nullptr),
        reinterpret_cast<uint32_t*>(semaphores.data_ptr()), scratch.data_ptr()));
}

int64_t xqa_heuristic_count(int64_t batch, int64_t max_past_kv)
{
    int dev, n;
    cudaGetDevice(&dev);
    cudaDeviceGetAttribute(&n, cudaDevAttrMultiProcessorCount, dev);
    return trtllmMultiBlockCount(batch, 8, max_past_kv, n);
}

"""

CPP_SRC = ("torch::Tensor xqa_decode(torch::Tensor q, torch::Tensor kv_pool, torch::Tensor page_table, "
           "torch::Tensor seq_lens, int64_t max_seq_len, torch::Tensor semaphores, torch::Tensor scratch, int64_t nbsub_override);\n"
           "void xqa_decode_into(torch::Tensor q, torch::Tensor kv_pool, torch::Tensor page_table, torch::Tensor seq_lens, "
           "int64_t max_past_kv, int64_t sliding_win, torch::Tensor semaphores, torch::Tensor scratch, int64_t nbsub, torch::Tensor out);\n"
           "int64_t xqa_heuristic_count(int64_t batch, int64_t max_past_kv);\n"
           "void xqa_decode_ptr(torch::Tensor q, int64_t pool_ptr, torch::Tensor page_table, torch::Tensor seq_lens, "
           "int64_t max_past_kv, int64_t sliding_win, torch::Tensor semaphores, torch::Tensor scratch, int64_t nbsub, torch::Tensor out, bool pdl);")

MACROS = dict(INPUT_FP16=0, DTYPE="__nv_bfloat16", HEAD_ELEMS=128, BEAM_WIDTH=1, CACHE_ELEM_ENUM=0,
              TOKENS_PER_PAGE=32, HEAD_GRP_SIZE=4, M_TILESIZE=4, USE_CUSTOM_BARRIER=1,
              SLIDING_WINDOW=1, LOW_PREC_OUTPUT=0, USE_INPUT_KV=0, ROPE_STYLE=0, ROPE_ELEMS=128,
              IS_SPEC_DEC_TREE=0, SKIP_SOFTMAX_ATTN=0, NDEBUG=1)
FLAGS = ([f"-D{k}={v}" for k, v in MACROS.items()]
         + [f"-I{XQA_DIR}", "--use_fast_math", "--expt-relaxed-constexpr"])

NBSUB_TABLE = {1: 12, 2: 6, 4: 4, 8: 4, 16: 6}  # t12: multi-block (sub-sequence) count per batch size (= CUDA-graph batch); missing = TRT-LLM heuristic
FUNCTIONS = ["xqa_decode", "xqa_decode_into", "xqa_heuristic_count", "xqa_decode_ptr"]
_ext = cuda.load("attn_xqa_pdl", CUDA_SRC, CPP_SRC, FUNCTIONS, extra_cuda_cflags=FLAGS)

_bufs = {}


def prepare(state):
    _bufs["sem"] = torch.zeros(1 << 16, dtype=torch.int32, device="cuda")
    _bufs["scratch"] = torch.empty(256 << 20, dtype=torch.uint8, device="cuda")


def kernel_fn(inputs):
    if not _bufs:
        prepare(None)
    return _ext.xqa_decode(inputs["q"], inputs["kv_pool"], inputs["page_table"], inputs["seq_lens"],
                           inputs["max_seq_len"], _bufs["sem"], _bufs["scratch"], NBSUB_TABLE.get(int(inputs["q"].shape[0]), 0))
