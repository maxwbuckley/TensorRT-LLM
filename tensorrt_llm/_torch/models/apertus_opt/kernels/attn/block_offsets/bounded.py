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
# Vendored from ApertusBench origin/agent/claude-attn:kbench/problems/block_offsets/bounded.py (sha256 0b4847717e90).
"""Candidate: the same transform, only over the max_blocks columns the batch can read, with one PCIe round trip.

copy_idx, scale and kv_off are read on the host and passed as kernel parameters (up to 1024 sequences and 4 pools,
3 KB+), so a thread's only host access is its own 16-byte chunk of the table: grid-stride over (pool, sequence,
column chunk), chunks of 4 columns up to ceil(max_blocks / 4) * 4 (the last chunk may write up to 3 extra columns,
with their correct values). The baseline instead reads copy_idx over PCIe first (a dependent round trip), then all
288 columns of every row from one CTA per (pool, sequence).
"""
from kbench import cuda

CUDA_SRC = r"""
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
constexpr int MAXS = 1024, MAXP = 4;
struct Args { int idx[MAXS]; int scale[MAXP]; int off[MAXP]; };

__global__ void __launch_bounds__(128) blkoff(int4 const* __restrict__ src, int4* __restrict__ dst, int src_rows,
    int dst_rows, int cols4, int chunks, int ns, int pools, int const* __restrict__ idx_host, const __grid_constant__ Args a)
{
    int const total = pools * ns * chunks;
    for (int t = blockIdx.x * blockDim.x + threadIdx.x; t < total; t += gridDim.x * blockDim.x)
    {
        int const c = t % chunks, s = (t / chunks) % ns, p = t / (chunks * ns);
        int const row = idx_host ? idx_host[s] : a.idx[s];
        int4 const v = src[((size_t(p) * src_rows + row) * 2) * cols4 + c];
        int const sc = a.scale[p], off = a.off[p];
        int4 k, w;
        k.x = v.x == -1 ? 0 : sc * v.x; w.x = v.x == -1 ? 0 : sc * v.x + off;
        k.y = v.y == -1 ? 0 : sc * v.y; w.y = v.y == -1 ? 0 : sc * v.y + off;
        k.z = v.z == -1 ? 0 : sc * v.z; w.z = v.z == -1 ? 0 : sc * v.z + off;
        k.w = v.w == -1 ? 0 : sc * v.w; w.w = v.w == -1 ? 0 : sc * v.w + off;
        size_t const d = ((size_t(p) * dst_rows + s) * 2) * cols4 + c;
        dst[d] = k;
        dst[d + cols4] = w;
    }
}

// src/copy_idx/scales/kv_off: host (pinned) int32; dst: device [pools, rows, 2, cols].
torch::Tensor run(torch::Tensor src, torch::Tensor dst, torch::Tensor copy_idx, torch::Tensor scales, torch::Tensor kv_off,
                  int64_t max_blocks)
{
    TORCH_CHECK(src.dim() == 4 && dst.dim() == 4 && src.size(3) == dst.size(3) && src.size(3) % 4 == 0);
    TORCH_CHECK(!copy_idx.is_cuda() && !scales.is_cuda() && !kv_off.is_cuda() && src.is_pinned());
    TORCH_CHECK(src.is_contiguous() && dst.is_contiguous() && dst.is_cuda());
    int const pools = src.size(0), ns = copy_idx.size(0), cols = src.size(3);
    TORCH_CHECK(pools <= MAXP, "too many pools");
    if (ns == 0) return dst;
    int const mb = max_blocks > 0 ? std::min<int64_t>(max_blocks, cols) : cols;
    int const chunks = (mb + 3) / 4;
    Args a;
    int const* ci = copy_idx.data_ptr<int>();
    bool const inl = ns <= MAXS;
    if (inl) for (int s = 0; s < ns; s++) a.idx[s] = ci[s];
    for (int p = 0; p < pools; p++) { a.scale[p] = scales.data_ptr<int>()[p]; a.off[p] = kv_off.data_ptr<int>()[p]; }
    int const total = pools * ns * chunks;
    int const blocks = std::min((total + 127) / 128, 1024);
    blkoff<<<blocks, 128, 0, at::cuda::getCurrentCUDAStream()>>>((int4 const*) src.data_ptr(), (int4*) dst.data_ptr(),
        src.size(1), dst.size(1), cols / 4, chunks, ns, pools, inl ? nullptr : ci, a);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return dst;
}
"""
CPP_SRC = ("torch::Tensor run(torch::Tensor src, torch::Tensor dst, torch::Tensor copy_idx, torch::Tensor scales, "
           "torch::Tensor kv_off, int64_t max_blocks);")
_ext = cuda.load("blkoff_bounded", CUDA_SRC, CPP_SRC, ["run"])


def kernel_fn(i):
    return _ext.run(i["host"]["src"], i["dst"], i["host"]["copy_idx"], i["host"]["scale"], i["host"]["kv_off"], i["max_blocks"])
