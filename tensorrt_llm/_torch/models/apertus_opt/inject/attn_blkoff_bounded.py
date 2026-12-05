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
# Vendored from ApertusBench origin/agent/claude-attn:agents/scripts/t19/blkoff_bounded.py (sha256 cfffc4218b45).
"""blkoff_bounded: bounded per-step block-table upload for KVCacheManagerV2 (claude-attn t13, ncu row 5).

TRT-LLM's attention backend computes max_blocks = ceil(max_kv_len / tokens_per_block) on the non-speculative path and
passes it to kv_cache_manager.copy_batch_block_offsets ("the host kv_lens snapshot bounds every block-table access");
KVCacheManagerV2 accepts and ignores it, and its copyBatchBlockOffsetsToDeviceKernel reads copy_idx and then all
max_blocks_per_seq columns of every row from pinned host memory over PCIe (8-58 us per decode step, ncu).

This entry routes that one call to kbench/problems/block_offsets/bounded.py when max_blocks is given: the same
transform (scale * id, + kv_offset for V, BAD_PAGE_INDEX -> 0), only ceil(max_blocks / 4) * 4 columns, copy_idx /
scales / offsets read on the host and passed as kernel parameters (one PCIe round trip per thread). Columns beyond
max_blocks keep earlier values (valid page ids or 0), which nothing reads. Everything else (max_blocks None, per-layer
page tables, > 4 pools, non-pinned inputs) calls the stock op unchanged.
"""
from __future__ import annotations

import collections
import functools
import hashlib
from pathlib import Path

from . import patch_is_active

from ._attn_paths import ROOT  # vendored: kbench/problems/... -> kernels/attn/...
KERNEL = ROOT / "kbench/problems/block_offsets/bounded.py"
PIN = "e5ed8f831a63"  # block_offsets decision 20261101-150444-claude-attn-a4af
_state = {"installed": False, "ext": None, "sha": None, "patched": None, "orig_fn": None}
_stats = collections.Counter()
_tls = {"max_blocks": None}
_CHECK = __import__("os").environ.get("APERTUS_BLKOFF_CHECK") == "1"
_SPEC = __import__("os").environ.get("APERTUS_SPEC_STACK") == "1"


def _source():
    text = KERNEL.read_text()
    sha = hashlib.sha256(text.encode()).hexdigest()
    if PIN and not sha.startswith(PIN):
        raise RuntimeError(f"blkoff_bounded: {KERNEL.name} sha256 {sha[:12]} != pinned {PIN}")
    head = text.split("\n_ext = cuda.load(", 1)[0]
    ns: dict = {}
    exec(compile(head, str(KERNEL), "exec"), ns)
    return ns, sha


def prebuild():
    from kbench import cuda
    ns, _ = _source()
    cuda.load("blkoff_bounded", ns["CUDA_SRC"], ns["CPP_SRC"], ["run"])


def install():
    if _state["installed"]:
        return
    import torch
    from kbench import cuda
    from tensorrt_llm._torch.pyexecutor.kv_cache import kv_cache_manager_v2 as m

    ns, sha = _source()
    ext = cuda.load_cached("blkoff_bounded", ns["CUDA_SRC"], ns["CPP_SRC"], ["run"])
    orig_fn = m.copy_batch_block_offsets_to_device
    orig_method = m.KVCacheManagerV2.copy_batch_block_offsets

    def copy_fn(src, dst, copy_idx, scales, kv_off, stream):
        mb = _tls["max_blocks"]
        if (mb is not None and mb > 0 and src.dim() == 4 and dst.dim() == 4 and src.size(0) <= 4
                and src.size(3) == dst.size(3) and src.size(3) % 4 == 0 and src.dtype == dst.dtype == torch.int32
                and src.is_pinned() and not copy_idx.is_cuda and not scales.is_cuda and not kv_off.is_cuda
                and copy_idx.dtype == scales.dtype == kv_off.dtype == torch.int32
                and src.is_contiguous() and dst.is_contiguous() and dst.is_cuda and copy_idx.size(0) <= 1024):
            with torch.cuda.stream(torch.cuda.ExternalStream(stream, device=dst.device)):
                ext.run(src, dst, copy_idx, scales, kv_off, int(mb))
                if _CHECK:  # APERTUS_BLKOFF_CHECK=1: stock op into a scratch copy, compare the bounded region
                    ns, c = copy_idx.size(0), min(-(-int(mb) // 4) * 4, dst.size(3))
                    ref = dst.clone()
                    orig_fn(src, ref, copy_idx, scales, kv_off, stream)
                    if _state.get("bad") is None:
                        _state["bad"] = torch.zeros(2, dtype=torch.int64, device=dst.device)
                    _state["bad"][0] += (ref[:, :ns, :, :c] != dst[:, :ns, :, :c]).sum()
                    _state["bad"][1] += ns * c * 2 * dst.size(0)
            _stats["bounded"] += 1
            return
        _stats["stock"] += 1
        orig_fn(src, dst, copy_idx, scales, kv_off, stream)

    @functools.wraps(orig_method)
    def method(self, dst_tensor, request_ids, beam_width, num_contexts, num_seqs, max_blocks=None):
        _tls["max_blocks"] = max_blocks
        try:
            return orig_method(self, dst_tensor, request_ids, beam_width, num_contexts, num_seqs, max_blocks)
        finally:
            _tls["max_blocks"] = None

    m.copy_batch_block_offsets_to_device = copy_fn
    m.KVCacheManagerV2.copy_batch_block_offsets = method
    _state.update(installed=True, ext=ext, sha=sha[:12], patched=method, orig_fn=orig_fn, fn=copy_fn)


def status():
    bad = _state.get("bad")
    return {"kernel": KERNEL.name, "sha": _state["sha"], "installed": _state["installed"], "calls": dict(_stats),
            "check_mismatch_compared": bad.tolist() if bad is not None else None,
            "calls_eager_or_capture": dict(_stats)}


def assert_ready(require_hits=False):
    from tensorrt_llm._torch.pyexecutor.kv_cache import kv_cache_manager_v2 as m
    if not _state["installed"]:
        raise RuntimeError("blkoff_bounded: not installed")
    if (m.copy_batch_block_offsets_to_device is not _state["fn"]
            or not patch_is_active(m.KVCacheManagerV2.copy_batch_block_offsets, _state["patched"])):
        raise RuntimeError("blkoff_bounded: patch replaced")
    # t19: under speculative decoding TRT-LLM passes max_blocks=None by design (trtllm.py: spec steps stage the full
    # block-table width because device kv lengths can run ahead of the host snapshot), so every upload takes the
    # stock op: correct, just not bounded. With APERTUS_SPEC_STACK=1 that is the expected state, not a failure.
    if require_hits and not _stats["bounded"] and not (_SPEC and _stats["stock"]):
        raise RuntimeError("blkoff_bounded: no bounded upload ran")
