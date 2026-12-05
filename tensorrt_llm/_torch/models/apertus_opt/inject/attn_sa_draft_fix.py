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
# Vendored from ApertusBench origin/agent/claude-attn:agents/scripts/t20/sa_draft_fix.py (sha256 71cfa985f706).
"""sa_draft_fix (claude-attn t20): contiguous SA draft buffer under a dynamic draft length.

TRT-LLM bug (v1.4.0rc1 tree, tensorrt_llm/_torch/speculative/suffix_automaton.py): SuffixAutomatonManager.extend /
extend_ngram / extend_global pass `self._gpu_draft_tokens[:batch_size, :max_draft_len]` to the native kernels,
which take the raw data_ptr (cpp/tensorrt_llm/nanobind/suffixAutomaton/bindings.cpp, no stride check) and write a
contiguous [batch, k] block. The workspace is allocated [max_num_requests, max_draft_len_at_allocation]; when a
draft_len_schedule runs at k < that width (e.g. {1: 6, 8: 4} at b2-b8, k = 4 in a width-6 buffer), the Python view
has row stride 6, so row 0 reads the right drafts and every other row reads a mix of other rows' drafts. Observed:
b1 unaffected (1.42 tokens per step), b2 / b4 / b8 at k = 4 1.26 / 1.15 / 1.08 (static sa:4: ~1.42) (job
20261106-130209-claude-attn-c05a). Lossless (drafts are only proposals; greedy output is unchanged), only acceptance.

Fix: around each of the three calls, replace the workspace attribute by a contiguous [N, k] view of the same storage
(N = numel // k), so the slice the method takes is exactly the block the kernel writes. Same storage and address
(CUDA-graph safe), nothing else changes; at k = width it is the identical view. Fail closed if the attribute or the
methods are missing. Upstream: a one-line fix in suffix_automaton.py (`.view(-1)[:b*k].view(b, k)`), worth an issue.
"""
from __future__ import annotations

import collections
import functools

_state = {"installed": False, "orig": {}}
_stats = collections.Counter()
METHODS = ("extend", "extend_ngram", "extend_global")


def install():
    if _state["installed"]:
        return
    from tensorrt_llm._torch.speculative.suffix_automaton import SuffixAutomatonManager as M
    for name in METHODS:
        orig = getattr(M, name, None)
        if orig is None:
            raise RuntimeError(f"sa_draft_fix: SuffixAutomatonManager.{name} missing")
        import inspect
        params = list(inspect.signature(orig).parameters)
        if params[:5] != ["self", "request_ids", "accepted_tokens", "num_accepted_tokens", "max_draft_len"]:
            raise RuntimeError(f"sa_draft_fix: unexpected signature of {name}: {params}")

        def make(orig, name):
            @functools.wraps(orig)
            def wrapped(self, request_ids, accepted_tokens, num_accepted_tokens, max_draft_len, *a, **k):
                self._ensure_workspace(max_draft_len)
                full = getattr(self, "_gpu_draft_tokens", None)
                if full is None or full.dim() != 2 or not full.is_contiguous():
                    raise RuntimeError("sa_draft_fix: _gpu_draft_tokens is not a contiguous 2-D workspace")
                if max_draft_len <= 0 or max_draft_len == full.shape[1]:
                    _stats[f"{name}:k{max_draft_len}:same"] += 1
                    return orig(self, request_ids, accepted_tokens, num_accepted_tokens, max_draft_len, *a, **k)
                n = full.numel() // max_draft_len
                if n < len(request_ids):
                    raise RuntimeError("sa_draft_fix: workspace too small")
                self._gpu_draft_tokens = full.view(-1)[:n * max_draft_len].view(n, max_draft_len)
                _stats[f"{name}:k{max_draft_len}:fixed"] += 1
                try:
                    return orig(self, request_ids, accepted_tokens, num_accepted_tokens, max_draft_len, *a, **k)
                finally:
                    self._gpu_draft_tokens = full
            return wrapped
        _state["orig"][name] = orig
        setattr(M, name, make(orig, name))
    _state["installed"] = True


def status():
    return {"installed": _state["installed"], "calls_eager_or_capture": dict(_stats),
            "counters_note": "Python calls (eager and capture); graph replays do not increment"}


def assert_ready(*, require_hits=False):
    from tensorrt_llm._torch.speculative.suffix_automaton import SuffixAutomatonManager as M
    if not _state["installed"]:
        raise RuntimeError("sa_draft_fix: not installed")
    for name in METHODS:
        if getattr(M, name).__wrapped__ is not _state["orig"][name]:
            raise RuntimeError(f"sa_draft_fix: {name} patch replaced")
    if require_hits and not _stats:
        raise RuntimeError("sa_draft_fix: no SA extend call ran")


def prebuild():   # no extension to build
    pass
