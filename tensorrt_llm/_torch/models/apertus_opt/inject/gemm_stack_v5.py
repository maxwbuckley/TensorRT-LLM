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
# Vendored from ApertusBench 3a56c9438365:apertus_bench/inject/gemm_stack_v5.py
"""BF16 v5 prefix255_c18_s1; full-K M128 qkv/down; FP32 M128 generation/B128 prefixes; guarded qkv255 config18/split1 at single-context B128 tail; retain12 v4 heads; B16 caller; alias80; gates pending."""
from collections import Counter
from contextlib import contextmanager
from contextvars import ContextVar
import functools
import hashlib
import importlib.util
from pathlib import Path
from unittest.mock import patch
import torch
from . import gemm_table, patch_is_active
from ._v8_common import kernel_loader

TABLE_SHA = '03864f0e0f5855bb8a4464e7cc18c3214c2df82697a81341fee584d64b7a0d46'
ENTRY_SHA = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
NEW_KEYS = {(16,4096,21504), (16,4096,4096), (128,6144,4096), (128,4096,21504)}
QUALITY_PRUNED = frozenset()
FP32_DECODE_MS = frozenset({128})
GRAPH_KEYS = frozenset({(24,21504,4096), (32,21504,4096),
    (48,6144,4096), (48,4096,4096), (72,6144,4096), (72,4096,4096),
    (72,4096,21504), (80,4096,4096), (112,6144,4096), (112,4096,21504)})
_decode_m = ContextVar('apertus_v5_decode_m', default=None)
PHASE_POLICY = 'prefix255_c18_s1; full-K M128 qkv/down; FP32 M128 generation/B128 prefixes; guarded qkv255 config18/split1 at single-context B128 tail; retain12 v4 heads; B16 caller; alias80; gates pending'
_fullk_decode = ContextVar('apertus_v5_fullk_decode', default=False)
_patched_forward = None
PREFIX_TAIL_KEYS = frozenset({(255,6144,4096)})
_prefix_tail = ContextVar('apertus_v5_prefix_tail', default=False)


def prefix_tail(metadata):
    m = metadata.padded_num_tokens or metadata.num_tokens
    return m == 255 and metadata.num_contexts == 1 and metadata.num_generations == 127

_base_policy = None
_phase_calls, _phase_captures, _phase_bypasses = Counter(), Counter(), Counter()


def fullk_decode(metadata):
    # Cached CPU integers: no tensor reads, synchronization, or device queries.
    m = metadata.padded_num_tokens or metadata.num_tokens
    return metadata.num_contexts == 0 and metadata.num_generations > 0 and m in FP32_DECODE_MS


def prefix_bucket(metadata):
    requests = metadata.num_contexts + metadata.num_generations
    return next((m for m in [1,2,4,*range(8,129,8)] if m >= requests), None)


def fullk_prefix(metadata):
    return metadata.num_contexts > 0 and prefix_bucket(metadata) == 128


@contextmanager
def forward_policy(metadata):
    old = (torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction,
           torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction_split_k)
    enabled = fullk_decode(metadata)
    token = _fullk_decode.set(enabled)
    tail_token = _prefix_tail.set(prefix_tail(metadata))
    m = metadata.padded_num_tokens or metadata.num_tokens
    decode_token = _decode_m.set(m if metadata.num_contexts == 0 and metadata.num_generations > 0 else None)
    try:
        if enabled or fullk_prefix(metadata):
            torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = (False,True)
        yield enabled
    finally:
        torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = old
        _fullk_decode.reset(token)
        _prefix_tail.reset(tail_token)
        _decode_m.reset(decode_token)


class PhaseRoutes(dict):
    def get(self, key, default=None):
        if key in PREFIX_TAIL_KEYS and not _prefix_tail.get():
            _phase_bypasses[str(key)] += 1
            return default
        if ((key in NEW_KEYS and _decode_m.get() != key[0]) or
                (key in GRAPH_KEYS and (_decode_m.get() != key[0] or
                                         not torch.cuda.is_current_stream_capturing()))):
            _phase_bypasses[str(key)] += 1
            return default
        return super().get(key, default)

def load_table(*, prebuild=False):
    path = gemm_table._DIRECTORY / "stack_v5_table.py"
    if hashlib.sha256(path.read_bytes()).hexdigest() != TABLE_SHA:
        raise RuntimeError("Combined sweep table changed; revalidate source pin")
    spec = importlib.util.spec_from_file_location("apertus_stack_v5_table", path)
    table = importlib.util.module_from_spec(spec)
    with kernel_loader(prebuild):
        spec.loader.exec_module(table)
    return table


def prebuild():
    load_table(prebuild=True)
    from . import lm_head_graph
    lm_head_graph.prebuild()
    from . import graph_batch_alias
    graph_batch_alias.prebuild()


def install():
    global _patched_forward, _base_policy
    from tensorrt_llm._torch.models.modeling_apertus import ApertusForCausalLM
    if gemm_table._patched_apply is not None:
        raise RuntimeError("Conflicting GEMM entry; use a fresh process")
    with patch.object(gemm_table, "load_table", load_table):
        keys = load_table()._ROUTES
        projections = tuple(op for op, shape in gemm_table._PROJECTIONS.items()
                            if any(key[1:] == shape for key in keys))
        gemm_table.install(projections=projections)
    if gemm_table._table._ROUTES != load_table()._ROUTES:
        raise RuntimeError("Conflicting GEMM entry; use a fresh process")
    gemm_table._table._ROUTES = PhaseRoutes(gemm_table._table._ROUTES)
    _base_policy = (torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction,
                    torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction_split_k)
    original = ApertusForCausalLM.forward

    @functools.wraps(original)
    def forward(model, attn_metadata, *args, **kwargs):
        with forward_policy(attn_metadata) as enabled:
            m = attn_metadata.padded_num_tokens or attn_metadata.num_tokens
            label = (f'fullk_decode:M{m}' if enabled else
                     f'fullk_prefix:B{prefix_bucket(attn_metadata)}:M{m}' if fullk_prefix(attn_metadata)
                     else f'caller:M{m}')
            _phase_calls[label] += 1
            if torch.cuda.is_current_stream_capturing():
                _phase_captures[label] += 1
            return original(model, attn_metadata, *args, **kwargs)

    _patched_forward = forward
    ApertusForCausalLM.forward = forward
    from . import lm_head_graph
    lm_head_graph.install()
    from . import graph_batch_alias
    graph_batch_alias.install()


def status():
    from . import lm_head_graph, graph_batch_alias
    return {**gemm_table.status(), "table_sha": TABLE_SHA,
            "entry_sha": ENTRY_SHA, "lm_head_graph": lm_head_graph.status(), "graph_batch_alias": graph_batch_alias.status(), "phase_policy": PHASE_POLICY,
            "prefix_tail_keys": [list(k) for k in sorted(PREFIX_TAIL_KEYS)], "prefix_tail_active": _prefix_tail.get(),
            "forward_calls": dict(_phase_calls), "forward_capture_calls": dict(_phase_captures),
            "phase_bypass_calls": dict(_phase_bypasses),
            "scratch_bytes_per_model": 104 * 1024**2 + 1 + sum(
                helper._WORKSPACE_BYTES for kind, helper in gemm_table._table._modules.items()
                if kind not in ("lt", "cutlass", "stream", "up128")),
            "enabled_routes": [list(key) for key in sorted(gemm_table._table._ROUTES)],
            "quality_pruned_head_ms": [], "quality_pruned_routes": [list(key) for key in sorted(QUALITY_PRUNED)],
            "fp32_decode_ms": sorted(FP32_DECODE_MS),
            "bf16_reduced_precision": torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction,
            "precision_policy": PHASE_POLICY,
            "overlap": "GEMM up M=" + str(sorted(key[0] for key in gemm_table._table._ROUTES
                if key[1:] == (21504,4096))) + "; exact stage3 LUT at M>=1024"}


def assert_ready(*, require_hits=False):
    from tensorrt_llm._torch.models.modeling_apertus import ApertusForCausalLM
    if not patch_is_active(ApertusForCausalLM.forward, _patched_forward):
        raise RuntimeError('v5 CausalLM phase hook was replaced')
    current = (torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction,
               torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction_split_k)
    if current != _base_policy or _fullk_decode.get() or _decode_m.get() is not None or _prefix_tail.get():
        raise RuntimeError('v5 forward policy was not restored')
    gemm_table.assert_ready(require_hits=False)
    from . import lm_head_graph
    lm_head_graph.assert_ready(require_hits=require_hits)
    from . import graph_batch_alias
    graph_batch_alias.assert_ready(require_hits=require_hits)
    if not require_hits:
        return
    # Pruning M1/M2 leaves down routes at M3/192 (and optional prefill).
    # Default power-of-two decode graphs never capture M3/192. Demand each
    # projection only when a retained key at an observed M is applicable.
    inverse = {shape: op for op, shape in gemm_table._PROJECTIONS.items()}
    for label, counts in (("executed", gemm_table._hits), ("captured", gemm_table._captures)):
        if not counts:
            raise RuntimeError(f"v5 has no {label} GEMM route")
        observed_m = {int(key.split(":")[1][1:]) for key in counts}
        expected = {inverse[key[1:]] for key in gemm_table._table._ROUTES if key[0] in observed_m}
        missing = expected - {key.split(":")[0] for key in counts}
        if missing:
            raise RuntimeError(f"v5 missing {label} projections at applicable shapes: {sorted(missing)}")

