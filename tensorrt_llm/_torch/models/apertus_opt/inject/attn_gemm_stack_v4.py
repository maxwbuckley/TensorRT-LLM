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
# Vendored from ApertusBench origin/agent/codex-fusion:apertus_bench/inject/gemm_stack_v4.py (sha256 8aeea1494c78).
"""Composed BF16 stack: caller-policy M16/M128,
accepted graph-only projection/head routes, and v3's retained fusions.
Native qkv/down128 avoid mandatory-suite failures of both full-K choices.
Exact-source composed teacher qualification is required before release.
"""
from collections import Counter
from contextlib import contextmanager
from contextvars import ContextVar
import functools
import hashlib
import importlib.util
from pathlib import Path
from unittest.mock import patch
import torch
from . import attn_gemm_table as gemm_table, patch_is_active  # vendored: attn_ module names

TABLE_SHA = '6ec86b2bfbb31fe9f3e9989f2c09fd8b993e2a7375ce14250608fa83a201f15b'
ENTRY_SHA = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
NEW_KEYS = {(16,4096,21504), (16,4096,4096)}
QUALITY_PRUNED = frozenset({(128,6144,4096),(128,4096,21504)})
FP32_DECODE_MS = frozenset()
GRAPH_KEYS = frozenset({(24,21504,4096), (32,21504,4096),
    (48,6144,4096), (48,4096,4096), (72,6144,4096), (72,4096,4096),
    (72,4096,21504), (80,4096,4096), (112,6144,4096), (112,4096,21504)})
_decode_m = ContextVar('apertus_v4_decode_m', default=None)
PHASE_POLICY = 'Caller reduction policy for every forward/prefix; native qkv/down128 after mandatory-suite rejection; M16 additions decode-only; sweep projections/head capture-only; remaining v3 routes retained'
_fullk_decode = ContextVar('apertus_v4_fullk_decode', default=False)
_patched_forward = None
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
    return metadata.num_contexts > 0 and prefix_bucket(metadata) in FP32_DECODE_MS


@contextmanager
def forward_policy(metadata):
    old = (torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction,
           torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction_split_k)
    enabled = fullk_decode(metadata)
    token = _fullk_decode.set(enabled)
    m = metadata.padded_num_tokens or metadata.num_tokens
    decode_token = _decode_m.set(m if metadata.num_contexts == 0 and metadata.num_generations > 0 else None)
    try:
        if enabled or fullk_prefix(metadata):
            torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = (False,True)
        yield enabled
    finally:
        torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = old
        _fullk_decode.reset(token)
        _decode_m.reset(decode_token)


class PhaseRoutes(dict):
    def get(self, key, default=None):
        if ((key in NEW_KEYS and _decode_m.get() != key[0]) or
                (key in GRAPH_KEYS and (_decode_m.get() != key[0] or
                                         not torch.cuda.is_current_stream_capturing()))):
            _phase_bypasses[str(key)] += 1
            return default
        return super().get(key, default)

def load_table(*, prebuild=False):
    import kbench.cuda as cuda
    path = gemm_table._DIRECTORY / "stack_v4_table.py"
    if hashlib.sha256(path.read_bytes()).hexdigest() != TABLE_SHA:
        raise RuntimeError("Combined sweep table changed; revalidate source pin")
    spec = importlib.util.spec_from_file_location("apertus_stack_v4_table", path)
    table = importlib.util.module_from_spec(spec)
    with patch.object(cuda, "load", cuda.load if prebuild else cuda.load_cached):
        spec.loader.exec_module(table)
    return table


def prebuild():
    load_table(prebuild=True)
    from . import attn_lm_head_graph as lm_head_graph
    lm_head_graph.prebuild()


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
    from . import attn_lm_head_graph as lm_head_graph
    lm_head_graph.install()


def status():
    from . import attn_lm_head_graph as lm_head_graph
    return {**gemm_table.status(), "table_sha": TABLE_SHA,
            "entry_sha": ENTRY_SHA, "lm_head_graph": lm_head_graph.status(), "phase_policy": PHASE_POLICY,
            "forward_calls": dict(_phase_calls), "forward_capture_calls": dict(_phase_captures),
            "phase_bypass_calls": dict(_phase_bypasses),
            "scratch_bytes_per_model": 104 * 1024**2 + 1 + sum(
                helper._WORKSPACE_BYTES for kind, helper in gemm_table._table._modules.items()
                if kind not in ("lt", "cutlass", "stream", "up128")),
            "enabled_routes": [list(key) for key in sorted(gemm_table._table._ROUTES)],
            "quality_pruned_routes": [list(key) for key in sorted(QUALITY_PRUNED)],
            "fp32_decode_ms": sorted(FP32_DECODE_MS),
            "bf16_reduced_precision": torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction,
            "precision_policy": PHASE_POLICY,
            "overlap": "GEMM up M=" + str(sorted(key[0] for key in gemm_table._table._ROUTES
                if key[1:] == (21504,4096))) + "; exact stage3 LUT at M>=1024"}


def assert_ready(*, require_hits=False):
    from tensorrt_llm._torch.models.modeling_apertus import ApertusForCausalLM
    if not patch_is_active(ApertusForCausalLM.forward, _patched_forward):
        raise RuntimeError('v4 CausalLM phase hook was replaced')
    current = (torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction,
               torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction_split_k)
    if current != _base_policy or _fullk_decode.get() or _decode_m.get() is not None:
        raise RuntimeError('v4 forward policy was not restored')
    gemm_table.assert_ready(require_hits=False)
    from . import attn_lm_head_graph as lm_head_graph
    lm_head_graph.assert_ready(require_hits=require_hits)
    if not require_hits:
        return
    # Pruning M1/M2 leaves down routes at M3/192 (and optional prefill).
    # Default power-of-two decode graphs never capture M3/192. Demand each
    # projection only when a retained key at an observed M is applicable.
    inverse = {shape: op for op, shape in gemm_table._PROJECTIONS.items()}
    for label, counts in (("executed", gemm_table._hits), ("captured", gemm_table._captures)):
        if not counts:
            raise RuntimeError(f"v4 has no {label} GEMM route")
        observed_m = {int(key.split(":")[1][1:]) for key in counts}
        expected = {inverse[key[1:]] for key in gemm_table._table._ROUTES if key[0] in observed_m}
        missing = expected - {key.split(":")[0] for key in counts}
        if missing:
            raise RuntimeError(f"v4 missing {label} projections at applicable shapes: {sorted(missing)}")

