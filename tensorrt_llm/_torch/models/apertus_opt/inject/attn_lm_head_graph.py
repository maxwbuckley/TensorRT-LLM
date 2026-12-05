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
# Vendored from ApertusBench origin/agent/codex-fusion:apertus_bench/inject/lm_head_graph.py (sha256 bb4dd94db258).
"""Proposed opt-in Apertus dense lm_head adapter; model-quality gate still required."""
from collections import Counter
import functools
import hashlib
import importlib.util
from pathlib import Path
from unittest.mock import patch
import torch

_TABLE_SHA = 'e3002e3d0b1217169a6b4a48617ad25ab3617aeafe23245cb1590bc54fd18ac1'
from ._attn_paths import ROOT as _ROOT  # vendored: kbench/problems/... -> kernels/attn/...
_DIRECTORY = _ROOT / 'kbench/problems/lm_head'
_ENABLED_M = (40, 48, 56, 64, 72, 80, 88, 96, 104, 112, 120, 128)  # Exact scope under the source-specific graph quality gate.
_table = None
_models = []
_hits = Counter()
_captures = Counter()
_fallbacks = 0
_patched_init = None
_patched_apply = None


def load_table(*, prebuild=False):
    import kbench.cuda as cuda
    path = _DIRECTORY / 'task4_graph_heads12_table.py'
    if hashlib.sha256(path.read_bytes()).hexdigest() != _TABLE_SHA:
        raise RuntimeError('lm_head sweep table changed; revalidate its source pin')
    spec = importlib.util.spec_from_file_location('apertus_lm_head_' + _TABLE_SHA[:12], path)
    table = importlib.util.module_from_spec(spec)
    with patch.object(cuda, 'load', cuda.load if prebuild else cuda.load_cached):
        spec.loader.exec_module(table)
    table._ROUTES = {key: route for key, route in table._ROUTES.items() if key[0] in _ENABLED_M}
    return table


def prebuild():
    load_table(prebuild=True)


class Runtime:
    def __init__(self, table):
        if torch.cuda.get_device_capability() != (12, 0):
            raise RuntimeError('lm_head_sweep requires SM120')
        self.device = torch.cuda.current_device()
        self.table = table
        self.helpers = table._modules
        self.scratch = {kind: torch.empty(helper._WORKSPACE_BYTES,
                            dtype=torch.uint8, device='cuda')
                        for kind, helper in self.helpers.items()}

    def execute(self, x, w, key, route):
        out = torch.empty((key[0], key[1]), dtype=x.dtype, device=x.device)
        helper = self.helpers[route]
        helper._ext.execute(x, w, out, self.scratch[route], *helper._plans[key])
        return out


def install():
    global _table, _patched_init, _patched_apply
    if _patched_apply is not None:
        return
    from tensorrt_llm._torch.models.modeling_apertus import ApertusForCausalLM
    from tensorrt_llm._torch.models.modeling_utils import DecoderModelForCausalLM
    from tensorrt_llm._torch.modules.linear import UnquantizedLinearMethod
    _table = load_table()
    original_init = DecoderModelForCausalLM.__init__
    original_apply = UnquantizedLinearMethod.apply

    @functools.wraps(original_init)
    def init(model, *args, **kwargs):
        original_init(model, *args, **kwargs)
        if not isinstance(model, ApertusForCausalLM):
            return
        mapping = model.model_config.mapping
        head = model.lm_head
        supported = (mapping.tp_size == 1 and mapping.pp_size == 1
                     and not mapping.enable_attention_dp
                     and not model.has_custom_lm_head
                     and head.tp_size == 1 and not head.has_any_quant
                     and not head.use_custom_cublas_mm
                     and head.weight.dtype == torch.bfloat16
                     and tuple(head.weight.shape) == (131072, 4096))
        if not supported:
            return
        from torch.utils._python_dispatch import _disable_current_modes
        with _disable_current_modes():
            runtime = Runtime(_table)
        if any(not b.is_cuda for b in runtime.scratch.values()):
            raise RuntimeError('lm_head scratch was intercepted by meta initialization')
        head._apertus_lm_head_sweep = runtime
        _models.append({'device': runtime.device,
                        'scratch_bytes': sum(b.numel() for b in runtime.scratch.values())})

    @functools.wraps(original_apply)
    def apply(method, module, input, bias):
        global _fallbacks
        runtime = getattr(module, '_apertus_lm_head_sweep', None)
        if runtime is None:
            return original_apply(method, module, input, bias)
        w = module.weight
        eligible = (isinstance(input, torch.Tensor) and input.ndim >= 1
                    and input.is_cuda and w.is_cuda
                    and input.dtype == w.dtype == torch.bfloat16
                    and input.device == w.device and input.device.index == runtime.device
                    and input.is_contiguous() and w.is_contiguous()
                    and tuple(w.shape) == (131072, 4096) and input.shape[-1] == 4096
                    and input.data_ptr() % 16 == 0 and w.data_ptr() % 16 == 0
                    and bias is None and not module.use_custom_cublas_mm
                    and getattr(module, 'lora', None) is None)
        if eligible:
            x = input.view(-1, 4096)
            key = (x.shape[0], 131072, 4096)
            route = runtime.table._ROUTES.get(key)
            if route is not None and torch.cuda.is_current_stream_capturing():
                label = f'M{key[0]}:{route}'
                _hits[label] += 1
                if torch.cuda.is_current_stream_capturing():
                    _captures[label] += 1
                out = runtime.execute(x, w, key, route)
                return out.view(*input.shape[:-1], 131072)
        _fallbacks += 1
        # Preserve the caller's original native policy on unsupported cases.
        return original_apply(method, module, input, bias)

    _patched_init, _patched_apply = init, apply
    DecoderModelForCausalLM.__init__ = init
    UnquantizedLinearMethod.apply = apply


def assert_ready(*, require_hits=False):
    from tensorrt_llm._torch.models.modeling_utils import DecoderModelForCausalLM
    from tensorrt_llm._torch.modules.linear import UnquantizedLinearMethod
    from . import patch_is_active
    if (not patch_is_active(DecoderModelForCausalLM.__init__, _patched_init)
            or not patch_is_active(UnquantizedLinearMethod.apply, _patched_apply)):
        raise RuntimeError('lm_head_sweep patch was replaced')
    if not _models:
        raise RuntimeError('No supported Apertus lm_head saw this patch')
    if require_hits and (not _hits or not _captures):
        raise RuntimeError('lm_head_sweep requires executed and captured route coverage')


def status():
    return {'table_sha': _TABLE_SHA, 'models': list(_models),
            'enabled_routes': [] if _table is None else [list(k) for k in sorted(_table._ROUTES)],
            'calls_eager_or_capture': dict(_hits), 'capture_calls': dict(_captures),
            'fallback_calls': _fallbacks,
            'precision_policy': 'bf16 input/output, fp32 accumulators and partials; dense logits', 'new_head_graphs_only': True,
            'counters_note': 'Python eager/capture calls; graph replays do not increment'}
