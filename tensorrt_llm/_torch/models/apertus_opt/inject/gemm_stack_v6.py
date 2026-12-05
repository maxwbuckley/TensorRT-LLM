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
# Vendored from ApertusBench 3a56c9438365:apertus_bench/inject/gemm_stack_v6.py
"""V5 phase policy and heads, per-key full-decision GEMMs, accepted FA2 prefill.

Requires a completed source-matched operator plan. Quality runs may load that
plan; frozen timing requests additionally require composed quality acceptance.
No kernel arithmetic is changed here. DSK is decode-capture only; WS is eager
prefill only. Unmeasured M and every ineligible call keep V5 dispatch.
"""
from collections import Counter
import functools
import hashlib
import json
from pathlib import Path

import torch
from . import gemm_stack_v5 as v5, gemm_table, patch_is_active
from ._v8_common import PLANS, PROBLEMS, check_runtime_pin, load_cached

PLAN = PLANS / 'v6/operator-decision.json'
ENTRY_SHA = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
_state = {}
_models = []
_hits, _fallbacks = Counter(), Counter()


def load_plan():
    plan = json.loads(PLAN.read_text())
    if not plan.get('operator_complete') or not plan.get('pass'):
        raise RuntimeError('V6 operator decision is pending; collect its full kbench result first')
    directory = PROBLEMS / 'gemm_stack_v6'
    for name, expected in plan['source_sha256'].items():
        if hashlib.sha256((directory / name).read_bytes()).hexdigest() != expected:
            raise RuntimeError('V6 operator source changed: ' + name)
    # The comparison's V5 route/helper closure must be the actual model's.
    if (directory / 'stack_v5_table.py').read_bytes() != (gemm_table._DIRECTORY / 'stack_v5_table.py').read_bytes():
        raise RuntimeError('V6 measured a different V5 table')
    table = v5.load_table()
    for filename, expected in table._HELPERS.values():
        if hashlib.sha256((gemm_table._DIRECTORY / filename).read_bytes()).hexdigest() != expected:
            raise RuntimeError('V5 helper changed: ' + filename)
    rows = plan['rows']
    if len({tuple(row['key']) for row in rows}) != len(rows):
        raise RuntimeError('Duplicate V6 route keys')
    if any(row['choice'] not in ('v5', 'dsk_frozen1', 'dsk_mid2', 'ws_frozen') for row in rows):
        raise RuntimeError('Incomplete V6 route plan')
    for name, expected in plan['runtime_source_sha256'].items():
        check_runtime_pin(name, expected)
    return plan


def selected_routes(plan):
    return {tuple(row['key']): row['choice'] for row in plan['rows'] if row['choice'] != 'v5'}


def select(routes, key, *, capturing, decode_m):
    route = routes.get(key)
    if route in ('dsk_frozen1', 'dsk_mid2'):
        return route if capturing and decode_m == key[0] else None
    if route == 'ws_frozen':
        return route if key[0] >= 1024 and not capturing else None
    return None


def prebuild():
    from . import gemm_dsk, gemm_dsk_mid, gemm_prefill_ws, fa2_prefill
    v5.prebuild()
    for module in (gemm_dsk, gemm_dsk_mid, gemm_prefill_ws, fa2_prefill):
        module.prebuild()


def install():
    if _state:
        return
    plan = load_plan()
    routes = selected_routes(plan)
    from . import gemm_dsk, gemm_dsk_mid, gemm_prefill_ws, fa2_prefill
    from tensorrt_llm._torch.models.modeling_apertus import ApertusModel
    from tensorrt_llm._torch.modules.linear import UnquantizedLinearMethod
    # Reject environment overrides: the plan qualifies the frozen kernel files.
    import os
    prefixes = ('APERTUS_DSK_', 'APERTUS_GEMM_WS_')
    if any(key.startswith(prefixes) for key in os.environ):
        raise RuntimeError('V6 forbids GEMM kernel/route environment overrides')
    scatter = os.environ.get('APERTUS_V6_SCATTER', '')
    if scatter not in ('', '1'):
        raise RuntimeError('APERTUS_V6_SCATTER must be unset or 1')
    loaders = {}
    for name, module in (('dsk_frozen1', gemm_dsk), ('dsk_mid2', gemm_dsk_mid)):
        ns = module._kernel_namespace()
        if scatter:
            # Predeclared scatter control: same source/route/config, a different
            # FP32 split summation order. Never used to choose the candidate.
            ns['ROUTES'] = {key: (cfg, split + 1) for key, (cfg, split) in ns['ROUTES'].items()}
        exts = module._load(ns, load_cached)
        loaders[name] = (module, ns, exts)
        for key, selected in routes.items():
            if selected == name and key not in ns['ROUTES']:
                raise RuntimeError('Selected DSK route is absent: ' + str(key))
    src, cpp, flags, min_m = gemm_prefill_ws._kernel_source()
    assert min_m == 1024 and len(flags) == 1
    ws_exts = [load_cached('gemm_prefill_ws', src, cpp, gemm_prefill_ws.FUNCTIONS,
                               extra_cuda_cflags=f) for f in flags]
    v5.install()
    fa2_prefill.install()
    original_init, original_apply = ApertusModel.__init__, UnquantizedLinearMethod.apply

    @functools.wraps(original_init)
    def init(model, model_config):
        original_init(model, model_config)
        from torch.utils._python_dispatch import _disable_current_modes
        with _disable_current_modes():
            runtimes = {name: module._Runtime(ns, exts)
                        for name, (module, ns, exts) in loaders.items() if name in routes.values()}
            if 'ws_frozen' in routes.values():
                runtimes['ws_frozen'] = gemm_prefill_ws._Runtime(ws_exts)
                if scatter:
                    # One fewer persistent CTA changes stream-K partitions,
                    # without changing BF16 operands or skipping any K tile.
                    runtimes['ws_frozen'].sms -= 1
        bound = Counter()
        for layer in model.layers:
            for op, linear in (('qkv', layer.self_attn.qkv_proj), ('o', layer.self_attn.o_proj),
                               ('up', layer.mlp.up_proj), ('down', layer.mlp.down_proj)):
                linear._apertus_v6 = (runtimes, op)
                bound[op] += 1
        assert model.layers and all(v == len(model.layers) for v in bound.values())
        _models.append({'layers': len(model.layers), 'bound': dict(bound),
                        'workspace_bytes': sum(r.ws.numel() * r.ws.element_size() +
                            (r.counters if hasattr(r, 'counters') else r.flags).numel() * 4
                            for r in runtimes.values())})

    @functools.wraps(original_apply)
    def apply(method, module, input, bias):
        binding = getattr(module, '_apertus_v6', None)
        if binding is None:
            return original_apply(method, module, input, bias)
        runtimes, op = binding
        w = module.weight
        eligible = (isinstance(input, torch.Tensor) and input.ndim >= 2 and input.is_cuda
                    and input.dtype == w.dtype == torch.bfloat16 and w.ndim == 2 and w.is_cuda
                    and input.device == w.device and input.is_contiguous() and w.is_contiguous()
                    and bias is None and not module.use_custom_cublas_mm
                    and tuple(w.shape) == gemm_table._PROJECTIONS[op]
                    and input.shape[-1] == w.shape[1]
                    and input.data_ptr() % 16 == w.data_ptr() % 16 == 0)
        if eligible:
            x = input.view(-1, input.shape[-1])
            key = (x.shape[0], w.shape[0], x.shape[1])
            route = select(routes, key, capturing=torch.cuda.is_current_stream_capturing(),
                           decode_m=v5._decode_m.get())
            if route is not None:
                runtime = runtimes[route]
                if input.device.index != runtime.device:
                    return original_apply(method, module, input, bias)
                _hits[f'{op}:M{key[0]}:{route}'] += 1
                out = (runtime.run(x, w) if route == 'ws_frozen' else
                       runtime.run(x, w, loaders[route][1]['ROUTES'][key]))
                return out.view(*input.shape[:-1], w.shape[0])
        _fallbacks[op] += 1
        return original_apply(method, module, input, bias)

    ApertusModel.__init__, UnquantizedLinearMethod.apply = init, apply
    _state.update(init=init, apply=apply, routes=routes, scatter=bool(scatter),
                  plan_sha256=hashlib.sha256(PLAN.read_bytes()).hexdigest())


def status():
    from . import fa2_prefill
    base = v5.status()
    calls = Counter(base.get('calls_eager_or_capture', {}))
    calls.update(_hits)
    captures = Counter(base.get('capture_calls', {}))
    captures.update({key: value for key, value in _hits.items() if not key.endswith(':ws_frozen')})
    return {**base, 'entry_sha': ENTRY_SHA, 'base_entry_sha': v5.ENTRY_SHA,
            'plan_sha256': _state.get('plan_sha256'), 'models_v6': list(_models),
            'scatter_control': _state.get('scatter', False),
            'selected_alternatives': [[*key, route] for key, route in sorted(_state.get('routes', {}).items())],
            'alternative_calls': dict(_hits), 'calls_eager_or_capture': dict(calls), 'capture_calls': dict(captures),
            'alternative_fallbacks': dict(_fallbacks), 'fa2_prefill': fa2_prefill.status()}


def assert_ready(*, require_hits=False):
    from tensorrt_llm._torch.models.modeling_apertus import ApertusModel
    from tensorrt_llm._torch.modules.linear import UnquantizedLinearMethod
    from . import fa2_prefill
    if (not _state or not patch_is_active(ApertusModel.__init__, _state['init'])
            or not patch_is_active(UnquantizedLinearMethod.apply, _state['apply']) or not _models):
        raise RuntimeError('V6 model binding/dispatch was replaced or never installed')
    # Alternatives supersede some V5 capture keys. Coverage of the union is
    # checked by the V6 suite collector, rather than requiring superseded hits.
    v5.assert_ready(require_hits=False)
    fa2_prefill.assert_ready(require_hits=require_hits)
    if require_hits and not (_hits or gemm_table._hits):
        raise RuntimeError('V6 never dispatched a GEMM route')
