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
# Flattened from ApertusBench origin/agent/codex-fusion@2109d09010:agents/task11/
# runtime_r15z.py -> runtime_r14i -> runtime_r12q -> single_attn897 ->
# runtime_one897 -> runtime_r9o -> runtime_one128 -> runtime_r8 -> runtime_r7 ->
# runtime_r6 -> runtime_r4 -> runtime_r3 -> runtime_r2 -> stack.py.
"""v10 R15z: packed-only c12w weights with per-layer exact BF16 scratch.

The original reached this composition through a chain of runtimes, each
wrapping the next with ``unittest.mock.patch`` and source rewriting. What that
chain installed, in order:

1. ``kv12_v9.runtime.install_linear``: the measured mixed native Linear dispatch
   (``short_linear_native`` with ``mixed_short_native.claims``); kv12 owns all
   attention, so the V8mixed native-attention bypass is not installed.
2. ``task11/stack.install(overlap=True, grid=1360)`` with
   - routes: the flattened table in ``v10_routes`` (r2/r3/r6/r7/r8/r9o/r12q rows),
   - pipeline: ``NoZeroTwoAhead`` (r15z) <- ``IslandTwoAhead`` (r14i) <-
     ``CachedTwoAhead`` (r4) <- ``TwoAhead`` (r2) <- ``Pipeline``,
   - arena: ``SmallArena`` (r2), two 168 MiB BF16 body slots.
3. ``task10/workspace_alias.install()`` (r2).
4. The r2 ``ModelLoader.load`` wrapper: ``lm_head`` calls without a direct route
   drain the pipeline and run the bounded native head (``head_coal_4096``).
5. The r3 ``MLP.forward`` wrapper: eager M256 UP with the fused xIELU LUT route.

The diagnostic ``check=True`` paths of the chain (reference reconstruction into
a third scratch slot, per-key counters) are not ported; the measured runs used
``check=False``. Kernel/route/scratch/stream behaviour is unchanged.
"""
from collections import Counter
import functools

from .arena import PackedArena

_state = {}
GRID = 1360


class SmallArena(PackedArena):
    """runtime_r2.SmallArena (check=False): two 168 MiB body slots; the 32 MiB
    head tile uses the first slot only after lookahead drains."""

    def __init__(self, packed_bytes, arrays, elements, device):
        bounded = 2 * 21504 * 4096
        assert bounded <= elements
        super().__init__(packed_bytes, arrays, bounded, device)


def install():
    assert not _state
    # 1. kv12_v9.runtime.install_linear
    from . import mixed_short_native, short_linear_native as linear
    linear.claims = mixed_short_native.claims
    linear.install()
    # 2. task11 stack (composed classes are imported by v10_stack)
    from . import v10_stack as stack
    stack.install(overlap=True, check=False, grid=GRID)
    # 3. workspace sharing of the V7 transient scratch families
    from . import workspace_alias
    workspace_alias.install()
    # 4. runtime_r2: bounded native head for lm_head keys without a route
    from tensorrt_llm._torch.pyexecutor.model_loader import ModelLoader
    from .v9_stack import memory
    original_load = ModelLoader.load
    calls = Counter()
    receipts = []

    @functools.wraps(original_load)
    def load(loader, *args, **kwargs):
        result = original_load(loader, *args, **kwargs);model = result[0];runtime = model._task11_packed;backend = runtime.backend
        apply = runtime.apply

        def tracked(binding, input, bias):
            import torch
            m = input.numel()//binding.shape[1] if isinstance(input, torch.Tensor) and input.ndim >= 1 else None
            if m is None:return apply(binding, input, bias)
            key = (m, *binding.shape)
            if binding.name != 'lm_head' or backend.has_direct(key):return apply(binding, input, bias)
            # Match the core runtime's public input contract before intercepting.
            if torch.is_grad_enabled() or not isinstance(input, torch.Tensor) or input.dtype != torch.bfloat16 or input.device != runtime.device or input.ndim < 1 or input.shape[-1] != 4096 or bias is not None:
                return apply(binding, input, bias)
            with runtime.lock:
                backend.pipeline.drain()
                x = input.reshape(m, 4096);inputs = binding.inputs(x)
                assert backend.routes.headtile._fallback._scratch is runtime.scratch
                value = backend.routes.headtile.kernel_fn(inputs)
                assert value.dtype == torch.bfloat16 and value.shape == (m, 131072) and value.device == runtime.device
                runtime.calls[key] += 1;runtime.fallback_calls[key] += 1
                if backend.is_capturing():runtime.captured_fallback[key] += 1
                calls[str(m)] += 1
                return value.view(*input.shape[:-1], 131072)
        runtime.apply = tracked
        receipts.append(dict(final_after_model_load_before_KV=memory(), scratch_bytes=runtime.scratch.numel()*2,
            head_tile_bytes=4096*4096*2, diagnostic_third_body_slot=False))
        return result
    ModelLoader.load = load
    # 5. runtime_r3: activated UP256 (fused xIELU LUT) in eager context
    import torch
    from tensorrt_llm._torch.modules.mlp import MLP
    from .replacement import PackedMethod
    from ..inject.up_xielu_lut import coefficients
    original_forward = MLP.forward
    up_calls = Counter()

    @functools.wraps(original_forward)
    def forward(mlp, x, lora_params=None):
        method = getattr(mlp.up_proj, 'quant_method', None)
        take = (isinstance(method, PackedMethod) and isinstance(x, torch.Tensor) and x.ndim == 2 and tuple(x.shape) == (256, 4096)
              and getattr(method.runtime.backend.routes, '_r3_activated_up256', False))
        if not take:return original_forward(mlp, x, lora_params=lora_params)
        routes = method.runtime.backend.routes
        # The activated key must never fall through to a raw Linear followed
        # by a second activation. Unsupported call contracts fail closed.
        assert lora_params is None and not torch.is_grad_enabled() and x.dtype == torch.bfloat16 and x.is_contiguous()
        assert getattr(mlp, '_apertus_up_lut', False) and mlp.activation._apertus_lut is not None
        assert coefficients(mlp.activation) == mlp.activation._apertus_lut_coeffs
        assert mlp.activation._apertus_lut.device == x.device == method.runtime.device
        assert routes.row((256, 21504, 4096)) is not None
        method.runtime.backend.pipeline.current_m = 256
        inputs = method.binding.inputs(x);inputs['lut'] = mlp.activation._apertus_lut
        value = method.runtime.backend.direct((256, 21504, 4096), inputs)
        up_calls['activated_up256'] += 1
        return mlp.down_proj(value)
    MLP.forward = forward
    _state.update(load=load, forward=forward, head_calls=calls, up_calls=up_calls, receipts=receipts,
                  linear=linear, stack=stack, workspace_alias=workspace_alias)


def _pipeline():
    stack = _state['stack']
    return stack._models[0]['backend'].pipeline


def status():
    if not _state:
        return dict(installed=False)
    stack = _state['stack']
    result = dict(installed=True, model_admission=False, experimental='R15z: unfinished, TTFT regresses',
                  stack=stack.status(), head_tile_calls=dict(_state['head_calls']),
                  activated_up256_calls=dict(_state['up_calls']), receipts=_state['receipts'],
                  workspace_alias=_state['workspace_alias'].status(), linear=_state['linear'].status())
    if stack._models:
        routes = stack._state['routes']
        captured = {k for k in stack._state['captures'] if k[0] in ('pure_decode', 'graph_decode')}
        expected = {(p, *k) for (p, k) in routes.rows if p in ('pure_decode', 'graph_decode')}
        result['decode_routes'] = dict(expected=len(expected), captured=len(captured & expected),
                                       missing=sorted(str(k) for k in expected - captured))
    return result


def assert_ready(*, require_hits=False):
    from tensorrt_llm._torch.modules.mlp import MLP
    from tensorrt_llm._torch.pyexecutor.model_loader import ModelLoader
    from ..inject import patch_is_active
    from .v10_pipeline_island import IslandTwoAhead
    stack = _state['stack']
    # task11 stack / runtime_r2 / runtime_r3
    stack.assert_ready()
    assert patch_is_active(ModelLoader.load, _state['load'])
    assert patch_is_active(MLP.forward, _state['forward'])
    # runtime_r7 with the runtime_one897 single-key delta: only QKV897 eager.
    for op in ((6144, 4096), (4096, 4096), (21504, 4096), (4096, 21504)):
        assert (('eager_context', (897, *op)) in stack._state['routes'].rows) == ((897, *op) == (897, 6144, 4096))
    # runtime_r14i
    pipeline = _pipeline()
    assert isinstance(pipeline, IslandTwoAhead)
    assert pipeline.pending is None
    assert pipeline.island_resources['extra_bf16_projection_bytes'] == 0
    assert pipeline.island_resources['mask_bytes'] == 4096
    assert pipeline.island_resources['state_bytes'] == 32*4108
    # runtime_r15z
    assert 0 not in pipeline.island_ids
    assert pipeline.island_resources['excluded_sm_ids'] == [0]
    assert pipeline.island_resources['reserved_sms'] == 51  # 30% of the RTX 5090's 170 SMs
    if require_hits:
        # Every pure/graph decode route must have been captured (all 95 decode
        # graph inventories with the measured cuda_graph_config).
        missing = status()['decode_routes']['missing']
        assert not missing, missing
