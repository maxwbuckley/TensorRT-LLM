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
# Vendored from ApertusBench origin/agent/codex-fusion@2109d09010:agents/task9/short_linear_native.py
"""Diagnostic: stock Linear dispatch for uncached short <=2-request prefill.

Install after the full V8 stack. Pure decode and larger/longer context batches
retain every original route. This isolates GEMM route/dispatch costs from FA2.
"""
from collections import Counter
from contextvars import ContextVar
import functools

_active = ContextVar('task9_short_native_linears', default=False)
_state = {}
_hits = Counter()


def claims(meta):
    nc = meta.num_contexts
    if not (0 < nc <= 2 and nc + meta.num_generations <= 2):
        return False
    import torch
    prompt = meta.prompt_lens_cpu_runtime[:nc]
    kv = meta.kv_lens_runtime[:nc]
    return int(prompt.max()) <= 128 and int(prompt.sum()) == meta.num_ctx_tokens and torch.equal(prompt, kv)


def install():
    if _state: return
    from ..inject import patch_is_active
    from tensorrt_llm._torch.models.modeling_apertus import ApertusForCausalLM
    from tensorrt_llm._torch.modules.linear import UnquantizedLinearMethod
    original_forward = ApertusForCausalLM.forward
    original_apply = UnquantizedLinearMethod.apply
    stock = original_apply
    depth = 0
    while hasattr(stock, '__wrapped__'):
        stock = stock.__wrapped__; depth += 1
    assert stock.__qualname__ == 'UnquantizedLinearMethod.apply' and depth > 0

    @functools.wraps(original_forward)
    def forward(model, attn_metadata, *args, **kwargs):
        take = claims(attn_metadata)
        token = _active.set(take)
        if take: _hits[f'prefill:B{attn_metadata.num_contexts+attn_metadata.num_generations}'] += 1
        try: return original_forward(model, attn_metadata, *args, **kwargs)
        finally: _active.reset(token)

    @functools.wraps(original_apply)
    def apply(method, module, input, bias):
        if _active.get():
            _hits[f'linear:M{input.numel()//input.shape[-1]}'] += 1
            return stock(method, module, input, bias)
        return original_apply(method, module, input, bias)

    ApertusForCausalLM.forward = forward
    UnquantizedLinearMethod.apply = apply
    _state.update(forward=forward, apply=apply, depth=depth, patch_is_active=patch_is_active)


def status(): return dict(installed=bool(_state), skipped_wrapper_depth=_state.get('depth'), calls=dict(_hits))


def assert_ready():
    from tensorrt_llm._torch.models.modeling_apertus import ApertusForCausalLM
    from tensorrt_llm._torch.modules.linear import UnquantizedLinearMethod
    p = _state['patch_is_active']
    assert p(ApertusForCausalLM.forward, _state['forward']) and p(UnquantizedLinearMethod.apply, _state['apply'])
    assert _hits and not _active.get()
