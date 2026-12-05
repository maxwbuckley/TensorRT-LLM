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
# Vendored from ApertusBench origin/agent/codex-fusion@2109d09010:agents/task9/mixed_short_native.py
"""Diagnostic: keep pure prefill V8, bypass only eligible short mixed calls.

Reuse the source-pinned native Linear and attention implementations. The
narrower predicate is explicit; no kernel or precision setting changes.
"""
import functools
from .short_linear_native import claims as _base_claims

_state={}


def claims(meta):
    return meta.num_generations>0 and _base_claims(meta)


def install():
    if _state:raise RuntimeError('Install once in a fresh engine')
    from . import short_linear_native as linear
    from ..inject import short_prefill_native as attn
    assert not linear._state and not attn._state
    linear.claims=claims
    linear.install()
    cls=attn.fa2_prefill._state['cls']
    pure_ineligible=cls._ineligible
    attn.install()
    old_ineligible=cls._ineligible

    @functools.wraps(old_ineligible)
    def ineligible(self,q,k,v,metadata,fwd):
        if metadata.num_generations>0:
            return old_ineligible(self,q,k,v,metadata,fwd)
        return pure_ineligible(self,q,k,v,metadata,fwd)

    cls._ineligible=ineligible
    _state.update(claims=claims,ineligible=ineligible,linear=linear,attn=attn,cls=cls)


def assert_ready(*,require_hits=True):
    assert _state['linear'].claims is _state['claims']
    assert _state['cls']._ineligible is _state['ineligible']
    _state['attn'].assert_ready(require_hits=require_hits)
    if require_hits:
        _state['linear'].assert_ready()
    else:
        from ..inject import patch_is_active
        from tensorrt_llm._torch.models.modeling_apertus import ApertusForCausalLM
        from tensorrt_llm._torch.modules.linear import UnquantizedLinearMethod
        linear=_state['linear']
        assert patch_is_active(ApertusForCausalLM.forward,linear._state['forward'])
        assert patch_is_active(UnquantizedLinearMethod.apply,linear._state['apply'])
        assert not linear._active.get()


def status():
    return dict(installed=bool(_state),scope='Short uncached contexts with generations present and total requests<=2 only',
                linear=_state['linear'].status(),attention=_state['attn'].status())
