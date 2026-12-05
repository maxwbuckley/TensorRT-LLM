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
# Vendored from ApertusBench 3a56c9438365:apertus_bench/inject/short_prefill_native.py
"""Task9 ablation: delegate short b1/b2 context attention to native FMHA.

Only uncached context batches with <=2 requests and max prompt <=128 tokens
are affected. Decode and longer prompts retain the accepted V7 routes.
"""
from collections import Counter
import functools

from . import fa2_prefill, patch_is_active

_state = {}
_hits = Counter()


def prebuild():
    pass


def install():
    if _state:
        return
    cls = fa2_prefill._state['cls']
    if cls is None:
        raise RuntimeError('short_prefill_native requires fa2_prefill (installed by gemm_stack_v6/v7) first')
    original = cls._ineligible

    @functools.wraps(original)
    def ineligible(self, q, k, v, metadata, fwd):
        reason = original(self, q, k, v, metadata, fwd)
        nc = metadata.num_contexts
        if reason is None and 0 < nc <= 2 and nc + metadata.num_generations <= 2:
            if int(metadata.prompt_lens_cpu_runtime[:nc].max()) <= 128:
                _hits[f'B{nc}'] += 1
                return 'task9_short_native'
        return reason

    cls._ineligible = ineligible
    _state.update(cls=cls, patched=ineligible)


def assert_ready(*, require_hits=False):
    if not _state or not patch_is_active(_state['cls']._ineligible, _state['patched']):
        raise RuntimeError('short-prefill native route missing/replaced')
    if require_hits and not _hits:
        raise RuntimeError('short-prefill native route never executed')


def status():
    return {'installed': bool(_state), 'calls_eager_or_capture': dict(_hits),
            'max_context_requests': 2, 'max_prompt_tokens': 128}
