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
# Flattened from ApertusBench origin/agent/codex-fusion@2109d09010:agents/task11/routes.py
# plus the Routes subclasses that runtime_r2/r3/r6/r7/r8/one128/one897 installed
# through unittest.mock.patch on the way to R15z.
"""R15z phase-specific, source-pinned c12w operator routes (flattened).

``plans/c12w/v10-routes.json`` holds the final (phase, key) -> kernel rows that
the R15z wrapper chain built at runtime; it was regenerated from the chain's
plan files and matches ``routes-r15z.json`` (133 c12w keys). Keys without a row
fall back to exact reconstruction into scratch plus the original V7 callback;
``lm_head`` without a row uses the bounded native head (``head_coal_4096``).
"""
import hashlib
import json
from pathlib import Path

from ..paths import KERNELS_DIR, PLANS_DIR
from . import load_kernel

HERE = KERNELS_DIR / 'c12w'
V10 = HERE / 'v10'
TABLE = PLANS_DIR / 'c12w' / 'v10-routes.json'


def _sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def plan():
    p = json.loads(TABLE.read_text())
    for r in p['rows']:
        if _sha(HERE / r['source']) != r['sha256']:
            raise RuntimeError('V10 vendored kernel changed: ' + r['source'])
    return p


def load(path):
    return load_kernel(Path(path))


def unpack_island():
    return load(V10 / 'unpack_island.py')


class Routes:
    def __init__(self):
        self.plan = plan()
        self.rows = {}
        self.modules = {}
        for r in self.plan['rows']:
            path = str(HERE / r['source'])
            self.modules.setdefault(path, None)
            self.rows[(r['phase'], tuple(r['key']))] = (path, r)
        for path in self.modules:
            self.modules[path] = load(Path(path))
        self.unpack = load(V10 / 'kbench/problems/gemm_c12w_prefill/unpackcoal_default.py')
        # runtime_r2.ContextRoutes: bounded native head.
        self.headtile = load(V10 / 'head_coal_4096.py')
        self.modules['bounded_native_head'] = self.headtile
        # runtime_r3.ExtraRoutes: the activated (fused xIELU) UP256 route.
        self._r3_activated_up256 = bool(self.plan['activated_up256'])

    def prepare(self, scratch):
        import torch
        state = dict(c12w_decode_scratch=scratch,
                     weights={'head': torch.empty((131072, 4096), dtype=torch.bfloat16, device='meta')},
                     problem_dir=str(V10 / 'kbench/problems/gemm_c12w_prefill'))
        for module in self.modules.values():
            if hasattr(module, 'prepare'):
                module.prepare(state)

    @staticmethod
    def phase(m):
        import torch
        from ..inject import gemm_stack_v5 as v5
        decode = v5._decode_m.get()
        if decode == m:
            return 'pure_decode' if m <= 16 else 'graph_decode'
        return 'eager_context' if decode is None and not torch.cuda.is_current_stream_capturing() else 'mixed'

    def row(self, key):
        return self.rows.get((self.phase(key[0]), key))

    def run(self, key, inputs):
        path, r = self.row(key)
        if r.get('splits') is not None:
            inputs = dict(inputs, split_override=r['splits'])
        return self.modules[path].kernel_fn(inputs)


def prebuild():
    """Compile every v10 kernel on the CPU (the original routes.prebuild)."""
    import torch
    Routes()
    unpack_island().api()
    assert not torch.cuda.is_initialized()
