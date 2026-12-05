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
# Vendored from ApertusBench origin/agent/codex-fusion:kbench/problems/lm_head/task4_graph_heads12_table.py (sha256 a159e0b6154e).
import torch
import torch.nn.functional as F

def _linear(x, w):
    previous = (torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction, torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction_split_k)
    try:
        torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = (False, True)
        return F.linear(x, w)
    finally:
        torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = previous
'Source-pinned dispatch wrapper; empty routes retain strict F.linear.\n\nPer-shape sweep exports add helpers through the decode Runtime execute ABI.\nNothing is tuned during evaluation; all additions need a full decision.\n'
import hashlib
import importlib.util
from pathlib import Path
_HELPERS = {'graph1': ('graph_lm_rank1_helper.py', '0d48aba7d0da766d1a78df64fd1f3cf485adf210837c1d876adece6d00ff3549'), 'graph2': ('graph_lm_rank2_helper.py', 'f6984ac542b7a47bae30eab98bc00626176e4f5de54c7212fa675c71b25d9343')}
_ROUTES = {(40, 131072, 4096): 'graph2', (48, 131072, 4096): 'graph1', (56, 131072, 4096): 'graph1', (64, 131072, 4096): 'graph1', (72, 131072, 4096): 'graph1', (80, 131072, 4096): 'graph2', (88, 131072, 4096): 'graph2', (96, 131072, 4096): 'graph1', (104, 131072, 4096): 'graph1', (112, 131072, 4096): 'graph2', (120, 131072, 4096): 'graph2', (128, 131072, 4096): 'graph1'}
_LT_TACTICS = {}
_modules = {}

def _load_helpers(directory):
    for kind, (filename, expected) in _HELPERS.items():
        path = directory / filename
        actual = hashlib.sha256(path.read_bytes()).hexdigest()
        if actual != expected:
            raise RuntimeError(f'{filename} changed: re-freeze the table before evaluation')
        spec = importlib.util.spec_from_file_location(f'gemm_frozen_{kind}_{actual[:12]}', path)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        _modules[kind] = module
if all(((Path(__file__).parent / name).exists() for name, _ in _HELPERS.values())):
    _load_helpers(Path(__file__).parent)

def prepare(state):
    _load_helpers(Path(state['problem_dir']))
    for module in _modules.values():
        module.prepare(state)

def kernel_fn(inputs):
    x, w = (inputs['x'], inputs['w'])
    route = _ROUTES.get((x.shape[0], w.shape[0], x.shape[1]))
    if route is None:
        return _linear(x, w)
    return _modules[route].kernel_fn(inputs)
