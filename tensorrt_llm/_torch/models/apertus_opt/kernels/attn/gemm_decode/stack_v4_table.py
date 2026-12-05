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
# Vendored from ApertusBench origin/agent/claude-attn:kbench/problems/gemm_decode_mid/stack_v4_table.py (sha256 50effab03035).
"""Task5 proposed v3 BF16/acc32 combination; exact-entry gates required; no tuning during evaluation.

Helpers are snapshotted with the problem and pinned by source hash. Compile
all three helper tables and this file on CPU before submitting. M1 and every
unlisted case use the original fp32-reduction F.linear baseline.
"""
import hashlib
import importlib.util
from pathlib import Path
_HELPERS = {'lt': ('lt_table.py', 'af2e2a7aff66d814ebfdfcf602227216f60128ada261c7f5bdf9213fe1a6dc90'), 'stream': ('stream_table.py', 'ef03cc2b8402a2ebd7ea75206e607add0dbf258a89613f66115d16d784415996'), 'cutlass': ('cutlass_table.py', '41ef80fe1b76219453755131d39e81608c2d41c89f6905d59b307293ad30a166'), 'up128': ('cutlass_up128.py', '173b31b295f6f4b3a63786fdb5cc0c1ecc90c67453ee9a6dd190c683dff23d30'), 'sweep0': ('sweep_winners_helper0.py', 'b611ce4fa30ba6adc2845fb3de1f27fab918d7f58e79bbd8dedd40537a8848a3'), 'sweep1': ('sweep_winners_helper1.py', 'd32ff7a2108ebe1fcca6807482f71c9d16238d1cbf7fa460f6643dafe9547565'), 'sweep2': ('sweep_winners_helper2.py', 'aef8dfd81b014df284d76371b29eaa0f4c5f6cc8296c75ee30947522a50cea66'), 'sweep3': ('sweep_winners_helper3.py', '09316173b53dedf088e18059255c81184d68bdc5902617898a67c8cc2a3b52d9'), 'sweep4': ('sweep_winners_helper4.py', 'bfb0d7a72e19361249fc15bd9ca03684e5f855a32724f82c50915b01e6854862'), 'prefill_task3': ('task3_gemm_prefill_helper0.py', '6ebf6373a48e74e39347dd6d55ab88fa227b94976dacceb34c64e0c45c729ca9'), 'fullk_stream': ('stream_mma8.py', '286b66676e7b57ac70c66f913b4f54e23220a98387494d52dde765235f81e0a7'), 'graph1': ('graph_decode_rank1_helper.py', '9bd792cb5cb5097004495c218a10d62ecc4e248aab5568ed067fcdb08dee40a3'), 'graph2': ('graph_decode_rank2_helper.py', 'bd94944507094dc0c961556fd28d5cb3328e1a078d2f9c2a463a137d96aeb7b3')}
_ROUTES = {(16, 21504, 4096): 'cutlass', (256, 21504, 4096): 'cutlass', (64, 4096, 4096): 'sweep0', (128, 4096, 4096): 'sweep0', (96, 21504, 4096): 'sweep1', (192, 4096, 4096): 'sweep1', (192, 4096, 21504): 'sweep1', (3, 4096, 4096): 'sweep3', (3, 21504, 4096): 'sweep3', (3, 4096, 21504): 'sweep3', (4, 6144, 4096): 'sweep3', (4, 21504, 4096): 'sweep3', (5, 6144, 4096): 'sweep3', (5, 4096, 4096): 'sweep3', (5, 21504, 4096): 'sweep3', (6, 6144, 4096): 'sweep3', (6, 4096, 4096): 'sweep3', (6, 21504, 4096): 'sweep3', (7, 6144, 4096): 'sweep3', (7, 4096, 4096): 'sweep3', (7, 21504, 4096): 'sweep3', (8, 6144, 4096): 'sweep3', (8, 4096, 4096): 'sweep3', (1024, 6144, 4096): 'prefill_task3', (1024, 4096, 4096): 'prefill_task3', (2048, 6144, 4096): 'prefill_task3', (2048, 4096, 4096): 'prefill_task3', (4096, 4096, 4096): 'prefill_task3', (8192, 6144, 4096): 'prefill_task3', (8192, 4096, 4096): 'prefill_task3', (8192, 4096, 21504): 'prefill_task3', (16, 4096, 21504): 'fullk_stream', (32, 21504, 4096): 'graph1', (24, 21504, 4096): 'graph1', (48, 6144, 4096): 'graph2', (48, 4096, 4096): 'graph1', (72, 6144, 4096): 'graph1', (72, 4096, 4096): 'graph1', (72, 4096, 21504): 'graph2', (80, 4096, 4096): 'graph2', (112, 6144, 4096): 'graph1', (112, 4096, 21504): 'graph1', (16, 4096, 4096): 'fullk_stream'}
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
    _modules['fullk_stream']._plans[16, 4096, 21504] = [33, 1]
    _modules['fullk_stream']._plans[16, 4096, 4096] = [27, 1]
if all(((Path(__file__).parent / name).exists() for name, _ in _HELPERS.values())):
    _load_helpers(Path(__file__).parent)

def prepare(state):
    _load_helpers(Path(state['problem_dir']))
    _modules['lt']._TACTICS = _LT_TACTICS
    for module in _modules.values():
        module.prepare(state)

def kernel_fn(inputs):
    x, w = (inputs['x'], inputs['w'])
    route = _ROUTES.get((x.shape[0], w.shape[0], x.shape[1]))
    if route is None:
        return _modules['lt']._linear(x, w)
    return _modules[route].kernel_fn(inputs)
