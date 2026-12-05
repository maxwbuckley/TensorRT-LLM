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
# Vendored from ApertusBench origin/agent/codex-fusion@2109d09010:agents/task11/vendor/agents/task5/midpipe_selected.py
"""Task5 M16 screen hypotheses; full operator/model gates still required."""
import hashlib
import importlib.util
from pathlib import Path
_p=Path(__file__).resolve().parent
if not (_p/'decode_linear.py').exists():_p=Path(__file__).resolve().parents[2]/'kbench/problems/gemm_c12w_prefill'
ROUTES={(128, 4096, 21504): ('midpipe_m128n128k64s2_a', 1), (128, 131072, 4096): ('midpipe_m128n128k64s2_a', 1)}
SOURCES={'midpipe_m128n128k64s2_a': '9dfa64c38795b73fce3048726ef71a34a5cd91e94f6f6da327a639231cbf88bc'}
def load(name):
 spec=importlib.util.spec_from_file_location(__name__+'_'+name,_p/(name+'.py'))
 module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module);return module
_fallback=load('decode_linear')
_modules={}
for name,pin in SOURCES.items():
 assert hashlib.sha256((_p/(name+'.py')).read_bytes()).hexdigest()==pin
 _modules[name]=load(name)
def prepare(state):
 _fallback.prepare(state)
 for module in _modules.values():module.prepare(state)
def kernel_fn(inputs):
 row=ROUTES.get((int(inputs['x'].shape[0]),inputs['n'],inputs['k']))
 return _modules[row[0]].kernel_fn(dict(inputs,split_override=row[1])) if row else _fallback.kernel_fn(inputs)
