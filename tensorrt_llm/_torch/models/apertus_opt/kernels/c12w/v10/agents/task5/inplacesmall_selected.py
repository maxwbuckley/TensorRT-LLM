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
# Vendored from ApertusBench origin/agent/codex-fusion@2109d09010:agents/task11/vendor/agents/task5/inplacesmall_selected.py
"""Task5 M16 screen hypotheses; full operator/model gates still required."""
import hashlib
import importlib.util
from pathlib import Path
_p=Path(__file__).resolve().parent
if not (_p/'decode_linear.py').exists():_p=Path(__file__).resolve().parents[2]/'kbench/problems/gemm_c12w_prefill'
ROUTES={(80, 6144, 4096): ('inplacesmall_m96n64k64s2d1g2', 1), (112, 6144, 4096): ('inplacesmall_m64n64k64s2d2g2', 1), (120, 6144, 4096): ('inplacesmall_m64n64k64s2d2g2', 1)}
SOURCES={'inplacesmall_m96n64k64s2d1g2': 'a0e0e9153f7517af0ca414091279fc0653839039c8bdb7a2db22c5d281c9cc34', 'inplacesmall_m64n64k64s2d2g2': '252af9a486469d2a9e3ce49cd2cb149681349b2129bad243cd6c137c5a70de92'}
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
