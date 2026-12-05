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
# Vendored from ApertusBench origin/agent/codex-fusion@2109d09010:agents/task11/vendor/agents/task5/wm1curve_selected.py
"""Task5 M16 screen hypotheses; full operator/model gates still required."""
import hashlib
import importlib.util
from pathlib import Path
_p=Path(__file__).resolve().parent
if not (_p/'decode_linear.py').exists():_p=Path(__file__).resolve().parents[2]/'kbench/problems/gemm_c12w_prefill'
ROUTES={(72, 6144, 4096): ('wm1curve_m72n64k64s2c2g2', 1), (88, 4096, 4096): ('wm1curve_m88n64k64s2c2g2', 1), (112, 6144, 4096): ('wm1curve_m112n64k64s2c2g2', 1)}
SOURCES={'wm1curve_m72n64k64s2c2g2': '2dea3a0e05240fd0af8d5f4b0c3fe7a49edd9beb88c24cfca38664fffb523497', 'wm1curve_m88n64k64s2c2g2': '77e56b8254411783b4fba2b5a4a52d210205dfb1257a37a40d56186d0fba6834', 'wm1curve_m112n64k64s2c2g2': '44fab3ec259648f11774f29c89296644f93480dd6e28627ee854e9cb65e686a2'}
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
