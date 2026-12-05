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
# Vendored from ApertusBench origin/agent/codex-fusion@2109d09010:agents/task11/vendor/kbench/problems/gemm_c12w_newdecode_16c455eb26e6/selected.py
"""Task5 M16 screen hypotheses; full operator/model gates still required."""
import hashlib
import importlib.util
from pathlib import Path
_p=Path(__file__).resolve().parent
if not (_p/'decode_linear.py').exists():_p=_p.parent/'problem'
ROUTES={(72, 4096, 4096): ('decodeexact_m72_w4n1k64s3', 5), (72, 4096, 21504): ('decodeexact_m72_w4n2k32s3', 5), (80, 4096, 4096): ('decodeexact_m80_w4n2k32s3', 5), (80, 4096, 21504): ('decodeexact_m80_w4n2k32s3', 5), (88, 6144, 4096): ('decodeexact_m88_w4n1k64s3', 5), (88, 4096, 4096): ('decodeexact_m88_w8n1k32s3', 5), (88, 4096, 21504): ('decodeexact_m88_w4n2k32s3', 5), (96, 4096, 21504): ('decodeexact_m96_w4n2k32s3', 5), (104, 6144, 4096): ('decodeexact_m104_w4n1k64s3', 5), (104, 4096, 4096): ('decodeexact_m104_w8n1k32s3', 5), (104, 4096, 21504): ('decodeexact_m104_w4n2k32s3', 5), (112, 4096, 4096): ('decodeexact_m112_w8n1k32s3', 5), (112, 4096, 21504): ('decodeexact_m112_w4n2k32s3', 5), (16, 4096, 4096): ('m16_dw2_bk64_stages2_ctas3', 4)}
SOURCES={'decodeexact_m80_w4n2k32s3': '6b3c786aee6c2ca70bd378c804615c79a6844f731eb6cd9256fa42f5d16961f4', 'decodeexact_m104_w8n1k32s3': '604cdb6ba4190676b9d3be5302ff107427eb9945a206268c7ab22f94fced4a94', 'decodeexact_m112_w4n2k32s3': 'a145f9cc3a169ef61fa35ae3a191319973913af2341af16c438ffaec938879e0', 'decodeexact_m72_w4n1k64s3': 'b1cc59165305f54cadef1b9bb3eb68ef7f4342e139fc7e5118f7a18cb51bbb55', 'decodeexact_m104_w4n2k32s3': '0ba4a76b8a7ef18bcac786603ff6ac669e2fa737adaa20e98ea11a9e96851e61', 'decodeexact_m88_w4n1k64s3': '6e72526d47afa10b6ce1224d163c14351030fecf8aabb18fefe9b51ab0b67887', 'm16_dw2_bk64_stages2_ctas3': '0e6bb54d2aa8ec82a76dd9596d71e12c9996c8a801f974519e3bd05df05a1105', 'decodeexact_m104_w4n1k64s3': '7aa225395d89a798137b6cc309698458d06f7f9ea1efdf57bbccc520098480e7', 'decodeexact_m72_w4n2k32s3': '6bab09f8c839961b9978ef2e27d3fdf35c9676dfce2bcf4dd849bdea36be28a9', 'decodeexact_m112_w8n1k32s3': '4cb9fa3f19f0e0de8b90d9fafb8a0977e22724da267ea4e10878af19b85c2bda', 'decodeexact_m96_w4n2k32s3': 'b11d21155fb8e64f142e8b4435cde626fa08a72820229a5170a1916015109f61', 'decodeexact_m88_w8n1k32s3': 'f0f8b669866bc4af4c8ed25642b88493bba4e8ffac462ef0d970c10cfefd9057', 'decodeexact_m88_w4n2k32s3': 'be587d38fdd3c8e981f49cd5afa477470ba34ed7eef44d724b1ab3b08335fa55'}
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
 if not row:return _fallback.kernel_fn(inputs)
 split=row[1];k=inputs['k'];options=dict(split_override=split)
 ceil_slice=((k//64+split-1)//split)*64
 if split>1 and ceil_slice*(split-1)>=k:options['slice_override']=max(64,(k//64//split)*64)
 return _modules[row[0]].kernel_fn(dict(inputs,**options))
