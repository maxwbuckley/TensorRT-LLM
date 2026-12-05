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
# Vendored from ApertusBench origin/agent/codex-fusion@2109d09010:agents/task11/vendor/kbench/problems/gemm_c12w/strict_split_c12w_split_w4m1k64s2c2_ceil.py
"""Strict quick-filtered route mask; fully timed shared decode elsewhere."""
import importlib.util
from pathlib import Path
_p=Path(__file__).resolve().parent
if not (_p/'codec_mma.py').exists():_p=_p.parent/'problem'
_s=importlib.util.spec_from_file_location(__name__+'_source',_p/'c12w_split_w4m1k64s2c2_ceil.py')
_m=importlib.util.module_from_spec(_s);_s.loader.exec_module(_m)
def prepare(state):_m.prepare(state)
def kernel_fn(inputs):
 key=(int(inputs['x'].shape[0]),inputs['n'],inputs['k'])
 return _m.kernel_fn(inputs) if key in ROUTES else _m._fallback.kernel_fn(inputs)

ROUTES={(48, 131072, 4096), (24, 4096, 21504), (64, 4096, 4096), (96, 4096, 21504), (104, 21504, 4096), (64, 4096, 21504), (72, 131072, 4096), (32, 4096, 4096), (56, 6144, 4096), (32, 131072, 4096), (32, 4096, 21504), (48, 4096, 4096), (120, 131072, 4096), (56, 21504, 4096), (80, 6144, 4096), (48, 4096, 21504), (88, 21504, 4096), (40, 6144, 4096), (24, 6144, 4096), (72, 4096, 21504), (112, 21504, 4096), (80, 21504, 4096), (104, 131072, 4096), (88, 131072, 4096), (64, 6144, 4096), (96, 21504, 4096), (40, 21504, 4096), (24, 21504, 4096), (48, 6144, 4096), (88, 4096, 4096), (112, 131072, 4096), (56, 131072, 4096), (64, 21504, 4096), (88, 4096, 21504), (48, 21504, 4096), (72, 6144, 4096), (40, 131072, 4096), (56, 4096, 4096), (32, 6144, 4096), (80, 131072, 4096), (64, 131072, 4096), (40, 4096, 4096), (72, 21504, 4096), (96, 131072, 4096), (56, 4096, 21504), (40, 4096, 21504), (24, 131072, 4096), (80, 4096, 4096), (32, 21504, 4096), (120, 21504, 4096), (80, 4096, 21504), (24, 4096, 4096)}
