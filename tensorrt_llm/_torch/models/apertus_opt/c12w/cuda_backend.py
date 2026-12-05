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
# Vendored from ApertusBench origin/agent/codex-fusion@2109d09010:agents/c12w/cuda_backend.py
"""GPU backend for queued replacement validation, with one decoded scratch.

Import/prebuild are CPU-only. Production installation additionally requires
completed operator and runtime-graph evidence. Like the existing V6 shared
workspaces, the scratch assumes serialized model executions; concurrent graph
replays from separate engines use separate Runtime instances.
"""
import importlib.util
from pathlib import Path
import sys
import torch

from ..paths import KERNELS_DIR
ROOT=KERNELS_DIR/'c12w'
_decoder=None


def prebuild():
    global _decoder
    if _decoder is None:
        path=ROOT/'decode_c12w_mma/decode_linear.py'
        spec=importlib.util.spec_from_file_location('c12w_replacement_decoder',path)
        _decoder=importlib.util.module_from_spec(spec);sys.modules[spec.name]=_decoder;spec.loader.exec_module(_decoder)
    return _decoder._ext


class Backend:
    def __init__(self,routes=None):
        self.ext=prebuild();self.routes={} if routes is None else dict(routes)

    def allocate_workspace(self,elements,device):
        if device.type!='cuda':raise RuntimeError('CUDA replacement backend requires a CUDA device')
        return torch.empty(elements,device=device,dtype=torch.bfloat16)

    def upload(self,packed,device):
        return {key:torch.from_numpy(getattr(packed,key)).to(device) for key in ('words','header','payload','bias')}

    def is_capturing(self):return torch.cuda.is_current_stream_capturing()
    def has_direct(self,key):return key in self.routes
    def direct(self,key,inputs):return self.routes[key](inputs)

    def consume_dense(self,binding,scratch,callback):
        n,k=binding.shape;out=scratch[:n*k].view(n,k);inputs=binding.inputs(None)
        self.ext.unpack_into(inputs['words'],inputs['header'],inputs['payload'],inputs['bias'],out,n,k)
        # Decode and original V6/native callback enqueue on the current stream.
        # The caller's precision/phase context is preserved, including prefill.
        return callback(out)
