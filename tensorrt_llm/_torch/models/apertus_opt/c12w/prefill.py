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
# Vendored from ApertusBench origin/agent/codex-fusion@2109d09010:agents/c12w/prefill.py
"""Preserve the existing V6 up+activation prefill callback on decoded weights.

The outer callback consumes decoded up weights before nested down replacement
reuses the same scratch. No full BF16 weight copy or proxy survives the call.
"""
import functools
import torch
from .replacement import PackedMethod,DenseView


class MLPView:
    __slots__=('_module','up_proj')
    def __init__(self,module,up):self._module=module;self.up_proj=up
    def __getattr__(self,name):return getattr(self._module,name)


def wrap(original_forward):
    @functools.wraps(original_forward)
    def forward(mlp,x,lora_params=None):
        method=getattr(mlp.up_proj,'quant_method',None)
        eligible=(isinstance(method,PackedMethod) and getattr(mlp,'_apertus_up_lut',False)
            and lora_params is None and not torch.is_grad_enabled() and isinstance(x,torch.Tensor)
            and x.dtype==torch.bfloat16 and x.ndim==2 and x.is_contiguous()
            and x.shape[-1]==method.binding.shape[1] and 1024<=x.shape[0]<=8192
            and x.device==method.runtime.device)
        if not eligible:return original_forward(mlp,x,lora_params=lora_params)
        def consume(weight):
            up=DenseView(mlp.up_proj,weight,method.binding.original_method)
            return original_forward(MLPView(mlp,up),x,lora_params=None)
        return method.runtime.consume_dense(method.binding,consume)
    return forward
