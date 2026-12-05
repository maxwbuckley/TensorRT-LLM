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
# Vendored from ApertusBench origin/agent/codex-fusion@2109d09010:agents/task11/stack.py
"""Experimental packed-only V10 operator composition and exact scratch fallback."""
from collections import Counter
import functools
from pathlib import Path
import weakref
ROOT=Path(__file__).resolve().parents[2]
_state={};_models=[]

def install(*,overlap=True,check=False,grid=680):
    assert not _state
    import torch
    from torch.utils._python_dispatch import _disable_current_modes
    from tensorrt_llm._torch.pyexecutor.model_loader import ModelLoader
    from tensorrt_llm._torch.modules.mlp import MLP
    # Port: R15z's unittest.mock chain (runtime_r2 -> r15z) replaced
    # routes.Routes, pipeline.Pipeline and arena.PackedArena before this
    # import ran; import the composed classes directly instead.
    from . import replacement,trt_adapter,cuda_backend,prefill,open_archive
    from .v10_runtime import SmallArena as PackedArena
    from .v9_stack import memory
    from .v10_routes import Routes
    from .v10_pipeline_island_nozero import NoZeroTwoAhead as Pipeline
    routes=Routes();archive=open_archive()
    original_load=ModelLoader.load
    calls=Counter();captures=Counter();fallback_checks={}
    class Backend(cuda_backend.Backend):
        def __init__(self):super().__init__();self.routes=routes;self.pipeline=None
        def allocate_workspace(self,elements,device):
            p=archive.storage_plan();self.arena=PackedArena(p['packed_projection_bytes'],p['model_modules']*4,elements,device)
            self.scratch=self.arena.scratch;routes.prepare(self.scratch);return self.scratch
        def upload(self,packed,device):return self.arena.upload(packed,device)
        def has_direct(self,key):return routes.row(key) is not None
        def direct(self,key,inputs):
            calls[(routes.phase(key[0]),*key)]+=1
            if torch.cuda.is_current_stream_capturing():captures[(routes.phase(key[0]),*key)]+=1
            return routes.run(key,inputs)
        def consume_dense(self,binding,scratch,callback):
            def consume(weight):
                if check:
                    # Diagnostic third slot is inside existing head workspace.
                    size=binding.shape[0]*binding.shape[1]
                    if binding.name!='lm_head':
                        begin=2*self.pipeline.slot_elements;ref=scratch[begin:begin+size].view(binding.shape)
                        i=binding.inputs(None);self.ext.unpack_into(i['words'],i['header'],i['payload'],i['bias'],ref,*binding.shape)
                        key=(routes.phase(self.pipeline.current_m or 0),binding.name)
                        count=fallback_checks.setdefault(key,torch.zeros(3,dtype=torch.int64,device=weight.device))
                        count[0]+=(weight.view(torch.int16)!=ref.view(torch.int16)).sum();count[1]+=size;count[2]+=1
                return callback(weight)
            return self.pipeline.consume(binding,scratch,consume)
    @functools.wraps(original_load)
    def load(loader,*args,**kwargs):
        assert not _models
        result=original_load(loader,*args,**kwargs);model=result[0];trt_adapter.eligible_model(model);before=memory()
        with _disable_current_modes(),torch.inference_mode():
            backend=Backend();runtime=replacement.replace(model,archive,backend)
            backend.pipeline=Pipeline(backend,runtime,enabled=overlap,grid=grid)
            # Record actual M even for direct routes before selecting lookahead.
            apply=runtime.apply
            def tracked(binding,input,bias):
                m=input.numel()//binding.shape[1]
                if binding.name!='lm_head':backend.pipeline.current_m=m
                else:backend.pipeline.drain()
                return apply(binding,input,bias)
            runtime.apply=tracked
        model._task11_packed=runtime
        import gc
        gc.collect();torch.cuda.empty_cache()
        _models.append(dict(model=weakref.ref(model),backend=backend,runtime=runtime,before=before,after=memory()))
        return result
    ModelLoader.load=load
    # Preserve V7's native fused xIELU for all non512 context weights.
    previous=prefill.wrap(MLP.forward)
    @functools.wraps(previous)
    def mlp_forward(mlp,x,lora_params=None):
        method=getattr(mlp.up_proj,'quant_method',None)
        eligible=(isinstance(method,replacement.PackedMethod) and isinstance(method.runtime.backend,Backend)
            and lora_params is None and isinstance(x,torch.Tensor) and x.ndim==2 and tuple(x.shape)==(512,4096)
            and x.dtype==torch.bfloat16 and x.is_contiguous() and not torch.is_grad_enabled()
            and routes.row((512,21504,4096)) is not None and getattr(mlp,'_apertus_up_lut',False))
        if not eligible:
            if isinstance(method,replacement.PackedMethod) and isinstance(x,torch.Tensor):method.runtime.backend.pipeline.current_m=x.numel()//x.shape[-1]
            return previous(mlp,x,lora_params=lora_params)
        from ..inject.up_xielu_lut import coefficients
        activation=mlp.activation
        assert activation._apertus_lut is not None and coefficients(activation)==activation._apertus_lut_coeffs
        inputs=method.binding.inputs(x);inputs['lut']=activation._apertus_lut
        method.runtime.backend.pipeline.current_m=512
        value=method.runtime.backend.direct((512,21504,4096),inputs)
        return mlp.down_proj(value)
    MLP.forward=mlp_forward
    _state.update(load=load,mlp_forward=mlp_forward,routes=routes,calls=calls,captures=captures,checks=fallback_checks,overlap=overlap)

def status():
    return dict(model_admission=False,calls={str(k):v for k,v in _state['calls'].items()},
        captures={str(k):v for k,v in _state['captures'].items()},checks={str(k):v.tolist() for k,v in _state['checks'].items()},
        models=[dict(before=m['before'],after=m['after'],arena=m['backend'].arena.status(),packed=m['runtime'].status(),pipeline=m['backend'].pipeline.status()) for m in _models])

def assert_ready():
    assert len(_models)==1
    for m in _models:
        assert m['runtime'].status()['all_dense_parameters_released'] and m['backend'].arena.status()['all_arrays_uploaded']
        assert m['backend'].pipeline.pending is None
