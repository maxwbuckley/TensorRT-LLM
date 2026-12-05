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
# Vendored from ApertusBench origin/agent/codex-fusion@2109d09010:agents/c12w/replacement.py
"""Exact packed-weight replacement core; importing this file installs nothing.

A backend owns one shared decoded-weight scratch and must serialize every dense
callback through consume_dense(). Bind only after all loaded tensors match the
proved archive. The production adapter supplies its own strict model eligibility.
No original BF16 Parameter or view is retained by bindings or dense proxies.
"""
from collections import Counter
from dataclasses import dataclass
import hashlib
import threading
import weakref
import torch
from torch import nn


@dataclass(frozen=True)
class Spec:
    name:str
    module:nn.Module
    keys:tuple
    shape:tuple
    hashes:tuple
    rows:tuple


@dataclass
class Binding:
    name:str
    module:weakref.ReferenceType
    shape:tuple
    original_method:object

    def inputs(self,x):
        module=self.module()
        if module is None:raise RuntimeError('packed module was destroyed')
        return dict(x=x,n=self.shape[0],k=self.shape[1],**{
            key:getattr(module,'_c12w_'+key) for key in ('words','header','payload','bias')})


class DenseView:
    """Ephemeral module view for the original V6/native caller, never cached."""
    __slots__=('_module','weight','quant_method')
    def __init__(self,module,weight,original_method):
        self._module=module;self.weight=weight;self.quant_method=original_method

    def __getattr__(self,name):return getattr(self._module,name)

    def __call__(self,input,**kwargs):
        # Used only by an already-eligible TP1/bias-free MLP prefill adapter.
        if kwargs:raise RuntimeError('dense MLP view does not accept LoRA/collective arguments')
        return self.quant_method.apply(self,input,self._module.bias)


class PackedMethod:
    def __init__(self,runtime,binding):self.runtime=runtime;self.binding=binding

    def apply(self,module,input,bias):
        if self.binding.module() is not module:raise RuntimeError('packed binding moved between modules')
        return self.runtime.apply(self.binding,input,bias)

    def load_weights(self,*args,**kwargs):raise RuntimeError('packed frozen model requires a fresh load for new weights')
    def pre_reload_weights(self,*args,**kwargs):raise RuntimeError('packed frozen model cannot reload dense weights in place')
    def __getattr__(self,name):return getattr(self.binding.original_method,name)


class Runtime:
    def __init__(self,backend,device,workspace_elements):
        self.backend=backend;self.device=torch.device(device)
        self.scratch=backend.allocate_workspace(workspace_elements,self.device)
        self.bindings={};self.calls=Counter();self.direct_calls=Counter();self.fallback_calls=Counter()
        self.captured_direct=Counter();self.captured_fallback=Counter();self.lock=threading.RLock()

    def apply(self,binding,input,bias):
        if torch.is_grad_enabled():raise RuntimeError('packed replacement supports inference only')
        if not isinstance(input,torch.Tensor) or input.dtype!=torch.bfloat16 or input.device!=self.device:
            raise RuntimeError('packed linear requires BF16 inputs on its original device')
        if input.ndim<1 or input.shape[-1]!=binding.shape[1] or bias is not None:
            raise RuntimeError('packed linear requires bias-free inputs with the original K')
        m=input.numel()//binding.shape[1];key=(m,*binding.shape)
        self.calls[key]+=1
        capturing=self.backend.is_capturing()
        if input.ndim>=2 and input.is_contiguous() and self.backend.has_direct(key):
            x=input.view(-1,binding.shape[1])
            out=self.backend.direct(key,binding.inputs(x))
            if out.shape!=(m,binding.shape[0]) or out.dtype!=torch.bfloat16 or out.device!=self.device:
                raise RuntimeError('qualified direct kernel returned an invalid shape/dtype/device')
            self.direct_calls[key]+=1
            if capturing:self.captured_direct[key]+=1
        else:
            module=binding.module()
            def consume(weight):
                return binding.original_method.apply(DenseView(module,weight,binding.original_method),input,None)
            out=self.consume_dense(binding,consume)
            self.fallback_calls[key]+=1
            if capturing:self.captured_fallback[key]+=1
        return out.view(*input.shape[:-1],binding.shape[0])

    def consume_dense(self,binding,callback):
        # Lock prevents interleaved host submissions. The backend additionally
        # owns device stream/graph ordering: the callback's last weight read
        # must precede the next scratch overwrite, including graph replay.
        with self.lock:
            return self.backend.consume_dense(binding,self.scratch,callback)

    def status(self):
        return dict(modules=len(self.bindings),packed_bytes=sum(
            sum(getattr(b.module(),'_c12w_'+key).numel()*4 for key in ('words','header','payload','bias'))
            for b in self.bindings.values()),workspace_bytes=self.scratch.numel()*self.scratch.element_size(),
            all_dense_parameters_released=all(b.module().weight.numel()==0 for b in self.bindings.values()),
            calls={str(k):v for k,v in self.calls.items()},direct_calls={str(k):v for k,v in self.direct_calls.items()},
            fallback_calls={str(k):v for k,v in self.fallback_calls.items()},
            captured_direct={str(k):v for k,v in self.captured_direct.items()},
            captured_fallback={str(k):v for k,v in self.captured_fallback.items()})


def specs_for(model,archive):
    """Resolve DecoderModelForCausalLM.model.layers and its separate lm_head."""
    specs=[]
    for name,keys in archive.linear_groups().items():
        module=model.lm_head if name=='lm_head' else model.model.get_submodule(name)
        records=[archive.records[key] for key in keys];cols={r['matrix_shape'][1] for r in records}
        if len(cols)!=1:raise RuntimeError('archive components disagree about K')
        rows=tuple(r['matrix_shape'][0] for r in records)
        specs.append(Spec(name,module,tuple(keys),(sum(rows),cols.pop()),
            tuple(r['original_bits_sha256'] for r in records),rows))
    if len({id(s.module) for s in specs})!=len(specs):raise RuntimeError('two bindings refer to the same Linear module')
    return specs


def storage_key(tensor):
    if tensor.device.type=='meta':raise RuntimeError('replace only materialized model weights')
    return (str(tensor.device),tensor.untyped_storage().data_ptr())


def verify_specs(model,specs,max_elements=1<<20):
    """Validate all structures, aliases and original bits BEFORE any mutation."""
    targets={id(s.module) for s in specs};storages={storage_key(s.module.weight) for s in specs}
    for path,module in model.named_modules():
        owned=list(module.named_parameters(recurse=False,remove_duplicate=False))+list(module.named_buffers(recurse=False,remove_duplicate=False))
        for name,tensor in owned:
            allowed=id(module) in targets and name=='weight'
            if tensor.numel() and storage_key(tensor) in storages and not allowed:
                raise RuntimeError('dense weight aliases another live tensor: '+path+'.'+name)
    devices=set()
    for s in specs:
        w=s.module.weight
        if tuple(w.shape)!=s.shape or w.dtype!=torch.bfloat16 or not w.is_contiguous() or s.module.bias is not None:
            raise RuntimeError('unsupported loaded weight shape/dtype/layout/bias: '+s.name)
        if hasattr(s.module,'_c12w_words'):raise RuntimeError('packed binding is already installed: '+s.name)
        devices.add(w.device)
    if len(devices)!=1:raise RuntimeError('one packed runtime requires one model device')
    for s in specs:
        begin=0
        for rows,expected,key in zip(s.rows,s.hashes,s.keys):
            h=hashlib.sha256();chunk=max(1,max_elements//s.shape[1])
            for lo in range(begin,begin+rows,chunk):
                bits=s.module.weight[lo:min(lo+chunk,begin+rows)].detach().to('cpu').contiguous().view(torch.uint16).numpy()
                h.update(bits.tobytes())
            if h.hexdigest()!=expected:raise RuntimeError('actual loaded BF16 bits differ from archive: '+key)
            begin+=rows
        if begin!=s.shape[0]:raise RuntimeError('archive row boundaries do not span loaded matrix')
    return devices.pop()


def replace(model,archive,backend):
    """Replace verified weights; GPU invocation remains a separately gated step."""
    specs=specs_for(model,archive);device=verify_specs(model,specs)
    runtime=Runtime(backend,device,max(s.shape[0]*s.shape[1] for s in specs))
    for s in specs:
        packed=archive.matrix(s.keys)
        if packed.shape!=s.shape:raise RuntimeError('packed matrix shape differs from verified loaded weight')
        buffers=backend.upload(packed,device)
        if set(buffers)!={'words','header','payload','bias'}:raise RuntimeError('incomplete packed buffer set')
        binding=Binding(s.name,weakref.ref(s.module),s.shape,s.module.quant_method)
        for key,value in buffers.items():
            if value.dtype!=torch.uint32 or value.device!=device or not value.is_contiguous():
                raise RuntimeError('packed buffers must be contiguous exact uint32 on the model device')
            s.module.register_buffer('_c12w_'+key,value,persistent=False)
        s.module.weight=nn.Parameter(torch.empty(0,device=device,dtype=torch.bfloat16),requires_grad=False)
        s.module.quant_method=PackedMethod(runtime,binding)
        s.module._weights_removed=True
        runtime.bindings[s.name]=binding
    if not runtime.status()['all_dense_parameters_released']:raise RuntimeError('dense weights remain after replacement')
    return runtime
