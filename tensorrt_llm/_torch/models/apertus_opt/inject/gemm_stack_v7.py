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
# Vendored from ApertusBench 3a56c9438365:apertus_bench/inject/gemm_stack_v7.py
"""Task8 source-pinned per-key decode overlay on qualified V6.

BF16 operands/output; FP32 accumulators/partials. Scope and fallback belong to
one Apertus model. Each runtime owns scratch, shared only by its serial executor.
"""
from collections import Counter
import functools
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import torch
from . import gemm_stack_v6 as v6, gemm_stack_v5 as v5, gemm_table, patch_is_active
from ._v8_common import PLANS, PROBLEMS, kernel_loader, lt_version_mismatch
DIRECTORY=PROBLEMS/'gemm_stack_v7'
PLAN=PLANS/'v7/operator-decision.json'
ENTRY_SHA=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
_state={};_models=[];_hits=Counter();_fallbacks=Counter()

def load_plan():
    if not PLAN.exists():raise RuntimeError('V7 actual-caller decision pending; fixed-FP32 screen is not a release plan')
    p=json.loads(PLAN.read_text())
    if not p.get('operator_complete') or not p.get('pass'):raise RuntimeError('V7 operator decision pending')
    for file,pin in p['source_sha256'].items():
        if hashlib.sha256((DIRECTORY/file).read_bytes()).hexdigest()!=pin:raise RuntimeError('V7 source changed: '+file)
    if hashlib.sha256((DIRECTORY/'manifest.json').read_bytes()).hexdigest()!=p['manifest_sha256']:raise RuntimeError('V7 manifest changed')
    v6.load_plan()
    return p

def load_source(sid, *, prebuild=False):
    m=json.loads((DIRECTORY/'manifest.json').read_text());file=DIRECTORY/m['sources'][sid]['entry']
    spec=importlib.util.spec_from_file_location('v7_'+sid,file);mod=importlib.util.module_from_spec(spec)
    with kernel_loader(prebuild):spec.loader.exec_module(mod)
    return mod

def leaf(mod,key):
    if hasattr(mod,'_helper'):return leaf(mod._helper,key)
    if hasattr(mod,'_ROUTES'):
        route=mod._ROUTES.get(key)
        if route is None:raise RuntimeError('V7 selected absent route '+str(key))
        return leaf(mod._modules[route],key)
    return mod

def prebuild():
    v6.prebuild()
    m=json.loads((DIRECTORY/'manifest.json').read_text())
    routes={tuple(r['key']):r['choice'] for r in load_plan()['rows'] if r['choice']!='v6'}
    scatter=os.environ.get('APERTUS_V7_SCATTER','')=='1'
    seen=set()
    for sid,record in m['sources'].items():
        if sid not in routes.values():continue
        mod=load_source(sid,prebuild=True)
        for k in record['keys']:
            h=leaf(mod,tuple(k))
            if scatter and hasattr(h,'CUDA_SRC') and hasattr(h,'_plans') and h.__file__ not in seen:
                from ._v8_scatter import load as load_scatter
                load_scatter(h,cached=False);seen.add(h.__file__)

class Runtime:
    def __init__(self,routes,*,scatter=False):
        if torch.cuda.get_device_capability()!=(12,0):raise RuntimeError('V7 requires SM120')
        self.device=torch.cuda.current_device();self.entries={};self.scratch={};self.modules={};self.skipped={}
        for key,sid in routes.items():
            if sid not in self.modules:self.modules[sid]=load_source(sid)
            h=leaf(self.modules[sid],key)
            if hasattr(h,'WORKSPACE') and hasattr(h._ext,'configure_algo'):
                if h._ext.lt_version()!=h._EXPECTED_LT_VERSION:
                    # The frozen algo is only valid for the cuBLASLt build it was tuned on.
                    lt_version_mismatch('gemm_stack_v7',h._ext.lt_version(),h._EXPECTED_LT_VERSION,[key]);self.skipped[key]='lt_version';continue
                cfg=self.modules[sid]._LT_TACTICS[key]
                plan=tuple(h._ext.configure_algo(*key,cfg))
                if not plan:raise RuntimeError('V7 frozen Lt tactic rejected: '+str(key))
                family=(hashlib.sha256(Path(h.__file__).read_bytes()).hexdigest(),'lt')
                if family not in self.scratch:self.scratch[family]=torch.empty(h.WORKSPACE,dtype=torch.uint8,device='cuda')
                self.entries[key]=('lt',h,plan,family)
            elif hasattr(h,'_plans') and key in h._plans:
                plan=tuple(h._plans[key]);kind='execute'
                if scatter and hasattr(h,'CUDA_SRC'):
                    from ._v8_scatter import load as load_scatter
                    h._ext=load_scatter(h,cached=True)
                family=(hashlib.sha256(Path(h.__file__).read_bytes()).hexdigest(),kind)
                if family not in self.scratch:self.scratch[family]=torch.empty(getattr(h,'_WORKSPACE_BYTES',64*1024**2)*2,dtype=torch.uint8,device='cuda')
                self.entries[key]=(kind,h,plan,family)
            elif hasattr(h,'ROUTES') and key in h.ROUTES:
                cfg,split=h.ROUTES[key];split+=int(scatter);ext=h._exts[cfg]
                # Independent per-key FP32 scratch/counters; never a BF16 partial.
                family=(sid,key)
                self.scratch[family]=(torch.empty(int(ext.dsk_workspace_floats(key[0],key[1],split)),dtype=torch.float32,device='cuda'),torch.zeros(max(1024,int(ext.dsk_tiles(key[1]))),dtype=torch.int32,device='cuda'))
                self.entries[key]=('dsk',h,(cfg,split),family)
            else:raise RuntimeError('Unsupported selected helper ABI: '+str(key))
    def run(self,x,w,key):
        kind,h,plan,family=self.entries[key]
        y=torch.empty((key[0],key[1]),dtype=x.dtype,device=x.device)
        if kind=='lt':h._ext.execute(x,w,y,self.scratch[family],list(plan))
        elif kind=='execute':h._ext.execute(x,w,y,self.scratch[family],*plan)
        else:h._exts[plan[0]].dsk(x,w,y,*self.scratch[family],plan[1])
        return y

def select(routes,key,*,capturing,decode_m):
    return routes.get(key) if capturing and decode_m==key[0] else None

def install():
    if _state:return
    if any(k.startswith('APERTUS_V7_') and k!='APERTUS_V7_SCATTER' for k in os.environ):raise RuntimeError('V7 forbids route overrides')
    scatter=os.environ.get('APERTUS_V7_SCATTER','')
    if scatter not in ('','1'):raise RuntimeError('Invalid V7 scatter setting')
    if scatter and os.environ.get('APERTUS_V6_SCATTER')!='1':raise RuntimeError('V7 scatter must include inherited V6 scatter')
    plan=load_plan();routes={tuple(r['key']):r['choice'] for r in plan['rows'] if r['choice']!='v6'}
    from tensorrt_llm._torch.models.modeling_apertus import ApertusModel,ApertusForCausalLM
    from tensorrt_llm._torch.models.modeling_utils import DecoderModelForCausalLM
    from tensorrt_llm._torch.modules.linear import UnquantizedLinearMethod
    v6.install()
    original_init=ApertusModel.__init__;original_head=DecoderModelForCausalLM.__init__;original_apply=UnquantizedLinearMethod.apply
    @functools.wraps(original_init)
    def init(model,model_config):
        original_init(model,model_config)
        mapping=model_config.mapping
        if mapping.tp_size!=1 or mapping.pp_size!=1 or getattr(mapping,'cp_size',1)!=1 or mapping.enable_attention_dp:return
        from torch.utils._python_dispatch import _disable_current_modes
        with _disable_current_modes():runtime=Runtime(routes,scatter=bool(scatter))
        model._apertus_v7_runtime=runtime
        for layer in model.layers:
            for op,linear in (('qkv',layer.self_attn.qkv_proj),('o',layer.self_attn.o_proj),('up',layer.mlp.up_proj),('down',layer.mlp.down_proj)):
                linear._apertus_v7=(runtime,op)
        _models.append(dict(layers=len(model.layers),device=runtime.device,skipped_routes={str(k):v for k,v in runtime.skipped.items()}))
    @functools.wraps(original_head)
    def head_init(model,*args,**kwargs):
        original_head(model,*args,**kwargs)
        if not isinstance(model,ApertusForCausalLM) or model.has_custom_lm_head:return
        core=model.model;runtime=getattr(core,'_apertus_v7_runtime',None)
        if runtime is not None and not model.lm_head.has_any_quant:model.lm_head._apertus_v7=(runtime,'head')
    @functools.wraps(original_apply)
    def apply(method,module,input,bias):
        binding=getattr(module,'_apertus_v7',None)
        if binding is not None:
            runtime,op=binding;w=module.weight
            eligible=(isinstance(input,torch.Tensor) and input.ndim>=2 and input.is_cuda and w.is_cuda and input.dtype==w.dtype==torch.bfloat16 and input.device==w.device and input.device.index==runtime.device and w.ndim==2 and input.is_contiguous() and w.is_contiguous() and bias is None and not module.use_custom_cublas_mm and not module.has_any_quant and input.shape[-1]==w.shape[1] and input.data_ptr()%16==w.data_ptr()%16==0)
            if eligible:
                x=input.view(-1,input.shape[-1]);key=(x.shape[0],w.shape[0],x.shape[1])
                sid=select(routes,key,capturing=torch.cuda.is_current_stream_capturing(),decode_m=v5._decode_m.get())
                if sid and key in runtime.entries:
                    _hits[f'{op}:M{key[0]}:{sid}']+=1
                    return runtime.run(x,w,key).view(*input.shape[:-1],w.shape[0])
            _fallbacks[op]+=1
        return original_apply(method,module,input,bias)
    ApertusModel.__init__=init;DecoderModelForCausalLM.__init__=head_init;UnquantizedLinearMethod.apply=apply
    _state.update(init=init,head_init=head_init,apply=apply,routes=routes,plan_sha256=hashlib.sha256(PLAN.read_bytes()).hexdigest(),scatter=bool(scatter))

def status():
    base=v6.status();calls=Counter(base.get('calls_eager_or_capture',{}));calls.update(_hits)
    captures=Counter(base.get('capture_calls',{}));captures.update(_hits)
    return {**base,'entry_sha':ENTRY_SHA,'base_entry_sha':v6.ENTRY_SHA,'plan_sha256':_state.get('plan_sha256'),'models_v7':list(_models),'v7_calls':dict(_hits),'v7_fallbacks':dict(_fallbacks),'calls_eager_or_capture':dict(calls),'capture_calls':dict(captures),'v7_scatter_control':_state.get('scatter',False),'selected_v7':[[*k,v] for k,v in sorted(_state.get('routes',{}).items())]}

def assert_ready(*,require_hits=False):
    from tensorrt_llm._torch.models.modeling_apertus import ApertusModel
    from tensorrt_llm._torch.modules.linear import UnquantizedLinearMethod
    if not _models or not patch_is_active(ApertusModel.__init__,_state.get('init')) or not patch_is_active(UnquantizedLinearMethod.apply,_state.get('apply')):raise RuntimeError('V7 dispatch missing/replaced')
    v6.assert_ready(require_hits=False)
    if require_hits and not _hits:raise RuntimeError('V7 never captured a selected route')
