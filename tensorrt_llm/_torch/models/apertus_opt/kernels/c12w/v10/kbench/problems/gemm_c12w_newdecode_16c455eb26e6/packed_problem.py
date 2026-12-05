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
# Vendored from ApertusBench origin/agent/codex-fusion@2109d09010:agents/task11/vendor/kbench/problems/gemm_c12w_newdecode_16c455eb26e6/packed_problem.py
"""Shared-v3 lossless c12w M24..128; strict original F.linear output bits.

Weights are packed on CPU from the ORIGINAL checkpoint/random bf16 bits.
The full CPU pack/unpack is checked before transfer. Output must equal
F.linear(x,original_w) bit for bit under the explicitly pinned native fp32
accumulation policy. Summation-order noise is NOT exempted in this problem.
Native is an uncompressed control; decode_linear is an exact but deliberately
unfused validation control. Compressed bytes include row CSR and escapes.
"""
import importlib.util
import json
from pathlib import Path
import sys
import numpy as np
import torch
import torch.nn.functional as F
from safetensors import safe_open

HERE=Path(__file__).parent
spec=importlib.util.spec_from_file_location('c12w_problem_codec_'+str(abs(hash(str(HERE)))),HERE/'codec_mma.py')
codec=importlib.util.module_from_spec(spec);sys.modules[spec.name]=codec;spec.loader.exec_module(codec)
spec=importlib.util.spec_from_file_location('c12w_bounded_'+str(abs(hash(str(HERE)))),HERE/'pack_bounded.py')
bounded=importlib.util.module_from_spec(spec);spec.loader.exec_module(bounded)
import os
MODEL=Path(os.environ.get('TRTLLM_APERTUS_C12W_MODEL',os.path.expanduser('~/models/swiss-ai/Apertus-v1.5-8B')))
BASELINE='native.py'
INCUMBENT='native.py'
COLD_SINGLE_CALL=True
MIN_REPLAY_US=0.
_STREAM_BYTES={}
PROJECTIONS={'qkv':(6144,4096),'o':(4096,4096),'up':(21504,4096),
             'down':(4096,21504),'head':(131072,4096)}
SHAPES=[dict(name=f'{op} m{m}',op=op,m=m,n=n,k=k,load=f'm{m}',weight=1/32 if op=='head' else 1.)
        for m in range(24,129,8) for op,(n,k) in PROJECTIONS.items()]
TESTS=[dict(name=f'{kind} m{m}',m=m,n=37,k=k,kind=kind)
       for m in (1,2,4,8,16) for kind,k in (('random',257),('zero',128),('cancel',512),('escape',256))]
TESTS += [dict(name=f'mid {kind} m{m}',m=m,n=37,k=k,kind=kind)
          for m in (24,31,64,95,128) for kind,k in (('random',257),('zero',128),('cancel',512),('escape',256))]


def setup():
    # Scope the existing cold single-call shim to this problem. The worker
    # harness itself is unchanged (small matrices fit L2 after first replay).
    import functools
    try:import kbench.runner as runner
    except ModuleNotFoundError as error:
        if error.name not in ('kbench','kbench.runner'):raise
        runner=None  # Cubin runtime ships the exact timer and honors the flags.
    if runner is not None and not getattr(runner._time_shape,'_c12w_cold_policy',False):
        original=runner._time_shape
        @functools.wraps(original)
        def time_shape(P,*args,**kwargs):
            previous=runner.MIN_REPLAY_US
            if getattr(P,'COLD_SINGLE_CALL',False):runner.MIN_REPLAY_US=0.
            try:return original(P,*args,**kwargs)
            finally:runner.MIN_REPLAY_US=previous
        time_shape._c12w_cold_policy=True;runner._time_shape=time_shape
    index=json.loads((MODEL/'model.safetensors.index.json').read_text())['weight_map']
    def read(key):
        with safe_open(MODEL/index[key],framework='pt',device='cpu') as f:return f.get_tensor(key).contiguous()
    prefix='model.language_model.layers.0.'
    weights={op:read(prefix+name+'.weight') for op,name in
             [('o','self_attn.o_proj'),('up','mlp.up_proj'),('down','mlp.down_proj')]}
    weights['qkv']=torch.cat([read(prefix+'self_attn.'+p+'_proj.weight') for p in ('q','k','v')])
    weights['head']=read('lm_head.weight')
    spec=importlib.util.spec_from_file_location('gemm_c12w_shared_archive',HERE/'archive.py')
    archive_module=importlib.util.module_from_spec(spec);sys.modules[spec.name]=archive_module;spec.loader.exec_module(archive_module)
    archive=archive_module.Archive(os.environ['TRTLLM_APERTUS_C12W_ARCHIVE'])
    names={op:(prefix+name+'.weight',) for op,name in [('o','self_attn.o_proj'),('up','mlp.up_proj'),('down','mlp.down_proj')]}
    names['qkv']=tuple(prefix+'self_attn.'+part+'_proj.weight' for part in ('q','k','v'))
    names['head']=('lm_head.weight',);packed={}
    for op,keys in names.items():
        matrix=archive.matrix(keys);matrix.verify_original_cpu(weights[op].view(torch.uint16).numpy())
        packed[op]=codec.Packed(matrix.words,matrix.header,matrix.payload,matrix.bias,0,matrix.shape,
            sum(archive.records[key]['escapes'] for key in keys))
    return dict(weights=weights,packed=packed,bases={},gpu={},problem_dir=str(HERE))


def make_inputs(shape,seed,state):
    m,n,k=(shape[v] for v in ('m','n','k'));g=torch.Generator().manual_seed(seed)
    x=torch.randn((m,k),generator=g).to(torch.bfloat16)
    op=shape.get('op')
    w=state['weights'][op] if op else (torch.randn((n,k),generator=g)*.02).to(torch.bfloat16)
    if shape.get('kind')=='zero':x.zero_()
    elif shape.get('kind')=='cancel':
        x[:,1::2]=x[:,::2];w[:,1::2]=-w[:,::2]
    elif shape.get('kind')=='escape':
        # Normal finite values over an exponent span far wider than 16,
        # signed zeros and both subnormal signs; no additive correction.
        bits=w.view(torch.uint16).numpy();bits.flat[::17]=np.uint16(0x0001)
        bits.flat[1::17]=np.uint16(0x8000);bits.flat[2::17]=np.uint16(0x4180)
    if op in state['packed']:p=state['packed'][op]
    else:
        bits=w.view(torch.uint16).numpy()
        if shape['name'] not in state['bases']:
            state['bases'][shape['name']]=bounded.choose_base(bits)
        base=state['bases'][shape['name']]
        # Bounded preparation checks EVERY original bit per chunk. The output
        # stream is byte-identical to the immutable codec's whole-matrix pack.
        p=bounded.pack(bits,codec,base)
        if op:state['packed'][op]=p
    if op:_STREAM_BYTES[(n,k)]=p.nbytes
    payload=p.payload
    if not op:
        # Every lane may be an escape. Reserve the complete raw-fragment
        # capacity for small changing-input correctness cases; header offsets
        # and masks still describe the true count. Scored streams stay compact.
        capacity=((n+15)//16)*((k+31)//32*2)*32
        payload=np.zeros((capacity,4),dtype=np.uint32);payload[:len(p.payload)]=p.payload
    if op and op in state['gpu']:
        return dict(x=x.to('cuda'),**state['gpu'][op])
    payload=dict(w=w.to('cuda'),words=torch.from_numpy(p.words).to('cuda'),
        header=torch.from_numpy(p.header).to('cuda'),payload=torch.from_numpy(payload).to('cuda'),
        bias=torch.from_numpy(p.bias).to('cuda'),
        base=p.base,n=n,k=k,stream_bytes=p.nbytes)
    # Checkpoint weights are invariant across M and refresh seeds. Share their
    # device storage across graphs; cold L2 is still enforced before each timed
    # replay. Synthetic correctness inputs retain independent fresh tensors.
    if op:state['gpu'][op]=payload
    return dict(x=x.to('cuda'),**payload)


def reference(inputs,state):
    previous=(torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction,
              torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction_split_k)
    tf32=torch.backends.cuda.matmul.allow_tf32
    try:
        torch.backends.cuda.matmul.allow_tf32=False
        torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction=(False,True)
        return F.linear(inputs['x'],inputs['w'])
    finally:
        torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction=previous
        torch.backends.cuda.matmul.allow_tf32=tf32


def check(out,ref,inputs,state):
    if out.shape!=ref.shape or out.dtype!=torch.bfloat16:return False,'shape/dtype mismatch'
    bad=out.view(torch.uint16)!=ref.view(torch.uint16)
    count=int(bad.sum())
    if count:
        i=int(bad.flatten().nonzero()[0]);return False,f'{count}/{out.numel()} native F.linear bit mismatches; first={i}'
    return True,'bit-exact vs original bf16 F.linear'


def cost(shape):
    m,n,k=(shape[v] for v in ('m','n','k'))
    # Report compressed traffic, including actual escape CSR after make_inputs.
    # Native reads the original16-bit weights: its true DRAM bytes differ and
    # must be reported separately when comparing hardware bandwidth.
    weight_bytes=_STREAM_BYTES.get((n,k),((n+15)//16)*((k+31)//32*2)*392+4*((n+15)//16*16))
    return dict(flops=2*m*n*k,bytes=weight_bytes+2*m*k+2*m*n)
