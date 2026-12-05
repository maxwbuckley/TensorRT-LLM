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
# Vendored from ApertusBench origin/agent/codex-fusion@2109d09010:agents/task10/workspace_alias.py
"""Share transient V7 LT/execute workspaces across serialized projections.

Preserve each helper's byte extent, alignment, plans and arithmetic. DSK
partials/counters retain their separate buffers. Only one TP1 model may use
this overlay, with its serialized executor stream. Install before weight
packing so the freed blocks are available for the second weight copy.
"""
import functools
import gc

_state={}


def install(*,check=False):
    assert not _state
    import torch
    from tensorrt_llm._torch.pyexecutor.model_loader import ModelLoader
    original=ModelLoader.load
    records=[]
    @functools.wraps(original)
    def load(loader,*args,**kwargs):
        assert not records
        result=original(loader,*args,**kwargs)
        model=result[0]
        runtime=model.model._apertus_v7_runtime
        families={entry[3] for entry in runtime.entries.values() if entry[0] in ('lt','execute')}
        assert len(families)>1
        buffers=[runtime.scratch[f] for f in families]
        assert all(t.dtype==torch.uint8 and t.is_contiguous() for t in buffers)
        sizes={f:runtime.scratch[f].numel() for f in families}
        before_bytes=sum(sizes.values())
        references={}
        weights={tuple(module.weight.shape):module.weight for module in
                 (model.model.layers[0].self_attn.qkv_proj,model.model.layers[0].self_attn.o_proj,
                  model.model.layers[0].mlp.up_proj,model.model.layers[0].mlp.down_proj,model.lm_head)}
        from torch.utils._python_dispatch import _disable_current_modes
        with _disable_current_modes(),torch.inference_mode():
            if check:
                for key,entry in runtime.entries.items():
                    if entry[3] not in families: continue
                    m,n,k=key
                    for seed in (16493,31457):
                        gen=torch.Generator(device='cpu').manual_seed(seed+m+n+k)
                        x=torch.randn((m,k),generator=gen,dtype=torch.bfloat16).cuda()
                        y=runtime.run(x,weights[n,k],key)
                        references[key,seed]=y.cpu()
            shared=max(buffers,key=lambda t:t.numel())
            assert shared.data_ptr()%256==0
            for family in families:
                runtime.scratch[family]=shared[:sizes[family]]
            del buffers
            gc.collect();torch.cuda.empty_cache()
            checks=[]
            if check:
                for key,entry in runtime.entries.items():
                    if entry[3] not in families: continue
                    m,n,k=key
                    x=torch.empty((m,k),dtype=torch.bfloat16,device='cuda')
                    runtime.run(x,weights[n,k],key)
                    graph=torch.cuda.CUDAGraph()
                    with torch.cuda.graph(graph): y=runtime.run(x,weights[n,k],key)
                    for seed in (16493,31457):
                        gen=torch.Generator(device='cpu').manual_seed(seed+m+n+k)
                        x.copy_(torch.randn((m,k),generator=gen,dtype=torch.bfloat16))
                        graph.replay()
                        mismatches=int((y.cpu().view(torch.int16)!=references[key,seed].view(torch.int16)).sum())
                        checks.append(dict(key=list(key),seed=seed,elements=y.numel(),bit_mismatches=mismatches))
                    del graph,x,y
                assert checks and all(c['bit_mismatches']==0 for c in checks),checks
        record=dict(families=len(families),before_bytes=before_bytes,after_bytes=shared.numel(),
                    saved_bytes=before_bytes-shared.numel(),checks=checks,
                    scope='Transient LT/execute bytes only; DSK untouched; same plans/precision/extents. Inference kernels are serialized, no concurrent engines.')
        records.append(record)
        print('Task10 V7 workspace sharing:',record,flush=True)
        return result
    ModelLoader.load=load
    _state.update(load=load,records=records)


def status(): return dict(installed=bool(_state),records=_state.get('records',[]))
