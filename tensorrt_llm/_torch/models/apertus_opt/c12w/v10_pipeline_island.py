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
# Vendored from ApertusBench origin/agent/codex-fusion@2109d09010:agents/task11/pipeline_island.py
"""R12q's exact two-slot prefetch, with selective integer-decoder SM isolation.

Only eager M897/M1024 DOWN prefetch changes. All current GEMM/activation
callbacks, slot selection, readiness, cold fallback and nested retirement stay
the original CachedTwoAhead implementation. No cuBLAS hint is used.
"""
from collections import Counter
import hashlib
import json
from pathlib import Path

from .v10_pipeline_cached import CachedTwoAhead,_cached

from ..paths import PLANS_DIR
HERE=PLANS_DIR/'c12w'
SELECTED_M=(897,1024)


class IslandTwoAhead(CachedTwoAhead):
    def __init__(self,*args,**kwargs):
        super().__init__(*args,**kwargs)
        from .v10_routes import unpack_island
        Island,api,SOURCE=unpack_island().Island,unpack_island().api,unpack_island().SOURCE
        torch=self.torch
        cpu=json.loads((HERE/'unpack-island-cpu.json').read_text())
        assert cpu['source_sha256']==hashlib.sha256(SOURCE.encode()).hexdigest()
        props=torch.cuda.get_device_properties(self.runtime.device)
        needed=98304+cpu['compiled_island_resources']['1024']['shared']+cpu['compiled_wait_resources']['shared']
        assert props.shared_memory_per_multiprocessor>=needed
        assert props.max_threads_per_multi_processor>=1056
        bitmap=torch.zeros(1024,device=self.runtime.device,dtype=torch.int32)
        overflow=torch.zeros(1,device=self.runtime.device,dtype=torch.int32)
        api().get_census(bitmap,overflow,props.multi_processor_count*8)
        ids=bitmap.nonzero().flatten().tolist()
        assert not overflow.item() and len(ids)==props.multi_processor_count
        count=max(1,len(ids)*30//100)
        self.island_ids=[ids[i*len(ids)//count] for i in range(count)]
        self.island_mask=torch.zeros_like(bitmap)
        self.island_mask[self.island_ids]=1
        self.island_decoders={b.name:Island(self.island_mask,count,1024)
            for b in self.body if tuple(b.shape)==(4096,21504)}
        assert len(self.island_decoders)==32
        self.island_calls=Counter()
        self.island_resources=dict(actual_sms=len(ids),reserved_sms=count,
            selected_sm_ids=self.island_ids,threads=1024,
            shared_side_plus_wait=needed,
            mask_bytes=self.island_mask.numel()*self.island_mask.element_size(),
            state_bytes=sum(d.state.numel()*d.state.element_size() for d in self.island_decoders.values()),
            extra_bf16_projection_bytes=0)

    def island_for(self,binding):
        if self.current_m not in SELECTED_M:return None
        return self.island_decoders.get(binding.name)

    def status(self):
        # No tensor read, synchronization or new work in routine receipts.
        return dict(super().status(),island_resources=self.island_resources,
            island_calls={str(k):v for k,v in self.island_calls.items()},
            island_model_admission=False)

    def island_gpu_receipts(self):
        # Explicit diagnostic only after the complete model run has finished.
        rows=[]
        for name,decoder in self.island_decoders.items():
            state=decoder.state.cpu().tolist()
            rows.append(dict(binding=name,work_cursor=state[0],started=state[1],done=state[2],
                selected_sm_ids=[i for i,v in enumerate(state[3:]) if v]))
        return rows


BEFORE='''        self.retired.record(main);self.stream.wait_event(self.retired)
        with torch.cuda.stream(self.stream):
            self.unpack(target,view(target,index));self.readies[target.name].record(self.stream)
        self._pending_events[target.name]=index;self.calls[kind]+=1'''
AFTER='''        decoder=self.island_for(target)
        if decoder is not None:decoder.state.zero_()
        self.retired.record(main);self.stream.wait_event(self.retired)
        with torch.cuda.stream(self.stream):
            if decoder is None:self.unpack(target,view(target,index))
            else:decoder.unpack_into(target.inputs(None),view(target,index),self.grid,reset=False)
            self.readies[target.name].record(self.stream)
        self._pending_events[target.name]=index;self.calls[kind]+=1
        if decoder is not None:
            decoder.wait()
            self.island_calls[self.current_m,target.name]+=1'''
assert _cached.count(BEFORE)==1
source=_cached.replace(BEFORE,AFTER)
assert source.replace(AFTER,BEFORE)==_cached
namespace={}
exec(compile(source,__file__+'::consume','exec'),namespace)
IslandTwoAhead.consume=namespace['consume']
ORIGINAL_CONSUME_SHA256=hashlib.sha256(_cached.encode()).hexdigest()
