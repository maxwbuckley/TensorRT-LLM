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
# Vendored from ApertusBench origin/agent/codex-fusion@2109d09010:agents/task11/pipeline_two.py
"""Two-fallback lookahead with two existing BF16 slots and explicit retirement.

The second future weight overwrites the current slot only after its last GEMM
read retires. This can prepare a layer's up weight during the preceding down
GEMM, even when intervening projections use direct packed kernels.
"""
from .v10_pipeline import Pipeline

class TwoAhead(Pipeline):
    @property
    def pending(self):return sorted(self._pending_events) if self._pending_events else None
    @pending.setter
    def pending(self,value):
        assert value is None
        self._pending_events={}
    def __init__(self,*args,**kwargs):
        super().__init__(*args,**kwargs)
        self.readies={b.name:self.torch.cuda.Event() for b in self.body}
        self._identity=None;self._cursor=None
    def consume(self,binding,scratch,callback):
        torch=self.torch;main=torch.cuda.current_stream(self.runtime.device)
        if not self.enabled or binding.name=='lm_head' or self.current_m is None:
            self.drain();weight=scratch[:binding.shape[0]*binding.shape[1]].view(binding.shape)
            self.unpack(binding,weight);self.calls['serial']+=1;return callback(weight)
        fallbacks=[b for b in self.body if self.backend.routes.row((self.current_m,*b.shape)) is None]
        identity=(self.current_m,tuple(b.name for b in fallbacks))
        if self._identity!=identity:
            self.drain();self._identity=identity
        rank=next(j for j,b in enumerate(fallbacks) if b.name==binding.name)
        self._cursor=rank
        def view(b,index):
            begin=(index%2)*self.slot_elements
            return scratch[begin:begin+b.shape[0]*b.shape[1]].view(b.shape)
        weight=view(binding,rank)
        if binding.name in self._pending_events:
            main.wait_event(self.readies[binding.name]);del self._pending_events[binding.name];self.calls['hits']+=1
        else:
            self.drain();self.unpack(binding,weight);self.calls['cold']+=1
        def queue(index,kind):
            if index>=len(fallbacks):return
            target=fallbacks[index]
            if target.name in self._pending_events:return
            assert len(self._pending_events)<2
            # Before callback: retire old reads of the other slot. After
            # callback: also retire this slot's current GEMM weight reads.
            self.retired.record(main);self.stream.wait_event(self.retired)
            with torch.cuda.stream(self.stream):
                self.unpack(target,view(target,index));self.readies[target.name].record(self.stream)
            self._pending_events[target.name]=index;self.calls[kind]+=1
        queue(rank+1,'prefetch_next')
        result=callback(weight)
        # A fused MLP callback may recursively consume down. That nested call
        # owns subsequent slots and retirement; never overwrite its decisions.
        if self._cursor==rank:queue(rank+2,'prefetch_second')
        self.calls['consume']+=1
        return result
