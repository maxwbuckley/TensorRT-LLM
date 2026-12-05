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
# Vendored from ApertusBench origin/agent/codex-fusion@2109d09010:agents/task11/pipeline.py
"""Two bounded BF16 views, skipping direct projections in fallback lookahead.

Every forward starts cold and drains before the head. No decoded weight remains
valid across steps; graph replay executes every reconstruction again.
"""
from collections import Counter

class Pipeline:
    def __init__(self,backend,runtime,*,enabled=True,grid=680):
        import torch
        self.torch=torch;self.backend=backend;self.runtime=runtime;self.enabled=enabled;self.grid=grid
        self.body=[b for b in runtime.bindings.values() if b.name!='lm_head']
        self.body_index={b.name:j for j,b in enumerate(self.body)}
        self.slot_elements=max(b.shape[0]*b.shape[1] for b in self.body)
        assert 2*self.slot_elements<=runtime.scratch.numel()
        self.stream=torch.cuda.Stream(device=runtime.device)
        self.stream.wait_stream(torch.cuda.current_stream(runtime.device))
        self.ready=torch.cuda.Event();self.retired=torch.cuda.Event();self.pending=None;self.calls=Counter()
        self.current_m=None
    def unpack(self,binding,weight):
        self.backend.routes.unpack.unpack_into(binding.inputs(None),weight,self.grid)
    def drain(self):
        if self.pending is not None:
            self.torch.cuda.current_stream(self.runtime.device).wait_stream(self.stream)
            self.pending=None;self.calls['drains']+=1
    def consume(self,binding,scratch,callback):
        torch=self.torch;main=torch.cuda.current_stream(self.runtime.device)
        if not self.enabled or binding.name=='lm_head' or self.current_m is None:
            self.drain();weight=scratch[:binding.shape[0]*binding.shape[1]].view(binding.shape)
            self.unpack(binding,weight);self.calls['serial']+=1;return callback(weight)
        # Use actual physical body M and phase; never extrapolate direct routes.
        fallbacks=[b for b in self.body if self.backend.routes.row((self.current_m,*b.shape)) is None]
        rank=next(j for j,b in enumerate(fallbacks) if b.name==binding.name)
        def view(b,j):
            begin=(j%2)*self.slot_elements
            return scratch[begin:begin+b.shape[0]*b.shape[1]].view(b.shape)
        weight=view(binding,rank)
        if self.pending==binding.name:
            main.wait_event(self.ready);self.pending=None;self.calls['hits']+=1
        else:
            self.drain();self.unpack(binding,weight);self.calls['cold']+=1
        if rank+1<len(fallbacks):
            following=fallbacks[rank+1]
            self.retired.record(main);self.stream.wait_event(self.retired)
            with torch.cuda.stream(self.stream):
                self.unpack(following,view(following,rank+1));self.ready.record(self.stream)
            self.pending=following.name;self.calls['prefetch']+=1
        self.calls['consume']+=1
        return callback(weight)
    def status(self):
        return dict(enabled=self.enabled,grid=self.grid,calls=dict(self.calls),pending=self.pending,
                    body_slot_bytes=2*self.slot_elements,body_slots=2,extra_weight_scratch_bytes=0)
