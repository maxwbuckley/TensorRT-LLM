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
# Vendored from ApertusBench origin/agent/codex-fusion@2109d09010:agents/task11/pipeline_cached.py
"""Memoize immutable body fallback plans; preserve every GPU enqueue verbatim."""
import hashlib
import inspect
import textwrap
from .v10_pipeline_two import TwoAhead

class CachedTwoAhead(TwoAhead):
    def __init__(self,*args,**kwargs):
        super().__init__(*args,**kwargs)
        self._plans={};self.plan_hits=0;self.plan_misses=0
    def plan(self):
        key=(self.current_m,self.backend.routes.phase(self.current_m))
        result=self._plans.get(key)
        if result is None:
            fallbacks=[b for b in self.body if self.backend.routes.row((self.current_m,*b.shape)) is None]
            result=(fallbacks,{b.name:j for j,b in enumerate(fallbacks)},(self.current_m,tuple(b.name for b in fallbacks)))
            self._plans[key]=result;self.plan_misses+=1
        else:self.plan_hits+=1
        return result
    def status(self):
        return dict(super().status(),host_plan_cache=dict(plans=len(self._plans),hits=self.plan_hits,misses=self.plan_misses))

# Only the pure host plan construction and rank search are replaced. All CUDA
# unpack calls, stream/event records/waits, slot views and nested callback
# retirement logic are byte-for-byte the original function body.
_original=textwrap.dedent(inspect.getsource(TwoAhead.consume))
_before="""    fallbacks=[b for b in self.body if self.backend.routes.row((self.current_m,*b.shape)) is None]
    identity=(self.current_m,tuple(b.name for b in fallbacks))"""
_rank="    rank=next(j for j,b in enumerate(fallbacks) if b.name==binding.name)"
assert _original.count(_before)==_original.count(_rank)==1
_cached=_original.replace(_before,"    fallbacks,ranks,identity=self.plan()").replace(_rank,"    rank=ranks[binding.name]")
_namespace={};exec(compile(_cached,__file__+'::consume','exec'),_namespace)
CachedTwoAhead.consume=_namespace['consume']
TRANSFORM_SHA256=hashlib.sha256(_original.encode()).hexdigest()
