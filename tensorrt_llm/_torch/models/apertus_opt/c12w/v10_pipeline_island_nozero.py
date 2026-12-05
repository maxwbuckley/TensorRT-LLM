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
# Vendored from ApertusBench origin/agent/codex-fusion@2109d09010:agents/task11/pipeline_island_nozero.py
"""Probe a 51-SM setup mask excluding the SM missing in the full-model trace."""
from .v10_pipeline_island import IslandTwoAhead


def choose(ids,count):
    assert ids==sorted(set(ids))
    eligible=[i for i in ids if i!=0]
    assert 0<count<=len(eligible)
    result=[eligible[i*len(eligible)//count] for i in range(count)]
    assert len(set(result))==count and 0 not in result
    return result


class NoZeroTwoAhead(IslandTwoAhead):
    def __init__(self,*args,**kwargs):
        super().__init__(*args,**kwargs)
        from .v10_routes import unpack_island
        api=unpack_island().api
        torch=self.torch
        bitmap=torch.zeros(1024,device=self.runtime.device,dtype=torch.int32)
        overflow=torch.zeros(1,device=self.runtime.device,dtype=torch.int32)
        api().get_census(bitmap,overflow,self.island_resources['actual_sms']*8)
        ids=bitmap.nonzero().flatten().tolist()
        assert not overflow.item() and len(ids)==self.island_resources['actual_sms']
        selected=choose(ids,self.island_resources['reserved_sms'])
        assert all(d.mask is self.island_mask for d in self.island_decoders.values())
        # All32 decoders already reference this same integer mask. No extra
        # persistent tensor, state, weight copy or per-call branch is introduced.
        self.island_mask.zero_()
        self.island_mask[selected]=1
        self.island_ids=selected
        self.island_resources.update(selected_sm_ids=selected,excluded_sm_ids=[0],
            mask_policy='51uniform actual-census IDs excluding observed missingSM0')
