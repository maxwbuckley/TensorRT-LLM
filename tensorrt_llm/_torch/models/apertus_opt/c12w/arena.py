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
# Vendored from ApertusBench origin/agent/codex-fusion@2109d09010:agents/task10/arena.py
"""One aligned allocation for exact packed arrays and the shared BF16 scratch.

Allocate before releasing any dense parameter, so packed arrays cannot keep
pieces of the old dense-weight segments active. Upload directly from CPU into
nonoverlapping views; no temporary device tensor or arithmetic conversion.
This allocation experiment does not change codec, kernels, or execution order.
"""
import operator
import torch

KEYS=('words','header','payload','bias')
ALIGNMENT=256


def align(n):return (n+ALIGNMENT-1)//ALIGNMENT*ALIGNMENT


class PackedArena:
    def __init__(self,packed_bytes,packed_arrays,workspace_elements,device):
        self.expected_bytes=operator.index(packed_bytes);self.expected_arrays=operator.index(packed_arrays)
        elements=operator.index(workspace_elements)
        if self.expected_bytes<0 or self.expected_arrays<=0 or elements<=0:
            raise ValueError('invalid packed arena size')
        self.device=torch.device(device);self.workspace_bytes=elements*2
        # Each uint32 view starts at a TMA-safe256-byte boundary. The bounded
        # tail includes padding for the workspace plus every uploaded array.
        self.capacity=align(self.workspace_bytes)+self.expected_bytes+self.expected_arrays*(ALIGNMENT-1)
        self.storage=torch.empty(self.capacity,device=self.device,dtype=torch.uint8)
        self.scratch=self.storage[:self.workspace_bytes].view(torch.bfloat16)
        self.cursor=align(self.workspace_bytes);self.uploaded_bytes=0;self.uploaded_arrays=0

    def upload(self,packed,device):
        if torch.device(device)!=self.device:raise RuntimeError('packed arena moved devices')
        arrays={key:torch.from_numpy(getattr(packed,key)) for key in KEYS}
        if any(a.dtype!=torch.uint32 or not a.is_contiguous() for a in arrays.values()):
            raise RuntimeError('packed arena requires contiguous exact CPU uint32 arrays')
        size=sum(a.numel()*4 for a in arrays.values())
        if (self.uploaded_arrays+len(arrays)>self.expected_arrays or
                self.uploaded_bytes+size>self.expected_bytes):
            raise RuntimeError('packed arena exceeds its manifest byte/array budget')
        buffers={}
        for key,array in arrays.items():
            start=align(self.cursor);end=start+array.numel()*4
            if end>self.capacity:raise RuntimeError('packed arena exhausted')
            view=self.storage[start:end].view(torch.uint32).view(array.shape)
            view.copy_(array,non_blocking=False)
            buffers[key]=view;self.cursor=end
        self.uploaded_bytes+=size;self.uploaded_arrays+=len(arrays)
        if self.uploaded_arrays==self.expected_arrays and self.uploaded_bytes!=self.expected_bytes:
            raise RuntimeError('packed arena manifest byte budget did not match uploaded arrays')
        return buffers

    def status(self):
        return dict(kind='single_arena',allocation_bytes=self.capacity,used_bytes=self.cursor,
            workspace_bytes=self.workspace_bytes,packed_bytes=self.uploaded_bytes,
            uploaded_arrays=self.uploaded_arrays,expected_arrays=self.expected_arrays,
            all_arrays_uploaded=self.uploaded_arrays==self.expected_arrays and self.uploaded_bytes==self.expected_bytes,
            padding_bytes=self.capacity-self.workspace_bytes-self.expected_bytes,
            one_storage_pointer=self.storage.untyped_storage().data_ptr())
