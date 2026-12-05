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
# Vendored from ApertusBench origin/agent/codex-fusion@2109d09010:agents/task11/vendor/kbench/problems/gemm_c12w_newdecode_16c455eb26e6/pack_bounded.py
"""Bounded CPU preparation of the unchanged v3 stream, with per-chunk bit checks.

The mathematical format/codec are unchanged. Avoid whole-head temporary int64
histogram and fragment arrays; large inputs use16-row-aligned bounded chunks.
"""
import numpy as np


def choose_base(bits,max_elements=1<<20):
    hist=np.zeros(256,dtype=np.int64);flat=bits.reshape(-1)
    for lo in range(0,len(flat),max_elements):
        hist+=np.bincount((flat[lo:lo+max_elements]>>7)&255,minlength=256)
    return int(np.convolve(hist,np.ones(16,dtype=np.int64),mode='valid').argmax())


def pack(bits,codec,base=None,max_elements=1<<20):
    bits=np.ascontiguousarray(bits,dtype=np.uint16);n,k=bits.shape
    base=choose_base(bits,max_elements) if base is None else int(base)
    rows=max(16,max_elements//k//16*16);pn,pk=(n+15)//16*16,(k+31)//32*32
    words=np.empty((pn//16,pk//16,3,32),np.uint32)
    header=np.empty((pn//16,pk//32,4),np.uint32);bias=np.empty(pn,np.uint32)
    payload=[];offset=0;escapes=0
    for lo in range(0,n,rows):
        hi=min(n,lo+rows);part=codec.pack(bits[lo:hi],base)
        assert np.array_equal(codec.unpack(part),bits[lo:hi]),'bounded CPU pack must preserve every original bit'
        end=lo//16+len(part.words);words[lo//16:end]=part.words
        head=part.header.copy();head[...,1]+=offset;head[...,3]+=offset;header[lo//16:end]=head
        bias[lo:end*16]=part.bias;payload.append(part.payload);offset+=len(part.payload);escapes+=part.escape_weights
    return codec.Packed(words,header,np.concatenate(payload),bias,base,(n,k),escapes)
