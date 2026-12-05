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
# Vendored from ApertusBench origin/agent/codex-fusion@2109d09010:agents/task11/vendor/kbench/problems/gemm_c12w_newdecode_16c455eb26e6/archive.py
"""CPU loader for the proved v3 archive and exact fused-QKV composition.

No CUDA imports or initialization occur here. A consumer must verify actual
loaded BF16 tensors against original_bits_sha256 BEFORE replacing their GPU
storage. This module does not install a model route or retain BF16 GPU copies.
"""
from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
import numpy as np

FORMAT='apertus-c12w-v3-mma-registers'
EXPECTED_MANIFEST_SHA256='61ae1b839b25e4cda29bbee74370f480a5836de29783372ce56baf329310db1a'
EXPECTED_CODEC_SHA256='3f6155acaeaf265ebf96fa36636489ad8011323bc5e67d1d9dc05153f73d58b8'


def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        while data:=f.read(8<<20):h.update(data)
    return h.hexdigest()


@dataclass
class Matrix:
    words:np.ndarray
    header:np.ndarray
    payload:np.ndarray
    bias:np.ndarray
    shape:tuple
    keys:tuple
    original_hashes:tuple
    original_rows:tuple

    @property
    def nbytes(self):return sum(a.nbytes for a in (self.words,self.header,self.payload,self.bias))

    def verify_original_cpu(self,bits):
        bits=np.ascontiguousarray(bits,dtype=np.uint16)
        assert bits.shape==self.shape,('loaded matrix shape differs',bits.shape,self.shape)
        begin=0
        for key,rows,expected in zip(self.keys,self.original_rows,self.original_hashes):
            actual=hashlib.sha256(bits[begin:begin+rows].tobytes()).hexdigest()
            assert actual==expected,('loaded model BF16 bits differ from archive',key)
            begin+=rows
        assert begin==self.shape[0]


class Archive:
    def __init__(self,root,expected_manifest_sha256=EXPECTED_MANIFEST_SHA256):
        self.root=Path(root);path=self.root/'manifest.json'
        assert sha(path)==expected_manifest_sha256,'archive manifest changed since all-tensor proof'
        self.manifest=json.loads(path.read_text());m=self.manifest
        assert m['format']==FORMAT and m['codec_sha256']==EXPECTED_CODEC_SHA256
        assert m['complete'] and m['tensors']==449 and m['layers']==list(range(32))
        assert m['elements_checked']==7516463232 and m['cuda_initialized'] is False
        self.records={r['tensor']:r for r in m['records']};assert len(self.records)==449
        assert all(r['exact'] and r['original_bits_sha256']==r['decoded_bits_sha256'] for r in self.records.values())
        self.verified=set()

    def _map(self,r,suffix,shape):
        name=r['tensor']+'.'+suffix+'.bin';path=self.root/name
        expected=r['files_sha256'][name]
        if name not in self.verified:
            assert sha(path)==expected,('archive file changed',name)
            self.verified.add(name)
        assert path.stat().st_size==int(np.prod(shape))*4
        # Copy-on-write mapping lets downstream CPU tensors share safe writable
        # buffers without modifying the proved serialized files.
        return np.memmap(path,dtype=np.uint32,mode='c',shape=shape) if np.prod(shape) else np.empty(shape,np.uint32)

    def matrix(self,keys):
        keys=(keys,) if isinstance(keys,str) else tuple(keys);assert keys
        records=[self.records[key] for key in keys];cols={r['matrix_shape'][1] for r in records}
        assert len(cols)==1;parts=[]
        for r in records:
            n,k=r['matrix_shape'];pn,pk=r['padded_shape'];nb,kt=pn//16,pk//16
            assert len(r['original_shape'])==2 and r['original_shape']==[n,k]
            if len(keys)>1:assert pn==n and pk==k,'concatenation requires16-row/32-column aligned component weights'
            parts.append(Matrix(self._map(r,'words',(nb,kt,3,32)),self._map(r,'header',(nb,kt//2,4)),
                self._map(r,'payload',(r['raw_escape_groups'],4)),self._map(r,'bias',(pn,)),
                (n,k),(r['tensor'],),(r['original_bits_sha256'],),(n,)))
        if len(parts)==1:return parts[0]
        headers=[];offset=0
        for p in parts:
            h=p.header.copy();h[...,1]+=offset;h[...,3]+=offset;headers.append(h);offset+=len(p.payload)
        result=Matrix(np.concatenate([p.words for p in parts]),np.concatenate(headers),
            np.concatenate([p.payload for p in parts]),np.concatenate([p.bias for p in parts]),
            (sum(p.shape[0] for p in parts),parts[0].shape[1]),keys,
            tuple(p.original_hashes[0] for p in parts),tuple(p.shape[0] for p in parts))
        assert result.nbytes==sum(p.nbytes for p in parts)
        return result

    def linear_groups(self):
        groups={}
        for layer in range(32):
            prefix=f'model.language_model.layers.{layer}.'
            groups[f'layers.{layer}.self_attn.qkv_proj']=tuple(prefix+'self_attn.'+p+'_proj.weight' for p in ('q','k','v'))
            for module,key in [('self_attn.o_proj','self_attn.o_proj'),('mlp.up_proj','mlp.up_proj'),('mlp.down_proj','mlp.down_proj')]:
                groups[f'layers.{layer}.{module}']=(prefix+key+'.weight',)
        groups['lm_head']=('lm_head.weight',)
        assert len(groups)==129 and sum(map(len,groups.values()))==193
        assert all(key in self.records for keys in groups.values() for key in keys)
        return groups

    def storage_plan(self):
        groups=self.linear_groups();keys=[key for names in groups.values() for key in names]
        original=sum(self.records[key]['original_bytes'] for key in keys)
        packed=sum(self.records[key]['packed_bytes'] for key in keys)
        workspace=max(self.records[key]['original_bytes'] for key in keys)
        # Conservative fallback includes a whole BF16 head. Prefill-only layer
        # scratch may be smaller once every decode key has a qualified route.
        kv_bytes_per_token=32*2*8*128*2
        return dict(measured_gpu_memory=False,model_modules=len(groups),original_tensors=len(keys),
            bf16_projection_bytes=original,packed_projection_bytes=packed,
            compression_saving_bytes=original-packed,conservative_shared_fallback_bytes=workspace,
            replace_bf16_planned=True,keep_both_accepted=False,
            replacement_net_saving_before_other_workspaces=original-packed-workspace,
            hypothetical_keep_both_kv_token_loss=packed//kv_bytes_per_token,
            hypothetical_replacement_kv_token_gain=(original-packed-workspace)//kv_bytes_per_token,
            kv_bytes_per_token=kv_bytes_per_token,
            ideal_streaming_floor_ms=packed/1.70e9,minimum_95pct_streaming_ms=packed/(.95*1.70e9),
            caveat='Static serialized byte accounting; actual driver memory/KV blocks and all workspaces must be measured before model acceptance.')
