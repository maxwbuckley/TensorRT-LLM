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
# Vendored from ApertusBench origin/agent/codex-sweep@5d0fbbd564:agents/c12w/verify_mma_archive.py
"""Bounded-memory reread of every serialized v3 tensor, verify original SHA.

The packer already compared every original element with its in-memory decode.
This independent pass validates file concatenation, global payload offsets,
padding and actual serialized bytes, without requiring GPU work.
"""
import hashlib
import importlib.util
import json
from pathlib import Path
import sys
import time
import numpy as np

from ..paths import KERNELS_DIR
ROOT=KERNELS_DIR/'c12w'
CODEC=ROOT/'decode_c12w_mma/codec_mma.py'
spec=importlib.util.spec_from_file_location('c12w_serialized_mma',CODEC)
codec=importlib.util.module_from_spec(spec);sys.modules[spec.name]=codec;spec.loader.exec_module(codec)


def sha(path):
    h=hashlib.sha256()
    with path.open('rb') as f:
        while b:=f.read(8<<20):h.update(b)
    return h.hexdigest()


def run(root,out=None,tensors=None):
    manifest=json.loads((root/'manifest.json').read_text());assert manifest['format']==codec.FORMAT
    assert sha(CODEC)==manifest['codec_sha256']
    start=time.monotonic();records=[]
    def mmap(name,shape):
        return np.memmap(root/name,dtype=np.uint32,mode='r',shape=shape) if np.prod(shape) else np.empty(shape,dtype=np.uint32)
    for r in manifest['records']:
        if tensors is not None and r['tensor'] not in tensors:continue
        key=r['tensor'];n,k=r['matrix_shape'];pn,pk=r['padded_shape'];nb,kt=pn//16,pk//16
        for f,h in r['files_sha256'].items():assert sha(root/f)==h,f
        words=mmap(key+'.words.bin',(nb,kt,3,32));header=mmap(key+'.header.bin',(nb,kt//2,4))
        bias=mmap(key+'.bias.bin',(pn,));payload=mmap(key+'.payload.bin',(r['raw_escape_groups'],4))
        h=hashlib.sha256();chunk=max(1,(1<<20)//(16*pk));elements=0
        for lo in range(0,nb,chunk):
            hi=min(nb,lo+chunk);head=header[lo:hi].copy();begin=int(head[0,0,1])
            end=int(header[hi,0,1]) if hi<nb else len(payload)
            head[...,1]-=begin;head[...,3]-=begin
            nr=min(n-lo*16,(hi-lo)*16)
            p=codec.Packed(words[lo:hi],head,payload[begin:end],bias[lo*16:hi*16],r['exponent_base'],(nr,k),0)
            decoded=codec.unpack(p);h.update(decoded.tobytes());elements+=decoded.size
        assert elements==r['elements_checked'] and h.hexdigest()==r['original_bits_sha256'],key
        records.append(dict(tensor=key,elements=elements,decoded_sha256=h.hexdigest(),matches_original_sha=True))
        print(key,'serialized exact',elements,flush=True)
    result=dict(complete=True,format=codec.FORMAT,manifest_sha256=sha(root/'manifest.json'),codec_sha256=sha(CODEC),
        tensors=len(records),elements_verified=sum(r['elements'] for r in records),seconds=time.monotonic()-start,records=records)
    if out is not None:Path(out).write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps({k:v for k,v in result.items() if k!='records'},indent=2),flush=True)


if __name__=='__main__':
    import argparse
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('archive',type=Path);p.add_argument('--out',type=Path);a=p.parse_args();run(a.archive,a.out)
