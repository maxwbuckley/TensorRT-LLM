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
# Vendored from ApertusBench origin/agent/codex-sweep@5d0fbbd564:agents/c12w/pack_model.py
"""CPU-only all-layer c12w packing, raw-bit verification, streaming manifest.

Outputs are outside git under tmp. Resumable tensor receipts pin original
and packed contents, codec source, model index and every checked element.
"""
import argparse
import hashlib
import importlib.util
import json
from pathlib import Path
import time
import numpy as np
import torch
from safetensors import safe_open

from ..paths import KERNELS_DIR
ROOT = KERNELS_DIR/'c12w'
CODEC = ROOT/'decode_c12w_mma/codec.py'
spec = importlib.util.spec_from_file_location('codec', CODEC)
import sys
codec = importlib.util.module_from_spec(spec); sys.modules[spec.name]=codec; spec.loader.exec_module(codec)
MODEL = Path('~/models/swiss-ai/Apertus-v1.5-8B').expanduser()  # c12w_pack --model overrides


def sha(path):
    h=hashlib.sha256()
    with path.open('rb') as f:
        while b:=f.read(8<<20): h.update(b)
    return h.hexdigest()


def prove_codec():
    # Every bf16 encoding including signed zero, subnormals, infinities, NaNs;
    # several windows, all-escape rows, odd tails and mixed exponent ranges.
    allbits=np.arange(65536,dtype=np.uint16).reshape(256,256)
    for base in (0,1,112,120,127,240):
        assert np.array_equal(allbits,codec.unpack(codec.pack(allbits,base)))
        if codec.FORMAT in ('apertus-c12w-v2-rowbias-csr','apertus-c12w-v3-mma-registers'):
            assert np.array_equal(allbits,codec.unpack(codec.pack(allbits,base,adaptive=False)))
    rng=np.random.default_rng(61871)
    for shape in ((3,1),(17,257),(1,21504),(19,4096)):
        bits=rng.integers(0,65536,shape,dtype=np.uint16)
        assert np.array_equal(bits,codec.unpack(codec.pack(bits)))
    assert not torch.cuda.is_initialized()


def run(out):
    prove_codec();out.mkdir(parents=True,exist_ok=True)
    index=MODEL/'model.safetensors.index.json'
    weight_map=json.loads(index.read_text())['weight_map']
    keys=sorted(k for k in weight_map if k.startswith('model.language_model.layers.') or k=='lm_head.weight')
    layers={int(k.split('.layers.')[1].split('.')[0]) for k in keys if '.layers.' in k}
    assert layers==set(range(32)) and 'lm_head.weight' in keys
    pins=dict(format=codec.FORMAT,codec_sha256=sha(CODEC),index_sha256=sha(index))
    mma_layout=codec.FORMAT=='apertus-c12w-v3-mma-registers'
    row_bases=codec.FORMAT in ('apertus-c12w-v2-rowbias-csr','apertus-c12w-v3-mma-registers')
    if row_bases:pins['parent_codec_sha256']=sha(CODEC.with_name('codec.py'))
    if mma_layout:pins['row_codec_sha256']=sha(CODEC.with_name('codec_rows.py'))
    records=[];start=time.monotonic()
    for key in keys:
        receipt=out/(key+'.json')
        if receipt.exists():
            record=json.loads(receipt.read_text());assert all(record[p]==v for p,v in pins.items())
            for name,digest in record['files_sha256'].items(): assert sha(out/name)==digest
            records.append(record);continue
        with safe_open(MODEL/weight_map[key],framework='pt',device='cpu') as f:
            tensor=f.get_tensor(key)
        assert tensor.dtype==torch.bfloat16,(key,tensor.dtype)
        original_shape=list(tensor.shape)
        bits=tensor.contiguous().view(torch.uint16).numpy()
        bits=bits.reshape(-1,bits.shape[-1] if bits.ndim else 1)
        # Two passes, bounded temporary allocations even for the 1 GiB head.
        hist=np.zeros(256,dtype=np.int64)
        chunk=max(1,(1<<20)//bits.shape[1])
        if mma_layout:chunk=max(16,chunk//16*16)
        for row in range(0,len(bits),chunk):
            hist+=np.bincount(((bits[row:row+chunk].reshape(-1)>>7)&255),minlength=256)
        base=int(np.convolve(hist,np.ones(16,dtype=np.int64),'valid').argmax())
        kinds=('words','header','payload') if mma_layout else ('words','rowptr','escapes')
        files={kind:out/(key+'.'+kind+'.bin') for kind in kinds}
        if row_bases:files['bias']=out/(key+'.bias.bin')
        h_in=hashlib.sha256();h_out=hashlib.sha256();escapes=0;total=0;groups=0
        from contextlib import ExitStack
        with ExitStack() as stack:
            fw=stack.enter_context(files['words'].open('wb'))
            fe=stack.enter_context(files['payload' if mma_layout else 'escapes'].open('wb'))
            fp=stack.enter_context(files['header' if mma_layout else 'rowptr'].open('wb'))
            fb=stack.enter_context(files['bias'].open('wb')) if row_bases else None
            if not mma_layout:np.array([0],dtype=np.uint32).tofile(fp)
            for row in range(0,len(bits),chunk):
                raw=bits[row:row+chunk];p=codec.pack(raw,base);decoded=codec.unpack(p)
                assert np.array_equal(raw,decoded),(key,row)
                h_in.update(raw.tobytes());h_out.update(decoded.tobytes())
                p.words.tofile(fw)
                if mma_layout:
                    p.payload.tofile(fe);header=p.header.copy();header[...,1]+=groups;header[...,3]+=groups;header.tofile(fp)
                    groups+=len(p.payload);escapes+=p.escape_weights
                else:
                    p.escapes.tofile(fe);(p.rowptr[1:]+escapes).astype(np.uint32).tofile(fp);escapes+=len(p.escapes)
                if fb is not None:p.bias.tofile(fb)
                total+=raw.size
        assert h_in.digest()==h_out.digest()
        record={**pins,'tensor':key,'source_shard':weight_map[key],
            'original_shape':original_shape,'matrix_shape':list(bits.shape),
            'exponent_base':base,'elements_checked':total,'escapes':escapes,
            'escape_fraction':escapes/total,'original_bytes':total*2,
            'packed_bytes':sum(p.stat().st_size for p in files.values())+(0 if row_bases else 4),
            'original_bits_sha256':h_in.hexdigest(),'decoded_bits_sha256':h_out.hexdigest(),
            'files_sha256':{p.name:sha(p) for p in files.values()},'exact':True}
        if mma_layout:record.update(raw_escape_groups=groups,padded_shape=[(bits.shape[0]+15)//16*16,(bits.shape[1]+31)//32*32])
        receipt.write_text(json.dumps(record,indent=2)+'\n');records.append(record)
        print(key,total,base,f'{100*escapes/total:.5f}% escapes',flush=True)
        del tensor,bits
    summary={**pins,'complete':True,'layers':sorted(layers),'tensors':len(records),
        'elements_checked':sum(r['elements_checked'] for r in records),
        'escapes':sum(r['escapes'] for r in records),
        'original_bytes':sum(r['original_bytes'] for r in records),
        'packed_bytes':sum(r['packed_bytes'] for r in records),
        'cuda_initialized':torch.cuda.is_initialized(),'seconds':time.monotonic()-start,
        'records':records}
    assert not summary['cuda_initialized']
    (out/'manifest.json').write_text(json.dumps(summary,indent=2)+'\n')
    print(json.dumps({k:v for k,v in summary.items() if k!='records'},indent=2),flush=True)
    return summary


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--out',type=Path,default=Path('/mnt/drive2/apertus-bench/tmp/codex-sweep-c12w-packed-v1'))
    p.add_argument('--row-bases',action='store_true')
    p.add_argument('--mma-layout',action='store_true')
    args=p.parse_args()
    assert not (args.row_bases and args.mma_layout),'choose one format'
    if args.row_bases or args.mma_layout:
        CODEC=CODEC.with_name('codec_mma.py' if args.mma_layout else 'codec_rows.py')
        spec=importlib.util.spec_from_file_location(CODEC.stem,CODEC)
        codec=importlib.util.module_from_spec(spec);sys.modules[spec.name]=codec;spec.loader.exec_module(codec)
        if args.out.name=='codex-sweep-c12w-packed-v1':args.out=args.out.with_name('codex-sweep-c12w-packed-v3' if args.mma_layout else 'codex-sweep-c12w-packed-v2')
    run(args.out)
