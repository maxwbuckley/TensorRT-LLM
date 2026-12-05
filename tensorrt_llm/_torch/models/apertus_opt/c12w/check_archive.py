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
# Vendored from ApertusBench origin/agent/codex-sweep@5d0fbbd564:agents/c12w/check_archive.py
"""CPU exactness of every32-layer fused QKV archive binding and its original bits."""
import importlib.util
import json
from pathlib import Path
import sys
import time
import numpy as np
from safetensors import safe_open
from ..paths import KERNELS_DIR
ROOT=Path(__file__).resolve().parent
from .archive import Archive,sha


def main(archive_root,model,out=None,expected_manifest_sha256=None,layers=None):
    start=time.monotonic()
    archive=Archive(archive_root) if expected_manifest_sha256 is None else Archive(archive_root,expected_manifest_sha256)
    spec=importlib.util.spec_from_file_location('c12w_bound_archive_codec',KERNELS_DIR/'c12w/decode_c12w_mma/codec_mma.py')
    codec=importlib.util.module_from_spec(spec);sys.modules[spec.name]=codec;spec.loader.exec_module(codec)
    model=Path(model)
    index=json.loads((model/'model.safetensors.index.json').read_text())['weight_map'];records=[]
    for name,keys in archive.linear_groups().items():
        if not name.endswith('qkv_proj'):continue
        if layers is not None and int(name.split('.')[1]) not in layers:continue
        p=archive.matrix(keys);n,k=p.shape
        original=[]
        for key in keys:
            with safe_open(model/index[key],framework='pt',device='cpu') as f:
                original.append(f.get_tensor(key).view(__import__('torch').uint16).numpy().copy())
        bits=np.concatenate(original);p.verify_original_cpu(bits)
        packed=codec.Packed(p.words,p.header,p.payload,p.bias,0,p.shape,0)
        decoded=codec.unpack(packed);assert np.array_equal(decoded,bits),name
        # Guard the binding check against accepting a reordered/mutated tensor.
        mutated=bits.copy();mutated[0,0]^=np.uint16(1)
        try:p.verify_original_cpu(mutated)
        except AssertionError:pass
        else:raise AssertionError('actual-weight one-bit mismatch was accepted')
        records.append(dict(module=name,elements=bits.size,bytes=p.nbytes,bit_exact=True,wrong_original_rejected=True))
        print(name,'exact',bits.size,flush=True)
    import torch
    assert not torch.cuda.is_initialized()
    report=dict(complete=True,cuda_initialized=False,seconds=time.monotonic()-start,
        source_sha256={p.name:sha(p) for p in [Path(__file__),ROOT/'archive.py']},
        manifest_sha256=sha(archive.root/'manifest.json'),fused_qkv_modules=len(records),
        fused_qkv_elements=sum(r['elements'] for r in records),records=records,storage_plan=archive.storage_plan())
    if out is not None:Path(out).write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps({k:v for k,v in report.items() if k!='records'},indent=2))
    return report


if __name__=='__main__':
    import argparse
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('archive');p.add_argument('--model',required=True);p.add_argument('--out')
    a=p.parse_args();main(a.archive,a.model,a.out)
