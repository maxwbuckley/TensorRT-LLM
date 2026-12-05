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
# Vendored from ApertusBench 3a56c9438365:agents/v7/scatter.py
"""Independent summation-order control; unchanged BF16 products and FP32 sums.

Static small-M helpers bake split into their source, so changing the unused
host split argument would not create a scatter control. Reverse their K-vector
FMA iteration and split merge order in a separately compiled diagnostic binary.
"""
import ast
import hashlib
from pathlib import Path

def source(helper):
    original=helper.CUDA_SRC
    changed=original.replace('for(int s=0;s<SPLIT;++s)','for(int s=SPLIT-1;s>=0;--s)')
    changed=changed.replace('for(int v=0;v<VEC;++v)','for(int v=VEC-1;v>=0;--v)')
    changed=changed.replace('sum=(a+b)+partial[int64_t(4)*size+i];','sum=a+(b+partial[int64_t(4)*size+i]);')
    if changed==original:raise RuntimeError('No independent summation variation in '+str(helper.__file__))
    return changed

def load(helper,*,cached):
    from . import _v8_common as cuda
    tree=ast.parse(Path(helper.__file__).read_text())
    calls=[n for n in ast.walk(tree) if isinstance(n,ast.Call) and isinstance(n.func,ast.Attribute)
           and isinstance(n.func.value,ast.Name) and n.func.value.id=='cuda' and n.func.attr=='load']
    assert len(calls)==1,helper.__file__
    call=calls[0]
    def value(node):return eval(compile(ast.Expression(node),str(helper.__file__),'eval'),helper.__dict__)
    args=[value(a) for a in call.args]
    args[0]='v7_scatter_'+hashlib.sha256(Path(helper.__file__).read_bytes()).hexdigest()[:12]
    args[1]=source(helper)
    kwargs={k.arg:value(k.value) for k in call.keywords}
    return (cuda.load_cached if cached else cuda.load)(*args,**kwargs)
