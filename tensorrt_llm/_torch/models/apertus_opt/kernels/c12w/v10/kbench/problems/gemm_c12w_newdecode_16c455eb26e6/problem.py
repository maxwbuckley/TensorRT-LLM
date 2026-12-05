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
# Vendored from ApertusBench origin/agent/codex-fusion@2109d09010:agents/task11/vendor/kbench/problems/gemm_c12w_newdecode_16c455eb26e6/problem.py
"""Exact c12w operands under the unchanged bf16 prefill rounding contract.

This is a separate prefill problem. Original gemm_c12w bit-exact checks remain
unchanged; no existing tolerance is relaxed. Reference/check are copied verbatim
from gemm_prefill_ws and AST-verified by the CPU builder.
"""
import importlib.util
from pathlib import Path
import torch

HERE = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location('task5_packed_problem', HERE / 'packed_problem.py')
packed = importlib.util.module_from_spec(spec)
spec.loader.exec_module(packed)
BASELINE = 'bf16_ws.py'
INCUMBENT = 'bf16_ws.py'
COLD_SINGLE_CALL = True
MIN_REPLAY_US = 0.
SHAPES = [dict(name=f'{op} m{m}', op=op, m=m, n=n, k=k, load=f'm{m}', weight=1.)
          for m in [512, 1024, 2048, 4096, 8192]
          for op, (n, k) in packed.PROJECTIONS.items() if op != 'head']
TESTS = [dict(s) for s in packed.TESTS]
TESTS += [dict(name=f'{kind} m{m} n{n} k{k}', kind=kind, m=m, n=n, k=k)
          for kind, m, n, k in [('random', 3, 257, 129), ('zero', 1024, 256, 128),
                                ('cancel', 1024, 128, 4096), ('scale', 1024, 256, 512),
                                ('escape', 513, 128, 256), ('random', 67, 128, 256)]]
TESTS += [dict(name=f'{op} m{m}', op=op, m=m, n=packed.PROJECTIONS[op][0], k=packed.PROJECTIONS[op][1])
          for op, m in [('o', 1000), ('qkv', 333), ('down', 2050), ('qkv', 17), ('up', 1500), ('o', 8191)]]
TESTS += [dict(name=f'random {op} m1024', m=1024, n=n, k=k)
          for op, (n, k) in packed.PROJECTIONS.items() if op != 'head']


def setup():
    return packed.setup()


def make_inputs(shape, seed, state):
    inputs = packed.make_inputs(shape, seed, state)
    if shape.get('kind') == 'scale':
        inputs['x'][0::2] *= 32
        inputs['x'][1::2] *= 1 / 32
    return inputs


def reference(inputs, state):
    x, w = inputs["x"].float(), inputs["w"].float()
    previous = torch.backends.cuda.matmul.allow_tf32
    try:
        torch.backends.cuda.matmul.allow_tf32 = False
        return (x @ w.T, x.abs() @ w.abs().T)
    finally:
        torch.backends.cuda.matmul.allow_tf32 = previous


def check(out, ref, inputs, state):
    value, abs_sum = ref
    if out.shape != value.shape or out.dtype != torch.bfloat16:
        return False, f"expected {tuple(value.shape)} bf16; got {tuple(out.shape)} {out.dtype}"
    tolerance = value.abs() / 256 + (8 * torch.finfo(torch.float32).eps) * abs_sum
    err = (out.float() - value).abs()
    bad = ~torch.isfinite(out) | (err > tolerance)
    n_bad = int(bad.sum())
    if n_bad:
        i = int(bad.flatten().nonzero()[0])
        return False, (f"{n_bad}/{out.numel()} outside bf16 rounding + fp32 allowance; "
                       f"first {i}: err={err.flatten()[i].item():.6g}, "
                       f"tol={tolerance.flatten()[i].item():.6g}")
    return True, "bf16 rounding + fp32 reduction allowance"


def cost(shape):
    return packed.cost(shape)


BASELINE='v7.py'
INCUMBENT='v7.py'
SHAPES=[{'name': '16:4096:4096', 'm': 16, 'n': 4096, 'k': 4096, 'load': 'm16', 'weight': 1.0}, {'name': '72:4096:4096', 'm': 72, 'n': 4096, 'k': 4096, 'load': 'm72', 'weight': 1.0}, {'name': '72:4096:21504', 'm': 72, 'n': 4096, 'k': 21504, 'load': 'm72', 'weight': 1.0}, {'name': '80:4096:4096', 'm': 80, 'n': 4096, 'k': 4096, 'load': 'm80', 'weight': 1.0}, {'name': '80:4096:21504', 'm': 80, 'n': 4096, 'k': 21504, 'load': 'm80', 'weight': 1.0}, {'name': '88:4096:4096', 'm': 88, 'n': 4096, 'k': 4096, 'load': 'm88', 'weight': 1.0}, {'name': '88:4096:21504', 'm': 88, 'n': 4096, 'k': 21504, 'load': 'm88', 'weight': 1.0}, {'name': '88:6144:4096', 'm': 88, 'n': 6144, 'k': 4096, 'load': 'm88', 'weight': 1.0}, {'name': '96:4096:21504', 'm': 96, 'n': 4096, 'k': 21504, 'load': 'm96', 'weight': 1.0}, {'name': '104:4096:4096', 'm': 104, 'n': 4096, 'k': 4096, 'load': 'm104', 'weight': 1.0}, {'name': '104:4096:21504', 'm': 104, 'n': 4096, 'k': 21504, 'load': 'm104', 'weight': 1.0}, {'name': '104:6144:4096', 'm': 104, 'n': 6144, 'k': 4096, 'load': 'm104', 'weight': 1.0}, {'name': '112:4096:4096', 'm': 112, 'n': 4096, 'k': 4096, 'load': 'm112', 'weight': 1.0}, {'name': '112:4096:21504', 'm': 112, 'n': 4096, 'k': 21504, 'load': 'm112', 'weight': 1.0}]
TESTS=list(packed.TESTS)+[{'name': 'aligned random m16', 'kind': 'random', 'm': 16, 'n': 128, 'k': 512}, {'name': 'aligned zero m16', 'kind': 'zero', 'm': 16, 'n': 128, 'k': 512}, {'name': 'aligned cancel m16', 'kind': 'cancel', 'm': 16, 'n': 128, 'k': 512}, {'name': 'aligned escape m16', 'kind': 'escape', 'm': 16, 'n': 128, 'k': 512}, {'name': 'aligned random m72', 'kind': 'random', 'm': 72, 'n': 128, 'k': 512}, {'name': 'aligned zero m72', 'kind': 'zero', 'm': 72, 'n': 128, 'k': 512}, {'name': 'aligned cancel m72', 'kind': 'cancel', 'm': 72, 'n': 128, 'k': 512}, {'name': 'aligned escape m72', 'kind': 'escape', 'm': 72, 'n': 128, 'k': 512}, {'name': 'aligned random m80', 'kind': 'random', 'm': 80, 'n': 128, 'k': 512}, {'name': 'aligned zero m80', 'kind': 'zero', 'm': 80, 'n': 128, 'k': 512}, {'name': 'aligned cancel m80', 'kind': 'cancel', 'm': 80, 'n': 128, 'k': 512}, {'name': 'aligned escape m80', 'kind': 'escape', 'm': 80, 'n': 128, 'k': 512}, {'name': 'aligned random m88', 'kind': 'random', 'm': 88, 'n': 128, 'k': 512}, {'name': 'aligned zero m88', 'kind': 'zero', 'm': 88, 'n': 128, 'k': 512}, {'name': 'aligned cancel m88', 'kind': 'cancel', 'm': 88, 'n': 128, 'k': 512}, {'name': 'aligned escape m88', 'kind': 'escape', 'm': 88, 'n': 128, 'k': 512}, {'name': 'aligned random m96', 'kind': 'random', 'm': 96, 'n': 128, 'k': 512}, {'name': 'aligned zero m96', 'kind': 'zero', 'm': 96, 'n': 128, 'k': 512}, {'name': 'aligned cancel m96', 'kind': 'cancel', 'm': 96, 'n': 128, 'k': 512}, {'name': 'aligned escape m96', 'kind': 'escape', 'm': 96, 'n': 128, 'k': 512}, {'name': 'aligned random m104', 'kind': 'random', 'm': 104, 'n': 128, 'k': 512}, {'name': 'aligned zero m104', 'kind': 'zero', 'm': 104, 'n': 128, 'k': 512}, {'name': 'aligned cancel m104', 'kind': 'cancel', 'm': 104, 'n': 128, 'k': 512}, {'name': 'aligned escape m104', 'kind': 'escape', 'm': 104, 'n': 128, 'k': 512}, {'name': 'aligned random m112', 'kind': 'random', 'm': 112, 'n': 128, 'k': 512}, {'name': 'aligned zero m112', 'kind': 'zero', 'm': 112, 'n': 128, 'k': 512}, {'name': 'aligned cancel m112', 'kind': 'cancel', 'm': 112, 'n': 128, 'k': 512}, {'name': 'aligned escape m112', 'kind': 'escape', 'm': 112, 'n': 128, 'k': 512}]

# Explicit checkpoint inputs; missing op selects synthetic correctness data.
_SCORE_OPS={(6144, 4096): 'qkv', (4096, 4096): 'o', (21504, 4096): 'up', (4096, 21504): 'down', (131072, 4096): 'head'}
SHAPES=[dict(s,op=_SCORE_OPS[s['n'],s['k']]) for s in SHAPES]
