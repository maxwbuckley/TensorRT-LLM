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
# Vendored from ApertusBench origin/agent/claude-attn:kbench/problems/attn_decode_kv12d/problem.py (sha256 0a3491783bb4).
"""attn_decode_kv12d (claude-attn t16): decode attention over the dense lossless 12-bit KV cache (kv12 v2 "dense").

attn_decode_kv12's op, contract, shapes and engine-shaped call (q producer + PDL, NL cold layers per call), with the
KV cache in kv12 v2 dense (format: kv12d.py in this directory): 6,656 B (page, KV head) slots instead of 8,192, so
TRT-LLM's KV manager fits 1.23x the tokens in the same bytes. Per half: packed (12-bit, up to 63 escapes in-page),
wide (13-bit window of 31 binades + zero/subnormals, exactly the half's bytes) or spill (raw, in a bounded spill
pool). Inputs carry the same KV in three encodings so one job compares the readers on identical data:
    kv_pools [NL, P, 8, 32, 128] bf16 (XQA, bf16 fds), kv_c12 / kv_c12_base / kv_c12_flags (kv12 v1, fds12rt),
    kv_d [NL, P, 8, 6656] uint8, kv_d_base [NL, 32] int32 (P bases [8, 2] then W bases [8, 2]),
    kv_d_ents [NL, P * 16] int32 (side table), kv_d_spill [NS, 4096] uint8 (kv12 dense, fds12d).
Contract unchanged from attn_decode_kv12 (fp32 reference, bf16-rounding bound, no loosening); a dense reader that
decodes exactly must also be bit-identical to bf16 fds (rs numerics) on kv_pools: checked by kv12d_exact.py.
"""
import math
import os
from pathlib import Path

import torch


def _sibling(name):
    ns = {"__file__": str(Path(__file__).with_name(name)), "__name__": name}
    exec(compile(Path(__file__).with_name(name).read_text(), ns["__file__"], "exec"), ns)
    return ns


V1 = _sibling("kv12v1.py")
FMT = _sibling("kv12d.py")
NQ, NKV, D, PAGE = 32, 8, 128, 32
ENGINE_MAX_SEQ_LEN = V1["ENGINE_MAX_SEQ_LEN"]
NL_DEFAULT = V1["NL_DEFAULT"]

BASELINE = "xqa_lp.py"
INCUMBENT = "fds12rt.py"     # kv12 v1 reader (accepted t15)

SHAPES = V1["SHAPES"] + [
    {"name": "b16 ctx4224 12% K wide (W halves)", "load": "kv", "weight": 0.5, "b": 16, "ctx": 4224, "nl": 2,
     "kind": "wide"},
]

TESTS = V1["TESTS"] + [
    {"name": "b4 wide halves", "b": 4, "lens": [3000, 31, 777, 4097], "kind": "wide", "nl": 2},
    {"name": "b5 spill halves", "b": 5, "lens": [17, 2000, 33, 1024, 3001], "kind": "spill", "nl": 2},
    {"name": "b9 mixed P/W/S ragged", "b": 9, "lens": [1, 15, 16, 17, 31, 32, 33, 500, 8191], "kind": "mixed",
     "nl": 1},
]


def make_inputs(shape, seed, state=None):
    """attn_decode_kv12's inputs (same q, KV, page table; its kinds esc / raw / allesc / peaky), plus kinds
    wide (12% of K values scaled by 2^+-9: > 63 escapes per half, mostly inside a 31-binade window: W halves),
    spill (wide, plus one value per ~3% of K rows at 2^-60: S halves) and mixed (spill on every third K page);
    then the dense encoding with W windows calibrated on the data (top = max exponent + 1)."""
    kind = shape.get("kind")
    base_kind = None if kind in ("wide", "spill", "mixed") else kind
    sh = dict(shape, kind=base_kind) if base_kind != kind else shape
    inp = V1["make_inputs"](sh, seed, state)
    kv = inp["kv_pools"]
    nl = kv.shape[0]
    gc = torch.Generator(device="cuda").manual_seed(seed + 7)
    if kind in ("wide", "spill", "mixed"):
        k = kv[:, 0::2].float()
        m = torch.rand(k.shape, device="cuda", generator=gc) < 0.12
        f = torch.where(torch.rand(k.shape, device="cuda", generator=gc) < 0.5, 512.0, 1.0 / 512)
        k = torch.where(m, k * f, k)
        if kind in ("spill", "mixed"):
            r = torch.rand(k.shape[:-1], device="cuda", generator=gc) < 0.03
            col = torch.randint(0, D, k.shape[:-1], device="cuda", generator=gc)
            sel = r[..., None] & (torch.arange(D, device="cuda") == col[..., None])
            k = torch.where(sel, 2.0 ** -60, k)
        if kind == "mixed":   # two of every three K pages keep the plain data (P halves next to W and S ones)
            keep = (torch.arange(k.shape[1], device="cuda") % 3 != 0).view(1, -1, 1, 1, 1)
            k = torch.where(keep, kv[:, 0::2].float(), k)
        kv[:, 0::2] = k.to(torch.bfloat16)
        inp["kv_c12"], inp["kv_c12_base"], inp["kv_c12_flags"] = V1["encode_c12"](kv)
    base = torch.empty(nl, NKV, 2, dtype=torch.int32, device="cuda")
    wb = torch.empty_like(base)
    for l in range(nl):
        base[l], wb[l] = FMT["calibrate"](kv[l], None)
    if kind == "allesc":   # calibrated on the unscaled data (as V1's allesc): every value outside both windows
        base -= 20
        wb -= 20
    npg = kv.shape[1]
    # spill pool size depends on the shape only (kbench copies fresh inputs into fixed buffers); <= 65536 slots
    nsp = min(65536, nl * npg * NKV * 2 if kind in ("allesc", "raw") else max(64, nl * npg * NKV * 2 // 4))
    pool, ents, spill, used = FMT["encode_pool"](kv, base, wb, nsp)
    inp.update(kv_d=pool, kv_d_base=torch.cat([base.view(nl, 16), wb.view(nl, 16)], 1).contiguous(),
               kv_d_ents=ents, kv_d_spill=spill)
    return inp


reference = V1["reference"]
check = V1["check"]
cost = V1["cost"]
