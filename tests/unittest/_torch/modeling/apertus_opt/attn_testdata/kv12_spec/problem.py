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
# Vendored from ApertusBench origin/agent/claude-attn:kbench/problems/kv12_spec/problem.py (sha256 600664f09f94).
"""kv12_spec (claude-attn t19): dense kv12 KV append for linear speculative verify steps, with rewinds.

Each request has an accepted history of h_b rows already in the dense kv12 cache (reference encoder, kv12d.py:
P / W / S halves, partial last half), garbage elsewhere. A sequence of verify steps follows; step s hands the kernel
Q_s tokens per request (qkv [B * Q_s, 6144] pre-norm, request-major; seq_lens = accepted length + Q_s), the kernel
norms / ropes / writes all Q_s rows, then the verifier accepts a_b in [1, Q_s] of them: the next step starts at the
accepted length, so rejected rows are rewritten (rewind). Q_s varies between steps (dynamic draft length), so a step
can leave rejected rows beyond the next step's last row. After the last step all rows count as accepted.

Contract: bit-exact. Every step's q_out == flashinfer RMSNorm + TRT-LLM RoPE (emulated, kv12v1w._rope), as
qk_rope_kv12d's reference; at the end, decoding every half of [0, final length) of every request (K and V, 8 heads)
with the reference decoder gives exactly the accepted rows (history, then each step's accepted K (normed + roped) /
V rows); no half is lost (meta[0] == 0).
"""
import math
from pathlib import Path

import torch


def _sibling(name):
    ns = {"__file__": str(Path(__file__).with_name(name)), "__name__": name}
    exec(compile(Path(__file__).with_name(name).read_text(), ns["__file__"], "exec"), ns)
    return ns


V1 = _sibling("kv12v1w.py")
FMT = _sibling("kv12d.py")
NS = 4096
BASELINE = "spec12.py"
INCUMBENT = "spec12.py"

SHAPES = [
    {"name": "b1 x 5, 1k history", "load": "decode", "weight": 1.0, "b": 1, "hist": (1000, 1100), "steps": [5]},
    {"name": "b8 x 5, 1k history", "load": "decode", "weight": 1.0, "b": 8, "hist": (900, 1200), "steps": [5]},
    {"name": "b32 x 5, 1k history", "load": "decode", "weight": 1.0, "b": 32, "hist": (900, 1200), "steps": [5]},
]

TESTS = [
    {"name": "b4 normal, 6 steps of 5", "b": 4, "hist": (20, 300), "steps": [5] * 6},
    {"name": "b8 dynamic k 5/3/5/1/4/5/2", "b": 8, "hist": (1, 700), "steps": [5, 3, 5, 1, 4, 5, 2]},
    {"name": "b8 escape-heavy (P overflow -> W / S) with rewinds", "b": 8, "hist": (5, 400), "steps": [5] * 8,
     "kind": "esc"},
    {"name": "b6 W / S history halves", "b": 6, "hist": (40, 500), "steps": [5, 5, 3, 5], "kind": "whist"},
    {"name": "b16 history at half / page edges", "b": 16, "hist": "edges", "steps": [5, 4, 5, 5]},
    {"name": "b3 Q 9 (long drafts)", "b": 3, "hist": (100, 200), "steps": [9, 9, 2, 9]},
    {"name": "b2 empty-ish history", "b": 2, "hist": (1, 2), "steps": [5] * 10, "kind": "esc"},
]


def setup():
    return V1["setup"]()


def _norm(x, w, eps):
    import flashinfer
    return flashinfer.norm.rmsnorm(x.reshape(-1, 128), w, eps=eps)


def make_inputs(shape, seed, state):
    dev = "cuda"
    g = torch.Generator(device=dev).manual_seed(seed)
    gh = torch.Generator().manual_seed(seed)
    # structure (history lengths, acceptances, page table) is fixed per shape: kbench captures kernel_fn with one
    # seed's inputs and replays it on another seed's tensors, so only tensor data may depend on the seed
    gs = torch.Generator().manual_seed(sum(map(ord, shape["name"])))
    B, kind = shape["b"], shape.get("kind")
    if shape["hist"] == "edges":
        hist = [int(x) for x in torch.tensor([15, 16, 17, 31, 32, 33, 47, 48, 63, 64, 65, 95, 96, 127, 128, 129])[:B]]
    else:
        lo, hi = shape["hist"]
        hist = [int(x) for x in torch.randint(lo, hi, (B,), generator=gs)]
    steps = list(shape["steps"])
    accepts = [[int(x) for x in torch.randint(1, q + 1, (B,), generator=gs)] for q in steps[:-1]] + [list([steps[-1]] * B)]
    final = [h + sum(a[b] for a in accepts) for b, h in enumerate(hist)]
    maxlen = (max(h + sum(steps) for h in hist) + 31) // 32 * 32   # whole pages
    maxp = -(-maxlen // 32) + 2
    npages = 2 * B * maxp + 32
    pt = torch.randperm(npages, generator=gs)[:B * 2 * maxp].view(B, 2, maxp).to(torch.int32).to(dev)
    pool = torch.randint(0, 256, (npages, 8, 6656), dtype=torch.uint8, generator=gh).to(dev)
    ents = torch.randint(0, 2**31 - 1, (npages * 16,), dtype=torch.int32, generator=gh).to(dev)
    ents &= ~torch.tensor(3, dtype=torch.int32)   # stale entries: P (unwritten halves are started fresh at row 0)
    spill = torch.randint(0, 256, (NS, 4096), dtype=torch.uint8, generator=gh).to(dev)
    meta = torch.zeros(16 + NS // 32, dtype=torch.int32, device=dev)
    base = torch.cat([torch.randint(114, 119, (16,), generator=gh), torch.randint(106, 110, (16,), generator=gh)]).to(torch.int32).to(dev)
    qw = (torch.randn(128, device=dev, generator=g) * 0.3 + 1.0).to(torch.bfloat16)
    kw = (torch.randn(128, device=dev, generator=g) * 0.3 + 1.0)
    if kind == "esc":   # some K columns far outside the P window after the norm
        kw[::11] *= 64.0
        kw[5::13] /= 64.0
    kw = kw.to(torch.bfloat16)
    # expected rows per request: [maxlen, 2, 8, 128] bf16 (K, V); history first
    exp = torch.zeros(B, maxlen, 2, 8, 128, dtype=torch.bfloat16, device=dev)
    hrows = torch.randn(B, maxlen, 2, 8, 128, device=dev, generator=g)
    if kind == "whist":
        m = torch.rand(hrows.shape, device=dev, generator=g) < 0.08
        hrows = torch.where(m, hrows * torch.where(torch.rand(hrows.shape, device=dev, generator=g) < 0.5, 64.0, 1 / 64), hrows)
        hrows[:, ::29, :, :, 3] = 2.0 ** -60
    exp[:] = hrows.to(torch.bfloat16)
    used = 0
    for b, h in enumerate(hist):
        npg = -(-h // 32)
        for kv in range(2):
            x = exp[b, :npg * 32, kv]                                       # [npg * 32, 8, 128]
            rows = x.view(npg, 2, 16, 8, 128).permute(0, 3, 1, 2, 4).reshape(npg * 16, 16, 128)
            pos0 = torch.arange(npg * 16, device=dev) % 2 * 16 + torch.arange(npg * 16, device=dev) // 16 * 32
            nv = (h - pos0).clamp(0, 16)
            hh = torch.arange(8, device=dev).repeat_interleave(2).repeat(npg)
            byts, ent, sp = FMT["encode_halves"](rows, nv, base[hh * 2 + kv], base[16 + hh * 2 + kv], used)
            if sp.shape[0]:
                spill[used:used + sp.shape[0]] = sp
                for sl in range(used, used + sp.shape[0]):
                    meta[16 + sl // 32] |= (1 << (sl % 32)) if sl % 32 != 31 else -(2**31)
                used += sp.shape[0]
            pages = pt[b, kv, :npg].long()
            pool[pages] = byts.view(npg, 8, 6656)
            e32 = torch.where(ent < 2**31, ent, ent - 2**32).to(torch.int32)
            ents.view(npages, 16)[pages] = e32.view(npg, 16)
    if used > NS // 2:
        raise RuntimeError("history spill too large for the test pool")
    qkvs = []
    for s, q in enumerate(steps):
        x = torch.randn(B * q, 6144, device=dev, generator=g)
        if kind in ("esc", "whist"):   # V is not normed: scale 8% of V values 2^+-6, a 2^-60 value per row now and then
            v = x[:, 5120:]
            m = torch.rand(v.shape, device=dev, generator=g) < 0.08
            v.copy_(torch.where(m, v * torch.where(torch.rand(v.shape, device=dev, generator=g) < 0.5, 64.0, 1 / 64), v))
            v[::7, 17] = 2.0 ** -60
        qkvs.append(x.to(torch.bfloat16))
    st = {"pool": pool, "ents": ents, "spill": spill, "meta": meta}
    sls, lens = [], list(hist)   # device seq_lens per step, built here (kbench captures kernel_fn in a CUDA graph)
    for s, q in enumerate(steps):
        sls.append(torch.tensor([n + q for n in lens], dtype=torch.int32, device=dev))
        lens = [n + a for n, a in zip(lens, accepts[s])]

    return {"qkv_all": torch.cat(qkvs).contiguous(), "sl_all": torch.cat(sls).contiguous(), "maxp": maxp, "qw": qw, "kw": kw, "eps": state["eps"], "table": state["table"], "hist": hist,
            "steps": steps, "accepts": accepts, "final": final, "exp": exp, "pt": pt, "base": base, "B": B,
            "spill_hist": used, **st}


def reference(i, state):
    B, exp = i["B"], i["exp"].clone()
    lens = list(i["hist"])
    qs = []
    for s, q in enumerate(i["steps"]):
        x = i["qkv_all"][sum(i["steps"][:s]) * B:sum(i["steps"][:s + 1]) * B]
        qn = _norm(x[:, :4096], i["qw"], i["eps"]).view(B * q, 32, 128)
        kn = _norm(x[:, 4096:5120], i["kw"], i["eps"]).view(B * q, 8, 128)
        pos = torch.tensor([n + j for n in lens for j in range(q)], device=x.device)
        qs.append(V1["_rope"](qn, i["table"], pos))
        kr = V1["_rope"](kn, i["table"], pos)
        v = x[:, 5120:].reshape(B * q, 8, 128)
        for b, n in enumerate(lens):
            exp[b, n:n + q, 0] = kr[b * q:(b + 1) * q]
            exp[b, n:n + q, 1] = v[b * q:(b + 1) * q]
        lens = [n + a for n, a in zip(lens, i["accepts"][s])]
    return {"q": qs, "exp": exp}


def check(out, ref, i, state):
    for s, (a, r) in enumerate(zip(out["q"], ref["q"])):
        d = int((a.view(torch.int16) != r.view(torch.int16)).sum())
        if d:
            return False, f"step {s}: q_out differs in {d} elements"
    if int(out["meta"][0]):
        return False, f"{int(out['meta'][0])} halves lost (spill exhausted)"
    pool, ents, spill, base, pt = out["pool"], out["ents"], out["spill"], i["base"], i["pt"]
    bad = 0
    nh = 0
    for b, L in enumerate(i["final"]):
        nhalf = -(-L // 16)
        for kv in range(2):
            hs = torch.arange(nhalf, device=pool.device)
            pages = (pt[b, kv, hs // 2].long() & 0x7FFFFFFF)
            for h in range(8):
                byts = pool[pages, h].view(-1, 2, 3328)[torch.arange(nhalf, device=pool.device), hs % 2]
                ent = ents[(pages * 8 + h) * 2 + hs % 2]
                d = FMT["decode_halves"](byts, ent, base[h * 2 + kv].expand(nhalf), base[16 + h * 2 + kv].expand(nhalf),
                                         spill).reshape(nhalf * 16, 128)[:L]
                e = ref["exp"][b, :L, kv, h]
                bad += int((d.view(torch.int16) != e.view(torch.int16)).sum())
                nh += nhalf
    if bad:
        return False, f"decoded cache differs from the accepted rows in {bad} elements"
    me = out["meta"]
    return True, (f"bit-exact: {nh} halves decoded; P->W {int(me[3])}, ->S {int(me[4])}, spill allocs {int(me[1])} "
                  f"frees {int(me[2])} (history S {i['spill_hist']})")


def cost(s):
    b, q = s["b"], s["steps"][0]
    return {"flops": 0, "bytes": b * q * (6144 * 2 + 4096 * 2 + 2048 * 2)}
