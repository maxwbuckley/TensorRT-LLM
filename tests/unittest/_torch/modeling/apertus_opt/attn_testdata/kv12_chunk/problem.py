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
# Vendored from ApertusBench origin/agent/claude-attn:kbench/problems/kv12_chunk/problem.py (sha256 eb0448c3a9d2).
"""kv12_chunk (claude-attn t19): context attention for one prefill chunk over a kv12 cache (chunked prefill).

A step's context sequence b has KV length L_b after the chunk, of which the first p_b tokens are already in the
paged cache from earlier chunks (any p_b; the kv12 engine path uses multiples of 32, TRT-LLM's chunk unit; NGram's
verify rows on SM120 are q = 1 + k context rows over an unaligned prefix), encoded in kv12 (layout dense = kv12 v2,
kv12d.py in this directory, P / W / S halves; or v1, packed with up to 255 escapes / raw), or bf16 (TRT-LLM's own
pages: the native cache, fa2_prefill's chunked path). Rows of a prefix page at or after p_b hold garbage. The chunk's tokens
[p_b, L_b) arrive as the post-RoPE packed qkv [sum n_b, 6144] (n_b = L_b - p_b), as TRT-LLM's context preprocess
leaves them.

Inputs: qkv (chunk rows), cu_q / cu_kv [B + 1] int32 (prefix sums of n_b / L_b), jobs [n, 2] int32 (sequence,
half of 16 positions) for every half below L_b, page_table [B, 2, MAXP] int32 (K / V page ids), pool (dense:
[pages, 8, 6656] uint8; v1: [pages, 8, 8192]), flags (dense: u32 side table, 16 per page; v1: mode bytes), spill
(dense: [NS, 4096] uint8), base int32 (dense: P bases [8, 2] then W bases [8, 2]; v1: [8, 2]). Every byte of the pool
not written by the encoder is random garbage, as are the side-table entries of unwritten halves.

Kernel output: (out [sum n_b, 4096] bf16, kvbuf [sum L_b, 2048] bf16).
Contract: **bit-exact** on both.
  - kvbuf row t of sequence b = that token's K (8 heads) then V (8 heads), exactly the bf16 values (lossless decode
    of the prefix, copy of the chunk).
  - out = the rows [p_b, L_b) of fa2ws (attn_prefill's promoted kernel, the engine's fa2_prefill, copied here as
    fa2ws_ref.py, sha 7c4dc7d20e4e) run on the whole unchunked sequence. So chunked prefill over kv12 gives exactly
    the attention the unchunked bf16 prefill gives, whatever the chunk boundaries.
"""
import hashlib
from pathlib import Path

import torch


def _sibling(name):
    ns = {"__file__": str(Path(__file__).with_name(name)), "__name__": name}
    exec(compile(Path(__file__).with_name(name).read_text(), ns["__file__"], "exec"), ns)
    return ns


FMT = _sibling("kv12d.py")
W = 6144
NS = 4096                     # spill slots in the test pool
BASELINE = "chunk12.py"
INCUMBENT = "chunk12.py"

SHAPES = [
    {"name": "dense 8k, last chunk of 2048", "load": "prefill", "weight": 1.0, "lens": [8192], "pre": [6144]},
    {"name": "dense 4k, second chunk of 2048", "load": "prefill", "weight": 1.0, "lens": [4096], "pre": [2048]},
    {"name": "dense 4 x (2048 + 512)", "load": "prefill", "weight": 1.0, "lens": [2560] * 4, "pre": [2048] * 4},
    {"name": "dense 8k, chunk 4096", "load": "prefill", "weight": 1.0, "lens": [8192], "pre": [4096]},
    {"name": "bf16 8k, last chunk of 2048", "load": "prefill", "weight": 1.0, "lens": [8192], "pre": [6144],
     "layout": "bf16"},
]

TESTS = [
    {"name": "dense b1 256 / 128", "lens": [256], "pre": [128]},
    {"name": "dense ragged", "lens": [1000, 2049, 64, 33], "pre": [512, 2048, 0, 32]},
    {"name": "dense no prefix", "lens": [777, 64], "pre": [0, 0]},
    {"name": "dense W + S halves", "lens": [3000, 1500], "pre": [2048, 1024], "kind": "modes"},
    {"name": "dense 9216 / 8192 (max_seq_len)", "lens": [9216], "pre": [8192]},
    {"name": "dense tile edges", "lens": [96, 160, 191], "pre": [32, 64, 160]},
    {"name": "v1 ragged", "lens": [1000, 2049, 65], "pre": [512, 2048, 32], "layout": "v1"},
    {"name": "v1 raw halves", "lens": [2000, 700], "pre": [1024, 640], "layout": "v1", "kind": "raw"},
    {"name": "dense peaky scores", "lens": [2048, 1024], "pre": [1024, 512], "kind": "peaky"},
    {"name": "dense unaligned prefix (gather row split)", "lens": [1000, 700, 40], "pre": [517, 100, 17], "kind": "modes"},
    {"name": "v1 unaligned prefix", "lens": [999, 64], "pre": [333, 63], "layout": "v1"},
    {"name": "bf16 ragged unaligned", "lens": [1000, 2049, 65, 5], "pre": [517, 2044, 3, 0], "layout": "bf16"},
    {"name": "bf16 verify rows (1 + 4 drafts)", "lens": [300, 1029, 77, 4100], "pre": [295, 1024, 72, 4095],
     "layout": "bf16"},
    {"name": "bf16 aligned chunks", "lens": [4096, 3000], "pre": [2048, 1024], "layout": "bf16"},
]


def setup():
    path = Path(__file__).with_name("fa2ws_ref.py")
    text = path.read_text()
    if not hashlib.sha256(text.encode()).hexdigest().startswith("4f4819e5528e"):
        raise RuntimeError("fa2ws_ref.py is not the promoted fa2ws (sha 7c4dc7d20e4e)")
    head = text.split("\n_ext = cuda.load(", 1)[0]
    ns = {}
    exec(compile(head, str(path), "exec"), ns)
    from kbench import cuda
    ext = cuda.load("attn_prefill_fa2ws", ns["CUDA_SRC"], ns["CPP_SRC"], ns["FUNCTIONS"], extra_cuda_cflags=ns["FLAGS"])
    return {"fa2": ext}


def _encode_v1(rows, base):
    """rows [n, 16, 128] bf16, base [n] -> (R [n, 3072] uint8, T [n, 1024] uint8, mode [n]) in kv12 v1."""
    n, dev = rows.shape[0], rows.device
    bits, e, a = FMT["_fields"](rows)
    off = e - base[:, None, None]
    esc = (off < 0) | (off > 15)
    cnt = esc.view(n, -1).sum(-1)
    raw = cnt > 255
    r = torch.zeros(n, 16, 192, dtype=torch.uint8, device=dev)
    r[..., :128] = torch.where(esc, 0, a).to(torch.uint8)
    nib = torch.where(esc, 0, off)
    r[..., 128:] = (nib[..., 0::2] | (nib[..., 1::2] << 4)).to(torch.uint8)
    escf = esc.view(n, 2048)
    rank = escf.long().cumsum(-1) - 1
    entry = (torch.arange(2048, device=dev)[None] | (bits.view(n, 2048).long() << 16)) & 0xFFFFFFFF
    tail = torch.zeros(n, 256, dtype=torch.int64, device=dev)
    ok = escf & (rank < 255)
    pos = torch.where(ok, rank + 1, 0)
    tail.scatter_(-1, pos, torch.where(ok, entry, tail.gather(-1, pos)))
    tail[:, 0] = cnt
    t = torch.where(tail < 2**31, tail, tail - 2**32).to(torch.int32).view(torch.uint8).view(n, 1024)
    rawb = rows.contiguous().view(torch.uint8).view(n, 4096)
    R = torch.where(raw[:, None], rawb[:, :3072], r.view(n, 3072))
    T = torch.where(raw[:, None], rawb[:, 3072:], t)
    return R, T, raw.to(torch.uint8)


def make_inputs(shape, seed, state=None):
    lens, pre = list(shape["lens"]), list(shape["pre"])
    assert all(0 <= p < L for p, L in zip(pre, lens))
    layout = {"v1": 0, "dense": 1, "bf16": 2}[shape.get("layout", "dense")]
    dense = layout == 1
    kind = shape.get("kind")
    dev = "cuda"
    g = torch.Generator(device=dev).manual_seed(seed)
    gh = torch.Generator().manual_seed(seed)
    tot = sum(lens)
    full = torch.randn(tot, W, device=dev, generator=g)
    if kind == "peaky":
        full[:, :4096] *= 4.0
    kvv = full[:, 4096:]
    if kind == "modes":   # 8% of K/V values scaled 2^+-6 (P overflows -> W), a 2^-60 value every 23rd row (-> S)
        m = torch.rand(kvv.shape, device=dev, generator=g) < 0.08
        f = torch.where(torch.rand(kvv.shape, device=dev, generator=g) < 0.5, 64.0, 1.0 / 64)
        kvv.copy_(torch.where(m, kvv * f, kvv))
        kvv[::23, 5::128] = 2.0 ** -60
        kvv[::5, 9::128] = 0.0
    if kind == "raw":     # v1: 20% of values scaled 2^-10 (> 255 escapes in most halves -> raw)
        m = torch.rand(kvv.shape, device=dev, generator=g) < 0.2
        kvv.copy_(torch.where(m, kvv * 2.0 ** -10, kvv))
    full = full.to(torch.bfloat16)
    B = len(lens)
    cu_kv = [0]
    for L in lens:
        cu_kv.append(cu_kv[-1] + L)
    cu_q = [0]
    for L, p in zip(lens, pre):
        cu_q.append(cu_q[-1] + L - p)
    qkv = torch.cat([full[cu_kv[b] + pre[b]:cu_kv[b + 1]] for b in range(B)]).contiguous()
    maxp = max(-(-L // 32) for L in lens) + 3
    npages = 2 * B * maxp + 64
    perm = torch.randperm(npages, generator=gh)[:B * 2 * maxp].view(B, 2, maxp).to(torch.int32)
    slot = 6656 if dense else 8192   # v1 and bf16: TRT-LLM's 8 KB (page, head) slots
    pool = torch.randint(0, 256, (npages, 8, slot), dtype=torch.uint8, generator=gh).to(dev)
    if dense:
        flags = torch.randint(0, 2**31 - 1, (npages * 16,), dtype=torch.int32, generator=gh).to(dev)
        flags &= ~torch.tensor(2, dtype=torch.int32)     # stale entries: never S (their slot would be arbitrary)
        spill = torch.randint(0, 256, (NS, 4096), dtype=torch.uint8, generator=gh).to(dev)
        bases = torch.randint(114, 119, (16,), generator=gh).to(torch.int32)
        wbs = torch.randint(106, 110, (16,), generator=gh).to(torch.int32)
        base = torch.cat([bases, wbs]).to(dev)
    else:
        flags = torch.randint(0, 2, (npages * 16,), dtype=torch.uint8, generator=gh).to(dev)
        spill = torch.zeros(1, 4096, dtype=torch.uint8, device=dev)
        base = torch.randint(114, 119, (16,), generator=gh).to(torch.int32).to(dev)
    used = 0
    pt = perm.to(dev)
    for b in range(B):
        npg = -(-pre[b] // 32)
        if not npg:
            continue
        for kv in range(2):
            # the prefix pages: rows < pre are the sequence's K / V, later rows of the last page are garbage (the
            # gather must take those positions from the chunk's qkv instead)
            x = torch.randn(npg * 32, 1024, device=dev, generator=g).mul(3.0).to(torch.bfloat16)
            x[:pre[b]] = full[cu_kv[b]:cu_kv[b] + pre[b], 4096 + kv * 1024:4096 + (kv + 1) * 1024]
            pages = pt[b, kv, :npg].long()
            if layout == 2:
                pool[pages] = x.view(npg, 32, 8, 128).permute(0, 2, 1, 3).contiguous().view(torch.uint8).view(npg, 8, 8192)
                continue
            rows = x.view(npg, 2, 16, 8, 128).permute(0, 3, 1, 2, 4).reshape(npg * 16, 16, 128)  # (page, head, half)
            hh = torch.arange(8, device=dev).repeat_interleave(2).repeat(npg)
            bs = base[hh * 2 + kv]
            if dense:
                ws = base[16 + hh * 2 + kv]
                byts, ent, sp = FMT["encode_halves"](rows, torch.full((rows.shape[0],), 16, device=dev), bs, ws, used)
                if sp.shape[0]:
                    if used + sp.shape[0] > NS:
                        raise RuntimeError("test spill pool too small")
                    spill[used:used + sp.shape[0]] = sp
                    used += sp.shape[0]
                pool[pages] = byts.view(npg, 8, 2 * 3328)
                e32 = torch.where(ent < 2**31, ent, ent - 2**32).to(torch.int32)
                flags.view(npages, 16)[pages] = e32.view(npg, 16)
            else:
                R, T, mode = _encode_v1(rows, bs)
                pv = pool[pages]                                   # [npg, 8, 8192]
                pv[:, :, :6144] = R.view(npg, 8, 6144)
                pv[:, :, 6144:] = T.view(npg, 8, 2048)
                pool[pages] = pv
                flags.view(npages, 16)[pages] = mode.view(npg, 16)
    if used > NS:
        raise RuntimeError("test spill pool too small")
    jobs = [(b, h) for b in range(B) for h in range(-(-lens[b] // 16))]
    return {
        "qkv": qkv, "full": full, "lens": lens, "pre": pre, "layout": layout, "tkv": tot,
        "cu_q": torch.tensor(cu_q, dtype=torch.int32, device=dev),
        "cu_kv": torch.tensor(cu_kv, dtype=torch.int32, device=dev),
        "cu_kv_host": cu_kv, "cu_q_host": cu_q,
        "max_q": max(L - p for L, p in zip(lens, pre)),
        "jobs": torch.tensor(jobs, dtype=torch.int32, device=dev).view(-1, 2),
        "page_table": pt.contiguous(), "pool": pool, "flags": flags, "spill": spill, "base": base,
        "spill_used": used,
    }


def reference(inputs, state=None):
    full, lens, pre = inputs["full"], inputs["lens"], inputs["pre"]
    cu = inputs["cu_kv_host"]
    o = state["fa2"].fa2ws_prefill(full, inputs["cu_kv"], max(lens), full.size(0))
    out = torch.cat([o[cu[b] + pre[b]:cu[b + 1]] for b in range(len(lens))])
    return {"out": out, "kv": full[:, 4096:].contiguous()}


def check(out, ref, inputs, state=None):
    if not isinstance(out, (tuple, list)) or len(out) != 2:
        return False, "kernel must return (out, kvbuf)"
    o, kv = out
    msgs = []
    for name, x, r in (("kvbuf", kv, ref["kv"]), ("out", o, ref["out"])):
        if x.shape != r.shape or x.dtype != torch.bfloat16:
            return False, f"{name}: shape/dtype {tuple(x.shape)} {x.dtype} != {tuple(r.shape)} bf16"
        diff = x.view(torch.int16) != r.view(torch.int16)
        nd = int(diff.sum())
        if nd:
            idx = diff.nonzero()[0].tolist()
            return False, f"{name}: {nd} of {x.numel()} elements differ (first at {idx}: {x[tuple(idx)].item()} vs {r[tuple(idx)].item()})"
        msgs.append(f"{name} bit-exact")
    return True, ", ".join(msgs) + f" (spill halves {inputs['spill_used']})"


def cost(shape):
    lens, pre = shape["lens"], shape["pre"]
    fl = sum(4 * 32 * 128 * sum(range(p + 1, L + 1)) for L, p in zip(lens, pre))
    by = sum(p * 2 * 8 * 104 * 2 + L * 4096 + (L - p) * (W + 4096) * 2 for L, p in zip(lens, pre))
    return {"flops": fl, "bytes": by}
