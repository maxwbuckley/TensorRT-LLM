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
# Vendored from ApertusBench origin/agent/claude-attn:kbench/problems/attn_decode_kv12d/kv12v1.py (sha256 2cafddddf0dc).
"""attn_decode_kv12 (claude-attn t15): decode attention over the engine's lossless 12-bit KV cache (format kv12 v1).

attn_decode_c12's op, contract and engine-shaped call, with the engine format (kv12 v1) and engine-relevant shapes
(b1-b8 at 8k contexts, b16-b80 at 1k/4k: every decode batch must read the packed cache, so fds12 replaces XQA at
b >= 16 too; the baseline here is the accepted XQA path, xqa_lp.py).

kv12 v1, per (page, KV head) slot of TRT-LLM's pool (8 KB, same addressing as the bf16 pool: layer pool base +
(page * 8 + head) * 8 KB), two halves hf of 16 token rows. Half hf owns R = [hf * 3072, +3072) and
T = [6144 + hf * 1024, +1024): exactly 4 KB, the size of its 16 bf16 rows. A mode byte per half lives in a side
table (flags[page * 16 + head * 2 + hf]; here one table per layer pool, in the engine one table for the whole pool,
indexed by the 64 KB unit number):
  mode 0 (packed): R = 16 rows x 192 B: bytes [0, 128) sign << 7 | mantissa (7 bits) of value j, bytes [128, 192)
      exponent offsets, 4 bits per value (value 2k in the low nibble of byte 128 + k), offset = exponent field -
      base; T = u32 count (<= 255), then count u32 entries (row_in_half * 128 + column) | (bf16 bits << 16);
      an escaped value's packed fields are 0. Escape = exponent field outside [base, base + 15] (incl. zeros).
  mode 1 (raw): the 16 bf16 rows verbatim, rows 0-11 at R + 256 r, rows 12-15 at T + 256 (r - 12). Used when a
      half would need more than 255 escapes, so the format is lossless for any bf16 data.
base = per (layer, KV head, K|V) exponent window start (kv_c12_base [NL, 8, 2]); in the engine calibrated offline.
Rows past a sequence's length are never read (zero-filled loads), so their bytes may be stale.

Original attn_decode_split docstring:
attn_decode_split (claude-attn t14): small-batch decode attention, cold KV, several layers per call.

Same op, layout, reference and tolerance contract as attn_decode / attn_decode_small (copied below), with one change
in what a call is: one call runs the decode attention of NL layers (default 8), each layer with its own KV pool and
its own q, all layers sharing one page table and seq_lens, as TRT-LLM's KV cache does (a layer's pool is a different
base pointer; page ids are shared). Why: attn_decode_small times microsecond shapes with up to 64 back-to-back calls
per graph on the same inputs, so after the first call a b1 x 1k KV (4.6 MB) is served from the 96 MB L2. In the
engine every layer's KV is cold (16 GB of weights stream through L2 per step). With NL distinct pools per call and
kbench's cold-L2 flush before every replay, every KV byte is read from DRAM once, and the launch-to-launch gap of NL
back-to-back kernels (with or without PDL, kernel's choice) is part of the time, as in a decode graph.

    q          [NL, B, 32, 128] bf16 (post-RoPE)
    kv_pools   [NL, num_pages, 8, 32, 128] bf16  (page p of layer l at kv_pools[l, p]: 64 KB, TRT-LLM's KVBlockArray)
    page_table [B, 2, max_pages] int32           page_table[b, 0, i] = K page of tokens [32i, 32i+32), [b, 1, i] = V page
    seq_lens   [B] int32                         KV length including the token being generated
    out        [NL, B, 32, 128] bf16

    out[l, b, h] = softmax(q[l, b, h] . K_l[b, h // 4]^T / sqrt(128)) . V_l[b, h // 4]

Contract (unchanged from attn_decode, bf16 rounding, no tolerance loosening): the reference is fp32 throughout and
not rounded to bf16. With u = 2^-8, a correct bf16 kernel differs from it by (a) rounding the output to bf16,
(b) rounding the softmax weights P to bf16 before the P.V MMA, (c) storing split-KV partials in bf16 before an fp32
merge; any split order is covered (the bounds hold for any number of splits and any split boundaries). Checks, per
element: |out - ref| <= 2u |ref| + 1.25u (A + B) + 1e-6 with A = sum_i p_i |v_i - o|, B = sum_i p_i |v_i|; on
average: rms(z) <= 0.5, z = (out - ref) / (u (|ref| + S + Sv)). See attn_decode_small/problem.py for the derivation.

max_seq_len (an input scalar) = max(9216, longest context): XQA's split heuristic and sliding window read it; the
engine's is 9216, and XQA's window must not cut the 32k shape.
Ideal cost: read every layer's K and V once (plus q, out and the page table).
"""

import math
import os

import torch

NQ, NKV, D, PAGE = 32, 8, 128, 32
GRP = NQ // NKV
SCALE = 1.0 / math.sqrt(D)
ENGINE_MAX_SEQ_LEN = 9216
NL_DEFAULT = 8

BASELINE = "xqa_lp.py"     # the accepted engine path at b >= 16 (XQA kernel_mha, t12 table / TRT-LLM heuristic, PDL)
INCUMBENT = "xqa_lp.py"

SHAPES = [
    {"name": "b1 ctx8292", "load": "small", "weight": 1.0, "b": 1, "ctx": 8292, "nl": 4},
    {"name": "b4 ctx8292", "load": "small", "weight": 1.0, "b": 4, "ctx": 8292, "nl": 2},
    {"name": "b8 ctx8292", "load": "small", "weight": 1.0, "b": 8, "ctx": 8292, "nl": 2},
    {"name": "b16 ctx1153", "load": "kv", "weight": 1.0, "b": 16, "ctx": 1153},
    {"name": "b32 ctx1153", "load": "kv", "weight": 1.0, "b": 32, "ctx": 1153, "nl": 4},
    {"name": "b64 ctx1153", "load": "kv", "weight": 1.0, "b": 64, "ctx": 1153, "nl": 2},
    {"name": "b80 ctx1153", "load": "kv", "weight": 1.0, "b": 80, "ctx": 1153, "nl": 2},
    {"name": "b128 ctx229", "load": "kv", "weight": 0.5, "b": 128, "ctx": 229, "nl": 4},
    {"name": "b16 ctx4224", "load": "kv", "weight": 1.0, "b": 16, "ctx": 4224, "nl": 2},
    {"name": "b21 ctx4224", "load": "kv", "weight": 1.0, "b": 21, "ctx": 4224, "nl": 2},
    {"name": "b16 ctx4224 1.5% K escapes", "load": "kv", "weight": 0.5, "b": 16, "ctx": 4224, "nl": 2, "kind": "esc"},
]

TESTS = [
    {"name": "b1 len1", "b": 1, "lens": [1], "nl": 2},
    {"name": "b3 page edges 31/32/33", "b": 3, "lens": [31, 32, 33], "nl": 2},
    {"name": "b5 ragged", "b": 5, "lens": [1, 100, 1000, 257, 4097], "nl": 2},
    {"name": "b7 ragged short", "b": 7, "lens": [5, 64, 65, 127, 128, 129, 2], "nl": 2},
    {"name": "b2 ctx9216 (max_seq_len)", "b": 2, "lens": [9216, 8000], "nl": 2},
    {"name": "b8 lens 33..8291", "b": 8, "lens": [33, 8291, 1, 4096, 1025, 63, 2049, 300], "nl": 1},
    {"name": "b200 ragged", "b": 200, "lens": "ragged:1:700", "nl": 1},
    {"name": "b16 peaky scores", "b": 16, "lens": [1024] * 16, "kind": "peaky", "nl": 2},
    {"name": "b4 heavy escapes", "b": 4, "lens": [3000, 31, 777, 4097], "kind": "esc", "nl": 2},
    {"name": "b2 peaky 8k", "b": 2, "lens": [8192, 7000], "kind": "peaky", "nl": 1},
    {"name": "b48 ragged 1k-2k", "b": 48, "lens": "ragged:1000:2100", "nl": 1},
] + ([] if os.environ.get("KV12_NO_RAW") == "1" else [
    {"name": "b6 raw halves (outlier rows, zeros)", "b": 6, "lens": [17, 2000, 33, 1024, 15, 3001], "kind": "raw",
     "nl": 2},
    {"name": "b3 all-escape data", "b": 3, "lens": [100, 47, 500], "kind": "allesc", "nl": 1},
])


def _lens(shape, g):
    lens = shape.get("lens")
    if lens is None:
        return [shape["ctx"]] * shape["b"]
    if isinstance(lens, str):  # "ragged:lo:hi"
        _, lo, hi = lens.split(":")
        return torch.randint(int(lo), int(hi) + 1, (shape["b"],), generator=g).tolist()
    return list(lens)


def make_inputs(shape, seed, state=None):
    """Random q/K/V ~ N(0, 1) (Apertus applies QK-norm, so post-RoPE q and k are O(1) per element);
    "peaky" scales q so a few tokens dominate the softmax. Pages are a random permutation (K and V
    pages of a block adjacent, as in TRT-LLM's pool); every sequence owns max_pages page pairs so the
    buffer sizes depend only on the shape."""
    g = torch.Generator().manual_seed(seed)
    b = shape["b"]
    nl = shape.get("nl", NL_DEFAULT)
    lens = _lens(shape, g)
    cap = shape.get("ctx") or (int(shape["lens"].split(":")[2]) if isinstance(shape["lens"], str)
                               else max(lens))
    max_pages = math.ceil(cap / PAGE)
    n_blocks = b * max_pages
    perm = torch.randperm(n_blocks, generator=g, dtype=torch.int32).view(b, max_pages)
    page_table = torch.stack([2 * perm, 2 * perm + 1], dim=1).contiguous()
    gc = torch.Generator(device="cuda").manual_seed(seed)
    kv = torch.empty(nl, 2 * n_blocks, NKV, PAGE, D, device="cuda", dtype=torch.bfloat16)
    for l in range(nl):
        kv[l].copy_(torch.randn(2 * n_blocks, NKV, PAGE, D, device="cuda", generator=gc))
    if shape.get("kind") == "esc":   # ~1.5% of K values pushed 10 binades out of the window (layer 24's K rate)
        for l in range(nl):
            k = kv[l, 0::2]
            m = torch.rand(k.shape, device="cuda", generator=gc) < 0.015
            f = torch.where(torch.rand(k.shape, device="cuda", generator=gc) < 0.5, 1024.0, 1.0 / 1024)
            kv[l, 0::2] = torch.where(m, k.float() * f, k.float()).to(torch.bfloat16)
    if shape.get("kind") == "raw":   # outlier token rows (huge or exact zeros), ~3% of rows: some halves go raw
        for l in range(nl):
            r = torch.rand(2 * n_blocks, NKV, PAGE, 1, device="cuda", generator=gc)
            f = torch.where(r < 0.015, 4096.0, torch.where(r < 0.03, 0.0, 1.0))
            kv[l] = (kv[l].float() * f).to(torch.bfloat16)
    c12, c12_base, flags = encode_c12(kv)
    if shape.get("kind") == "allesc":   # base calibrated on normal data, then every value 2^20 larger: all escape
        kv.mul_(2.0 ** 20)
        c12, flags = _encode_all(kv, c12_base)
    q = torch.randn(nl, b, NQ, D, device="cuda", generator=gc)
    if shape.get("kind") == "peaky":
        q *= 4.0
    return {
        "q": q.to(torch.bfloat16),
        "kv_pools": kv,
        "kv_c12": c12,
        "kv_c12_base": c12_base,
        "kv_c12_flags": flags,
        "page_table": page_table.cuda(),
        "seq_lens": torch.tensor(lens, dtype=torch.int32, device="cuda"),
        "max_seq_len": max(ENGINE_MAX_SEQ_LEN, cap),
    }


def encode_c12(kv):
    """kv [NL, pages, 8, 32, 128] bf16 (even pages K, odd V, as make_inputs allocates them) -> (packed uint8 of the
    same byte size, base int32 [NL, 8, 2], flags uint8 [NL, pages * 16]); see the format in the docstring."""
    nl, npg = kv.shape[0], kv.shape[1]
    base = torch.empty(nl, NKV, 2, dtype=torch.int32, device=kv.device)
    CH = 256  # pages per chunk (memory)
    for l in range(nl):
        h = torch.zeros(2, NKV, 256 + 16, dtype=torch.int64, device=kv.device)
        for p0 in range(0, npg, CH):
            e = ((kv[l, p0:p0 + CH].view(torch.int16).int() >> 7) & 0xFF).long()        # [c, 8, 32, 128]
            par = ((torch.arange(e.shape[0], device=kv.device) + p0) & 1).view(-1, 1, 1, 1).expand_as(e)
            idx = (par * NKV + torch.arange(NKV, device=kv.device).view(1, -1, 1, 1)) * 272 + e
            h.view(-1).scatter_add_(0, idx.reshape(-1), torch.ones(idx.numel(), dtype=torch.int64, device=kv.device))
        h[..., 0] = 0
        c = torch.cat([torch.zeros(2, NKV, 1, dtype=torch.int64, device=kv.device), h.cumsum(-1)], -1)
        w = c[..., 16:16 + 256] - c[..., :256]
        base[l] = w.argmax(-1).int().t()
    out, flags = _encode_all(kv, base)
    return out, base, flags


def _encode_all(kv, base):
    nl, npg = kv.shape[0], kv.shape[1]
    out = torch.empty(nl, npg, NKV, 8192, dtype=torch.uint8, device=kv.device)
    flags = torch.empty(nl, npg, NKV, 2, dtype=torch.uint8, device=kv.device)
    CH = 256
    for l in range(nl):
        for p0 in range(0, npg, CH):
            o, f = _encode_c12(kv[l:l + 1, p0:p0 + CH], base[l:l + 1], p0)
            out[l, p0:p0 + CH] = o[0]
            flags[l, p0:p0 + CH] = f[0]
    return out, flags.view(nl, npg * NKV * 2)


def _encode_c12(kv, base, p0):
    nl, npg = kv.shape[0], kv.shape[1]
    bits = kv.view(torch.int16).int() & 0xFFFF                                # [NL, P, 8, 32, 128]
    e = (bits >> 7) & 0xFF
    par = ((torch.arange(npg, device=kv.device) + p0) & 1)
    bsel = base[:, :, :].permute(0, 2, 1)[:, par]                              # [NL, P, 8]
    off = e - bsel[..., None, None]
    esc = (off < 0) | (off > 15)
    a = ((bits >> 8) & 0x80) | (bits & 0x7F)
    a = torch.where(esc, 0, a)
    nib = torch.where(esc, 0, off)
    out = torch.zeros(nl, npg, NKV, 8192, dtype=torch.uint8, device=kv.device)
    rows = out[..., :6144].view(nl, npg, NKV, 32, 192)
    rows[..., :128] = a.to(torch.uint8)
    rows[..., 128:] = (nib[..., 0::2] | (nib[..., 1::2] << 4)).to(torch.uint8)
    # escapes per (layer, page, head, half); halves with > 255 escapes are stored raw
    escf = esc.view(nl, npg, NKV, 2, 2048)
    raw = escf.sum(-1) > 255
    escf = escf & ~raw[..., None]
    rank = escf.long().cumsum(-1) - 1
    cnt = escf.sum(-1)
    idx = torch.arange(2048, device=kv.device).expand_as(escf)
    val = bits.view(nl, npg, NKV, 2, 2048)
    entry = (idx | (val << 16)).to(torch.int64) & 0xFFFFFFFF
    tail = torch.zeros(nl, npg, NKV, 2, 256, dtype=torch.int64, device=kv.device)
    pos = torch.where(escf, rank + 1, 0)
    tail.scatter_(-1, pos, torch.where(escf, entry, tail.gather(-1, pos)))
    tail[..., 0] = cnt
    t32 = tail.to(torch.int64).where(tail < 2**31, tail - 2**32).to(torch.int32)
    out[..., 6144:].view(nl, npg, NKV, 2, 1024).copy_(t32.view(torch.uint8).view(nl, npg, NKV, 2, 1024))
    if bool(raw.any()):   # rows 0-11 -> R, rows 12-15 -> T
        rb = kv.contiguous().view(torch.uint8).view(nl, npg, NKV, 2, 4096)
        for hf in (0, 1):
            m = raw[..., hf]
            if bool(m.any()):
                blk = out[m]
                src = rb[..., hf, :][m]
                blk[:, hf * 3072:hf * 3072 + 3072] = src[:, :3072]
                blk[:, 6144 + hf * 1024:6144 + hf * 1024 + 1024] = src[:, 3072:]
                out[m] = blk
    return out, raw.to(torch.uint8)


def decode_c12(c12, base, flags):
    """Inverse of encode_c12 (reference decoder, for checks): -> bf16 [NL, P, 8, 32, 128]."""
    nl, npg = c12.shape[0], c12.shape[1]
    rows = c12[..., :6144].reshape(nl, npg, NKV, 32, 192).int()
    a = rows[..., :128]
    nb = rows[..., 128:]
    nib = torch.stack([nb & 0xF, nb >> 4], -1).view(nl, npg, NKV, 32, 128)
    par = (torch.arange(npg, device=c12.device) & 1)
    bsel = base.permute(0, 2, 1)[:, par]
    bits = ((a & 0x80) << 8) | ((nib + bsel[..., None, None]) << 7) | (a & 0x7F)
    bits = bits.view(nl, npg, NKV, 2, 2048)
    tail = c12[..., 6144:].contiguous().view(torch.int32).view(nl, npg, NKV, 2, 256).long() & 0xFFFFFFFF
    raw = flags.view(nl, npg, NKV, 2).bool()
    cnt = torch.where(raw, 0, tail[..., 0])
    k = torch.arange(1, 256, device=c12.device)
    valid = k < cnt[..., None] + 1
    ent = tail[..., 1:]
    idx = torch.where(valid, ent & 0x7FF, 0)
    v = (ent >> 16) & 0xFFFF
    bits = torch.cat([bits, torch.zeros_like(bits[..., :1])], -1)            # column 2048: sink for unused entries
    bits = bits.scatter(-1, torch.where(valid, idx, 2048), torch.where(valid, v, 0).int())
    out = bits[..., :2048]
    out = torch.where(out >= 32768, out - 65536, out).to(torch.int16).contiguous()   # [nl, npg, 8, 2, 2048]
    if bool(raw.any()):
        c8 = c12.reshape(nl, npg, NKV, 8192)
        for hf in (0, 1):
            m = raw[..., hf]
            if bool(m.any()):
                blk = c8[m]
                rawb = torch.cat([blk[:, hf * 3072:hf * 3072 + 3072], blk[:, 6144 + hf * 1024:6144 + hf * 1024 + 1024]], 1)
                o = out[..., hf, :]
                o[m] = rawb.contiguous().view(torch.int16)
                out[..., hf, :] = o
    return out.view(nl, npg, NKV, 32, 128).view(torch.bfloat16)


def _gather(kv_pool, pages, n):
    """[n_pages] page ids -> [NKV, n, D] fp32."""
    x = kv_pool[pages.long()]                     # [P, NKV, PAGE, D]
    return x.permute(1, 0, 2, 3).reshape(NKV, -1, D)[:, :n].float()


def reference(inputs, state=None):
    q, pools, pt = inputs["q"], inputs["kv_pools"], inputs["page_table"]
    lens = inputs["seq_lens"].tolist()
    out = torch.empty(q.shape, dtype=torch.float32, device=q.device)
    bound_a = torch.empty_like(out)
    sigma = torch.empty_like(out)
    for l in range(q.shape[0]):
        for i, n in enumerate(lens):
            npg = math.ceil(n / PAGE)
            k = _gather(pools[l], pt[i, 0, :npg], n)  # [NKV, n, D]
            v = _gather(pools[l], pt[i, 1, :npg], n)
            qi = q[l, i].float().view(NKV, GRP, D)
            p = torch.softmax(torch.einsum("hgd,hnd->hgn", qi, k) * SCALE, dim=-1)  # [NKV, GRP, n]
            o = torch.einsum("hgn,hnd->hgd", p, v)
            pv_abs = torch.einsum("hgn,hnd->hgd", p, v.abs())
            pv2 = torch.einsum("hgn,hnd->hgd", p * p, v * v)
            # sum_i p_i |v_i - o| and sum_i p_i^2 (v_i - o)^2, chunked over n to bound memory at 32k
            dev1 = torch.zeros_like(o)
            dev2 = torch.zeros_like(o)
            for c0 in range(0, n, 2048):
                vc = v[:, c0:c0 + 2048]
                pc = p[:, :, c0:c0 + 2048]
                d = (vc.unsqueeze(1) - o.unsqueeze(2))                         # [NKV, GRP, c, D]
                dev1 += torch.einsum("hgn,hgnd->hgd", pc, d.abs())
                dev2 += torch.einsum("hgn,hgnd->hgd", pc * pc, d * d)
            out[l, i] = o.reshape(NQ, D)
            bound_a[l, i] = (dev1 + pv_abs).reshape(NQ, D)
            sigma[l, i] = (dev2.sqrt() + pv2.sqrt()).reshape(NQ, D)
    return {"out": out, "a": bound_a, "s": sigma}


ULP = 2.0 ** -8  # bf16 unit roundoff


def check(out, ref, inputs, state=None):
    r = ref["out"]
    if out.shape != r.shape or out.dtype != torch.bfloat16:
        return False, f"shape/dtype {tuple(out.shape)} {out.dtype} != {tuple(r.shape)} bfloat16"
    o = out.float()
    if not torch.isfinite(o).all():
        return False, f"{int((~torch.isfinite(o)).sum())} non-finite outputs"
    err = (o - r).abs()
    tol = 2 * ULP * r.abs() + 1.25 * ULP * ref["a"] + 1e-6
    bad = err > tol
    z = (o - r) / (ULP * (r.abs() + ref["s"]) + 1e-12)
    rms = float(z.pow(2).mean().sqrt())
    worst = float((err / tol).max())
    if bad.any():
        idx = bad.nonzero()[0].tolist()
        return False, (f"{int(bad.sum())} of {out.numel()} elements over the bf16 bound (first at "
                       f"[l,b,h,d]={idx}: {o[tuple(idx)].item():.6g} vs {r[tuple(idx)].item():.6g}, "
                       f"tol {tol[tuple(idx)].item():.3g}); rms(z)={rms:.3f}")
    if rms > 0.5:
        return False, f"rms(z)={rms:.3f} > 0.5 (systematic error); worst err/tol {worst:.3f}"
    return True, f"ok: worst err/tol {worst:.3f}, rms(z) {rms:.3f}"


def cost(shape):
    b = shape["b"]
    nl = shape.get("nl", NL_DEFAULT)
    lens = shape["lens"] if isinstance(shape.get("lens"), list) else [shape["ctx"]] * b
    tok = sum(lens)
    kv = tok * NKV * D * 2 * 2
    return {"flops": nl * 4 * NQ * tok * D,
            "bytes": nl * (kv + 2 * b * NQ * D * 2) + 2 * sum(math.ceil(n / PAGE) for n in lens) * 4}
