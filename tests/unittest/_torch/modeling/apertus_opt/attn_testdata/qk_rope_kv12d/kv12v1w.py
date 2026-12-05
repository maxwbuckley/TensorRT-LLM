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
# Vendored from ApertusBench origin/agent/claude-attn:kbench/problems/qk_rope_kv12d/kv12v1w.py (sha256 8941e6c7e900).
"""qk_rope_kv12 (claude-attn t15): qk_rope_kv (decode-step QK-norm + RoPE + KV append) writing a kv12 v1 cache.

Same op and inputs as qk_rope_kv (see its problem.py: qkv [B, 6144] pre-norm, norm weights, RoPE table, seq_lens,
page_table [B, 2, 288], one new token per sequence at position seq_len - 1), but the KV pool is in kv12 v1 (format:
kbench/problems/attn_decode_kv12/problem.py): kv_pool12 [pages, 8, 8192] uint8 (same bytes as the bf16 pool),
kv_flags [pages * 16] uint8 (mode byte per (page, head, half)), kv_base [8, 2] int32 (exponent window per KV head,
K|V). Each sequence's current K and V pages carry a history: rows < position of the page already written (encoded
from bf16 history rows; in the current half only the rows before the new one), every byte past them stale garbage
(including the count and mode of a half the new row starts). Other table slots point at 8 decoy pages.

Contract: bit-exact. q_out bit-identical to the reference; decoding the written pages gives, for every row up to and
including the new one, exactly the reference bf16 rows (history, then rope(norm(k)) / v); every other byte of the
pool and of the flags table (decoys, the other halves' and rows' bytes outside the written half) is unchanged. The
reference is qk_rope_kv's (flashinfer rmsnorm + f64-emulated RoPE fma), independent of the kernels.
A kernel may instead return the bf16 pool (q_out, pool bf16) like qk_rope_kv's kernels (fused.py, the baseline,
is the accepted t13 kernel): then the new and history rows are compared in the bf16 pool.
"""
import math

import torch

PAGE, MAXP, NPOS, NKV = 32, 288, 16384, 8
BASELINE = "fused.py"
INCUMBENT = "fused.py"

SHAPES = [{"name": f"b{b} ctx1125", "load": "decode", "weight": 1.0, "b": b, "ctx": 1125}
          for b in (1, 2, 4, 8, 16, 32, 64, 128)] + [
    {"name": "b8 ctx1136 (row 0 of a half)", "load": "decode", "weight": 0.5, "b": 8, "ctx": 1137}]

TESTS = [
    {"name": "b1 pos0", "b": 1, "lens": [1]},
    {"name": "b4 page edges", "b": 4, "lens": [32, 33, 64, 65]},
    {"name": "b6 half edges", "b": 6, "lens": [15, 16, 17, 31, 48, 49]},
    {"name": "b3 max_seq_len", "b": 3, "lens": [9216, 9215, 8193]},
    {"name": "b7 ragged", "b": 7, "lens": [5, 1000, 31, 4097, 2, 129, 7777]},
    {"name": "b17 ragged", "b": 17, "lens": "ragged"},
    {"name": "b200 ragged", "b": 200, "lens": "ragged"},
    {"name": "b5 zeros", "b": 5, "lens": [10, 20, 30, 40, 50], "kind": "zero"},
    {"name": "b5 tiny", "b": 5, "lens": [100] * 5, "kind": "small"},
    {"name": "b6 edges", "b": 6, "lens": [3, 300, 3000, 33, 330, 3300], "kind": "edges"},
    {"name": "b64 V payload bits (overflow -> raw)", "b": 64, "lens": "ragged", "kind": "v_bits"},
    {"name": "b48 heavy history (overflow -> raw)", "b": 48, "lens": "ragged16", "kind": "heavy"},
    {"name": "b32 raw history halves", "b": 32, "lens": "ragged16", "kind": "rawhist"},
]


def setup():
    # llama3 RoPE (Apertus config: theta 4e6, factor 32, low 1, high 4, original 8192), fp64 then fp32
    theta, factor, lo, hi, orig = 4.0e6, 32.0, 1.0, 4.0, 8192
    inv = 1.0 / theta ** (torch.arange(0, 128, 2, dtype=torch.float64) / 128)
    wavelen = 2 * math.pi / inv
    smooth = (orig / wavelen - lo) / (hi - lo)
    scaled = torch.where(wavelen > orig / lo, inv / factor,
                         torch.where(wavelen < orig / hi, inv, (1 - smooth) * inv / factor + smooth * inv))
    ang = torch.arange(NPOS, dtype=torch.float64)[:, None] * scaled[None, :]
    table = torch.stack([ang.cos(), ang.sin()], dim=-1).to(torch.float32).contiguous().cuda()  # [NPOS, 64, 2]
    return {"table": table, "eps": 1e-5}


def _lens(shape, g):
    lens = shape.get("lens")
    if lens is None:
        return [shape["ctx"]] * shape["b"]
    if lens == "ragged":
        return torch.randint(1, 9217, (shape["b"],), generator=g).tolist()
    if lens == "ragged16":   # positions late in a half (rih 8..15), so the history half has many rows
        return [int(x) * 16 + int(r) + 1 for x, r in zip(torch.randint(0, 500, (shape["b"],), generator=g),
                                                         torch.randint(8, 16, (shape["b"],), generator=g))]
    return list(lens)


def encode_half(rows, nvalid, base):
    """rows [n, 16, 128] bf16, nvalid [n] (rows < nvalid are real), base [n] -> (bytes [n, 4096] = R (3072) | T
    (1024), mode [n] uint8). Packed unless the valid rows need > 255 escapes, then raw (rows 0-11 | rows 12-15).
    Bytes of invalid rows / unused entries are left 0 here (callers overwrite them with garbage)."""
    n = rows.shape[0]
    bits = rows.view(torch.int16).int() & 0xFFFF
    valid = torch.arange(16, device=rows.device)[None, :, None] < nvalid[:, None, None]
    e = (bits >> 7) & 0xFF
    off = e - base[:, None, None]
    esc = ((off < 0) | (off > 15)) & valid
    a = torch.where(esc | ~valid, 0, ((bits >> 8) & 0x80) | (bits & 0x7F))
    nib = torch.where(esc | ~valid, 0, off)
    out = torch.zeros(n, 4096, dtype=torch.uint8, device=rows.device)
    r = out[:, :3072].view(n, 16, 192)
    r[..., :128] = a.to(torch.uint8)
    r[..., 128:] = (nib[..., 0::2] | (nib[..., 1::2] << 4)).to(torch.uint8)
    escf = esc.view(n, 2048)
    cnt = escf.sum(-1)
    raw = cnt > 255
    escf = escf & ~raw[:, None]
    rank = escf.long().cumsum(-1) - 1
    cnt = escf.sum(-1)
    entry = (torch.arange(2048, device=rows.device)[None] | (bits.view(n, 2048).long() << 16)) & 0xFFFFFFFF
    tail = torch.zeros(n, 256, dtype=torch.int64, device=rows.device)
    pos = torch.where(escf, rank + 1, 0)
    tail.scatter_(-1, pos, torch.where(escf, entry, tail.gather(-1, pos)))
    tail[:, 0] = cnt
    t32 = torch.where(tail < 2**31, tail, tail - 2**32).to(torch.int32)
    out[:, 3072:] = t32.view(torch.uint8).view(n, 1024)
    if bool(raw.any()):
        out[raw] = rows[raw].contiguous().view(torch.uint8).view(-1, 4096)
    return out, raw.to(torch.uint8)


def decode_half(b4096, mode, base):
    """Inverse of encode_half -> bf16 [n, 16, 128] (rows past the valid ones are meaningless)."""
    n = b4096.shape[0]
    rr = b4096[:, :3072].view(n, 16, 192).int()
    a, nb = rr[..., :128], rr[..., 128:]
    nib = torch.stack([nb & 0xF, nb >> 4], -1).view(n, 16, 128)
    bits = (((a & 0x80) << 8) | ((nib + base[:, None, None]) << 7) | (a & 0x7F)).long()
    bits = torch.cat([bits.view(n, 2048), torch.zeros(n, 1, dtype=bits.dtype, device=bits.device)], 1)
    tail = b4096[:, 3072:].contiguous().view(torch.int32).view(n, 256).long() & 0xFFFFFFFF
    cnt = torch.clamp(tail[:, 0], max=255)
    valid = torch.arange(1, 256, device=b4096.device)[None] <= cnt[:, None]
    ent = tail[:, 1:]
    bits = bits.scatter(-1, torch.where(valid, ent & 0x7FF, 2048), torch.where(valid, (ent >> 16) & 0xFFFF, 0))
    out = bits[:, :2048]
    out = torch.where(out >= 32768, out - 65536, out).to(torch.int16).view(n, 16, 128)
    rawm = mode.bool()
    if bool(rawm.any()):
        out[rawm] = b4096[rawm].contiguous().view(torch.int16).view(-1, 16, 128)
    return out.view(torch.bfloat16)


def _half_bytes(pool12, page, head, hf):
    """[n] page, head, hf -> [n, 4096] gathered half bytes (R | T)."""
    slot = pool12[page.long(), head.long()]                                    # [n, 8192]
    hf = hf.long()[:, None]
    ar = torch.arange(3072, device=pool12.device)[None]
    at = torch.arange(1024, device=pool12.device)[None]
    return torch.cat([slot.gather(1, hf * 3072 + ar), slot.gather(1, 6144 + hf * 1024 + at)], 1)


def _put_half(pool12, page, head, hf, b4096):
    for i in range(page.shape[0]):
        p, h, f = int(page[i]), int(head[i]), int(hf[i])
        pool12[p, h, f * 3072:f * 3072 + 3072] = b4096[i, :3072]
        pool12[p, h, 6144 + f * 1024:6144 + f * 1024 + 1024] = b4096[i, 3072:]


def make_inputs(shape, seed, state):
    g = torch.Generator().manual_seed(seed)
    b = shape["b"]
    lens = _lens(shape, g)
    gc = torch.Generator(device="cuda").manual_seed(seed)
    qkv = torch.randn(b, 6144, device="cuda", generator=gc).mul_(2.0).to(torch.bfloat16)
    qw = (1 + 0.2 * torch.randn(128, device="cuda", generator=gc)).to(torch.bfloat16)
    kw = (1 + 0.2 * torch.randn(128, device="cuda", generator=gc)).to(torch.bfloat16)
    kind = shape.get("kind")
    if kind == "zero":
        qkv[:, :5120] = 0
    if kind == "small":
        qkv.mul_(1e-8)
    if kind == "edges":
        qkv[:, ::13] = 0.0
        qkv[:, 1::13] = -0.0
        qw[::3] = 0.0
        qw[1::7] = -0.0
        kw[::3] = -1.0
    if kind == "v_bits":  # every bf16 bit pattern (NaN payloads, infs, -0) in V
        bits = torch.arange(65536, device="cuda", dtype=torch.int32).to(torch.int16)
        qkv[:, 5120:] = bits.view(torch.bfloat16).reshape(64, 1024)
    if kind == "heavy":   # new rows: ~10% zeros (escapes) in k and v
        m = torch.rand(b, 6144, device="cuda", generator=gc) < 0.10
        qkv[:, 4096:] = torch.where(m[:, 4096:], 0.0, qkv[:, 4096:].float()).to(torch.bfloat16)
    n_pages = 2 * b + 8
    perm = torch.randperm(2 * b, generator=g, dtype=torch.int32) + 8
    pt = torch.randint(0, 8, (b, 2, MAXP), generator=g, dtype=torch.int32)
    for i, n in enumerate(lens):
        pt[i, 0, (n - 1) // PAGE] = perm[2 * i]
        pt[i, 1, (n - 1) // PAGE] = perm[2 * i + 1]
    # bf16 history: K ~ N(0, 1) (normed, rotated), V ~ N(0, 2); base per (head, K|V) = best window of that history
    hist = torch.randn(n_pages, NKV, PAGE, 128, device="cuda", generator=gc)
    hist[1::2] *= 2.0
    if kind == "heavy":
        hist = torch.where(torch.rand(hist.shape, device="cuda", generator=gc) < 0.13, 0.0, hist)
    if kind == "rawhist":
        hist[:, :, ::2] = 0.0                  # every other row all zeros: 128 escapes each
        hist[:, :, 1::4] *= 2.0 ** 30
    hist = hist.to(torch.bfloat16)
    base = torch.empty(NKV, 2, dtype=torch.int32, device="cuda")
    for kvi in range(2):
        e = ((hist[8 + kvi::2].view(torch.int16).int() >> 7) & 0xFF).long()
        for h in range(NKV):
            hc = torch.bincount(e[:, h].reshape(-1), minlength=256)
            hc[0] = 0
            c = torch.cat([torch.zeros(1, dtype=torch.long, device="cuda"), hc.cumsum(0)])
            w = c[16:16 + 241] - c[:241]
            base[h, kvi] = int(w.argmax())
    if kind == "rawhist":
        base.fill_(110)
    # packed pool: garbage everywhere, then each current page's written halves encoded from the history
    pool12 = torch.randint(0, 256, (n_pages, NKV, 8192), device="cuda", generator=gc, dtype=torch.int32).to(torch.uint8)
    flags = torch.randint(0, 256, (n_pages * NKV * 2,), device="cuda", generator=gc, dtype=torch.int32).to(torch.uint8)
    pool = hist.clone()                         # bf16 pool for the bf16 baseline (history rows, rest as random)
    pages, heads, hfs, nval, kvsel = [], [], [], [], []
    for i, n in enumerate(lens):
        pos = n - 1
        slot = pos % PAGE
        for kvi in range(2):
            pg = int(pt[i, kvi, pos // PAGE])
            for hf in range(2):
                nv = max(0, min(16, slot - 16 * hf))
                if nv == 0:
                    continue
                for h in range(NKV):
                    pages.append(pg); heads.append(h); hfs.append(hf); nval.append(nv); kvsel.append(kvi)
    if pages:
        pg_t = torch.tensor(pages, device="cuda")
        hd_t = torch.tensor(heads, device="cuda")
        hf_t = torch.tensor(hfs, device="cuda")
        nv_t = torch.tensor(nval, device="cuda")
        bs_t = base[hd_t, torch.tensor(kvsel, device="cuda")]
        rows = hist[pg_t, hd_t].view(-1, 2, 16, 128)[torch.arange(len(pages), device="cuda"), hf_t]
        enc, mode = encode_half(rows, nv_t, bs_t)
        # stale bytes past the valid rows / entries: keep the garbage that was there
        old = _half_bytes(pool12, pg_t, hd_t, hf_t)
        rvalid = (torch.arange(16, device="cuda")[None] < nv_t[:, None])
        keep = torch.cat([torch.where(mode[:, None].bool(), (torch.arange(16, device="cuda")[None] < nv_t[:, None]).repeat_interleave(256, 1)[:, :3072],
                                      rvalid.repeat_interleave(192, 1)), torch.zeros(len(pages), 1024, dtype=torch.bool, device="cuda")], 1)
        tail_n = torch.where(mode.bool(), 0, enc[:, 3072:3076].contiguous().view(torch.int32).view(-1).long() + 1)
        keep[:, 3072:] = torch.where(mode.bool()[:, None],
                                     (torch.arange(1024, device="cuda")[None] // 256 + 12 < nv_t[:, None]),
                                     torch.arange(1024, device="cuda")[None] // 4 < tail_n[:, None])
        _put_half(pool12, pg_t, hd_t, hf_t, torch.where(keep, enc, old))
        flags[(pg_t * NKV + hd_t) * 2 + hf_t] = mode
    return {"qkv": qkv, "qw": qw, "kw": kw, "eps": state["eps"], "table": state["table"],
            "seq_lens": torch.tensor(lens, dtype=torch.int32, device="cuda"),
            "page_table": pt.cuda().contiguous(), "kv_pool": pool, "pool0": pool.clone(),
            "kv_pool12": pool12, "kv_flags": flags, "kv_base": base, "pool12_0": pool12.clone(),
            "flags0": flags.clone(), "hist": hist}


def _rope(n, table, pos):
    """n [T, H, 128] bf16 normed; GPT-NeoX with TRT-LLM's fma(n, cos, s * pair) in fp32 (emulated in f64)."""
    x = n.float()
    pair = torch.cat([x[..., 64:], x[..., :64]], dim=-1)
    cs = table[pos.long()]                                   # [T, 64, 2]
    cos = torch.cat([cs[..., 0], cs[..., 0]], dim=-1)[:, None, :]
    sin = torch.cat([-cs[..., 1], cs[..., 1]], dim=-1)[:, None, :]
    s = (sin * pair).double()                                # fp32 product, exact in f64
    y = (x.double() * cos.double() + s).float()              # exact product + one add, rounded to f32
    return y.to(torch.bfloat16)


def reference(i, state):
    import flashinfer
    qkv, b = i["qkv"], i["qkv"].shape[0]
    q, k, v = qkv.split([4096, 1024, 1024], dim=-1)
    qn = flashinfer.norm.rmsnorm(q.reshape(-1, 128), i["qw"], eps=i["eps"]).view(b, 32, 128)
    kn = flashinfer.norm.rmsnorm(k.reshape(-1, 128), i["kw"], eps=i["eps"]).view(b, 8, 128)
    pos = i["seq_lens"] - 1
    q_out = _rope(qn, i["table"], pos)
    k_rot = _rope(kn, i["table"], pos)
    pool = i["hist"].clone()
    pt = i["page_table"].long()
    blk = (pos // PAGE).long()
    ar = torch.arange(b, device=qkv.device)
    kp, vp = pt[ar, 0, blk] & 0x7FFFFFFF, pt[ar, 1, blk] & 0x7FFFFFFF
    slot = (pos % PAGE).long()
    pool[kp, :, slot, :] = k_rot
    pool[vp, :, slot, :] = v.reshape(b, 8, 128)
    return [q_out, pool]


def check(out, ref, inputs, state):
    rq, rpool = ref
    q = out[0]
    if q.shape != rq.shape or q.dtype != rq.dtype:
        return False, f"q shape/dtype mismatch {tuple(q.shape)} {q.dtype}"
    bq = int((q.view(torch.int16) != rq.view(torch.int16)).sum())
    lens = inputs["seq_lens"].tolist()
    pt = inputs["page_table"]
    pages, heads, hfs, nval = [], [], [], []
    for i, n in enumerate(lens):
        pos = n - 1
        for kvi in range(2):
            pg = int(pt[i, kvi, pos // PAGE]) & 0x7FFFFFFF
            for hf in range(2):
                nv = max(0, min(16, pos % PAGE + 1 - 16 * hf))
                if nv:
                    for h in range(NKV):
                        pages.append(pg); heads.append(h); hfs.append(hf); nval.append(nv)
    dev = q.device
    pg_t, hd_t, hf_t, nv_t = (torch.tensor(x, device=dev) for x in (pages, heads, hfs, nval))
    want = rpool[pg_t, hd_t].view(-1, 2, 16, 128)[torch.arange(len(pages), device=dev), hf_t]
    rmask = torch.arange(16, device=dev)[None, :, None] < nv_t[:, None, None]
    if len(out) == 2:   # bf16 pool (baseline)
        got = out[1][pg_t, hd_t].view(-1, 2, 16, 128)[torch.arange(len(pages), device=dev), hf_t]
        nbad = int(((got.view(torch.int16) != want.view(torch.int16)) & rmask).sum())
        return (bq == 0 and nbad == 0), f"bf16 pool: {bq} q / {nbad} row bit mismatches"
    pool12, flags = out[1], out[2]
    fidx = (pg_t * NKV + hd_t) * 2 + hf_t
    base = inputs["kv_base"]
    # base of each half: K pages are pt[:, 0], V pages pt[:, 1]
    vset = {int(pt[i, 1, (n - 1) // PAGE]) & 0x7FFFFFFF for i, n in enumerate(lens)}
    is_v = torch.tensor([p in vset for p in pages], device=dev, dtype=torch.long)
    got = decode_half(_half_bytes(pool12, pg_t, hd_t, hf_t), flags[fidx], base[hd_t, is_v])
    bad = (got.view(torch.int16) != want.view(torch.int16)) & rmask
    nbad = int(bad.sum())
    # everything outside the written halves is unchanged
    p0, f0 = inputs["pool12_0"], inputs["flags0"]
    touched = torch.zeros(p0.shape, dtype=torch.bool, device=dev)
    for p, h, f in zip(pages, heads, hfs):
        touched[p, h, f * 3072:f * 3072 + 3072] = True
        touched[p, h, 6144 + f * 1024:6144 + f * 1024 + 1024] = True
    nout = int(((pool12 != p0) & ~touched).sum())
    ftouch = torch.zeros(f0.shape, dtype=torch.bool, device=dev)
    ftouch[fidx] = True
    nflag = int(((flags != f0) & ~ftouch).sum())
    nraw = int(flags[fidx].sum())
    msg = (f"{bq}/{rq.numel()} q bit mismatches, {nbad} decoded-row mismatches, {nout} pool bytes / {nflag} flags "
           f"changed outside the written halves; {nraw}/{len(pages)} halves raw")
    if bq or nbad or nout or nflag:
        if nbad:
            j, r, d = bad.nonzero()[0].tolist()
            msg += f"; first row mismatch page {pages[j]} head {heads[j]} half {hfs[j]} row {r} dim {d}"
        return False, msg
    return True, "bit-exact: " + msg


def cost(s):
    b = s["b"]
    return {"flops": 0, "bytes": b * (6144 * 2 + 4096 * 2 + 2048 * 2 + 512 + 8 + 4)}
