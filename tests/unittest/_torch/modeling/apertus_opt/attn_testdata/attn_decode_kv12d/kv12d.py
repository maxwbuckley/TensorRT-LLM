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
# Vendored from ApertusBench origin/agent/claude-attn:kbench/problems/attn_decode_kv12d/kv12d.py (sha256 7c7447bfb8a2).
"""kv12 v2 "dense" (kv12d, claude-attn t16): the lossless 12-bit KV format in 6.5 KB (page, KV head) slots.

Reference encoder / decoder in torch (independent of the kernels). Identical copies live in every problem directory
that needs them (attn_decode_kv12d, qk_rope_kv12d); kv12d_exact.py checks they match.

Pool: TRT-LLM's paged pool with the per-token size reported as 8 KV heads x 104 x bf16 (1,664 B per K or V row of
a layer, 53,248 B per page of one layer's K or V), so the V2 KV manager allocates 128/104 = 1.23x the pages for the
same bytes. Page p of a layer's K (or V) at layer base + p * 53,248; head h's slot at + h * 6,656. A slot holds two
halves of 16 token rows, half hf at + hf * 3,328:

  rows   [0, 3072)    16 rows x 192 B: bytes [0, 128) sign << 7 | mantissa of value j, bytes [128, 192) 4-bit codes
                      (value 2k in the low nibble of byte 128 + k)
  X      [3072, 3328) 256 B, by mode
mode P (packed, 0): code = exponent field - base, in [0, 15]; other values (incl. zeros) escape: packed fields 0,
      X = u32 count (<= 63), then count u32 entries (row_in_half * 128 + column) | (bf16 bits << 16).
mode W (wide, 1): 5-bit code: low 4 bits in the nibbles, bit 4 in X (byte X[16 r + k], bit i = value 8k + i of row
      r); exponent field = code ? wb + code : 0. Covers zeros, subnormals and the 31 binades (wb, wb + 31]; no
      escapes; exactly the half's 3,328 B. Used when P would need more than 63 escapes.
mode S (spill, 2): the half's 16 bf16 rows verbatim in a spill slot (4 KB) of a separate bounded pool; used when
      some value fits neither (exponent field 255 or below wb + 1 while nonzero exponent).
mode 3: never written except on spill exhaustion (data lost: the engine raises before the next step); read as P.
Side table: one u32 per (page, head, half), index (page * 8 + head) * 2 + hf: bits 0-1 mode, bits 16-31 spill slot.
base / wb per (layer, KV head, K|V): base[l, 0:16] = P window starts ([head, K|V]), base[l, 16:32] = W window starts.
"""
import torch

NKV, ROWS = 8, 16
SLOT, HALF, PAGEB = 6656, 3328, 53248
MAXESC = 63
MODE_P, MODE_W, MODE_S = 0, 1, 2


def _fields(rows):
    bits = rows.view(torch.int16).int() & 0xFFFF
    return bits, (bits >> 7) & 0xFF, ((bits >> 8) & 0x80) | (bits & 0x7F)


def wfit(e, wb):
    """exponent fields e, W window start wb (broadcastable) -> representable in mode W."""
    c = e - wb
    return (e == 0) | ((c >= 1) & (c <= 31))


def encode_halves(rows, nvalid, base, wb, spill_start=0):
    """rows [n, 16, 128] bf16, nvalid [n] (rows < nvalid are real), base / wb [n] int.
    -> (bytes [n, 3328] uint8, entry [n] int64 (mode | slot << 16), spill rows [m, 4096] uint8 for the S halves in
    order, slots spill_start ..). Bytes of invalid rows / unused escape entries are 0 (callers may overwrite them)."""
    n, dev = rows.shape[0], rows.device
    bits, e, a = _fields(rows)
    valid = torch.arange(ROWS, device=dev)[None, :, None] < nvalid[:, None, None]
    off = e - base[:, None, None]
    esc = ((off < 0) | (off > 15)) & valid
    cnt = esc.view(n, -1).sum(-1)
    fitw = (wfit(e, wb[:, None, None]) | ~valid).view(n, -1).all(-1)
    mode = torch.where(cnt <= MAXESC, MODE_P, torch.where(fitw, MODE_W, MODE_S))
    isp = (mode == MODE_P)[:, None, None]
    isw = (mode == MODE_W)[:, None, None]
    code = torch.where(e == 0, 0, e - wb[:, None, None])
    nib = torch.where(isp, torch.where(esc, 0, off), torch.where(isw, code & 15, 0))
    nib = torch.where(valid, nib, 0)
    aa = torch.where(valid & ((isp & ~esc) | isw), a, 0)
    out = torch.zeros(n, HALF, dtype=torch.uint8, device=dev)
    r = out[:, :3072].view(n, ROWS, 192)
    r[..., :128] = aa.to(torch.uint8)
    r[..., 128:] = (nib[..., 0::2] | (nib[..., 1::2] << 4)).to(torch.uint8)
    # X for P: count + entries
    escf = (esc & isp).view(n, 2048)
    rank = escf.long().cumsum(-1) - 1
    entry = (torch.arange(2048, device=dev)[None] | (bits.view(n, 2048).long() << 16)) & 0xFFFFFFFF
    tail = torch.zeros(n, 64, dtype=torch.int64, device=dev)
    pos = torch.where(escf, rank + 1, 0)
    tail.scatter_(-1, pos, torch.where(escf, entry, tail.gather(-1, pos)))
    tail[:, 0] = torch.where(mode == MODE_P, cnt, 0)
    xp = torch.where(tail < 2**31, tail, tail - 2**32).to(torch.int32).view(torch.uint8).view(n, 256)
    # X for W: hi bits
    hb = torch.where(isw & valid, code >> 4, 0).view(n, ROWS, 16, 8)
    xw = (hb << torch.arange(8, device=dev)).sum(-1).to(torch.uint8).view(n, 256)
    out[:, 3072:] = torch.where((mode == MODE_P)[:, None], xp, torch.where((mode == MODE_W)[:, None], xw, 0))
    ss = mode == MODE_S
    slots = torch.zeros(n, dtype=torch.int64, device=dev)
    nsp = int(ss.sum())
    slots[ss] = torch.arange(spill_start, spill_start + nsp, device=dev)
    rawz = torch.where(valid, rows.view(torch.int16), 0)
    spill = rawz[ss].contiguous().view(torch.uint8).view(-1, 4096)
    ent = mode.long() | (slots << 16)
    return out, ent, spill


def decode_halves(b, ent, base, wb, spill):
    """Inverse of encode_halves: b [n, 3328] uint8, ent [n] (u32 values), base / wb [n], spill [NS, 4096] uint8
    -> bf16 [n, 16, 128] (rows past the valid ones are meaningless)."""
    n, dev = b.shape[0], b.device
    ent = ent.long() & 0xFFFFFFFF
    mode = ent & 3
    rr = b[:, :3072].reshape(n, ROWS, 192).int()
    a, nb = rr[..., :128], rr[..., 128:]
    nib = torch.stack([nb & 0xF, nb >> 4], -1).view(n, ROWS, 128)
    x = b[:, 3072:].contiguous()
    hb = ((x.view(n, ROWS, 16, 1).int() >> torch.arange(8, device=dev).int()) & 1).view(n, ROWS, 128)
    code = nib | (hb << 4)
    ew = torch.where(code == 0, 0, code + wb[:, None, None])
    ep = nib + base[:, None, None]
    isw = (mode == MODE_W)[:, None, None]
    bits = (((a & 0x80) << 8) | (torch.where(isw, ew, ep) << 7) | (a & 0x7F)).long().view(n, 2048)
    tail = x.view(torch.int32).view(n, 64).long() & 0xFFFFFFFF
    cnt = torch.where((mode == MODE_P) | (mode == 3), torch.clamp(tail[:, 0], max=MAXESC), 0)
    valid = torch.arange(1, 64, device=dev)[None] <= cnt[:, None]
    e1 = tail[:, 1:]
    bits = torch.cat([bits, torch.zeros(n, 1, dtype=bits.dtype, device=dev)], 1)
    bits = bits.scatter(-1, torch.where(valid, e1 & 0x7FF, 2048), torch.where(valid, (e1 >> 16) & 0xFFFF, 0))[:, :2048]
    out = torch.where(bits >= 32768, bits - 65536, bits).to(torch.int16).view(n, ROWS, 128)
    ss = mode == MODE_S
    if bool(ss.any()):
        sl = ((ent >> 16) & 0xFFFF) % max(spill.shape[0], 1)
        out[ss] = spill[sl[ss]].contiguous().view(torch.int16).view(-1, ROWS, 128)
    return out.view(torch.bfloat16)


def encode_pool(kv, base, wb, nspill):
    """kv [NL, P, 8, 32, 128] bf16 (even pages K, odd V); base / wb [NL, 8, 2] int32
    -> (pool [NL, P, 8, 6656] uint8, entries [NL, P * 16] int32, spill [nspill, 4096] uint8, spill slots used)."""
    nl, npg = kv.shape[0], kv.shape[1]
    dev = kv.device
    pool = torch.zeros(nl, npg, NKV, SLOT, dtype=torch.uint8, device=dev)
    ents = torch.zeros(nl, npg, NKV, 2, dtype=torch.int64, device=dev)
    spill = torch.zeros(nspill, 4096, dtype=torch.uint8, device=dev)
    used = 0
    CH = 128
    for l in range(nl):
        for p0 in range(0, npg, CH):
            x = kv[l, p0:p0 + CH]
            c = x.shape[0]
            par = ((torch.arange(c, device=dev) + p0) & 1)
            bs = base[l].t()[par][:, :, None].expand(c, NKV, 2).reshape(-1)        # [c, 8, 2 halves]
            ws = wb[l].t()[par][:, :, None].expand(c, NKV, 2).reshape(-1)
            rows = x.reshape(c * NKV * 2, ROWS, 128)
            nv = torch.full((rows.shape[0],), ROWS, device=dev)
            b, e, sp = encode_halves(rows, nv, bs, ws, used)
            if sp.shape[0]:
                if used + sp.shape[0] > nspill:
                    raise RuntimeError("encode_pool: spill pool too small")
                spill[used:used + sp.shape[0]] = sp
                used += sp.shape[0]
            pool[l, p0:p0 + c] = b.view(c, NKV, 2, HALF).reshape(c, NKV, SLOT)
            ents[l, p0:p0 + c] = e.view(c, NKV, 2)
    e32 = torch.where(ents < 2**31, ents, ents - 2**32).to(torch.int32)
    return pool, e32.view(nl, npg * NKV * 2), spill, used


def decode_pool(pool, ents, base, wb, spill):
    """Inverse of encode_pool -> bf16 [NL, P, 8, 32, 128]."""
    nl, npg = pool.shape[0], pool.shape[1]
    out = torch.empty(nl, npg, NKV, 32, 128, dtype=torch.bfloat16, device=pool.device)
    par = torch.arange(npg, device=pool.device) & 1
    for l in range(nl):
        bs = base[l].t()[par][:, :, None].expand(npg, NKV, 2).reshape(-1)
        ws = wb[l].t()[par][:, :, None].expand(npg, NKV, 2).reshape(-1)
        d = decode_halves(pool[l].reshape(-1, HALF), ents[l].reshape(-1), bs, ws, spill)
        out[l] = d.view(npg, NKV, 32, 128)
    return out


def calibrate(kv_l, kind_par):
    """kv_l [P, 8, 32, 128] bf16 of one layer -> (base [8, 2], wb [8, 2]): P window = argmax-coverage 16-window of
    nonzero exponents; W window top = max nonzero exponent (+1 headroom), wb = top - 31."""
    dev = kv_l.device
    base = torch.empty(NKV, 2, dtype=torch.int32, device=dev)
    wb = torch.empty(NKV, 2, dtype=torch.int32, device=dev)
    for kv in range(2):
        e = ((kv_l[kv::2].view(torch.int16).int() >> 7) & 0xFF).long()
        for h in range(NKV):
            hc = torch.bincount(e[:, h].reshape(-1), minlength=256)
            hc[0] = 0
            c = torch.cat([torch.zeros(1, dtype=torch.long, device=dev), hc.cumsum(0)])
            w = c[16:16 + 241] - c[:241]
            base[h, kv] = int(w.argmax())
            nzi = torch.nonzero(hc[:255]).view(-1)
            top = min(254, int(nzi.max()) + 1) if nzi.numel() else 140
            wb[h, kv] = top - 31
    return base, wb
