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
# Vendored from ApertusBench origin/agent/claude-attn:kbench/problems/qk_rope_kv12d/problem.py (sha256 9c0145468f22).
"""qk_rope_kv12d (claude-attn t16): qk_rope_kv12 (decode-step QK-norm + RoPE + KV append) writing the dense kv12 v2
cache (format: kv12d.py in this directory: 6,656 B slots, P / W / S halves, u32 side table, bounded spill pool).

Inputs as qk_rope_kv12 (qkv [B, 6144] pre-norm, norm weights, RoPE table, seq_lens, page_table [B, 2, 288]), with
  kv_poold [pages, 8, 6656] uint8, kv_ents [pages * 16] int32 (side table), kv_based [32] int32 (P bases [8, 2], W
  bases [8, 2]), kv_spill [NS, 4096] uint8, kv_meta [16 + NS / 32] int32 (counters, allocation bitmap).
Each sequence's current K and V pages carry a history (rows before the new one, encoded by the reference encoder:
P, W or S depending on the data); every other byte is garbage, side-table entries of unwritten halves are stale but
consistent (a stale S entry owns its slot in the bitmap), and part of the bitmap is taken by unrelated slots.

Contract: bit-exact. q_out bit-identical to the reference; decoding every written half gives, for every row up to
and including the new one, exactly the reference bf16 rows; nothing outside the written halves changes (pool bytes,
side-table entries, spill slots still owned by others); the bitmap equals the initial one minus the slots freed by
halves the new row starts (rih = 0) plus the slots the written S halves own, and the alloc / free counters match.
Kind "exhaust" fills the bitmap: halves that need a slot must end in mode 3 with meta[0] counting them (the
engine's fail-closed signal); every other half stays exact.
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
PAGE, MAXP, NKV = V1["PAGE"], V1["MAXP"], V1["NKV"]
NS = 4096                     # spill slots in the test pool
BASELINE = "fused.py"
INCUMBENT = "fused.py"

SHAPES = V1["SHAPES"]
TESTS = V1["TESTS"] + [
    {"name": "b48 W history, normal new rows", "b": 48, "lens": "ragged16", "kind": "whist"},
    {"name": "b48 W history, tiny new values (W -> S)", "b": 48, "lens": "ragged16", "kind": "w2s"},
    {"name": "b48 P history near 63 escapes (P -> W)", "b": 48, "lens": "ragged16", "kind": "p2w"},
    {"name": "b48 P overflow with tiny values (P -> S)", "b": 48, "lens": "ragged16", "kind": "p2s"},
    {"name": "b32 S history", "b": 32, "lens": "ragged16", "kind": "shist"},
    {"name": "b24 row 0 of halves with stale S entries", "b": 24, "lens": "rih0", "kind": "p2s"},
    {"name": "b48 spill pool exhausted (fail-closed)", "b": 48, "lens": "ragged16", "kind": "exhaust"},
]
STALE_S = 0.3                 # fraction of unwritten halves whose stale entry is an S entry owning a slot


def setup():
    return V1["setup"]()


def _lens(shape, g):
    if shape.get("lens") == "rih0":
        return [int(x) * 16 + 1 for x in torch.randint(1, 500, (shape["b"],), generator=g)]
    return V1["_lens"](shape, g)


def make_inputs(shape, seed, state):
    g = torch.Generator().manual_seed(seed)
    b = shape["b"]
    lens = _lens(shape, g)
    gc = torch.Generator(device="cuda").manual_seed(seed)
    kind = shape.get("kind")
    sh = dict(shape, kind=kind if kind in ("zero", "small", "edges", "v_bits", "heavy", "rawhist") else None,
              lens=lens)
    inp = V1["make_inputs"](sh, seed, state)      # q / k / v data, page table, bf16 history (v1 kinds)
    qkv, hist, pt = inp["qkv"], inp["hist"].float(), inp["page_table"].cpu()
    n_pages = hist.shape[0]
    if kind in ("whist", "w2s", "shist", "exhaust"):   # 6% of history values scaled 2^+-6: > 63 escapes per half
        m = torch.rand(hist.shape, device="cuda", generator=gc) < 0.06
        f = torch.where(torch.rand(hist.shape, device="cuda", generator=gc) < 0.5, 64.0, 1.0 / 64)
        hist = torch.where(m, hist * f, hist)
    if kind == "shist":   # plus a value at 2^-60 in every fourth row: S halves
        hist[:, :, ::4, 7] = 2.0 ** -60
    if kind in ("p2w", "p2s", "exhaust"):   # history 2^-8 smaller: P windows sit low, every new row overflows
        hist = hist * 2.0 ** -8
    if kind in ("w2s", "p2s", "exhaust"):   # tiny values in half of the new K and V rows
        sel = torch.rand(b, device="cuda", generator=gc) < 0.5
        for h in range(NKV):                 # K: both elements of a RoPE pair tiny, so the rotated value is tiny
            qkv[sel, 4096 + h * 128 + 5] = 2.0 ** -60
            qkv[sel, 4096 + h * 128 + 69] = 2.0 ** -60
        qkv[sel, 5120 + 9::128] = 2.0 ** -70  # V: every head
    hist = hist.to(torch.bfloat16)
    base16 = inp["kv_base"]
    wb = torch.empty_like(base16)
    # W window top = largest exponent of the history and of the new rows (+1), as the engine's calibration covers
    # the data; the new rows come from the reference (independent of the kernel)
    full = reference(dict(inp, qkv=qkv, hist=hist), state)[1]
    for kvi in range(2):
        e = ((hist[8 + kvi::2].view(torch.int16).int() >> 7) & 0xFF).long()
        ef = ((full.view(torch.int16).int() >> 7) & 0xFF).long()
        for h in range(NKV):
            hc = torch.bincount(e[:, h].reshape(-1), minlength=256)
            hc[0] = 0
            hf_ = torch.bincount(ef[:, h].reshape(-1), minlength=256)
            nz = torch.nonzero((hc + hf_)[1:255]).view(-1) + 1
            wb[h, kvi] = max(1, min(254, int(nz.max()) + 1) - 31) if nz.numel() else 109
            if kind in ("whist", "w2s", "shist", "exhaust", "p2w", "p2s"):
                c = torch.cat([torch.zeros(1, dtype=torch.long, device="cuda"), hc.cumsum(0)])
                base16[h, kvi] = int((c[16:16 + 241] - c[:241]).argmax())
    based = torch.cat([base16.view(16), wb.view(16)]).contiguous()
    # dense pool: garbage everywhere; stale but consistent entries; history halves encoded by the reference
    pool = torch.randint(0, 256, (n_pages, NKV, FMT["SLOT"]), device="cuda", generator=gc,
                         dtype=torch.int32).to(torch.uint8)
    spill = torch.randint(0, 256, (NS, 4096), device="cuda", generator=gc, dtype=torch.int32).to(torch.uint8)
    nh = n_pages * NKV * 2
    ents = (torch.randint(0, 2, (nh,), generator=g) * 3).long()          # stale P (0) or lost (3) entries
    free = torch.randperm(NS, generator=g).tolist()
    stale_s = torch.rand(nh, generator=g) < STALE_S
    for i in torch.nonzero(stale_s).view(-1).tolist()[: NS // 4]:
        ents[i] = 2 | (free.pop() << 16)
    owned = {int(e) >> 16 for e in ents.tolist() if (int(e) & 3) == 2}
    taken = set(free[: NS // 8])                                      # unrelated slots in use
    free = free[NS // 8:]
    halves = []
    for i, n in enumerate(lens):
        pos = n - 1
        for kvi in range(2):
            pg = int(pt[i, kvi, pos // PAGE]) & 0x7FFFFFFF
            for hf in range(2):
                nv = max(0, min(16, pos % PAGE - 16 * hf))
                if nv:
                    halves.extend((pg, h, hf, nv, kvi) for h in range(NKV))
    if halves:
        hp, hh, hhf, hnv, hkv = (torch.tensor(c, device="cuda") for c in zip(*halves))
        rows = hist[hp, hh].view(-1, 2, 16, 128)[torch.arange(len(halves), device="cuda"), hhf]
        enc, ent, sp = FMT["encode_halves"](rows, hnv, base16[hh, hkv], wb[hh, hkv], 0)
        if sp.shape[0] > len(free):
            raise RuntimeError("test spill pool too small")
        slots = torch.tensor(free[:sp.shape[0]], dtype=torch.long, device="cuda")
        free = free[sp.shape[0]:]
        isS = (ent & 3) == 2
        ent = torch.where(isS, 2 | (torch.zeros_like(ent).masked_scatter(isS, slots) << 16), ent)
        if sp.shape[0]:
            spill[slots] = sp
        owned |= set(slots.tolist())
        # bytes of rows past the valid ones / unused entries keep the garbage
        old = pool[hp, hh].view(-1, 2, FMT["HALF"])[torch.arange(len(halves), device="cuda"), hhf]
        md = ent & 3
        rv = (torch.arange(16, device="cuda")[None] < hnv[:, None]).repeat_interleave(192, 1)
        xn = torch.where(md == 0, (enc[:, 3072:3076].contiguous().view(torch.int32).view(-1).long() + 1) * 4,
                         torch.where(md == 1, hnv * 16, 0))
        keep = torch.cat([torch.where((md == 2)[:, None], False, rv),
                          torch.arange(256, device="cuda")[None] < xn[:, None]], 1)
        new = torch.where(keep, enc, old)
        for j in range(len(halves)):
            pool[halves[j][0], halves[j][1], halves[j][2] * FMT["HALF"]:(halves[j][2] + 1) * FMT["HALF"]] = new[j]
        idx = ((hp * NKV + hh) * 2 + hhf).cpu()
        ents[idx] = ent.cpu()
    bm = torch.zeros(NS, dtype=torch.bool)
    used = owned | taken
    if kind == "exhaust":
        used = set(range(NS))
    bm[list(used)] = True
    words = (bm.view(-1, 32).long() << torch.arange(32)).sum(-1)
    meta = torch.zeros(16 + NS // 32, dtype=torch.int64)
    meta[16:] = words
    meta = torch.where(meta < 2**31, meta, meta - 2**32).to(torch.int32).cuda()
    e32 = torch.where(ents < 2**31, ents, ents - 2**32).to(torch.int32).cuda()
    hist_bf = hist.clone()
    inp.update(qkv=qkv, hist=hist_bf, kv_pool=hist_bf.clone(), pool0=hist_bf.clone(), kv_poold=pool,
               kv_ents=e32, kv_based=based, kv_spill=spill, kv_meta=meta, poold0=pool.clone(), ents0=e32.clone(),
               spill0=spill.clone(), meta0=meta.clone(), kv_base16=base16, kv_wb=wb)
    for k in ("kv_pool12", "kv_flags", "pool12_0", "flags0"):
        inp.pop(k, None)
    return inp


reference = V1["reference"]


def _bits(meta):
    w = meta[16:].long() & 0xFFFFFFFF
    return ((w[:, None] >> torch.arange(32, device=meta.device)) & 1).bool().view(-1)


def check(out, ref, inputs, state):
    rq, rpool = ref
    q = out[0]
    if q.shape != rq.shape or q.dtype != rq.dtype:
        return False, f"q shape/dtype mismatch {tuple(q.shape)} {q.dtype}"
    bq = int((q.view(torch.int16) != rq.view(torch.int16)).sum())
    lens = inputs["seq_lens"].tolist()
    pt = inputs["page_table"]
    dev = q.device
    if len(out) == 2:   # bf16 pool (baseline)
        return V1["check"](out, ref, inputs, state)
    if len(out) == 3:
        return False, "kv12 v1 outputs (pool12, flags): use qk_rope_kv12 for v1 kernels"
    pool, ents, spill, meta = out[1], out[2], out[3], out[4]
    halves = []
    for i, n in enumerate(lens):
        pos = n - 1
        for kvi in range(2):
            pg = int(pt[i, kvi, pos // PAGE]) & 0x7FFFFFFF
            for hf in range(2):
                nv = max(0, min(16, pos % PAGE + 1 - 16 * hf))
                if nv:
                    halves.extend((pg, h, hf, nv, kvi, hf == (pos % PAGE) // 16, pos % 16 == 0) for h in range(NKV))
    pg_t, hd_t, hf_t, nv_t, kv_t = (torch.tensor([x[j] for x in halves], device=dev) for j in range(5))
    wr = torch.tensor([x[5] for x in halves], device=dev)
    r0 = torch.tensor([x[6] for x in halves], device=dev)
    fidx = (pg_t * NKV + hd_t) * 2 + hf_t
    e_new = ents[fidx].long() & 0xFFFFFFFF
    e_old = inputs["ents0"][fidx].long() & 0xFFFFFFFF
    base16, wb = inputs["kv_base16"], inputs["kv_wb"]
    hb = pool[pg_t, hd_t].view(-1, 2, FMT["HALF"])[torch.arange(len(halves), device=dev), hf_t]
    got = FMT["decode_halves"](hb, e_new, base16[hd_t, kv_t], wb[hd_t, kv_t], spill)
    want = rpool[pg_t, hd_t].view(-1, 2, 16, 128)[torch.arange(len(halves), device=dev), hf_t]
    rmask = torch.arange(16, device=dev)[None, :, None] < nv_t[:, None, None]
    lost = (e_new & 3) == 3
    bad = ((got.view(torch.int16) != want.view(torch.int16)) & rmask).view(len(halves), -1).sum(-1)
    nbad = int(bad[~lost].sum())
    nlost = int(lost.sum())
    # nothing outside the written halves changed
    touched = torch.zeros(pool.shape, dtype=torch.bool, device=dev)
    etouch = torch.zeros(ents.shape, dtype=torch.bool, device=dev)
    for j, x in enumerate(halves):
        if x[5]:
            touched[x[0], x[1], x[2] * FMT["HALF"]:(x[2] + 1) * FMT["HALF"]] = True
            etouch[int(fidx[j])] = True
    nout = int(((pool != inputs["poold0"]) & ~touched).sum())
    nent = int(((ents != inputs["ents0"]) & ~etouch).sum())
    # bitmap bookkeeping
    b0, b1 = _bits(inputs["meta0"]), _bits(meta)
    exp = b0.clone()
    freed = [int(e) >> 16 for e, w, z in zip(e_old.tolist(), wr.tolist(), r0.tolist()) if w and z and (e & 3) == 2]
    if freed:
        exp[torch.tensor(freed, device=dev)] = False
    newS = [(int(eo), int(en)) for eo, en, w in zip(e_old.tolist(), e_new.tolist(), wr.tolist()) if w and (en & 3) == 2]
    alloc = [en >> 16 for eo, en in newS if (eo & 3) != 2 or (en >> 16) != (eo >> 16)]
    keep_s = [en >> 16 for eo, en in newS if (eo & 3) == 2 and (en >> 16) == (eo >> 16)]
    nfresh_bad = int(exp[torch.tensor(alloc, device=dev)].sum()) if alloc else 0   # newly allocated: free (or freed) before
    if alloc:
        exp[torch.tensor(alloc, device=dev)] = True
    nbm = int((exp != b1).sum())
    m = meta[:16].long().tolist()
    # spill slots still owned by others (allocated before and after, not owned by a written half) unchanged
    mine = set(alloc) | set(keep_s) | set(freed)
    oth = (b0 & b1).clone()
    if mine:
        oth[torch.tensor(sorted(mine), device=dev)] = False
    nsp = int(((spill != inputs["spill0"]) & oth[:, None]).sum())
    modes = torch.bincount((e_new[wr] & 3), minlength=4).tolist()
    msg = (f"{bq}/{rq.numel()} q bit mismatches, {nbad} decoded-row mismatches (excl. {nlost} lost halves), {nout} "
           f"pool bytes / {nent} entries / {nsp} foreign spill bytes changed outside, bitmap {nbm} off "
           f"({len(freed)} freed, {len(alloc)} allocated, {nfresh_bad} not free before), meta {m[:7]}; written "
           f"halves P/W/S/lost {modes}")
    ok = bq == 0 and nbad == 0 and nout == 0 and nent == 0 and nsp == 0 and nbm == 0 and nfresh_bad == 0
    ok = ok and m[1] == len(alloc) and m[2] == len(freed)
    ok = ok and m[0] == nlost   # each lost half counted once (no lost halves unless the pool is full)
    if not ok:
        if nbad:
            j = int(torch.nonzero(bad[~lost]).view(-1)[0])
            jj = torch.nonzero(~lost).view(-1)[j]
            msg += f"; first bad half {halves[int(jj)][:5]} entry {int(e_new[jj]):#x} (was {int(e_old[jj]):#x})"
        return False, msg
    return True, "bit-exact: " + msg


def cost(s):
    return V1["cost"](s)
