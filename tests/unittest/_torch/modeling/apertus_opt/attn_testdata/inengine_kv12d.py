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
# Vendored from ApertusBench origin/agent/claude-attn:agents/scripts/t16/inengine_kv12d.py (sha256 325810bc6700).
"""claude-attn t16: the t15 in-engine proof for kv12's dense layout (APERTUS_KV12_LAYOUT=dense, kv12 v2 dense:
6.5 KB slots, P / W / S halves, spill pool). The bf16 mirror keeps TRT-LLM's 64 KB unit per page (unit u of the dense
pool <-> mirror bytes [u * 64 KB, +64 KB)); context rows come from the scratch pool the stock preprocess writes in
dense mode; per-call decodes handle P, W and S halves; whole-cache checks use the reference decoder
(kbench/problems/attn_decode_kv12d/kv12d.py). Reported: spill / conversion counters (kv12.status()).

claude-attn t15: prove kv12 bit-exact inside the engine (eager or CUDA graphs), against a bf16 mirror of the cache.

Stack = t14's mid stack with kv12 in place of fa2_prefill + fds_qkr (+ blkoff_bounded). A bf16 mirror pool (same
size and page addressing as the real pool) is written by the established bf16 paths, next to every kv12 write:
  context:     the stock context preprocess has just written bf16 rows into the real pool; before kv12_ctx_encode
               re-writes those halves packed, their pages are copied into the mirror (= the bf16 path's cache);
  decode:      fused12 (norm + RoPE + encoded append) is shadowed by t13's fused bf16 kernel (fused.py, bit-exact with
               the stock packed_norm + applyBiasRopeUpdateKVCacheV2 over ~10k engine calls) writing the mirror;
  mixed decode: rope_kv12 (RoPE + encoded append on already-normed qkv) is shadowed by qk_rope_kv's independent torch
               reference (RoPE fma emulated in float64) writing the mirror.
Per call, on device (so the same checks are captured into the decode graphs and run on every replay):
  q bits (fused12 / rope_kv12 vs the shadow), the new K and V rows decoded from the packed pool (mode byte, packed
  row + escapes, or raw) vs the mirror rows, and fds12r's output vs fds (bf16, fds_final.py) on the mirror pool with
  the same q, block table, lengths and split count.
Eager calls only: the whole cache of the batch's sequences (every row < length, all heads, K and V) decoded and
compared with the mirror for layers 0, 24 (the escape-heavy K) and 31; after every context encode, the encoded pages
vs the stock bf16 rows; fds12r's output vs the fp32 reference bound (attn_decode's), per batch size, so the b >= 16
switch from XQA to fds is scored too.

  python agents/t15/inengine_kv12.py {eager|graph}
"""
import json
import math
import os
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))  # vendored: _attn_llm (test helpers)
MODE = sys.argv[1] if len(sys.argv) > 1 else "eager"
ENTRY = ("attn_gemm_stack_v4,attn_qk_norm_packed,attn_up_xielu_lut,attn_kv12,attn_gemm_prefill_ws,attn_gemm_dsk,"
         "attn_gemm_dsk_mid,attn_blkoff_bounded")
os.environ.update(TRTLLM_APERTUS_INJECT=ENTRY, TLLM_WORKER_USE_SINGLE_PROCESS="1", TRTLLM_XIELU_CUDA="1",
                  APERTUS_KV12_LAYOUT="dense")
import torch  # noqa: E402

from _attn_llm import KERNELS, TESTDATA, apply  # noqa: E402

apply()
from tensorrt_llm._torch.models.apertus_opt.inject import attn_kv12 as kv12  # noqa: E402
from kbench import cuda  # noqa: E402

U = 2.0 ** -8
UNIT = 53248          # dense page of one layer's K or V
MU = 65536            # mirror (bf16) unit
SLOTB, HALFB = 6656, 3328
assert kv12.DENSE and kv12.UNIT == UNIT
FULL_LAYERS = (0, 24, 31)


def _ns(path):
    text = Path(path).read_text().split("\n_ext = cuda.load(", 1)[0]
    ns = {"__file__": str(path)}
    exec(compile(text, str(path), "exec"), ns)
    return ns


FMT = {"__file__": "kv12d.py"}
exec(compile((TESTDATA / "attn_decode_kv12d/kv12d.py").read_text(), "kv12d.py", "exec"), FMT)
RS = any(k in os.environ.get("APERTUS_KV12_FDS", "kbench/problems/attn_decode_kv12/fds12rt.py") for k in ("fds12rs", "fds12rt"))   # rs numerics (rt = rs)
ns = _ns(TESTDATA / "attn_decode_split/var/fds_final_rs.py" if RS else KERNELS / "attn_decode_split/fds_final.py")
fds_bf16 = cuda.load("attn_fds_rs" if RS else "attn_fds", ns["CUDA_SRC"], ns["CPP_SRC"], ["fds_decode", "fds_smem_bytes"],
                     extra_cuda_cflags=ns["FLAGS"])
ns = _ns(KERNELS / "qk_rope_kv/fused.py")
fused_bf16 = cuda.load("qk_rope_kv_fused", ns["CUDA_SRC"], ns["CPP_SRC"], ns["FUNCTIONS"])
real_fused = kv12._state["fused"]
real_fds = kv12._state["fds"]
st = {"mirror": None, "root": None, "nbytes": 0, "cnt": None, "ws": None}
host = {"calls": {}, "ctx_calls": 0, "ctx_rows": 0, "ctx_bad": 0, "full_checks": 0, "full_rows": 0, "full_bad": 0,
        "fp32": {}, "raw_halves_seen": 0}
NAMES = ["q_bits", "row_bits", "rows", "out_bits", "outs", "calls", "shared_row_bits", "shared_out_bits", "shared_slots",
         "unprefilled_row_bits", "unprefilled_out_bits", "unprefilled_slots"]


def u8(ptr, n):
    class _Raw:
        __cuda_array_interface__ = {"shape": (n,), "typestr": "|u1", "data": (ptr, False), "version": 3,
                                    "strides": None}
    return torch.as_tensor(_Raw(), device="cuda")


def i32(ptr, shape):
    class _Raw:
        __cuda_array_interface__ = {"shape": tuple(shape), "typestr": "<i4", "data": (ptr, False), "version": 3,
                                    "strides": None}
    return torch.as_tensor(_Raw(), device="cuda")


MIRROR_BYTES = int(float(os.environ.get("KV12_MIRROR_GB", "5")) * (1 << 30)) // MU * MU


def ensure_mirror():
    """One fixed-size mirror (allocated eagerly, never moved: CUDA graphs capture its address). TRT-LLM's V2 manager
    grows its pool in place, so the mirror covers the pool's maximum at this memory fraction; outgrowing it raises."""
    root, need = kv12._state["flags_key"], (kv12._state["bound_units"] + 64) * MU
    if st["root"] != root:
        if torch.cuda.is_current_stream_capturing():
            raise RuntimeError("mirror must be allocated eagerly")
        if st["root"] is not None:
            raise RuntimeError("KV pool root moved after the mirror was allocated")
        st["mirror"] = torch.zeros(max(MIRROR_BYTES, need), dtype=torch.uint8, device="cuda")
        st["root"], st["nbytes"] = root, st["mirror"].numel()
        st["real"] = u8(root, st["nbytes"] // MU * UNIT)
        st["ents"] = kv12._state["flags"].view(torch.int32)
        st["spill"] = kv12._state["spill"]
        st["enc"] = torch.zeros(st["nbytes"] // MU, dtype=torch.bool, device="cuda")   # units a context encode wrote
        if st["cnt"] is None:
            st["cnt"] = torch.zeros(len(NAMES), dtype=torch.int64, device="cuda")
    if need > st["nbytes"]:
        raise RuntimeError(f"KV pool outgrew the fixed mirror ({need} > {st['nbytes']} bytes): raise KV12_MIRROR_GB")
    return st["mirror"]


def mptr(pool_ptr):
    return st["mirror"].data_ptr() + (pool_ptr - st["root"]) // UNIT * MU


def decode_rows(half_off, rih, ent, base, wb):
    """Decode one row per (n) from the dense pool: half_off [n] byte offsets of the halves, rih [n], ent [n] side-table
    entries, base / wb [n] -> int16 [n, 128]. Tensor ops only (capturable): P (packed + escapes), W (hi bits), S."""
    real = st["real"]
    n = half_off.numel()
    dev = half_off.device
    rowb = real[(half_off + rih * 192)[:, None] + torch.arange(192, device=dev)].int()
    a, nb = rowb[:, :128], rowb[:, 128:]
    nib = torch.stack([nb & 0xF, nb >> 4], -1).view(-1, 128)
    x = real[(half_off + 3072)[:, None] + torch.arange(256, device=dev)].long()             # [n, 256]
    hbyte = x.view(n, 16, 16).gather(1, rih.view(n, 1, 1).expand(n, 1, 16)).view(n, 16)
    hb = ((hbyte[:, :, None] >> torch.arange(8, device=dev)) & 1).view(n, 128).int()
    e32 = ent.long() & 0xFFFFFFFF
    mode = e32 & 3
    code = nib | (hb << 4)
    ew = torch.where(code == 0, 0, code + wb[:, None])
    ep = nib + base[:, None]
    ex = torch.where((mode == 1)[:, None], ew, ep)
    bits = (((a & 0x80) << 8) | (ex << 7) | (a & 0x7F)).long()
    xw = x.view(n, 64, 4)
    words = xw[..., 0] | (xw[..., 1] << 8) | (xw[..., 2] << 16) | (xw[..., 3] << 24)
    cnt = torch.where((mode == 0) | (mode == 3), torch.clamp(words[:, 0], max=63), 0)
    e1 = words[:, 1:]
    valid = (torch.arange(1, 64, device=dev)[None] <= cnt[:, None]) & (((e1 & 0x7FF) >> 7) == rih[:, None])
    bits = torch.cat([bits, torch.zeros_like(bits[:, :1])], 1)
    bits = bits.scatter(1, torch.where(valid, e1 & 127, 128), torch.where(valid, (e1 >> 16) & 0xFFFF, 0))[:, :128]
    slot = torch.clamp((e32 >> 16) & 0xFFFF, max=kv12.NSPILL - 1)
    spb = st["spill"][(slot * 4096 + rih * 256)[:, None] + torch.arange(256, device=dev)].view(n, 128, 2).long()
    spv = spb[..., 0] | (spb[..., 1] << 8)
    out = torch.where((mode == 2)[:, None], spv, bits)
    return torch.where(out >= 32768, out - 65536, out)


def prefilled_slots(B, bt, pool_ptr):
    """[B] bool: the sequence's first K page was written by a context encode (warmup dummies decode KV that no
    context ever wrote: their halves hold uninitialised bytes, so packed and bf16 garbage differ)."""
    unit0 = (pool_ptr - st["root"]) // UNIT
    return st["enc"][unit0 + (bt[:B, 0, 0].long() & 0x7FFFFFFF)]


def unique_slots(B, seq_lens, bt):
    """[B] bool: the slot's current K page is not shared with another slot of the batch. TRT-LLM pads CUDA-graph
    batches with ONE dummy request repeated in every padding slot, whose concurrent appends race on the dummy's own
    escape list (harmless: the dummy's pages only, counts clamped, outputs discarded); real sequences never share."""
    pos = seq_lens[:B].long() - 1
    page = bt[torch.arange(B, device="cuda"), 0, pos >> 5].long() & 0x7FFFFFFF
    return (page[:, None] == page[None, :]).sum(1) == 1


def check_new_rows(B, seq_lens, bt_ptr, maxp, pool_ptr, base_dev):
    """New K and V row of every sequence in this call, decoded from the real pool vs the mirror (capturable).
    Returns (mismatches in unique slots, mismatches in shared (padding) slots)."""
    bt = i32(bt_ptr, (B, 2, maxp))
    pos = seq_lens[:B].long() - 1
    unit0 = (pool_ptr - st["root"]) // UNIT
    ar = torch.arange(B, device="cuda")
    hs = torch.arange(8, device="cuda")
    uq0 = unique_slots(B, seq_lens, bt)
    pf0 = prefilled_slots(B, bt, pool_ptr)
    uq = (uq0 & pf0).repeat_interleave(8)
    unp = (uq0 & ~pf0).repeat_interleave(8)
    sh = (~uq0).repeat_interleave(8)
    tot = 0
    shr = 0
    unpf = 0
    for kv in (0, 1):
        page = (bt[ar, kv, pos >> 5].long() & 0x7FFFFFFF)
        unit = unit0 + page                                                          # [B]
        p = pos[:, None].expand(B, 8).reshape(-1)
        hf, rih = (p >> 4) & 1, p & 15
        half = (unit[:, None] * UNIT + hs[None] * SLOTB).reshape(-1) + hf * HALFB      # [B*8]
        fidx = (unit[:, None] * 16 + hs[None] * 2).reshape(-1) + hf
        bs = base_dev[:16].view(8, 2)[:, kv].long().repeat(B)
        wbs = base_dev[16:].view(8, 2)[:, kv].long().repeat(B)
        dec = decode_rows(half, rih, st["ents"][fidx], bs, wbs)
        mslot = (unit[:, None] * MU + hs[None] * 8192).reshape(-1)
        mb = st["mirror"][(mslot + (p & 31) * 256)[:, None] + torch.arange(256, device="cuda")].view(-1, 128, 2).long()
        ref = mb[..., 0] | (mb[..., 1] << 8)
        ref = torch.where(ref >= 32768, ref - 65536, ref)
        bad = (dec != ref).sum(1)
        tot = tot + (bad * uq).sum()
        shr = shr + (bad * sh).sum()
        unpf = unpf + (bad * unp).sum()
    return tot, shr, unpf


def decode_pages(units, base_dev, kv):
    """Whole pages (all 8 heads, both halves) of the dense pool -> int16 [n, 8, 32, 128], reference decoder (eager)."""
    n = units.numel()
    dev = units.device
    off = (units[:, None] * UNIT + torch.arange(8 * 2, device=dev)[None] * HALFB).reshape(-1)
    hb = st["real"][off[:, None] + torch.arange(HALFB, device=dev)]                       # [n*16, 3328]
    fidx = (units[:, None] * 16 + torch.arange(16, device=dev)[None]).reshape(-1)
    ent = st["ents"][fidx]
    bs = base_dev[:16].view(8, 2)[:, kv].long().repeat_interleave(2).repeat(n)
    wbs = base_dev[16:].view(8, 2)[:, kv].long().repeat_interleave(2).repeat(n)
    d = FMT["decode_halves"](hb, ent, bs, wbs, st["spill"].view(-1, 4096))
    host["w_halves_seen"] = host.get("w_halves_seen", 0) + int(((ent.long() & 3) == 1).sum())
    host["s_halves_seen"] = host.get("s_halves_seen", 0) + int(((ent.long() & 3) == 2).sum())
    return d.view(torch.int16).view(n, 8, 32, 128)


def full_check(bt, lens, pool_ptr, base_dev):
    """Every row < length of every sequence, all heads, K and V: real (decoded) vs mirror. Returns (rows, bad)."""
    unit0 = (pool_ptr - st["root"]) // UNIT
    rows = bad = 0
    cur = [int(bt[i, 0, (n - 1) // 32]) & 0x7FFFFFFF for i, n in enumerate(lens)]
    keep = [i for i, p in enumerate(cur) if cur.count(p) == 1]     # skip repeated padding dummies (see unique_slots)
    host["full_skipped_shared"] = host.get("full_skipped_shared", 0) + len(lens) - len(keep)
    pre = [bool(st["enc"][unit0 + (int(bt[i, 0, 0]) & 0x7FFFFFFF)]) for i in keep]
    host["full_skipped_unprefilled"] = host.get("full_skipped_unprefilled", 0) + pre.count(False)
    keep = [i for i, p in zip(keep, pre) if p][:int(os.environ.get("KV12_FULL_MAXSEQ", "8"))]   # bounded cost
    if not keep:
        return 0, 0
    for kv in (0, 1):
        pages, valid = [], []
        for i, n in ((i, lens[i]) for i in keep):
            npg = -(-n // 32)
            pages.append(bt[i, kv, :npg].long() & 0x7FFFFFFF)
            v = torch.zeros(npg, 32, dtype=torch.bool, device="cuda")
            v.view(-1)[:n] = True
            valid.append(v)
        pg = torch.cat(pages)
        vm = torch.cat(valid)                                                        # [P, 32]
        if (int(pg.max()) + unit0) * MU >= st["nbytes"] or int(pg.min()) < 0:
            raise RuntimeError(f"checker: page ids [{int(pg.min())}, {int(pg.max())}] + unit0 {unit0} vs table "
                               f"{kv12._state['units']}, lens {lens[:8]}")
        dec = decode_pages(unit0 + pg, base_dev, kv).long()
        mslot = ((unit0 + pg)[:, None] * MU + torch.arange(8, device="cuda")[None] * 8192).reshape(-1)
        mb = st["mirror"][mslot[:, None] + torch.arange(8192, device="cuda")].view(-1, 8, 32, 128, 2).long()
        ref = mb[..., 0] | (mb[..., 1] << 8)
        ref = torch.where(ref >= 32768, ref - 65536, ref)
        diff = (dec != ref) & vm[:, None, :, None]
        bad += int(diff.sum())
        rows += int(vm.sum()) * 8
    return rows, bad


def fp32_score(q, mirror_ptr, bt, lens, out):
    class _Raw:
        __cuda_array_interface__ = {"shape": (1 << 20, 8, 32, 128), "typestr": "<i2",
                                    "data": (mirror_ptr, False), "version": 3, "strides": None}
    pool = torch.as_tensor(_Raw(), device="cuda").view(torch.bfloat16)
    worst, nbad, rms = 0.0, 0, 0.0
    for i, n in enumerate(lens):
        npg = -(-n // 32)
        k = pool[(bt[i, 0, :npg] & 0x7FFFFFFF).long()].permute(1, 0, 2, 3).reshape(8, -1, 128)[:, :n].float()
        v = pool[(bt[i, 1, :npg] & 0x7FFFFFFF).long()].permute(1, 0, 2, 3).reshape(8, -1, 128)[:, :n].float()
        qi = q[i].float().view(8, 4, 128)
        p = torch.softmax(torch.einsum("hgd,hnd->hgn", qi, k) / math.sqrt(128), dim=-1)
        o = torch.einsum("hgn,hnd->hgd", p, v)
        d1 = torch.einsum("hgn,hgnd->hgd", p, (v.unsqueeze(1) - o.unsqueeze(2)).abs()) if n <= 4096 else None
        if d1 is None:
            continue
        ab = d1 + torch.einsum("hgn,hnd->hgd", p, v.abs())
        x = out[i].float().view(8, 4, 128)
        err = (x - o).abs()
        tol = 2 * U * o.abs() + 1.25 * U * ab + 1e-6
        worst = max(worst, float((err / tol).max()))
        nbad += int((err > tol).sum())
        rms = max(rms, float(((x - o) / (U * (o.abs() + ab) + 1e-12)).pow(2).mean().sqrt()))
    return worst, nbad, rms


class Fused:
    def __getattr__(self, name):
        return getattr(real_fused, name)

    def fused12_into(self, qkv, q_out, qw, kw, eps, table, seq_lens, bt_ptr, maxp, pool_ptr, base, flags_ptr,
                     spill_ptr, meta_ptr, nspill, pdl, warps):
        real_fused.fused12_into(qkv, q_out, qw, kw, eps, table, seq_lens, bt_ptr, maxp, pool_ptr, base, flags_ptr,
                                spill_ptr, meta_ptr, nspill, pdl, warps)
        ensure_mirror()
        B = qkv.shape[0]
        q_ref = torch.empty_like(q_out)
        fused_bf16.fused_into(qkv, q_ref, qw, kw, eps, table, seq_lens, bt_ptr, maxp, mptr(pool_ptr), False, 4)
        c = st["cnt"]
        c[0] += (q_out.view(torch.int16) != q_ref.view(torch.int16)).sum()
        good, shared, unpf = check_new_rows(B, seq_lens, bt_ptr, maxp, pool_ptr, base)
        c[1] += good
        c[6] += shared
        c[9] += unpf
        c[2] += B * 16

    def rope_kv12_into(self, qkv, q_out, table, seq_lens, bt_ptr, maxp, pool_ptr, base, flags_ptr, spill_ptr,
                       meta_ptr, nspill, pdl):
        real_fused.rope_kv12_into(qkv, q_out, table, seq_lens, bt_ptr, maxp, pool_ptr, base, flags_ptr, spill_ptr,
                                  meta_ptr, nspill, pdl)
        if torch.cuda.is_current_stream_capturing():
            raise RuntimeError("rope_kv12 (mixed batches) is never expected inside a CUDA graph")
        ensure_mirror()
        B = qkv.shape[0]
        pos = seq_lens[:B].long() - 1
        x = qkv.view(B, 48, 128)
        q_ref = rope(x[:, :32], table, pos)
        k_ref = rope(x[:, 32:40], table, pos)
        bt = i32(bt_ptr, (B, 2, maxp))
        unit0 = (pool_ptr - st["root"]) // UNIT
        mir = st["mirror"]
        ar = torch.arange(B, device="cuda")
        for kv, rows in ((0, k_ref), (1, x[:, 40:48])):
            page = bt[ar, kv, pos >> 5].long() & 0x7FFFFFFF
            off = ((unit0 + page)[:, None] * MU + torch.arange(8, device="cuda")[None] * 8192 + (pos & 31)[:, None] * 256)
            mir[off.reshape(-1)[:, None] + torch.arange(256, device="cuda")] = \
                rows.contiguous().view(torch.uint8).view(-1, 256)
        c = st["cnt"]
        c[0] += (q_out.view(torch.int16) != q_ref.view(torch.int16)).sum()
        good, shared, unpf = check_new_rows(B, seq_lens, bt_ptr, maxp, pool_ptr, base)
        c[1] += good
        c[6] += shared
        c[9] += unpf
        c[2] += B * 16

    def kv12_ctx_encode_into(self, qkv, jobs, cu, bt_ptr, maxp, pool_ptr, base, flags_ptr, spill_ptr, meta_ptr, nspill):
        ensure_mirror()
        cul = cu.tolist()
        lens = [b - a for a, b in zip(cul, cul[1:])]
        nc = len(lens)
        bt = i32(bt_ptr, (nc, 2, maxp))
        unit0 = (pool_ptr - st["root"]) // UNIT
        key, (soffs, sptrs, _) = kv12._state["scratch_step"]
        key = key[0] if any(key[1]) is False else None   # vendored: t19 keys (lens, prefix); unchunked only
        if key is None or list(key) != lens:
            raise RuntimeError("checker: scratch step does not match this context call")
        scratch = kv12._state["scratch"]
        units = []
        for i, n in enumerate(lens):
            npg = -(-n // 32)
            for kv in (0, 1):
                u = unit0 + (bt[i, kv, :npg].long() & 0x7FFFFFFF)
                sp = soffs[0, i, kv, :npg].long()
                if int(u.max()) * MU >= st["nbytes"] or int(u.min()) < 0:
                    raise RuntimeError(f"checker: units [{int(u.min())}, {int(u.max())}] vs mirror {st['nbytes']}")
                # the stock bf16 rows (= the bf16 path's cache) from the scratch pool the preprocess just wrote
                st["mirror"][(u[:, None] * MU + torch.arange(MU, device="cuda")[None]).reshape(-1)] = \
                    scratch[(sp[:, None] * MU + torch.arange(MU, device="cuda")[None]).reshape(-1)]
                units.append(u)
        units = torch.cat(units)
        st["enc"][units] = True
        real_fused.kv12_ctx_encode_into(qkv, jobs, cu, bt_ptr, maxp, pool_ptr, base, flags_ptr, spill_ptr, meta_ptr,
                                        nspill)
        r, b = full_check(bt, lens, pool_ptr, base)
        host["ctx_calls"] += 1
        host["ctx_rows"] += r
        host["ctx_bad"] += b
        # the encoder's source (post-RoPE K/V in the qkv buffer) equals the stock rows
        x = qkv.view(-1, 48, 128)
        for i, n in enumerate(lens):
            for kv in (0, 1):
                npg = -(-n // 32)
                pg = unit0 + (bt[i, kv, :npg].long() & 0x7FFFFFFF)
                mb = st["mirror"][(pg[:, None] * MU + torch.arange(MU, device="cuda")[None]).reshape(-1)]
                m = mb.view(npg, 8, 32, 128, 2)
                rows = m.permute(1, 0, 2, 3, 4).reshape(8, npg * 32, 256)[:, :n]
                src = x[cul[i]:cul[i] + n, 32 + 8 * kv:40 + 8 * kv].permute(1, 0, 2).contiguous().view(torch.uint8)
                host["ctx_bad"] += int((rows.reshape(8, n, 256) != src.view(8, n, 256)).sum())


def rope(n, table, pos):
    """qk_rope_kv's reference RoPE (TRT-LLM fma(x, cos, s * pair), emulated in float64)."""
    x = n.float()
    pair = torch.cat([x[..., 64:], x[..., :64]], dim=-1)
    cs = table.view(-1, 64, 2)[pos]
    cos = torch.cat([cs[..., 0], cs[..., 0]], dim=-1)[:, None, :]
    sin = torch.cat([-cs[..., 1], cs[..., 1]], dim=-1)[:, None, :]
    s = (sin * pair).double()
    return (x.double() * cos.double() + s).float().to(torch.bfloat16)


class Fds:
    def __getattr__(self, name):
        return getattr(real_fds, name)

    def fds_decode(self, q, pool_ptr, base, flags_ptr, spill_ptr, nspill, bt, seq_lens, out, ws_o, ws_ml, ctr, S, minp,
                   pdl, bal):
        real_fds.fds_decode(q, pool_ptr, base, flags_ptr, spill_ptr, nspill, bt, seq_lens, out, ws_o, ws_ml, ctr, S,
                            minp, pdl, bal)
        ensure_mirror()
        if st["ws"] is None:
            st["ws"] = (torch.empty(1 << 21, dtype=torch.float32, device="cuda"),   # t17: TARGET 512 -> B*S <= ~384
                        torch.empty(1 << 16, dtype=torch.float32, device="cuda"),
                        torch.zeros(4096, dtype=torch.int32, device="cuda"))
        w = st["ws"]
        ref = torch.empty_like(out)
        fds_bf16.fds_decode(q, mptr(pool_ptr), bt, seq_lens, ref, w[0], w[1], w[2], S, minp, False, bal)
        c = st["cnt"]
        B = q.shape[0]
        uq0 = unique_slots(B, seq_lens, bt)
        pf0 = prefilled_slots(B, bt, pool_ptr)
        bad = (out.view(torch.int16) != ref.view(torch.int16)).view(B, -1).sum(1)
        c[3] += (bad * (uq0 & pf0)).sum()
        c[7] += (bad * ~uq0).sum()
        c[8] += (~uq0).sum()
        c[10] += (bad * (uq0 & ~pf0)).sum()
        c[11] += (uq0 & ~pf0).sum()
        c[4] += out.numel()
        c[5] += 1
        if torch.cuda.is_current_stream_capturing():
            return
        lens = seq_lens[:B].tolist()
        h = host["calls"].setdefault(B, {"eager_calls": 0, "max_len": 0})
        h["eager_calls"] += 1
        h["max_len"] = max(h["max_len"], max(lens))
        layer = next((l for l in range(32) if kv12._state["base_dev"][l].data_ptr() == base.data_ptr()), -1)
        if layer in FULL_LAYERS:
            r, b = full_check(bt, lens, pool_ptr, base)
            host["full_checks"] += 1
            host["full_rows"] += r
            host["full_bad"] += b
            if layer == 0 and max(lens) <= 4096:
                f = host["fp32"].setdefault(B, {"calls": 0, "worst": 0.0, "bad": 0, "rms_max": 0.0})
                wst, nb, rms = fp32_score(q, mptr(pool_ptr), bt, lens, out)
                f["calls"] += 1
                f["worst"] = max(f["worst"], wst)
                f["bad"] += nb
                f["rms_max"] = max(f["rms_max"], rms)


kv12._state["fused"] = Fused()
kv12._state["fds"] = Fds()

from _attn_llm import build_llm, load_config  # noqa: E402  (vendored: was apertus_bench.e2e)
from tensorrt_llm import SamplingParams  # noqa: E402

cfg = load_config("configs/t11_mid.yaml")
PRESSURE = len(sys.argv) > 2 and sys.argv[2] == "pressure"   # args: MODE [pressure FRACTION]
cfg["engine"].update(cuda_graphs=MODE == "graph", free_gpu_memory_fraction=float(sys.argv[3]) if PRESSURE else 0.22,
                     kv_cache={"host_cache_size": 0})
llm = build_llm(cfg)
torch.cuda.synchronize()
warm = {"device": dict(zip(NAMES, st["cnt"].tolist())) if st["cnt"] is not None else {},
        "ctx_bad": host["ctx_bad"], "full_bad": host["full_bad"], "mirror_bytes": st["nbytes"]}
print(json.dumps({"after_warmup": warm}), flush=True)
random.seed(0)
waves = [(b, [1024] * b) for b in (1, 2, 3, 4, 8)]
waves += [(1, [8000]), (4, [4000] * 4), (8, [8000] + [500] * 7), (3, [31, 32, 33]), (6, [15, 16, 17, 47, 48, 49]),
          (5, [1, 100, 1000, 257, 4097]), (16, [700] * 16), (24, [300 + 37 * i for i in range(24)]),
          (40, [200] * 40), (64, [129] * 64), (12, [random.randint(1, 3000) for _ in range(12)]),
          (12, [4000] * 12)]   # t16: more KV than the pool holds at this memory fraction (preemption, page recycling)
if PRESSURE:   # t16: several times the KV the pool holds: MAX_UTILIZATION preempts and re-prefills (pages recycled)
    waves = [(12, [4000] * 12), (24, [2000] * 24), (16, [3000 + 100 * i for i in range(16)])]
sp = SamplingParams(max_tokens=64 if PRESSURE else 19, temperature=0, ignore_eos=True, detokenize=False)
prompt_tokens = 0


def counters():
    return dict(zip(NAMES, st["cnt"].tolist())) if st["cnt"] is not None else {}


for b, lens in waves:
    prompts = [[random.randint(1000, 120000) for _ in range(n)] for n in lens]
    prompt_tokens += sum(lens)
    llm.generate(prompts, sampling_params=sp, use_tqdm=False)
    torch.cuda.synchronize()
    print(json.dumps({"wave": f"b{b} lens {lens[:4]}", "device": counters(), "ctx_bad": host["ctx_bad"],
                      "full_bad": host["full_bad"]}), flush=True)
c = counters()
# Verdict on real traffic only: counters accumulated after build_llm returned (TRT-LLM's warmup decodes dummy requests
# created with add_dummy_requests(is_gen=True): KV allocated but never written, so packed and bf16 garbage differ;
# their writes stay inside their own slots and their outputs are discarded). Warmup counters are reported.
wd = warm["device"]
delta = {k: c.get(k, 0) - wd.get(k, 0) for k in NAMES}
real_bad = (delta["q_bits"] + delta["row_bits"] + delta["out_bits"] + delta["unprefilled_row_bits"]
            + delta["unprefilled_out_bits"] + (host["ctx_bad"] - warm["ctx_bad"]) + (host["full_bad"] - warm["full_bad"]))
fp_bad = sum(f["bad"] for f in host["fp32"].values())
print(json.dumps({"mode": MODE, "device": c, "host": host, "status": kv12.status()}), flush=True)
st_ = kv12.status()
print(json.dumps({"pressure": PRESSURE, "prompt_tokens_submitted": prompt_tokens,
                  "context_tokens_encoded_per_layer": st_["ctx_tokens"] // 32, "spill": st_["spill_meta"]}), flush=True)
print(json.dumps({"real_traffic_delta": delta, "ctx_bad": host["ctx_bad"] - warm["ctx_bad"],
                  "full_bad": host["full_bad"] - warm["full_bad"], "warmup": warm}), flush=True)
print(json.dumps({"verdict": "BIT-EXACT" if real_bad == 0 and delta["calls"] > 0 and host["ctx_calls"] > 0 else "FAIL",
                  "scope": "real traffic (after warmup)", "fp32_bound": "PASS" if fp_bad == 0 else f"{fp_bad} over"}),
      flush=True)
llm.shutdown()
