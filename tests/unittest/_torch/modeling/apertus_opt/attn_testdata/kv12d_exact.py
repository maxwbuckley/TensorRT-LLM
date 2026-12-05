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
# Vendored from ApertusBench origin/agent/claude-attn:agents/scripts/t16/kv12d_exact.py (sha256 a3ebd734d3ef).
"""t16: bit-exactness of the dense kv12 v2 kernels (GPU: kbench submit-script . agents/scripts/t16/kv12d_exact.py).

1. Reader: fds12d on the dense pool == fds_bf16_rs (same kernel family, bf16 pool) bit for bit, on every TEST and
   SHAPE of attn_decode_kv12d (P / W / S halves, raw-heavy and all-escape data); the torch encoder round-trips.
2. Writers in sequence: sequences are prefilled by kv12_ctx_encode (whole halves) and then grown by fused12d decode
   appends (one row per step, QK-norm + RoPE in the kernel) for many steps; data kinds per sequence drive halves
   through P -> W, P -> S, W -> S and S appends; after every step every valid row of every sequence (all heads, K
   and V) is decoded with the reference decoder and compared with a bf16 mirror written by the reference
   (qk_rope_kv's flashinfer norm + f64-emulated RoPE); the reader runs on the live pool every few steps and must
   equal fds_bf16_rs on the mirror; the spill bitmap must equal the set of slots the S entries own, and recycled
   pages (sequences restart on pages with stale S entries) must free their slots.
3. The kv12d.py copies in both problem directories are identical.
"""
import hashlib
import json
import math
import sys
from pathlib import Path

import torch

import os  # noqa: E402  (vendored: references in this directory, kernels from the package)

from tensorrt_llm._torch.models.apertus_opt import _jit  # noqa: E402
from tensorrt_llm._torch.models.apertus_opt.paths import KERNELS_DIR  # noqa: E402

_jit.install_kbench_alias()
PR = Path(__file__).resolve().parent / "attn_decode_kv12d"
PW = Path(__file__).resolve().parent / "qk_rope_kv12d"
KR = KERNELS_DIR / "attn" / "attn_decode_kv12d"
KW = KERNELS_DIR / "attn" / "qk_rope_kv12d"
READER = os.environ.get("KV12D_READER", "fds12d_t512.py")   # the engine's reader (t16 checked fds12d.py, TARGET 256)


def load(path, name):
    ns = {"__file__": str(path), "__name__": name}
    exec(compile(Path(path).read_text(), str(path), "exec"), ns)
    return ns


ok = True
def _body(path):   # vendored: each copy carries its own provenance line; compare the code below it
    return path.read_bytes().split(b"\n", 16)[-1]


h1 = hashlib.sha256(_body(PR / "kv12d.py")).hexdigest()
h2 = hashlib.sha256(_body(PW / "kv12d.py")).hexdigest()
print(json.dumps({"kv12d.py copies identical": h1 == h2, "sha": h1[:12]}), flush=True)
ok &= h1 == h2

prob = load(PR / "problem.py", "prob")
FMT = prob["FMT"]
fds_d = load(KR / READER, "fds12d")
fds_b = load(PR / "fds_bf16_rs.py", "fds_bf16_rs")
fds_b["TARGET"] = fds_d["TARGET"]   # vendored: the readers differ only in this host-side split target

# ---------------------------------------------------------------- 1. reader
for sh in prob["TESTS"] + prob["SHAPES"]:
    inp = prob["make_inputs"](sh, 11)
    nl = inp["kv_pools"].shape[0]
    b = inp["kv_d_base"].view(nl, 2, 8, 2)
    dec = FMT["decode_pool"](inp["kv_d"], inp["kv_d_ents"], b[:, 0], b[:, 1], inp["kv_d_spill"])
    rt = torch.equal(dec.view(torch.int16), inp["kv_pools"].view(torch.int16))
    modes = torch.bincount((inp["kv_d_ents"].long() & 3).view(-1), minlength=4).tolist()
    oa = fds_b["kernel_fn"](inp)
    ob = fds_d["kernel_fn"](inp)
    torch.cuda.synchronize()
    same = torch.equal(oa.view(torch.int16), ob.view(torch.int16))
    ok &= rt and same
    print(json.dumps({"reader": sh["name"], "roundtrip": rt, "fds12d == fds_bf16_rs": same,
                      "halves P/W/S/lost": modes}), flush=True)
    del inp, dec, oa, ob
    torch.cuda.empty_cache()

# ---------------------------------------------------------------- 2. writers in sequence
W = load(KW / "fused12d.py", "fused12d")["_ext"]
wprob = load(PW / "problem.py", "wprob")
st = wprob["setup"]()
NKV, MAXP, NS = 8, 288, 8192
ref = wprob["V1"]["reference"]


def kinds_data(kind, x, gc):
    """x [n, 128] fp32 rows of one K or V head block; per-kind outliers."""
    if kind in ("wide", "spill"):
        m = torch.rand(x.shape, device="cuda", generator=gc) < 0.06
        f = torch.where(torch.rand(x.shape, device="cuda", generator=gc) < 0.5, 64.0, 1.0 / 64)
        x = torch.where(m, x * f, x)
    if kind == "spill":
        r = torch.rand(x.shape[0], device="cuda", generator=gc) < 0.04
        x[r, 5] = 2.0 ** -60
        x[r, 69] = 2.0 ** -60
    if kind == "zeros":
        x = torch.where(torch.rand(x.shape, device="cuda", generator=gc) < 0.05, 0.0, x)
    return x


def run_sequence_test(seed, kinds, ctx_lens, steps, recycle):
    g = torch.Generator().manual_seed(seed)
    gc = torch.Generator(device="cuda").manual_seed(seed)
    b = len(ctx_lens)
    npg_seq = MAXP
    total_pages = 2 * b * 40 + 16
    perm = torch.randperm(total_pages, generator=g).tolist()
    pt = torch.zeros(b, 2, MAXP, dtype=torch.int32)
    for i in range(b):
        for kv in range(2):
            for j in range(40):
                pt[i, kv, j] = perm.pop()
    pt = pt.cuda()
    pool = torch.randint(0, 256, (total_pages, NKV, FMT["SLOT"]), device="cuda", generator=gc,
                         dtype=torch.int32).to(torch.uint8)
    ents = torch.zeros(total_pages * 16, dtype=torch.int32, device="cuda")
    spill = torch.randint(0, 256, (NS, 4096), device="cuda", generator=gc, dtype=torch.int32).to(torch.uint8)
    meta = torch.zeros(16 + NS // 32, dtype=torch.int32, device="cuda")
    mirror = torch.zeros(total_pages, NKV, 32, 128, dtype=torch.bfloat16, device="cuda")
    # W bases: wide enough for the normal data and the 2^+-6 outliers (top = 2^9), P bases at N(0, 1)'s mode
    base = torch.cat([torch.full((16,), 113, dtype=torch.int32), torch.full((16,), 127 + 9 - 31, dtype=torch.int32)]).cuda()
    stats = {"steps": 0, "rows_checked": 0, "bad": 0, "reader_calls": 0, "reader_bad": 0, "bitmap_bad": 0}

    def write_mirror_ctx(qkv, cu):
        for i, n in enumerate(ctx_lens):
            for kv in range(2):
                rows = qkv[cu[i]:cu[i] + n, 4096 + 1024 * kv:5120 + 1024 * kv].view(n, NKV, 128)
                for t in range(n):
                    mirror[int(pt[i, kv, t // 32]), :, t % 32] = rows[t]

    # context
    T = sum(ctx_lens)
    x = torch.randn(T, 6144, device="cuda", generator=gc)
    cu = [0]
    for n in ctx_lens:
        cu.append(cu[-1] + n)
    for i, n in enumerate(ctx_lens):
        for kv in range(2):
            blk = x[cu[i]:cu[i] + n, 4096 + 1024 * kv:5120 + 1024 * kv].reshape(-1, 128)
            x[cu[i]:cu[i] + n, 4096 + 1024 * kv:5120 + 1024 * kv] = kinds_data(kinds[i], blk.clone(), gc).view(n, 1024)
        if kinds[i] == "bits":
            x[cu[i]:cu[i] + n, 5120:] = torch.randint(-32768, 32768, (n, 1024), device="cuda", generator=gc,
                                                      dtype=torch.int32).to(torch.int16).view(torch.bfloat16).float()
    qkv = x.to(torch.bfloat16)
    if any(k == "bits" for k in kinds):
        for i, n in enumerate(ctx_lens):
            if kinds[i] == "bits":
                qkv[cu[i]:cu[i] + n, 5120:] = torch.randint(-32768, 32768, (n, 1024), device="cuda", generator=gc,
                                                            dtype=torch.int32).to(torch.int16).view(torch.bfloat16)
    jobs = torch.tensor([(i, h) for i, n in enumerate(ctx_lens) for h in range(-(-n // 16))], dtype=torch.int32,
                        device="cuda")
    cu_t = torch.tensor(cu, dtype=torch.int32, device="cuda")
    W.ctx_run(qkv, jobs, cu_t, pt, pool, base, ents, spill, meta)
    write_mirror_ctx(qkv, cu)
    lens = list(ctx_lens)
    qw = (1 + 0.2 * torch.randn(128, device="cuda", generator=gc)).to(torch.bfloat16)
    kw = (1 + 0.2 * torch.randn(128, device="cuda", generator=gc)).to(torch.bfloat16)

    def check_all():
        bad = rows = 0
        for i, n in enumerate(lens):
            npg = -(-n // 32)
            for kv in range(2):
                pages = pt[i, kv, :npg].long()
                hidx = ((pages[:, None] * NKV + torch.arange(NKV, device="cuda")[None]) * 2)[..., None] \
                    + torch.arange(2, device="cuda")
                hb = pool[pages].view(npg, NKV, 2, FMT["HALF"]).reshape(-1, FMT["HALF"])
                e = ents[hidx.reshape(-1)]
                bs = base[torch.arange(NKV, device="cuda") * 2 + kv].repeat_interleave(2).repeat(npg)
                wbs = base[16 + torch.arange(NKV, device="cuda") * 2 + kv].repeat_interleave(2).repeat(npg)
                d = FMT["decode_halves"](hb, e, bs, wbs, spill).view(npg, NKV, 32, 128)
                want = mirror[pages]
                valid = (torch.arange(npg * 32, device="cuda") < n).view(npg, 1, 32, 1)
                bad += int(((d.view(torch.int16) != want.view(torch.int16)) & valid).sum())
                rows += n * NKV
        return bad, rows

    def bitmap_ok():
        e = ents.long() & 0xFFFFFFFF
        own = (e[(e & 3) == 2] >> 16)
        want = torch.zeros(NS, dtype=torch.bool, device="cuda")
        want[own] = True
        w = meta[16:].long() & 0xFFFFFFFF
        have = ((w[:, None] >> torch.arange(32, device="cuda")) & 1).bool().view(-1)
        return int((want != have).sum()) + int(own.numel() - torch.unique(own).numel())

    bad, rows = check_all()
    stats["bad"] += bad
    stats["rows_checked"] += rows
    stats["bitmap_bad"] += bitmap_ok()
    ws = (torch.empty(16 << 20, dtype=torch.float32, device="cuda"), torch.empty(1 << 18, dtype=torch.float32,
          device="cuda"), torch.zeros(1 << 14, dtype=torch.int32, device="cuda"))
    for step in range(steps):
        lens = [n + 1 for n in lens]
        q = torch.randn(b, 6144, device="cuda", generator=gc).mul_(2.0)
        for i in range(b):
            for kv in range(2):
                blk = q[i, 4096 + 1024 * kv:5120 + 1024 * kv].view(NKV, 128)
                q[i, 4096 + 1024 * kv:5120 + 1024 * kv] = kinds_data(kinds[i], blk.clone(), gc).view(-1)
        q = q.to(torch.bfloat16)
        for i in range(b):
            if kinds[i] == "bits":
                q[i, 5120:] = torch.randint(-32768, 32768, (1024,), device="cuda", generator=gc,
                                            dtype=torch.int32).to(torch.int16).view(torch.bfloat16)
        sl = torch.tensor(lens, dtype=torch.int32, device="cuda")
        inp = {"qkv": q, "qw": qw, "kw": kw, "eps": st["eps"], "table": st["table"], "seq_lens": sl,
               "page_table": pt, "hist": mirror}
        rq, rpool = ref(inp, st)
        out = W.run(q, qw, kw, st["eps"], st["table"], sl, pt, pool, base, ents, spill, meta, False)
        qbad = int((out[0].view(torch.int16) != rq.view(torch.int16)).sum())
        mirror.copy_(rpool)
        bad, rows = check_all()
        stats["bad"] += bad + qbad
        stats["rows_checked"] += rows
        stats["steps"] += 1
        stats["bitmap_bad"] += bitmap_ok()
        if step % 4 == 3:
            # reader on the live pool vs bf16 fds on the mirror (same q, table, lengths)
            qq = torch.randn(b, 32, 128, device="cuda", generator=gc).to(torch.bfloat16)
            o1 = torch.empty_like(qq)
            o2 = torch.empty_like(qq)
            S = fds_d["split_count"](b)
            fds_d["_ext"].fds_decode(qq, pool.data_ptr(), base, ents.data_ptr(), spill.data_ptr(), NS, pt, sl, o1,
                                     ws[0], ws[1], ws[2], S, fds_d["MINP"], False, fds_d["bal_target"]())
            fds_b["_ext"].fds_decode(qq, mirror.data_ptr(), pt, sl, o2, ws[0], ws[1], ws[2], S, fds_b["MINP"], False,
                                     fds_b["bal_target"]())
            torch.cuda.synchronize()
            stats["reader_calls"] += 1
            stats["reader_bad"] += int((o1.view(torch.int16) != o2.view(torch.int16)).sum())
        if recycle and step == steps // 2:
            # sequences 0 and 1 restart from scratch on their pages (stale P/W/S halves): prefill 37 tokens again
            n0 = 37
            xx = torch.randn(2 * n0, 6144, device="cuda", generator=gc)
            for i in range(2):
                for kv in range(2):
                    blk = xx[i * n0:(i + 1) * n0, 4096 + 1024 * kv:5120 + 1024 * kv].reshape(-1, 128)
                    xx[i * n0:(i + 1) * n0, 4096 + 1024 * kv:5120 + 1024 * kv] = kinds_data(
                        "wide", blk.clone(), gc).view(n0, 1024)
            q2 = xx.to(torch.bfloat16)
            cu2 = [0, n0, 2 * n0]
            j2 = torch.tensor([(i, h) for i in range(2) for h in range(-(-n0 // 16))], dtype=torch.int32, device="cuda")
            W.ctx_run(q2, j2, torch.tensor(cu2, dtype=torch.int32, device="cuda"), pt[:2].contiguous(), pool, base,
                      ents, spill, meta)
            for i in range(2):
                for kv in range(2):
                    rows_ = q2[cu2[i]:cu2[i] + n0, 4096 + 1024 * kv:5120 + 1024 * kv].view(n0, NKV, 128)
                    for t in range(n0):
                        mirror[int(pt[i, kv, t // 32]), :, t % 32] = rows_[t]
            lens[0] = lens[1] = n0
            stats["bitmap_bad"] += bitmap_ok()
    torch.cuda.synchronize()
    e = ents.long() & 3
    m = meta[:16].tolist()
    stats.update(modes_final=torch.bincount(e, minlength=4).tolist(), meta=m[:7])
    return stats


cases = [
    ("normal", 1, ["normal"] * 6, [1, 15, 16, 17, 100, 1000], 40, False),
    ("wide", 2, ["wide", "normal", "wide", "wide", "zeros", "wide"], [3, 31, 32, 200, 513, 47], 40, True),
    ("spill", 3, ["spill", "wide", "spill", "normal", "spill", "bits"], [5, 16, 64, 300, 33, 90], 40, True),
    ("bits", 4, ["bits", "bits", "spill", "wide"], [16, 17, 255, 1], 34, True),
]
for name, seed, kinds, lens, steps, rec in cases:
    s = run_sequence_test(seed, kinds, lens, steps, rec)
    good = s["bad"] == 0 and s["reader_bad"] == 0 and s["bitmap_bad"] == 0 and s["meta"][0] == 0
    ok &= good
    print(json.dumps({"writers": name, "ok": good, **s}), flush=True)
print("VERDICT", "BIT-EXACT" if ok else "DIFF", flush=True)
