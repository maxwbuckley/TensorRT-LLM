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
# Vendored from ApertusBench origin/agent/claude-attn:agents/scripts/t19/chunk19.py (sha256 77a995acb97b).
"""claude-attn t19: in-engine proof of kv12 chunked prefill (bit-exact), eager or CUDA graphs, preemption, host tier.

python agents/t19/chunk19.py MODE LAYOUT "k=v,..."
  MODE    eager | graph            (graphs: decode steps captured; context steps are never captured)
  LAYOUT  dense | v1 (kv12) | native (fa2_prefill's chunked path on the bf16 cache, t18's best native stack)
  opts    isl=3000 nreq=6 conc=6 osl=64 mnt=1024 (max_num_tokens = the chunk budget) maxtok=N (KV pool tokens: small
          pools force preemption) host (TRT-LLM's default host tier + APERTUS_KV12_HOST_TIER=1) frac=0.9 tag=x

kv12 calls _state["chunk_hook"] after every context encode (chunked or not). The hook keeps a bf16 mirror of the
post-RoPE K/V rows each context call hands the cache (= what the bf16 cache would hold), per (request id, layer), for
MIRROR_LAYERS, and checks on device, bit for bit:
  prefix:  the gather's decoded prefix rows (kvbuf) == the mirror (lossless decode of pages written by earlier
           chunks, possibly suspended to the host tier and resumed under new page ids in between);
  chunk:   kvbuf's chunk rows == the chunk's post-RoPE K/V (copy);
  attn:    fa2c's output rows == fa2ws (the unchunked fa2_prefill kernel) over the whole sequence built from the
           mirror prefix (other layers: from kvbuf) + the chunk, i.e. exactly the unchunked bf16-cache attention;
  encode:  after kv12_ctx_encode, every half of the sequence (prefix and new, incl. the partial last half) decoded
           again by the gather kernel == prefix + chunk rows (every layer).
Prints one JSON line {"t19chunk": ...}.
"""
import asyncio
import collections
import json
import os
import random
import sys
import time
from pathlib import Path

MODE, LAYOUT = sys.argv[1], sys.argv[2]
OPTS = dict((kv.partition("=")[0], kv.partition("=")[2] or "1") for kv in (sys.argv[3] if len(sys.argv) > 3 else "").split(",") if kv)
ISL, NREQ = int(OPTS.get("isl", 3000)), int(OPTS.get("nreq", 6))
CONC, OSL = int(OPTS.get("conc", NREQ)), int(OPTS.get("osl", 64))
MNT = int(OPTS.get("mnt", 1024))
sys.path.insert(0, str(Path(__file__).resolve().parent))  # vendored: _attn_llm (test helpers)
MID = "attn_gemm_stack_v4,attn_qk_norm_packed,attn_up_xielu_lut,attn_gemm_prefill_ws,attn_gemm_dsk,attn_gemm_dsk_mid"
os.environ.update(TRTLLM_XIELU_CUDA="1", TLLM_WORKER_USE_SINGLE_PROCESS="1", APERTUS_QKR_ALL="1",
                  TRTLLM_APERTUS_INJECT=MID + ",attn_kv12,attn_blkoff_bounded,attn_sched_guard")   # t19 tree: sched_guard default-on
if LAYOUT == "native":   # t18's best native stack (fa2_prefill + fds_qkr); fa2_prefill's t19 chunked path
    os.environ.update(TRTLLM_APERTUS_INJECT=MID.replace("attn_up_xielu_lut,", "attn_up_xielu_lut,attn_fa2_prefill,")
                      + ",attn_fds_qkr,attn_blkoff_bounded,attn_sched_guard",
                      APERTUS_FDS_KERNEL="kbench/problems/attn_decode_split/fds_final.py")
for k in ("APERTUS_KV12_LAYOUT", "APERTUS_KV12_HOST_TIER", "APERTUS_KV12_CHUNK"):
    os.environ.pop(k, None)
if LAYOUT == "dense":
    os.environ["APERTUS_KV12_LAYOUT"] = "dense"
if "host" in OPTS:
    os.environ["APERTUS_KV12_HOST_TIER"] = "1"
import torch  # noqa: E402

from _attn_llm import apply  # noqa: E402

apply()
if LAYOUT == "native":
    from tensorrt_llm._torch.models.apertus_opt.inject import attn_fa2_prefill as MOD  # noqa: E402
    GLAYOUT = 2
else:
    from tensorrt_llm._torch.models.apertus_opt.inject import attn_kv12 as MOD  # noqa: E402
    GLAYOUT = int(MOD.DENSE)


def FA2():
    return MOD._state["ext"] if LAYOUT == "native" else MOD._state["fa2"]

MIRROR_LAYERS = (0, 8, 16, 24, 31)
mirror = {}
cnt = collections.Counter()
first_bad = []


def _bits(a, b):
    return int((a.contiguous().view(torch.int16) != b.contiguous().view(torch.int16)).sum())


def _bad(kind, **kw):
    cnt["bad_" + kind] += 1
    if len(first_bad) < 8:
        first_bad.append({"kind": kind, **kw})


def hook(params, q, out2d, lens, pre, kvb, gargs):
    core(params.meta, params.attn.local_layer_idx, q, out2d, lens, pre, kvb, gargs)


def hook_native(fm, meta, q, out2d, lens, pre, kvb, gargs):
    core(meta, fm.attn.local_layer_idx, q, out2d, lens, pre, kvb, gargs)


def core(meta, layer, q, out2d, lens, pre, kvb, gargs):
    nc = len(lens)
    rids = list(meta.request_ids[:nc])
    dev = q.device
    cu, cukv = [0], [0]
    for p, n in zip(pre, lens):
        cu.append(cu[-1] + n)
        cukv.append(cukv[-1] + p + n)
    expect = []   # per sequence: the full [p + n, 2048] K/V rows the cache must hold now
    for i, (rid, p, n) in enumerate(zip(rids, pre, lens)):
        new = q[cu[i]:cu[i + 1], 4096:6144]
        key = (rid, layer)
        if p:
            cnt["chunk_seqs"] += 1
            if kvb is None:
                _bad("no_kvbuf", layer=layer, p=p)
                return
            got = kvb[cukv[i]:cukv[i] + p]
            m = mirror.get(key) if layer in MIRROR_LAYERS else None
            if layer in MIRROR_LAYERS:
                if m is None or m.size(0) != p:
                    _bad("mirror_len", layer=layer, rid=rid, p=p, have=None if m is None else m.size(0))
                    m = None
                else:
                    d = _bits(got, m)
                    cnt["prefix_rows"] += p
                    cnt["prefix_bits"] += d
                    if d:
                        _bad("prefix", layer=layer, rid=rid, p=p, bits=d)
            d = _bits(kvb[cukv[i] + p:cukv[i + 1]], new)
            cnt["chunk_copy_bits"] += d
            pref = m if m is not None else got
            full = torch.zeros(p + n, 6144, dtype=torch.bfloat16, device=dev)
            full[:p, 4096:] = pref
            full[p:] = q[cu[i]:cu[i + 1]]
            cuf = torch.tensor([0, p + n], dtype=torch.int32, device=dev)
            ref = FA2().fa2ws_prefill(full, cuf, p + n, p + n)
            d = _bits(ref[p:], out2d[cu[i]:cu[i + 1]])
            cnt["attn_rows"] += n
            cnt["attn_bits"] += d
            if d:
                _bad("attn", layer=layer, rid=rid, p=p, n=n, bits=d)
            expect.append(torch.cat([pref, new]))
        else:
            if layer == 0:
                cnt["first_chunk_seqs"] += 1
                if key in mirror:
                    cnt["reprefill"] += 1   # preempted (recompute) and prefilled again
            expect.append(new)
        if layer in MIRROR_LAYERS:
            mirror[key] = expect[-1].clone()
    # encode: decode every half of every context sequence again (prefix + the halves just written)
    tot = cukv[-1]
    buf = torch.empty(tot, 2048, dtype=torch.bfloat16, device=dev)
    jobs = torch.tensor([(i, h) for i, (p, n) in enumerate(zip(pre, lens)) for h in range(-(-(p + n) // 16))],
                        dtype=torch.int32, device=dev)
    cuq0 = torch.zeros(nc + 1, dtype=torch.int32, device=dev)
    MOD._state["chunk"].kv12c_gather_into(q, jobs, cuq0, torch.tensor(cukv, dtype=torch.int32, device=dev),
                                          gargs[0], gargs[1], gargs[2], gargs[3], gargs[4], gargs[5], gargs[6],
                                          buf, GLAYOUT)
    d = _bits(buf, torch.cat(expect))
    cnt["encode_rows"] += tot
    cnt["encode_bits"] += d
    if d:
        _bad("encode", layer=layer, lens=lens, pre=pre, bits=d)
    cnt["hook_calls"] += 1


MOD._state["chunk_hook"] = hook_native if LAYOUT == "native" else hook

from _attn_llm import build_llm, load_config  # noqa: E402  (vendored: was apertus_bench.e2e)
import tensorrt_llm as _tl  # noqa: E402
from tensorrt_llm import SamplingParams  # noqa: E402

_LLM = _tl.LLM


def _llm_chunked(*a, **k):
    k["enable_chunked_prefill"] = True
    return _LLM(*a, **k)


if "nochunk" not in OPTS:
    _tl.LLM = _llm_chunked
cfg = load_config("agents/t16/t16_cap.yaml")
kvc = dict(cfg["engine"].get("kv_cache") or {})
if "host" in OPTS:
    kvc.pop("host_cache_size", None)   # TRT-LLM's default host tier
if "maxtok" in OPTS:
    cfg["engine"]["kv_cache_max_tokens"] = int(OPTS["maxtok"])
cfg["engine"].update(kv_cache=kvc, max_num_tokens=MNT, cuda_graphs=MODE == "graph",
                     free_gpu_memory_fraction=float(OPTS.get("frac", 0.9)))
llm = build_llm(cfg)
cnt.clear()
mirror.clear()
first_bad.clear()
stats0 = {k: (dict(v) if isinstance(v, collections.Counter) else v) for k, v in MOD._stats.items()}


def prompts():
    rng = random.Random(1234)
    lens = [ISL - 37 * (i % 5) for i in range(NREQ)]   # ragged: chunk boundaries and partial last halves vary
    return [[rng.randrange(1000, 120000) for _ in range(n)] for n in lens]


async def run(ps):
    sem = asyncio.Semaphore(CONC)

    async def one(p):
        async with sem:
            sp = SamplingParams(max_tokens=OSL, temperature=0, ignore_eos=True, detokenize=False)
            return await llm.generate_async(p, sampling_params=sp).aresult()
    return await asyncio.gather(*(one(p) for p in ps), return_exceptions=True)


t0 = time.time()
res = asyncio.new_event_loop().run_until_complete(run(prompts()))
torch.cuda.synchronize()
ok = [r for r in res if not isinstance(r, Exception)]
odir = Path(os.environ.get("ATTN_TEST_OUT", "/tmp")) / "chunk19"
odir.mkdir(parents=True, exist_ok=True)
toks = [list(r.outputs[0].token_ids) if not isinstance(r, Exception) else None for r in res]
(odir / f"out-{OPTS.get('tag', 'x')}.json").write_text(json.dumps(toks))
cmp = None
if "cmp" in OPTS:   # token identity against another run's outputs (same prompts): e.g. chunked vs unchunked
    other = json.loads((odir / f"out-{OPTS['cmp']}.json").read_text())
    div = []
    for a, b in zip(toks, other):
        if a is None or b is None:
            continue
        d = next((i for i, (x, y) in enumerate(zip(a, b)) if x != y), None)
        div.append(d)
    cmp = {"vs": OPTS["cmp"], "n": len(div), "identical": sum(d is None for d in div),
           "first_divergence": sorted(d for d in div if d is not None)}
st = MOD.status()
bits = sum(v for k, v in cnt.items() if k.endswith("_bits"))
bad = sum(v for k, v in cnt.items() if k.startswith("bad_"))
verdict = ("BIT-EXACT" if not bits and not bad and cnt["chunk_seqs"] and not (len(res) - len(ok)) else "FAIL") \
    if "nochunk" not in OPTS else ("NOCHUNK-OK" if not (len(res) - len(ok)) else "FAIL")
print(json.dumps({"t19chunk": {
    "mode": MODE, "layout": LAYOUT, "opts": OPTS, "verdict": verdict, "errors": len(res) - len(ok),
    "first_error": next((str(r)[:400] for r in res if isinstance(r, Exception)), None),
    "short": sum(1 for r in ok if len(r.outputs[0].token_ids) != OSL), "wall_s": round(time.time() - t0, 1),
    "counts": dict(cnt), "first_bad": first_bad, "cmp": cmp,
    "chunk_calls": MOD._stats["chunk_calls"] - stats0["chunk_calls"],
    "ctx_calls": MOD._stats.get("ctx_calls", MOD._stats.get("context_calls", 0)) - stats0.get("ctx_calls", stats0.get("context_calls", 0)),
    "deferred": dict(MOD._stats.get("deferred", {})),
    "host_tier": st.get("host_tier"), "spill_meta": st.get("spill_meta"), "kernels": st.get("kernels")}}, default=str), flush=True)
os._exit(0)
