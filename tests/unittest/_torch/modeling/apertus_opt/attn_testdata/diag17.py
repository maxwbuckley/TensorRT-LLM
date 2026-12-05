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
# Vendored from ApertusBench origin/agent/claude-attn:agents/scripts/t17/diag17.py (sha256 95c72f966cbe).
"""claude-attn t17: V2 scheduler deadlock repro with a page-holder dump, plus the runtime guards under test.

python agents/t17/diag17.py ARM ISL CONC [NREQ] [GUARD] [OSL]
  ARM   native | v1 | kv12d   (native = t16's base arm: fa2_prefill + fds_qkr; v1/kv12d = kv12 layouts)
  GUARD none | <comma list of guard names, see agents/scripts/t17/guard17.py>
Engine: agents/t16/t16_cap.yaml (fraction 0.9, max batch 128, host tier off, V2 MAX_UTILIZATION, overlap, graphs).
At the first stalled scheduling pass, at pass 500 and just before the scheduler would raise, it prints every KV cache
in the manager (request state, cache status, capacity) and the pool's block stats, so the holder of the pages is
named rather than inferred. Prints one JSON summary line at the end ("summary": errors, wall, alloc/resume failures,
preemptions, max stall)."""
import asyncio
import json
import os
import sys
import time
from pathlib import Path

ARM = sys.argv[1]
ISL = int(sys.argv[2])
CONC = int(sys.argv[3])
NREQ = int(sys.argv[4]) if len(sys.argv) > 4 else 2 * CONC
GUARD = sys.argv[5] if len(sys.argv) > 5 else "none"
OSL = int(sys.argv[6]) if len(sys.argv) > 6 else 512   # output tokens per request (fixed-length cases)
sys.path.insert(0, str(Path(__file__).resolve().parent))  # vendored: _attn_llm (test helpers)
MID = "attn_gemm_stack_v4,attn_qk_norm_packed,attn_up_xielu_lut,attn_gemm_prefill_ws,attn_gemm_dsk,attn_gemm_dsk_mid"
os.environ.update(TRTLLM_XIELU_CUDA="1", TLLM_WORKER_USE_SINGLE_PROCESS="1", APERTUS_QKR_ALL="1")
if ARM == "native":
    os.environ.update(TRTLLM_APERTUS_INJECT=MID.replace("attn_up_xielu_lut,", "attn_up_xielu_lut,attn_fa2_prefill,")
                      + ",attn_fds_qkr,attn_blkoff_bounded",
                      APERTUS_FDS_KERNEL="kbench/problems/attn_decode_split/fds_final.py")
elif ARM in ("v1", "kv12d"):
    os.environ.update(TRTLLM_APERTUS_INJECT=MID + ",attn_kv12,attn_blkoff_bounded", APERTUS_KV12_LAYOUT="dense" if ARM == "kv12d" else "v1")
else:
    raise SystemExit(f"unknown arm {ARM}")
if "host" in GUARD.split(",") or any(g.startswith("host=") for g in GUARD.split(",")):
    os.environ["APERTUS_KV12_HOST_TIER"] = "1"
if "verify" in GUARD.split(","):
    os.environ["APERTUS_KV12_TIER_VERIFY"] = "1"
sys.path.insert(0, str(Path.cwd()))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import torch  # noqa: E402
from tensorrt_llm._torch.pyexecutor.scheduler import scheduler_v2 as sv  # noqa: E402
from tensorrt_llm._torch.pyexecutor.kv_cache import kv_cache_manager_v2 as kvm  # noqa: E402
from tensorrt_llm._torch.models.apertus_opt.inject import _attn_guard17 as guard17  # noqa: E402

log = {"alloc_fail": 0, "alloc_ok": 0, "resume_fail": 0, "preempt": 0, "evict": 0, "max_stall": 0, "dumps": 0}
Sched = sv.KVCacheV2Scheduler

orig_alloc = Sched._try_allocate_context


def alloc(self, req, n):
    r = orig_alloc(self, req, n)
    log["alloc_ok" if r else "alloc_fail"] += 1
    return r


Sched._try_allocate_context = alloc
orig_rr = kvm.KVCacheManagerV2._resume_and_restore


def rr(self, req_id, kv_cache, *a, **k):
    r = orig_rr(self, req_id, kv_cache, *a, **k)
    if not r:
        log["resume_fail"] += 1
    return r


kvm.KVCacheManagerV2._resume_and_restore = rr
orig_pre = Sched._preempt_or_defer


def pre(self, req, paused):
    r = orig_pre(self, req, paused)
    log["preempt"] += bool(r)
    return r


Sched._preempt_or_defer = pre
orig_susp = Sched._suspend_request


def susp(self, req):
    log["evict"] += 1
    return orig_susp(self, req)


Sched._suspend_request = susp


def dump(self, active, inflight, pending_ctx, preempted, tag):
    m = self.kv_cache_manager
    st = m.get_kv_cache_stats()
    by_id = {r.py_request_id: r for r in active}
    caches = []
    held = 0
    for rid, kc in m.kv_cache_map.items():
        r = by_id.get(rid)
        cap = int(getattr(kc, "capacity", -1))
        blocks = -(-cap // m.tokens_per_block) if cap > 0 else 0
        held += blocks
        caches.append({"id": rid, "status": str(kc.status).split(".")[-1], "cap": cap, "blocks": blocks,
                       "req_state": r.state.name if r is not None else "NOT_ACTIVE",
                       "first_chunk": bool(r.is_first_context_chunk) if r is not None else None,
                       "ctx_pos": int(r.context_current_position) if r is not None else None,
                       "inflight": rid in inflight, "dummy": bool(getattr(r, "is_dummy", False)) if r else None})
    no_cache = [{"id": r.py_request_id, "state": r.state.name, "prompt_len": int(r.prompt_len),
                 "tokens": int(r.get_num_tokens(0))} for r in active if r.py_request_id not in m.kv_cache_map]
    util = None
    try:
        util = [float(u) for u in m.impl.get_utilization()] if hasattr(m.impl, "get_utilization") else None
    except Exception as e:  # noqa: BLE001
        util = repr(e)
    print(json.dumps({"stall_dump": tag, "stalled": self._stalled_schedules, "max_blocks": st.max_num_blocks,
                      "free_blocks": st.free_num_blocks, "util": util, "blocks_by_capacity": held,
                      "n_active": len(active), "n_inflight": len(inflight), "n_pending_ctx": len(pending_ctx),
                      "preempted": sorted(preempted), "caches": caches, "active_without_cache": no_cache}),
          flush=True)
    log["dumps"] += 1


orig_dd = Sched._detect_deadlock


def dd(self, active, inflight, pending_ctx, preempted, made_progress):
    try:
        return orig_dd(self, active, inflight, pending_ctx, preempted, made_progress=made_progress)
    finally:
        s = self._stalled_schedules
        log["max_stall"] = max(log["max_stall"], s)
        if s in (1, 500, self._DEADLOCK_STALL_ITERS - 1) and log["dumps"] < 9:
            dump(self, active, inflight, pending_ctx, preempted, f"stall{s}")


Sched._detect_deadlock = dd
guard_info = guard17.install(GUARD)

from _attn_llm import build_llm, load_config  # noqa: E402  (vendored: was apertus_bench.e2e)
from tensorrt_llm import SamplingParams  # noqa: E402
import random  # noqa: E402

cfg = load_config("agents/t16/t16_cap.yaml")
cfg["engine"]["kv_cache"] = {**(cfg["engine"].get("kv_cache") or {}), **guard17.kv_cache_overrides(GUARD)}
llm = build_llm(cfg)
rng = random.Random(1)
lens = [ISL] * NREQ
if ISL == 0:   # mixed: 1k..8k prompts, 128..1024 outputs (same seed every arm)
    lens = [rng.choice((1000, 2000, 4000, 6000, 8000)) for _ in range(NREQ)]
prompts = [[rng.randrange(1000, 120000) for _ in range(n)] for n in lens]
osl = [OSL if ISL else rng.choice((128, 256, 512, 1024)) for _ in range(NREQ)]


async def main():
    sem = asyncio.Semaphore(CONC)

    async def one(p, o):
        async with sem:
            sp = SamplingParams(max_tokens=o, temperature=0, ignore_eos=True, detokenize=False)
            return await llm.generate_async(p, sampling_params=sp).aresult()
    return await asyncio.gather(*(one(p, o) for p, o in zip(prompts, osl)), return_exceptions=True)

t0 = time.time()
res = asyncio.new_event_loop().run_until_complete(main())
wall = time.time() - t0
ok = [r for r in res if not isinstance(r, Exception)]
ntok = sum(len(r.outputs[0].token_ids) for r in ok)
summary = {"arm": ARM, "isl": ISL, "conc": CONC, "nreq": NREQ, "guard": GUARD, "guard_info": guard_info,
           "errors": len(res) - len(ok), "wall_s": round(wall, 2), "out_tok": ntok,
           "tok_s": round(ntok / wall, 1), "short_outputs": sum(len(r.outputs[0].token_ids) != o for r, o in zip(res, osl)
                                                               if not isinstance(r, Exception)),
           "log": log, "guard_stats": guard17.stats(),
           "first_error": next((str(r)[:300] for r in res if isinstance(r, Exception)), None)}
if ARM == "kv12d":
    from tensorrt_llm._torch.models.apertus_opt.inject import attn_kv12 as kv12  # noqa: E402
    summary["spill"] = kv12.status().get("spill_meta")
if ARM in ("v1", "kv12d"):
    from tensorrt_llm._torch.models.apertus_opt.inject import attn_kv12 as kv12  # noqa: E402
    summary["host_tier"] = kv12.status().get("host_tier")
print(json.dumps({"summary": summary}), flush=True)
os._exit(0)
