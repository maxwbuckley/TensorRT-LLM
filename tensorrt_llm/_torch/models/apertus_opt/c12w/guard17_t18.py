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
# Vendored from ApertusBench origin/agent/codex-fusion@2109d09010:agents/task11/vendor_guard_t18/_guard17.py
"""claude-attn t17: runtime guards against TRT-LLM's V2 MAX_UTILIZATION scheduler deadlock (no host tier).

install(spec) patches KVCacheV2Scheduler before the LLM is built; spec is "none" or a comma list:
  resv      admission reservation (GUARANTEED_NO_EVICT semantics on V2): a *new* context request is admitted only if
            the worst-case pages of every request holding a KV cache (prompt + max_new_tokens + 1, rounded up to
            blocks) plus its own fit in the pool. Admitted requests then never need preemption or eviction.
  resv=F    the same against F x pool (F > 1 overcommits; F < 1 keeps headroom).
  host[=G]  a host tier (default auto size, or G GiB); kv12 runs with APERTUS_KV12_HOST_TIER=1
  verify    kv12 tier digest check on every suspend/resume round trip (APERTUS_KV12_TIER_VERIFY=1)
  util=F    kv_cache_config.max_util_for_resume
  norecompute  test only: KVCacheV2Scheduler(enable_recompute_pause=False), so pressure is resolved by suspension
  replay    the liveness fix for MAX_UTILIZATION without a tier below GPU and without chunked prefill (t17 diagnosis:
            a preempted request is re-prefilled as prompt + generated tokens; once that exceeds max_num_tokens it can
            never be scheduled, returns STOP every pass and blocks every context behind it):
            A  only requests whose replay fits max_num_tokens are preemption (recompute-pause) victims;
            B  a request that can outgrow replay (prompt + max_new_tokens > max_num_tokens) is admitted only if the
               worst-case pages of all such requests + the current pages of the others + its own worst case fit;
            C  a generation request that cannot grow and finds no victim preempts itself (if replayable) instead of
               suspending: with GPU as the last tier a suspended page stays HELD and frees nothing;
            D  no suspend-eviction of other requests without a tier below GPU, for the same reason.
"""
import math

_stats = {"deferred": 0, "admitted": 0, "max_reserved_blocks": 0, "pool_blocks": 0}
_cfg = {}


def stats():
    return dict(_stats)


def kv_cache_overrides(spec):
    o = _parse(spec)
    out = {}
    if "host" in o:   # TRT-LLM's default (auto-sized) host tier; host=N: N GiB
        out["host_cache_size"] = int(float(o["host"]) * (1 << 30)) if o["host"] else None
    if "util" in o:
        out["max_util_for_resume"] = float(o["util"])
    return out


def _parse(spec):
    out = {}
    for item in (spec or "none").split(","):
        if item in ("", "none"):
            continue
        k, _, v = item.partition("=")
        out[k] = v
    return out


def _worst_blocks(req, tpb):
    prompt = int(req.prompt_len)
    new = int(getattr(req, "max_new_tokens", 0) or getattr(req, "py_max_new_tokens", 0))
    return math.ceil((prompt + new + 1) / tpb)


def install(spec):
    from tensorrt_llm._torch.pyexecutor.scheduler import scheduler_v2 as sv
    opts = _parse(spec)
    if _cfg.get("_installed"):
        raise RuntimeError("guard17: installed twice (sched_guard injection and a diag script both installing?)")
    _cfg["_installed"] = True
    _cfg.update(opts)
    S = sv.KVCacheV2Scheduler
    if "resv" in opts:
        frac = float(opts["resv"] or 1.0)
        orig_loop = S._schedule_loop
        orig_full = S._try_schedule_context_full

        def loop(self, active_requests, inflight_request_ids, **kw):
            self._g17_active = {r.py_request_id: r for r in active_requests}
            self._g17_reserved = None
            return orig_loop(self, active_requests, inflight_request_ids, **kw)

        def reserved(self):
            m = self.kv_cache_manager
            tpb = m.tokens_per_block
            tot = 0
            for rid, kc in m.kv_cache_map.items():
                r = self._g17_active.get(rid)
                if r is None or getattr(r, "is_dummy", False) or getattr(r, "is_dummy_request", False):
                    tot += math.ceil(max(int(kc.capacity), 0) / tpb)   # finishing / dummy: what it holds
                else:
                    tot += max(_worst_blocks(r, tpb), math.ceil(max(int(kc.capacity), 0) / tpb))
            return tot

        def full(self, req, budget, preempt_for_pages):
            m = self.kv_cache_manager
            if req.is_first_context_chunk and req.py_request_id not in m.kv_cache_map \
                    and not getattr(req, "is_dummy", False):
                if self._g17_reserved is None:
                    self._g17_reserved = reserved(self)
                pool = m.get_kv_cache_stats().max_num_blocks
                need = _worst_blocks(req, m.tokens_per_block)
                _stats["pool_blocks"] = pool
                if self._g17_reserved + need > frac * pool:
                    _stats["deferred"] += 1
                    return sv.ScheduleAction.STOP, 0, False
                act = orig_full(self, req, budget, preempt_for_pages)
                if act[0] is sv.ScheduleAction.SCHEDULED:
                    self._g17_reserved += need
                    _stats["admitted"] += 1
                    _stats["max_reserved_blocks"] = max(_stats["max_reserved_blocks"], self._g17_reserved)
                return act
            return orig_full(self, req, budget, preempt_for_pages)

        S._schedule_loop = loop
        S._try_schedule_context_full = full
    if "replay" in opts:
        _install_replay(sv)
    if "norecompute" in opts:   # test only: resolve KV pressure by suspension alone (many host-tier round trips)
        o_init = S.__init__

        def init(self, *a, **k):
            k["enable_recompute_pause"] = False
            o_init(self, *a, **k)
        S.__init__ = init
    unknown = set(opts) - {"_installed", "resv", "host", "verify", "util", "replay", "norecompute"}
    if unknown:
        raise SystemExit(f"guard17: unknown guard {sorted(unknown)}")
    return opts


def set_enabled(on):
    """t18: switch the replay rules on/off at runtime (same-engine A/B of the guard's cost). Default on."""
    _cfg["off"] = not on


def _replay_fits(self, req, tokens):
    return self.chunking_enabled or tokens + int(getattr(req, "py_draft_tokens", None) and len(req.py_draft_tokens) or 0) \
        <= self.max_num_tokens


def _outgrows(self, req):
    """True if the request may at some point be unable to replay in one iteration (needs a reservation)."""
    return not _replay_fits(self, req, int(req.prompt_len) + int(req.max_new_tokens) - 1)


def _install_replay(sv):
    S = sv.KVCacheV2Scheduler
    o_cand, o_evict, o_rp, o_loop, o_full = (S._is_recompute_pause_candidate, S._try_evict_for_gen,
                                            S._try_recompute_pause_for_gen, S._schedule_loop,
                                            S._try_schedule_context_full)
    _stats.update(victims_refused=0, self_preempt=0, evict_skipped=0, resv_deferred=0, resv_admitted=0)

    def no_tier(self):
        return not self.kv_cache_manager.has_cache_tier_below_gpu

    def cand(self, req, inflight):   # A
        if _cfg.get("off"):
            return o_cand(self, req, inflight)
        if not o_cand(self, req, inflight):
            return False
        if not _replay_fits(self, req, int(req.get_num_tokens(0))):
            _stats["victims_refused"] += 1
            return False
        return True

    def evict(self, req, requests_list, req_it, req_it_end, evicted, inflight):   # D
        if _cfg.get("off"):
            return o_evict(self, req, requests_list, req_it, req_it_end, evicted, inflight)
        if no_tier(self):
            _stats["evict_skipped"] += 1
            return req_it_end, False
        return o_evict(self, req, requests_list, req_it, req_it_end, evicted, inflight)

    def rp(self, req, requests_list, req_it, req_it_end, state, evicted, recompute_paused, inflight):   # C
        if _cfg.get("off"):
            return o_rp(self, req, requests_list, req_it, req_it_end, state, evicted, recompute_paused, inflight)
        end, ok = o_rp(self, req, requests_list, req_it, req_it_end, state, evicted, recompute_paused, inflight)
        if ok or not no_tier(self) or not self.enable_recompute_pause:
            return end, ok
        if cand(self, req, inflight) and self._preempt_or_defer(req, recompute_paused):
            state.victim_indices.add(req_it)
            _stats["self_preempt"] += 1
        return end, False

    def loop(self, active_requests, inflight_request_ids, **kw):
        if _cfg.get("off"):
            return o_loop(self, active_requests, inflight_request_ids, **kw)
        self._g17_active = {r.py_request_id: r for r in active_requests}
        self._g17_reserved = None
        return o_loop(self, active_requests, inflight_request_ids, **kw)

    def reserved(self):
        m = self.kv_cache_manager
        tpb = m.tokens_per_block
        tot = 0
        for rid, kc in m.kv_cache_map.items():
            cur = math.ceil(max(int(kc.capacity), 0) / tpb)
            r = self._g17_active.get(rid)
            if r is not None and not getattr(r, "is_dummy", False) and _outgrows(self, r):
                cur = max(cur, _worst_blocks(r, tpb))
            tot += cur
        return tot

    def full(self, req, budget, preempt_for_pages):   # B
        if _cfg.get("off"):
            return o_full(self, req, budget, preempt_for_pages)
        m = self.kv_cache_manager
        if (no_tier(self) and req.is_first_context_chunk and req.py_request_id not in m.kv_cache_map
                and not getattr(req, "is_dummy", False)):
            if self._g17_reserved is None:
                self._g17_reserved = reserved(self)
            tpb = m.tokens_per_block
            need = _worst_blocks(req, tpb) if _outgrows(self, req) else math.ceil(int(req.get_num_tokens(0)) / tpb)
            pool = m.get_kv_cache_stats().max_num_blocks
            _stats["pool_blocks"] = pool
            if self._g17_reserved + need > pool:
                _stats["resv_deferred"] += 1
                return sv.ScheduleAction.STOP, 0, False
            act = o_full(self, req, budget, preempt_for_pages)
            if act[0] is sv.ScheduleAction.SCHEDULED:
                self._g17_reserved += need
                _stats["resv_admitted"] += 1
                _stats["max_reserved_blocks"] = max(_stats["max_reserved_blocks"], self._g17_reserved)
            return act
        return o_full(self, req, budget, preempt_for_pages)

    S._is_recompute_pause_candidate = cand
    S._try_evict_for_gen = evict
    S._try_recompute_pause_for_gen = rp
    S._schedule_loop = loop
    S._try_schedule_context_full = full
