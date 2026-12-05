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
"""Unit-level checks of the sched_guard ``replay`` rules on KVCacheV2Scheduler, with
the mocked KV cache manager and requests of TRT-LLM's own scheduler tests
(tests/unittest/_torch/executor/kv_cache/test_kv_cache_v2_scheduler.py). The guard
patches the scheduler class for the whole process, so this runs as its own process
(CPU only). Prints one JSON line per check and ``VERDICT PASS`` / ``VERDICT FAIL``.

Rules (see inject/_attn_guard17.py): A, a request whose replay does not fit
max_num_tokens is not a recompute-pause victim unless chunked prefill is on; B,
without a KV tier below GPU a context that can outgrow its replay is admitted only
if every such request's worst case fits the pool; D, no suspend-eviction without a
tier below GPU. ``set_enabled(False)`` restores the stock decisions.
"""

import importlib.util
import json
import os
import sys
from pathlib import Path
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[6]
HELPERS = ROOT / "tests/unittest/_torch/executor/kv_cache/test_kv_cache_v2_scheduler.py"


def main():
    os.environ["APERTUS_SCHED_GUARD"] = "replay"
    spec = importlib.util.spec_from_file_location("v2_scheduler_test_helpers", HELPERS)
    H = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(H)
    from tensorrt_llm._torch.models.apertus_opt.inject import _attn_guard17 as g
    from tensorrt_llm._torch.models.apertus_opt.inject import attn_sched_guard

    attn_sched_guard.install()
    attn_sched_guard.assert_ready()
    results = {}

    # ---- A: recompute-pause victims must be replayable
    def victims(chunked, tier=False):
        sched = H.make_scheduler(H.make_kv_cache_manager(has_cache_tier_below_gpu=tier), max_num_tokens=1024,
                                 ctx_chunk_config=(None, 64) if chunked else None)
        fits, too_long = H.make_gen_request(0), H.make_gen_request(1)
        fits.get_num_tokens.return_value = 1024
        too_long.get_num_tokens.return_value = 1025
        return (sched._is_recompute_pause_candidate(fits, set()),
                sched._is_recompute_pause_candidate(too_long, set()))

    results["A_unchunked"] = victims(False) == (True, False)
    results["A_chunked"] = victims(True) == (True, True)
    g.set_enabled(False)
    results["A_disabled_is_stock"] = victims(False) == (True, True)
    g.set_enabled(True)

    # ---- B: admission reserves the worst case of requests that can outgrow their replay
    def admitted(tier, chunked, n=3):
        mgr = H.make_kv_cache_manager(tokens_per_block=64, has_cache_tier_below_gpu=tier)
        mgr.get_kv_cache_stats.return_value = SimpleNamespace(max_num_blocks=40)
        sched = H.make_scheduler(mgr, max_num_tokens=1024, ctx_chunk_config=(None, 64) if chunked else None)
        reqs = []
        for i in range(n):
            # 200 + 2000 > max_num_tokens 1024: worst case ceil(2201 / 64) = 35 blocks; two do not fit 40 blocks
            req = H.make_ctx_request(i, 200)
            req.max_new_tokens = 2000
            req.get_num_tokens.return_value = 200
            req.is_dummy = False   # a Mock attribute would be truthy
            reqs.append(req)
        out = sched.schedule_request(reqs, set())
        return len(out.context_requests)

    results["B_no_tier_admits_one"] = admitted(tier=False, chunked=False) == 1
    results["B_host_tier_unchanged"] = admitted(tier=True, chunked=False) == 3
    results["B_chunked_unchanged"] = admitted(tier=False, chunked=True) == 3
    g.set_enabled(False)
    results["B_disabled_is_stock"] = admitted(tier=False, chunked=False) == 3
    g.set_enabled(True)

    # ---- D: no suspend-eviction without a tier below GPU
    sched = H.make_scheduler(H.make_kv_cache_manager(has_cache_tier_below_gpu=False), max_num_tokens=1024)
    end, ok = sched._try_evict_for_gen(H.make_gen_request(5), [], 0, 7, [], set())
    results["D_no_evict_without_tier"] = (end, ok) == (7, False)

    stats = g.stats()
    results["stats_counted"] = stats.get("victims_refused", 0) > 0 and stats.get("resv_deferred", 0) > 0 \
        and stats.get("evict_skipped", 0) > 0
    for name, ok in results.items():
        print(json.dumps({"check": name, "ok": bool(ok)}), flush=True)
    print(json.dumps({"stats": stats}), flush=True)
    good = all(results.values())
    print("VERDICT", "PASS" if good else "FAIL", flush=True)
    return 0 if good else 1


if __name__ == "__main__":
    sys.exit(main())
