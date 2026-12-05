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
# Vendored from ApertusBench origin/agent/claude-attn:agents/scripts/t18/repro18.py (sha256 40c2e6bffaad).
"""Minimal repro: TRT-LLM PyTorch backend, KV cache manager V2 scheduler deadlock after recompute-pause.

Stock TensorRT-LLM, any decoder-only model (nothing Apertus-specific; no injections). The pool is made small with
kv_cache_config.max_tokens so a handful of requests overflow it:

    python repro18.py --model <hf dir> [--chunked] [--guard]

  * max_num_tokens 2048, chunked prefill off, host_cache_size 0 (GPU is the only KV tier), block reuse off
  * KV pool max_tokens 8192: holds 3 requests of 1900 + 512 tokens
  * 12 requests of 1900 random prompt tokens, 512 greedy output tokens (ignore_eos), submitted at once

Expected: all 12 complete (slower, with preemptions). Actual (v1.4.0rc1): once a request preempted by recompute-pause
has generated > 148 tokens, its replay (prompt + generated) exceeds max_num_tokens and can never be scheduled; the
executor raises "V2 scheduler deadlock: 0 generation and N context request(s) active but none could be scheduled".
--chunked (enable_chunked_prefill=True) is the control: replays are chunked and the run completes.
--guard installs claude-attn's runtime fix (agents/scripts/t17/guard17.py, "replay") for the A/B; not part of the
upstream repro. Prints one JSON line."""
import argparse
import json
import os
import random
import sys
import time

ap = argparse.ArgumentParser()
ap.add_argument("--model", required=True)
ap.add_argument("--chunked", action="store_true")
ap.add_argument("--guard", action="store_true")
ap.add_argument("--n", type=int, default=12)
ap.add_argument("--isl", type=int, default=1900)
ap.add_argument("--osl", type=int, default=512)
ap.add_argument("--kv-tokens", type=int, default=8192)
ap.add_argument("--max-num-tokens", type=int, default=2048)
a = ap.parse_args()
for k in [k for k in os.environ if k.startswith(("APERTUS_", "TRTLLM_APERTUS_OPT", "TRTLLM_APERTUS_INJECT"))
          or k == "TRTLLM_XIELU_CUDA"]:
    os.environ.pop(k)   # stock TensorRT-LLM: no injections
os.environ.setdefault("TLLM_WORKER_USE_SINGLE_PROCESS", "1")
if a.guard:
    # vendored: the guard is the sched_guard feature, installed when the Apertus model module is imported
    os.environ["TRTLLM_APERTUS_OPT"] = "sched_guard"
    from tensorrt_llm._torch.models import modeling_apertus  # noqa: F401
    from tensorrt_llm._torch.models.apertus_opt.inject import _attn_guard17 as guard17

from tensorrt_llm import LLM, SamplingParams  # noqa: E402
from tensorrt_llm.llmapi import KvCacheConfig  # noqa: E402

llm = LLM(model=a.model, max_batch_size=64, max_num_tokens=a.max_num_tokens, max_seq_len=4096,
          enable_chunked_prefill=a.chunked,
          kv_cache_config=KvCacheConfig(max_tokens=a.kv_tokens, host_cache_size=0, enable_block_reuse=False))
rng = random.Random(0)
vocab = 30000
prompts = [[rng.randrange(100, vocab) for _ in range(a.isl)] for _ in range(a.n)]
sp = SamplingParams(max_tokens=a.osl, temperature=0, ignore_eos=True, detokenize=False)
t0 = time.time()
futs = [llm.generate_async(p, sampling_params=sp) for p in prompts]
done, errors, first_error = 0, 0, None
for f in futs:
    try:
        r = f.result(timeout=max(5.0, 240 - (time.time() - t0)))
        done += len(r.outputs[0].token_ids) == a.osl
    except Exception as e:  # noqa: BLE001
        errors += 1
        first_error = first_error or str(e)[:400]
print(json.dumps({"repro": {"chunked": a.chunked, "guard": a.guard, "completed": done, "errors": errors,
                            "wall_s": round(time.time() - t0, 1), "first_error": first_error,
                            **({"guard_stats": guard17.stats()} if a.guard else {})}}), flush=True)
os._exit(0)
