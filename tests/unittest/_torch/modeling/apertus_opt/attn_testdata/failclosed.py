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
# Adapted from ApertusBench origin/agent/claude-attn:agents/scripts/t16/failclosed16.py (sha256 8b1aa57474c4)
# for the final (t19) kv12 defaults: chunked prefill and the host tier are now supported, so their negative cases
# run with APERTUS_KV12_CHUNK=0 / APERTUS_KV12_HOST_TIER=0, and "clash" uses this package's entry names.
"""kv12 (dense) must fail closed where a stock path would read or write packed pages as bf16.

    python failclosed.py <case>        (one case per process: an engine that raised is unusable)

  clash      kv12 + attn_fds_qkr requested together               -> install raises
  reuse      enable_block_reuse=True                               -> kv12 raises at the first attention call
  chunk0     APERTUS_KV12_CHUNK=0, chunked prefill, 3000-token
             prompt at max_num_tokens 1024                         -> kv12 raises at the second chunk (cached prefix)
  hosttier0  APERTUS_KV12_HOST_TIER=0 with TRT-LLM's default host tier -> kv12 raises at the first attention call
  freshfill  TRTLLM_KV_FRESH_PAGE_FILL=zero                        -> install raises
  lost       a lost-half count appears on device after step 2
             (APERTUS_KV12_TEST_LOST=2)                            -> the next forward step raises
  ok         control: the same engine, a plain 1000-token prompt  -> generates
Prints one JSON line {"case", "result": "raised" | "generated", ...}.
"""
import json
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
STACK = ("attn_gemm_stack_v4,attn_qk_norm_packed,attn_up_xielu_lut,attn_kv12,attn_gemm_prefill_ws,attn_gemm_dsk,"
         "attn_gemm_dsk_mid,attn_blkoff_bounded")


def child(case):
    os.environ.update(TRTLLM_APERTUS_INJECT=STACK if case != "clash" else STACK + ",attn_fds_qkr",
                      TLLM_WORKER_USE_SINGLE_PROCESS="1", TRTLLM_XIELU_CUDA="1", APERTUS_QKR_ALL="1",
                      APERTUS_KV12_LAYOUT="dense")
    os.environ.pop("TRTLLM_APERTUS_OPT", None)
    if case == "freshfill":
        os.environ["TRTLLM_KV_FRESH_PAGE_FILL"] = "zero"
    if case == "lost":
        os.environ["APERTUS_KV12_TEST_LOST"] = "2"
    if case == "chunk0":
        os.environ["APERTUS_KV12_CHUNK"] = "0"
    if case == "hosttier0":
        os.environ["APERTUS_KV12_HOST_TIER"] = "0"
    try:
        from _attn_llm import build_llm, load_config
        from tensorrt_llm import SamplingParams
        cfg = load_config("configs/t11_mid.yaml")
        cfg["engine"].update(cuda_graphs=False, free_gpu_memory_fraction=0.3,
                             kv_cache={} if case == "hosttier0" else {"host_cache_size": 0})
        n = 1000
        if case == "lost":
            cfg["engine"].update(cuda_graphs=True)
        if case == "reuse":
            cfg["engine"]["enable_block_reuse"] = True
        if case == "chunk0":
            cfg["engine"].update(max_num_tokens=1024)
            os.environ["APERTUS_E2E_CHUNK"] = "1024"
            n = 3000
        llm = build_llm(cfg)
        out = llm.generate([[1000 + i for i in range(n)]],
                           sampling_params=SamplingParams(max_tokens=4 if case != "lost" else 12, temperature=0,
                                                          ignore_eos=True, detokenize=False), use_tqdm=False)
        print(json.dumps({"case": case, "result": "generated", "tokens": list(out[0].outputs[0].token_ids)}),
              flush=True)
    except BaseException as e:  # noqa: BLE001
        print(json.dumps({"case": case, "result": "raised", "error": f"{type(e).__name__}: {e}"[:600]}), flush=True)
    sys.stdout.flush()
    os._exit(0)


if __name__ == "__main__":
    child(sys.argv[1])
