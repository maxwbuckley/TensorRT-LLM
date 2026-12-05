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
"""Helpers for the attn harnesses: the engine configs and ``build_llm`` of
ApertusBench's E2E harness (apertus_bench/e2e.py as patched in claude-attn's t19/t20
trees), without the ApertusBench repository.

The harnesses select entries with ``TRTLLM_APERTUS_INJECT`` and run the worker in
this process (``TLLM_WORKER_USE_SINGLE_PROCESS=1``) so they can wrap the entries'
kernels and read their counters.
"""

import copy
import os
from pathlib import Path

from tensorrt_llm._torch.models.apertus_opt.paths import KERNELS_DIR

TESTDATA = Path(__file__).resolve().parent
KERNELS = KERNELS_DIR / "attn"
MODEL = os.environ.get("APERTUS_MODEL", "~/models/swiss-ai/Apertus-v1.5-8B")

# configs/t11_mid.yaml (engine section); agents/t16/t16_cap.yaml adds kv_cache.host_cache_size 0.
_ENGINE = {
    "max_batch_size": 128,
    "max_num_tokens": 8192,
    "max_seq_len": 9216,
    "free_gpu_memory_fraction": 0.9,
    "enable_block_reuse": False,
    "cuda_graphs": True,
    "cuda_graph_max_batch_size": 128,
    "overlap_scheduler": True,
    "attn_backend": "TRTLLM",
}
CONFIGS = {
    "configs/t11_mid.yaml": {"model": MODEL, "engine": dict(_ENGINE)},
    "agents/t16/t16_cap.yaml": {"model": MODEL, "engine": {**_ENGINE, "kv_cache": {"host_cache_size": 0}}},
}


def load_config(name):
    return copy.deepcopy(CONFIGS[name])


def expand(path):
    return os.path.expanduser(os.path.expandvars(path))


def apply():
    """Install the requested entries (what importing the Apertus model module does)."""
    from tensorrt_llm._torch.models import apertus_opt, modeling_apertus  # noqa: F401

    return apertus_opt.status()


def assert_ready(*, require_hits=False):
    """apertus_bench.inject.assert_ready: fa2_prefill is prefill-only and need not run during warmup."""
    from tensorrt_llm._torch.models import apertus_opt

    for name, module in apertus_opt._active.items():
        module.assert_ready(require_hits=require_hits and name != "attn_fa2_prefill")
    return apertus_opt.status()


def build_llm(cfg):
    """apertus_bench.e2e.build_llm (t19/t20 trees): APERTUS_E2E_CHUNK / APERTUS_E2E_SPEC included."""
    apply()
    from tensorrt_llm import LLM
    from tensorrt_llm.llmapi import CudaGraphConfig, KvCacheConfig

    e = cfg["engine"]
    cuda_graph_config = None
    if e.get("cuda_graphs", True):
        cuda_graph_config = CudaGraphConfig(enable_padding=True, max_batch_size=e["cuda_graph_max_batch_size"],
                                            batch_sizes=e.get("cuda_graph_batch_sizes"))
    extra = {}
    mnt = e["max_num_tokens"]
    if os.environ.get("APERTUS_E2E_CHUNK"):
        extra["enable_chunked_prefill"] = True
        mnt = int(os.environ["APERTUS_E2E_CHUNK"])
    if os.environ.get("APERTUS_E2E_SPEC"):
        from tensorrt_llm.llmapi import NGramDecodingConfig, SADecodingConfig
        kind, k = os.environ["APERTUS_E2E_SPEC"].split(":")[:2]
        sched = {int(b): int(v) for b, v in (x.split("=") for x in k.split(","))} if kind == "sad" else None
        if sched:
            kind, k = "sa", sched[min(sched)]
        extra["speculative_config"] = (
            SADecodingConfig(max_draft_len=int(k), max_matching_ngram_size=3, draft_len_schedule=sched)
            if kind == "sa" else
            NGramDecodingConfig(max_draft_len=int(k), max_matching_ngram_size=3, is_keep_all=True,
                                is_use_oldest=True, is_public_pool=False))
    llm = LLM(
        **extra,
        model=expand(cfg["model"]),
        max_batch_size=e["max_batch_size"],
        max_num_tokens=mnt,
        max_seq_len=e["max_seq_len"],
        kv_cache_config=KvCacheConfig(max_tokens=e.get("kv_cache_max_tokens"),
                                      free_gpu_memory_fraction=e["free_gpu_memory_fraction"],
                                      enable_block_reuse=e["enable_block_reuse"],
                                      **(e.get("kv_cache") or {})),
        cuda_graph_config=cuda_graph_config,
        disable_overlap_scheduler=not e.get("overlap_scheduler", True),
        attn_backend=e.get("attn_backend", "TRTLLM"),
    )
    try:
        assert_ready(require_hits=e.get("cuda_graphs", True))
    except Exception:
        llm.shutdown()
        raise
    return llm
