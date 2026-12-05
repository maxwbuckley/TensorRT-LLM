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
"""c12w (lossless 12-bit BF16 weights) presets; see README-c12w.md.

All need ``TRTLLM_APERTUS_C12W_ARCHIVE`` (see ``c12w/__init__.py``) and the
matching engine config under ``plans/c12w/``.
"""

from __future__ import annotations

from .. import Feature, register
from ..c12w import V8MIXED_ENTRIES, V10_BASE_ENTRIES
from .v8 import V8_ENTRIES, V8_ENV

assert V8_ENTRIES == V8MIXED_ENTRIES, "c12w v9 presets were measured on exactly the v8mixed entries"

_ATTN = ("kv12", "spec")
_C12W = ("c12w_dual16", "c12w_packed16", "c12w_v10")

register(
    Feature(
        name="c12w_dual16",
        description=(
            "v9 dual16 (recommended small-batch latency profile): v8mixed plus c12w packed copies of "
            "all 129 projections kept next to the BF16 weights; the R30 bit-exact c12w kernels serve "
            "pure decode at M in {1,2,4,8,16}, everything else stays v8mixed. B1-B16 TPOT -19..-20% vs "
            "v8mixed; large batches regress and KV shrinks to ~9.7k tokens: use plans/c12w/dual16.yaml "
            "(kv_cache_config.max_tokens 9216). Includes v8mixed."
        ),
        entries=V8MIXED_ENTRIES + ("c12w_workspace_alias", "c12w_dual16"),
        env_defaults=dict(V8_ENV),
        conflicts=("v8", *[c for c in _C12W if c != "c12w_dual16"], *_ATTN),
    )
)

register(
    Feature(
        name="c12w_packed16",
        description=(
            "v9 packed16: v8mixed with all 129 BF16 projections replaced by c12w (saves 2.43 GB, "
            "~106k KV tokens); R30 at pure decode M<=16, every other key reconstructs the exact BF16 "
            "weight into one shared scratch first (B1 TTFT +105%, C72/C128 TPOT +111%/+97%). "
            "Includes v8mixed."
        ),
        entries=V8MIXED_ENTRIES + ("c12w_packed16",),
        env_defaults=dict(V8_ENV),
        conflicts=("v8", *[c for c in _C12W if c != "c12w_packed16"], *_ATTN),
    )
)

register(
    Feature(
        name="c12w_v10",
        description=(
            "EXPERIMENTAL, UNFINISHED (R15z): packed-only c12w (133 c12w routes, exact two-slot scratch "
            "fallback) on V8's GEMM stack with dense kv12 (t16 copy) and sched_guard (t18 copy) as "
            "measured. TPOT -15..-16% vs v8 but TTFT +12..21%; KV 132,000 vs 86,912 tokens. Use "
            "plans/c12w/v10.yaml (host_cache_size 0)."
        ),
        entries=V10_BASE_ENTRIES + ("c12w_v10",),
        env_defaults={
            "APERTUS_QKR_ALL": "1",
            "TRTLLM_XIELU_CUDA": "1",
            "APERTUS_KV12_LAYOUT": "dense",
            "APERTUS_SCHED_GUARD": "replay",
        },
        conflicts=("v8", "v8mixed", *[c for c in _C12W if c != "c12w_v10"], *_ATTN),
    )
)
