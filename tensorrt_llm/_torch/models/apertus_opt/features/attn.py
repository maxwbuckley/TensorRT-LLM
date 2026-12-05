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
"""claude-attn's attention features: kv12, spec and sched_guard (see README-attn.md).

Each preset is the exact entry list and environment of the arm it was measured
with in ApertusBench (claude-attn tasks 17-20), including claude-attn's GEMM
stack (gemm_stack_v4 + lm_head_graph, codex's prefill/decode split-K kernels,
packed QK norm and the up+xIELU LUT GEMM), vendored under ``attn_`` names.
"""

from __future__ import annotations

from .. import Feature, active_entries, register

# claude-attn's "MID" stack (agents/scripts/t19/ab19.sh, t20/ab20.sh), install order as measured.
_GEMM_HEAD = ("attn_gemm_stack_v4", "attn_qk_norm_packed", "attn_up_xielu_lut")
_GEMM_TAIL = ("attn_gemm_prefill_ws", "attn_gemm_dsk", "attn_gemm_dsk_mid")
SCHED_GUARD = "attn_sched_guard"

# Every kv12 / spec stack starts with attn_exclusive: it refuses other stacks' entries before anything is patched.
# t18/t19 arm kv12dh / kv12dhc: MID without fa2_prefill, then kv12 and blkoff_bounded (sched_guard default-on).
KV12_ENTRIES = (
    "attn_exclusive",
    *_GEMM_HEAD,
    *_GEMM_TAIL,
    "attn_kv12_checkpoint",
    "attn_kv12",
    "attn_blkoff_bounded",
    SCHED_GUARD,
)
KV12_ENV = {
    "APERTUS_KV12_LAYOUT": "dense",
    "APERTUS_KV12_HOST_TIER": "1",
    "APERTUS_KV12_CHUNK": "1",
    "APERTUS_SCHED_GUARD": "replay",
    "TRTLLM_XIELU_CUDA": "1",
}

# t20 arm adapt: MID (with the t19 fa2_prefill fork), fds_qkr (t20), blkoff_bounded (t19 fork), sa_draft_fix.
SPEC_ENTRIES = (
    "attn_exclusive",
    *_GEMM_HEAD,
    "attn_fa2_prefill",
    *_GEMM_TAIL,
    "attn_fds_qkr",
    "attn_blkoff_bounded",
    "attn_sa_draft_fix",
    SCHED_GUARD,
)
SPEC_ENV = {
    "APERTUS_SPEC_STACK": "1",
    "APERTUS_SPEC_MAX_TOKENS": "64",
    "APERTUS_FDS_KERNEL": "kbench/problems/attn_decode_split/fds_final.py",
    "APERTUS_QKR_ALL": "1",
    "APERTUS_SCHED_GUARD": "replay",
    "TRTLLM_XIELU_CUDA": "1",
}

# Other areas' features patch the same GEMM / attention / KV-cache hooks with different routes; no combination of
# them with kv12 or spec was measured.
_OTHER_STACKS = ("v8mixed", "v8", "c12w")


def _only_attn_entries(feature: str):
    def check() -> None:
        foreign = [e for e in active_entries() if not e.startswith("attn_")]
        if foreign:
            raise RuntimeError(
                f"Apertus feature {feature!r} was measured as a whole stack and cannot be combined with "
                f"entries of other features: {foreign}"
            )

    return check


register(
    Feature(
        name="kv12",
        description=(
            "Lossless 12-bit KV cache, dense layout (+26.6% KV tokens on Apertus-v1.5-8B), with "
            "TRT-LLM's host tier and chunked prefill, on claude-attn's GEMM stack; includes "
            "blkoff_bounded and sched_guard. Needs KVCacheManagerV2, 32-token blocks, no block reuse."
        ),
        entries=KV12_ENTRIES,
        env_defaults=dict(KV12_ENV),
        conflicts=("spec", *_OTHER_STACKS),
        post_install=_only_attn_entries("kv12"),
    )
)

register(
    Feature(
        name="spec",
        description=(
            "claude-attn's best native stack with the linear speculative-verify path (fds_qkr "
            "pseudo-sequences, APERTUS_SPEC_STACK=1) and the SA draft-buffer stride fix, for "
            "SADecodingConfig with a draft_len_schedule (plans/attn/spec_adaptive.yaml)."
        ),
        entries=SPEC_ENTRIES,
        env_defaults=dict(SPEC_ENV),
        conflicts=("kv12", *_OTHER_STACKS),
        post_install=_only_attn_entries("spec"),
    )
)

register(
    Feature(
        name="sched_guard",
        description=(
            "Liveness guard for the V2 scheduler: no recompute-pause replay longer than "
            "max_num_tokens without chunked prefill (TRT-LLM issue 21826). Pure Python; combines "
            "with any feature."
        ),
        entries=(SCHED_GUARD,),
        env_defaults={"APERTUS_SCHED_GUARD": "replay"},
    )
)
