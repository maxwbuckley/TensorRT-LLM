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
# Vendored from ApertusBench origin/agent/codex-fusion@2109d09010:agents/task11/vendor_guard_t18/sched_guard.py
"""sched_guard (claude-attn t17): runtime liveness guard for TRT-LLM's V2 MAX_UTILIZATION scheduler.

APERTUS_SCHED_GUARD = replay (default) | resv | resv=F | off (t18: default-on in every arm; off opts out). The logic lives in agents/scripts/t17/guard17.py (copied next
to this module as _guard17.py by mktree17.sh); see its docstring for the mechanism and rules A-D."""
import os

from ..c12w import guard17_t18 as g

_state = {"installed": False, "spec": None}


def install():
    if _state["installed"]:
        return
    spec = os.environ.get("APERTUS_SCHED_GUARD", "replay")
    if spec == "off":
        raise RuntimeError("sched_guard: listed in APERTUS_INJECT but APERTUS_SCHED_GUARD=off")
    if spec not in ("replay", "resv") and not spec.startswith("resv="):
        raise RuntimeError(f"sched_guard: unsupported APERTUS_SCHED_GUARD={spec!r}")
    g.install(spec)
    _state.update(installed=True, spec=spec)


def status():
    return {"installed": _state["installed"], "spec": _state["spec"], **g.stats()}


def assert_ready(require_hits=False):
    if not _state["installed"]:
        raise RuntimeError("sched_guard: not installed")
    from tensorrt_llm._torch.pyexecutor.scheduler import scheduler_v2 as sv
    if sv.KVCacheV2Scheduler._try_schedule_context_full.__module__ != g.__name__:
        raise RuntimeError("sched_guard: scheduler patch replaced")


def prebuild():
    """Nothing to compile (pure Python scheduler patch)."""
