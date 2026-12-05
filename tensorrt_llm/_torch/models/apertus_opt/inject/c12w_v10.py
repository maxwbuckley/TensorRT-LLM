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
"""c12w_v10: experimental R15z packed-only c12w with exact per-layer scratch.

Unfinished candidate (ApertusBench codex-fusion task 11): TTFT regresses
+11.6% (b8) / +20.5% (1k, b1) against v8, TPOT improves 15-16%, KV capacity
132,000 vs 86,912 tokens. Requires the dense kv12 t16 copy and sched_guard t18
that R15z was measured with (feature ``c12w_v10`` lists them). See
README-c12w.md and ``c12w/v10_runtime.py``.
"""

import os

from ..c12w import V10_BASE_ENTRIES, require_active

# runtime_r15z.configure() popped these; the port refuses them instead of
# silently changing the user's environment.
_FORBIDDEN_ENV = ("APERTUS_V7_SCATTER", "APERTUS_V6_SCATTER", "APERTUS_FA2_REFERENCE",
                  "APERTUS_KV12_FDS", "APERTUS_KV12_FUSED", "TLLM_FMHA_LIBS")
_installed = []


def install():
    if _installed:
        return
    require_active(V10_BASE_ENTRIES, "c12w_v10")
    present = [k for k in _FORBIDDEN_ENV if os.environ.get(k)]
    if present:
        raise RuntimeError(f"c12w_v10 (R15z) was measured without {present}; unset them")
    if os.environ.get("APERTUS_KV12_LAYOUT") != "dense" or os.environ.get("APERTUS_QKR_ALL") != "1":
        raise RuntimeError("c12w_v10 needs APERTUS_KV12_LAYOUT=dense and APERTUS_QKR_ALL=1")
    from ..c12w import open_archive, v10_runtime

    open_archive()
    v10_runtime.install()
    _installed.append(v10_runtime)


def prebuild():
    from ..c12w import v10_routes
    from ..c12w.cuda_backend import prebuild as decoder

    decoder()
    v10_routes.prebuild()


def status():
    return _installed[0].status() if _installed else dict(installed=False)


def assert_ready(*, require_hits=False):
    if not _installed:
        raise RuntimeError("c12w_v10: not installed")
    _installed[0].assert_ready(require_hits=require_hits)
