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
"""First entry of the ``kv12`` and ``spec`` features: refuse, before anything is patched, a
process that also requests entries of other Apertus stacks.

kv12 and spec were measured as whole stacks on claude-attn's GEMM routes. The ``v8`` /
``v8mixed`` features ship their own ``fa2_prefill``, ``xqa_qkr`` and ``blkoff_bounded``
(codex-fusion versions) and c12w its own KV path; they patch the same attention, GEMM and
KV-cache hooks, so any non-``attn_`` entry next to these features is an error.
"""

from ._attn_paths import requested_entries

_state = {"installed": False, "entries": ()}


def install():
    entries = tuple(requested_entries())
    foreign = [name for name in entries if not name.startswith("attn_")]
    if foreign:
        raise RuntimeError(
            "Apertus kv12/spec: entries of another Apertus stack are requested as well "
            f"({foreign}); kv12 and spec replace the same attention / GEMM / KV-cache paths and cannot be "
            "combined with the v8, v8mixed or c12w features. Request one stack per process."
        )
    _state.update(installed=True, entries=entries)


def status():
    return dict(_state)


def assert_ready(*, require_hits=False):
    if not _state["installed"]:
        raise RuntimeError("attn_exclusive: not installed")
    return status()


def prebuild():
    return None
