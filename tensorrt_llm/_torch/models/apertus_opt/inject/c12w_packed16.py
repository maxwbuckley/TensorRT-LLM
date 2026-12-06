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
"""c12w_packed16: v9 "packed16" small-decode c12w routes (ApertusBench agents/task10/stack.py).

See README-c12w.md. Requires the v8mixed entries installed first (the feature
preset lists them); installs v8mixed's mixed-route guard first if needed, then
``v9_stack.install('packed16')``.
"""

from ..c12w import V8MIXED_ENTRIES, install_v8mixed_guard, require_active

MODE = "packed16"
_installed = []


def install():
    if _installed:
        return
    base = V8MIXED_ENTRIES + (("c12w_workspace_alias",) if MODE == "dual16" else ())
    require_active(base, "c12w_" + MODE)
    install_v8mixed_guard()
    from ..c12w import open_archive, v9_stack

    open_archive()  # fail at install, before model load, if the archive is missing or wrong
    v9_stack.install(MODE)
    _installed.append(v9_stack)


def prebuild():
    from ..c12w import v9_stack

    v9_stack.prebuild()


def status():
    return _installed[0].status() if _installed else dict(installed=False)


def assert_ready(*, require_hits=False):
    if not _installed:
        raise RuntimeError("c12w_" + MODE + ": not installed")
    # The original readiness rule: one model, load hook active, every packed
    # array uploaded, and all 25 R30 keys (M 1,2,4,8,16 x 5 projections)
    # captured in CUDA graphs (packed16: also every dense weight released).
    # Without require_hits, an eager engine is ready once installed and loaded.
    from ..c12w import assert_v9_ready

    assert_v9_ready(_installed[0], require_hits=require_hits)
