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
"""c12w_workspace_alias: share V7's transient LT/execute workspaces (v9 dual16).

Runs ``c12w/workspace_alias.install()`` (ApertusBench agents/task10) after the
v8mixed entries and the mixed-route guard, before ``c12w_dual16``: the
``ModelLoader.load`` wrappers then nest as in the measured arm (the stack's
load wraps the alias's). Saves 258,605,060 B of V7 scratch on Apertus-8B.
"""

from ..c12w import V8MIXED_ENTRIES, install_v8mixed_guard, require_active

_installed = []


def install():
    if _installed:
        return
    require_active(V8MIXED_ENTRIES, "c12w_workspace_alias")
    install_v8mixed_guard()
    from ..c12w import workspace_alias

    workspace_alias.install()
    _installed.append(workspace_alias)


def status():
    return _installed[0].status() if _installed else dict(installed=False)


def assert_ready(*, require_hits=False):
    if not _installed:
        raise RuntimeError("c12w_workspace_alias: not installed")
    records = _installed[0].status()["records"]
    if len(records) != 1 or records[0]["saved_bytes"] <= 0:
        raise RuntimeError(f"c12w_workspace_alias: model load did not alias V7 workspaces: {records}")
