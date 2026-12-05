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
"""File locations and registry lookups shared by the ``attn`` area's vendored entries.

The vendored ApertusBench modules address their kernels and plans relative to
the ApertusBench repository root (``ROOT / "kbench/problems/<problem>/<file>"``,
``ROOT / "agents/scripts/t16/kv12d_base.json"``), and several knobs
(``APERTUS_KV12D_FDS``, ``APERTUS_FDS_KERNEL``, ...) take such repository-relative
paths. :data:`ROOT` keeps that addressing and resolves it inside this package:

- ``kbench/problems/<problem>/<file>`` -> ``kernels/attn/<problem>/<file>``
- ``agents/scripts/<task>/<file>.json`` -> ``plans/attn/<file>.json``
- a bare ``<problem>/<file>`` -> ``kernels/attn/<problem>/<file>``
- an absolute path is used as given.
"""

from __future__ import annotations

from pathlib import Path, PurePosixPath

from ..paths import KERNELS_DIR, PLANS_DIR

KERNELS = KERNELS_DIR / "attn"
PLANS = PLANS_DIR / "attn"

_KBENCH = "kbench/problems"
_PLAN_FILES = {
    "agents/scripts/t15/kv12_base.json": "kv12_base.json",
    "agents/scripts/t16/kv12d_base.json": "kv12d_base.json",
}


class _RepoRoot:
    """Stands in for the ApertusBench checkout root; ``ROOT / rel`` returns a Path."""

    def __truediv__(self, rel) -> Path:
        text = str(rel)
        if Path(text).is_absolute():
            return Path(text)
        posix = str(PurePosixPath(text))
        if posix == _KBENCH:
            return KERNELS
        if posix.startswith(_KBENCH + "/"):
            return KERNELS / posix[len(_KBENCH) + 1:]
        if posix in _PLAN_FILES:
            return PLANS / _PLAN_FILES[posix]
        if posix.startswith(("agents/", "apertus_bench/")):
            raise FileNotFoundError(f"{posix} is not vendored into the attn area")
        return KERNELS / posix

    def __repr__(self) -> str:
        return f"<ApertusBench root -> {KERNELS}>"


ROOT = _RepoRoot()


def requested_entries() -> set[str]:
    """Entry names requested in this process (``TRTLLM_APERTUS_OPT`` / ``TRTLLM_APERTUS_INJECT``)."""
    from .. import requested_entries as _requested

    return set(_requested())


def requested_original_names() -> set[str]:
    """Requested entries under their ApertusBench names: ``attn_kv12`` counts as ``kv12``.

    Used for the original "X supersedes Y" checks, which must hold whichever
    area's copy of Y was requested.
    """
    names = requested_entries()
    return names | {n[len("attn_"):] for n in names if n.startswith("attn_")}
