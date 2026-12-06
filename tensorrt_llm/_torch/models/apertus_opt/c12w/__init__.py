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
"""c12w: lossless 12-bit storage of Apertus' BF16 projection weights.

The vendored ApertusBench runtime (format ``apertus-c12w-v3-mma-registers``)
lives in this subpackage; kernels are under ``kernels/c12w`` and plans under
``plans/c12w``. Nothing here installs a patch on import: the inject entries
``c12w_*`` do. See README-c12w.md.

Environment:
- ``TRTLLM_APERTUS_C12W_ARCHIVE``: directory of the packed archive written by
  ``python -m tensorrt_llm._torch.models.apertus_opt.c12w_pack``. Required by
  every c12w feature.
- ``TRTLLM_APERTUS_C12W_MANIFEST_SHA256``: expected sha256 of the archive's
  ``manifest.json``. Defaults to the archive every measurement used. Set it to
  the value ``c12w_pack`` prints for a freshly packed archive (the manifest
  records wall time, so a re-pack has a different manifest hash), or to
  ``any`` to accept any complete v3 archive. The per-file hashes and the
  load-time check of every loaded BF16 bit (``replacement.verify_specs``) run
  regardless.
"""

from __future__ import annotations

import hashlib
import importlib.util
import os
import sys
from pathlib import Path

ARCHIVE_ENV = "TRTLLM_APERTUS_C12W_ARCHIVE"
MANIFEST_ENV = "TRTLLM_APERTUS_C12W_MANIFEST_SHA256"


def archive_root() -> Path:
    raw = os.environ.get(ARCHIVE_ENV, "").strip()
    if not raw:
        raise RuntimeError(
            f"{ARCHIVE_ENV} is not set; pack the checkpoint with "
            "`python -m tensorrt_llm._torch.models.apertus_opt.c12w_pack --model <ckpt> "
            "--out <dir>` and point the variable at <dir>"
        )
    root = Path(raw).expanduser()
    if not (root / "manifest.json").is_file():
        raise RuntimeError(f"{ARCHIVE_ENV}={root} has no manifest.json")
    return root


def open_archive():
    """Open the configured archive with the vendored loader's checks."""
    from .archive import EXPECTED_MANIFEST_SHA256, Archive, sha

    root = archive_root()
    expected = os.environ.get(MANIFEST_ENV, "").strip() or EXPECTED_MANIFEST_SHA256
    if expected == "any":
        expected = sha(root / "manifest.json")
    return Archive(root, expected)


def load_kernel(path: Path):
    """Import a vendored kernel file by path, once per path (as kbench did)."""
    path = Path(path).resolve()
    name = "apertus_c12w_" + hashlib.sha256(str(path).encode()).hexdigest()[:16]
    module = sys.modules.get(name)
    if module is None:
        spec = importlib.util.spec_from_file_location(name, path)
        module = importlib.util.module_from_spec(spec)
        sys.modules[name] = module
        try:
            spec.loader.exec_module(module)
        except BaseException:
            del sys.modules[name]
            raise
    return module


# The v8mixed entries v9 (dual16/packed16) was measured on, in install order
# (apertus_bench.inject.apply() of APERTUS_INJECT, then the mixed guard).
V8MIXED_ENTRIES = ("gemm_stack_v7", "qk_norm_packed", "up_xielu_lut", "xqa_qkr", "blkoff_bounded")
# The DENSE entry list of task11/runtime.py plus guard_fair's default-on sched_guard.
V10_BASE_ENTRIES = ("gemm_stack_v7", "qk_norm_packed", "up_xielu_lut", "c12w_kv12_t16", "blkoff_bounded",
                    "c12w_sched_guard_t18")


def require_active(entries, who: str) -> None:
    """Fail unless ``entries`` were installed before ``who``, in this order."""
    from .. import active_entries

    active = list(active_entries())
    missing = [e for e in entries if e not in active]
    if missing:
        raise RuntimeError(
            f"{who} was measured on top of {list(entries)} and needs them installed first; "
            f"missing {missing}. Use the c12w feature presets (TRTLLM_APERTUS_OPT), not raw entries."
        )
    positions = [active.index(e) for e in entries]
    if positions != sorted(positions):
        raise RuntimeError(f"{who}: base entries installed out of order: {active}")


def install_v8mixed_guard() -> None:
    """Install v8mixed's mixed-route guard now, as v9's release.install() did
    (after the V8 entries, before workspace sharing and the c12w stack). The
    v8mixed feature's own post_install then sees it is already active."""
    from ..features.v8 import install_mixed_guard

    install_mixed_guard()


def assert_v9_ready(stack, *, require_hits: bool) -> None:
    """Readiness for the v9 stack (``c12w_dual16`` / ``c12w_packed16``).

    With ``require_hits`` this is the measured rule (``v9_stack.assert_ready``): every
    R30 key captured in a CUDA graph. Without it, an engine that captured no graphs
    (eager mode) passes once the stack is installed and loaded; one that captured any
    must have captured them all.
    """
    if require_hits or stack._state.get("captures"):
        stack.assert_ready()
        return
    from tensorrt_llm._torch.pyexecutor.model_loader import ModelLoader

    from ..inject import patch_is_active

    models = stack._models
    if len(models) != 1 or not patch_is_active(ModelLoader.load, stack._state["load"]):
        raise RuntimeError(f"c12w: expected one model loaded through the c12w hook, got {len(models)}")
    if not models[0]["backend"].arena.status()["all_arrays_uploaded"]:
        raise RuntimeError("c12w: packed weights not all uploaded")
    if stack._state["base_mode"] in ("packed", "pipe") and not models[0]["runtime"].status()[
        "all_dense_parameters_released"
    ]:
        raise RuntimeError("c12w: dense weights not released")
