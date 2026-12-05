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
"""Shared helpers for the ``v8`` entries (see README-v8.md).

- Locations of the vendored kernels (``kernels/v8``, ApertusBench's ``kbench/problems``
  layout) and plans (``plans/v8``).
- Kernel loaders that translate the absolute include paths frozen inside the vendored
  kernel sources (they were compiled against ``/mnt/drive2/...`` checkouts) to this
  checkout's headers. The kernel files stay byte-identical, so every sha256 pin in
  them and in the plans still holds; only the compiled extension's content-addressed
  name changes with the include path.
- The source pins recorded in the frozen plans name ApertusBench paths; they are
  checked against the vendored copies through ``plans/v8/PROVENANCE.json``.
"""

from __future__ import annotations

import functools
import hashlib
import json
import os
from contextlib import contextmanager
from pathlib import Path
from unittest.mock import patch

from tensorrt_llm.logger import logger

from .. import _jit, paths

PROBLEMS = paths.KERNELS_DIR / "v8"
PLANS = paths.PLANS_DIR / "v8"
PROVENANCE = PLANS / "PROVENANCE.json"

# Frozen in the vendored sources; mapped to this checkout, longest prefix first.
_TRANSLATIONS = (
    ("/mnt/drive2/trtllm-build/cpp/build/_deps/cutlass-src/include", paths.trt_cutlass_include),
    ("/mnt/drive2/trtllm-build/cpp", paths.trt_cpp_dir),
    (
        "/mnt/drive2/trtllm-venv/lib/python3.12/site-packages/flashinfer/data/cutlass/include",
        paths.flashinfer_cutlass_include,
    ),
)
# ApertusBench files a plan pins that were replaced, not vendored.
_REPLACED_PINS = {
    "apertus_bench/inject/__init__.py": "replaced by apertus_opt/inject/__init__.py (registry)",
}

_real_load = _jit.load
_real_load_cached = _jit.load_cached


def _rewrite(value):
    if isinstance(value, str):
        start = value.find("/mnt/drive2/")
        while start != -1:
            if not any(value.startswith(old, start) for old, _ in _TRANSLATIONS):
                raise RuntimeError(
                    "Vendored v8 kernel source references an unmapped path "
                    f"{value[start:start + 80]!r}"
                )
            start = value.find("/mnt/drive2/", start + 1)
        for old, new in _TRANSLATIONS:
            if old in value:
                value = value.replace(old, str(new()))
        return value
    if isinstance(value, (list, tuple)):
        return type(value)(_rewrite(v) for v in value)
    return value


def load(*args, **kwargs):
    """Build (or reuse) an extension; ``kbench.cuda.load`` for the vendored sources."""
    return _real_load(*_rewrite(args), **{k: _rewrite(v) for k, v in kwargs.items()})


def load_cached(*args, **kwargs):
    """Import the prebuilt extension (builds on a miss when TRTLLM_APERTUS_JIT_BUILD=1)."""
    # _jit.load_cached builds through the module-global ``load``; keep it the real one
    # even while kernel_loader() has replaced it for frozen table modules.
    with patch.object(_jit, "load", _real_load):
        return _real_load_cached(*_rewrite(args), **{k: _rewrite(v) for k, v in kwargs.items()})


@contextmanager
def kernel_loader(prebuild: bool):
    """While frozen table modules execute, route their module-scope ``cuda.load`` calls."""
    with patch.object(_jit, "load", load if prebuild else load_cached):
        yield


def sha256(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


@functools.lru_cache(maxsize=1)
def _provenance_by_source() -> dict:
    records = json.loads(PROVENANCE.read_text())
    return {rec["source_path"]: (vendored, rec) for vendored, rec in records.items()}


def check_runtime_pin(source_path: str, expected: str) -> None:
    """Check a plan's pin on an ApertusBench file against its vendored copy."""
    if source_path in _REPLACED_PINS:
        return
    hit = _provenance_by_source().get(source_path)
    if hit is None:
        raise RuntimeError(f"v8: pinned source {source_path} was not vendored")
    vendored, record = hit
    if record["source_sha256"] != expected:
        raise RuntimeError(f"v8: {vendored} was vendored from a different {source_path} than the plan pins")
    if sha256(paths.PACKAGE_DIR / vendored) != record["vendored_sha256"]:
        raise RuntimeError(f"v8: vendored file {vendored} changed; revalidate and update PROVENANCE.json")


def strict() -> bool:
    return os.environ.get("TRTLLM_APERTUS_OPT_STRICT") == "1"


def lt_version_mismatch(entry: str, found: int, expected: int, keys) -> None:
    """The frozen cuBLASLt algos are valid only for the cuBLASLt build they were tuned
    on. Raise under TRTLLM_APERTUS_OPT_STRICT=1; otherwise drop those routes."""
    message = (
        f"{entry}: cuBLASLt {found} != {expected}, the version its frozen algos were tuned "
        f"on; routes {list(keys)} fall back to the previous dispatch"
    )
    if strict():
        raise RuntimeError(message)
    logger.warning(message)
