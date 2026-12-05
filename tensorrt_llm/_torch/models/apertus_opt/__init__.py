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
"""Experimental Apertus optimizations, each behind a flag. All are off by default.

``modeling_apertus`` calls :func:`install_from_env` when it is imported, which
happens in the process that builds the model (TRT-LLM imports model modules
lazily, only for the architecture being loaded). Patches are therefore installed
before the model, KV cache manager and scheduler are constructed, and only when an
Apertus checkpoint is being loaded.

Flags (see README.md in this directory for every feature and its knobs):
- ``TRTLLM_APERTUS_OPT``: comma-separated feature names, e.g. ``v8mixed`` or
  ``v8mixed,sched_guard``. Features are defined in ``features/*.py``.
- ``TRTLLM_APERTUS_INJECT``: expert override, a comma-separated list of raw entry
  names (``inject/<name>.py``) installed in order, bypassing feature presets.
- ``TRTLLM_APERTUS_OPT_STRICT=1``: fail model construction if any requested patch
  did not bind (default: log a warning and continue on the stock path).

Each entry module implements ``install()``, ``status()`` and
``assert_ready(*, require_hits=False)``; installation verifies its patch point,
and every patched call falls back to the stock path when its eligibility
conditions are not met.
"""

from __future__ import annotations

import importlib
import os
import pkgutil
from dataclasses import dataclass, field
from typing import Callable

from tensorrt_llm.logger import logger

from . import _jit


@dataclass(frozen=True)
class Feature:
    """A user-facing flag: an ordered set of entries plus their settings."""

    name: str
    description: str
    entries: tuple[str, ...]
    # Knobs the validated recipe sets. Applied with setdefault, so a user's
    # explicit value wins.
    env_defaults: dict[str, str] = field(default_factory=dict)
    # Features that cannot be combined with this one.
    conflicts: tuple[str, ...] = ()
    # Called after every entry is installed, before the model is built.
    post_install: Callable[[], None] | None = None


FEATURES: dict[str, Feature] = {}

_ENTRY_PACKAGE = __name__ + ".inject"
_active: dict[str, object] = {}
_requested: tuple[str, ...] | None = None


def register(feature: Feature) -> Feature:
    if feature.name in FEATURES:
        raise ValueError(f"Duplicate Apertus feature {feature.name!r}")
    FEATURES[feature.name] = feature
    return feature


def _load_features() -> None:
    from . import features

    for info in pkgutil.iter_modules(features.__path__):
        importlib.import_module(f"{features.__name__}.{info.name}")


def _split(raw: str, what: str) -> tuple[str, ...]:
    names = tuple(s.strip() for s in raw.split(",")) if raw.strip() else ()
    if any(not n for n in names):
        raise ValueError(f"Empty {what} entry in {raw!r}")
    if len(set(names)) != len(names):
        raise ValueError(f"Duplicate {what} entries in {raw!r}")
    return names


def requested_features() -> tuple[Feature, ...]:
    names = _split(os.environ.get("TRTLLM_APERTUS_OPT", ""), "TRTLLM_APERTUS_OPT")
    if not names:
        return ()
    _load_features()
    unknown = sorted(set(names) - FEATURES.keys())
    if unknown:
        raise ValueError(
            f"Unknown TRTLLM_APERTUS_OPT features {unknown}; known: {sorted(FEATURES)}"
        )
    chosen = tuple(FEATURES[n] for n in names)
    for feature in chosen:
        clash = sorted(set(feature.conflicts) & set(names))
        if clash:
            raise ValueError(f"Apertus feature {feature.name!r} cannot be combined with {clash}")
    return chosen


def requested_entries() -> tuple[str, ...]:
    raw = os.environ.get("TRTLLM_APERTUS_INJECT", "")
    if raw.strip():
        return _split(raw, "TRTLLM_APERTUS_INJECT")
    entries: list[str] = []
    for feature in requested_features():
        entries.extend(e for e in feature.entries if e not in entries)
    return tuple(entries)


def install_from_env() -> dict:
    """Install the requested features. Safe to call more than once per process."""
    global _requested
    features = () if os.environ.get("TRTLLM_APERTUS_INJECT", "").strip() else requested_features()
    entries = requested_entries()
    if _requested is not None:
        if entries != _requested:
            raise RuntimeError(
                "TRTLLM_APERTUS_OPT/TRTLLM_APERTUS_INJECT changed after the Apertus "
                "patches were installed; use a fresh process for each configuration"
            )
        return status()
    if not entries:
        _requested = ()
        return {}
    for feature in features:
        for key, value in feature.env_defaults.items():
            os.environ.setdefault(key, value)
    _jit.install_kbench_alias()
    for name in entries:
        if name not in _active:
            module = importlib.import_module(f"{_ENTRY_PACKAGE}.{name}")
            module.install()
            _active[name] = module
    for feature in features:
        if feature.post_install is not None:
            feature.post_install()
    _requested = entries
    logger.info(
        f"Apertus optimizations installed: features={[f.name for f in features]} "
        f"entries={list(entries)}"
    )
    return status()


def assert_ready(*, require_hits: bool = False) -> dict:
    for module in _active.values():
        module.assert_ready(require_hits=require_hits)
    return status()


def check_ready_after_warmup() -> None:
    """Called once the engine has warmed up and captured its CUDA graphs."""
    if not _active:
        return
    try:
        assert_ready(require_hits=False)
    except Exception as error:
        if os.environ.get("TRTLLM_APERTUS_OPT_STRICT") == "1":
            raise
        logger.warning(f"Apertus optimization readiness check failed: {error}")
    logger.info(f"Apertus optimization status: {status()}")


def status() -> dict:
    return {name: module.status() for name, module in _active.items()}


def active_entries() -> tuple[str, ...]:
    return tuple(_active)
