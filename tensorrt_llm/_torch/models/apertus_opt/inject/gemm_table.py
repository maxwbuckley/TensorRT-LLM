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
# Vendored from ApertusBench 3a56c9438365:apertus_bench/inject/gemm_table.py
"""Apertus-only adapter around the promoted, source-pinned bf16 table."""
from __future__ import annotations

from collections import Counter
import functools
import hashlib
import importlib.util

import torch

from ._v8_common import PROBLEMS, kernel_loader, lt_version_mismatch

_DIRECTORY = PROBLEMS / "gemm_decode"
_TABLE_SHA = "2c57a7081b215714035fe52b194bf1af94b3574f28fa20a0c6db13385d55a19b"  # promoted by full job 20261029-204257-codex-gemm-6d67
_PROJECTIONS = {"qkv": (6144, 4096), "o": (4096, 4096),
                "up": (21504, 4096), "down": (4096, 21504)}
_table = None
_original_apply = None
_original_init = None
_patched_apply = None
_patched_init = None
_models = []
_hits = Counter()
_fallbacks = Counter()
_captures = Counter()
_active_projections = tuple(_PROJECTIONS)


def load_table(*, prebuild=False):
    """Load frozen Python and exact cached binaries; prebuild is CPU-only."""
    path = _DIRECTORY / "best_table.py"
    if hashlib.sha256(path.read_bytes()).hexdigest() != _TABLE_SHA:
        raise RuntimeError("Promoted best_table.py changed; revalidate and update injection pin")
    spec = importlib.util.spec_from_file_location("apertus_injected_gemm_table", path)
    table = importlib.util.module_from_spec(spec)
    # Frozen helpers import kbench.cuda.load at module scope. Keep their source
    # and binary hashes unchanged while prohibiting compilation in the engine.
    with kernel_loader(prebuild):
        spec.loader.exec_module(table)
    return table


def prebuild():
    load_table(prebuild=True)


class Runtime:
    def __init__(self, table):
        if torch.cuda.get_device_capability() != (12, 0):
            raise RuntimeError("gemm_table requires SM120")
        self.device = torch.cuda.current_device()
        self.table = table
        self.helpers = table._modules
        lt = self.helpers["lt"]
        self.lt_plans = {}
        lt_tactics = table._LT_TACTICS
        if lt._ext.lt_version() != lt._EXPECTED_LT_VERSION:
            # Frozen cuBLASLt algos are only valid for the build they were tuned on:
            # drop the lt routes (they fall back to the original apply) unless strict.
            dropped = sorted(key for key, route in table._ROUTES.items() if route == "lt")
            lt_version_mismatch("gemm_table", lt._ext.lt_version(), lt._EXPECTED_LT_VERSION, dropped)
            for key in dropped:
                del table._ROUTES[key]
            lt_tactics = {}
        for key, config in lt_tactics.items():
            algo = lt._ext.configure_algo(*key, config)
            if not algo:
                raise RuntimeError(f"gemm_table tactic rejected: {key}, {config}")
            self.lt_plans[key] = algo
        # One executor serializes model forwards (including graph replays).
        # Scratch is shared across its layers/shapes, never across model instances.
        # Distinct families get independent buffers. Outputs use torch's capture
        # allocator, just as TRT-LLM's own Linear does; they must not be reused
        # while a caller may still hold them.
        self.scratch = {
            "lt": torch.empty(32 * 1024**2, dtype=torch.uint8, device="cuda"),
            "cutlass": torch.empty(64 * 1024**2, dtype=torch.uint8, device="cuda"),
            "stream": torch.empty(8 * 1024**2, dtype=torch.uint8, device="cuda"),
            "up128": torch.empty(1, dtype=torch.uint8, device="cuda"),
        }
        for kind, helper in self.helpers.items():
            if kind not in self.scratch:
                self.scratch[kind] = torch.empty(helper._WORKSPACE_BYTES,
                    dtype=torch.uint8, device="cuda")

    def execute(self, x, w, key, route):
        out = torch.empty((key[0], key[1]), dtype=x.dtype, device=x.device)
        helper = self.helpers[route]
        plan = self.lt_plans[key] if route == "lt" else helper._plans[key]
        if route == "lt":
            helper._ext.execute(x, w, out, self.scratch[route], plan)
        else:
            helper._ext.execute(x, w, out, self.scratch[route], *plan)
        return out


def install(*, projections=None):
    global _table, _original_apply, _original_init, _patched_apply, _patched_init, _active_projections
    selected = tuple(_PROJECTIONS) if projections is None else tuple(projections)
    if not selected or len(set(selected)) != len(selected) or set(selected) - _PROJECTIONS.keys():
        raise ValueError(f"Invalid GEMM projection filter: {selected}")
    selected = tuple(op for op in _PROJECTIONS if op in selected)
    if _patched_apply is not None:
        if selected != _active_projections:
            raise RuntimeError("Conflicting GEMM projection filters; use one injection entry per process")
        return
    from tensorrt_llm._torch.models.modeling_apertus import ApertusModel
    from tensorrt_llm._torch.modules.linear import Linear, UnquantizedLinearMethod

    _table = load_table()
    allowed_shapes = {_PROJECTIONS[op] for op in selected}
    _table._ROUTES = {key: route for key, route in _table._ROUTES.items() if key[1:] in allowed_shapes}
    _table._LT_TACTICS = {key: tactic for key, tactic in _table._LT_TACTICS.items() if key[1:] in allowed_shapes}
    _active_projections = selected
    _original_apply = UnquantizedLinearMethod.apply
    _original_init = ApertusModel.__init__

    @functools.wraps(_original_init)
    def init(model, model_config):
        _original_init(model, model_config)
        mapping = model_config.mapping
        if mapping.tp_size != 1 or mapping.pp_size != 1:
            raise RuntimeError("gemm_table injection supports TP1/PP1 only")
        # TRT-LLM constructs the model under MetaInitMode, which redirects
        # even explicit-device empty() calls to meta. Scratch is runtime state,
        # so allocate it outside parameter-initialization dispatch modes.
        from torch.utils._python_dispatch import _disable_current_modes
        with _disable_current_modes():
            runtime = Runtime(_table)
        if any(not buffer.is_cuda for buffer in runtime.scratch.values()):
            raise RuntimeError("gemm_table scratch was intercepted by meta initialization")
        bound = Counter()
        for layer in model.layers:
            projections = {"qkv": layer.self_attn.qkv_proj,
                           "o": layer.self_attn.o_proj,
                           "up": layer.mlp.up_proj, "down": layer.mlp.down_proj}
            for op, linear in projections.items():
                if op not in selected:
                    continue
                if not isinstance(linear, Linear):
                    raise RuntimeError(f"Apertus {op} is no longer a Linear")
                linear._apertus_gemm = (runtime, op)
                bound[op] += 1
        if not model.layers or any(bound[op] != len(model.layers) for op in selected):
            raise RuntimeError(f"gemm_table failed to bind all projections: {bound}")
        _models.append({"layers": len(model.layers), "bound": dict(bound),
                        "device": runtime.device})

    @functools.wraps(_original_apply)
    def apply(method, module, input, bias):
        binding = getattr(module, "_apertus_gemm", None)
        if binding is None:
            return _original_apply(method, module, input, bias)
        runtime, op = binding
        w = module.weight
        # Metadata only: no item(), device-to-host copy, synchronization or
        # contiguous() allocation. Unlisted M/shape retains the original method.
        eligible = (isinstance(input, torch.Tensor) and input.ndim >= 2
                    and input.is_cuda and input.dtype == torch.bfloat16
                    and w.is_cuda and w.dtype == torch.bfloat16 and w.ndim == 2
                    and input.device == w.device and input.device.index == runtime.device
                    and input.is_contiguous() and w.is_contiguous()
                    and bias is None and not module.use_custom_cublas_mm
                    and tuple(w.shape) == _PROJECTIONS[op]
                    and input.shape[-1] == w.shape[1]
                    and input.data_ptr() % 16 == 0 and w.data_ptr() % 16 == 0)
        if eligible:
            x = input.view(-1, input.shape[-1])
            key = (x.shape[0], w.shape[0], x.shape[1])
            route = _table._ROUTES.get(key)
            if route is not None:
                label = f"{op}:M{key[0]}:{route}"
                _hits[label] += 1
                if torch.cuda.is_current_stream_capturing():
                    _captures[label] += 1
                out = runtime.execute(x, w, key, route)
                return out.view(*input.shape[:-1], w.shape[0])
        _fallbacks[op] += 1
        return _original_apply(method, module, input, bias)

    _patched_init, _patched_apply = init, apply
    ApertusModel.__init__ = init
    UnquantizedLinearMethod.apply = apply


def assert_ready(*, require_hits=False):
    from tensorrt_llm._torch.models.modeling_apertus import ApertusModel
    from tensorrt_llm._torch.modules.linear import UnquantizedLinearMethod
    from . import patch_is_active
    if (not patch_is_active(ApertusModel.__init__, _patched_init)
            or not patch_is_active(UnquantizedLinearMethod.apply, _patched_apply)):
        raise RuntimeError("gemm_table patch was replaced")
    if not _models:
        raise RuntimeError("No Apertus model saw gemm_table; worker patch is missing")
    if require_hits:
        hit_ops = {label.split(":", 1)[0] for label in _hits}
        captured_ops = {label.split(":", 1)[0] for label in _captures}
        missing_hits = set(_active_projections) - hit_ops
        missing_capture = set(_active_projections) - captured_ops
        if missing_hits or missing_capture:
            raise RuntimeError("gemm_table startup is incomplete: "
                               f"missing executed projections={sorted(missing_hits)}, "
                               f"missing captured projections={sorted(missing_capture)}")


def status():
    return {"table_sha": _TABLE_SHA, "models": list(_models),
            "active_projections": list(_active_projections),
            "calls_eager_or_capture": dict(_hits), "capture_calls": dict(_captures),
            "fallback_calls": dict(_fallbacks),
            "scratch_bytes_per_model": 104 * 1024**2 + 1,
            "counters_note": "Python calls during eager/capture only; graph replays do not increment"}
