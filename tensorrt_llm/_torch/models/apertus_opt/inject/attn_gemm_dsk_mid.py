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
# Vendored from ApertusBench origin/agent/claude-attn:agents/scripts/t11/gemm_dsk_mid.py (sha256 a7b0646f2d73).
"""gemm_dsk_mid: gemm_dsk's kernel at the CUDA-graph batches M = 24..64 (claude-attn task 11).

Same mechanism as gemm_dsk (a copy with its own kernel file, pins and counters, so both can be listed); list it
after gemm_stack_v4 so that its routes override v4's at the keys both claim.


Kernel: kbench/problems/gemm_decode_mid/<KERNEL_FILE> (sha256-pinned; full decision in agents/notes/claude-attn.md).
The file's ROUTES table maps (M, N, K) -> (config, split count); each config is one instantiation of the same CUDA
source, loaded with kbench.cuda.load_cached (exact hashed .so, never builds). Prebuild on the CPU first:

    APERTUS_INJECT= python -m apertus_bench.inject prebuild gemm_dsk_mid

Mechanism: cooperatively wraps UnquantizedLinearMethod.apply (functools.wraps, so it composes after gemm_graph /
up_xielu_lut, which must be listed first in APERTUS_INJECT) and ApertusModel.__init__ (binds the four projections
of every layer and allocates the split-K workspace and counters outside meta-init). A bound call whose
(M, N, K) is in ROUTES, bf16, contiguous, no bias, runs the kernel *only while a CUDA graph is being captured*
(decode); eager calls (prefill, warmup) and every other key fall through to the previous apply unchanged, so
for routed keys this entry overrides gemm_graph's route. Precision: bf16 in/out, fp32 accumulation and fp32
split-K partials summed in a fixed split order (deterministic). Graph replays share one workspace per model;
the executor serialises forwards, and the per-tile counters are reset by the kernel itself.
Scope: SM120, TP1/PP1, Apertus-v1.5-8B shapes.
"""
from __future__ import annotations

import collections
import functools
import hashlib
import os
from pathlib import Path

from ._attn_paths import ROOT  # vendored: kbench/problems/... -> kernels/attn/...
KERNEL_FILE = os.environ.get("APERTUS_DSK_MID_KERNEL", "dsk_mid2.py")
KERNEL = ROOT / "kbench/problems/gemm_decode_mid" / KERNEL_FILE
PINS = {"dsk_mid2.py": "f415244bb075", "dsk_mid3.py": "52ae191d0b8f"}  # file -> sha256 prefix
KERNEL_SHA256_PREFIX = os.environ.get("APERTUS_DSK_MID_SHA", PINS.get(KERNEL_FILE, ""))
OPS = tuple(os.environ.get("APERTUS_DSK_MID_OPS", "qkv,o,up,down").split(","))
PROJECTIONS = {"qkv": (6144, 4096), "o": (4096, 4096), "up": (21504, 4096), "down": (4096, 21504)}

_state = {"installed": False, "init": None, "apply": None, "ns": None}
_models = []
_hits = collections.Counter()
_fallbacks = collections.Counter()


def _kernel_namespace():
    text = KERNEL.read_text()
    sha = hashlib.sha256(text.encode()).hexdigest()
    if not KERNEL_SHA256_PREFIX or not sha.startswith(KERNEL_SHA256_PREFIX):
        raise RuntimeError(f"gemm_dsk_mid: {KERNEL.name} sha256 {sha[:12]} != pinned {KERNEL_SHA256_PREFIX!r}")
    head = text.split("\n_exts = ", 1)[0]  # constants, sources and pure-Python planning; no cuda.load
    ns: dict = {"__name__": "gemm_dsk_mid_kernel", "__file__": str(KERNEL)}
    exec(compile(head, str(KERNEL), "exec"), ns)
    return ns


def _load(ns, loader):
    return {name: loader("gemm_dsk", ns["CUDA_SRC"], ns["CPP_SRC"], ns["FUNCTIONS"],
                         extra_cuda_cflags=ns["config_flags"](name))
            for name in ns["CONFIGS"]}


def prebuild():
    from kbench import cuda
    _load(_kernel_namespace(), cuda.load)


class _Runtime:
    def __init__(self, ns, exts):
        import torch
        if torch.cuda.get_device_capability() != (12, 0):
            raise RuntimeError("gemm_dsk_mid requires SM120")
        self.ns, self.exts = ns, exts
        self.device = torch.cuda.current_device()
        floats, tiles = 1, 1
        for (m, n, k), (cfg, s) in ns["ROUTES"].items():
            floats = max(floats, int(exts[cfg].dsk_workspace_floats(m, n, s)))
            tiles = max(tiles, int(exts[cfg].dsk_tiles(n)))
        # Per model; one executor serialises forwards and graph replays, so all layers and batches share it.
        self.ws = torch.empty(floats, dtype=torch.float32, device="cuda")
        self.counters = torch.zeros(tiles, dtype=torch.int32, device="cuda")

    def run(self, x, w, route):
        import torch
        cfg, s = route
        out = torch.empty((x.shape[0], w.shape[0]), dtype=x.dtype, device=x.device)
        self.exts[cfg].dsk(x, w, out, self.ws, self.counters, s)
        return out


def install():
    if _state["installed"]:
        return
    import torch
    from kbench import cuda
    from tensorrt_llm._torch.models.modeling_apertus import ApertusModel
    from tensorrt_llm._torch.modules.linear import Linear, UnquantizedLinearMethod

    if set(OPS) - PROJECTIONS.keys():
        raise ValueError(f"gemm_dsk_mid: unknown APERTUS_DSK_OPS {OPS}")
    ns = _kernel_namespace()
    exts = _load(ns, cuda.load_cached)
    routes = {key: r for key, r in ns["ROUTES"].items() if any(key[1:] == PROJECTIONS[op] for op in OPS)}
    _state["ns"], _state["routes"] = ns, routes
    original_init, original_apply = ApertusModel.__init__, UnquantizedLinearMethod.apply

    @functools.wraps(original_init)
    def init(model, model_config):
        original_init(model, model_config)
        mapping = model_config.mapping
        if mapping.tp_size != 1 or mapping.pp_size != 1:
            raise RuntimeError("gemm_dsk_mid supports TP1/PP1 only")
        from torch.utils._python_dispatch import _disable_current_modes
        with _disable_current_modes():
            runtime = _Runtime(ns, exts)
        if not runtime.ws.is_cuda or not runtime.counters.is_cuda:
            raise RuntimeError("gemm_dsk_mid workspace was intercepted by meta initialization")
        bound = collections.Counter()
        for layer in model.layers:
            for op, linear in (("qkv", layer.self_attn.qkv_proj), ("o", layer.self_attn.o_proj),
                               ("up", layer.mlp.up_proj), ("down", layer.mlp.down_proj)):
                if op not in OPS:
                    continue
                if not isinstance(linear, Linear):
                    raise RuntimeError(f"Apertus {op} is no longer a Linear")
                linear._apertus_gemm_dsk_mid = (runtime, op)
                bound[op] += 1
        if not model.layers or any(bound[op] != len(model.layers) for op in OPS):
            raise RuntimeError(f"gemm_dsk_mid failed to bind all projections: {bound}")
        _models.append({"layers": len(model.layers), "bound": dict(bound),
                        "workspace_bytes": runtime.ws.numel() * 4})

    @functools.wraps(original_apply)
    def apply(method, module, input, bias):
        binding = getattr(module, "_apertus_gemm_dsk_mid", None)
        if binding is not None and torch.cuda.is_current_stream_capturing():
            runtime, op = binding
            w = module.weight
            eligible = (isinstance(input, torch.Tensor) and input.ndim >= 2 and input.is_cuda
                        and input.dtype == torch.bfloat16 and w.dtype == torch.bfloat16 and w.ndim == 2
                        and input.device.index == runtime.device and w.device == input.device
                        and input.is_contiguous() and w.is_contiguous() and bias is None
                        and not module.use_custom_cublas_mm and tuple(w.shape) == PROJECTIONS[op]
                        and input.shape[-1] == w.shape[1]
                        and input.data_ptr() % 16 == 0 and w.data_ptr() % 16 == 0)
            if eligible:
                x = input.view(-1, input.shape[-1])
                route = routes.get((x.shape[0], w.shape[0], x.shape[1]))
                if route is not None:
                    _hits[f"{op}:M{x.shape[0]}:{route[0]}:s{route[1]}"] += 1
                    return runtime.run(x, w, route).view(*input.shape[:-1], w.shape[0])
            _fallbacks[op] += 1
        return original_apply(method, module, input, bias)

    ApertusModel.__init__ = init
    UnquantizedLinearMethod.apply = apply
    _state.update(installed=True, init=init, apply=apply)


def assert_ready(*, require_hits=False):
    from tensorrt_llm._torch.models.modeling_apertus import ApertusModel
    from tensorrt_llm._torch.modules.linear import UnquantizedLinearMethod
    from . import patch_is_active
    if (not patch_is_active(ApertusModel.__init__, _state["init"])
            or not patch_is_active(UnquantizedLinearMethod.apply, _state["apply"])):
        raise RuntimeError("gemm_dsk_mid patch was replaced")
    if not _models:
        raise RuntimeError("No Apertus model saw gemm_dsk_mid; worker patch is missing")
    if require_hits:
        hit_ops = {label.split(":", 1)[0] for label in _hits}
        missing = set(OPS) - hit_ops
        if missing:
            raise RuntimeError(f"gemm_dsk_mid: no captured calls for {sorted(missing)}")


def status():
    routes = _state.get("routes") or {}
    return {"kernel": KERNEL.name, "ops": list(OPS), "models": list(_models),
            "routes": [[*k, *v] for k, v in sorted(routes.items())],
            "capture_calls": dict(_hits), "calls_eager_or_capture": dict(_hits),
            "fallbacks": dict(_fallbacks), "decode_graphs_only": True,
            "precision_policy": "bf16 in/out; fp32 accumulation and split-K partials, fixed split order",
            "counters_note": "Python calls during capture only; graph replays do not increment"}
