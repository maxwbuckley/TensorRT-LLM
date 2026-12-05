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
# Vendored from ApertusBench origin/agent/claude-attn:apertus_bench/inject/gemm_prefill_ws.py (sha256 9880dbcc9226).
"""gemm_prefill_ws: claude-attn's persistent TMA stream-K bf16 GEMM for Apertus prefill qkv/o/down projections.

Kernel: kbench/problems/gemm_prefill_ws/<KERNEL_FILE> (sha256-pinned), loaded with kbench.cuda.load_cached
(exact hashed .so, never builds); prebuild on the CPU first:

    APERTUS_INJECT= python -m apertus_bench.inject prebuild gemm_prefill_ws

Mechanism: cooperatively wraps UnquantizedLinearMethod.apply (functools.wraps, so it composes with gemm_stack,
which must be listed first in APERTUS_INJECT) and ApertusModel.__init__ (binds the qkv/o/down Linear of every
layer and allocates the kernel's workspace outside meta-init). A bound call with M >= MIN_M tokens, bf16,
contiguous, no bias and the exact projection shape runs the kernel; everything else goes to the previous
apply unchanged. up_proj is not touched (codex-fusion's up+xIELU LUT owns prefill up). Decode steps
(M <= 256) and CUDA graphs never reach the kernel.
Scope: SM120, TP1/PP1, Apertus-v1.5-8B shapes.
"""
from __future__ import annotations

import collections
import functools
import hashlib
import os
from pathlib import Path

from ._attn_paths import ROOT  # vendored: kbench/problems/... -> kernels/attn/...
KERNEL_FILE = os.environ.get("APERTUS_GEMM_WS_KERNEL", "ws_frozen.py")
KERNEL = ROOT / "kbench/problems/gemm_prefill_ws" / KERNEL_FILE
# ws_frozen.py = var/ws_256x128_s4_g16.py (decision 20261030-104936-claude-attn-e577), M >= 1024.
# ws_dispatch.py (opt-in, APERTUS_GEMM_WS_KERNEL=ws_dispatch.py): same source as two instantiations, 256x128 and
# 128x256, picked per call by row padding, and its own MIN_M (384) for mixed/short prefill forwards.
PINS = {"ws_frozen.py": "ae4d74af9868", "ws_dispatch.py": "d23b3bfb8c8b"}
KERNEL_SHA256_PREFIX = os.environ.get("APERTUS_GEMM_WS_SHA", PINS.get(KERNEL_FILE, ""))
FUNCTIONS = ["gemm_ws_workspace_floats", "gemm_ws"]
MIN_M = None  # set from the kernel file (ws_frozen: 1024) unless APERTUS_GEMM_WS_MIN_M overrides it
PROJECTIONS = {"qkv": (6144, 4096), "o": (4096, 4096), "down": (4096, 21504)}

_state = {"installed": False, "ext": None, "init": None, "apply": None}
_models = []
_hits = collections.Counter()
_fallbacks = collections.Counter()


def _kernel_source():
    text = KERNEL.read_text()
    sha = hashlib.sha256(text.encode()).hexdigest()
    if not KERNEL_SHA256_PREFIX or not sha.startswith(KERNEL_SHA256_PREFIX):
        raise RuntimeError(f"gemm_prefill_ws: {KERNEL.name} sha256 {sha[:12]} != pinned {KERNEL_SHA256_PREFIX!r}")
    head = text.split("\n_ext", 1)[0]   # everything before the first cuda.load
    ns: dict = {}
    exec(compile(head, str(KERNEL), "exec"), ns)  # constants and source strings only
    flag_sets = [ns["FLAGS_TALL"], ns["FLAGS_WIDE"]] if "FLAGS_TALL" in ns else [ns["FLAGS"]]
    min_m = int(os.environ.get("APERTUS_GEMM_WS_MIN_M", ns.get("MIN_M", 1024)))
    return ns["CUDA_SRC"], ns["CPP_SRC"], flag_sets, min_m


def prebuild():
    from kbench import cuda
    src, cpp, flag_sets, _ = _kernel_source()
    for flags in flag_sets:
        cuda.load("gemm_prefill_ws", src, cpp, FUNCTIONS, extra_cuda_cflags=flags)


class _Runtime:
    def __init__(self, exts):
        import torch
        if torch.cuda.get_device_capability() != (12, 0):
            raise RuntimeError("gemm_prefill_ws requires SM120")
        self.exts = exts   # [256x128] or [256x128, 128x256]; they share one workspace layout
        ext = exts[0]
        self.device = torch.cuda.current_device()
        self.sms = torch.cuda.get_device_properties(self.device).multi_processor_count
        # Per model; one executor serialises forwards, so layers share it.
        self.ws = torch.empty(ext.gemm_ws_workspace_floats(self.sms), dtype=torch.float32, device="cuda")
        self.flags = torch.zeros(self.sms, dtype=torch.int32, device="cuda")

    def run(self, x, w):
        import torch
        out = torch.empty((x.shape[0], w.shape[0]), dtype=x.dtype, device=x.device)
        m = x.shape[0]
        ext = (self.exts[1] if len(self.exts) > 1 and -(-m // 128) * 128 < -(-m // 256) * 256
               else self.exts[0])
        ext.gemm_ws(x, w, out, self.ws, self.flags, self.sms)
        return out


def install():
    if _state["installed"]:
        return
    import torch
    from kbench import cuda
    from tensorrt_llm._torch.models.modeling_apertus import ApertusModel
    from tensorrt_llm._torch.modules.linear import Linear, UnquantizedLinearMethod

    global MIN_M
    src, cpp, flag_sets, MIN_M = _kernel_source()
    exts = [cuda.load_cached("gemm_prefill_ws", src, cpp, FUNCTIONS, extra_cuda_cflags=f) for f in flag_sets]
    _state["ext"] = exts
    original_init, original_apply = ApertusModel.__init__, UnquantizedLinearMethod.apply

    @functools.wraps(original_init)
    def init(model, model_config):
        original_init(model, model_config)
        mapping = model_config.mapping
        if mapping.tp_size != 1 or mapping.pp_size != 1:
            raise RuntimeError("gemm_prefill_ws supports TP1/PP1 only")
        from torch.utils._python_dispatch import _disable_current_modes
        with _disable_current_modes():
            runtime = _Runtime(exts)
        if not runtime.ws.is_cuda or not runtime.flags.is_cuda:
            raise RuntimeError("gemm_prefill_ws workspace was intercepted by meta initialization")
        bound = collections.Counter()
        for layer in model.layers:
            for op, linear in (("qkv", layer.self_attn.qkv_proj), ("o", layer.self_attn.o_proj),
                               ("down", layer.mlp.down_proj)):
                if not isinstance(linear, Linear):
                    raise RuntimeError(f"Apertus {op} is no longer a Linear")
                linear._apertus_gemm_ws = (runtime, op)
                bound[op] += 1
        if not model.layers or any(bound[op] != len(model.layers) for op in PROJECTIONS):
            raise RuntimeError(f"gemm_prefill_ws failed to bind all projections: {bound}")
        _models.append({"layers": len(model.layers), "bound": dict(bound), "sms": runtime.sms})

    @functools.wraps(original_apply)
    def apply(method, module, input, bias):
        binding = getattr(module, "_apertus_gemm_ws", None)
        if binding is not None:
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
                if x.shape[0] >= MIN_M and not torch.cuda.is_current_stream_capturing():
                    _hits[op] += 1
                    return runtime.run(x, w).view(*input.shape[:-1], w.shape[0])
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
        raise RuntimeError("gemm_prefill_ws patch was replaced")
    if not _models:
        raise RuntimeError("No Apertus model saw gemm_prefill_ws; worker patch is missing")
    # Startup warmup need not run a >= MIN_M prefill, so hits are not required here; e2e records them in
    # the run's injection status, and the A/B is read only if every projection was hit.


def status():
    return {"kernel": KERNEL.name, "min_m": MIN_M, "models": list(_models), "hits": dict(_hits),
            "calls_eager_or_capture": dict(_hits),  # key read by codex-fusion's teacher gates
            "fallbacks": dict(_fallbacks)}
