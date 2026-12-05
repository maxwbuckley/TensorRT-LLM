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
# Vendored from ApertusBench origin/agent/codex-fusion:apertus_bench/inject/up_xielu_lut.py (sha256 41b990bacfb1).
"""Apertus BF16 LUT epilogue at M>=1024; gemm_table owns selected smaller M."""
from collections import Counter
import functools

import torch

from . import patch_is_active
from ._attn_fusion_source import load, PINS, require_trt_build

_source = None
_patched_init = _patched_forward = _patched_cache = None
_models = []
_activations = []
_hits, _captures, _fallbacks = Counter(), Counter(), Counter()
_tables = 0


def prebuild():
    load("up_xielu", prebuild=True)


def coefficients(a):
    return (a.a_p, a.a_n, a.beta_value, a.eps_value)


def linear_eligible(up):
    from tensorrt_llm._torch.modules.linear import UnquantizedLinearMethod
    return (type(up.quant_method) is UnquantizedLinearMethod
            and up.mapping.tp_size == up.mapping.cp_size == 1
            and up.bias is None and not up.gather_output
            and not up.use_custom_cublas_mm and not up.use_cute_dsl_bf16_gemm
            and getattr(up, "pre_quant_scale", None) is None
            and up.weight.is_cuda and up.weight.dtype == torch.bfloat16
            and up.weight.is_contiguous() and up.weight.shape == (21504, 4096))


def install():
    global _source, _patched_init, _patched_forward, _patched_cache
    if _patched_init is not None:
        return
    require_trt_build()
    from tensorrt_llm._torch.models.modeling_apertus import ApertusModel
    from tensorrt_llm._torch.modules.mlp import MLP
    from tensorrt_llm._torch.modules.xielu import XIELU, _xielu_op_available
    if not _xielu_op_available():
        raise RuntimeError("up_xielu_lut requires the native xIELU CUDA op enabled")
    _source = load("up_xielu")
    original_init = ApertusModel.__init__
    original_forward = MLP.forward
    original_cache = XIELU.cache_derived_state

    @functools.wraps(original_init)
    def init(model, model_config):
        original_init(model, model_config)
        mapping = model_config.mapping
        if (mapping.tp_size, mapping.pp_size, mapping.cp_size) != (1, 1, 1):
            raise RuntimeError("up_xielu_lut supports TP1/PP1/CP1 only")
        if torch.cuda.get_device_capability() != (12, 0):
            raise RuntimeError("up_xielu_lut requires SM120")
        for layer in model.layers:
            mlp = layer.mlp
            if type(mlp) is not MLP or type(mlp.activation) is not XIELU:
                raise RuntimeError("Apertus MLP no longer matches validated xIELU contract")
            mlp._apertus_up_lut = True
            mlp.activation._apertus_up_lut = True
            mlp.activation.register_buffer("_apertus_lut", None, persistent=False)
            mlp.activation._apertus_lut_coeffs = None
            _activations.append(mlp.activation)
        if not model.layers:
            raise RuntimeError("No Apertus MLP layers to bind")
        _models.append({"layers": len(model.layers), "bound": len(model.layers)})

    @functools.wraps(original_cache)
    def cache(activation):
        global _tables
        original_cache(activation)
        if getattr(activation, "_apertus_up_lut", False):
            if torch.cuda.is_current_stream_capturing():
                raise RuntimeError("up_xielu_lut must be prepared before graph capture")
            device = activation.alpha_p.device
            if device.type != "cuda":
                raise RuntimeError("xIELU derived state was refreshed before CUDA weight loading")
            coeffs = coefficients(activation)
            # Weight load / post-load lifecycle only, never the inference call.
            # Native op defines the table including signed zeros and NaNs.
            from torch.utils._python_dispatch import _disable_current_modes
            with _disable_current_modes():
                bits = torch.arange(65536, device=device, dtype=torch.int32).to(torch.int16)
                table = torch.ops.trtllm.xielu(bits.view(torch.bfloat16), *coeffs)
            activation._apertus_lut = table
            activation._apertus_lut_coeffs = coeffs
            _tables += 1

    @functools.wraps(original_forward)
    def forward(mlp, x, lora_params=None):
        if getattr(mlp, "_apertus_up_lut", False):
            a = mlp.activation
            if (lora_params is None and not torch.is_grad_enabled()
                    and isinstance(x, torch.Tensor) and x.ndim == 2 and x.is_cuda
                    and x.dtype == torch.bfloat16 and x.is_contiguous()
                    and x.shape[1] == 4096 and 1024 <= x.shape[0] <= 8192
                    and linear_eligible(mlp.up_proj)
                    and a._apertus_lut is not None
                    and a._apertus_lut.device == x.device == mlp.up_proj.weight.device
                    and coefficients(a) == a._apertus_lut_coeffs):
                label = f"M{x.shape[0]}"
                _hits[label] += 1
                if torch.cuda.is_current_stream_capturing():
                    _captures[label] += 1
                activated = _source.ext.patch_adapter(x, mlp.up_proj.weight, a._apertus_lut)
                return mlp.down_proj(activated)
            _fallbacks["native_or_gemm_table"] += 1
        return original_forward(mlp, x, lora_params=lora_params)

    _patched_init, _patched_forward, _patched_cache = init, forward, cache
    ApertusModel.__init__ = init
    MLP.forward = forward
    XIELU.cache_derived_state = cache


def assert_ready(*, require_hits=False):
    from tensorrt_llm._torch.models.modeling_apertus import ApertusModel
    from tensorrt_llm._torch.modules.mlp import MLP
    from tensorrt_llm._torch.modules.xielu import XIELU
    if (not patch_is_active(ApertusModel.__init__, _patched_init)
            or not patch_is_active(MLP.forward, _patched_forward)
            or not patch_is_active(XIELU.cache_derived_state, _patched_cache)):
        raise RuntimeError("up_xielu_lut patch was replaced")
    if not _models:
        raise RuntimeError("No Apertus model saw up_xielu_lut")
    if _tables < sum(m["bound"] for m in _models):
        raise RuntimeError("up_xielu_lut tables were not prepared after weight loading")
    if any(a._apertus_lut is None or coefficients(a) != a._apertus_lut_coeffs
           for a in _activations):
        raise RuntimeError("up_xielu_lut has a missing or stale per-layer table")
    # Decode startup captures M<=128 only; the prefill-only route is exercised
    # by TRT's prefill warmup (and checked again by model validation).
    if require_hits and not _hits:
        raise RuntimeError("up_xielu_lut has no executed prefill route")


def status():
    return {"source_sha": PINS["up_xielu"][1], "models": list(_models),
            "tables_prepared": _tables, "calls_eager_or_capture": dict(_hits),
            "capture_calls": dict(_captures), "fallback_calls": dict(_fallbacks),
            "dispatch": "LUT at 1024<=M<=8192; gemm_table/native at all other M",
            "capture_note": "prefill is eager in TRT-LLM; fresh-input capture/replay validated separately"}
