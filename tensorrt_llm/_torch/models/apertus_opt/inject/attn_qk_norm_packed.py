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
# Vendored from ApertusBench origin/agent/codex-fusion:apertus_bench/inject/qk_norm_packed.py (sha256 aab8438aa7ed).
"""Bit-exact packed QK norm, scoped to the validated Apertus attention path."""
from collections import Counter
import functools
import os

import torch

from . import patch_is_active
from ._attn_fusion_source import load, PINS, require_trt_build

_source = None
_patched_init = _patched_preprocess = None
_models = []
_hits, _captures, _fallbacks = Counter(), Counter(), Counter()


def prebuild():
    load("qk_pack", prebuild=True)


def install():
    global _source, _patched_init, _patched_preprocess
    if _patched_init is not None:
        return
    require_trt_build()
    from tensorrt_llm._torch.models.modeling_apertus import ApertusModel, ApertusAttention
    # Installed FlashInfer uses CuTe by default. The arithmetic pin was derived
    # from that implementation; the CUDA alternate has a different reduction.
    if os.environ.get("FLASHINFER_USE_CUDA_NORM", "0") == "1":
        raise RuntimeError("qk_norm_packed requires the validated CuTe norm implementation")
    _source = load("qk_pack")
    original_init = ApertusModel.__init__
    original_preprocess = ApertusAttention.preprocess_qkv

    @functools.wraps(original_init)
    def init(model, model_config):
        original_init(model, model_config)
        mapping = model_config.mapping
        if (mapping.tp_size, mapping.pp_size, mapping.cp_size) != (1, 1, 1):
            raise RuntimeError("qk_norm_packed supports TP1/PP1/CP1 only")
        if torch.cuda.get_device_capability() != (12, 0):
            raise RuntimeError("qk_norm_packed requires SM120")
        import flashinfer.norm
        if flashinfer.norm._use_cuda_norm(torch.device("cuda", torch.cuda.current_device())):
            raise RuntimeError("qk_norm_packed requires active CuTe norm dispatch")
        for layer in model.layers:
            a = layer.self_attn
            if not (isinstance(a, ApertusAttention) and a.rope_fusion
                    and a.support_fused_qkv and not a.fuse_qk_norm_rope
                    and not a.skip_rope and not a.attn_output_gate
                    and a.is_qk_norm and not a.use_gemma_rms_norm
                    and (a.num_heads, a.num_key_value_heads, a.head_dim) == (32, 8, 128)
                    and a.q_norm.variance_epsilon == a.k_norm.variance_epsilon
                    and not a.q_norm.use_cuda_tile and not a.k_norm.use_cuda_tile):
                raise RuntimeError("Apertus attention no longer matches validated packed-norm contract")
            a._apertus_qk_packed = True
        if not model.layers:
            raise RuntimeError("No Apertus attention layers to bind")
        _models.append({"layers": len(model.layers), "bound": len(model.layers)})

    @functools.wraps(original_preprocess)
    def preprocess(attention, qkv, position_ids):
        if getattr(attention, "_apertus_qk_packed", False):
            qw, kw = attention.q_norm.weight, attention.k_norm.weight
            if (isinstance(qkv, torch.Tensor) and qkv.ndim == 2
                    and qkv.is_cuda and qkv.dtype == torch.bfloat16
                    and qkv.shape[1] == 6144 and qkv.is_contiguous()
                    and qw.dtype == kw.dtype == torch.bfloat16
                    and qw.device == kw.device == qkv.device
                    and qw.is_contiguous() and kw.is_contiguous()
                    and qw.shape == kw.shape == (128,)):
                label = f"M{qkv.shape[0]}"
                _hits[label] += 1
                if torch.cuda.is_current_stream_capturing():
                    _captures[label] += 1
                out = _source.ext.packed(qkv, qw, kw, qw, qw,
                    attention.q_norm.variance_epsilon, False, 4)
                # Backend RoPE and KV insertion see the same packed bytes.
                return out, None, None, None
            _fallbacks["ineligible"] += 1
        return original_preprocess(attention, qkv, position_ids)

    _patched_init, _patched_preprocess = init, preprocess
    ApertusModel.__init__ = init
    ApertusAttention.preprocess_qkv = preprocess


def assert_ready(*, require_hits=False):
    from tensorrt_llm._torch.models.modeling_apertus import ApertusModel, ApertusAttention
    if (not patch_is_active(ApertusModel.__init__, _patched_init)
            or not patch_is_active(ApertusAttention.preprocess_qkv, _patched_preprocess)):
        raise RuntimeError("qk_norm_packed patch was replaced")
    if not _models:
        raise RuntimeError("No Apertus model saw qk_norm_packed")
    if require_hits and (not _hits or not _captures):
        raise RuntimeError("qk_norm_packed has no executed/captured route")


def status():
    return {"source_sha": PINS["qk_pack"][1], "models": list(_models),
            "calls_eager_or_capture": dict(_hits), "capture_calls": dict(_captures),
            "fallback_calls": dict(_fallbacks)}
