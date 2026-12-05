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
# Vendored from ApertusBench 3a56c9438365:apertus_bench/inject/fa2_prefill.py
"""fa2_prefill: claude-attn's FlashAttention-2 style sm120 context attention in TRT-LLM's TRTLLM backend.

Kernel: kbench/problems/attn_prefill/var/ws_m128_n64_s2_b1_qs_inj.py, the promoted ws_m128_n64_s2_b1_qs
(decision job 20261030-025828-claude-attn-5d3d: 1.382x vs TRT-LLM's sm120 skip_softmax FMHA on causal
bf16 prefill, 1k-8k tokens) with an output-parameter entry; device code byte-identical. Loaded with
kbench.cuda.load_cached (exact hashed .so, never builds); prebuild on the CPU first:

    APERTUS_INJECT= python -m apertus_bench.inject prebuild fa2_prefill

Mechanism. TRT-LLM selects an FMHA library per attention call from an ordered registry
(attention/backends/fmha/registry.py; FmhaManager is built per attention layer at model
construction). install() inserts `Fa2PrefillFmha`, a FallbackFmha subclass, just before "fallback".
It claims only batches with context requests (FmhaManager caches the choice per batch-shape
bucket; generation-only batches, i.e. every CUDA-graph decode step, keep the stock fallback). For
an eligible batch it runs, for the context tokens only:
  1. thop.trtllm_gen_context_preprocess with paged_context_fmha=False: the same
     invokeQKVPreprocessing the stock thop context path runs (RoPE applied in place to the packed
     QKV, K/V appended to the paged cache), so the attention kernel sees the stock inputs;
  2. the fa2ws kernel on the packed QKV (PACKED_QKV, padding removed, cu_q_seqlens from step 1),
     writing the context rows of the layer's output buffer;
and hands any generation tokens of a mixed batch to the stock thop op as a generation-only call on
the compacted tail (seq_offset = num_contexts, as the op does for MLA phase calls).
Anything else defers to the stock op unchanged (FallbackFmha.forward on the whole batch): cached
prefix (KV reuse / chunked prefill), sliding window, sinks, custom masks, spec decoding, beams,
cross attention, quantised KV, non-bf16, other head layouts, unexpected strides. Deferrals are
counted by reason in status().

Scope: SM120, TP1, 32 q / 8 kv heads, head_dim 128, q_scaling 1, TRTLLM attention backend.

Gate-only modes (never timing arms): APERTUS_FA2_REFERENCE=bf16p is an ideal bf16 flash-attention
error model (fp32 scores, P rounded to bf16 before P.V, fp32 normaliser). APERTUS_FA2_REFERENCE=fp32 replaces the kernel with exact fp32 attention
(torch SDPA on the fp32-cast post-RoPE Q/K/V, GQA, causal; output rounded to bf16), with the same
preprocess, routing and fallbacks. APERTUS_FA2_REFERENCE=sdpa_bf16 is a control: PyTorch's bundled
FlashAttention-2 (SDPA FLASH_ATTENTION backend only) on the bf16 post-RoPE Q/K/V, i.e. a second,
independent production bf16 kernel, to measure the normal scatter between correct bf16 kernels. It isolates context-attention error in model-level gates
(agents/scripts/fa2_gate.py); it is slow and never a timing arm.
"""
from __future__ import annotations

import collections
import dataclasses
import hashlib
import math

from ._v8_common import PROBLEMS, load, load_cached

KERNEL = PROBLEMS / "attn_prefill/var/ws_m128_n64_s2_b1_qs_inj.py"
KERNEL_SHA256_PREFIX = "7c4dc7d20e4e"
LIB_NAME = "fa2_prefill_sm120"

_state = {"installed": False, "ext": None, "cls": None, "mode": "kernel"}
_stats = {"instances": 0, "context_calls": 0, "context_tokens": 0, "mixed_splits": 0,
          "max_context_len": 0, "deferred": collections.Counter()}


def _kernel_source():
    """CUDA_SRC, CPP_SRC, FUNCTIONS, FLAGS of the pinned kernel file, without its cuda.load call."""
    text = KERNEL.read_text()
    sha = hashlib.sha256(text.encode()).hexdigest()
    if not sha.startswith(KERNEL_SHA256_PREFIX):
        raise RuntimeError(f"fa2_prefill: {KERNEL.name} sha256 {sha[:12]} != pinned {KERNEL_SHA256_PREFIX}")
    head = text.split("\n_ext = cuda.load(", 1)[0]
    ns: dict = {}
    exec(compile(head, str(KERNEL), "exec"), ns)  # constants and source strings only
    return ns["CUDA_SRC"], ns["CPP_SRC"], ns["FUNCTIONS"], ns["FLAGS"]


def prebuild():
    src, cpp, fns, flags = _kernel_source()
    load("attn_prefill_fa2ws", src, cpp, fns, extra_cuda_cflags=flags)


def _make_class():
    import torch
    from tensorrt_llm._torch.attention.backends.fmha.fallback import FallbackFmha
    from tensorrt_llm._torch.attention.backends.fmha.utils import (
        get_bmm1_scale, get_multi_processor_count_for_device, get_trtllm_gen_context_workspace_size)
    from tensorrt_llm._torch.attention.backends.interface import (
        AttentionInputType, PredefinedAttentionMask)
    from tensorrt_llm._utils import get_sm_version
    from tensorrt_llm.bindings.internal import thop
    from tensorrt_llm.functional import AttentionMaskType, PositionEmbeddingType
    from tensorrt_llm.quantization.mode import QuantMode

    ext = _state["ext"]
    ROW = (32 + 2 * 8) * 128

    class Fa2PrefillFmha(FallbackFmha):
        """Context attention via the fa2ws kernel; generation and everything ineligible via FallbackFmha."""

        def __init__(self, attn):
            super().__init__(attn)
            self._mp_count = None
            _stats["instances"] += 1

        @classmethod
        def _is_available(cls, attn) -> bool:
            if not super()._is_available(attn):
                return False
            rope = getattr(attn, "rope_params", None)
            return (get_sm_version() == 120 and not attn.is_mla_enable
                    and attn.num_heads == 32 and attn.num_kv_heads == 8 and attn.head_dim == 128
                    and abs(get_bmm1_scale(attn) - 1.0 / math.sqrt(128)) < 1e-9
                    and not QuantMode(attn.quant_mode).has_kv_cache_quant()
                    and not PositionEmbeddingType(attn.position_embedding_type).is_alibi()
                    and rope is not None and not getattr(attn, "attention_chunk_size", None))

        def _is_supported(self, q, k, v, metadata, forward_args, *, phase=None) -> bool:
            # Whole-batch only (not a phased library), and only batches with context requests:
            # generation-only batches select the stock fallback, so decode graphs are unchanged.
            if phase is not None or metadata.num_contexts <= 0:
                return False
            return super()._is_supported(q, k, v, metadata, forward_args, phase=phase)

        def _ineligible(self, q, k, v, metadata, fwd):
            nc, nct = metadata.num_contexts, metadata.num_ctx_tokens
            if fwd.attention_input_type not in (AttentionInputType.mixed, AttentionInputType.context_only):
                return "input_type"
            if not fwd.is_fused_qkv or k is not None or v is not None:
                return "not_fused_qkv"
            if q.dtype != torch.bfloat16 or q.dim() != 2 or q.size(1) != ROW or q.stride() != (ROW, 1):
                return "qkv_layout"
            out = fwd.output
            if out is None or out.dtype != torch.bfloat16 or not out.is_contiguous() \
                    or out.numel() != q.size(0) * 32 * 128 or fwd.output_sf is not None:
                return "output"
            if fwd.attention_mask != PredefinedAttentionMask.CAUSAL or fwd.attention_mask_data is not None:
                return "mask"
            if int(fwd.mask_type) != int(AttentionMaskType.causal):
                return "mask_type"
            if fwd.attention_sinks is not None or fwd.mrope_rotary_cos_sin is not None \
                    or fwd.cross_kv is not None or fwd.latent_cache is not None:
                return "feature"
            if not fwd.update_kv_cache or metadata.is_cross or metadata.effective_beam_width != 1 \
                    or metadata.use_spec_decoding or metadata.helix_position_offsets is not None:
                return "runtime_mode"
            sp = fwd.sparse_runtime_params
            if sp.block_sparse_inputs is not None or sp.sparse_kv_indices is not None \
                    or sp.sparse_attn_indices is not None or (sp.threshold_scale_factor_prefill or 0) > 0:
                return "sparse"
            if metadata.kv_cache_block_offsets is None or metadata.kv_cache_manager is None:
                return "no_paged_kv"
            prompt = metadata.prompt_lens_cpu_runtime[:nc]
            kv = metadata.kv_lens_runtime[:nc]
            if not torch.equal(prompt, kv):          # host tensors: no device sync
                return "cached_prefix"
            if int(prompt.sum()) != nct:
                return "token_count"
            if fwd.attention_window_size < int(kv.max()):
                return "sliding_window"
            return None

        def forward(self, q, k, v, metadata, forward_args):
            reason = self._ineligible(q, k, v, metadata, forward_args)
            if reason is not None:
                _stats["deferred"][reason] += 1
                return super().forward(q, k, v, metadata, forward_args)
            attn, fwd = self.attn, forward_args
            nc, nct = metadata.num_contexts, metadata.num_ctx_tokens
            ntok = q.size(0)
            ws = metadata.effective_workspace
            need = get_trtllm_gen_context_workspace_size(
                dtype=q.dtype, max_num_seq=metadata.max_num_requests,
                max_num_tokens=max(ntok, metadata.max_context_length), num_heads=attn.num_heads,
                head_size=attn.head_dim, rotary_embedding_dim=attn.rope_dim, fp8_context_fmha=False)
            if ws.numel() * ws.element_size() < need:
                if torch.cuda.is_current_stream_capturing():
                    raise RuntimeError("fa2_prefill: workspace too small during capture")
                ws.resize_((math.ceil(need / ws.element_size()),))
            if self._mp_count is None:
                self._mp_count = get_multi_processor_count_for_device(q.device.index or torch.cuda.current_device())
            prompt_host = metadata.prompt_lens_cpu_runtime[:nc]
            max_q = int(prompt_host.max())
            rope = attn.rope_params
            qkv_ctx = q[:nct]
            res = thop.trtllm_gen_context_preprocess(
                qkv_ctx, ws, metadata.kv_lens_cuda_runtime, metadata.prompt_lens_cuda_runtime,
                metadata.kv_cache_block_offsets, metadata.host_kv_cache_pool_pointers,
                metadata.host_kv_cache_pool_mapping, fwd.kv_scale_orig_quant, fwd.kv_scale_quant_orig,
                fwd.out_scale, attn.rotary_inv_freq, attn.rotary_cos_sin, None,
                attn.local_layer_idx, attn.num_heads, attn.num_kv_heads, attn.head_dim,
                metadata.tokens_per_block, int(AttentionMaskType.causal), attn.quant_mode,
                fwd.attention_window_size, fwd.attention_window_size, nct, nc, max_q, max_q,
                rope.dim, rope.theta, int(rope.scale_type), rope.scale, rope.max_positions,
                attn.position_embedding_type, get_bmm1_scale(attn), 1.0, 0,
                False,  # fp8_context_fmha
                False,  # paged_context_fmha: RoPE in place, packed QKV kept for the kernel
                False,  # is_mla_enable
                self._mp_count, 0, 2,
                False,  # need_build_kv_cache_metadata (the kernel reads the packed QKV, not the pool)
                None, False)
            cu_q = res[7]
            out2d = fwd.output.view(ntok, attn.num_heads * attn.head_dim)
            if _state["mode"] == "fp32":
                _fp32_attention(qkv_ctx, prompt_host.tolist(), out2d[:nct])
            elif _state["mode"] == "bf16p":
                _bf16p_attention(qkv_ctx, prompt_host.tolist(), out2d[:nct])
            elif _state["mode"] == "sdpa_bf16":
                _sdpa_bf16_attention(qkv_ctx, prompt_host.tolist(), out2d[:nct])
            else:
                ext.fa2ws_prefill_into(qkv_ctx, cu_q, nc, max_q, out2d[:nct])
            _stats["context_calls"] += 1
            _stats["context_tokens"] += nct
            _stats["max_context_len"] = max(_stats["max_context_len"], max_q)
            if metadata.num_generations > 0 and ntok > nct:
                _stats["mixed_splits"] += 1
                gen_out = fwd.output[nct:]
                gen_args = dataclasses.replace(
                    fwd, output=gen_out, attention_input_type=AttentionInputType.generation_only)
                super().forward(q[nct:], None, None, metadata, gen_args)
            return None

    return Fa2PrefillFmha


def _bf16p_attention(qkv, lens, out, rows=512):
    """Ideal bf16 flash-attention error model: exact fp32 scores and row max, P = exp(s - max) rounded to
    bf16 before P.V (fp32 accumulation), fp32 normaliser of the unrounded P; output rounded to bf16."""
    import torch
    start = 0
    for n in lens:
        x = qkv[start:start + n].float()
        q = x[:, :4096].view(n, 8, 4, 128).permute(1, 2, 0, 3)            # [8, 4, n, 128]
        k = x[:, 4096:5120].view(n, 8, 128).permute(1, 0, 2)               # [8, n, 128]
        v = x[:, 5120:].view(n, 8, 128).permute(1, 0, 2)
        for r0 in range(0, n, rows):
            r1 = min(n, r0 + rows)
            s = torch.einsum("hgrd,hnd->hgrn", q[:, :, r0:r1], k[:, :r1]) / math.sqrt(128)
            mask = torch.arange(r1, device=s.device)[None, :] > torch.arange(r0, r1, device=s.device)[:, None]
            s.masked_fill_(mask, float("-inf"))
            p = torch.exp(s - s.amax(-1, keepdim=True))
            o = torch.einsum("hgrn,hnd->hgrd", p.to(torch.bfloat16).float(), v[:, :r1]) / p.sum(-1, keepdim=True)
            out[start + r0:start + r1] = o.permute(2, 0, 1, 3).reshape(r1 - r0, 4096).to(out.dtype)
        start += n


def _sdpa_bf16_attention(qkv, lens, out):
    """Control: PyTorch FlashAttention-2 (SDPA flash backend only), bf16 in/out, causal, KV heads expanded."""
    import torch
    import torch.nn.functional as F
    start = 0
    for n in lens:
        x = qkv[start:start + n]
        q = x[:, :4096].view(n, 32, 128).transpose(0, 1).unsqueeze(0)
        k = x[:, 4096:5120].view(n, 8, 128).transpose(0, 1).repeat_interleave(4, dim=0).unsqueeze(0)
        v = x[:, 5120:].view(n, 8, 128).transpose(0, 1).repeat_interleave(4, dim=0).unsqueeze(0)
        with torch.nn.attention.sdpa_kernel([torch.nn.attention.SDPBackend.FLASH_ATTENTION]):
            o = F.scaled_dot_product_attention(q, k, v, is_causal=True, scale=1.0 / math.sqrt(128))
        out[start:start + n] = o.squeeze(0).transpose(0, 1).reshape(n, 4096)
        start += n


def _fp32_attention(qkv, lens, out):
    """Exact causal GQA attention in fp32 on post-RoPE packed QKV [T, 6144]; writes bf16 rows of out."""
    import torch
    import torch.nn.functional as F
    start = 0
    for n in lens:
        x = qkv[start:start + n].float()
        q = x[:, :4096].view(n, 32, 128).transpose(0, 1).unsqueeze(0)
        # KV heads expanded explicitly (not enable_gqa) so the fp32 memory-efficient backend is eligible;
        # the math fallback would materialise 32 x n x n fp32 scores (8.6 GB at 8k). Still exact fp32.
        k = x[:, 4096:5120].view(n, 8, 128).transpose(0, 1).repeat_interleave(4, dim=0).unsqueeze(0)
        v = x[:, 5120:].view(n, 8, 128).transpose(0, 1).repeat_interleave(4, dim=0).unsqueeze(0)
        with torch.nn.attention.sdpa_kernel([torch.nn.attention.SDPBackend.EFFICIENT_ATTENTION,
                                             torch.nn.attention.SDPBackend.MATH]):
            o = F.scaled_dot_product_attention(q, k, v, is_causal=True, scale=1.0 / math.sqrt(128))
        out[start:start + n] = o.squeeze(0).transpose(0, 1).reshape(n, 4096).to(out.dtype)
        start += n


def install():
    if _state["installed"]:
        return
    import os

    import torch  # noqa: F401  (loads libc10/libtorch before the cached extension)
    if os.environ.get("TLLM_FMHA_LIBS"):
        raise RuntimeError("fa2_prefill: unset TLLM_FMHA_LIBS (it would override the registry order)")
    mode = os.environ.get("APERTUS_FA2_REFERENCE", "")
    if mode not in ("", "fp32", "bf16p", "sdpa_bf16"):
        raise RuntimeError(f"fa2_prefill: APERTUS_FA2_REFERENCE={mode!r} (only 'fp32', 'bf16p', 'sdpa_bf16' or unset)")
    _state["mode"] = mode or "kernel"
    src, cpp, fns, flags = _kernel_source()
    _state["ext"] = load_cached("attn_prefill_fa2ws", src, cpp, fns, extra_cuda_cflags=flags)
    from tensorrt_llm._torch.attention.backends.fmha import registry
    cls = _make_class()
    libs = registry.FMHA_LIBS
    if "fallback" not in libs or LIB_NAME in libs:
        raise RuntimeError(f"fa2_prefill: unexpected FMHA registry {list(libs)}")
    items = list(libs.items())
    libs.clear()
    for name, value in items:
        if name == "fallback":
            libs[LIB_NAME] = cls
        libs[name] = value
    registry.DEFAULT_FMHA_LIBS = tuple(n for n in libs if n != "prims_ts")
    enabled = registry.get_enabled_fmha_lib_classes()
    if cls not in enabled or enabled.index(cls) != len(enabled) - 2:
        raise RuntimeError("fa2_prefill: registry insertion did not take effect")
    _state.update(installed=True, cls=cls)


def status():
    return {"kernel": KERNEL.name, "mode": _state["mode"], "installed": _state["installed"], "instances": _stats["instances"],
            "context_calls": _stats["context_calls"], "context_tokens": _stats["context_tokens"],
            "mixed_splits": _stats["mixed_splits"], "max_context_len": _stats["max_context_len"],
            "deferred": dict(_stats["deferred"]),
            # gemm_table-style key the stack tooling reads: python calls per route
            "calls_eager_or_capture": ({"context": _stats["context_calls"]} if _stats["context_calls"] else {})}


def assert_ready(require_hits=False):
    if not _state["installed"]:
        raise RuntimeError("fa2_prefill: not installed")
    from tensorrt_llm._torch.attention.backends.fmha import registry
    if registry.FMHA_LIBS.get(LIB_NAME) is not _state["cls"]:
        raise RuntimeError("fa2_prefill: registry entry replaced")
    if _stats["instances"] == 0:
        raise RuntimeError("fa2_prefill: no attention layer instantiated the library (model built before install?)")
    if require_hits and _stats["context_calls"] == 0:
        raise RuntimeError("fa2_prefill: installed but no context batch ran the kernel")
