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
# Vendored from ApertusBench 3a56c9438365:apertus_bench/inject/xqa_qkr.py
"""xqa_qkr: xqa_mb + QK-norm/RoPE/KV-append fused into one kernel + PDL launches (claude-attn t13).

Supersedes xqa_mb (do not request both). For every generation-only batch it claims (the xqa_mb table's batch sizes
{1:12, 2:6, 4:4, 8:4, 16:6}; with APERTUS_QKR_ALL=1 every generation-only batch, untabled sizes using TRT-LLM's split
heuristic) a decode layer runs two kernels instead of three:

  stock stack (v6/v7 with xqa_mb):  packed_norm (qk_norm_packed) -> applyBiasRopeUpdateKVCacheV2 -> kernel_mha
  xqa_qkr:                          qk_rope_kv (fused, kbench qk_rope_kv/fused.py) -> kernel_mha (PDL launch)

qk_rope_kv does packed_norm's RMSNorm on the 32 q / 8 k heads (verbatim arithmetic), GPT-NeoX RoPE with TRT-LLM's
cos/sin table and fma(x, cos, s * pair) arithmetic, writes q to a private buffer and k/v into the layer's paged cache
(KVBlockArray addressing: page = kv_cache_block_offsets[pool, seq_offset + b, 0|1, pos / 32], pool base =
host_kv_cache_pool_pointers[pool, 0] + layer_in_pool * 2 * 64 KB). kernel_mha (kbench attn_decode_small/xqa_pdl.py,
device code identical to xqa_tab.py) then runs with the per-batch split count and, unless APERTUS_QKR_PDL=0, the PDL
attribute (its prologue overlaps qk_rope_kv; griddepcontrol.wait orders every q/KV read after qk_rope_kv completes).

Mechanism. The QK norm normally runs in ApertusAttention.preprocess_qkv (qk_norm_packed), before the attention backend
picks an FMHA. This entry wraps ApertusAttention.forward (records the step's attn_metadata) and preprocess_qkv: for a
batch the FMHA below will claim (generation-only, one token per sequence, batch size claimed), preprocess returns the
raw qkv and leaves a pending record (layer's backend, norm weights, eps). The FMHA consumes it; if a pending record is
not consumed by the end of the layer's forward the run raises (fail-closed: an unnormed qkv must never reach the stock
path). Batches without a record (context / mixed, or claimed but not skipped) take the xqa_mb path: TRT-LLM's stock
generation preprocess + kernel_mha.

Env: APERTUS_XQA_MB_TABLE (as xqa_mb), APERTUS_QKR_ALL=1 (claim all generation-only batches), APERTUS_QKR_PDL=0
(no PDL attributes), APERTUS_QKR_FUSE=0 (plumbing control: never skip the norm, i.e. xqa_mb with xqa_pdl's launch).
"""
from __future__ import annotations

import collections
import functools
import hashlib
import os

from . import patch_is_active
from ._v8_common import PROBLEMS, load as _build, load_cached as _load_cached

XQA_KERNEL = PROBLEMS / "attn_decode_small/xqa_pdl.py"
FUSED_KERNEL = PROBLEMS / "qk_rope_kv_t13/fused.py"
PINS = {XQA_KERNEL: "8bc21931d612", FUSED_KERNEL: "60b2ad62e495"}  # qk_rope_kv decision 20261101-132217-claude-attn-f9d8
LIB_NAME = "xqa_qkr"
DEFAULT_TABLE = {1: 12, 2: 6, 4: 4, 8: 4, 16: 6}
WARPS = 4
PAGE_BYTES = 8 * 32 * 128 * 2

_state = {"installed": False, "xqa": None, "fused": None, "cls": None, "table": None, "all": False, "pdl": True,
          "fuse": True, "sem": None, "scratch": None, "sha": {}, "pool_ptr": {}}
_stats = {"instances": 0, "calls": collections.Counter(), "fused": collections.Counter(), "counts": {},
          "skipped_norm": collections.Counter()}
_ctx = {"meta": None, "pending": None}
_patched = {}


def _parse_table():
    raw = os.environ.get("APERTUS_XQA_MB_TABLE")
    if raw is None:
        return dict(DEFAULT_TABLE)
    out = {}
    for tok in raw.split(","):
        tok = tok.strip()
        if tok:
            b, n = tok.split(":")
            out[int(b)] = int(n)
    return out


def _source(path):
    text = path.read_text()
    sha = hashlib.sha256(text.encode()).hexdigest()
    if PINS.get(path) and not sha.startswith(PINS[path]):
        raise RuntimeError(f"xqa_qkr: {path.name} sha256 {sha[:12]} != pinned {PINS[path]}")
    head = text.split("\n_ext = cuda.load(", 1)[0]
    ns: dict = {"__file__": str(path)}
    exec(compile(head, str(path), "exec"), ns)  # constants and source strings only
    return ns, sha


def _load(prebuild=False):
    loader = _build if prebuild else _load_cached
    ns, sha_x = _source(XQA_KERNEL)
    xqa = loader("attn_xqa_pdl", ns["CUDA_SRC"], ns["CPP_SRC"], ns["FUNCTIONS"], extra_cuda_cflags=ns["FLAGS"])
    ns2, sha_f = _source(FUSED_KERNEL)
    fused = loader("qk_rope_kv_fused", ns2["CUDA_SRC"], ns2["CPP_SRC"], ns2["FUNCTIONS"])
    return xqa, fused, {XQA_KERNEL.name: sha_x[:12], FUSED_KERNEL.name: sha_f[:12]}


def prebuild():
    _load(prebuild=True)


def _claims(meta, ntok):
    """Generation-only batch with one token per sequence and a claimed batch size (same rule as the FMHA)."""
    if meta is None or meta.num_contexts != 0 or meta.num_generations <= 0 or ntok != meta.num_generations:
        return False
    if meta.beam_width != 1 or meta.use_spec_decoding or meta.is_cross:
        return False
    table = _state["table"]
    return _state["all"] or not table or meta.num_generations in table


def _make_class():
    import torch
    from tensorrt_llm._torch.attention.backends.fmha.interface import FmhaPhase
    from tensorrt_llm._torch.attention.backends.fmha.phased import PhasedFmha
    from tensorrt_llm._torch.attention.backends.fmha.utils import (
        get_bmm1_scale, get_multi_processor_count_for_device)
    from tensorrt_llm._torch.attention.backends.interface import AttentionInputType
    from tensorrt_llm._utils import get_sm_version
    from tensorrt_llm.bindings.internal import thop
    from tensorrt_llm.functional import PositionEmbeddingType
    from tensorrt_llm.quantization.mode import QuantMode

    xqa = _state["xqa"]
    ROW = (32 + 2 * 8) * 128

    class XqaQkrFmha(PhasedFmha):
        def __init__(self, attn):
            super().__init__(attn)
            self._mp_count = None
            _stats["instances"] += 1

        @classmethod
        def _is_available(cls, attn) -> bool:
            rope = getattr(attn, "rope_params", None)
            return (get_sm_version() == 120 and not attn.is_mla_enable
                    and attn.num_heads == 32 and attn.num_kv_heads == 8 and attn.head_dim == 128
                    and abs(get_bmm1_scale(attn) - 1.0 / 128 ** 0.5) < 1e-9
                    and not QuantMode(attn.quant_mode).has_kv_cache_quant()
                    and PositionEmbeddingType(attn.position_embedding_type) == PositionEmbeddingType.rope_gpt_neox
                    and rope is not None and rope.dim == 128 and not getattr(attn, "attention_chunk_size", None)
                    and getattr(attn, "predicted_tokens_per_seq", 1) == 1
                    and all(hasattr(thop, n) for n in ("trtllm_gen_generation_preprocess",
                                                       "get_trtllm_gen_generation_workspace_layout")))

        def _is_supported(self, q, k, v, metadata, fwd, *, phase=None) -> bool:
            if phase not in (None, FmhaPhase.GENERATION) or metadata.num_contexts != 0 or metadata.num_generations <= 0:
                return False
            if not _claims(metadata, q.shape[0]):
                return False
            if fwd.attention_input_type not in (AttentionInputType.mixed, AttentionInputType.generation_only):
                return False
            if not fwd.is_fused_qkv or k is not None or v is not None:
                return False
            if q.dtype != torch.bfloat16 or q.dim() != 2 or q.size(1) != ROW or not q.is_contiguous():
                return False
            out = fwd.output
            if out is None or out.dtype != torch.bfloat16 or not out.is_contiguous() or fwd.output_sf is not None:
                return False
            if fwd.attention_sinks is not None or fwd.mrope_rotary_cos_sin is not None \
                    or fwd.cross_kv is not None or fwd.latent_cache is not None:
                return False
            if not fwd.update_kv_cache or metadata.is_cross or metadata.beam_width != 1 \
                    or metadata.use_spec_decoding or metadata.helix_position_offsets is not None:
                return False
            sp = fwd.sparse_runtime_params
            if sp.block_sparse_inputs is not None or sp.sparse_kv_indices is not None or sp.sparse_attn_indices is not None:
                return False
            if metadata.kv_cache_block_offsets is None or metadata.kv_cache_manager is None:
                return False
            if fwd.attention_window_size < metadata.kv_cache_manager.max_seq_len:
                return False
            return True

        def prepare_workspace(self, q, k, v, metadata, forward_args, workspace) -> None:
            if self._mp_count is None:
                self._mp_count = get_multi_processor_count_for_device(q.device.index)
            layout = thop.get_trtllm_gen_generation_workspace_layout(
                q.dtype, int(metadata.num_generations), int(q.shape[0]), self.attn.num_heads, self.attn.head_dim,
                self.attn.rope_dim, self.attn.num_kv_heads, 0, False, skip_fmha_workspace=True)
            need = int(layout["total_size"])
            have = workspace.numel() * workspace.element_size()
            if have < need:
                if torch.cuda.is_current_stream_capturing():
                    raise RuntimeError("xqa_qkr: generation workspace must be sized before CUDA graph capture")
                workspace.resize_((-(-need // workspace.element_size()),))

        def _pool(self, meta, layer):
            """(pool index, layer pool base pointer), as buildPagedKvCacheBuffers computes them."""
            key = (layer, int(meta.host_kv_cache_pool_pointers.data_ptr()))
            hit = _state["pool_ptr"].get(key)
            if hit is None:
                mp = meta.host_kv_cache_pool_mapping
                pool_idx, layer_in_pool = int(mp[layer, 0]), int(mp[layer, 1])
                ptrs = meta.host_kv_cache_pool_pointers
                if ptrs.dim() != 2 or ptrs.device.type != "cpu":
                    raise RuntimeError(f"xqa_qkr: unexpected host_kv_cache_pool_pointers {tuple(ptrs.shape)} {ptrs.device}")
                hit = (pool_idx, int(ptrs[pool_idx, 0]) + layer_in_pool * 2 * PAGE_BYTES)
                _state["pool_ptr"][key] = hit
            return hit

        def run_generation(self, params) -> None:
            attn, meta, fwd = params.attn, params.meta, params.fwd
            B = params.batch_size
            if params.input_seq_length != 1 or params.num_tokens != B:
                raise RuntimeError(f"xqa_qkr: expected one token per sequence, got {params.num_tokens} for {B}")
            if _state["scratch"] is None:
                if torch.cuda.is_current_stream_capturing():
                    raise RuntimeError("xqa_qkr: first call during CUDA graph capture (expected an eager warmup first)")
                _state["sem"] = torch.zeros(4096, dtype=torch.int32, device=params.qkv_input.device)
                _state["scratch"] = torch.empty(8 << 20, dtype=torch.uint8, device=params.qkv_input.device)
            pdl = _state["pdl"]
            pend = _ctx["pending"]
            if pend is not None and pend["attn"] is attn:
                _ctx["pending"] = None
                if params.tokens_per_block != 32 or params.kv_factor != 2:
                    raise RuntimeError("xqa_qkr: KV layout changed (tokens_per_block / kv_factor)")
                table = attn.rotary_cos_sin
                if table is None or table.dtype != torch.float32 or not table.is_contiguous() or table.numel() % 128:
                    raise RuntimeError("xqa_qkr: rotary_cos_sin table missing or not fp32 [pos, 128]")
                pool_idx, pool_ptr = self._pool(meta, attn.local_layer_idx)
                key = ("checked", attn.local_layer_idx)
                if key not in _state["pool_ptr"] and not torch.cuda.is_current_stream_capturing():
                    ref = meta.kv_cache_manager.get_buffers(attn.layer_idx).data_ptr()
                    if ref != pool_ptr:
                        raise RuntimeError(f"xqa_qkr: pool pointer {pool_ptr:#x} != kv_cache_manager's {ref:#x}")
                    _state["pool_ptr"][key] = True
                block_tables = meta.kv_cache_block_offsets[pool_idx].narrow(0, params.seq_offset, B)
                if not block_tables.is_contiguous() or block_tables.dtype != torch.int32:
                    raise RuntimeError("xqa_qkr: kv_cache_block_offsets slice not contiguous int32")
                q_proc = torch.empty(B, attn.num_heads, attn.head_dim, dtype=torch.bfloat16,
                                     device=params.qkv_input.device)
                _state["fused"].fused_into(params.qkv_input, q_proc, pend["qw"], pend["kw"], pend["eps"], table,
                                 params.sequence_lengths, block_tables.data_ptr(), block_tables.size(-1), pool_ptr,
                                 pdl, WARPS)
                _stats["fused"][B] += 1
            else:
                rope = attn.rope_params
                res = thop.trtllm_gen_generation_preprocess(
                    params.qkv_input, params.workspace, params.sequence_lengths, None, None,
                    meta.kv_cache_block_offsets, meta.host_kv_cache_pool_pointers, meta.host_kv_cache_pool_mapping,
                    fwd.kv_scale_orig_quant, fwd.kv_scale_quant_orig, fwd.out_scale,
                    attn.rotary_inv_freq, attn.rotary_cos_sin, fwd.mrope_position_deltas,
                    attn.local_layer_idx, params.seq_offset, attn.num_heads, attn.num_kv_heads, attn.head_dim,
                    params.tokens_per_block, attn.quant_mode, params.max_attention_window_size,
                    params.cyclic_attention_window_size, params.num_tokens, B, 1, params.max_past_kv_length,
                    rope.dim, rope.theta, int(rope.scale_type), rope.scale, rope.max_positions,
                    attn.position_embedding_type, get_bmm1_scale(attn), 1.0, False, 1, 0, self._mp_count,
                    params.total_num_blocks, params.kv_factor, True, False, skip_fmha_workspace=True)
                q_proc, kv_pool, block_tables = res[0], res[1], res[2]
                if res[11]:
                    raise RuntimeError("xqa_qkr: preprocess reported multi-token generation")
                pool_ptr = kv_pool.data_ptr()
                if _state["fuse"]:  # cross-check our pool arithmetic against TRT-LLM's whenever the stock path runs
                    _, mine = self._pool(meta, attn.local_layer_idx)
                    if mine != pool_ptr:
                        raise RuntimeError(f"xqa_qkr: pool pointer {mine:#x} != TRT-LLM's {pool_ptr:#x}")
            nb = _state["table"].get(B, 0)
            if nb == 0:
                nb = int(xqa.xqa_heuristic_count(B, params.max_past_kv_length))
            need = B * 8 * nb * 4096 + (1 << 20)
            if nb > 1 and need > _state["scratch"].numel():
                raise RuntimeError(f"xqa_qkr: scratch too small for batch {B} x {nb} splits")
            out = params.output.view(B, attn.num_heads, attn.head_dim)
            xqa.xqa_decode_ptr(q_proc.view(B, attn.num_heads, attn.head_dim), pool_ptr, block_tables,
                               params.sequence_lengths[:B], params.max_past_kv_length,
                               params.cyclic_attention_window_size, _state["sem"], _state["scratch"], nb, out, pdl)
            _stats["calls"][B] += 1
            _stats["counts"][B] = nb

    return XqaQkrFmha


def _install_model_patches():
    import torch
    from tensorrt_llm._torch.models.modeling_apertus import ApertusAttention, ApertusModel

    original_init = ApertusModel.__init__
    original_forward = ApertusAttention.forward
    original_preprocess = ApertusAttention.preprocess_qkv

    @functools.wraps(original_init)
    def init(model, model_config):
        original_init(model, model_config)
        for layer in model.layers:
            a = layer.self_attn
            ok = (isinstance(a, ApertusAttention) and a.rope_fusion and a.support_fused_qkv
                  and not a.fuse_qk_norm_rope and not a.skip_rope and not a.attn_output_gate
                  and a.is_qk_norm and not a.use_gemma_rms_norm
                  and (a.num_heads, a.num_key_value_heads, a.head_dim) == (32, 8, 128)
                  and a.q_norm.variance_epsilon == a.k_norm.variance_epsilon
                  and not a.q_norm.use_cuda_tile and not a.k_norm.use_cuda_tile)
            if not ok:
                raise RuntimeError("xqa_qkr: Apertus attention no longer matches the fused qk-norm/RoPE contract")
            a._apertus_qkr = True

    @functools.wraps(original_forward)
    def forward(attention, position_ids, hidden_states, attn_metadata, *args, **kwargs):
        if not getattr(attention, "_apertus_qkr", False):
            return original_forward(attention, position_ids, hidden_states, attn_metadata, *args, **kwargs)
        if _ctx["pending"] is not None:
            raise RuntimeError("xqa_qkr: stale pending fused record at layer entry")
        _ctx["meta"] = attn_metadata
        try:
            out = original_forward(attention, position_ids, hidden_states, attn_metadata, *args, **kwargs)
        finally:
            _ctx["meta"] = None
        if _ctx["pending"] is not None:
            _ctx["pending"] = None
            raise RuntimeError("xqa_qkr: QK norm was deferred to the fused kernel but no xqa_qkr FMHA consumed it")
        return out

    @functools.wraps(original_preprocess)
    def preprocess(attention, qkv, position_ids):
        if (_state["fuse"] and getattr(attention, "_apertus_qkr", False)
                and isinstance(qkv, torch.Tensor) and qkv.ndim == 2 and qkv.is_cuda
                and qkv.dtype == torch.bfloat16 and qkv.shape[1] == 6144 and qkv.is_contiguous()
                and _claims(_ctx["meta"], qkv.shape[0])):
            qw, kw = attention.q_norm.weight, attention.k_norm.weight
            if (qw.dtype == kw.dtype == torch.bfloat16 and qw.is_contiguous() and kw.is_contiguous()
                    and qw.shape == kw.shape == (128,)):
                _ctx["pending"] = {"attn": attention.attn, "qw": qw, "kw": kw,
                                   "eps": float(attention.q_norm.variance_epsilon)}
                _stats["skipped_norm"][qkv.shape[0]] += 1
                return qkv, None, None, None
        return original_preprocess(attention, qkv, position_ids)

    ApertusModel.__init__ = init
    ApertusAttention.forward = forward
    ApertusAttention.preprocess_qkv = preprocess
    _patched.update(init=init, forward=forward, preprocess=preprocess)


def install():
    if _state["installed"]:
        return
    if os.environ.get("TLLM_FMHA_LIBS"):
        raise RuntimeError("xqa_qkr: unset TLLM_FMHA_LIBS (it would override the registry order)")
    if "xqa_mb" in os.environ.get("TRTLLM_APERTUS_INJECT", "").split(","):
        raise RuntimeError("xqa_qkr supersedes xqa_mb: request only one")
    xqa, fused, sha = _load()
    _state.update(xqa=xqa, fused=fused, sha=sha, table=_parse_table(),
                  all=os.environ.get("APERTUS_QKR_ALL", "0") == "1",
                  pdl=os.environ.get("APERTUS_QKR_PDL", "1") != "0",
                  fuse=os.environ.get("APERTUS_QKR_FUSE", "1") != "0")
    from tensorrt_llm._torch.attention.backends.fmha import registry
    cls = _make_class()
    libs = registry.FMHA_LIBS
    if "fallback" not in libs or LIB_NAME in libs:
        raise RuntimeError(f"xqa_qkr: unexpected FMHA registry {list(libs)}")
    items = list(libs.items())
    libs.clear()
    for name, value in items:
        if name == "fallback":
            libs[LIB_NAME] = cls
        libs[name] = value
    registry.DEFAULT_FMHA_LIBS = tuple(n for n in libs if n != "prims_ts")
    enabled = registry.get_enabled_fmha_lib_classes()
    if cls not in enabled or enabled.index(cls) != len(enabled) - 2:
        raise RuntimeError("xqa_qkr: registry insertion did not take effect")
    _install_model_patches()
    if _state["all"] and _state["fuse"]:
        # Every CUDA-graph decode batch now normalises inside the fused kernel, so qk_norm_packed only runs eagerly
        # (prefill / mixed batches) and its "captured route" readiness check cannot hold: require eager hits only.
        from . import qk_norm_packed as qn
        orig_ready = qn.assert_ready

        def ready(*, require_hits=False, _o=orig_ready):
            _o(require_hits=False)
            if require_hits and not qn._hits:
                raise RuntimeError("qk_norm_packed has no executed route")
        qn.assert_ready = ready
    _state.update(installed=True, cls=cls)


def status():
    return {"kernels": _state["sha"], "installed": _state["installed"], "table": _state["table"],
            "all": _state["all"], "pdl": _state["pdl"], "fuse": _state["fuse"], "instances": _stats["instances"],
            "calls": {str(b): n for b, n in sorted(_stats["calls"].items())},
            "fused_calls": {str(b): n for b, n in sorted(_stats["fused"].items())},
            "skipped_norm": {str(b): n for b, n in sorted(_stats["skipped_norm"].items())},
            "counts": {str(b): n for b, n in sorted(_stats["counts"].items())},
            "calls_eager_or_capture": {f"b{b}": n for b, n in sorted(_stats["calls"].items())}}


def assert_ready(require_hits=False):
    if not _state["installed"]:
        raise RuntimeError("xqa_qkr: not installed")
    from tensorrt_llm._torch.attention.backends.fmha import registry
    from tensorrt_llm._torch.models.modeling_apertus import ApertusAttention, ApertusModel
    if registry.FMHA_LIBS.get(LIB_NAME) is not _state["cls"]:
        raise RuntimeError("xqa_qkr: registry entry replaced")
    if (not patch_is_active(ApertusModel.__init__, _patched["init"])
            or not patch_is_active(ApertusAttention.forward, _patched["forward"])
            or not patch_is_active(ApertusAttention.preprocess_qkv, _patched["preprocess"])):
        raise RuntimeError("xqa_qkr: model patch replaced")
    if _stats["instances"] == 0:
        raise RuntimeError("xqa_qkr: no attention layer instantiated the library (model built before install?)")
    if require_hits and not _stats["calls"]:
        raise RuntimeError("xqa_qkr: installed but no generation batch ran the kernel")
    if require_hits and _state["fuse"] and not _stats["fused"]:
        raise RuntimeError("xqa_qkr: no generation batch ran the fused qk-norm/RoPE kernel")
