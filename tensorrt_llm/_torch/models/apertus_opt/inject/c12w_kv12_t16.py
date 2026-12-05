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
# Vendored from ApertusBench origin/agent/codex-fusion@2109d09010:agents/task11/kv12.py
"""kv12 (claude-attn t15): Apertus' KV cache stored in the lossless 12-bit format kv12 v1, end to end in the engine.

Supersedes fa2_prefill, fds_qkr, xqa_qkr and xqa_mb (install raises if any of them is requested too): once a page slot
is packed, no stock reader or writer may touch the pool, so this one FMHA library claims every attention call of the
Apertus layers (inserted at the front of TRT-LLM's FMHA registry; `_is_supported` is True for every request and the
phase handlers raise on anything they do not cover). Per call:

  context tokens (prefill, also the context part of mixed batches): thop.trtllm_gen_context_preprocess with
      paged_context_fmha=False (RoPE in place in the packed qkv; it also appends bf16 K/V rows to the cache), the fa2ws
      kernel on the packed qkv (fa2_prefill's pinned kernel, unchanged), then kv12_ctx_encode re-writes every half of
      the new pages in kv12 v1 from the post-RoPE K/V in the qkv buffer (whole halves: count, mode byte, raw if > 255
      escapes). No cached prefix: chunked prefill / block reuse would put context tokens on pages that already hold
      packed rows, and the stock bf16 write would clobber them, so those raise (fail closed).
  generation tokens: fused12 (QK RMSNorm + RoPE + q out + K/V row encoded into its half: packed + escapes, or the
      half converts itself to raw on overflow) when the norm was deferred (every generation-only batch, as xqa_qkr's
      ALL mode), rope_kv12 (same without the norm) for the generation part of mixed batches; then fds12r, the split-KV
      decode kernel reading kv12 v1, for every batch size (PDL launch, as fds_qkr).

Format kv12 v1 (kbench/problems/attn_decode_kv12/problem.py): TRT-LLM's 8 KB (page, KV head) slots, unchanged
addressing, so capacity is unchanged and only traffic drops; a mode byte per (64 KB page, head, half) in a side table
(16 bytes per page, 3.2 MB for a 13 GB pool), indexed by the page's 64 KB unit number from the pool root.
Exponent bases per (layer, KV head, K|V): agents/scripts/t15/kv12_base.json (pinned), calibrated offline on t14's
real-text KV histograms. Lossless for any data (escapes, raw halves); the cache decodes to exactly the bf16 values the
stock path would have written, and fds12r is bit-identical to fds (bf16) on those values.

Fail-closed: cached prefix (chunked prefill, block reuse), block reuse enabled, KV connector, a cache tier below GPU
(TRT-LLM V2 provisions a host tier by default: set kv_cache_config.host_cache_size=0), sliding window, sinks,
custom masks, spec decoding, beams, cross attention, quantised KV, non-bf16, other head layouts, multiple pools all
raise. Requires TLLM_WORKER_USE_SINGLE_PROCESS=1 like every injection.

Layout dense (APERTUS_KV12_LAYOUT=dense, claude-attn t16): kv12 v2 dense (kbench/problems/attn_decode_kv12d/kv12d.py):
6,656 B (page, head) slots, so the V2 KV manager is told 1,664 B per K (or V) row per layer instead of 2,048
(KVCacheManagerV2.get_layer_bytes_per_token patched for this model) and allocates 1.23x the pages from the same bytes.
Halves are packed (<= 63 escapes), wide (13-bit, 31 binades + zeros, in place) or spill (raw in a bounded 64 MB pool,
bitmap allocator); a u32 side-table entry per half. The stock context preprocess still runs (RoPE in place in the
packed qkv) but writes its bf16 rows into a scratch pool (its 64 KB block arithmetic does not match the dense pages);
kv12_ctx_encode writes the real pages. Spill exhaustion (data lost) is counted on device and raises at the next
forward step (fail closed); get_buffers returns a uint8 view of the true page size so no bf16 consumer can misread it.

Env: APERTUS_QKR_PDL=0 (no PDL attributes); APERTUS_KV12_FDS=kbench/problems/attn_decode_kv12/fds12rs.py selects the
reader: fds12rt (default: fds12rs's numerics with the packed staging inside the tile, 2 CTAs/SM), fds12rs
(softmax row sum over the bf16-rounded P, as XQA) or fds12r (t14 numerics).
"""
from __future__ import annotations

import collections
import functools
import hashlib
import json
import math
import os
from pathlib import Path

from . import patch_is_active

from ..paths import KERNELS_DIR, PLANS_DIR
ROOT = KERNELS_DIR / "c12w/kv12_t16"   # port: v1 kernels are not vendored (dense only)
FUSED12_DEFAULT = ROOT / "kbench/problems/qk_rope_kv12/fused12.py"
FUSED12C = ROOT / "kbench/problems/qk_rope_kv12/fused12c.py"   # metadata loads before the PDL wait
FUSED12 = ROOT / os.environ.get("APERTUS_KV12_FUSED", "kbench/problems/qk_rope_kv12/fused12.py")
FDS12R_DEFAULT = ROOT / "kbench/problems/attn_decode_kv12/fds12r.py"
FDS12RS = ROOT / "kbench/problems/attn_decode_kv12/fds12rs.py"   # rs: softmax row sum of the bf16-rounded P (as XQA)
FDS12RT = ROOT / "kbench/problems/attn_decode_kv12/fds12rt.py"   # rs numerics, staging inside the tile: 2 CTAs/SM
FDS12R = ROOT / os.environ.get("APERTUS_KV12_FDS", "kbench/problems/attn_decode_kv12/fds12rt.py")   # default: rt
BASE_JSON = ROOT / "agents/scripts/t15/kv12_base.json"
LAYOUT = os.environ.get("APERTUS_KV12_LAYOUT", "v1")
if LAYOUT not in ("v1", "dense"):
    raise RuntimeError(f"kv12: APERTUS_KV12_LAYOUT={LAYOUT!r} (v1 | dense)")
DENSE = LAYOUT == "dense"
FUSED12D = ROOT / "qk_rope_kv12d/fused12d.py"
FDS12D = ROOT / "attn_decode_kv12d/fds12d.py"
BASE_JSON_D = PLANS_DIR / "c12w/kv12d_base.json"
NSPILL = 16384                       # dense: spill slots (4 KB each, 64 MB); meta = 16 counters + bitmap
# pinned: fused12 = kbench qk_rope_kv12 (bit-exact, bf87), fds12r = attn_decode_kv12 (bit-exact vs fds 9469, timing 4482),
# base table = calib.py on t14 kvexp (dda6)
PINS = {FUSED12_DEFAULT: "fb6edefb6cdf", FUSED12C: "fe4bb0b4ea90", FDS12R_DEFAULT: "273797596e2f", FDS12RS: "6d4dc1e83855", FDS12RT: "37673b8c1660", BASE_JSON: "bfaab25db250",
        FUSED12D: "2e8675bdff8d", FDS12D: "936935e88245", BASE_JSON_D: "a5fc06b14b2c"}
LIB_NAME = "kv12"
UNIT = 53248 if DENSE else 64 * 1024   # one page of one layer (K or V): 8 heads x 32 tokens x (104 | 128) x bf16
ENT_BYTES = 4 if DENSE else 1            # side table: u32 entry (dense) / mode byte (v1) per (page, head, half)
DENSE_HEAD_DIM = 104                     # the per-token size the KV manager is told (bf16 elements per head)
SUPERSEDES = ("fa2_prefill", "fds_qkr", "xqa_qkr", "xqa_mb")

_state = {"installed": False, "cls": None, "fused": None, "fds": None, "fds_cfg": None, "fa2": None, "pdl": True,
          "base": None, "base_dev": None, "flags": None, "flags_key": None, "units": 0, "pool": {}, "ws": None,
          "sha": {}, "spill": None, "meta": None, "meta_host": None, "scratch": None, "lost_seen": 0}
_stats = {"instances": 0, "gen_calls": collections.Counter(), "fused_norm": collections.Counter(),
          "rope_only": collections.Counter(), "ctx_calls": 0, "ctx_tokens": 0, "ctx_halves": 0, "mixed": 0,
          "skipped_norm": collections.Counter(), "splits": {}}
_ctx = {"meta": None, "pending": None}
_patched = {}


def _read_pinned(path):
    text = path.read_text()
    sha = hashlib.sha256(text.encode()).hexdigest()
    if PINS.get(path) and not sha.startswith(PINS[path]):
        raise RuntimeError(f"kv12: {path.name} sha256 {sha[:12]} != pinned {PINS[path]}")
    return text, sha


def _source(path):
    text, sha = _read_pinned(path)
    head = text.split("\n_ext = cuda.load(", 1)[0]
    ns: dict = {"__file__": str(path)}
    exec(compile(head, str(path), "exec"), ns)  # constants and source strings only
    return ns, sha


def _load(prebuild=False):
    from kbench import cuda

    from . import fa2_prefill
    loader = cuda.load if prebuild else cuda.load_cached
    fpath, rpath, bpath = (FUSED12D, FDS12D, BASE_JSON_D) if DENSE else (FUSED12, FDS12R, BASE_JSON)
    ns, sha_f = _source(fpath)
    if fpath not in PINS:
        raise RuntimeError(f"kv12: APERTUS_KV12_FUSED={fpath} is not a pinned append kernel")
    fused = loader("qk_rope_kv12_fused12d" if DENSE else "qk_rope_kv12_fused12", ns["CUDA_SRC"], ns["CPP_SRC"],
                   ns["FUNCTIONS"])
    ns2, sha_d = _source(rpath)
    if rpath not in PINS:
        raise RuntimeError(f"kv12: APERTUS_KV12_FDS={rpath} is not a pinned reader")
    fds = loader("attn_fds12d" if DENSE else "attn_fds12r", ns2["CUDA_SRC"], ns2["CPP_SRC"],
                 ["fds_decode", "fds_smem_bytes"], extra_cuda_cflags=ns2["FLAGS"])
    cfg = {k: ns2[k] for k in ("TARGET", "SMAX", "MINP", "BAL", "CLUSTER")}
    src, cpp, fns, flags = fa2_prefill._kernel_source()
    fa2 = loader("attn_prefill_fa2ws", src, cpp, fns, extra_cuda_cflags=flags)
    text, sha_b = _read_pinned(bpath)
    base = json.loads(text)
    if base.get("layout") != ("kv12 v2 dense" if DENSE else "kv12 v1"):
        raise RuntimeError(f"kv12: base table is not for layout {LAYOUT}")
    # dense: per layer 32 ints = P bases [8, 2] then W bases [8, 2] (the kernels' base[kvh * 2 + kv], base[16 + ...])
    table = ([sum(bl, []) + sum(wl, []) for bl, wl in zip(base["base"], base["wb"])] if DENSE else base["base"])
    return fused, fds, cfg, fa2, table, {fpath.name: sha_f[:12], rpath.name: sha_d[:12],
                                         fa2_prefill.KERNEL.name: fa2_prefill.KERNEL_SHA256_PREFIX,
                                         bpath.name: sha_b[:12], "layout": LAYOUT}


def prebuild():
    _load(prebuild=True)


def split_count(B):
    c = _state["fds_cfg"]
    return max(1, min(16 if B <= c["CLUSTER"] else c["SMAX"], -(-max(c["BAL"], 1) * c["TARGET"] // (8 * B))))


def _page_stride(mgr, layer_idx):
    impl = getattr(mgr, "impl", None)
    if impl is None or not hasattr(impl, "get_page_stride"):
        if not DENSE:
            return UNIT   # v1 keeps TRT-LLM's own 64 KB pages; the pointer check above covers it
        raise RuntimeError("kv12: dense layout needs KVCacheManagerV2 (page stride unavailable)")
    from tensorrt_llm._torch.pyexecutor.kv_cache.kv_cache_manager_v2 import Role
    return int(impl.get_page_stride(mgr.layer_offsets[layer_idx], Role.KEY))


def _install_kv_manager_patch():
    """dense: KVCacheManagerV2 sizes Apertus' K and V buffers at 8 x 104 bf16 per token (6.5 KB per (page, head)),
    so its quota (bytes) buys 128/104 the pages. get_buffers returns a uint8 [pages/2, 2, 53248] view (the true page
    bytes) so that no bf16 consumer can address the dense pages with 64 KB arithmetic."""
    from tensorrt_llm._torch.pyexecutor.kv_cache import kv_cache_manager_v2 as m
    from tensorrt_llm._utils import TensorWrapper, convert_to_torch_tensor
    from tensorrt_llm.bindings import DataType
    cls = m.KVCacheManagerV2
    orig_bytes, orig_buf = cls.get_layer_bytes_per_token, cls.get_buffers

    def _ours(self, layer):
        return (self.dtype == DataType.BF16 and self.kv_factor == 2
                and self.num_kv_heads_per_layer[layer] == 8 and self.head_dim_per_layer[layer] == 128)

    @functools.wraps(orig_bytes)
    def get_layer_bytes_per_token(self, local_layer_idx, data_role):
        n = orig_bytes(self, local_layer_idx, data_role)
        if not _ours(self, local_layer_idx):
            raise RuntimeError("kv12 dense: a KV cache that is not Apertus' bf16 8 x 128 (refusing to size it)")
        if data_role in (m.Role.KEY, m.Role.VALUE):
            if n != 8 * 128 * 2:
                raise RuntimeError(f"kv12 dense: unexpected bf16 row size {n}")
            return 8 * DENSE_HEAD_DIM * 2
        if data_role == m.Role.ALL:
            return 2 * 8 * DENSE_HEAD_DIM * 2
        raise RuntimeError(f"kv12 dense: unsupported buffer role {data_role}")

    @functools.wraps(orig_buf)
    def get_buffers(self, layer_idx, kv_layout="NHD"):
        off = self.layer_offsets[layer_idx]
        addr = self.impl.get_mem_pool_base_address(off, m.Role.KEY, m.PageIndexMode.SHARED)
        npages = self.impl.get_page_index_upper_bound(off, m.Role.KEY) // self.kv_factor
        import torch
        return convert_to_torch_tensor(TensorWrapper(addr, torch.uint8, [npages, 2, UNIT]))

    cls.get_layer_bytes_per_token = get_layer_bytes_per_token
    cls.get_buffers = get_buffers
    _patched.update(bytes=get_layer_bytes_per_token, buffers=get_buffers, mgr_cls=cls)


def _ctx_scratch(lens, dev, nlayers):
    """dense: (block offsets [1, n, 2, maxp] int32, host pool pointers [[scratch, 0]], host mapping zeros [L, 2]) for
    the stock context preprocess; scratch = 2 x 64 KB per context page, grown eagerly (prefill is never captured)."""
    import torch
    key = tuple(lens)
    hit = _state.get("scratch_step")
    if hit is not None and hit[0] == key:
        return hit[1]
    if torch.cuda.is_current_stream_capturing():
        raise RuntimeError("kv12 dense: context preprocess during CUDA graph capture")
    npg = [-(-n // 32) for n in lens]
    tot, maxp = sum(npg), max(npg)
    need = tot * 2 * 65536
    sc = _state["scratch"]
    if sc is None or sc.numel() < need:
        _state["scratch"] = None
        _state["scratch"] = sc = torch.empty(max(need, 64 << 20), dtype=torch.uint8, device=dev)
    offs = torch.zeros(1, len(lens), 2, maxp, dtype=torch.int32)
    p = 0
    for i, n in enumerate(npg):
        r = torch.arange(p, p + n, dtype=torch.int32)
        offs[0, i, 0, :n] = 2 * r
        offs[0, i, 1, :n] = 2 * r + 1
        p += n
    ptrs = torch.tensor([[sc.data_ptr(), 0]], dtype=torch.int64)
    mapping = torch.zeros(nlayers, 2, dtype=torch.int32)
    val = (offs.to(dev), ptrs, mapping)
    _state["scratch_step"] = (key, val)
    return val


def check_lost():
    """dense: raise if a half lost its data (spill pool exhausted). The counter is copied to pinned memory at the end
    of every forward step (stream-ordered, non-blocking) and read at the next step's entry."""
    if not DENSE or _state["meta_host"] is None:
        return
    mh = _state["meta_host"]
    lost = int(mh[0])
    _state["spill_peak"] = max(_state.get("spill_peak", 0), int(mh[1]) - int(mh[2]))   # slots in use, per step
    if lost:
        _state["lost_seen"] = lost
        raise RuntimeError(f"kv12 dense: {lost} KV halves could not be stored (spill pool of {NSPILL} slots "
                           "exhausted): refusing to continue with lost KV data")


def _after_step():
    if DENSE and _state["meta"] is not None:
        import torch
        with torch.inference_mode():   # the buffers were created inside the engine's inference mode
            t = _state.get("test_lost")   # test hook (fail-closed test only): a lost count appears after N steps
            if t is not None:
                _state["test_lost"] = t - 1
                if t == 1:
                    _state["meta"][:1].add_(1)
            _state["meta_host"].copy_(_state["meta"][:16], non_blocking=True)


def _spill_args():
    return _state["spill"].data_ptr(), _state["meta"].data_ptr(), NSPILL


def _gen_only_claim(meta, ntok):
    """Generation-only batch with one token per sequence: the norm is deferred into fused12."""
    if meta is None or meta.num_contexts != 0 or meta.num_generations <= 0 or ntok != meta.num_generations:
        return False
    return meta.beam_width == 1 and not meta.use_spec_decoding and not meta.is_cross


def _make_class():
    import torch
    from tensorrt_llm._torch.attention.backends.fmha.phased import PhasedFmha
    from tensorrt_llm._torch.attention.backends.fmha.utils import (
        get_bmm1_scale, get_multi_processor_count_for_device, get_trtllm_gen_context_workspace_size)
    from tensorrt_llm._torch.attention.backends.interface import AttentionInputType, PredefinedAttentionMask
    from tensorrt_llm._utils import get_sm_version
    from tensorrt_llm.bindings.internal import thop
    from tensorrt_llm.functional import AttentionMaskType, PositionEmbeddingType
    from tensorrt_llm.quantization.mode import QuantMode

    ROW = (32 + 2 * 8) * 128

    class Kv12Fmha(PhasedFmha):
        def __init__(self, attn):
            super().__init__(attn)
            self._mp_count = None
            _stats["instances"] += 1

        @classmethod
        def _is_available(cls, attn) -> bool:
            rope = getattr(attn, "rope_params", None)
            ok = (get_sm_version() == 120 and not attn.is_mla_enable
                  and attn.num_heads == 32 and attn.num_kv_heads == 8 and attn.head_dim == 128
                  and abs(get_bmm1_scale(attn) - 1.0 / 128 ** 0.5) < 1e-9
                  and not QuantMode(attn.quant_mode).has_kv_cache_quant()
                  and PositionEmbeddingType(attn.position_embedding_type) == PositionEmbeddingType.rope_gpt_neox
                  and rope is not None and rope.dim == 128 and not getattr(attn, "attention_chunk_size", None)
                  and getattr(attn, "predicted_tokens_per_seq", 1) == 1)
            if not ok:
                raise RuntimeError("kv12: an attention layer does not match the kv12 contract (refusing to run "
                                   "with a stock reader next to a packed cache)")
            return True

        def _is_supported(self, q, k, v, metadata, fwd, *, phase=None) -> bool:
            return True   # every request; the phase handlers raise on what they do not cover

        # ---------------------------------------------------------------- shared checks / pool arithmetic
        def _common(self, params):
            meta, fwd = params.meta, params.fwd
            if not fwd.is_fused_qkv or params.qkv_input is None or params.key_input is not None:
                raise RuntimeError("kv12: expected fused qkv input")
            q = params.qkv_input
            if q.dtype != torch.bfloat16 or q.dim() != 2 or q.size(1) != ROW or q.stride() != (ROW, 1):
                raise RuntimeError(f"kv12: qkv layout {tuple(q.shape)} {q.dtype} {q.stride()}")
            out = params.output
            if out is None or out.dtype != torch.bfloat16 or fwd.output_sf is not None:
                raise RuntimeError("kv12: output must be bf16")
            if fwd.attention_sinks is not None or fwd.mrope_rotary_cos_sin is not None \
                    or fwd.cross_kv is not None or fwd.latent_cache is not None:
                raise RuntimeError("kv12: unsupported attention feature")
            if not fwd.update_kv_cache or meta.is_cross or meta.beam_width != 1 or meta.use_spec_decoding \
                    or meta.helix_position_offsets is not None:
                raise RuntimeError("kv12: unsupported runtime mode (cross / beams / spec decoding / helix)")
            sp = fwd.sparse_runtime_params
            if sp.block_sparse_inputs is not None or sp.sparse_kv_indices is not None \
                    or sp.sparse_attn_indices is not None:
                raise RuntimeError("kv12: sparse attention unsupported")
            if meta.kv_cache_block_offsets is None or meta.kv_cache_manager is None:
                raise RuntimeError("kv12: needs the paged KV cache")
            if params.tokens_per_block != 32 or params.kv_factor != 2:
                raise RuntimeError("kv12: KV layout changed (tokens_per_block / kv_factor)")
            mgr = meta.kv_cache_manager
            if getattr(mgr, "enable_block_reuse", False) or getattr(mgr, "kv_connector_manager", None) is not None:
                raise RuntimeError("kv12: block reuse / KV connectors would share or move packed pages")
            if getattr(mgr, "has_cache_tier_below_gpu", False):
                # V2 auto-provisions a host tier when host_cache_size is unset; MAX_UTILIZATION then suspends requests
                # and their pages come back under new page ids, but the mode bytes are indexed by page id
                raise RuntimeError("kv12: a cache tier below GPU is configured (suspend/resume migrates pages to new "
                                   "ids; kv12's mode bytes are page-indexed): set kv_cache_config.host_cache_size=0")
            if fwd.attention_window_size < mgr.max_seq_len:
                raise RuntimeError("kv12: sliding / cyclic window unsupported")

        def _pool(self, params):
            """(pool index, layer pool base, layer flags pointer); the flags table is (re)allocated eagerly."""
            meta, attn = params.meta, params.attn
            layer = attn.local_layer_idx
            mp = meta.host_kv_cache_pool_mapping
            ptrs = meta.host_kv_cache_pool_pointers
            if ptrs.dim() != 2 or ptrs.device.type != "cpu" or ptrs.size(0) != 1:
                raise RuntimeError(f"kv12: expected one primary pool, got {tuple(ptrs.shape)} {ptrs.device}")
            pool_idx, layer_in_pool = int(mp[layer, 0]), int(mp[layer, 1])
            root = int(ptrs[pool_idx, 0])
            # TRT-LLM's V2 manager grows its pool in place (same root, larger page bound), so the bound is re-checked
            # on every call; the mode-byte table covers the whole device and never needs to grow
            need = layer_in_pool * 2 + int(params.total_num_blocks)
            if _state["flags_key"] == root and need > _state["units"]:
                raise RuntimeError(f"kv12: layer {layer} addresses {need} units > mode table {_state['units']}")
            _state["bound_units"] = max(_state.get("bound_units", 0), need)
            key = (layer, root, pool_idx, layer_in_pool)   # values, not tensor addresses (host tensors are reused)
            hit = _state["pool"].get(key)
            if hit is not None:
                return hit
            capturing = torch.cuda.is_current_stream_capturing()
            if ptrs.size(1) > 1 and int(ptrs[0, 1]) != 0:
                raise RuntimeError("kv12: a secondary (host) pool is configured")
            pool_ptr = root + layer_in_pool * 2 * UNIT
            mgr = meta.kv_cache_manager
            ref = mgr.get_buffers(attn.layer_idx).data_ptr()   # host-side only
            if ref != pool_ptr:
                raise RuntimeError(f"kv12: pool pointer {pool_ptr:#x} != kv_cache_manager's {ref:#x}")
            stride = _page_stride(mgr, attn.layer_idx)
            if stride != UNIT:
                raise RuntimeError(f"kv12: KV page stride {stride} B != {UNIT} B expected by layout {LAYOUT} "
                                   "(dense needs KVCacheManagerV2 sized by kv12's patch)")
            fkey = root
            if _state["flags_key"] != fkey:
                if capturing:
                    raise RuntimeError("kv12: new KV pool first seen during CUDA graph capture (expected eager warmup)")
                dev = params.qkv_input.device
                units = torch.cuda.get_device_properties(dev).total_memory // UNIT + 64   # v1 8 MB, dense 40 MB
                _state["flags"] = None
                _state["flags"] = torch.zeros(units * 16 * ENT_BYTES, dtype=torch.uint8, device=dev)
                if DENSE:   # spill pool + meta (16 counters + allocation bitmap), with the side table: never resized
                    _state["spill"] = torch.zeros(NSPILL * 4096, dtype=torch.uint8, device=dev)
                    _state["meta"] = torch.zeros(16 + NSPILL // 32, dtype=torch.int32, device=dev)
                    _state["meta_host"] = torch.zeros(16, dtype=torch.int32, pin_memory=True)
                _state["bound_units"] = need
                _state["flags_key"], _state["units"] = fkey, units
                _state["pool"].clear()
            if need > _state["units"]:
                raise RuntimeError(f"kv12: layer {layer} addresses {need} units > flags table {_state['units']}")
            hit = (pool_idx, pool_ptr, _state["flags"].data_ptr() + layer_in_pool * 2 * 16 * ENT_BYTES)
            _state["pool"][key] = hit
            return hit

        def _workspace(self, dev):
            if _state["ws"] is None:
                if torch.cuda.is_current_stream_capturing():
                    raise RuntimeError("kv12: first fds12r call during CUDA graph capture")
                _state["ws"] = (torch.empty(1 << 21, dtype=torch.float32, device=dev),
                                torch.empty(1 << 14, dtype=torch.float32, device=dev),
                                torch.zeros(4096, dtype=torch.int32, device=dev))
            return _state["ws"]

        # ---------------------------------------------------------------- context
        def run_context(self, params) -> None:
            self._common(params)
            attn, meta, fwd = params.attn, params.meta, params.fwd
            nc, nct = params.batch_size, params.num_tokens
            if fwd.attention_mask != PredefinedAttentionMask.CAUSAL or fwd.attention_mask_data is not None \
                    or int(fwd.mask_type) != int(AttentionMaskType.causal):
                raise RuntimeError("kv12: context attention must be causal")
            prompt = meta.prompt_lens_cpu_runtime[:nc]
            kvl = meta.kv_lens_runtime[:nc]
            if not torch.equal(prompt, kvl):
                raise RuntimeError("kv12: cached prefix (chunked prefill / reuse) unsupported: the stock context "
                                   "write would clobber packed rows and its reader cannot decode them")
            if int(prompt.sum()) != nct:
                raise RuntimeError("kv12: context token count mismatch")
            q = params.qkv_input
            ws = meta.effective_workspace
            need = get_trtllm_gen_context_workspace_size(
                dtype=q.dtype, max_num_seq=meta.max_num_requests,
                max_num_tokens=max(nct, meta.max_context_length), num_heads=attn.num_heads,
                head_size=attn.head_dim, rotary_embedding_dim=attn.rope_dim, fp8_context_fmha=False)
            if ws.numel() * ws.element_size() < need:
                if torch.cuda.is_current_stream_capturing():
                    raise RuntimeError("kv12: context workspace too small during capture")
                ws.resize_((math.ceil(need / ws.element_size()),))
            if self._mp_count is None:
                self._mp_count = get_multi_processor_count_for_device(q.device.index or torch.cuda.current_device())
            pool_idx, pool_ptr, flags_ptr = self._pool(params)
            max_q = int(prompt.max())
            rope = attn.rope_params
            lens = prompt.tolist()
            if DENSE:
                # the stock preprocess addresses the cache with 64 KB blocks: give it a scratch bf16 pool (pages
                # 0..n-1 in order, built once per step) so its row writes land there, never in the dense pages
                offs, sptr, smap = _ctx_scratch(lens, q.device, meta.host_kv_cache_pool_mapping.size(0))
            else:
                offs, sptr, smap = (meta.kv_cache_block_offsets, meta.host_kv_cache_pool_pointers,
                                    meta.host_kv_cache_pool_mapping)
            res = thop.trtllm_gen_context_preprocess(
                q, ws, meta.kv_lens_cuda_runtime, meta.prompt_lens_cuda_runtime,
                offs, sptr, smap, fwd.kv_scale_orig_quant, fwd.kv_scale_quant_orig,
                fwd.out_scale, attn.rotary_inv_freq, attn.rotary_cos_sin, None,
                attn.local_layer_idx, attn.num_heads, attn.num_kv_heads, attn.head_dim,
                meta.tokens_per_block, int(AttentionMaskType.causal), attn.quant_mode,
                fwd.attention_window_size, fwd.attention_window_size, nct, nc, max_q, max_q,
                rope.dim, rope.theta, int(rope.scale_type), rope.scale, rope.max_positions,
                attn.position_embedding_type, get_bmm1_scale(attn), 1.0, 0,
                False, False, False, self._mp_count, 0, 2, False, None, False)
            cu_q = res[7]
            out2d = params.output.view(nct, attn.num_heads * attn.head_dim)
            _state["fa2"].fa2ws_prefill_into(q, cu_q, nc, max_q, out2d)
            # encode the new pages (positions 0..len-1 of every context sequence) from the post-RoPE qkv. The job list and
            # the page-range check depend only on the step's prompt lengths and block table (shared by all layers):
            # built once per step at layer 0 (one host sync, while the GPU queue is short), reused by layers 1..31.
            dev = q.device
            bt = meta.kv_cache_block_offsets[pool_idx]
            if not bt.is_contiguous() or bt.dtype != torch.int32:
                raise RuntimeError("kv12: kv_cache_block_offsets not contiguous int32")
            key = (tuple(lens), bt.data_ptr())
            step = _state.get("ctx_step")
            if attn.local_layer_idx == 0 or step is None or step[0] != key:
                cu = [0]
                jobs = []
                for i, n in enumerate(lens):
                    cu.append(cu[-1] + n)
                    jobs.extend((i, h) for h in range(-(-n // 16)))
                jobs_t = torch.tensor(jobs, dtype=torch.int32, device=dev)
                cu_t = torch.tensor(cu, dtype=torch.int32, device=dev)
                npg = -(-max(lens) // 32)
                used = (bt[:nc, :, :npg] & 0x7FFFFFFF).masked_fill(
                    torch.arange(npg, device=dev)[None, None, :]
                    >= prompt.to(dev)[:, None, None].add(31).div(32, rounding_mode="floor"), 0)
                pmax = int(used.max())
                # page ids are shared by all layers; layer l' addresses base + 2 l' pages, so its bound is this layer's
                # bound + 2 (l - l'): check against the deepest layer of the pool, and the mode table likewise
                nl = int(meta.host_kv_cache_pool_mapping.size(0))
                lip = (pool_ptr - _state["flags_key"]) // (2 * UNIT)   # layer index in the pool
                deepest = int(params.total_num_blocks) + 2 * lip - 2 * (nl - 1)
                if pmax >= deepest or 2 * (nl - 1) + pmax >= _state["units"]:
                    raise RuntimeError(f"kv12: page id {pmax} outside the deepest layer's {deepest} pages / mode table "
                                       f"{_state['units']}")
                step = _state["ctx_step"] = (key, jobs_t, cu_t, len(jobs))
            _, jobs_t, cu_t, njobs = step
            _state["fused"].kv12_ctx_encode_into(q, jobs_t, cu_t, bt.data_ptr(), bt.size(-1), pool_ptr,
                                                 _state["base_dev"][attn.local_layer_idx], flags_ptr,
                                                 *(_spill_args() if DENSE else ()))
            _stats["ctx_calls"] += 1
            _stats["ctx_tokens"] += nct
            _stats["ctx_halves"] += njobs

        # ---------------------------------------------------------------- generation
        def run_generation(self, params) -> None:
            self._common(params)
            attn, meta = params.attn, params.meta
            B = params.batch_size
            if params.input_seq_length != 1 or params.num_tokens != B:
                raise RuntimeError(f"kv12: expected one token per sequence, got {params.num_tokens} for {B}")
            if B * 8 > 4096:
                raise RuntimeError(f"kv12: batch {B} too large for the fds12r workspace")
            table = attn.rotary_cos_sin
            if table is None or table.dtype != torch.float32 or not table.is_contiguous() or table.numel() % 128:
                raise RuntimeError("kv12: rotary_cos_sin table missing or not fp32 [pos, 128]")
            pool_idx, pool_ptr, flags_ptr = self._pool(params)
            block_tables = meta.kv_cache_block_offsets[pool_idx].narrow(0, params.seq_offset, B)
            if not block_tables.is_contiguous() or block_tables.dtype != torch.int32:
                raise RuntimeError("kv12: kv_cache_block_offsets slice not contiguous int32")
            dev = params.qkv_input.device
            base = _state["base_dev"][attn.local_layer_idx]
            q_proc = torch.empty(B, attn.num_heads, attn.head_dim, dtype=torch.bfloat16, device=dev)
            pdl = _state["pdl"]
            pend = _ctx["pending"]
            if pend is not None and pend["attn"] is attn:
                _ctx["pending"] = None
                _state["fused"].fused12_into(params.qkv_input, q_proc, pend["qw"], pend["kw"], pend["eps"], table,
                                             params.sequence_lengths, block_tables.data_ptr(), block_tables.size(-1),
                                             pool_ptr, base, flags_ptr, *(_spill_args() if DENSE else ()), pdl, 4)
                _stats["fused_norm"][B] += 1
            else:
                _state["fused"].rope_kv12_into(params.qkv_input, q_proc, table, params.sequence_lengths,
                                               block_tables.data_ptr(), block_tables.size(-1), pool_ptr, base,
                                               flags_ptr, *(_spill_args() if DENSE else ()), pdl)
                _stats["rope_only"][B] += 1
            ws = self._workspace(dev)
            c = _state["fds_cfg"]
            S = split_count(B)
            if B * 8 * S * 4 * 128 > ws[0].numel():
                raise RuntimeError(f"kv12: workspace too small for batch {B} x {S} splits")
            out = params.output.view(B, attn.num_heads, attn.head_dim)
            sp = (_state["spill"].data_ptr(), NSPILL) if DENSE else ()
            _state["fds"].fds_decode(q_proc, pool_ptr, base, flags_ptr, *sp, block_tables, params.sequence_lengths[:B],
                                     out, ws[0], ws[1], ws[2], S, c["MINP"], pdl, c["TARGET"] if c["BAL"] > 0 else 0)
            _stats["gen_calls"][B] += 1
            _stats["splits"][B] = S
            if meta.num_contexts:
                _stats["mixed"] += 1

    return Kv12Fmha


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
                raise RuntimeError("kv12: Apertus attention no longer matches the fused qk-norm/RoPE contract")
            a._apertus_kv12 = True

    @functools.wraps(original_forward)
    def forward(attention, position_ids, hidden_states, attn_metadata, *args, **kwargs):
        if not getattr(attention, "_apertus_kv12", False):
            return original_forward(attention, position_ids, hidden_states, attn_metadata, *args, **kwargs)
        if _ctx["pending"] is not None:
            raise RuntimeError("kv12: stale pending fused record at layer entry")
        _ctx["meta"] = attn_metadata
        try:
            out = original_forward(attention, position_ids, hidden_states, attn_metadata, *args, **kwargs)
        finally:
            _ctx["meta"] = None
        if _ctx["pending"] is not None:
            _ctx["pending"] = None
            raise RuntimeError("kv12: QK norm was deferred to fused12 but no kv12 generation call consumed it")
        return out

    @functools.wraps(original_preprocess)
    def preprocess(attention, qkv, position_ids):
        if (getattr(attention, "_apertus_kv12", False)
                and isinstance(qkv, torch.Tensor) and qkv.ndim == 2 and qkv.is_cuda
                and qkv.dtype == torch.bfloat16 and qkv.shape[1] == 6144 and qkv.is_contiguous()
                and _gen_only_claim(_ctx["meta"], qkv.shape[0])):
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
    import torch
    if os.environ.get("TLLM_FMHA_LIBS"):
        raise RuntimeError("kv12: unset TLLM_FMHA_LIBS (it would override the registry order)")
    from .. import requested_entries
    clash = set(SUPERSEDES) & set(requested_entries())
    if clash:
        raise RuntimeError(f"kv12 supersedes {sorted(clash)}: request kv12 alone for attention")
    fused, fds, cfg, fa2, base, sha = _load()
    _state.update(fused=fused, fds=fds, fds_cfg=cfg, fa2=fa2, base=base, sha=sha,
                  pdl=os.environ.get("APERTUS_QKR_PDL", "1") != "0")
    bt = torch.tensor(base, dtype=torch.int32)
    if tuple(bt.shape) != ((32, 32) if DENSE else (32, 8, 2)) or int(bt.min()) < 1 or int(bt.max()) > 240:
        raise RuntimeError(f"kv12: base table shape {tuple(bt.shape)} / range")
    _state["base_dev"] = [bt[i].contiguous().cuda() for i in range(32)]
    from tensorrt_llm._torch.attention.backends.fmha import registry
    cls = _make_class()
    libs = registry.FMHA_LIBS
    if LIB_NAME in libs:
        raise RuntimeError(f"kv12: unexpected FMHA registry {list(libs)}")
    items = list(libs.items())
    libs.clear()
    libs[LIB_NAME] = cls
    for name, value in items:
        libs[name] = value
    registry.DEFAULT_FMHA_LIBS = tuple(n for n in libs if n != "prims_ts")
    enabled = registry.get_enabled_fmha_lib_classes()
    if not enabled or enabled[0] is not cls:
        raise RuntimeError("kv12: registry insertion did not take effect")
    _install_model_patches()
    if DENSE:
        if os.environ.get("APERTUS_KV12_TEST_LOST"):
            _state["test_lost"] = int(os.environ["APERTUS_KV12_TEST_LOST"])
        _install_kv_manager_patch()
        if os.environ.get("TRTLLM_KV_FRESH_PAGE_FILL", "").strip():
            raise RuntimeError("kv12 dense: TRTLLM_KV_FRESH_PAGE_FILL fills pages through a bf16 view")
        from tensorrt_llm._torch.pyexecutor.model_engine import PyTorchModelEngine
        orig_fwd = PyTorchModelEngine.forward

        @functools.wraps(orig_fwd)
        def engine_forward(self, *a, **k):
            check_lost()
            out = orig_fwd(self, *a, **k)
            _after_step()
            return out
        PyTorchModelEngine.forward = engine_forward
        _patched.update(engine_forward=engine_forward, engine_cls=PyTorchModelEngine)
    # every decode batch normalises inside fused12, so qk_norm_packed only runs eagerly (prefill / mixed batches)
    if "qk_norm_packed" in requested_entries():
        from . import qk_norm_packed as qn
        orig_ready = qn.assert_ready

        def ready(*, require_hits=False, _o=orig_ready):
            _o(require_hits=False)
            if require_hits and not qn._hits:
                raise RuntimeError("qk_norm_packed has no executed route")
        qn.assert_ready = ready
    _state.update(installed=True, cls=cls)


def status():
    return {"kernels": _state["sha"], "installed": _state["installed"], "pdl": _state["pdl"],
            "instances": _stats["instances"], "fds_cfg": _state["fds_cfg"], "flags_units": _state["units"],
            "gen_calls": {str(b): n for b, n in sorted(_stats["gen_calls"].items())},
            "fused_norm": {str(b): n for b, n in sorted(_stats["fused_norm"].items())},
            "rope_only": {str(b): n for b, n in sorted(_stats["rope_only"].items())},
            "skipped_norm": {str(b): n for b, n in sorted(_stats["skipped_norm"].items())},
            "splits": {str(b): n for b, n in sorted(_stats["splits"].items())},
            "ctx_calls": _stats["ctx_calls"], "ctx_tokens": _stats["ctx_tokens"], "ctx_halves": _stats["ctx_halves"],
            "mixed": _stats["mixed"], "layout": LAYOUT, "spill_meta": _spill_meta(),
            "calls_eager_or_capture": {f"b{b}": n for b, n in sorted(_stats["gen_calls"].items())}}


def _spill_meta():
    if not DENSE or _state["meta"] is None:
        return None
    m = _state["meta"][:16].tolist()
    bm = _state["meta"][16:].cpu()
    used = int(sum(bin(int(w) & 0xFFFFFFFF).count("1") for w in bm.tolist()))
    return {"lost": m[0], "allocs": m[1], "frees": m[2], "decode_p2w": m[3], "decode_to_s": m[4], "ctx_w": m[5],
            "ctx_s": m[6], "slots_in_use": used, "peak_in_use_per_step": _state.get("spill_peak", 0), "slots": NSPILL}


def assert_ready(require_hits=False):
    if not _state["installed"]:
        raise RuntimeError("kv12: not installed")
    from tensorrt_llm._torch.attention.backends.fmha import registry
    from tensorrt_llm._torch.models.modeling_apertus import ApertusAttention, ApertusModel
    if registry.FMHA_LIBS.get(LIB_NAME) is not _state["cls"] or next(iter(registry.FMHA_LIBS)) != LIB_NAME:
        raise RuntimeError("kv12: registry entry replaced or no longer first")
    if (not patch_is_active(ApertusModel.__init__, _patched["init"])
            or not patch_is_active(ApertusAttention.forward, _patched["forward"])
            or not patch_is_active(ApertusAttention.preprocess_qkv, _patched["preprocess"])):
        raise RuntimeError("kv12: model patch replaced")
    if DENSE:
        cls = _patched["mgr_cls"]
        if (not patch_is_active(cls.get_layer_bytes_per_token, _patched["bytes"])
                or not patch_is_active(cls.get_buffers, _patched["buffers"])
                or not patch_is_active(_patched["engine_cls"].forward, _patched["engine_forward"])):
            raise RuntimeError("kv12 dense: KV manager / engine patch replaced")
        check_lost()
    if _stats["instances"] == 0:
        raise RuntimeError("kv12: no attention layer instantiated the library (model built before install?)")
    if require_hits and not (_stats["gen_calls"] and _stats["ctx_calls"]):
        raise RuntimeError("kv12: installed but no context and generation batch ran")
