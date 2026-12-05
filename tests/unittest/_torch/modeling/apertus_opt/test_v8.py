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
"""Parity checks for the ``v8`` / ``v8mixed`` Apertus features (apertus_opt/README-v8.md).

Operator level (pytest, SM120 only):
- ``qk_norm_packed``'s kernel is bit-exact with the stock FlashInfer RMSNorm path
  (ApertusBench ``kbench/problems/qk_pack/problem.py`` inputs and check);
- ``blkoff_bounded``'s kernel is bit-exact with TRT-LLM's block-offset copy kernel on the
  bounded region (``kbench/problems/block_offsets/problem.py``);
- GEMM routes of every kernel family (v5 table helpers, lm_head graph helpers, dsk_frozen1,
  dsk_mid2, ws_frozen, and every selected v7 key) against an FP32 reference, within one BF16
  rounding (2**-8 relative) plus an FP32 reduction allowance of 8 * eps32 * sum|x * w|
  (``kbench/problems/gemm_stack_v7/problem.py``).

Engine level (script mode, needs the Apertus-v1.5-8B checkpoint; each mode is one fresh
process because the patches are process-global):

    python test_v8.py composition OUT.json   # xqa_qkr fused q/K/V vs stock replay, bit for bit,
                                             # plus APERTUS_BLKOFF_CHECK=1 (ApertusBench
                                             # agents/task9/composition.py)
    python test_v8.py smoke {stock,v8mixed,v8} OUT.json   # greedy tokens + status()
    python test_v8.py compare STOCK.json V8MIXED.json      # token match rate
"""

import importlib.util
import json
import os
import sys
from pathlib import Path

import pytest
import torch

MODEL = Path(os.environ.get("APERTUS_MODEL", Path.home() / "models/swiss-ai/Apertus-v1.5-8B"))


def _sm120():
    return torch.cuda.is_available() and torch.cuda.get_device_capability() == (12, 0)


pytestmark = pytest.mark.skipif(not _sm120(), reason="v8 kernels are SM120-only")


def _opt():
    from tensorrt_llm._torch.models import apertus_opt
    from tensorrt_llm._torch.models.apertus_opt import _jit

    _jit.install_kbench_alias()
    return apertus_opt


def _problem(rel):
    from tensorrt_llm._torch.models.apertus_opt.inject._v8_common import PROBLEMS

    path = PROBLEMS / rel
    spec = importlib.util.spec_from_file_location("v8_problem_" + rel.replace("/", "_")[:-3], path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


# ---------------------------------------------------------------- qk_norm_packed


def test_qk_pack_bit_exact():
    _opt()
    from tensorrt_llm._torch.models.apertus_opt.inject import fusion_source

    ext = fusion_source.load("qk_pack").ext
    problem = _problem("qk_pack/problem.py")
    state = problem.setup()
    cases = list(problem.SHAPES) + list(problem.TESTS)
    failures = []
    for seed in (1, 2):
        for shape in cases:
            inputs = problem.make_inputs(shape, seed, state)
            snapshot = {k: v.clone() for k, v in inputs.items() if isinstance(v, torch.Tensor)}
            out = ext.packed(
                inputs["qkv"],
                inputs["qw"],
                inputs["kw"],
                inputs["qw"],
                inputs["qw"],
                inputs["eps"],
                False,
                4,
            )
            ok, message = problem.check(out, problem.reference(inputs, state), inputs, state)
            unchanged = all(
                torch.equal(inputs[k].view(torch.int16), v.view(torch.int16))
                for k, v in snapshot.items()
            )
            if not ok or not unchanged:
                failures.append((shape["name"], seed, message, unchanged))
    assert not failures, failures


# ---------------------------------------------------------------- blkoff_bounded


def test_blkoff_bounded_bit_exact():
    _opt()
    from tensorrt_llm._torch.models.apertus_opt.inject import blkoff_bounded
    from tensorrt_llm._torch.models.apertus_opt.inject._v8_common import load_cached

    ns, _ = blkoff_bounded._source()
    ext = load_cached("blkoff_bounded", ns["CUDA_SRC"], ns["CPP_SRC"], ["run"])
    problem = _problem("block_offsets/problem.py")
    production = _problem("block_offsets/production.py")
    state = problem.setup()
    failures = []
    for seed in (3, 4):
        for shape in list(problem.SHAPES) + list(problem.TESTS):
            inputs = problem.make_inputs(shape, seed, state)
            h = inputs["host"]
            dst = inputs["dst"].clone()
            ext.run(h["src"], dst, h["copy_idx"], h["scale"], h["kv_off"], inputs["max_blocks"])
            ref = problem.reference(inputs, state)
            ok, message = problem.check(dst, ref, inputs, state)
            # Also against TRT-LLM's own kernel (all columns) on the bounded region.
            stock = inputs["dst"].clone()
            production._ext.run(h["src"], stock, h["copy_idx"], h["scale"], h["kv_off"])
            b, mb = ref.shape[1], inputs["max_blocks"]
            same = torch.equal(stock[:, :b, :, :mb], dst[:, :b, :, :mb])
            if not ok or not same:
                failures.append((shape["name"], seed, message, same))
    torch.cuda.synchronize()
    assert not failures, failures


# ---------------------------------------------------------------- GEMM routes

_EPS32 = torch.finfo(torch.float32).eps


def _gemm_inputs(key, seed):
    m, n, k = key
    g = torch.Generator(device="cuda").manual_seed(seed)
    x = torch.randn(m, k, device="cuda", dtype=torch.bfloat16, generator=g)
    w = (0.02 * torch.randn(n, k, device="cuda", dtype=torch.float32, generator=g)).to(
        torch.bfloat16
    )
    return x, w


def _gemm_check(out, x, w):
    if out.shape != (x.shape[0], w.shape[0]) or out.dtype != torch.bfloat16:
        return f"shape/dtype {tuple(out.shape)} {out.dtype}"
    xf, wf = x.float(), w.float()
    prev = torch.backends.cuda.matmul.allow_tf32
    torch.backends.cuda.matmul.allow_tf32 = False
    try:
        value = xf @ wf.T
        abs_sum = xf.abs() @ wf.abs().T
    finally:
        torch.backends.cuda.matmul.allow_tf32 = prev
    tolerance = value.abs() / 256 + 8 * _EPS32 * abs_sum
    err = (out.float() - value).abs()
    bad = ~torch.isfinite(out) | (err > tolerance)
    n_bad = int(bad.sum())
    if n_bad:
        return f"{n_bad}/{out.numel()} outside bf16 rounding + fp32 allowance (max err {float(err.max()):.4g})"
    return None


def _spot(keys_by_family, run, seed=11):
    failures, checked = [], []
    for family, keys in keys_by_family.items():
        for key in keys:
            x, w = _gemm_inputs(key, seed)
            msg = _gemm_check(run(family, key, x, w), x, w)
            checked.append((family, key))
            if msg:
                failures.append((family, key, msg))
            del x, w
    torch.cuda.synchronize()
    return failures, checked


def _by_route(routes, per_route=3):
    out = {}
    for key, route in sorted(routes.items()):
        if len(out.setdefault(route, [])) < per_route:
            out[route].append(key)
    return out


def test_gemm_v5_table_routes():
    _opt()
    from tensorrt_llm._torch.models.apertus_opt.inject import gemm_stack_v5, gemm_table

    table = gemm_stack_v5.load_table()
    runtime = gemm_table.Runtime(table)
    failures, checked = _spot(
        _by_route(table._ROUTES), lambda route, key, x, w: runtime.execute(x, w, key, route)
    )
    assert {route for route, _ in checked} == set(table._ROUTES.values())
    assert not failures, failures


def test_gemm_lm_head_graph_routes():
    _opt()
    from tensorrt_llm._torch.models.apertus_opt.inject import lm_head_graph

    table = lm_head_graph.load_table()
    runtime = lm_head_graph.Runtime(table)
    failures, _ = _spot(
        _by_route(table._ROUTES, per_route=2),
        lambda route, key, x, w: runtime.execute(x, w, key, route),
    )
    assert not failures, failures


def _v6_keys(choice):
    from tensorrt_llm._torch.models.apertus_opt.inject import gemm_stack_v6

    plan = gemm_stack_v6.load_plan()
    return sorted(tuple(r["key"]) for r in plan["rows"] if r["choice"] == choice)


@pytest.mark.parametrize(
    "entry,choice", [("gemm_dsk", "dsk_frozen1"), ("gemm_dsk_mid", "dsk_mid2")]
)
def test_gemm_v6_dsk_routes(entry, choice):
    _opt()
    import importlib

    from tensorrt_llm._torch.models.apertus_opt.inject._v8_common import load_cached

    module = importlib.import_module(f"tensorrt_llm._torch.models.apertus_opt.inject.{entry}")
    ns = module._kernel_namespace()
    runtime = module._Runtime(ns, module._load(ns, load_cached))
    keys = _v6_keys(choice)
    assert keys and all(k in ns["ROUTES"] for k in keys)
    failures, _ = _spot({choice: keys}, lambda _, key, x, w: runtime.run(x, w, ns["ROUTES"][key]))
    assert not failures, failures


def test_gemm_v6_ws_frozen_routes():
    _opt()
    from tensorrt_llm._torch.models.apertus_opt.inject import gemm_prefill_ws
    from tensorrt_llm._torch.models.apertus_opt.inject._v8_common import load_cached

    src, cpp, flags, _ = gemm_prefill_ws._kernel_source()
    exts = [
        load_cached("gemm_prefill_ws", src, cpp, gemm_prefill_ws.FUNCTIONS, extra_cuda_cflags=f)
        for f in flags
    ]
    runtime = gemm_prefill_ws._Runtime(exts)
    keys = _v6_keys("ws_frozen")
    keys = [k for k in keys if k[0] <= 2048] + [k for k in keys if k[0] == 8192][:1]
    failures, _ = _spot({"ws_frozen": keys}, lambda _, key, x, w: runtime.run(x, w))
    assert not failures, failures


def test_gemm_v7_selected_routes():
    _opt()
    from tensorrt_llm._torch.models.apertus_opt.inject import gemm_stack_v7

    plan = gemm_stack_v7.load_plan()
    routes = {tuple(r["key"]): r["choice"] for r in plan["rows"] if r["choice"] != "v6"}
    runtime = gemm_stack_v7.Runtime(routes)
    keys = [k for k in sorted(routes) if k in runtime.entries]
    assert runtime.skipped or len(keys) == len(routes)
    failures, checked = _spot({"v7": keys}, lambda _, key, x, w: runtime.run(x, w, key))
    print(
        json.dumps(
            {
                "checked": len(checked),
                "skipped": {str(k): v for k, v in runtime.skipped.items()},
                "kinds": sorted({runtime.entries[k][0] for k in keys}),
            }
        )
    )
    assert not failures, failures


# ---------------------------------------------------------------- engine (script mode)

PROMPTS = [
    "The capital of Switzerland is",
    "Write a short poem about the Alps in spring.",
    "Explain in two sentences why the sky is blue.",
    'def fibonacci(n):\n    """Return the n-th Fibonacci number."""\n',
]


def _llm_kwargs():
    import yaml

    from tensorrt_llm._torch.models.apertus_opt.inject._v8_common import PLANS

    return yaml.safe_load((PLANS / "stack_v8.yaml").read_text())


def _build_llm():
    from tensorrt_llm import LLM

    return LLM(model=str(MODEL), **_llm_kwargs())


def _smoke(arm, out):
    if arm == "stock":
        os.environ.pop("TRTLLM_APERTUS_OPT", None)
    else:
        os.environ["TRTLLM_APERTUS_OPT"] = arm
    import asyncio
    import time

    from tensorrt_llm import SamplingParams

    llm = _build_llm()
    result = {"arm": arm}
    try:
        sp = SamplingParams(max_tokens=64, temperature=0.0, ignore_eos=True)
        outs = llm.generate(PROMPTS, sampling_params=sp, use_tqdm=False)
        result["batch"] = [o.outputs[0].token_ids for o in outs]
        result["batch_text"] = [o.outputs[0].text for o in outs]

        # Staggered pair: B's prefill joins A's decode, i.e. a short mixed step (the
        # v8mixed guard's case).
        async def staggered():
            a = llm.generate_async(PROMPTS[1], sampling_params=sp)
            await asyncio.sleep(0.05)
            b = llm.generate_async(PROMPTS[2], sampling_params=sp)
            ra, rb = await a.aresult(), await b.aresult()
            return [ra.outputs[0].token_ids, rb.outputs[0].token_ids]

        t0 = time.time()
        result["staggered"] = asyncio.run(staggered())
        result["staggered_s"] = time.time() - t0
        from tensorrt_llm._torch.models import apertus_opt

        # The patches that matter live in the process that built the model. With a
        # separate worker (TLLM_WORKER_USE_SINGLE_PROCESS unset) this process installs
        # them too (it imports modeling_apertus) but builds no model; the worker checks
        # readiness and logs its status after warmup.
        result["status"] = apertus_opt.status()
        result["active_entries"] = list(apertus_opt.active_entries())
        if apertus_opt.active_entries() and os.environ.get("TLLM_WORKER_USE_SINGLE_PROCESS") == "1":
            apertus_opt.assert_ready(require_hits=False)
    finally:
        llm.shutdown()
    Path(out).write_text(json.dumps(result, indent=1, default=str) + "\n")


def _compare(stock_path, arm_path):
    stock, arm = (json.loads(Path(p).read_text()) for p in (stock_path, arm_path))
    rows = []
    for group in ("batch", "staggered"):
        for i, (a, b) in enumerate(zip(stock[group], arm[group])):
            first = next((j for j, (x, y) in enumerate(zip(a, b)) if x != y), None)
            same = sum(x == y for x, y in zip(a, b))
            rows.append(
                {"group": group, "prompt": i, "match": f"{same}/{len(a)}", "first_diff": first}
            )
    print(json.dumps(rows, indent=1))
    total = sum(int(r["match"].split("/")[0]) for r in rows)
    count = sum(int(r["match"].split("/")[1]) for r in rows)
    print(json.dumps({"token_match_rate": total / count}))


def _composition(out):
    """ApertusBench agents/task9/composition.py: after every fused qk-norm/RoPE/KV-append call
    (eager and captured), replay the stock path (packed norm + TRT-LLM generation preprocess)
    on the same input and compare q, K and V bit for bit; plus the bounded block-table check."""
    import random

    os.environ.update(
        TRTLLM_APERTUS_OPT="v8mixed", APERTUS_BLKOFF_CHECK="1", TLLM_WORKER_USE_SINGLE_PROCESS="1"
    )
    import tensorrt_llm._torch.models.modeling_apertus  # noqa: F401  (installs the patches)
    from tensorrt_llm import SamplingParams
    from tensorrt_llm._torch.attention.backends.fmha.utils import get_bmm1_scale
    from tensorrt_llm._torch.models import apertus_opt
    from tensorrt_llm._torch.models.apertus_opt.inject import qk_norm_packed, xqa_qkr
    from tensorrt_llm.bindings.internal import thop

    stats, cur = {}, {}
    real = xqa_qkr._state["fused"]
    cls = xqa_qkr._state["cls"]
    run = cls.run_generation

    class Checked:
        def __getattr__(self, name):
            return getattr(real, name)

        def fused_into(
            self, qkv, q_out, qw, kw, eps, table, seq_lens, pt_ptr, max_pages, pool_ptr, pdl, warps
        ):
            real.fused_into(
                qkv, q_out, qw, kw, eps, table, seq_lens, pt_ptr, max_pages, pool_ptr, pdl, warps
            )
            p, fmha = cur["params"], cur["self"]
            attn, meta, fwd = p.attn, p.meta, p.fwd
            B = p.batch_size
            normed = qk_norm_packed._source.ext.packed(qkv, qw, kw, qw, qw, eps, False, 4)
            rope = attn.rope_params

            def args(inp):
                return (
                    inp,
                    p.workspace,
                    p.sequence_lengths,
                    None,
                    None,
                    meta.kv_cache_block_offsets,
                    meta.host_kv_cache_pool_pointers,
                    meta.host_kv_cache_pool_mapping,
                    fwd.kv_scale_orig_quant,
                    fwd.kv_scale_quant_orig,
                    fwd.out_scale,
                    attn.rotary_inv_freq,
                    attn.rotary_cos_sin,
                    fwd.mrope_position_deltas,
                    attn.local_layer_idx,
                    p.seq_offset,
                    attn.num_heads,
                    attn.num_kv_heads,
                    attn.head_dim,
                    p.tokens_per_block,
                    attn.quant_mode,
                    p.max_attention_window_size,
                    p.cyclic_attention_window_size,
                    p.num_tokens,
                    B,
                    1,
                    p.max_past_kv_length,
                    rope.dim,
                    rope.theta,
                    int(rope.scale_type),
                    rope.scale,
                    rope.max_positions,
                    attn.position_embedding_type,
                    get_bmm1_scale(attn),
                    1.0,
                    False,
                    1,
                    0,
                    fmha._mp_count or 170,
                    p.total_num_blocks,
                    p.kv_factor,
                    True,
                    False,
                )

            pool_view = cur.get(("pool", attn.local_layer_idx))
            pos = (p.sequence_lengths[:B] - 1).long()
            if (
                pool_view is None
            ):  # first (eager) call per layer: TRT-LLM's pool tensor from a dry preprocess
                res = thop.trtllm_gen_generation_preprocess(*args(normed), skip_fmha_workspace=True)
                if res[1].data_ptr() != pool_ptr:
                    raise RuntimeError("TRT-LLM pool base != fused pool_ptr")

                class _Raw:  # page p of this layer at pool_ptr + p * 64 KB, as XQA / KVBlockArray address it
                    __cuda_array_interface__ = {
                        "shape": (1 << 20, 8, 32, 128),
                        "typestr": "<i2",
                        "data": (pool_ptr, False),
                        "version": 3,
                        "strides": None,
                    }

                pool_view = torch.as_tensor(_Raw(), device=qkv.device).view(torch.bfloat16)
                cur[("pool", attn.local_layer_idx)] = pool_view
                # the dry run rewrote the slots with stock values: redo the fused kernel
                real.fused_into(
                    qkv,
                    q_out,
                    qw,
                    kw,
                    eps,
                    table,
                    seq_lens,
                    pt_ptr,
                    max_pages,
                    pool_ptr,
                    pdl,
                    warps,
                )
            bt = meta.kv_cache_block_offsets[cur["pool_idx"](meta, attn.local_layer_idx)].narrow(
                0, p.seq_offset, B
            )
            ar = torch.arange(B, device=qkv.device)
            kp = (bt[ar, 0, pos // 32] & 0x7FFFFFFF).long()
            vp = (bt[ar, 1, pos // 32] & 0x7FFFFFFF).long()
            slot = pos % 32
            mine_k = pool_view[kp, :, slot, :].clone()
            mine_v = pool_view[vp, :, slot, :].clone()
            res = thop.trtllm_gen_generation_preprocess(*args(normed), skip_fmha_workspace=True)
            ref_q = res[0].reshape(B, -1)
            ref_k = pool_view[kp, :, slot, :]
            ref_v = pool_view[vp, :, slot, :]
            s = stats.setdefault(B, torch.zeros(4, device="cuda", dtype=torch.float64))
            s[0] += 1
            s[1] += (
                (q_out.reshape(B, -1).view(torch.int16) != ref_q.view(torch.int16)).sum().double()
            )
            s[2] += (mine_k.view(torch.int16) != ref_k.view(torch.int16)).sum().double()
            s[3] += (mine_v.view(torch.int16) != ref_v.view(torch.int16)).sum().double()
            # stock rewrote the cache with its values; put ours back
            pool_view[kp, :, slot, :] = mine_k
            pool_view[vp, :, slot, :] = mine_v

    xqa_qkr._state["fused"] = Checked()

    def run_generation(self, params, _r=run):
        cur["params"], cur["self"] = params, self
        cur["pool_idx"] = lambda meta, layer: self._pool(meta, layer)[0]
        return _r(self, params)

    cls.run_generation = run_generation

    llm = _build_llm()
    try:
        torch.cuda.synchronize()
        with torch.inference_mode():
            for s in stats.values():
                s.zero_()
        random.seed(0)
        waves = [(b, [1024] * b) for b in (1, 2, 4, 8, 16, 32, 64, 128)]
        waves += [(1, [8000]), (4, [4000] * 4), (8, [8000] + [500] * 7), (3, [31, 32, 33])]
        sp = SamplingParams(max_tokens=24, temperature=0, ignore_eos=True, detokenize=False)
        for b, lens in waves:
            prompts = [[random.randint(1000, 120000) for _ in range(n)] for n in lens]
            llm.generate(prompts, sampling_params=sp, use_tqdm=False)
            torch.cuda.synchronize()
        rows, bad = [], 0.0
        for B, s in sorted(stats.items()):
            v = [float(x) for x in s.cpu()]
            rows.append({"batch": B, "calls": v[0], "q_diff": v[1], "k_diff": v[2], "v_diff": v[3]})
            bad += v[1] + v[2] + v[3]
        apertus_opt.assert_ready(require_hits=True)
        status = apertus_opt.status()
        block = status["blkoff_bounded"]["check_mismatch_compared"]
        receipt = dict(
            passed=bool(bad == 0 and rows and block and block[0] == 0 and block[1] > 0),
            qkv_rows=rows,
            bounded_mismatch_compared=block,
            status=status,
        )
    finally:
        llm.shutdown()
    Path(out).write_text(json.dumps(receipt, indent=1, default=str) + "\n")
    print(json.dumps({"passed": receipt["passed"], "rows": rows, "blkoff": block}))
    assert receipt["passed"], (rows, block)


if __name__ == "__main__":
    mode = sys.argv[1]
    if mode == "smoke":
        _smoke(sys.argv[2], sys.argv[3])
    elif mode == "compare":
        _compare(sys.argv[2], sys.argv[3])
    elif mode == "composition":
        _composition(sys.argv[2])
    else:
        raise SystemExit(__doc__)
    sys.stdout.flush()
    sys.stderr.flush()
    os._exit(0)
