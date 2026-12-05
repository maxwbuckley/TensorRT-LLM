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
"""Checks for the c12w Apertus features (apertus_opt/README-c12w.md).

CPU (always):
- the presets register with their entries/conflicts; every vendored file still
  matches plans/c12w/PROVENANCE.json; the shipped engine YAMLs are LLM API fields;
- the v10 route table (133 c12w keys) pins existing vendored kernels;
- the exhaustive codec proof (all 65,536 BF16 codes, several windows).
CPU with the archive (``TRTLLM_APERTUS_C12W_ARCHIVE``) and checkpoint (``APERTUS_MODEL``):
- serialized-archive re-read and fused-QKV binding check for a subset of layers;
- the encoder re-packs a tensor subset to byte-identical files.
GPU (SM120, archive and checkpoint):
- R30 (M<=16, all 25 keys + 20 synthetic tests): bit-exact vs F.linear with pinned
  FP32 accumulation (ApertusBench kbench/problems/decode_c12w_mma/problem.py), plus the
  25 keys on the archive's own layer-0/lm_head matrices;
- every v10 route row on archive layer-0/lm_head matrices: kernels under
  ``gemm_c12w/`` bit-exact (gemm_c12w/problem.py), all others within the bf16
  rounding + FP32 reduction allowance (gemm_c12w_prefill/problem.py); the bounded
  native head (bit-exact at M<=16); exact scratch reconstruction.

Engine level (script mode; each run one fresh process, one model at a time)::

    python test_c12w.py smoke {stock,c12w_dual16,c12w_packed16,c12w_v10} OUT.json
    python test_c12w.py compare STOCK.json ARM.json
"""

import hashlib
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

HERE = Path(__file__).resolve()
REPO = HERE.parents[5]
PKG = REPO / "tensorrt_llm/_torch/models/apertus_opt"
PLANS = PKG / "plans/c12w"
MODEL = Path(
    os.path.expanduser(os.environ.get("APERTUS_MODEL", "~/models/swiss-ai/Apertus-v1.5-8B"))
)
ARCHIVE = Path(os.path.expanduser(os.environ.get("TRTLLM_APERTUS_C12W_ARCHIVE", "/nonexistent")))
PACK = "tensorrt_llm._torch.models.apertus_opt.c12w_pack"


def _sm120():
    try:
        import torch
    except ImportError:
        return False
    return torch.cuda.is_available() and torch.cuda.get_device_capability() == (12, 0)


HAVE_DATA = (MODEL / "config.json").exists() and (ARCHIVE / "manifest.json").exists()
DATA = pytest.mark.skipif(
    not HAVE_DATA, reason="needs TRTLLM_APERTUS_C12W_ARCHIVE and the checkpoint"
)
GPU = pytest.mark.skipif(
    not (HAVE_DATA and _sm120()), reason="needs SM120, the archive and the checkpoint"
)


def _sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _cli(*args, timeout=3600):
    proc = subprocess.run(
        [sys.executable, "-m", PACK, *map(str, args)],
        capture_output=True,
        text=True,
        timeout=timeout,
        env=dict(os.environ, PYTHONPATH=str(REPO)),
    )
    print(proc.stdout[-4000:], proc.stderr[-4000:])
    assert proc.returncode == 0
    return proc.stdout


# ------------------------------------------------------------------------- CPU


def test_features_registered():
    from tensorrt_llm._torch.models import apertus_opt

    apertus_opt._load_features()
    f = apertus_opt.FEATURES
    v8 = ("gemm_stack_v7", "qk_norm_packed", "up_xielu_lut", "xqa_qkr", "blkoff_bounded")
    assert f["c12w_dual16"].entries == v8 + ("c12w_workspace_alias", "c12w_dual16")
    assert f["c12w_packed16"].entries == v8 + ("c12w_packed16",)
    assert f["c12w_v10"].entries == (
        "gemm_stack_v7",
        "qk_norm_packed",
        "up_xielu_lut",
        "c12w_kv12_t16",
        "blkoff_bounded",
        "c12w_sched_guard_t18",
        "c12w_v10",
    )
    assert f["c12w_v10"].env_defaults["APERTUS_KV12_LAYOUT"] == "dense"
    assert "v8mixed" in f["c12w_v10"].conflicts and "kv12" in f["c12w_v10"].conflicts
    for name in ("c12w_dual16", "c12w_packed16"):
        assert "v8mixed" not in f[name].conflicts  # combining with v8mixed is the measured recipe


def test_provenance_hashes():
    vendored = json.loads((PLANS / "PROVENANCE.json").read_text())
    assert len(vendored) > 100
    bad = [p for p, r in vendored.items() if _sha(PKG / p) != r["vendored_sha256"]]
    assert not bad, bad


def test_engine_yamls():
    import yaml

    from tensorrt_llm.llmapi import KvCacheConfig
    from tensorrt_llm.llmapi.llm_args import TorchLlmArgs

    expected_kv = {"dual16": {"max_tokens": 9216}, "packed16": {}, "v10": {"host_cache_size": 0}}
    for name, extra in expected_kv.items():
        cfg = yaml.safe_load((PLANS / f"{name}.yaml").read_text())
        assert set(cfg) <= set(TorchLlmArgs.model_fields), name
        kv = cfg["kv_cache_config"]
        assert set(kv) <= set(KvCacheConfig.model_fields)
        assert kv["enable_block_reuse"] is False
        for key, value in extra.items():
            assert kv[key] == value, (name, key)
        assert cfg["max_num_tokens"] == 8192 and cfg["max_seq_len"] == 9216
        assert cfg["cuda_graph_config"] == {"enable_padding": True, "max_batch_size": 128}


def test_v10_route_table():
    table = json.loads((PLANS / "v10-routes.json").read_text())
    rows = table["rows"]
    assert len(rows) == 133 and table["activated_up256"] is True
    count = {
        p: sum(r["phase"] == p for r in rows)
        for p in ("pure_decode", "graph_decode", "eager_context")
    }
    assert count == {"pure_decode": 25, "graph_decode": 70, "eager_context": 38}
    graph = {tuple(r["key"]) for r in rows if r["phase"] == "graph_decode"}
    assert graph == {
        (m, n, k)
        for m in range(24, 129, 8)
        for n, k in ((6144, 4096), (4096, 4096), (21504, 4096), (4096, 21504), (131072, 4096))
    }
    for r in rows:
        assert _sha(PKG / "kernels/c12w" / r["source"]) == r["sha256"], r["source"]


def test_codec_proof():
    assert "codec proof PASS" in _cli("--prove-codec", timeout=900)


@DATA
def test_archive_verify_subset(tmp_path):
    out = _cli(
        "--verify-only",
        "--model",
        MODEL,
        "--out",
        ARCHIVE,
        "--verify-layers",
        "0",
        "31",
        "head",
        "--report-dir",
        tmp_path,
    )
    serialized = json.loads((tmp_path / "serialized-proof.json").read_text())
    binding = json.loads((tmp_path / "binding-proof.json").read_text())
    assert serialized["complete"] and serialized["tensors"] == 29
    assert all(r["matches_original_sha"] for r in serialized["records"])
    assert binding["fused_qkv_modules"] == 2 and not binding["cuda_initialized"]
    assert "manifest sha256:" in out


@DATA
def test_encoder_reproduces_archive(tmp_path):
    """Re-pack a subset (layer 0's o_proj, all 32 layers' norms, lm_head) and compare
    every serialized file hash with the measured archive's manifest."""
    scratch = Path(os.environ.get("TRTLLM_APERTUS_C12W_SCRATCH", tmp_path))
    model = scratch / "subset-model"
    out = scratch / "subset-archive"
    model.mkdir(parents=True, exist_ok=True)
    if out.exists():
        shutil.rmtree(out)
    index = json.loads((MODEL / "model.safetensors.index.json").read_text())
    keep = {
        k: v
        for k, v in index["weight_map"].items()
        if k.endswith("attention_layernorm.weight")
        or k == "lm_head.weight"
        or k == "model.language_model.layers.0.self_attn.o_proj.weight"
    }
    for shard in set(keep.values()):
        link = model / shard
        if not link.exists():
            link.symlink_to(MODEL / shard)
    (model / "model.safetensors.index.json").write_text(json.dumps(dict(index, weight_map=keep)))
    _cli("--model", model, "--out", out, "--no-verify", timeout=1800)
    measured = {
        r["tensor"]: r for r in json.loads((ARCHIVE / "manifest.json").read_text())["records"]
    }
    ours = json.loads((out / "manifest.json").read_text())
    assert ours["tensors"] == len(keep) == 34 and not ours["cuda_initialized"]
    for r in ours["records"]:
        m = measured[r["tensor"]]
        for field in (
            "files_sha256",
            "original_bits_sha256",
            "exponent_base",
            "escapes",
            "raw_escape_groups",
            "codec_sha256",
            "row_codec_sha256",
            "parent_codec_sha256",
        ):
            assert r[field] == m[field], (r["tensor"], field)


# ------------------------------------------------------------------------- GPU


def _kernels():
    from tensorrt_llm._torch.models.apertus_opt import _jit

    _jit.install_kbench_alias()
    from tensorrt_llm._torch.models.apertus_opt.c12w import load_kernel
    from tensorrt_llm._torch.models.apertus_opt.paths import KERNELS_DIR

    return load_kernel, KERNELS_DIR / "c12w"


def _layer0(archive, op):
    keys = archive.linear_groups()[
        "lm_head"
        if op == "head"
        else {
            "qkv": "layers.0.self_attn.qkv_proj",
            "o": "layers.0.self_attn.o_proj",
            "up": "layers.0.mlp.up_proj",
            "down": "layers.0.mlp.down_proj",
        }[op]
    ]
    return archive.matrix(keys)


OPS = {
    (6144, 4096): "qkv",
    (4096, 4096): "o",
    (21504, 4096): "up",
    (4096, 21504): "down",
    (131072, 4096): "head",
}


class _Operands:
    """Archive layer-0 / lm_head operands on the GPU and their exact decoded weights,
    each decoded weight checked against the checkpoint bits."""

    def __init__(self, load_kernel, root):
        import torch

        from tensorrt_llm._torch.models.apertus_opt.c12w import open_archive

        self.torch = torch
        self.archive = open_archive()
        self.decoder = load_kernel(root / "decode_c12w_mma/decode_linear.py")._ext
        self.cache = {}

    def get(self, shape):
        torch = self.torch
        if shape not in self.cache:
            for key in list(self.cache):  # keep memory bounded: one matrix at a time
                del self.cache[key]
            packed = _layer0(self.archive, OPS[shape])
            gpu = {
                k: torch.from_numpy(getattr(packed, k).copy()).cuda()
                for k in ("words", "header", "payload", "bias")
            }
            n, k = shape
            w = torch.empty((n, k), dtype=torch.bfloat16, device="cuda")
            self.decoder.unpack_into(
                gpu["words"], gpu["header"], gpu["payload"], gpu["bias"], w, n, k
            )
            packed.verify_original_cpu(w.cpu().view(torch.uint16).numpy())
            self.cache[shape] = (gpu, w)
        return self.cache[shape]

    def inputs(self, m, shape, seed=1234):
        torch = self.torch
        gpu, w = self.get(shape)
        g = torch.Generator().manual_seed(seed + m)
        x = torch.randn((m, shape[1]), generator=g).to(torch.bfloat16).cuda()
        return dict(x=x, n=shape[0], k=shape[1], **gpu), w


@GPU
def test_r30_bit_exact():
    import torch

    load_kernel, root = _kernels()
    problem = load_kernel(root / "decode_c12w_mma/problem.py")
    r30 = load_kernel(root / "decode_c12w_mma/r30.py")
    state = problem.setup()
    r30.prepare(state)
    failures = []
    for shape in problem.SHAPES + problem.TESTS:
        for seed in (101, 202):
            inputs = problem.make_inputs(shape, seed, state)
            out = r30.kernel_fn(inputs)
            ok, msg = problem.check(out, problem.reference(inputs, state), inputs, state)
            if not ok:
                failures.append((shape["name"], seed, msg))
    del state
    torch.cuda.empty_cache()
    operands = _Operands(load_kernel, root)
    for shape in OPS:
        for m in (1, 2, 4, 8, 16):
            inputs, w = operands.inputs(m, shape)
            out = r30.kernel_fn(inputs)
            ok, msg = problem.check(out, problem.reference(dict(inputs, w=w), None), inputs, None)
            if not ok:
                failures.append(("archive", m, shape, msg))
    assert not failures, failures


@GPU
def test_v10_kernels():
    import torch

    load_kernel, root = _kernels()
    from tensorrt_llm._torch.models.apertus_opt.c12w import v10_routes

    strict = load_kernel(root / "v10/kbench/problems/gemm_c12w/problem.py")
    tolerant = load_kernel(root / "v10/kbench/problems/gemm_c12w_prefill/problem.py")
    routes = v10_routes.Routes()
    scratch = torch.empty(2 * 21504 * 4096, dtype=torch.bfloat16, device="cuda")
    routes.prepare(scratch)
    operands = _Operands(load_kernel, root)
    failures, checked = [], []
    rows = sorted(routes.rows.items(), key=lambda item: (item[0][1][1:], item[0][1][0]))
    for (phase, key), (path, row) in rows:
        m, n, k = key
        if (m, n, k) in ((256, 21504, 4096), (512, 21504, 4096)) and phase == "eager_context":
            continue  # activated UP (fused xIELU LUT): checked in-engine only
        inputs, w = operands.inputs(m, (n, k))
        call = (
            dict(inputs, split_override=row["splits"]) if row.get("splits") is not None else inputs
        )
        out = routes.modules[path].kernel_fn(call)
        data = dict(inputs, w=w)
        exact = "/gemm_c12w/" in path or path.endswith("r30.py")
        problem = strict if exact else tolerant
        ok, msg = problem.check(out, problem.reference(data, None), data, None)
        checked.append((phase, key, "exact" if exact else "tolerance", Path(path).name))
        if not ok:
            failures.append((phase, key, Path(path).name, msg))
    # Bounded native head (keys without a route) and exact scratch reconstruction.
    head = routes.headtile
    for m in (3, 9, 31, 127):
        inputs, w = operands.inputs(m, (131072, 4096))
        out = head.kernel_fn(inputs)
        data = dict(inputs, w=w)
        problem = strict if m <= 16 else tolerant
        ok, msg = problem.check(out, problem.reference(data, None), data, None)
        checked.append(("bounded_native_head", m))
        if not ok:
            failures.append(("bounded_native_head", m, msg))
    for shape in ((6144, 4096), (4096, 21504)):
        inputs, w = operands.inputs(1, shape)
        weight = scratch[: shape[0] * shape[1]].view(shape)
        routes.unpack.unpack_into(inputs, weight, 1360)
        if not torch.equal(weight.view(torch.int16), w.view(torch.int16)):
            failures.append(("unpackcoal", shape))
    print(
        json.dumps(
            dict(checked=len(checked), exact=sum(c[2] == "exact" for c in checked if len(c) > 2))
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
CONFIG = {
    "stock": "packed16.yaml",
    "c12w_dual16": "dual16.yaml",
    "c12w_packed16": "packed16.yaml",
    "c12w_v10": "v10.yaml",
    "v8mixed": "packed16.yaml",
}


def _memory():
    import torch

    free, total = torch.cuda.mem_get_info()
    return dict(
        allocated=torch.cuda.memory_allocated(),
        reserved=torch.cuda.memory_reserved(),
        driver_free=free,
        driver_total=total,
    )


def _smoke(arm, out):
    import yaml

    if arm == "stock":
        os.environ.pop("TRTLLM_APERTUS_OPT", None)
    else:
        os.environ["TRTLLM_APERTUS_OPT"] = arm
    # In-process worker so this process can read status(); not required by the features.
    os.environ["TLLM_WORKER_USE_SINGLE_PROCESS"] = "1"
    from tensorrt_llm import LLM, SamplingParams

    cfg = yaml.safe_load((PLANS / CONFIG[arm]).read_text())
    # Smoke-only override, recorded in the result: on a GPU that also drives a desktop,
    # dual16 (29.4 GB of weights) can run out of memory in the max_num_tokens warmup.
    override = os.environ.get("C12W_SMOKE_MAX_NUM_TOKENS")
    if override:
        cfg["max_num_tokens"] = int(override)
    llm = LLM(model=str(MODEL), **cfg)
    result = {"arm": arm, "config": CONFIG[arm], "max_num_tokens": cfg["max_num_tokens"]}
    try:
        result["kv_cache_capacity"] = llm.get_kv_cache_capacity()
        result["memory_after_build"] = _memory()
        sp = SamplingParams(max_tokens=64, temperature=0.0, ignore_eos=True)
        outs = llm.generate(PROMPTS, sampling_params=sp, use_tqdm=False)
        result["batch"] = [o.outputs[0].token_ids for o in outs]
        result["batch_text"] = [o.outputs[0].text for o in outs]
        single = [llm.generate([p], sampling_params=sp, use_tqdm=False)[0] for p in PROMPTS[:2]]
        result["single"] = [o.outputs[0].token_ids for o in single]
        from tensorrt_llm._torch.models import apertus_opt

        result["active_entries"] = list(apertus_opt.active_entries())
        if result["active_entries"]:
            try:
                apertus_opt.assert_ready(require_hits=False)
                result["assert_ready"] = "PASS"
            except Exception as error:  # report, then fail below
                result["assert_ready"] = f"FAIL: {error!r}"
            name = [
                e
                for e in result["active_entries"]
                if e in ("c12w_dual16", "c12w_packed16", "c12w_v10")
            ]
            if name:
                module = apertus_opt._active[name[0]]
                try:
                    module.assert_ready(require_hits=True)
                    result["assert_ready_require_hits"] = "PASS"
                except Exception as error:
                    result["assert_ready_require_hits"] = f"FAIL: {error!r}"
            result["status"] = apertus_opt.status()
    finally:
        llm.shutdown()
    Path(out).write_text(json.dumps(result, indent=1, default=str) + "\n")
    if str(result.get("assert_ready", "PASS")).startswith("FAIL"):
        raise SystemExit(result["assert_ready"])


def _compare(stock_path, arm_path):
    stock, arm = (json.loads(Path(p).read_text()) for p in (stock_path, arm_path))
    rows = []
    for group in ("batch", "single"):
        for i, (a, b) in enumerate(zip(stock[group], arm[group])):
            first = next((j for j, (x, y) in enumerate(zip(a, b)) if x != y), None)
            same = sum(x == y for x, y in zip(a, b))
            rows.append(
                {"group": group, "prompt": i, "match": f"{same}/{len(a)}", "first_diff": first}
            )
    print(json.dumps(rows, indent=1))
    total = sum(int(r["match"].split("/")[0]) for r in rows)
    count = sum(int(r["match"].split("/")[1]) for r in rows)
    print(
        json.dumps(
            {
                "token_match_rate": total / count,
                "kv_tokens": {
                    "stock": stock.get("kv_cache_capacity"),
                    arm["arm"]: arm.get("kv_cache_capacity"),
                },
            }
        )
    )


if __name__ == "__main__":
    mode = sys.argv[1]
    if mode == "smoke":
        _smoke(sys.argv[2], sys.argv[3])
    elif mode == "compare":
        _compare(sys.argv[2], sys.argv[3])
    else:
        raise SystemExit(f"unknown mode {mode!r}")
