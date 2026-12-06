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
"""Checks for the ``kv12``, ``spec`` and ``sched_guard`` Apertus features
(apertus_opt/README-attn.md).

CPU (always):
- the features register with their entries, env defaults and conflicts, and every
  vendored file still matches its PROVENANCE.json hash;
- the shipped LLM configs (plans/attn/*.yaml) parse as TorchLlmArgs fields;
- sched_guard's ``replay`` rules on the mocked V2 scheduler
  (attn_testdata/sched_guard_unit.py, its own process: the guard patches the class).

GPU (SM120; one subprocess per check, because the injections are process-global):
- kernel exactness on the ApertusBench kbench problems (attn_testdata/run_problem.py):
  kv12 dense reader (fds12d_t512 / fds12d), writer (fused12d), chunked gather (chunk12)
  and spec verify (spec12), each in a CUDA graph;
- kv12d_exact.py: the dense pages' reader round trip and writer sequences, bit for bit;
- the SA draft stride repro (model-free; documents the upstream bug the sa_draft_fix
  entry works around);
Engine level (also needs the Apertus-v1.5-8B checkpoint, ``APERTUS_MODEL``):
- fail-closed cases (failclosed.py), the bf16-mirror harnesses (inengine_kv12d.py,
  chunk19.py incl. the host tier), the host-tier digest verify (diag17.py with
  APERTUS_KV12_TIER_VERIFY=1), repro18 with and without the guard;
- smoke: greedy 64 tokens on 4 prompts for stock / kv12 / spec, status() and
  assert_ready(require_hits=True), token agreement with stock reported.

Engine tests take minutes each; select them with ``-k`` and run one at a time.
Logs of each subprocess go to ``$ATTN_TEST_OUT`` (default: pytest's tmp dir).
"""

import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parent
DATA = HERE / "attn_testdata"
REPO = HERE.parents[4]
MODEL = Path(
    os.path.expanduser(os.environ.get("APERTUS_MODEL", "~/models/swiss-ai/Apertus-v1.5-8B"))
)


def _sm120():
    try:
        import torch
    except ImportError:
        return False
    return torch.cuda.is_available() and torch.cuda.get_device_capability() == (12, 0)


SM120 = pytest.mark.skipif(not _sm120(), reason="attn kernels are SM120-only")
ENGINE = pytest.mark.skipif(
    not (_sm120() and (MODEL / "config.json").exists()),
    reason="needs SM120 and the Apertus-v1.5-8B checkpoint",
)


def _out_dir(tmp_path):
    out = Path(os.environ.get("ATTN_TEST_OUT", tmp_path))
    out.mkdir(parents=True, exist_ok=True)
    return out


def _run(args, tmp_path, name, env=None, timeout=None):
    """Run one harness in its own process; return its stdout lines (also logged)."""
    out = _out_dir(tmp_path)
    full_env = dict(os.environ, ATTN_TEST_OUT=str(out), **(env or {}))
    full_env["PYTHONPATH"] = os.pathsep.join(
        p for p in (str(REPO), full_env.get("PYTHONPATH", "")) if p
    )
    timeout = timeout or int(os.environ.get("ATTN_TEST_TIMEOUT", 3600))
    proc = subprocess.run(
        [sys.executable, *map(str, args)],
        cwd=DATA,
        env=full_env,
        capture_output=True,
        text=True,
        timeout=timeout,
    )
    (out / f"{name}.log").write_text(proc.stdout + "\n--- stderr ---\n" + proc.stderr)
    assert proc.returncode == 0, f"{name} exited {proc.returncode}: {proc.stderr[-3000:]}"
    return proc.stdout.splitlines()


def _json_lines(lines, key=None):
    rows = []
    for line in lines:
        if line.startswith("{"):
            try:
                row = json.loads(line)
            except json.JSONDecodeError:
                continue
            if key is None or key in row:
                rows.append(row)
    return rows


# ---------------------------------------------------------------- CPU


def test_features_registered():
    from tensorrt_llm._torch.models import apertus_opt

    apertus_opt._load_features()
    registry = apertus_opt.FEATURES
    assert {"kv12", "spec", "sched_guard"} <= set(registry)
    kv12, spec, guard = registry["kv12"], registry["spec"], registry["sched_guard"]
    assert "attn_kv12" in kv12.entries and "attn_sched_guard" in kv12.entries
    assert "attn_kv12_checkpoint" in kv12.entries
    assert kv12.entries[0] == spec.entries[0] == "attn_exclusive"
    assert {"v8", "v8mixed"} <= set(kv12.conflicts) and {"v8", "v8mixed"} <= set(spec.conflicts)
    assert kv12.env_defaults["APERTUS_KV12_LAYOUT"] == "dense"
    assert kv12.env_defaults["APERTUS_KV12_HOST_TIER"] == "1"
    assert "spec" in kv12.conflicts and "kv12" in spec.conflicts
    assert "attn_fds_qkr" in spec.entries and "attn_sa_draft_fix" in spec.entries
    assert spec.env_defaults["APERTUS_SPEC_STACK"] == "1"
    assert guard.entries == ("attn_sched_guard",) and not guard.conflicts
    for feature in (kv12, spec, guard):
        assert all(name.startswith("attn_") for name in feature.entries)


def test_provenance_hashes():
    from tensorrt_llm._torch.models.apertus_opt.paths import PLANS_DIR

    provenance = json.loads((PLANS_DIR / "attn" / "PROVENANCE.json").read_text())
    assert provenance
    for rel, meta in provenance.items():
        data = (REPO / rel).read_bytes()
        assert hashlib.sha256(data).hexdigest() == meta["vendored_sha256"], rel
        for key in ("source_ref", "source_path", "source_sha256", "modified", "why"):
            assert key in meta, (rel, key)


@pytest.mark.parametrize(
    "name",
    ["kv12_chunked.yaml", "kv12_unchunked.yaml", "spec_adaptive.yaml", "spec_static_sa4.yaml"],
)
def test_shipped_configs_parse(name):
    import yaml

    from tensorrt_llm._torch.models.apertus_opt.paths import PLANS_DIR
    from tensorrt_llm.llmapi.llm_args import TorchLlmArgs

    kwargs = yaml.safe_load((PLANS_DIR / "attn" / name).read_text())
    fields = set(TorchLlmArgs.model_fields)
    assert set(kwargs) <= fields, set(kwargs) - fields
    kv = kwargs["kv_cache_config"]
    assert kv["tokens_per_block"] == 32 and kv["use_kv_cache_manager_v2"] is True
    assert kv["enable_block_reuse"] is False
    if name.startswith("spec"):
        assert kwargs["speculative_config"]["decoding_type"] == "SA"
    if (MODEL / "config.json").exists():
        args = TorchLlmArgs(model=str(MODEL), **kwargs)
        assert args.kv_cache_config.tokens_per_block == 32
        if name == "spec_adaptive.yaml":
            assert args.speculative_config.draft_len_schedule == {1: 6, 16: 3, 32: 1}


@pytest.mark.parametrize(
    "env",
    [
        {"TRTLLM_APERTUS_OPT": "kv12,v8mixed"},
        {"TRTLLM_APERTUS_OPT": "spec,v8"},
        {"TRTLLM_APERTUS_INJECT": "attn_exclusive,fa2_prefill,attn_kv12"},
    ],
    ids=["kv12+v8mixed", "spec+v8", "inject-foreign"],
)
def test_refuses_other_stacks(env):
    """Combining with another Apertus stack fails at install, before any entry patches anything."""
    full = {
        k: v for k, v in os.environ.items() if not k.startswith(("TRTLLM_APERTUS_", "APERTUS_"))
    }
    full.update(env, CUDA_VISIBLE_DEVICES="")
    full["PYTHONPATH"] = os.pathsep.join(p for p in (str(REPO), full.get("PYTHONPATH", "")) if p)
    code = (
        "from tensorrt_llm._torch.models import apertus_opt\n"
        "try:\n    apertus_opt.install_from_env()\nexcept (ValueError, RuntimeError) as e:\n"
        "    print('REFUSED', type(e).__name__, apertus_opt.active_entries())\n"
    )
    proc = subprocess.run(
        [sys.executable, "-c", code], env=full, capture_output=True, text=True, timeout=600
    )
    assert "REFUSED" in proc.stdout and proc.stdout.rstrip().endswith("()"), (
        proc.stdout + proc.stderr[-2000:]
    )


def test_sched_guard_unit(tmp_path):
    lines = _run(
        [DATA / "sched_guard_unit.py"],
        tmp_path,
        "sched_guard_unit",
        env={"CUDA_VISIBLE_DEVICES": ""},
        timeout=600,
    )
    assert "VERDICT PASS" in lines, lines


# ---------------------------------------------------------------- GPU, model-free

KERNEL_CASES = [
    ("attn_decode_kv12d", "fds12d_t512.py"),
    ("attn_decode_kv12d", "fds12d.py"),
    ("qk_rope_kv12d", "fused12d.py"),
    ("kv12_chunk", "chunk12.py"),
    ("kv12_spec", "spec12.py"),
]


@SM120
@pytest.mark.parametrize(
    "problem,kernel", KERNEL_CASES, ids=[f"{p}-{k[:-3]}" for p, k in KERNEL_CASES]
)
def test_kernel_problem(problem, kernel, tmp_path):
    lines = _run(
        [DATA / "run_problem.py", problem, kernel], tmp_path, f"problem_{problem}_{kernel[:-3]}"
    )
    assert "VERDICT PASS" in lines, lines[-20:]


@SM120
@pytest.mark.parametrize("reader", ["fds12d_t512.py", "fds12d.py"])
def test_kv12d_exact(reader, tmp_path):
    lines = _run(
        [DATA / "kv12d_exact.py"],
        tmp_path,
        f"kv12d_exact_{reader[:-3]}",
        env={"KV12D_READER": reader},
    )
    assert "VERDICT BIT-EXACT" in lines, lines[-20:]


@SM120
def test_sa_draft_stride_repro(tmp_path):
    """Documents https://github.com/NVIDIA/TensorRT-LLM/issues/21820 (fixed upstream by #21821)."""
    lines = _run(
        [DATA / "repro_sa_draft_stride.py"], tmp_path, "repro_sa_draft_stride", timeout=900
    )
    text = "\n".join(lines)
    result = json.loads(text[text.index("{") : text.rindex("}") + 1])
    control = result.get("extend:A_control_width4", {})
    assert control.get("ok") is True, result
    # Either the bug is present in this TensorRT-LLM (then sa_draft_fix is needed) or it has been fixed.
    assert ("BUG REPRODUCED" in lines) == (result.get("extend:B_width6_k4", {}).get("ok") is False)


# ---------------------------------------------------------------- engine level

FAILCLOSED = ["clash", "reuse", "chunk0", "hosttier0", "freshfill", "lost", "ok"]


@ENGINE
@pytest.mark.parametrize("case", FAILCLOSED)
def test_kv12_fail_closed(case, tmp_path):
    rows = _json_lines(_run([DATA / "failclosed.py", case], tmp_path, f"failclosed_{case}"), "case")
    assert rows, "no result line"
    expected = "generated" if case == "ok" else "raised"
    assert rows[-1]["result"] == expected, rows[-1]


@ENGINE
@pytest.mark.parametrize("mode", ["eager", "graph"])
def test_kv12_inengine_mirror(mode, tmp_path):
    rows = _json_lines(
        _run([DATA / "inengine_kv12d.py", mode], tmp_path, f"inengine_{mode}"), "verdict"
    )
    assert rows and rows[-1]["verdict"] == "BIT-EXACT", rows[-1:] or "no verdict"


CHUNK_CASES = {
    "dense-eager": ("eager", "dense", "isl=3000,nreq=6,mnt=1024"),
    "dense-graph-host": ("graph", "dense", "isl=3000,nreq=12,osl=256,mnt=2048,maxtok=12288,host"),
}


@ENGINE
@pytest.mark.parametrize("case", list(CHUNK_CASES))
def test_kv12_chunked_mirror(case, tmp_path):
    rows = _json_lines(
        _run([DATA / "chunk19.py", *CHUNK_CASES[case]], tmp_path, f"chunk19_{case}"), "t19chunk"
    )
    assert rows and rows[-1]["t19chunk"]["verdict"] == "BIT-EXACT", rows[-1:] or "no result"


@ENGINE
def test_kv12_host_tier_digest_verify_small(tmp_path):
    """Small version: chunk19's 12,288-token-pool case with digests checked on every suspend / resume."""
    opts = "isl=3000,nreq=12,osl=256,mnt=2048,maxtok=12288,host,tag=verify"
    lines = _run(
        [DATA / "chunk19.py", "graph", "dense", opts],
        tmp_path,
        "chunk19_host_verify",
        env={"APERTUS_KV12_TIER_VERIFY": "1"},
    )
    result = _json_lines(lines, "t19chunk")[-1]["t19chunk"]
    assert result["verdict"] == "BIT-EXACT", result
    tier = result["host_tier"]
    assert tier.get("verified", 0) > 0 and tier["verified"] == tier["restores"], tier


@ENGINE
@pytest.mark.skipif(
    os.environ.get("ATTN_LONG_TESTS") != "1",
    reason="over an hour on an RTX 5090 (48 x 4k tokens, suspension only); set ATTN_LONG_TESTS=1",
)
def test_kv12_host_tier_digest_verify(tmp_path):
    """Round trips through the host tier keep every page byte (64-bit digests, suspend vs resume)."""
    # ApertusBench job cf68's case: recompute-pause off, so KV pressure is resolved by suspension to the host tier;
    # a digest mismatch raises inside the engine and shows up as request errors.
    lines = _run(
        [DATA / "diag17.py", "kv12d", "2000", "48", "48", "norecompute,host,verify", "2048"],
        tmp_path,
        "diag17_host_verify",
    )
    summary = _json_lines(lines, "summary")[-1]["summary"]
    assert summary["errors"] == 0, summary
    tier = summary.get("host_tier") or {}
    assert tier.get("verified", 0) > 0, tier


@ENGINE
@pytest.mark.parametrize("guard", [False, True], ids=["stock", "guard"])
def test_repro18(guard, tmp_path):
    """Stock TensorRT-LLM deadlocks (https://github.com/NVIDIA/TensorRT-LLM/issues/21826); the guard completes."""
    args = [DATA / "repro18.py", "--model", MODEL] + (["--guard"] if guard else [])
    repro = _json_lines(_run(args, tmp_path, f"repro18_{'guard' if guard else 'stock'}"), "repro")[
        -1
    ]["repro"]
    if guard:
        assert repro["errors"] == 0 and repro["completed"] == 12, repro
    else:
        # The reproducer is only meaningful while stock still deadlocks; if this fails, the upstream fix has landed.
        assert repro["errors"] > 0 and repro["completed"] < 12, repro


SMOKES = {"kv12": "kv12_chunked.yaml", "spec": "spec_adaptive.yaml"}


def _smoke(feature, config, tmp_path):
    """One greedy run; stock runs use the same engine config as the feature they are compared with."""
    out = _out_dir(tmp_path) / f"smoke_{feature}_{config.removesuffix('.yaml')}.json"
    if not out.exists():
        _run([DATA / "smoke.py", feature, config, out], tmp_path, out.stem)
    return json.loads(out.read_text())


def _agreement(a, b):
    same = sum(x == y for ta, tb in zip(a, b) for x, y in zip(ta, tb))
    return same / max(1, sum(len(t) for t in a))


@ENGINE
@pytest.mark.parametrize("feature", ["kv12", "spec"])
def test_smoke_vs_stock(feature, tmp_path):
    result = _smoke(feature, SMOKES[feature], tmp_path)
    assert result["assert_ready_hits"] == "ok", result["assert_ready_hits"]
    assert all(len(t) == 64 for t in result["tokens"])
    stock = _smoke("stock", SMOKES[feature], tmp_path)
    # Greedy decoding through different (exact-in-bf16 but differently rounded) kernels may diverge after a
    # near-tie; the first tokens must agree.
    assert all(t[:4] == s[:4] for t, s in zip(result["tokens"], stock["tokens"])), (
        result["texts"],
        stock["texts"],
    )
    print(
        json.dumps(
            {
                "feature": feature,
                "token_agreement_vs_stock": _agreement(result["tokens"], stock["tokens"]),
            }
        )
    )


def _compare_cli(a, b):
    ra, rb = json.loads(Path(a).read_text()), json.loads(Path(b).read_text())
    per = [
        next((i for i, (x, y) in enumerate(zip(ta, tb)) if x != y), len(ta))
        for ta, tb in zip(ra["tokens"], rb["tokens"])
    ]
    print(
        json.dumps(
            {
                "a": ra["feature"],
                "b": rb["feature"],
                "agreement": _agreement(ra["tokens"], rb["tokens"]),
                "first_divergence": per,
            }
        )
    )


if __name__ == "__main__":
    if len(sys.argv) == 4 and sys.argv[1] == "compare":
        _compare_cli(sys.argv[2], sys.argv[3])
    else:
        raise SystemExit("usage: python test_attn.py compare A.json B.json   (or run with pytest)")
