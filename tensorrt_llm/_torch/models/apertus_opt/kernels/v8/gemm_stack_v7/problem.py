"""Apertus layer-0 bf16 Linear, Y[M,N] = X[M,K] @ W[N,K].T.

All arithmetic inputs and outputs are bf16; accumulation is fp32. The reference
disables TF32. Accept one bf16 rounding error (2**-8 relative), plus an fp32
reduction-order allowance of 8*eps32*sum(abs(x*w)). The latter is computed from
the same inputs, covers cancellation near zero, and is shared by every kernel.
No tolerance is adjusted for a particular candidate or a split-K strategy.

Each M is a separate load: projections are weighted by the supplied profile's
microseconds. M=1 is an equally scored guard load.
Weights are real checkpoint tensors; only unavailable checkpoints use N(0,.02).
"""

import functools
import json
import os
from pathlib import Path

import torch

BASELINE = "v6.py"
INCUMBENT = "v6.py"  # full GO: 20261029-204257-codex-gemm-6d67
MODEL = Path(os.environ.get("APERTUS_MODEL", "/home/max-pc/models/swiss-ai/Apertus-v1.5-8B"))
PROJECTIONS = {"qkv": (6144, 4096), "o": (4096, 4096),
               "up": (21504, 4096), "down": (4096, 21504)}
PROFILE_US = {1: (31.6, 23.3, 105.1, 110.5), 16: (33.5, 26., 109.5, 137.5),
              32: (35.5, 25.1, 110., 114.4), 64: (36.7, 26.2, 111.5, 117.5),
              128: (56.2, 30.8, 120.7, 150.6), 256: (86., 55., 210.8, 267.)}
SHAPES = [{"name": f"{op} m{m}", "load": f"m{m}", "weight": PROFILE_US[m][i],
           "m": m, "n": n, "k": k, "op": op}
          for m in PROFILE_US for i, (op, (n, k)) in enumerate(PROJECTIONS.items())]
# Task2 adds intermediate M and every small decode batch; profile weights for
# unprofiled M are linearly interpolated, used only for decision aggregation.
for _m in (2,3,4,5,6,7,8,96,192):
    _lo=max(v for v in PROFILE_US if v<_m)
    _hi=min(v for v in PROFILE_US if v>_m)
    _a=(_m-_lo)/(_hi-_lo)
    PROFILE_US[_m]=tuple(a+(b-a)*_a for a,b in zip(PROFILE_US[_lo],PROFILE_US[_hi]))
    SHAPES.extend({"name":f"{op} m{_m}","load":f"m{_m}","weight":PROFILE_US[_m][i],
                   "m":_m,"n":n,"k":k,"op":op}
                  for i,(op,(n,k)) in enumerate(PROJECTIONS.items()))
# Task6 compares every physical decode graph bucket, including sweep's routes.
# Unprofiled weights are interpolated only for aggregate reporting.
for _m in range(24, 129, 8):
    if _m in PROFILE_US:
        continue
    _lo=max(v for v in PROFILE_US if v<_m)
    _hi=min(v for v in PROFILE_US if v>_m)
    _a=(_m-_lo)/(_hi-_lo)
    PROFILE_US[_m]=tuple(a+(b-a)*_a for a,b in zip(PROFILE_US[_lo],PROFILE_US[_hi]))
    SHAPES.extend({"name":f"{op} m{_m}","load":f"m{_m}","weight":PROFILE_US[_m][i],
                   "m":_m,"n":n,"k":k,"op":op}
                  for i,(op,(n,k)) in enumerate(PROJECTIONS.items()))
TESTS = [{"name": f"{kind} m{m} n{n} k{k}", "m": m, "n": n, "k": k, "kind": kind}
         for kind, m, n, k in [("random", 3, 257, 129), ("random", 17, 128, 256),
                               ("random", 33, 264, 512), ("zero", 16, 256, 128),
                               ("cancel", 16, 128, 4096), ("scale", 32, 256, 512)]]
# Exercise optimized dispatch entries with fresh random weights, not only the
# checkpoint inputs. Small tail tests alone would exercise only their fallback.
TESTS += [{"name": f"random {op} m{m}", "m": m, "n": n, "k": k}
          for m in (16, 32, 64, 128, 256) for op, (n, k) in PROJECTIONS.items()]
TESTS += [{"name": f"{kind} {op} m16", "m": 16, "n": n, "k": k, "kind": kind}
          for kind in ("zero", "cancel", "scale") for op, (n, k) in PROJECTIONS.items()]

# Final task-2 decisions exercise every new dispatch key with independent random
# weights, plus full-size zero/cancellation/scaling at both ends of small M.
TESTS += [{"name":f"task2 random {op} m{m}","m":m,"n":n,"k":k}
          for m in (*range(1,9),96,192) for op,(n,k) in PROJECTIONS.items()]
TESTS += [{"name":f"task2 {kind} {op} m{m}","m":m,"n":n,"k":k,"kind":kind}
          for kind in ("zero","cancel","scale") for m in (1,8)
          for op,(n,k) in PROJECTIONS.items()]
TESTS += [{"name":f"task6 {kind} {op} m{m}","m":m,"n":n,"k":k,"kind":kind}
          for kind in ("random", "zero", "cancel", "scale")
          for m,op,n,k in ((24,"up",21504,4096),(32,"up",21504,4096),
              (48,"qkv",6144,4096),(48,"o",4096,4096),
              (72,"qkv",6144,4096),(72,"o",4096,4096),(72,"down",4096,21504),
              (80,"o",4096,4096),(112,"qkv",6144,4096),(112,"down",4096,21504))]

# V5 prefix-tail algorithm experiment: preserve all original 100 scored shapes
# and 142 tests. This additional load is reported separately; its weight uses
# the nearby M256 profile only for aggregation, never as a latency measurement.
SHAPES += [{"name": "qkv prefix255", "load": "prefix255", "weight": PROFILE_US[256][0],
            "m": 255, "n": 6144, "k": 4096, "op": "qkv"}]
TESTS += [{"name": f"prefix255 {kind} qkv", "m": 255, "n": 6144, "k": 4096, "kind": kind}
          for kind in ("random", "zero", "cancel", "scale")]


def _single_call_cold_replays():
    """Compatibility shim until the worker supports a problem timing policy.

    The stock worker repeats sub-20us ops on identical weights in one graph.
    A 32/48MiB weight fits L2, so this invalidates cold-DRAM GEMM measurements.
    Scope the override to this problem's _time_shape; always restore it, including
    on exceptions. Other jobs/problems keep their original timer policy.
    """
    import kbench.runner as runner
    if getattr(runner._time_shape, "_gemm_cold_policy", False):
        return
    original = runner._time_shape

    @functools.wraps(original)
    def time_shape(P, *args, **kwargs):
        previous = runner.MIN_REPLAY_US
        if getattr(P, "COLD_SINGLE_CALL", False):
            runner.MIN_REPLAY_US = 0.
        try:
            return original(P, *args, **kwargs)
        finally:
            runner.MIN_REPLAY_US = previous
    time_shape._gemm_cold_policy = True
    runner._time_shape = time_shape


COLD_SINGLE_CALL = True
MIN_REPLAY_US = 0.  # native worker policy when gemm_decode_cold_timer.patch is applied


def setup():
    _single_call_cold_replays()
    weights = {}
    try:
        from safetensors import safe_open
        idx = json.loads((MODEL / "model.safetensors.index.json").read_text())["weight_map"]
        prefix = "model.language_model.layers.0."

        def read(suffix):
            key = prefix + suffix + ".weight"
            with safe_open(MODEL / idx[key], framework="pt", device="cpu") as f:
                return f.get_tensor(key).contiguous()
        weights = {"qkv": torch.cat([read(f"self_attn.{p}_proj") for p in ("q", "k", "v")]),
                   "o": read("self_attn.o_proj"), "up": read("mlp.up_proj"),
                   "down": read("mlp.down_proj")}
        print("[gemm_decode] checkpoint layer 0 loaded; single-call cold replays")
    except (OSError, KeyError, ImportError) as e:
        print(f"[gemm_decode] checkpoint unavailable: {e}; random std=.02")
    return {"weights": weights, "problem_dir": str(Path(__file__).parent)}


def make_inputs(shape, seed, state):
    m, n, k = (shape[s] for s in ("m", "n", "k"))
    g = torch.Generator(device="cuda").manual_seed(seed)
    x = torch.randn(m, k, device="cuda", generator=g).to(torch.bfloat16)
    if shape.get("op") in state["weights"]:
        w = state["weights"][shape["op"]].to("cuda")
    else:
        w = (torch.randn(n, k, device="cuda", generator=g) * .02).to(torch.bfloat16)
    kind = shape.get("kind")
    if kind == "zero":
        x.zero_()
    elif kind == "cancel":
        x[:, 1::2] = x[:, ::2]
        w[:, 1::2] = -w[:, ::2]
    elif kind == "scale":
        x[0::2] *= 32
        x[1::2] *= 1 / 32
    return {"x": x, "w": w}


def reference(inputs, state):
    x, w = inputs["x"].float(), inputs["w"].float()
    previous = torch.backends.cuda.matmul.allow_tf32
    try:
        torch.backends.cuda.matmul.allow_tf32 = False
        return (x @ w.T, x.abs() @ w.abs().T)
    finally:
        torch.backends.cuda.matmul.allow_tf32 = previous


def check(out, ref, inputs, state):
    value, abs_sum = ref
    if out.shape != value.shape or out.dtype != torch.bfloat16:
        return False, f"expected {tuple(value.shape)} bf16; got {tuple(out.shape)} {out.dtype}"
    tolerance = value.abs() / 256 + (8 * torch.finfo(torch.float32).eps) * abs_sum
    err = (out.float() - value).abs()
    bad = ~torch.isfinite(out) | (err > tolerance)
    n_bad = int(bad.sum())
    if n_bad:
        i = int(bad.flatten().nonzero()[0])
        return False, (f"{n_bad}/{out.numel()} outside bf16 rounding + fp32 allowance; "
                       f"first {i}: err={err.flatten()[i].item():.6g}, "
                       f"tol={tolerance.flatten()[i].item():.6g}")
    return True, "bf16 rounding + fp32 reduction allowance"


def cost(shape):
    m, n, k = (shape[s] for s in ("m", "n", "k"))
    return {"bytes": 2 * (n * k + m * k + m * n), "flops": 2 * m * n * k}

# Task7 adds prefill and full-sized random/zero/cancel/scale tests for every
# accepted DSK/WS route. Original decode cases and check/reference unchanged.
SHAPES += [{'name': 'qkv m1024', 'load': 'm1024', 'weight': 277.2, 'm': 1024, 'n': 6144, 'k': 4096, 'op': 'qkv'}, {'name': 'o m1024', 'load': 'm1024', 'weight': 223.9, 'm': 1024, 'n': 4096, 'k': 4096, 'op': 'o'}, {'name': 'up m1024', 'load': 'm1024', 'weight': 829.6, 'm': 1024, 'n': 21504, 'k': 4096, 'op': 'up'}, {'name': 'down m1024', 'load': 'm1024', 'weight': 905.6, 'm': 1024, 'n': 4096, 'k': 21504, 'op': 'down'}, {'name': 'qkv m2048', 'load': 'm2048', 'weight': 550.8, 'm': 2048, 'n': 6144, 'k': 4096, 'op': 'qkv'}, {'name': 'o m2048', 'load': 'm2048', 'weight': 374.5, 'm': 2048, 'n': 4096, 'k': 4096, 'op': 'o'}, {'name': 'up m2048', 'load': 'm2048', 'weight': 1652.0, 'm': 2048, 'n': 21504, 'k': 4096, 'op': 'up'}, {'name': 'down m2048', 'load': 'm2048', 'weight': 1743.0, 'm': 2048, 'n': 4096, 'k': 21504, 'op': 'down'}, {'name': 'qkv m4096', 'load': 'm4096', 'weight': 1005.0, 'm': 4096, 'n': 6144, 'k': 4096, 'op': 'qkv'}, {'name': 'o m4096', 'load': 'm4096', 'weight': 727.2, 'm': 4096, 'n': 4096, 'k': 4096, 'op': 'o'}, {'name': 'up m4096', 'load': 'm4096', 'weight': 3260.0, 'm': 4096, 'n': 21504, 'k': 4096, 'op': 'up'}, {'name': 'down m4096', 'load': 'm4096', 'weight': 3515.0, 'm': 4096, 'n': 4096, 'k': 21504, 'op': 'down'}, {'name': 'qkv m8192', 'load': 'm8192', 'weight': 1959.0, 'm': 8192, 'n': 6144, 'k': 4096, 'op': 'qkv'}, {'name': 'o m8192', 'load': 'm8192', 'weight': 1316.0, 'm': 8192, 'n': 4096, 'k': 4096, 'op': 'o'}, {'name': 'up m8192', 'load': 'm8192', 'weight': 6534.0, 'm': 8192, 'n': 21504, 'k': 4096, 'op': 'up'}, {'name': 'down m8192', 'load': 'm8192', 'weight': 6650.0, 'm': 8192, 'n': 4096, 'k': 21504, 'op': 'down'}]
TESTS += [{'name': 'random m3 n257 k129', 'kind': 'random', 'm': 3, 'n': 257, 'k': 129}, {'name': 'zero m1024 n256 k128', 'kind': 'zero', 'm': 1024, 'n': 256, 'k': 128}, {'name': 'cancel m1024 n128 k4096', 'kind': 'cancel', 'm': 1024, 'n': 128, 'k': 4096}, {'name': 'scale m1024 n256 k512', 'kind': 'scale', 'm': 1024, 'n': 256, 'k': 512}, {'name': 'random qkv m1024', 'm': 1024, 'n': 6144, 'k': 4096}, {'name': 'random o m1024', 'm': 1024, 'n': 4096, 'k': 4096}, {'name': 'random up m1024', 'm': 1024, 'n': 21504, 'k': 4096}, {'name': 'random down m1024', 'm': 1024, 'n': 4096, 'k': 21504}]
TESTS += [{'name': 'v6 random m24 n4096 k4096', 'm': 24, 'n': 4096, 'k': 4096, 'kind': 'random'}, {'name': 'v6 zero m24 n4096 k4096', 'm': 24, 'n': 4096, 'k': 4096, 'kind': 'zero'}, {'name': 'v6 cancel m24 n4096 k4096', 'm': 24, 'n': 4096, 'k': 4096, 'kind': 'cancel'}, {'name': 'v6 scale m24 n4096 k4096', 'm': 24, 'n': 4096, 'k': 4096, 'kind': 'scale'}, {'name': 'v6 random m24 n4096 k21504', 'm': 24, 'n': 4096, 'k': 21504, 'kind': 'random'}, {'name': 'v6 zero m24 n4096 k21504', 'm': 24, 'n': 4096, 'k': 21504, 'kind': 'zero'}, {'name': 'v6 cancel m24 n4096 k21504', 'm': 24, 'n': 4096, 'k': 21504, 'kind': 'cancel'}, {'name': 'v6 scale m24 n4096 k21504', 'm': 24, 'n': 4096, 'k': 21504, 'kind': 'scale'}, {'name': 'v6 random m24 n6144 k4096', 'm': 24, 'n': 6144, 'k': 4096, 'kind': 'random'}, {'name': 'v6 zero m24 n6144 k4096', 'm': 24, 'n': 6144, 'k': 4096, 'kind': 'zero'}, {'name': 'v6 cancel m24 n6144 k4096', 'm': 24, 'n': 6144, 'k': 4096, 'kind': 'cancel'}, {'name': 'v6 scale m24 n6144 k4096', 'm': 24, 'n': 6144, 'k': 4096, 'kind': 'scale'}, {'name': 'v6 random m32 n4096 k21504', 'm': 32, 'n': 4096, 'k': 21504, 'kind': 'random'}, {'name': 'v6 zero m32 n4096 k21504', 'm': 32, 'n': 4096, 'k': 21504, 'kind': 'zero'}, {'name': 'v6 cancel m32 n4096 k21504', 'm': 32, 'n': 4096, 'k': 21504, 'kind': 'cancel'}, {'name': 'v6 scale m32 n4096 k21504', 'm': 32, 'n': 4096, 'k': 21504, 'kind': 'scale'}, {'name': 'v6 random m32 n6144 k4096', 'm': 32, 'n': 6144, 'k': 4096, 'kind': 'random'}, {'name': 'v6 zero m32 n6144 k4096', 'm': 32, 'n': 6144, 'k': 4096, 'kind': 'zero'}, {'name': 'v6 cancel m32 n6144 k4096', 'm': 32, 'n': 6144, 'k': 4096, 'kind': 'cancel'}, {'name': 'v6 scale m32 n6144 k4096', 'm': 32, 'n': 6144, 'k': 4096, 'kind': 'scale'}, {'name': 'v6 random m40 n4096 k4096', 'm': 40, 'n': 4096, 'k': 4096, 'kind': 'random'}, {'name': 'v6 zero m40 n4096 k4096', 'm': 40, 'n': 4096, 'k': 4096, 'kind': 'zero'}, {'name': 'v6 cancel m40 n4096 k4096', 'm': 40, 'n': 4096, 'k': 4096, 'kind': 'cancel'}, {'name': 'v6 scale m40 n4096 k4096', 'm': 40, 'n': 4096, 'k': 4096, 'kind': 'scale'}, {'name': 'v6 random m40 n4096 k21504', 'm': 40, 'n': 4096, 'k': 21504, 'kind': 'random'}, {'name': 'v6 zero m40 n4096 k21504', 'm': 40, 'n': 4096, 'k': 21504, 'kind': 'zero'}, {'name': 'v6 cancel m40 n4096 k21504', 'm': 40, 'n': 4096, 'k': 21504, 'kind': 'cancel'}, {'name': 'v6 scale m40 n4096 k21504', 'm': 40, 'n': 4096, 'k': 21504, 'kind': 'scale'}, {'name': 'v6 random m40 n6144 k4096', 'm': 40, 'n': 6144, 'k': 4096, 'kind': 'random'}, {'name': 'v6 zero m40 n6144 k4096', 'm': 40, 'n': 6144, 'k': 4096, 'kind': 'zero'}, {'name': 'v6 cancel m40 n6144 k4096', 'm': 40, 'n': 6144, 'k': 4096, 'kind': 'cancel'}, {'name': 'v6 scale m40 n6144 k4096', 'm': 40, 'n': 6144, 'k': 4096, 'kind': 'scale'}, {'name': 'v6 random m40 n21504 k4096', 'm': 40, 'n': 21504, 'k': 4096, 'kind': 'random'}, {'name': 'v6 zero m40 n21504 k4096', 'm': 40, 'n': 21504, 'k': 4096, 'kind': 'zero'}, {'name': 'v6 cancel m40 n21504 k4096', 'm': 40, 'n': 21504, 'k': 4096, 'kind': 'cancel'}, {'name': 'v6 scale m40 n21504 k4096', 'm': 40, 'n': 21504, 'k': 4096, 'kind': 'scale'}, {'name': 'v6 random m48 n4096 k21504', 'm': 48, 'n': 4096, 'k': 21504, 'kind': 'random'}, {'name': 'v6 zero m48 n4096 k21504', 'm': 48, 'n': 4096, 'k': 21504, 'kind': 'zero'}, {'name': 'v6 cancel m48 n4096 k21504', 'm': 48, 'n': 4096, 'k': 21504, 'kind': 'cancel'}, {'name': 'v6 scale m48 n4096 k21504', 'm': 48, 'n': 4096, 'k': 21504, 'kind': 'scale'}, {'name': 'v6 random m48 n21504 k4096', 'm': 48, 'n': 21504, 'k': 4096, 'kind': 'random'}, {'name': 'v6 zero m48 n21504 k4096', 'm': 48, 'n': 21504, 'k': 4096, 'kind': 'zero'}, {'name': 'v6 cancel m48 n21504 k4096', 'm': 48, 'n': 21504, 'k': 4096, 'kind': 'cancel'}, {'name': 'v6 scale m48 n21504 k4096', 'm': 48, 'n': 21504, 'k': 4096, 'kind': 'scale'}, {'name': 'v6 random m56 n4096 k4096', 'm': 56, 'n': 4096, 'k': 4096, 'kind': 'random'}, {'name': 'v6 zero m56 n4096 k4096', 'm': 56, 'n': 4096, 'k': 4096, 'kind': 'zero'}, {'name': 'v6 cancel m56 n4096 k4096', 'm': 56, 'n': 4096, 'k': 4096, 'kind': 'cancel'}, {'name': 'v6 scale m56 n4096 k4096', 'm': 56, 'n': 4096, 'k': 4096, 'kind': 'scale'}, {'name': 'v6 random m56 n4096 k21504', 'm': 56, 'n': 4096, 'k': 21504, 'kind': 'random'}, {'name': 'v6 zero m56 n4096 k21504', 'm': 56, 'n': 4096, 'k': 21504, 'kind': 'zero'}, {'name': 'v6 cancel m56 n4096 k21504', 'm': 56, 'n': 4096, 'k': 21504, 'kind': 'cancel'}, {'name': 'v6 scale m56 n4096 k21504', 'm': 56, 'n': 4096, 'k': 21504, 'kind': 'scale'}, {'name': 'v6 random m56 n6144 k4096', 'm': 56, 'n': 6144, 'k': 4096, 'kind': 'random'}, {'name': 'v6 zero m56 n6144 k4096', 'm': 56, 'n': 6144, 'k': 4096, 'kind': 'zero'}, {'name': 'v6 cancel m56 n6144 k4096', 'm': 56, 'n': 6144, 'k': 4096, 'kind': 'cancel'}, {'name': 'v6 scale m56 n6144 k4096', 'm': 56, 'n': 6144, 'k': 4096, 'kind': 'scale'}, {'name': 'v6 random m64 n6144 k4096', 'm': 64, 'n': 6144, 'k': 4096, 'kind': 'random'}, {'name': 'v6 zero m64 n6144 k4096', 'm': 64, 'n': 6144, 'k': 4096, 'kind': 'zero'}, {'name': 'v6 cancel m64 n6144 k4096', 'm': 64, 'n': 6144, 'k': 4096, 'kind': 'cancel'}, {'name': 'v6 scale m64 n6144 k4096', 'm': 64, 'n': 6144, 'k': 4096, 'kind': 'scale'}, {'name': 'v6 random m72 n4096 k21504', 'm': 72, 'n': 4096, 'k': 21504, 'kind': 'random'}, {'name': 'v6 zero m72 n4096 k21504', 'm': 72, 'n': 4096, 'k': 21504, 'kind': 'zero'}, {'name': 'v6 cancel m72 n4096 k21504', 'm': 72, 'n': 4096, 'k': 21504, 'kind': 'cancel'}, {'name': 'v6 scale m72 n4096 k21504', 'm': 72, 'n': 4096, 'k': 21504, 'kind': 'scale'}, {'name': 'v6 random m72 n6144 k4096', 'm': 72, 'n': 6144, 'k': 4096, 'kind': 'random'}, {'name': 'v6 zero m72 n6144 k4096', 'm': 72, 'n': 6144, 'k': 4096, 'kind': 'zero'}, {'name': 'v6 cancel m72 n6144 k4096', 'm': 72, 'n': 6144, 'k': 4096, 'kind': 'cancel'}, {'name': 'v6 scale m72 n6144 k4096', 'm': 72, 'n': 6144, 'k': 4096, 'kind': 'scale'}, {'name': 'v6 random m72 n21504 k4096', 'm': 72, 'n': 21504, 'k': 4096, 'kind': 'random'}, {'name': 'v6 zero m72 n21504 k4096', 'm': 72, 'n': 21504, 'k': 4096, 'kind': 'zero'}, {'name': 'v6 cancel m72 n21504 k4096', 'm': 72, 'n': 21504, 'k': 4096, 'kind': 'cancel'}, {'name': 'v6 scale m72 n21504 k4096', 'm': 72, 'n': 21504, 'k': 4096, 'kind': 'scale'}, {'name': 'v6 random m80 n4096 k21504', 'm': 80, 'n': 4096, 'k': 21504, 'kind': 'random'}, {'name': 'v6 zero m80 n4096 k21504', 'm': 80, 'n': 4096, 'k': 21504, 'kind': 'zero'}, {'name': 'v6 cancel m80 n4096 k21504', 'm': 80, 'n': 4096, 'k': 21504, 'kind': 'cancel'}, {'name': 'v6 scale m80 n4096 k21504', 'm': 80, 'n': 4096, 'k': 21504, 'kind': 'scale'}, {'name': 'v6 random m80 n6144 k4096', 'm': 80, 'n': 6144, 'k': 4096, 'kind': 'random'}, {'name': 'v6 zero m80 n6144 k4096', 'm': 80, 'n': 6144, 'k': 4096, 'kind': 'zero'}, {'name': 'v6 cancel m80 n6144 k4096', 'm': 80, 'n': 6144, 'k': 4096, 'kind': 'cancel'}, {'name': 'v6 scale m80 n6144 k4096', 'm': 80, 'n': 6144, 'k': 4096, 'kind': 'scale'}, {'name': 'v6 random m80 n21504 k4096', 'm': 80, 'n': 21504, 'k': 4096, 'kind': 'random'}, {'name': 'v6 zero m80 n21504 k4096', 'm': 80, 'n': 21504, 'k': 4096, 'kind': 'zero'}, {'name': 'v6 cancel m80 n21504 k4096', 'm': 80, 'n': 21504, 'k': 4096, 'kind': 'cancel'}, {'name': 'v6 scale m80 n21504 k4096', 'm': 80, 'n': 21504, 'k': 4096, 'kind': 'scale'}, {'name': 'v6 random m88 n4096 k4096', 'm': 88, 'n': 4096, 'k': 4096, 'kind': 'random'}, {'name': 'v6 zero m88 n4096 k4096', 'm': 88, 'n': 4096, 'k': 4096, 'kind': 'zero'}, {'name': 'v6 cancel m88 n4096 k4096', 'm': 88, 'n': 4096, 'k': 4096, 'kind': 'cancel'}, {'name': 'v6 scale m88 n4096 k4096', 'm': 88, 'n': 4096, 'k': 4096, 'kind': 'scale'}, {'name': 'v6 random m88 n4096 k21504', 'm': 88, 'n': 4096, 'k': 21504, 'kind': 'random'}, {'name': 'v6 zero m88 n4096 k21504', 'm': 88, 'n': 4096, 'k': 21504, 'kind': 'zero'}, {'name': 'v6 cancel m88 n4096 k21504', 'm': 88, 'n': 4096, 'k': 21504, 'kind': 'cancel'}, {'name': 'v6 scale m88 n4096 k21504', 'm': 88, 'n': 4096, 'k': 21504, 'kind': 'scale'}, {'name': 'v6 random m88 n6144 k4096', 'm': 88, 'n': 6144, 'k': 4096, 'kind': 'random'}, {'name': 'v6 zero m88 n6144 k4096', 'm': 88, 'n': 6144, 'k': 4096, 'kind': 'zero'}, {'name': 'v6 cancel m88 n6144 k4096', 'm': 88, 'n': 6144, 'k': 4096, 'kind': 'cancel'}, {'name': 'v6 scale m88 n6144 k4096', 'm': 88, 'n': 6144, 'k': 4096, 'kind': 'scale'}, {'name': 'v6 random m88 n21504 k4096', 'm': 88, 'n': 21504, 'k': 4096, 'kind': 'random'}, {'name': 'v6 zero m88 n21504 k4096', 'm': 88, 'n': 21504, 'k': 4096, 'kind': 'zero'}, {'name': 'v6 cancel m88 n21504 k4096', 'm': 88, 'n': 21504, 'k': 4096, 'kind': 'cancel'}, {'name': 'v6 scale m88 n21504 k4096', 'm': 88, 'n': 21504, 'k': 4096, 'kind': 'scale'}, {'name': 'v6 random m96 n4096 k4096', 'm': 96, 'n': 4096, 'k': 4096, 'kind': 'random'}, {'name': 'v6 zero m96 n4096 k4096', 'm': 96, 'n': 4096, 'k': 4096, 'kind': 'zero'}, {'name': 'v6 cancel m96 n4096 k4096', 'm': 96, 'n': 4096, 'k': 4096, 'kind': 'cancel'}, {'name': 'v6 scale m96 n4096 k4096', 'm': 96, 'n': 4096, 'k': 4096, 'kind': 'scale'}, {'name': 'v6 random m96 n4096 k21504', 'm': 96, 'n': 4096, 'k': 21504, 'kind': 'random'}, {'name': 'v6 zero m96 n4096 k21504', 'm': 96, 'n': 4096, 'k': 21504, 'kind': 'zero'}, {'name': 'v6 cancel m96 n4096 k21504', 'm': 96, 'n': 4096, 'k': 21504, 'kind': 'cancel'}, {'name': 'v6 scale m96 n4096 k21504', 'm': 96, 'n': 4096, 'k': 21504, 'kind': 'scale'}, {'name': 'v6 random m96 n6144 k4096', 'm': 96, 'n': 6144, 'k': 4096, 'kind': 'random'}, {'name': 'v6 zero m96 n6144 k4096', 'm': 96, 'n': 6144, 'k': 4096, 'kind': 'zero'}, {'name': 'v6 cancel m96 n6144 k4096', 'm': 96, 'n': 6144, 'k': 4096, 'kind': 'cancel'}, {'name': 'v6 scale m96 n6144 k4096', 'm': 96, 'n': 6144, 'k': 4096, 'kind': 'scale'}, {'name': 'v6 random m96 n21504 k4096', 'm': 96, 'n': 21504, 'k': 4096, 'kind': 'random'}, {'name': 'v6 zero m96 n21504 k4096', 'm': 96, 'n': 21504, 'k': 4096, 'kind': 'zero'}, {'name': 'v6 cancel m96 n21504 k4096', 'm': 96, 'n': 21504, 'k': 4096, 'kind': 'cancel'}, {'name': 'v6 scale m96 n21504 k4096', 'm': 96, 'n': 21504, 'k': 4096, 'kind': 'scale'}, {'name': 'v6 random m104 n4096 k21504', 'm': 104, 'n': 4096, 'k': 21504, 'kind': 'random'}, {'name': 'v6 zero m104 n4096 k21504', 'm': 104, 'n': 4096, 'k': 21504, 'kind': 'zero'}, {'name': 'v6 cancel m104 n4096 k21504', 'm': 104, 'n': 4096, 'k': 21504, 'kind': 'cancel'}, {'name': 'v6 scale m104 n4096 k21504', 'm': 104, 'n': 4096, 'k': 21504, 'kind': 'scale'}, {'name': 'v6 random m104 n6144 k4096', 'm': 104, 'n': 6144, 'k': 4096, 'kind': 'random'}, {'name': 'v6 zero m104 n6144 k4096', 'm': 104, 'n': 6144, 'k': 4096, 'kind': 'zero'}, {'name': 'v6 cancel m104 n6144 k4096', 'm': 104, 'n': 6144, 'k': 4096, 'kind': 'cancel'}, {'name': 'v6 scale m104 n6144 k4096', 'm': 104, 'n': 6144, 'k': 4096, 'kind': 'scale'}, {'name': 'v6 random m104 n21504 k4096', 'm': 104, 'n': 21504, 'k': 4096, 'kind': 'random'}, {'name': 'v6 zero m104 n21504 k4096', 'm': 104, 'n': 21504, 'k': 4096, 'kind': 'zero'}, {'name': 'v6 cancel m104 n21504 k4096', 'm': 104, 'n': 21504, 'k': 4096, 'kind': 'cancel'}, {'name': 'v6 scale m104 n21504 k4096', 'm': 104, 'n': 21504, 'k': 4096, 'kind': 'scale'}, {'name': 'v6 random m112 n21504 k4096', 'm': 112, 'n': 21504, 'k': 4096, 'kind': 'random'}, {'name': 'v6 zero m112 n21504 k4096', 'm': 112, 'n': 21504, 'k': 4096, 'kind': 'zero'}, {'name': 'v6 cancel m112 n21504 k4096', 'm': 112, 'n': 21504, 'k': 4096, 'kind': 'cancel'}, {'name': 'v6 scale m112 n21504 k4096', 'm': 112, 'n': 21504, 'k': 4096, 'kind': 'scale'}, {'name': 'v6 random m120 n4096 k21504', 'm': 120, 'n': 4096, 'k': 21504, 'kind': 'random'}, {'name': 'v6 zero m120 n4096 k21504', 'm': 120, 'n': 4096, 'k': 21504, 'kind': 'zero'}, {'name': 'v6 cancel m120 n4096 k21504', 'm': 120, 'n': 4096, 'k': 21504, 'kind': 'cancel'}, {'name': 'v6 scale m120 n4096 k21504', 'm': 120, 'n': 4096, 'k': 21504, 'kind': 'scale'}, {'name': 'v6 random m120 n6144 k4096', 'm': 120, 'n': 6144, 'k': 4096, 'kind': 'random'}, {'name': 'v6 zero m120 n6144 k4096', 'm': 120, 'n': 6144, 'k': 4096, 'kind': 'zero'}, {'name': 'v6 cancel m120 n6144 k4096', 'm': 120, 'n': 6144, 'k': 4096, 'kind': 'cancel'}, {'name': 'v6 scale m120 n6144 k4096', 'm': 120, 'n': 6144, 'k': 4096, 'kind': 'scale'}, {'name': 'v6 random m128 n4096 k21504', 'm': 128, 'n': 4096, 'k': 21504, 'kind': 'random'}, {'name': 'v6 zero m128 n4096 k21504', 'm': 128, 'n': 4096, 'k': 21504, 'kind': 'zero'}, {'name': 'v6 cancel m128 n4096 k21504', 'm': 128, 'n': 4096, 'k': 21504, 'kind': 'cancel'}, {'name': 'v6 scale m128 n4096 k21504', 'm': 128, 'n': 4096, 'k': 21504, 'kind': 'scale'}, {'name': 'v6 random m128 n6144 k4096', 'm': 128, 'n': 6144, 'k': 4096, 'kind': 'random'}, {'name': 'v6 zero m128 n6144 k4096', 'm': 128, 'n': 6144, 'k': 4096, 'kind': 'zero'}, {'name': 'v6 cancel m128 n6144 k4096', 'm': 128, 'n': 6144, 'k': 4096, 'kind': 'cancel'}, {'name': 'v6 scale m128 n6144 k4096', 'm': 128, 'n': 6144, 'k': 4096, 'kind': 'scale'}, {'name': 'v6 random m1024 n4096 k4096', 'm': 1024, 'n': 4096, 'k': 4096, 'kind': 'random'}, {'name': 'v6 zero m1024 n4096 k4096', 'm': 1024, 'n': 4096, 'k': 4096, 'kind': 'zero'}, {'name': 'v6 cancel m1024 n4096 k4096', 'm': 1024, 'n': 4096, 'k': 4096, 'kind': 'cancel'}, {'name': 'v6 scale m1024 n4096 k4096', 'm': 1024, 'n': 4096, 'k': 4096, 'kind': 'scale'}, {'name': 'v6 random m1024 n4096 k21504', 'm': 1024, 'n': 4096, 'k': 21504, 'kind': 'random'}, {'name': 'v6 zero m1024 n4096 k21504', 'm': 1024, 'n': 4096, 'k': 21504, 'kind': 'zero'}, {'name': 'v6 cancel m1024 n4096 k21504', 'm': 1024, 'n': 4096, 'k': 21504, 'kind': 'cancel'}, {'name': 'v6 scale m1024 n4096 k21504', 'm': 1024, 'n': 4096, 'k': 21504, 'kind': 'scale'}, {'name': 'v6 random m1024 n6144 k4096', 'm': 1024, 'n': 6144, 'k': 4096, 'kind': 'random'}, {'name': 'v6 zero m1024 n6144 k4096', 'm': 1024, 'n': 6144, 'k': 4096, 'kind': 'zero'}, {'name': 'v6 cancel m1024 n6144 k4096', 'm': 1024, 'n': 6144, 'k': 4096, 'kind': 'cancel'}, {'name': 'v6 scale m1024 n6144 k4096', 'm': 1024, 'n': 6144, 'k': 4096, 'kind': 'scale'}, {'name': 'v6 random m2048 n4096 k4096', 'm': 2048, 'n': 4096, 'k': 4096, 'kind': 'random'}, {'name': 'v6 zero m2048 n4096 k4096', 'm': 2048, 'n': 4096, 'k': 4096, 'kind': 'zero'}, {'name': 'v6 cancel m2048 n4096 k4096', 'm': 2048, 'n': 4096, 'k': 4096, 'kind': 'cancel'}, {'name': 'v6 scale m2048 n4096 k4096', 'm': 2048, 'n': 4096, 'k': 4096, 'kind': 'scale'}, {'name': 'v6 random m2048 n4096 k21504', 'm': 2048, 'n': 4096, 'k': 21504, 'kind': 'random'}, {'name': 'v6 zero m2048 n4096 k21504', 'm': 2048, 'n': 4096, 'k': 21504, 'kind': 'zero'}, {'name': 'v6 cancel m2048 n4096 k21504', 'm': 2048, 'n': 4096, 'k': 21504, 'kind': 'cancel'}, {'name': 'v6 scale m2048 n4096 k21504', 'm': 2048, 'n': 4096, 'k': 21504, 'kind': 'scale'}, {'name': 'v6 random m2048 n6144 k4096', 'm': 2048, 'n': 6144, 'k': 4096, 'kind': 'random'}, {'name': 'v6 zero m2048 n6144 k4096', 'm': 2048, 'n': 6144, 'k': 4096, 'kind': 'zero'}, {'name': 'v6 cancel m2048 n6144 k4096', 'm': 2048, 'n': 6144, 'k': 4096, 'kind': 'cancel'}, {'name': 'v6 scale m2048 n6144 k4096', 'm': 2048, 'n': 6144, 'k': 4096, 'kind': 'scale'}, {'name': 'v6 random m4096 n4096 k4096', 'm': 4096, 'n': 4096, 'k': 4096, 'kind': 'random'}, {'name': 'v6 zero m4096 n4096 k4096', 'm': 4096, 'n': 4096, 'k': 4096, 'kind': 'zero'}, {'name': 'v6 cancel m4096 n4096 k4096', 'm': 4096, 'n': 4096, 'k': 4096, 'kind': 'cancel'}, {'name': 'v6 scale m4096 n4096 k4096', 'm': 4096, 'n': 4096, 'k': 4096, 'kind': 'scale'}, {'name': 'v6 random m4096 n4096 k21504', 'm': 4096, 'n': 4096, 'k': 21504, 'kind': 'random'}, {'name': 'v6 zero m4096 n4096 k21504', 'm': 4096, 'n': 4096, 'k': 21504, 'kind': 'zero'}, {'name': 'v6 cancel m4096 n4096 k21504', 'm': 4096, 'n': 4096, 'k': 21504, 'kind': 'cancel'}, {'name': 'v6 scale m4096 n4096 k21504', 'm': 4096, 'n': 4096, 'k': 21504, 'kind': 'scale'}, {'name': 'v6 random m4096 n6144 k4096', 'm': 4096, 'n': 6144, 'k': 4096, 'kind': 'random'}, {'name': 'v6 zero m4096 n6144 k4096', 'm': 4096, 'n': 6144, 'k': 4096, 'kind': 'zero'}, {'name': 'v6 cancel m4096 n6144 k4096', 'm': 4096, 'n': 6144, 'k': 4096, 'kind': 'cancel'}, {'name': 'v6 scale m4096 n6144 k4096', 'm': 4096, 'n': 6144, 'k': 4096, 'kind': 'scale'}, {'name': 'v6 random m8192 n4096 k4096', 'm': 8192, 'n': 4096, 'k': 4096, 'kind': 'random'}, {'name': 'v6 zero m8192 n4096 k4096', 'm': 8192, 'n': 4096, 'k': 4096, 'kind': 'zero'}, {'name': 'v6 cancel m8192 n4096 k4096', 'm': 8192, 'n': 4096, 'k': 4096, 'kind': 'cancel'}, {'name': 'v6 scale m8192 n4096 k4096', 'm': 8192, 'n': 4096, 'k': 4096, 'kind': 'scale'}, {'name': 'v6 random m8192 n4096 k21504', 'm': 8192, 'n': 4096, 'k': 21504, 'kind': 'random'}, {'name': 'v6 zero m8192 n4096 k21504', 'm': 8192, 'n': 4096, 'k': 21504, 'kind': 'zero'}, {'name': 'v6 cancel m8192 n4096 k21504', 'm': 8192, 'n': 4096, 'k': 21504, 'kind': 'cancel'}, {'name': 'v6 scale m8192 n4096 k21504', 'm': 8192, 'n': 4096, 'k': 21504, 'kind': 'scale'}, {'name': 'v6 random m8192 n6144 k4096', 'm': 8192, 'n': 6144, 'k': 4096, 'kind': 'random'}, {'name': 'v6 zero m8192 n6144 k4096', 'm': 8192, 'n': 6144, 'k': 4096, 'kind': 'zero'}, {'name': 'v6 cancel m8192 n6144 k4096', 'm': 8192, 'n': 6144, 'k': 4096, 'kind': 'cancel'}, {'name': 'v6 scale m8192 n6144 k4096', 'm': 8192, 'n': 6144, 'k': 4096, 'kind': 'scale'}]

# Task8: dense head uses the same unchanged FP32/BF16 contract.
SHAPES += [dict(name='head m1',load='m1',weight=669.12/32,m=1,n=131072,k=4096,op='head')]
TESTS += [dict(name=f'v7 {kind} head m1',m=1,n=131072,k=4096,kind=kind) for kind in ('random','zero','cancel','scale')]
