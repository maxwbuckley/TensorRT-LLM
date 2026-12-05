# Apertus decode bf16 GEMMs

`Y = X @ W.T`, bf16 input/weight/output with fp32 accumulation. The baseline is
`torch.nn.functional.linear`, the default unquantized TRT-LLM Linear path.
Its reduced-precision split-K reduction is disabled while capturing each call,
then the previous worker setting is restored. This enforces the task's fp32
accumulation contract; the deployed PyTorch setting must match for comparisons.

24 scored shapes cover qkv/o/up/down at M=1/16/32/64/128/256. Each M is a
separate scoring load, and within it projections are weighted by baseline op
microseconds from `20261029-151251-xielu-on/report.md`. M=1 is a guard load.
The current candidates explicitly retain F.linear at M=1.

Weights come from layer 0 of the real checkpoint. Fused qkv concatenates q, k,
v in that order. Missing checkpoints use random bf16 weights with std=0.02.
Fresh scored inputs change activations while retaining checkpoint weights.
The correctness suite additionally changes full-size weights, exercises every
optimized dispatch shape, and covers cancellation, zeros, activation scaling
and odd dimensions. Both suite and scored checks compare against an IEEE fp32
reference with the same fixed bf16-rounding-derived tolerance in `problem.py`.

The ideal traffic is `2*(N*K + M*K + M*N)` bytes; work is `2*M*N*K` FLOPs.
The requested report uses 1792 GB/s and 226.7 TFLOP/s. The stock worker uses a
different compute roofline; do not copy its compute-bound percentages blindly.

## Cold L2

qkv/o weights are 48/32 MiB and fit in the 96 MiB cache. All measurements must
use **one call per replay**, even when a fast tactic drops below 20 us. The
problem installs a scoped compatibility shim to disable the worker's usual
automatic batching for this problem only. `inner` must equal 1 in the result.
The previous timing policy is restored on success and exceptions.

`cache_probe.py` measures hot/4x/8x/16x flush sensitivity. The worker's default
flush reads 384 MiB before the start event. See the job artifacts and notes
for empirical checks. A native worker patch is proposed in
`agents/patches/gemm_decode_cold_timer.patch`; after it is deployed, remove the
compatibility shim and retain `MIN_REPLAY_US=0` in the problem.

## Experiments

All GPU work must go through kbench, after CPU compilation:

```bash
source /mnt/drive2/apertus-bench/env.sh
python -m kbench compile gemm_decode best_table.py
# Explicit baseline comparison reproduces the promoted decision.
python -m kbench submit gemm_decode torch_linear.py best_table.py --agent codex-gemm --wait
# New candidates are compared with both baseline and promoted incumbent.
python -m kbench compile gemm_decode lt_bounded.py
python -m kbench submit gemm_decode lt_bounded.py --quick --agent codex-gemm --wait
PYTHONPATH=. python agents/gemm_decode_report.py JOB_ID
PYTHONPATH=. python agents/gemm_decode_compare.py
```

- `lt_sweep.py`: up to 256 cuBLASLt heuristic results, with F.linear fallback.
- `lt_exhaustive.py`: archived Cartesian search over supported IDs/tiles/stages/
  swizzle/custom/split-K. It timed 147,077 configurations for each of qkv/o M16
  and exceeded the 600s job budget. Do not rerun all shapes as one job.
- `lt_bounded.py`: coordinate search around the discovered ID67 tactic and
  heuristics, with progress logs and per-shape bounds; 123–191 trials per shape.
- `cutlass_sweep.py`: 12 small-M SM80 tile/pipeline choices, fp32 parallel
  split-K (including non-power-of-two factors) and Stream-K. Uses read-only installed FlashInfer CUTLASS headers;
  the documented TRT-LLM `3rdparty/cutlass` directory is absent.
- `stream_sweep.py`: handwritten 16/32-row WMMA tiles, wide cp.async weight
  loads, 2–5 shared-memory stages, fp32 split-K intermediates.
- `lt_table.py`: standalone four-entry heuristic prototype plus reusable Lt
  executor. `best_table.py` overrides its tactics with the modern ID67 entry.
- `stream_table.py`, `cutlass_table.py`, `cutlass_up128.py`: frozen helpers.
- `best_table.py`: promoted combined table, source SHA `2c57a7081b21`, full job
  `20261029-204257-codex-gemm-6d67`. All 38 tests and scored shapes pass.
  It loads helpers from the problem snapshot and checks their source hashes;
  local CPU compile imports/builds every dependency. Ship the entire problem.
- `best_before_up128.py`: paired control before the last up-M128 addition.
- `cutlass_refine.py`, `cutlass_warps.py`, `cutlass_warps2.py`: additional
  occupancy/warp probes. Only the up-M128 warp-aspect improvement was adopted.

Searches happen in `prepare` on the queued worker, outside measured execution.
They save `*.tactics.json` next to the kernel snapshot, recording selected
configuration, screen latency and failures. Screening selections need an
independent full adaptive decision run before performance claims. Opaque Lt
algorithm bytes are only valid for this GPU/library combination; integration
should reconstruct decoded attributes and call `cublasLtMatmulAlgoCheck`.

Owner-facing experimental history, job IDs and decisions live in
`agents/notes/codex-gemm.md`.

## Validated result

The final full independent-seed job scores 1.0893x [1.0880,1.0927] overall vs
F.linear. Strong examples: qkv M256 1.652x [1.640,1.670], o M16 1.407x
[1.406,1.407], down M128 1.225x [1.215,1.239]. M1 and M64 retain baseline.
The final down-M32 result is weak (1.010x [1.000,1.019]); confirm locally before
including that entry in production.

The profiler-based Amdahl model predicts about 14–15% less step time at batch16,
8–10% at batch128 and no change at batch64 in the final paired/independent
runs. These are not measured executor TPOT. Cross-job timing variability is
larger than some conditional bootstrap CIs, especially for down M128. Full
per-shape numbers and rollout details are in the notes and integration proposal.
