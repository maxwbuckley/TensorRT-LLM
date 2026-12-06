# Apertus `c12w`: lossless 12-bit BF16 weights

c12w stores every BF16 projection weight of Apertus-v1.5-8B in about 12.3 bits per weight
(format `apertus-c12w-v3-mma-registers`) and decodes it in registers inside the GEMM, so decode
steps stream fewer weight bytes. The packing is lossless: every decoded weight is bit-identical to
the checkpoint. Whether a GEMM *output* is bit-identical depends on the kernel (see "Numerical
contracts").

Vendored from ApertusBench `origin/agent/codex-fusion` (v9 runtime `agents/task10` at a7d1a125,
v10 R15z `agents/task11` at 6a7ec38e, unchanged at tip 2109d090) and `origin/agent/codex-sweep`
(encoder and verifiers, 5d0fbbd5). Every vendored file, its source and both sha256 values are in
`plans/c12w/PROVENANCE.json`.

Scope: Apertus-v1.5-8B, BF16, SM120 (RTX 5090, 32 GB), TP1/PP1, PyTorch backend, TRTLLM attention
backend, KVCacheManagerV2.

## Features

| flag (`TRTLLM_APERTUS_OPT=`) | what | entries, in install order |
|---|---|---|
| `c12w_dual16` | v9 dual16, the recommended small-batch latency profile. Includes `v8mixed`. | `gemm_stack_v7, qk_norm_packed, up_xielu_lut, xqa_qkr, blkoff_bounded` (v8 agent's, byte-identical to the measured code), mixed guard, `c12w_workspace_alias`, `c12w_dual16` |
| `c12w_packed16` | v9 packed16: c12w only, BF16 projections released. Includes `v8mixed`. | v8 entries, mixed guard, `c12w_packed16` |
| `c12w_v10` | **EXPERIMENTAL, UNFINISHED.** v10 R15z: c12w only, with dense kv12. | `gemm_stack_v7, qk_norm_packed, up_xielu_lut, c12w_kv12_t16, blkoff_bounded, c12w_sched_guard_t18, c12w_v10` |

All three are off by default and conflict with each other, with `v8`, and with `kv12` / `spec`.
`c12w_dual16` and `c12w_packed16` already include `v8mixed` in the measured order (naming `v8mixed`
as well is allowed and changes nothing). `c12w_v10` also conflicts with `v8mixed`: it was measured
without `xqa_qkr` and without the mixed guard. `c12w_v10` ships its own frozen copies of kv12 (ApertusBench `agents/task11/kv12.py`,
the t16 dense copy R15z loaded) and the replay guard (`vendor_guard_t18`), because the attn feature's
kv12 is a later revision.

Every feature needs the archive (see below):

```
export TRTLLM_APERTUS_C12W_ARCHIVE=/path/to/c12w-v3-archive
```

Optional knobs: `TRTLLM_APERTUS_C12W_MANIFEST_SHA256` (the expected manifest sha256; defaults to
the measured archive's `61ae1b83...db1a`; `any` accepts whatever manifest is there, still verified
against the checkpoint at load). `TRTLLM_APERTUS_C12W_MODEL` only matters for the kernel test fixtures.

The env defaults of each feature are the measured values: `APERTUS_QKR_ALL=1`, `TRTLLM_XIELU_CUDA=1`,
and for `c12w_v10` also `APERTUS_KV12_LAYOUT=dense`, `APERTUS_SCHED_GUARD=replay`. `c12w_v10` refuses to
start with `APERTUS_KV12_LAYOUT` other than `dense`, or with any of `APERTUS_V7_SCATTER`,
`APERTUS_V6_SCATTER`, `APERTUS_FA2_REFERENCE`, `APERTUS_KV12_FDS`, `APERTUS_KV12_FUSED` or `TLLM_FMHA_LIBS`
set (R15z cleared them). `TLLM_WORKER_USE_SINGLE_PROCESS` is not required.

### Engine configuration (required)

| feature | config | why |
|---|---|---|
| `c12w_dual16` | `plans/c12w/dual16.yaml`: `stack_v8.yaml` + `kv_cache_config.max_tokens: 9216` | the BF16 weights and the 11.5 GB packed copy stay resident (29.4 GB steady vs 18.2 GB for v8). Only ~9.7k KV tokens fit; the measured arm capped the pool at 9216. With `max_seq_len 9216`, only one full-length sequence fits at a time. The margin is thin: on a 32 GB card that also drives a desktop (~1.4 GiB in use), engine creation runs out of memory in the `max_num_tokens` 8192 warmup; `max_num_tokens: 4096` fits. |
| `c12w_packed16` | `plans/c12w/packed16.yaml` (= `stack_v8.yaml`) | BF16 projections are released inside `ModelLoader.load`, before the KV pool is sized (~106k tokens). |
| `c12w_v10` | `plans/c12w/v10.yaml`: `stack_v8.yaml` + `kv_cache_config.host_cache_size: 0` | the kv12 t16 copy has no host tier and raises if there is one. Block reuse must stay off. Measured KV: 132,000 tokens vs 86,912 for v8. |

All three also need what `stack_v8.yaml` sets: CUDA graphs with padding up to batch 128 (the decode
routes are keyed on the padded batch sizes 1, 2, 4, 8, 16, 24, ..., 128), `max_num_tokens 8192`, block
reuse off, overlap scheduler on, no chunked prefill. Example:
`trtllm-serve <model> --config tensorrt_llm/_torch/models/apertus_opt/plans/c12w/dual16.yaml`.

Prebuild the kernels on the CPU (minutes; done lazily at engine start otherwise):

```
python -m tensorrt_llm._torch.models.apertus_opt prebuild c12w_dual16 c12w_packed16
APERTUS_KV12_LAYOUT=dense python -m tensorrt_llm._torch.models.apertus_opt prebuild c12w_v10
```

`prebuild` does not apply a feature's env defaults, so set the kv12 layout yourself, or it builds
the v1 layout kernels (not vendored here) and fails.

### Measured effect (ApertusBench; not re-measured in this port)

- `c12w_dual16` vs v8mixed (`docs/results/task10-v9-r2-paired.md`): B1 TPOT 7.976 ms (-19.7%), B2-B8
  -19..-20%, C16 -18.9%. Large batches regress: C72 TPOT +26%, C128 TTFT +356% (the KV cap).
- `c12w_packed16`: KV ~106k tokens; B1 TTFT +105%, C72/C128 TPOT +111%/+97% (every non-R30 key
  reconstructs its weight into one shared scratch).
- `c12w_v10` R15z vs v8 (`agents/task11/routes-r15z.md`): b8 TPOT -16.2%, TTFT +11.6%; 1k b1 TPOT
  -15.2%, TTFT +20.5%; KV 132,000 vs 86,912 tokens. The TTFT regression is why it is unfinished.

**Quality gates.** The strict teacher-forced gates (p99 KL, max chosen-logprob error) **fail** for
v9 and R15z. Acceptance in ApertusBench rests on the owner's noise policy: NLL (90,078 tokens) and
GSM8K (1,314) within run-to-run noise of the reference. The records are
`agents/task10/m16-quality-result.json` and `agents/task11/quality-r15z-result.json`.

dual16 and packed16 produce identical outputs (ApertusBench `agents/task10/nll_equivalence.py`
shows byte-identical BF16 logits; the port's smoke shows identical greedy tokens). Neither is
bit-identical to v8mixed: at decode M ≤ 16, R30 reproduces `F.linear` (cuBLAS, FP32
accumulation) bit for bit, while v8mixed runs its own v7 GEMM routes there, which are only within
v8's tolerance contract.

## The archive

Produce it once per checkpoint, on the CPU (CUDA must stay uninitialized; the CLI re-runs itself
in a CUDA-free child process). Takes about 20 minutes and needs about 11 GB of disk:

```
python -m tensorrt_llm._torch.models.apertus_opt.c12w_pack --model <checkpoint> --out <dir>
```

It packs all 449 tensors (193 projection tensors plus norms and xIELU scalars, which are never
loaded), proves the codec on all 65,536 BF16 codes, then re-reads the serialized files and the 32
fused-QKV bindings and checks them against the checkpoint. `--verify-only` re-runs the checks on an
existing archive (`--verify-layers 0 31 head` for a subset, `--report-dir` keeps the JSON
reports). `--prove-codec` runs only the codec proof. The last line printed is the `export` line to use.

The measured archive is `/mnt/drive2/apertus-bench/tmp/codex-sweep-c12w-packed-v3` (manifest
sha256 `61ae1b839b25e4cda29bbee74370f480a5836de29783372ce56baf329310db1a`). It lives under a `tmp/`
directory, so it is at risk of cleanup. Copy it (do not move it, ApertusBench pins point at it) to
a durable place next to the checkpoint, e.g. `~/models/swiss-ai/Apertus-v1.5-8B-c12w-v3/` or
`/mnt/drive2/apertus-bench/archives/c12w-v3/`, or regenerate it with the CLI. A re-packed archive has
identical tensor files but a different manifest sha256 (the manifest records timings), so set
`TRTLLM_APERTUS_C12W_MANIFEST_SHA256` to the sha the CLI prints.

At engine load every feature calls `replacement.verify_specs`: each archive tensor's
`original_bits_sha256` must match the bits of the weight TRT-LLM loaded from the checkpoint, and
the codec sha256 recorded in the manifest must equal the vendored codec's. A different checkpoint
or a corrupted archive fails at load instead of producing wrong output.

## How it works

### v9 (`c12w_dual16`, `c12w_packed16`)

`c12w/v9_stack.py` (ApertusBench `agents/task10/stack.py`) wraps `ModelLoader.load`:

- dual16: after load, the packed buffers of all 129 projections are uploaded **in addition** to the
  BF16 weights. `UnquantizedLinearMethod.apply` is patched: a bias-free contiguous projection call
  with `M in {1, 2, 4, 8, 16}` during a CUDA-graph decode step at exactly that batch (`gemm_stack_v5`'s
  `_decode_m == M`) runs the R30 kernel. Everything else calls the v8mixed apply. The kernels are
  captured by TRT-LLM's own CUDA graphs. `c12w_workspace_alias` first aliases the v7 GEMM transient
  workspaces onto one buffer (saves 258,605,060 B).
- packed16: `replacement.replace` swaps each projection's `quant_method` for a packed method and
  frees the BF16 weights before the KV pool is sized. R30 serves the same direct keys; every other
  call reconstructs the exact BF16 weight into one 1 GiB scratch and runs the v8 GEMM (`prefill.wrap`
  for `MLP.forward`).

`assert_ready(require_hits=True)` (on the `c12w_dual16` / `c12w_packed16` entry modules) requires all
25 direct keys (5 projections x 5 batch sizes) to have been captured. Without `require_hits` (the
post-warmup check), an engine that captured CUDA graphs must still have captured all 25, and an eager
engine passes once the stack is installed, loaded and its packed arrays uploaded.

### v10 R15z (`c12w_v10`)

The original is a chain of 14 runtime revisions, each wrapping the previous one through
`unittest.mock.patch`. The port flattens it:

- `plans/c12w/v10-routes.json` is the route table: 133 c12w rows (25 `pure_decode` M ≤ 16 →
  R30; 70 `graph_decode` M 24..128; 38 `eager_context` packed prefill keys). It was generated by
  emulating the chain and matches ApertusBench `agents/task11/routes-r15z.json` row for row. Each row
  pins its kernel file by sha256 (`c12w/v10_routes.py` checks them at load).
- `c12w/v10_runtime.py` installs, in the measured order: linear claims, `v10_stack` (task11
  `stack.py`, overlap on, grid 1360), `workspace_alias`, the bounded native head wrapper (runtime_r2)
  and the activated UP256/512 MLP path (runtime_r3).
- Keys without a route decode their weight into a two-slot 2 x 21504 x 4096 BF16 scratch
  (`SmallArena`, 336 MiB) one or two projections ahead (`NoZeroTwoAhead` pipeline, 51 reserved SMs,
  SM0 excluded) and run the v7 BF16 GEMM. lm_head without a route uses `head_coal_4096` (32 tiles of
  4096 rows through one 32 MiB slot).

`assert_ready(require_hits=...)` on `inject/c12w_v10` checks the patches, the island pipeline state
(mask 4096 B, state 32 x 4108 B, no pending work, 51 reserved SMs, SM0 excluded), that only QKV897 is
eager, and with `require_hits=True` that every decode route was captured. `status()` reports
`decode_routes` expected / captured / missing.

Under `c12w_v10` the c12w routes serve every decode GEMM, so `gemm_stack_v7` serves prefill only
through its v6 base routes and records no v7 hits: `assert_ready(require_hits=True)` on the
`gemm_stack_v7` entry fails by design there. Check `c12w_v10`'s own `decode_routes` instead. The
post-warmup check (`require_hits=False`, also under `TRTLLM_APERTUS_OPT_STRICT=1`) is unaffected.

The kv12 copy `c12w_v10` runs on has no host tier. Without `kv_cache_config.host_cache_size: 0`
(set in `plans/c12w/v10.yaml`) the engine loads, then the first decode step raises.

## Numerical contracts

There are two contracts. Keep them apart when adding or replacing kernels.

1. **Bit-exact vs `F.linear`** on the original BF16 weight, with FP32 accumulation, `allow_tf32=False`
   and `allow_bf16_reduced_precision_reduction=(False, True)`. Covers R30 (all M ≤ 16 keys),
   `head_coal_4096` at M ≤ 16, and the `kernels/c12w/v10/kbench/problems/gemm_c12w/strict_*` kernels.
   Checked by `kernels/c12w/decode_c12w_mma/problem.py` and `.../gemm_c12w/problem.py`.
2. **Tolerance**: `|out - ref| <= |ref| / 256 + 8 * eps_fp32 * sum|x * w|` against an FP32 reference.
   The weights are still exact; only the split-K summation order differs from cuBLAS. Covers every
   `gemm_c12w_prefill/*`, `gemm_c12w_newdecode_*`, `agents/task5/*_selected.py` kernel and the head
   scratch path at M > 16. Checked by `.../gemm_c12w_prefill/problem.py`.

So every c12w GEMM at M ≤ 16 reproduces `F.linear` exactly. Everything else in `c12w_dual16` and
`c12w_packed16` runs the v8mixed math on exact BF16 weights. `c12w_v10` additionally uses contract 2
for its graph (M 24..128) and prefill routes.

## Tests

`tests/unittest/_torch/modeling/apertus_opt/test_c12w.py`:

- CPU: registration, provenance hashes, YAMLs, the route table, the codec proof; with the archive and
  checkpoint: a verifier subset (layers 0 and 31 and lm_head) and a re-pack of 34 tensors compared file
  by file with the measured archive.
- GPU (SM120): R30 on all 25 keys plus the 20 synthetic tests, and on the archive's own weights;
  every v10 route row under its contract; the bounded head; exact scratch reconstruction.
- Engine smokes (script mode): `python test_c12w.py smoke {stock,c12w_dual16,c12w_packed16,c12w_v10} OUT.json`,
  then `python test_c12w.py compare STOCK.json ARM.json`.

## Not ported, and follow-ups

- **The `check=True` diagnostic paths** of `agents/task10/stack.py` (per-key int16 mismatch counters), of
  `agents/task11/stack.py` (fallback reconstruction checks) and of `runtime_r2` (head checks), and
  `workspace_alias`'s graph replay bit checks. The tests cover the same contracts at operator level.
- **F10 at M32** (codex-sweep `qualified_followon.py`, sha 546f8994, bit-exact, 1.253x vs native): only
  in the R10 stage `/mnt/drive2/apertus-bench/tmp/codex-sweep-c12w-r10-7dbf-8751d167`, never committed,
  never compared head to head with the strict_* M32 kernels R15z uses.
- **codex-gemm M16** (`gemm_c12w_m16/selected.py`) and the **smallup-lut** M16 UP + xIELU fusion
  (+1.2..2.1%, built file not committed, E2E 2/12). R30 is used at M ≤ 16 instead.
- **smallo64** O64 reducer (`smallo64_reduce5_v2b512p0.py`): model pilot passed, 9 numerical arms never
  run. R15z uses `c12w_split_w4m1k64s2c2_ceil` at O64.
- **wait120** (`gemm_c12w_prefill/wait120_ns1024g340.py`): +1.9% over the down120 kernel, operator only.
- **O96**: codex-gemm prefers `decode_l2_wm1_first_p256`; R15z uses `c12w_tilesplit_w4m1k64s2c2t32`.
- **O88 / O120** run at parity in R15z (`wm1remain` / `wm1relax`). **QKV128 and O128 have no parity
  kernel**: R15z's `globalheader_ahead_warpcurve_m128r192p64g336` is 0.66x / 0.72x of BF16 v7. Routing
  them back to BF16 would need the weights, which v10 releases.
- **Packed heads** from `routes-r15z.json` `next_head_alternatives` (`inplacesmall_m64n64k64s2d2g2`
  at M31/34/46/49/60/61 ~1.22-1.25x, `midpipe_m128n128k64s2_a` at M127 1.10x): not installed in R15z.
- **R16c / R19p / R20d / R21f** (later v10 revisions; R21f adds the O64 reducer) have no admission
  record. The v10 TTFT regression (+12..21%) is open.
- Large prefill (M ≥ 1024) has no c12w kernel at parity; it stays decode-to-scratch + BF16 GEMM.
- Speculative-decoding shapes (M5/10/20/40) have nothing qualified, so `c12w_*` conflicts with `spec`.
