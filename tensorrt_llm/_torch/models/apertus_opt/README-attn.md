# Apertus `kv12` / `spec` / `sched_guard`: claude-attn's KV cache, speculative verify and scheduler guard

Vendored from ApertusBench `origin/agent/claude-attn` (tip `d0468e5d`) and its frozen t19/t20 trees, plus the
GEMM stack the attention work was measured on (`origin/agent/codex-fusion` files at the shas claude-attn ran).
Every vendored file, its source ref, path and sha256, and every edit are listed in
`plans/attn/PROVENANCE.json`. All entries are vendored under `attn_` names so they never share module state with
the `v8` area's copies.

Scope: **Apertus-v1.5-8B only** (32 q / 8 kv heads, head dim 128, hidden 4096, MLP 21504, 32 layers), BF16,
SM120 (RTX 5090), TP1/PP1/CP1, PyTorch backend, TRTLLM attention backend, V2 KV cache manager with 32-token
blocks. Everything is off unless a feature is requested.

## Features

| flag (`TRTLLM_APERTUS_OPT=`) | entries, in install order | env defaults (setdefault: an explicit value wins) |
|---|---|---|
| `kv12` | `attn_exclusive, attn_gemm_stack_v4, attn_qk_norm_packed, attn_up_xielu_lut, attn_gemm_prefill_ws, attn_gemm_dsk, attn_gemm_dsk_mid, attn_kv12_checkpoint, attn_kv12, attn_blkoff_bounded, attn_sched_guard` | `APERTUS_KV12_LAYOUT=dense`, `APERTUS_KV12_HOST_TIER=1`, `APERTUS_KV12_CHUNK=1`, `APERTUS_SCHED_GUARD=replay`, `TRTLLM_XIELU_CUDA=1` |
| `spec` | `attn_exclusive, attn_gemm_stack_v4, attn_qk_norm_packed, attn_up_xielu_lut, attn_fa2_prefill, attn_gemm_prefill_ws, attn_gemm_dsk, attn_gemm_dsk_mid, attn_fds_qkr, attn_blkoff_bounded, attn_sa_draft_fix, attn_sched_guard` | `APERTUS_SPEC_STACK=1`, `APERTUS_SPEC_MAX_TOKENS=64`, `APERTUS_FDS_KERNEL=kbench/problems/attn_decode_split/fds_final.py`, `APERTUS_QKR_ALL=1`, `APERTUS_SCHED_GUARD=replay`, `TRTLLM_XIELU_CUDA=1` |
| `sched_guard` | `attn_sched_guard` | `APERTUS_SCHED_GUARD=replay` |

Conflicts: `kv12` and `spec` conflict with each other and with `v8mixed`, `v8` and `c12w` (they replace the same
attention / GEMM / KV-cache paths; the registry raises before installing anything). Their first entry,
`attn_exclusive`, also raises before anything is patched if any requested entry is not an `attn_` entry (for
example v8's `fa2_prefill`, `xqa_qkr` or `blkoff_bounded` through `TRTLLM_APERTUS_INJECT`), and `post_install`
re-checks the installed set. `attn_kv12` additionally refuses `fa2_prefill` / `fds_qkr` / `xqa_qkr` / `xqa_mb` (any
stack's copy) because it replaces their paths. `sched_guard`
conflicts with nothing and is already part of `kv12` and `spec`.

What each feature does:

- **`kv12`** stores the KV cache in claude-attn's 12-bit lossless "dense" page format (53,248-byte pages instead
  of 65,536 per layer half; escape slots and a spill pool keep it bit-exact with the bf16 cache), with its own
  append (`fused12d`), decode (`fds12d_t512`), chunked-prefill gather (`chunk12`) and host-tier save/restore. It
  runs on the GEMM stack it was measured with. `attn_kv12_checkpoint` refuses any checkpoint other than
  Apertus-v1.5-8B (see below).
- **`spec`** is the t20 adaptive speculative-verify stack: `fds_qkr` serves the linear verify batches
  (`APERTUS_SPEC_STACK=1`, up to 64 verify tokens per step), `fa2_prefill` the prefill, and `sa_draft_fix`
  works around TRT-LLM's suffix-automaton draft stride bug (https://github.com/NVIDIA/TensorRT-LLM/issues/21820,
  fixed upstream by https://github.com/NVIDIA/TensorRT-LLM/pull/21821). The draft schedule comes from the LLM
  config (`plans/attn/spec_adaptive.yaml`).
- **`sched_guard`** (`replay`) works around the V2 scheduler deadlock after recompute-pause without a host tier
  and without chunked prefill (https://github.com/NVIDIA/TensorRT-LLM/issues/21826, upstream fix
  https://github.com/NVIDIA/TensorRT-LLM/pull/21827): A) only requests whose replay fits `max_num_tokens` are
  recompute-pause victims; B) without a tier below GPU a request that can outgrow its replay is admitted only if
  every such request's worst case fits the pool; C) a request that cannot grow and finds no victim preempts
  itself; D) no suspend-eviction without a tier below GPU. With a host tier or chunked prefill it changes
  nothing.

Readiness: the main process imports `modeling_apertus` and installs the entries even when the model is built in a
worker process; only the engine process builds the model, so `assert_ready` (in particular `attn_kv12_checkpoint`'s,
which requires the checkpoint check to have run) is meaningful only there. `check_ready_after_warmup` runs it in the
engine process.

## Engine configuration (required)

Use the shipped LLM API configs (`trtllm-serve ... --config <file>` or `LLM(model, **yaml.safe_load(...))`):

| file | for | key settings |
|---|---|---|
| `plans/attn/kv12_chunked.yaml` | `kv12` (measured arm `kv12dhc`) | `enable_chunked_prefill: true`, `max_num_tokens: 2048` |
| `plans/attn/kv12_unchunked.yaml` | `kv12` (measured arm `kv12dh`) | `max_num_tokens: 8192` |
| `plans/attn/spec_adaptive.yaml` | `spec` | `speculative_config: {decoding_type: SA, max_draft_len: 6, max_matching_ngram_size: 3, draft_len_schedule: {1: 6, 16: 3, 32: 1}}` |
| `plans/attn/spec_static_sa4.yaml` | t19's static `sa:4` arm | `max_draft_len: 4`; the measured arm excluded `gemm_dsk*` (comment in the file) |

All four share `max_batch_size 128, max_seq_len 9216, kv_cache_config {free_gpu_memory_fraction 0.9,
enable_block_reuse false, tokens_per_block 32, use_kv_cache_manager_v2 true}, cuda_graph_config
{enable_padding true, max_batch_size 128}`, overlap scheduler on, `attn_backend: TRTLLM`. kv12 needs the V2 KV
cache manager, 32-token blocks and block reuse off; it raises otherwise. TRT-LLM's default host tier is left on
(`APERTUS_KV12_HOST_TIER=1` makes kv12 save and restore its side state across suspend / resume).

## Checkpoint specificity

kv12's escape tables and spill sizing (`plans/attn/kv12d_base.json`, and `kv12_base.json` for the v1 layout) were
calibrated on Apertus-v1.5-8B's K/V statistics. `attn_kv12_checkpoint` hashes the checkpoint's `config.json`
when the model is built and raises unless it is sha256
`391963f8b992c8445f68123306c8fb4aff1df62ddb5477989efd5cd2d491b686`.
`APERTUS_KV12_ALLOW_OTHER_CHECKPOINT=1` downgrades that to a warning (the format stays lossless — escapes and
spill catch everything — but capacity and speed were only measured on this checkpoint). The GEMM tables are
shape-specific: other shapes fall back to stock.

## Measured effect (ApertusBench, RTX 5090, single runs per arm unless noted)

- kv12 dense: 106,784 vs 84,352 KV tokens in the same memory (+26.6%). Workloads whose working set exceeds the
  stock pool: throughput +6..14%, TTFT -20..31%, end-to-end latency -7..9%, TPOT +3..7%. Below the pool size:
  equal. Chunked (2048): TTFT -6..-14%, TPOT +2..8% vs native chunked.
- sched_guard: neutral (within +-2%) where it does not fire; turns a deadlock into completion where it does.
- spec, t19 static SA 4 (`stacksa`): TPOT -33% at c1, -22% at c2/c4, -15% at c8, break-even c16, +38% at c72.
  t20 adaptive schedule: -9..-28% at b1-b32, 0..+3% above 16 (kbench / step-level; **the t20 adaptive stack
  never ran an end-to-end serving benchmark**). Pooled KL vs native +0.9%.

## Knobs (all read by the vendored code under their ApertusBench names)

Set by the features (see above): `APERTUS_KV12_LAYOUT` (`dense` | `v1`), `APERTUS_KV12_HOST_TIER` (`1`: support
TRT-LLM's host tier; `0`: raise if one exists), `APERTUS_KV12_CHUNK` (`0`: raise on chunked prefill / cached
prefix), `APERTUS_SCHED_GUARD` (`replay` | `off`, or a guard17 list: `resv[=F]`, `host[=G]`, `verify`,
`util=F`, `norecompute`, `replay`), `APERTUS_SPEC_STACK`, `APERTUS_SPEC_MAX_TOKENS` (fds_qkr: verify tokens per
step; kv12's own spec path defaults to 40), `APERTUS_FDS_KERNEL`, `APERTUS_QKR_ALL`, `TRTLLM_XIELU_CUDA`.

kv12: `APERTUS_KV12D_FDS` (dense reader, pinned; default `fds12d_t512.py`), `APERTUS_KV12_FDS` (v1 reader, pinned:
`fds12rt.py` | `fds12rs.py`), `APERTUS_KV12_FUSED` (v1 append kernel, pinned), `APERTUS_SPEC_EXPAND_CACHE` (`0`:
rebuild verify tables per layer), `APERTUS_KV12_TIER_VERIFY` (`1`: 64-bit digests of every page, side entry and
spill row at suspend vs resume; raises on a mismatch; test only, slow), `APERTUS_KV12_TEST_LOST` (test only: inject
a lost-half count to exercise fail-closed), `APERTUS_KV12_ALLOW_OTHER_CHECKPOINT`.

Attention: `APERTUS_QKR_PDL` (`0`: no PDL launch attributes), `APERTUS_QKR_FUSE` (`0`: never skip the norm),
`APERTUS_XQA_MB_TABLE` (split-count table override), `APERTUS_FDS_BATCHES` (batch sizes fds serves; `all`),
`APERTUS_FA2_CHUNK` (`0`: chunked contexts go to stock), `APERTUS_FA2_REFERENCE` (`bf16p` | `fp32`: accuracy
gates only, never for timing), `APERTUS_BLKOFF_CHECK` (`1`: compare against the stock block-offset op).

GEMMs: `APERTUS_GEMM_WS_KERNEL`, `APERTUS_GEMM_WS_SHA`, `APERTUS_GEMM_WS_MIN_M`, `APERTUS_DSK_KERNEL`,
`APERTUS_DSK_SHA`, `APERTUS_DSK_OPS`, `APERTUS_DSK_MID_KERNEL`, `APERTUS_DSK_MID_SHA`, `APERTUS_DSK_MID_OPS` (kernel
file overrides must match their sha pins).

Must stay unset: `TLLM_FMHA_LIBS` (fa2_prefill / fds_qkr raise), `TRTLLM_KV_FRESH_PAGE_FILL` (kv12 dense raises: it
would fill packed pages through a bf16 view).

Selecting entries directly: `TRTLLM_APERTUS_INJECT=attn_...` (comma list) instead of a feature; this is how the
test harnesses compose arms. Kernels build on first use into `TRTLLM_APERTUS_EXT_DIR`; build them ahead of time
with `python -m tensorrt_llm._torch.models.apertus_opt prebuild kv12 spec` — **with the feature's env defaults
exported** (`APERTUS_KV12_LAYOUT=dense APERTUS_SPEC_STACK=1`): `prebuild` does not apply `env_defaults`, so a bare
`prebuild kv12` builds the v1-layout kernels instead of the dense ones.

## Validation (tests/unittest/_torch/modeling/apertus_opt/test_attn.py)

CPU: feature registration, PROVENANCE hashes, the shipped YAMLs build `TorchLlmArgs`, sched_guard rules A/B/D on
TRT-LLM's mocked V2 scheduler. SM120: kbench problem exactness for the dense reader, writer, chunk gather and spec
verify kernels (CUDA graphs); `kv12d_exact.py` (reader round trip and writer sequences, bit for bit); the SA stride
repro. With the checkpoint: fail-closed cases, the bf16-mirror in-engine harnesses (`inengine_kv12d.py`,
`chunk19.py` incl. the host tier), host-tier digest verify (`chunk19.py` with `APERTUS_KV12_TIER_VERIFY=1`;
the full-scale `diag17.py` case is opt-in with `ATTN_LONG_TESTS=1`: it ran past an hour here), `repro18.py` (stock
vs guard), and greedy smokes vs stock. Harnesses live in `attn_testdata/` and run one per process; logs go to
`$ATTN_TEST_OUT`.

Smokes (greedy, 64 tokens, 4 prompts, same engine config as stock): kv12 69.5% and spec 75.8% of tokens agree
with stock, first divergences at tokens 8/22 (kv12) and 13/52 (spec), the rest identical to 64. The GEMM stack
rounds differently from cuBLAS, so greedy paths separate after near-ties; kv12's own KV path is bit-exact with
the bf16 cache (in-engine mirror harnesses).

## Known gaps

- `kv12` under speculative decoding (`kv12` + `spec`) was never tested end to end; the features conflict.
- The t20 adaptive `spec` stack has kbench / step-level measurements only, no serving benchmark.
- `kv12` was never composed with c12w or the v8 GEMM stack (`gemm_stack_v7`); it runs on `gemm_stack_v4` as measured.
- NGram speculative decoding is not supported by `spec` (SA only).
- `attn_up_xielu_lut` fails its readiness check for 32k-token prefills (shape outside its table); keep
  `max_num_tokens` at 8192 or below.
- `prebuild` ignores feature `env_defaults` (see Knobs).
