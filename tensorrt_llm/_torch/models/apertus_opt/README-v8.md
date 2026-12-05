# Apertus `v8` / `v8mixed`: the measured GEMM + attention stack

Vendored from ApertusBench `origin/agent/codex-fusion` at the measured commit `3a56c9438365`
(byte-identical to the branch tip for every file used here). Every vendored file, its source path
and sha256, and any edit are listed in `plans/v8/PROVENANCE.json`.

Scope: Apertus-v1.5-8B (32 q / 8 kv heads, head dim 128, hidden 4096, MLP 21504, vocab 131072),
BF16, SM120 (RTX 5090), TP1/PP1/CP1, PyTorch backend with the TRTLLM attention backend and the
V2 KV cache manager. Every route falls back to the stock path when its eligibility conditions are
not met.

## Features

| flag (`TRTLLM_APERTUS_OPT=`) | entries, in install order | env defaults |
|---|---|---|
| `v8mixed` (measured default) | `gemm_stack_v7, qk_norm_packed, up_xielu_lut, xqa_qkr, blkoff_bounded`, then the mixed-route guard (`mixed_short_native`, as the feature's `post_install`) | `APERTUS_QKR_ALL=1`, `TRTLLM_XIELU_CUDA=1` |
| `v8` | the same entries, without the mixed-route guard | same |

`v8` and `v8mixed` conflict with each other (pick one).

### Engine configuration

The stack was measured with `plans/v8/stack_v8.yaml` (ApertusBench `configs/stack_v8.yaml`
translated to LLM API arguments):

```
max_batch_size 128, max_num_tokens 8192, max_seq_len 9216,
kv_cache_config: free_gpu_memory_fraction 0.90, enable_block_reuse false,
cuda_graph_config: enable_padding true, max_batch_size 128,
overlap scheduler on, attn_backend TRTLLM; chunked prefill off and the V2 KV cache manager (defaults).
```

Use it, e.g. `trtllm-serve <model> --config plans/v8/stack_v8.yaml` or
`LLM(model, **yaml.safe_load(open(...)))`. Several routes only fire under this config:
`graph_batch_alias` requires the padded graph grid `[1, 2, 4, 8, 16, ..., 128]`; the
capture-only GEMM routes are keyed on those padded decode batch sizes; `blkoff_bounded` needs the
V2 KV cache manager and the non-speculative path; `fa2_prefill` needs uncached prefixes (block
reuse off, no chunked prefill).

## What each entry does

Dispatch order at runtime (outermost first): for `UnquantizedLinearMethod.apply`, mixed guard →
`gemm_stack_v7` → `gemm_stack_v6` → `lm_head_graph` → `gemm_table` (v5 `PhaseRoutes`) → stock. For
`ApertusAttention.preprocess_qkv`, `xqa_qkr` (defers the norm) → `qk_norm_packed` → stock. FMHA
registry: `..., fa2_prefill_sm120, xqa_qkr, fallback`.

| entry | what it does | how it is installed |
|---|---|---|
| `gemm_table` | Exact-key `(M, N, K)` BF16 GEMM routes (FP32 accumulation) for the qkv/o/up/down projections; alone it serves the v1 table `best_table.py`. | by `gemm_stack_v5` (with the v5 table) |
| `gemm_stack_v5` | Loads `stack_v5_table.py` (46 keys: CUTLASS, sweep, prefill, full-K stream, graph routes) into `gemm_table` with a phase policy: decode-only keys, capture-only graph keys, the B128 prefix-tail key; sets `allow_bf16_reduced_precision_reduction=(False, True)` for generation-only M=128 and B128-bucket context steps (this changes the stock cuBLAS fallback's numerics in those steps; the tuple form is verified on torch 2.14). | by `gemm_stack_v6` |
| `lm_head_graph` | lm_head (131072 x 4096) routes under CUDA-graph capture for M = 40..128. | by `gemm_stack_v5` |
| `graph_batch_alias` | An active batch of 80 replays the captured B112 graph. Pins `cuda_graph_runner.py` (sha 6bf74cd4). | by `gemm_stack_v5`; inert unless `gemm_table` bound a model |
| `gemm_stack_v6` | Plan `plans/v8/v6/operator-decision.json`: swapped-operand split-K (`dsk_frozen1` M72-120, `dsk_mid2` M24-64, capture only) and persistent stream-K prefill (`ws_frozen`, eager, M in {1024, 2048, 4096, 8192} for qkv/o/down). Installs `gemm_stack_v5` and `fa2_prefill`. | by `gemm_stack_v7` |
| `gemm_stack_v7` | Plan `plans/v8/v7/operator-decision.json`: 21 per-key decode overlays (capture only, `decode_m == M`), including lm_head M1 and one frozen cuBLASLt algo (16, 6144, 4096). | `v8`, `v8mixed` |
| `fa2_prefill` | FlashAttention-2-style SM120 context attention (1.38x TRT-LLM's SM120 FMHA on causal BF16 1k-8k prefill), inserted before `fallback` in the FMHA registry. Uncached prefixes only; generation rows of a mixed batch go to stock. | by `gemm_stack_v6` |
| `qk_norm_packed` | One kernel for the Q/K RMSNorm over the packed QKV, bit-exact with FlashInfer's CuTe RMSNorm. With `APERTUS_QKR_ALL=1` it only runs on eager prefill and mixed batches. | `v8`, `v8mixed` |
| `up_xielu_lut` | CUTLASS up-projection GEMM with an exact BF16 xIELU LUT epilogue (table built from `torch.ops.trtllm.xielu` over all 65,536 BF16 inputs after weight load), for 1024 <= M <= 8192. | `v8`, `v8mixed` |
| `xqa_qkr` | Generation-only batches: one fused kernel for QK norm + GPT-NeoX RoPE + KV append into the paged pool, then TRT-LLM's XQA `kernel_mha` (compiled from this checkout's `cpp/kernels/xqa`) with PDL. Bit-exact with the stock path. | `v8`, `v8mixed` |
| `blkoff_bounded` | `KVCacheManagerV2.copy_batch_block_offsets` uploads only `ceil(max_blocks / 4) * 4` block-table columns instead of all 288. | `v8`, `v8mixed` |
| `mixed_short_native` | Mixed-route guard: a step with generations and at most 2 requests whose contexts are uncached and at most 128 tokens runs the fully unwrapped stock Linear and stock context attention. Pure-prefill short batches keep the v7/FA2 routes. Uses `short_linear_native` and `short_prefill_native`. | `v8mixed` post-install |
| `gemm_dsk`, `gemm_dsk_mid`, `gemm_prefill_ws` | Standalone entries from the claude-attn stacks. `v8` does not install them; `gemm_stack_v6` reuses their kernel loaders and runtimes. Do not name them together with `gemm_stack_v6/v7`. | `TRTLLM_APERTUS_INJECT` only |

Internal modules (not entries): `fusion_source` (pinned kernel loader for `qk_pack` / `up_xielu`),
`_v8_common` (paths, kernel loaders, pin checks), `_v8_scatter` (v7 scatter-control builder).

### Individual entries

`TRTLLM_APERTUS_INJECT=<entry,...>` installs raw entries in the given order without a feature's
env defaults, e.g. `TRTLLM_APERTUS_INJECT=qk_norm_packed` or `TRTLLM_APERTUS_INJECT=fa2_prefill`.
Entries that work alone: `gemm_table` (v1 table), `gemm_stack_v5`, `gemm_stack_v6`, `gemm_stack_v7`,
`lm_head_graph`, `fa2_prefill`, `qk_norm_packed`, `up_xielu_lut` (needs `TRTLLM_XIELU_CUDA=1`, the
default), `xqa_qkr` (set `APERTUS_QKR_ALL=1` for the measured behavior), `blkoff_bounded`,
`gemm_dsk`, `gemm_dsk_mid`, `gemm_prefill_ws`. Entries that need a parent:

- `graph_batch_alias` does nothing unless `gemm_table` (via `gemm_stack_v5`+) bound the model, and
  its readiness check then fails;
- `short_prefill_native` needs `fa2_prefill` installed first (raises otherwise);
- `short_linear_native` needs a Linear patch installed first; `mixed_short_native` needs both (list
  it last, after `gemm_stack_v6`/`v7`).

## Measured effect (ApertusBench, RTX 5090, Apertus-v1.5-8B, `stack_v8.yaml`)

v8mixed vs native TRT-LLM (with the xIELU op), 3 rotated rounds, paired 95% CI
(`agents/task9/mixed-e2e-paired.md`, `docs/results/task9-stack-v8-mixed-r1-paired.md`):

| | b1 | b2 | b4 | b8 | c16 | c72 | c128 |
|---|---|---|---|---|---|---|---|
| TPOT | -2.4% | -5.4% | -6.0% | -7.0% | -10.9% | -13.0% | -7.9% |

TTFT: 1k-token prompt -11.5%, c16-c128 -4.8..-5.2%, b2 -3.3%. b1 TPOT 9.87 -> 9.62 ms; c72
throughput 4,320 -> 4,914 tok/s. v8 without the guard: TPOT -2.6% (b1) .. -13.2% (c72); the guard
was added for short mixed steps (it fixes the v7-era b2 TTFT regression). Quality: GEMM routes are
BF16 in/out with FP32 accumulation (each within one BF16 rounding plus an FP32 reduction allowance
of the reference); `qk_norm_packed`, `up_xielu_lut` and `xqa_qkr` are bit-exact with the stock
path. For v8mixed the NLL (wikitext-2) and GSM8K reports passed against native; the small strict
teacher-forced KL check of the guard failed on two B1 metrics by about 1% relative while improving
the pooled and B2 metrics (`agents/task9/mixed-short-quality-assessment.md`). The ApertusBench
owner nonetheless promoted v8mixed as the default.

## Knobs

| variable | default | meaning |
|---|---|---|
| `APERTUS_QKR_ALL` | `1` (feature default) | `xqa_qkr` claims every generation-only batch (otherwise only B in {1, 2, 4, 8, 16}). Measured with 1. |
| `TRTLLM_XIELU_CUDA` | `1` | Native xIELU op; `up_xielu_lut` requires it. |
| `APERTUS_XQA_MB_TABLE` | unset | `xqa_qkr` split-count override `B:n,...`; must be unset for the measured recipe. |
| `APERTUS_QKR_PDL=0` | unset | Control: launch XQA without PDL. |
| `APERTUS_QKR_FUSE=0` | unset | Control: never defer the norm (stock preprocess + XQA). |
| `APERTUS_FA2_REFERENCE` | unset | Gate-only: `fp32`, `bf16p` or `sdpa_bf16` reference attention in place of the kernel (slow). |
| `APERTUS_BLKOFF_CHECK=1` | unset | Gate-only: also run the stock block-table upload and count mismatches in the bounded region (`status()["blkoff_bounded"]["check_mismatch_compared"]`). Read at import. |
| `APERTUS_V6_SCATTER=1`, `APERTUS_V7_SCATTER=1` | unset | Gate-only scatter controls (different FP32 summation order); V7 requires V6. Never timing arms. `prebuild` builds the V7 scatter binaries only when `APERTUS_V7_SCATTER=1`. |
| `APERTUS_DSK_*`, `APERTUS_GEMM_WS_*`, other `APERTUS_V7_*` | unset | Overrides for the standalone dsk/ws entries; `gemm_stack_v6`/`v7` refuse to install when any is set. |
| `TLLM_FMHA_LIBS` | unset | Must be unset when `fa2_prefill` or `xqa_qkr` is requested (their install raises): it would override the registry order. Unaffected when the features are off. |
| `FLASHINFER_USE_CUDA_NORM` | unset | Must not be `1` with `qk_norm_packed` (its bit-exactness is with the CuTe norm). |
| `TRTLLM_APERTUS_OPT_STRICT=1` | unset | Also turns a cuBLASLt version mismatch into an install error (see below). |

## Constraints and known gaps

- **cuBLASLt pin.** `gemm_stack_v7`'s (16, 6144, 4096) route replays a frozen cuBLASLt algo that
  is valid only for cuBLASLt 130101. On another version that one route is dropped with a warning
  and the key falls back to the v6/v5 dispatch (strict mode raises instead). `gemm_table` does the
  same for its `lt` routes (the v5 table has none). The rest of the stack is unaffected.
- **Speculative decoding** was never measured with this stack: `xqa_qkr` and `fa2_prefill` defer
  speculative batches to stock, `graph_batch_alias` turns off, but v6/v7 capture routes keyed on
  `decode_m == M` may still fire at M = b(1+k).
- The v7 M=256 routes are inert under `cuda_graph_max_batch_size 128` (no M=256 decode graph).
- Kernels compile on first use (`TRTLLM_APERTUS_JIT_BUILD=1`, the default) or ahead of time on the
  CPU: `python -m tensorrt_llm._torch.models.apertus_opt prebuild v8mixed`. Extension names are
  content-addressed; the frozen sources' `/mnt/drive2/...` include paths are translated to this
  checkout's `cpp/` tree, its CUTLASS build headers and FlashInfer's bundled CUTLASS, so the names
  differ from ApertusBench's while the device code is the same.
- The kernels need a source checkout (`cpp/kernels/xqa`, `cpp/include`, `cpp/build/_deps/cutlass-src`),
  not a wheel.
- The files under `kernels/v8/` and `plans/v8/` are sha256-pinned: formatters must not touch them.
- Not ported: the model-level gates (teacher-forced KL, NLL, GSM8K), the E2E harness and the
  release/preflight receipts (`agents/task9/preflight.py`, `mixed_short_release.py`).
