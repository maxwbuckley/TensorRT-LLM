"""block_offsets (claude-attn t13 follow-on, ncu row 5): KV-cache manager v2's per-step block-table upload.

TRT-LLM's KVCacheManagerV2.copy_batch_block_offsets runs copyBatchBlockOffsetsToDeviceKernel once per decode step
(outside the CUDA graph, before it): for every scheduled sequence s and pool p
    dst[p, s, 0, j] = scale[p] * src[p, copy_idx[s], 0, j]            (0 where src == -1, BAD_PAGE_INDEX)
    dst[p, s, 1, j] = scale[p] * src[p, copy_idx[s], 0, j] + kv_off[p]
where src (the host block table), copy_idx, scale and kv_off live in pinned host memory and the kernel reads them
over PCIe (zero-copy), j over all max_blocks_per_seq (288 = 9216 / 32) columns. In-model ncu: 8 / 18 / 43 / 58 us
per step at b1 / 16 / 64 / 128, long_scoreboard 96-99%.

Contract: bit-exact on dst[:, :num_seqs, :, :max_blocks], max_blocks = ceil(max_kv_len / 32), the bound TRT-LLM's
attention backend computes and passes as copy_batch_block_offsets(max_blocks=...) on the non-speculative path
(trtllm.py: "the host kv_lens snapshot bounds every block-table access"); V2's kernel ignores it. Columns beyond
max_blocks may keep stale values (they hold earlier valid page ids or 0, never read). Rows >= num_seqs untouched.
Inputs: one pool, host table capacity 256 rows, scale 64, kv_off 1 (TRT-LLM: index scale = 2 * layers in pool,
V page = K page + 1), page ids random, -1 beyond each row's allocated blocks.
"""
import math

import torch

COLS, CAP, DST_ROWS, PAGE = 288, 256, 256, 32
BASELINE = "production.py"
INCUMBENT = "production.py"
SHAPES = [{"name": n, "load": "decode", "weight": 1.0, "b": b, "ctx": c}
          for n, b, c in (("b1 ctx1125", 1, 1125), ("b16 ctx1125", 16, 1125), ("b64 ctx613", 64, 613),
                          ("b128 ctx229", 128, 229), ("b8 ctx8292", 8, 8292))]
TESTS = [{"name": "b1 ctx1", "b": 1, "ctx": 1}, {"name": "b3 ctx9216", "b": 3, "ctx": 9216},
         {"name": "b200 ctx700", "b": 200, "ctx": 700}, {"name": "b5 ctx33", "b": 5, "ctx": 33}]


def setup():
    return {"host": {}}


def make_inputs(shape, seed, state):
    """The op runs eagerly once per decode step (outside the CUDA graph), so host arguments read at launch (copy_idx)
    are legitimately fixed per call. kbench captures on one input and replays on another, so: copy_idx (which rows)
    depends on the shape only; the pinned table is one buffer per shape, refilled in place for every seed (the stock
    kernel reads it through its pointer at run time, as in the engine)."""
    b, ctx = shape["b"], shape["ctx"]
    used = math.ceil(ctx / PAGE)
    key = (shape["name"], b, ctx)
    cache = state.setdefault("host", {})
    if key not in cache:
        gs = torch.Generator().manual_seed(1000003 * b + ctx)
        rows = torch.randperm(CAP, generator=gs)[:b]
        cache[key] = {"src": torch.empty((1, CAP, 2, COLS), dtype=torch.int32).pin_memory(),
                      "copy_idx": rows.to(torch.int32).pin_memory(),
                      "scale": torch.tensor([64], dtype=torch.int32).pin_memory(),
                      "kv_off": torch.tensor([1], dtype=torch.int32).pin_memory()}
    host = cache[key]
    g = torch.Generator().manual_seed(seed)
    src = torch.randint(-1, 4000, (1, CAP, 2, COLS), generator=g, dtype=torch.int32)
    for r in host["copy_idx"].tolist():
        nblk = int(torch.randint(1, used + 1, (1,), generator=g))  # ragged: each row <= max
        src[0, r, 0, :nblk] = torch.randint(0, 4000, (nblk,), generator=g, dtype=torch.int32)
        src[0, r, 0, nblk:] = -1
    torch.cuda.synchronize()  # never refill the pinned table under an in-flight reader
    host["src"].copy_(src)
    dst = torch.randint(0, 4000, (1, DST_ROWS, 2, COLS), generator=g, dtype=torch.int32).cuda()
    # host inputs live in a plain dict: the harness clones top-level tensors, and a clone of a pinned CPU tensor is
    # not pinned (the kernels need real pinned memory, as in the engine)
    return {"host": host, "dst": dst, "dst0": dst.clone(), "max_blocks": used}


def reference(i, state):
    h = i["host"]
    src, idx = h["src"], h["copy_idx"].long()
    k = src[:, idx, 0, :].long()                     # [1, b, COLS]
    sc, off = int(h["scale"][0]), int(h["kv_off"][0])
    bad = k == -1
    kd = torch.where(bad, 0, k * sc)
    vd = torch.where(bad, 0, k * sc + off)
    return torch.stack([kd, vd], dim=2).to(torch.int32).cuda()   # [1, b, 2, COLS]


def check(out, ref, inputs, state):
    b, mb = ref.shape[1], inputs["max_blocks"]
    got = out[:, :b, :, :mb]
    n = int((got != ref[:, :, :, :mb]).sum())
    rest = int((out[:, b:] != inputs["dst0"][:, b:]).sum())
    if n or rest:
        return False, f"{n} mismatches in the bounded region, {rest} changed rows beyond num_seqs"
    return True, "bit-exact on dst[:, :num_seqs, :, :max_blocks]"


def cost(s):
    mb = math.ceil(s["ctx"] / PAGE)
    return {"flops": 0, "bytes": s["b"] * mb * 4 * 3}
