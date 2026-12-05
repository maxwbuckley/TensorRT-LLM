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
# Vendored from ApertusBench origin/main:agents/patches/sa-draft-stride/repro_sa_draft_stride.py (sha256 0182f6a73606).
"""Minimal repro: SuffixAutomatonManager returns other requests' drafts when the draft length
is smaller than the draft workspace width (e.g. under a draft_len_schedule).

Stock TensorRT-LLM only; no model. Two requests whose contexts repeat a known pattern, so the
correct draft for each is known. Run the same extend() twice:
  A) fresh manager, workspace allocated at k=4, extend at k=4      (control)
  B) manager whose workspace was first allocated at k=6, extend at k=4  (what a schedule does)
Expected: identical drafts. Actual (bug): row 0 correct, row 1 wrong in B.
"""
import json
import sys

import torch

import tensorrt_llm
from tensorrt_llm._torch.speculative.suffix_automaton import SAConfig, SuffixAutomatonManager

P0 = list(range(100, 112))  # request 0's pattern
P1 = list(range(200, 212))  # request 1's pattern
CTX = {0: P0 + P0[:6], 1: P1 + P1[:6]}  # pattern, then its first 6 tokens again
NEXT = {0: P0[6], 1: P1[6]}  # the accepted token continues the repeat
K = 4
EXPECTED = {0: P0[7:7 + K], 1: P1[7:7 + K]}


def run(first_k, method="extend", fix=False):
    m = SuffixAutomatonManager(SAConfig(max_seq_len=1024, max_slots=16), max_num_requests=16)
    try:
        ids = [0, 1]
        for r in ids:
            m.add_request(r, CTX[r])
        if first_k != K:
            m.prepare(ids, first_k)  # allocates the draft workspace at width first_k
        m.prepare(ids, K)
        acc = torch.zeros((2, K + 1), dtype=torch.int32, device="cuda")
        acc[0, 0], acc[1, 0] = NEXT[0], NEXT[1]
        nacc = torch.ones(2, dtype=torch.int32, device="cuda")
        full = m._gpu_draft_tokens
        if fix:  # the proposed fix: a contiguous [N, K] view of the same storage
            m._gpu_draft_tokens = full.view(-1)[: (full.numel() // K) * K].view(-1, K)
        fn = getattr(m, method)
        out = fn(ids, acc, nacc, K)
        match_len, drafts = out[0], out[1]
        torch.cuda.synchronize()
        return {"workspace": list(full.shape), "view_contiguous": drafts.is_contiguous(),
                "match_len": match_len[:2].tolist(), "drafts": drafts[:2, :K].tolist()}
    finally:
        m.shutdown()


def main():
    res = {"tensorrt_llm": tensorrt_llm.__version__, "torch": torch.__version__,
           "gpu": torch.cuda.get_device_name(), "expected": [EXPECTED[0], EXPECTED[1]]}
    for method in ("extend", "extend_ngram"):
        if not hasattr(SuffixAutomatonManager, method):
            continue
        for name, kw in (("A_control_width4", dict(first_k=4)),
                         ("B_width6_k4", dict(first_k=6)),
                         ("C_width6_k4_fixed", dict(first_k=6, fix=True))):
            try:
                r = run(method=method, **kw)
                r["ok"] = r["drafts"] == [EXPECTED[0], EXPECTED[1]]
            except Exception as e:  # e.g. a method needing other args
                r = {"error": repr(e)}
            res[f"{method}:{name}"] = r
    print(json.dumps(res, indent=1))
    bug = res.get("extend:B_width6_k4", {}).get("ok") is False
    print("BUG REPRODUCED" if bug else "not reproduced")
    sys.exit(0)


if __name__ == "__main__":
    main()
