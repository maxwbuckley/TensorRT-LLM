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
"""In-engine smoke test of an attn feature: build the LLM from one of the shipped
configs (plans/attn/*.yaml), greedy-generate 64 tokens for a few prompts and record
the tokens and the feature's status.

    python smoke.py <feature|stock> <config yaml name|none> <out.json> [--mp]

``stock`` runs without any Apertus optimization. With the worker in this process
(the default here) the feature's ``assert_ready(require_hits=True)`` and
``status()`` are checked after generation; ``--mp`` runs the worker in its own
process, as a user would (tokens only).
"""

import json
import os
import sys
import time
from pathlib import Path

PROMPTS = [
    "The capital of Switzerland is",
    "Write a short poem about the Alps in winter.",
    "Explain in two sentences why the sky is blue.",
    "def fibonacci(n):\n    \"\"\"Return the n-th Fibonacci number.\"\"\"\n",
]


def main():
    feature, config, out = sys.argv[1], sys.argv[2], Path(sys.argv[3])
    multiprocess = "--mp" in sys.argv[4:]
    for key in [k for k in os.environ if k.startswith(("TRTLLM_APERTUS_OPT", "TRTLLM_APERTUS_INJECT", "APERTUS_"))]:
        os.environ.pop(key)
    if feature != "stock":
        os.environ["TRTLLM_APERTUS_OPT"] = feature
    if not multiprocess:
        os.environ["TLLM_WORKER_USE_SINGLE_PROCESS"] = "1"
    import yaml

    from tensorrt_llm import LLM, SamplingParams
    from tensorrt_llm._torch.models.apertus_opt.paths import PLANS_DIR

    kwargs = {}
    if config != "none":
        kwargs = yaml.safe_load((PLANS_DIR / "attn" / config).read_text())
    model = os.path.expanduser(os.environ.get("APERTUS_MODEL", "~/models/swiss-ai/Apertus-v1.5-8B"))
    t0 = time.time()
    llm = LLM(model=model, **kwargs)
    build_s = time.time() - t0
    sp = SamplingParams(max_tokens=64, temperature=0, ignore_eos=True)
    outputs = llm.generate(PROMPTS, sampling_params=sp, use_tqdm=False)
    result = {"feature": feature, "config": config, "multiprocess": multiprocess, "build_s": round(build_s, 1),
              "tokens": [list(o.outputs[0].token_ids) for o in outputs],
              "texts": [o.outputs[0].text for o in outputs]}
    if feature != "stock" and not multiprocess:
        from tensorrt_llm._torch.models import apertus_opt

        result["active_entries"] = list(apertus_opt.active_entries())
        try:
            apertus_opt.assert_ready(require_hits=True)
            result["assert_ready_hits"] = "ok"
        except Exception as error:  # report, the test decides
            result["assert_ready_hits"] = f"{type(error).__name__}: {error}"
        result["status"] = apertus_opt.status()
    llm.shutdown()
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, default=str, indent=1))
    print(json.dumps({k: v for k, v in result.items() if k not in ("status", "tokens")}, default=str)[:2000])
    os._exit(0)


if __name__ == "__main__":
    main()
