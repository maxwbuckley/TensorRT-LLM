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
"""Correctness half of ApertusBench's kbench runner for one vendored attn problem.

    python run_problem.py <problem> <kernel file> [--shapes]

<problem> is a directory next to this file (problem.py + its reference siblings);
<kernel file> is relative to the package's kernels/attn/<problem>/ or absolute.
For every TEST (and SHAPE with --shapes) the kernel is captured in a CUDA graph on
one input, replayed on a second input and checked against the problem's reference,
as kbench's run_tests() does. Prints one JSON line per case and a final
``VERDICT PASS`` / ``VERDICT FAIL`` line.
"""

import argparse
import importlib.util
import json
import sys
from pathlib import Path

import torch

from tensorrt_llm._torch.models.apertus_opt import _jit
from tensorrt_llm._torch.models.apertus_opt.paths import KERNELS_DIR

HERE = Path(__file__).resolve().parent


def _module(name, path):
    spec = importlib.util.spec_from_loader(name, loader=None, origin=str(path))
    module = importlib.util.module_from_spec(spec)
    module.__file__ = str(path)
    sys.modules[name] = module
    exec(compile(Path(path).read_text(), str(path), "exec"), module.__dict__)
    return module


def capture(fn, inputs, warmup=3):
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        for _ in range(warmup):
            fn(inputs)
    torch.cuda.current_stream().wait_stream(stream)
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        out = fn(inputs)
    torch.cuda.synchronize()
    return graph, out


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("problem")
    parser.add_argument("kernel")
    parser.add_argument("--shapes", action="store_true", help="also check every timed SHAPE")
    parser.add_argument("--seed", type=int, default=1234)
    args = parser.parse_args()
    _jit.install_kbench_alias()
    problem = _module(f"attn_problem_{args.problem}", HERE / args.problem / "problem.py")
    kpath = Path(args.kernel)
    if not kpath.is_absolute():
        kpath = KERNELS_DIR / "attn" / args.problem / kpath
    kernel = _module(f"attn_kernel_{kpath.stem}", kpath)
    state = problem.setup() if hasattr(problem, "setup") else None
    if hasattr(kernel, "prepare"):
        kernel.prepare(state)
    cases = list(problem.TESTS) + (list(problem.SHAPES) if args.shapes else [])
    ok_all = True
    for i, case in enumerate(cases):
        cap_in = problem.make_inputs(case, args.seed + 7919 * i, state)
        chk_in = problem.make_inputs(case, args.seed + 7919 * i + 1, state)
        ref = problem.reference(chk_in, state)
        inputs = {k: (v.clone() if isinstance(v, torch.Tensor) else v) for k, v in cap_in.items()}
        graph, out = capture(kernel.kernel_fn, inputs)
        for k, v in chk_in.items():
            if isinstance(v, torch.Tensor):
                inputs[k].copy_(v, non_blocking=True)
        graph.replay()
        torch.cuda.synchronize()
        ok, msg = problem.check(out, ref, chk_in, state)
        ok_all &= bool(ok)
        print(json.dumps({"case": case["name"], "ok": bool(ok), "msg": str(msg)}), flush=True)
        del cap_in, chk_in, ref, inputs, graph, out
        torch.cuda.empty_cache()
    print("VERDICT", "PASS" if ok_all else "FAIL", flush=True)
    return 0 if ok_all else 1


if __name__ == "__main__":
    sys.exit(main())
