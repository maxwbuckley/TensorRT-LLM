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
# Vendored from ApertusBench origin/agent/codex-fusion:apertus_bench/inject/fusion_source.py (sha256 775ba2e97a55).
"""Load the exact promoted fusion sources, with build disabled at runtime."""
import hashlib
import importlib.util
from pathlib import Path
from unittest.mock import patch

PINS = {
    "qk_pack": ("packed_best.py", "81571d45b02a30c96ce289b201c50b4de11c7b4a64cfaefd9cead8b1c0e9342e"),
    "up_xielu": ("lut_stage3.py", "718092bfebbab8ee3c3cdc2f3bb35b0abd6345f5fdc670f2bb270c1a868eb315"),
}


def require_trt_build():
    # vendored: the checkout check is replaced by a version check (the experiments ran against v1.4.0rc1 + xIELU)
    import tensorrt_llm
    if tensorrt_llm.__version__ != "1.4.0rc1":
        raise RuntimeError(f"Fusion injections were validated on TensorRT-LLM 1.4.0rc1, not {tensorrt_llm.__version__}")


def load(problem, *, prebuild=False):
    import kbench.cuda as cuda
    filename, digest = PINS[problem]
    from ._attn_paths import ROOT as _ROOT  # vendored: kbench/problems/... -> kernels/attn/...
    path = _ROOT / "kbench/problems" / problem / filename
    if hashlib.sha256(path.read_bytes()).hexdigest() != digest:
        raise RuntimeError(f"Validated {problem} source changed; revalidate before changing pin")
    spec = importlib.util.spec_from_file_location(f"apertus_injected_{problem}", path)
    module = importlib.util.module_from_spec(spec)
    with patch.object(cuda, "load", cuda.load if prebuild else cuda.load_cached):
        spec.loader.exec_module(module)
    return module
