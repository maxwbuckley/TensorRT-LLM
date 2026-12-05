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
# Vendored from ApertusBench 3a56c9438365:apertus_bench/inject/fusion_source.py
"""Load the exact promoted fusion sources, with build disabled at runtime."""
import hashlib
import importlib.util

from ._v8_common import PROBLEMS, kernel_loader

PINS = {
    "qk_pack": ("packed_best.py", "7369afe93f95fa320602dc44afe56408dbca1d316c19df39e2645bf3455e8d73"),
    "up_xielu": ("lut_stage3.py", "0e80137704c0a33751694d1ed3a4d39286c7e6abbbf595981e050c0a21dd3eb9"),
}


def require_trt_build():
    """The kernels compile against this checkout's cpp/ headers (paths.trt_cpp_dir()),
    the same tree tensorrt_llm runs from, so there is nothing left to check."""


def load(problem, *, prebuild=False):
    filename, digest = PINS[problem]
    path = PROBLEMS / problem / filename
    if hashlib.sha256(path.read_bytes()).hexdigest() != digest:
        raise RuntimeError(f"Validated {problem} source changed; revalidate before changing pin")
    spec = importlib.util.spec_from_file_location(f"apertus_injected_{problem}", path)
    module = importlib.util.module_from_spec(spec)
    with kernel_loader(prebuild):
        spec.loader.exec_module(module)
    return module
