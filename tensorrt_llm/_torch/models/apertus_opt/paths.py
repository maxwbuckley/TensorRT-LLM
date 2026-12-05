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
"""Locations the vendored Apertus code reads from, replacing the absolute
`/mnt/drive2/...` paths of the original ApertusBench experiments."""

from __future__ import annotations

import os
from pathlib import Path

PACKAGE_DIR = Path(__file__).resolve().parent
# Mirrors ApertusBench's `kbench/problems/<problem>/...` layout.
KERNELS_DIR = PACKAGE_DIR / "kernels"
# Frozen routing plans and decision records (ApertusBench `agents/...`).
PLANS_DIR = PACKAGE_DIR / "plans"
# Repository root of this TensorRT-LLM checkout.
TRT_ROOT = PACKAGE_DIR.parents[3]


def trt_cpp_dir() -> Path:
    """The checkout's `cpp/` tree; some kernels compile TRT-LLM sources (XQA) or
    include its headers, so they need a source checkout, not a wheel."""
    path = Path(os.environ.get("TRTLLM_APERTUS_TRT_CPP", TRT_ROOT / "cpp"))
    if not (path / "include" / "tensorrt_llm").is_dir():
        raise RuntimeError(
            f"{path} is not a TensorRT-LLM cpp/ tree; these Apertus kernels need a "
            "source checkout (set TRTLLM_APERTUS_TRT_CPP)"
        )
    return path


def trt_cutlass_include() -> Path:
    """CUTLASS headers TRT-LLM was built with (`cpp/build/_deps/cutlass-src`)."""
    raw = os.environ.get("TRTLLM_APERTUS_CUTLASS_INCLUDE")
    path = Path(raw) if raw else trt_cpp_dir() / "build" / "_deps" / "cutlass-src" / "include"
    if not (path / "cutlass" / "version.h").is_file():
        raise RuntimeError(
            f"No CUTLASS headers at {path}; build TRT-LLM's C++ once or set "
            "TRTLLM_APERTUS_CUTLASS_INCLUDE"
        )
    return path


def flashinfer_cutlass_include() -> Path:
    """CUTLASS headers bundled with the installed FlashInfer package."""
    import flashinfer

    path = Path(flashinfer.__file__).resolve().parent / "data" / "cutlass" / "include"
    if not path.is_dir():
        raise RuntimeError(f"FlashInfer has no bundled CUTLASS headers at {path}")
    return path
