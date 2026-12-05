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
"""Content-addressed JIT loading for the vendored Apertus kernels.

The vendored kernel sources call ``cuda.load(...)`` or ``cuda.load_cached(...)``
through ``from kbench import cuda``. :func:`install_kbench_alias` registers this
module as ``kbench.cuda`` so those sources run unchanged.

An extension's name is ``<prefix>_<sha256(sources, functions, flags, arch)[:12]>``,
so an unchanged source is never rebuilt and variants load side by side.
``load_cached`` imports the exact ``.so`` if present. If it is missing, it builds
it when ``TRTLLM_APERTUS_JIT_BUILD`` is ``1`` (the default) and raises otherwise,
so a production-like run can require prebuilt kernels.

Environment:
- ``TRTLLM_APERTUS_EXT_DIR``: where extensions are built; falls back to
  ``TORCH_EXTENSIONS_DIR``, then ``~/.cache/tensorrt_llm/apertus_opt``.
- ``TORCH_CUDA_ARCH_LIST``: defaults to ``12.0a`` (SM120).
"""

from __future__ import annotations

import hashlib
import importlib.util
import os
import sys
import sysconfig
import types
from pathlib import Path

_DEFAULT_ARCH = "12.0a"

BASE_CUDA_FLAGS = [
    "-O3",
    "-std=c++20",
    "-lineinfo",
    "-Xcompiler=-fvisibility=hidden",
    # torch's extension builder disables half/bf16 implicit conversions and
    # operators; TRT-LLM's build does not, so kernels copied from TRT-LLM need
    # them back to compile unchanged.
    "-U__CUDA_NO_HALF_OPERATORS__",
    "-U__CUDA_NO_HALF_CONVERSIONS__",
    "-U__CUDA_NO_HALF2_OPERATORS__",
    "-U__CUDA_NO_BFLOAT16_OPERATORS__",
    "-U__CUDA_NO_BFLOAT16_CONVERSIONS__",
    "-U__CUDA_NO_BFLOAT162_OPERATORS__",
]
BASE_CXX_FLAGS = ["-O3", "-std=c++20", "-fvisibility=hidden"]


def extension_dir() -> Path:
    raw = os.environ.get("TRTLLM_APERTUS_EXT_DIR") or os.environ.get("TORCH_EXTENSIONS_DIR")
    path = Path(raw) if raw else Path.home() / ".cache" / "tensorrt_llm" / "apertus_opt"
    path.mkdir(parents=True, exist_ok=True)
    return path


def _arch() -> str:
    return os.environ.get("TORCH_CUDA_ARCH_LIST") or _DEFAULT_ARCH


def _name(prefix, cuda_src, cpp_src, functions, cuda_flags) -> str:
    key = "\0".join([cuda_src, cpp_src, ",".join(functions), " ".join(cuda_flags), _arch()])
    return f"{prefix}_{hashlib.sha256(key.encode()).hexdigest()[:12]}"


def load(
    prefix: str,
    cuda_src: str,
    cpp_src: str,
    functions: list[str],
    extra_cuda_cflags: list[str] | None = None,
    verbose: bool = False,
):
    """Build (or reuse) and import an extension."""
    return _build(prefix, cuda_src, cpp_src, functions, extra_cuda_cflags, verbose)


def _build(prefix, cuda_src, cpp_src, functions, extra_cuda_cflags, verbose):
    # Vendored loaders temporarily rebind ``cuda.load`` to ``load_cached``;
    # ``load_cached`` builds through this function, not the module attribute,
    # so a cache miss cannot recurse.
    from torch.utils.cpp_extension import load_inline

    cuda_flags = BASE_CUDA_FLAGS + list(extra_cuda_cflags or [])
    name = _name(prefix, cuda_src, cpp_src, functions, cuda_flags)
    if name in sys.modules:
        return sys.modules[name]
    build_dir = extension_dir() / name
    build_dir.mkdir(parents=True, exist_ok=True)
    previous_arch = os.environ.get("TORCH_CUDA_ARCH_LIST")
    os.environ["TORCH_CUDA_ARCH_LIST"] = _arch()
    try:
        module = load_inline(
            name=name,
            cpp_sources=cpp_src,
            cuda_sources=cuda_src,
            functions=functions,
            extra_cuda_cflags=cuda_flags,
            extra_cflags=BASE_CXX_FLAGS,
            build_directory=str(build_dir),
            verbose=verbose,
        )
    finally:
        if previous_arch is None:
            os.environ.pop("TORCH_CUDA_ARCH_LIST", None)
        else:
            os.environ["TORCH_CUDA_ARCH_LIST"] = previous_arch
    sys.modules[name] = module
    return module


def load_cached(
    prefix: str,
    cuda_src: str,
    cpp_src: str,
    functions: list[str],
    extra_cuda_cflags: list[str] | None = None,
    verbose: bool = False,
):
    """Import the exact content-addressed ``.so``, building it only if allowed."""
    cuda_flags = BASE_CUDA_FLAGS + list(extra_cuda_cflags or [])
    name = _name(prefix, cuda_src, cpp_src, functions, cuda_flags)
    if name in sys.modules:
        return sys.modules[name]
    directory = extension_dir() / name
    suffixes = (sysconfig.get_config_var("EXT_SUFFIX"), ".so")
    path = next(
        (directory / (name + s) for s in suffixes if s and (directory / (name + s)).is_file()),
        None,
    )
    if path is None:
        if os.environ.get("TRTLLM_APERTUS_JIT_BUILD", "1") != "1":
            raise RuntimeError(
                f"Missing prebuilt Apertus kernel {name} in {directory}; run "
                "`python -m tensorrt_llm._torch.models.apertus_opt prebuild` or set "
                "TRTLLM_APERTUS_JIT_BUILD=1"
            )
        return _build(prefix, cuda_src, cpp_src, functions, extra_cuda_cflags, verbose)
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    sys.modules[name] = module
    return module


def install_kbench_alias() -> None:
    """Expose this module as ``kbench.cuda`` for the vendored kernel sources."""
    existing = sys.modules.get("kbench")
    if existing is not None and getattr(existing, "__apertus_opt_alias__", False):
        return
    if existing is not None:
        raise RuntimeError(
            "A real `kbench` package is importable in this process; the vendored "
            "Apertus kernels need `kbench.cuda` to resolve to apertus_opt._jit"
        )
    package = types.ModuleType("kbench")
    package.__path__ = []
    package.__apertus_opt_alias__ = True
    package.cuda = sys.modules[__name__]
    sys.modules["kbench"] = package
    sys.modules["kbench.cuda"] = sys.modules[__name__]
