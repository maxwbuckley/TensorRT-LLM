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
"""The measured v8 / v8mixed Apertus stacks (see README-v8.md)."""

from __future__ import annotations

import importlib

from .. import _ENTRY_PACKAGE, _active, Feature, register

# Install order of the measured recipe (ApertusBench task9 acceptance.json); each later
# entry wraps the earlier ones, so the order fixes the dispatch order.
V8_ENTRIES = ("gemm_stack_v7", "qk_norm_packed", "up_xielu_lut", "xqa_qkr", "blkoff_bounded")
V8_ENV = {"APERTUS_QKR_ALL": "1", "TRTLLM_XIELU_CUDA": "1"}
MIXED_GUARD = "mixed_short_native"


def install_mixed_guard() -> None:
    """Install the mixed-route guard after every entry (it must wrap the whole Linear
    chain) and before the model is built; reported by status() like an entry."""
    if MIXED_GUARD in _active:
        return
    module = importlib.import_module(f"{_ENTRY_PACKAGE}.{MIXED_GUARD}")
    module.install()
    _active[MIXED_GUARD] = module


register(
    Feature(
        name="v8mixed",
        description=(
            "Measured Apertus v8 stack (GEMM routes v7/v6/v5, lm_head graph routes, B80->B112 "
            "graph alias, FA2 prefill, packed QK norm, up+xIELU LUT GEMM, fused XQA decode, "
            "bounded block-table upload) plus the mixed-route guard: short (<=2 request, "
            "<=128 token) mixed prefill+decode steps run stock linears and attention"
        ),
        entries=V8_ENTRIES,
        env_defaults=dict(V8_ENV),
        conflicts=("v8",),
        post_install=install_mixed_guard,
    )
)

register(
    Feature(
        name="v8",
        description="The v8mixed stack without the mixed-route guard",
        entries=V8_ENTRIES,
        env_defaults=dict(V8_ENV),
        conflicts=("v8mixed",),
    )
)
