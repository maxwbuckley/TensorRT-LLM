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
# Vendored from ApertusBench origin/agent/codex-fusion@2109d09010:agents/task11/vendor/kbench/problems/gemm_c12w/native.py
"""Original bf16 F.linear control; explicit fp32 accumulation, no TF32."""
import torch
import torch.nn.functional as F
def kernel_fn(inputs):
    previous=(torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction,
              torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction_split_k)
    tf32=torch.backends.cuda.matmul.allow_tf32
    try:
        torch.backends.cuda.matmul.allow_tf32=False
        torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction=(False,True)
        return F.linear(inputs['x'],inputs['w'])
    finally:
        torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction=previous
        torch.backends.cuda.matmul.allow_tf32=tf32
