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
# Vendored from ApertusBench origin/agent/codex-fusion@2109d09010:agents/task11/vendor/kbench/problems/gemm_c12w_newdecode_16c455eb26e6/v7.py
"""Exact frozen V7 actual caller policy; independently qualified control."""
import importlib.util
from pathlib import Path
import torch
_p=Path(__file__).resolve().parent
if not (_p/'v7').exists():_p=_p.parent/'problem'
_spec=importlib.util.spec_from_file_location(__name__+'_v7',_p/'v7/selected.py')
_impl=importlib.util.module_from_spec(_spec);_spec.loader.exec_module(_impl)
def prepare(state):_impl.prepare(dict(state,problem_dir=str(_p/'v7')))
def kernel_fn(inputs):
 old=(torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction,torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction_split_k)
 tf32=torch.backends.cuda.matmul.allow_tf32
 try:
  torch.backends.cuda.matmul.allow_tf32=False
  torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction=(True,True)
  return _impl.kernel_fn(inputs)
 finally:
  torch.backends.cuda.matmul.allow_tf32=tf32
  torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction=old
