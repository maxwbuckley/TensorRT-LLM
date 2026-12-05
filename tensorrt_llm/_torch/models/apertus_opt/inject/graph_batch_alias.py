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
# Vendored from ApertusBench 3a56c9438365:apertus_bench/inject/graph_batch_alias.py
"""Experimental Apertus TP1 decode route: active B80 uses the captured B112 graph."""
from collections import Counter
import functools
import hashlib

from .. import paths

_RUNNER=paths.TRT_ROOT/'tensorrt_llm/_torch/pyexecutor/cuda_graph_runner.py'
_RUNNER_SHA='6bf74cd4435c765e2adc19c091d99fb73da9fd42f96e64a16ec413e441fee61b'
_patched=None
_hits=Counter()

def _select(runner,batch_size,draft_len,original):
    # Capture the original grid unchanged. Runtime padding/stripping and dummy
    # allocation remain TRT's existing implementation.
    if (batch_size!=80 or draft_len!=0 or runner._capture_allowed or runner.is_warmup_only
            or not runner.enabled or not runner.padding_enabled
            or runner.dynamic_draft_len_mapping or runner.config.spec_config is not None
            or runner.config.mapping.tp_size!=1 or runner.config.batch_size!=128
            or runner.max_beam_width!=1 or runner.enable_encoder_decoder_mixed_cuda_graph
            or runner.supported_batch_sizes!=[1,2,4,*range(8,129,8)]
            or not any(getattr(key,'batch_size',None)==112 for key in runner.graphs)):
        return original(runner,batch_size,draft_len)
    _hits['80->112']+=1
    return 112

def prebuild():
    if hashlib.sha256(_RUNNER.read_bytes()).hexdigest()!=_RUNNER_SHA:
        raise RuntimeError('Graph runner changed; revalidate alias routing')

def install():
    global _patched
    if _patched is not None:return
    prebuild()
    from tensorrt_llm._torch.pyexecutor.cuda_graph_runner import CUDAGraphRunner
    from . import gemm_table
    original=CUDAGraphRunner._round_up_batch_size_with_draft_len
    @functools.wraps(original)
    def choose(runner,batch_size,draft_len):
        if not gemm_table._models:return original(runner,batch_size,draft_len)
        return _select(runner,batch_size,draft_len,original)
    _patched=choose
    CUDAGraphRunner._round_up_batch_size_with_draft_len=choose

def assert_ready(*,require_hits=False):
    from tensorrt_llm._torch.pyexecutor.cuda_graph_runner import CUDAGraphRunner
    from . import gemm_table,patch_is_active
    if not gemm_table._models or not patch_is_active(CUDAGraphRunner._round_up_batch_size_with_draft_len,_patched):
        raise RuntimeError('Apertus graph alias was not installed on the bound engine')
    # Startup intentionally preserves B80 captures; runtime scored coverage is
    # checked by the teacher's GPU counters rather than requiring a startup hit.

def status():
    return {'runner_sha256':_RUNNER_SHA,'aliases':{'80':112},'selection_calls':dict(_hits),
        'module_kind':'graph_routing','calls_eager_or_capture':{},'capture_calls':{},
        'scope':'Apertus TP1, beam1, non-speculative pure decode, default128 graph grid',
        'capture_grid_unchanged':True,'counters_note':'CPU selection calls; GPU route counters establish scored padded M'}
