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
# Vendored from ApertusBench origin/agent/codex-fusion@2109d09010:agents/c12w/trt_adapter.py
"""Opt-in post-load c12w replacement for a source-qualified frozen V6 release.

This module installs nothing on import. A completed full operator decision and
queued shared-scratch replay proof are required before install(). TRT-LLM source
is untouched; ModelLoader.load is wrapped after V6 installation, before loading
an engine. The resulting memory receipt is taken before KV-cache allocation.
"""
import functools
import hashlib
import importlib.util
import json
from pathlib import Path
import sys
import weakref

# load_plan/prebuild/install below read ApertusBench kbench job receipts and
# are not used by this port; only eligible_model() is called.
ROOT=Path(__file__).resolve().parents[2]
PROJECTIONS={'qkv':(6144,4096),'o':(4096,4096),'up':(21504,4096),'down':(4096,21504),'head':(131072,4096)}
KEYS={(m,n,k) for m in (1,2,4,8,16) for n,k in PROJECTIONS.values()}
RUNTIME_FILES=('agents/c12w/archive.py','agents/c12w/replacement.py','agents/c12w/cuda_backend.py',
    'agents/c12w/prefill.py','agents/c12w/trt_adapter.py','kbench/problems/decode_c12w_mma/decode_linear.py')
_state={};_models=weakref.WeakSet()


def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def patch_active(current,target):
    while current is not None:
        if current is target:return True
        current=getattr(current,'__wrapped__',None)
    return False


def load_plan(path):
    from kbench import queue
    from agents.c12w.archive import EXPECTED_MANIFEST_SHA256
    plan=json.loads(Path(path).read_text())
    if plan.get('schema')!='c12w-replacement-qualified-v1' or not plan.get('operator_complete'):
        raise RuntimeError('c12w requires a completed full operator qualification')
    if plan.get('archive_manifest_sha256')!=EXPECTED_MANIFEST_SHA256:
        raise RuntimeError('c12w model archive differs from the all-tensor proof')
    files=plan['source_sha256']
    for name in (*RUNTIME_FILES,plan['kernel_file']):
        p=ROOT/name
        if Path(name).is_absolute() or '..' in Path(name).parts or name not in files or sha(p)!=files[name]:
            raise RuntimeError('c12w frozen runtime/kernel source changed: '+name)
    for name,expected in files.items():
        if Path(name).is_absolute() or '..' in Path(name).parts or sha(ROOT/name)!=expected:
            raise RuntimeError('c12w frozen source closure changed: '+name)
    if {tuple(key) for key in plan['direct_keys']}!=KEYS or len(plan['direct_keys'])!=25:
        raise RuntimeError('c12w initial release must qualify all25 M1/2/4/8/16 projection/head keys')
    job=plan['operator_job'];directory=queue.HOME/'jobs'/job
    if queue.state_of(job)!='done':raise RuntimeError('c12w full operator job is not done')
    result=json.loads((directory/'result.json').read_text());cand=plan['candidate_label']
    if result.get('problem')!='decode_c12w_mma' or result.get('failed') or result.get('checks_failed'):
        raise RuntimeError('c12w full operator job failed the strict problem')
    if result['decision']!={'ref':'native','cand':cand}:
        raise RuntimeError('c12w full decision must compare this composition with original native F.linear')
    if len(result['tests'].get(cand,[]))!=20 or not all(t['ok'] for t in result['tests'][cand]):
        raise RuntimeError('c12w full candidate did not pass every correctness-only case')
    shape_keys={(s['shape']['m'],s['shape']['n'],s['shape']['k']) for s in result['shapes']}
    if shape_keys!=KEYS:raise RuntimeError('c12w operator decision does not cover all25 keys')
    for shape in result['shapes']:
        gates=[c for c in shape['checks'] if c['kernel']==cand]
        if len(gates)<2 or not all(c['ok'] and c['msg']=='bit-exact vs original bf16 F.linear' for c in gates):
            raise RuntimeError('c12w requires unchanged exact native output checks with two fresh repeats')
        if len(shape['rounds'][cand])<20:raise RuntimeError('c12w screening is not a full decision')
    if result['scores'][f'{cand} vs native']['score_ci'][0]<=1.01:
        raise RuntimeError('c12w full composition has no confirmed aggregate win')
    helper=next(k for k in result['kernels'] if k['label']==cand)
    if helper['sha']!=files[plan['kernel_file']][:12] or sha(directory/'kernels'/f'{cand}.py')!=files[plan['kernel_file']]:
        raise RuntimeError('c12w full decision timed a different kernel file')
    for name,expected in plan['problem_sha256'].items():
        if sha(directory/'problem'/name)!=expected or sha(ROOT/'kbench/problems/decode_c12w_mma'/name)!=expected:
            raise RuntimeError('c12w problem changed since full decision: '+name)
    required_problem={'problem.py','codec.py','codec_rows.py','codec_mma.py','decode_linear.py','native.py','pack_bounded.py'}
    if not required_problem<=set(plan['problem_sha256']):raise RuntimeError('incomplete c12w problem source closure')
    runtime_job=plan['runtime_gpu_job'];runtime_dir=queue.HOME/'jobs'/runtime_job
    if queue.state_of(runtime_job)!='done':raise RuntimeError('c12w GPU replacement/replay proof is pending')
    execution=json.loads((runtime_dir/'result.json').read_text());proof=json.loads((runtime_dir/'script/replacement-gpu-proof.json').read_text())
    if execution.get('rc')!=0 or not proof.get('complete') or proof.get('cpu_only') is not False:
        raise RuntimeError('c12w GPU runtime proof failed')
    if proof['exact_output_checks']<9030 or proof['captured_graphs']<14 or proof['fresh_input_replays']<42:
        raise RuntimeError('incomplete c12w CUDA graph/fresh-input coverage')
    if proof.get('vector_strided_batched_native_layout_checks',0)<16:
        raise RuntimeError('c12w original vector/strided/batched caller coverage is missing')
    for name in ('agents/c12w/archive.py','agents/c12w/replacement.py','agents/c12w/cuda_backend.py',
                 'kbench/problems/decode_c12w_mma/decode_linear.py'):
        if proof['source_sha256'].get(name)!=files[name]:raise RuntimeError('GPU proof used different replacement code: '+name)
    prefill_job=plan['prefill_gpu_job'];prefill_dir=queue.HOME/'jobs'/prefill_job
    if queue.state_of(prefill_job)!='done':raise RuntimeError('c12w nested prefill CUDA replay proof is pending')
    execution=json.loads((prefill_dir/'result.json').read_text());proof=json.loads((prefill_dir/'script/prefill-gpu-proof.json').read_text())
    if execution.get('rc')!=0 or not proof.get('complete') or proof.get('cpu_only') is not False:
        raise RuntimeError('c12w nested prefill GPU proof failed')
    if proof['exact_chain_output_checks']<1920 or proof['captured_graphs']<12 or proof['fresh_input_replays']<36:
        raise RuntimeError('incomplete nested prefill shared-workspace replay proof')
    for name in ('agents/c12w/prefill.py','agents/c12w/replacement.py','agents/c12w/cuda_backend.py'):
        if proof['source_sha256'].get(name)!=files[name]:raise RuntimeError('GPU proof used different prefill code: '+name)
    return plan


def prebuild(plan_path):
    plan=load_plan(plan_path)
    from agents.c12w.cuda_backend import prebuild as decoder_prebuild
    decoder_prebuild()
    spec=importlib.util.spec_from_file_location('c12w_qualified_'+plan['source_sha256'][plan['kernel_file']][:16],ROOT/plan['kernel_file'])
    helper=importlib.util.module_from_spec(spec);sys.modules[spec.name]=helper;spec.loader.exec_module(helper)
    return plan,helper


def eligible_model(model):
    import torch
    from tensorrt_llm._torch.models.modeling_apertus import ApertusForCausalLM
    from tensorrt_llm._torch.modules.linear import UnquantizedLinearMethod
    if not isinstance(model,ApertusForCausalLM):raise RuntimeError('c12w replacement supports Apertus only')
    mapping=model.model_config.mapping;config=model.model_config.pretrained_config
    if any(getattr(mapping,name,1)!=1 for name in ('tp_size','pp_size','cp_size')) or mapping.enable_attention_dp:
        raise RuntimeError('c12w initial replacement requires TP1/PP1/CP1 without attention DP')
    if getattr(config,'tie_word_embeddings',False) or model.has_custom_lm_head or getattr(model.model_config,'lora_config',None) is not None:
        raise RuntimeError('c12w frozen replacement does not support tied/custom head or LoRA')
    if len(model.model.layers)!=32:raise RuntimeError('c12w archive expects32 decoder layers')
    modules=[('head',model.lm_head)]
    for layer in model.model.layers:
        modules.extend((op,module) for op,module in [('qkv',layer.self_attn.qkv_proj),('o',layer.self_attn.o_proj),('up',layer.mlp.up_proj),('down',layer.mlp.down_proj)])
    for op,module in modules:
        bad=(type(module.quant_method) is not UnquantizedLinearMethod or tuple(module.weight.shape)!=PROJECTIONS[op]
            or module.weight.dtype!=torch.bfloat16 or not module.weight.is_cuda or not module.weight.is_contiguous()
            or module.bias is not None or module.use_custom_cublas_mm or module.use_cute_dsl_bf16_gemm
            or getattr(module,'pre_quant_scale',None) is not None
            or getattr(module,'_locality_domain_weight_shards',None) is not None)
        if bad:raise RuntimeError('unsupported c12w loaded Linear layout/backend: '+op)


def install(plan_path,archive_root):
    if _state:raise RuntimeError('install c12w once per fresh engine process')
    plan,helper=prebuild(plan_path)
    import torch
    from apertus_bench.inject import gemm_stack_v6 as v6,up_xielu_lut
    from tensorrt_llm._torch.pyexecutor.model_loader import ModelLoader
    from tensorrt_llm._torch.modules.mlp import MLP
    from agents.c12w.archive import Archive
    from agents.c12w.cuda_backend import Backend
    from agents.c12w.replacement import replace
    from agents.c12w.prefill import wrap
    if not v6._state or v6._models:
        raise RuntimeError('install c12w after V6 installation and before build_llm')
    if up_xielu_lut._patched_forward is None or not patch_active(MLP.forward,up_xielu_lut._patched_forward):
        raise RuntimeError('install the complete V6/up_xielu_lut parent before c12w')
    archive=Archive(archive_root);original_load=ModelLoader.load;original_mlp=MLP.forward
    class PreparedBackend(Backend):
        def allocate_workspace(self,elements,device):
            scratch=super().allocate_workspace(elements,device)
            if hasattr(helper,'prepare'):
                state={'c12w_decode_scratch':scratch,'weights':{'largest':torch.empty((131072,4096),device='meta')},
                       'problem_dir':str(ROOT/'kbench/problems/decode_c12w_mma')}
                helper.prepare(state)
            return scratch
    @functools.wraps(original_load)
    def load(loader,*args,**kwargs):
        if _models:raise RuntimeError('c12w initial release requires one fresh engine per process')
        result=original_load(loader,*args,**kwargs);model=result[0];eligible_model(model)
        device=model.lm_head.weight.device
        def snapshot():
            torch.cuda.synchronize(device);free,total=torch.cuda.mem_get_info(device)
            return dict(allocated=torch.cuda.memory_allocated(device),reserved=torch.cuda.memory_reserved(device),driver_free=free,driver_total=total)
        before=snapshot()
        from torch.utils._python_dispatch import _disable_current_modes
        with _disable_current_modes(),torch.inference_mode():
            runtime=replace(model,archive,PreparedBackend({key:helper.kernel_fn for key in KEYS}))
        model._apertus_c12w_runtime=runtime;_models.add(runtime)
        import gc
        gc.collect();torch.cuda.empty_cache();after=snapshot()
        dense_bytes=archive.storage_plan()['bf16_projection_bytes'];status=runtime.status()
        expected=dense_bytes-status['packed_bytes']-status['workspace_bytes']
        runtime.model_memory=dict(before=before,after=after,expected_net_saving_bytes=expected,
            observed_allocated_saving_bytes=before['allocated']-after['allocated'],before_kv_allocation=True)
        print('c12w replacement memory '+json.dumps(runtime.model_memory),flush=True)
        if before['allocated']-after['allocated']<.9*expected:
            raise RuntimeError('dense BF16 copies remain or replacement consumed unexplained GPU storage')
        return result
    ModelLoader.load=load;MLP.forward=wrap(original_mlp)
    _state.update(load=load,mlp=MLP.forward,plan=plan)


def assert_ready():
    if not _state or not _models:raise RuntimeError('c12w never replaced a loaded model')
    from tensorrt_llm._torch.pyexecutor.model_loader import ModelLoader
    from tensorrt_llm._torch.modules.mlp import MLP
    if not patch_active(ModelLoader.load,_state['load']) or not patch_active(MLP.forward,_state['mlp']):
        raise RuntimeError('c12w load/prefill hook was overwritten')
    for runtime in _models:
        status=runtime.status()
        if status['modules']!=129 or not status['all_dense_parameters_released']:
            raise RuntimeError('c12w replacement is incomplete')
        if not KEYS<=set(runtime.captured_direct):raise RuntimeError('c12w did not capture every qualified small-M key')


def status():
    return dict(installed=bool(_state),models=[dict(runtime.status(),model_memory=runtime.model_memory) for runtime in _models],
        model_quality_accepted=False,operator_job=_state.get('plan',{}).get('operator_job'))
