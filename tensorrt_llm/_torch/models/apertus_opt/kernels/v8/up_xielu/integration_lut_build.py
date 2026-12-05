"""CPU build/import and CPU fake-dispatch check of the actual proposed LUT patch.

Uses the owner's CUTLASS 4.4.2 dependency, rather than FlashInfer's 4.5 headers.
No GPU operation is executed on import. Runtime GPU verification is a separate
kbench candidate (up_xielu/patch_lut128.py).
"""
from pathlib import Path
import hashlib
from kbench import cuda
import torch

ROOT=Path('/mnt/drive2/trtllm-build')
patch=Path(__file__).resolve().parent/'integration_lut.patch'
if not patch.exists(): patch=Path(__file__).resolve().parents[1]/'patches/apertus-up-xielu-lut.patch'
files={}
current=None
for line in patch.read_text().splitlines():
    if line.startswith('diff --git '):
        current=line.split(' b/',1)[1]
        files[current]=[]
    elif line.startswith('+') and not line.startswith('+++'):
        files[current].append(line[1:])
cu='\n'.join(files['cpp/tensorrt_llm/kernels/apertusUpXieluLut.cu'])
cpp='\n'.join(files['cpp/tensorrt_llm/thop/apertusUpXieluLutOp.cpp'])
wrapper=r'''
torch::Tensor patch_adapter(torch::Tensor x,torch::Tensor w,torch::Tensor lut) {
 return tensorrt_llm::torch_ext::apertusUpXieluLut(x,w,lut);
}
'''
headers=ROOT/'cpp/build/_deps/cutlass-src/include'
version_hash=hashlib.sha256((headers/'cutlass/version.h').read_bytes()).hexdigest()
source='#include <torch/extension.h>\n'+cu+'\n'+cpp+'\n'+wrapper+'\n// CUTLASS version hash '+version_hash
ext=cuda.load('apertus_lut_patch',source,
              'torch::Tensor patch_adapter(torch::Tensor,torch::Tensor,torch::Tensor);',
              ['patch_adapter'],extra_cuda_cflags=[f'-I{ROOT}/cpp',f'-I{ROOT}/cpp/include',
                                                  f'-I{headers}','-DENABLE_BF16=1'])
if not torch._C._dispatch_has_kernel_for_dispatch_key('trtllm::apertus_up_xielu_lut','Meta'):
    exec('\n'.join(files['tensorrt_llm/_torch/custom_ops/__init__.py']),{'torch':torch})
from torch._subclasses.fake_tensor import FakeTensorMode
with FakeTensorMode():
    x=torch.empty((1024,4096),device='cpu',dtype=torch.bfloat16)
    w=torch.empty((21504,4096),device='cpu',dtype=torch.bfloat16)
    table=torch.empty((65536,),device='cpu',dtype=torch.bfloat16)
    out=torch.ops.trtllm.apertus_up_xielu_lut(x,w,table)
    assert out.shape==(1024,21504) and out.dtype==x.dtype and out.device==x.device


def kernel_fn(inputs):
    raise RuntimeError('CPU-only build probe; submit up_xielu/patch_lut128.py instead')
