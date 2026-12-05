"""CPU-compile the actual proposed TRT kernel and operator from the patch.

No TRT sources are edited and no GPU operations are called. This is a build
probe, not a benchmark candidate. Use kbench compile; never submit this file.
"""
from pathlib import Path
from kbench import cuda

patch=Path(__file__).resolve().parent/"integration_norm.patch"
if not patch.exists(): patch=Path(__file__).resolve().parents[1]/"patches/apertus-qk-pack.patch"
files={}
current=None
for line in patch.read_text().splitlines():
    if line.startswith("diff --git "):
        current=line.split(" b/",1)[1]
        files[current]=[]
    elif line.startswith("+") and not line.startswith("+++"):
        files[current].append(line[1:])
cu="\n".join(files["cpp/tensorrt_llm/kernels/apertusQKNormPacked.cu"])
cpp="\n".join(files["cpp/tensorrt_llm/thop/apertusQKNormPackedOp.cpp"])
wrapper=r'''
torch::Tensor patch_adapter(torch::Tensor x,torch::Tensor q,torch::Tensor k,double eps) {
 return tensorrt_llm::torch_ext::apertusQKNormPacked(x,q,k,eps);
}
'''
source="#include <torch/extension.h>\n"+cu+"\n"+cpp+"\n"+wrapper
ROOT=Path("/mnt/drive2/trtllm-build")
ext=cuda.load("apertus_pack_patch",source,
              "torch::Tensor patch_adapter(torch::Tensor,torch::Tensor,torch::Tensor,double);",
              ["patch_adapter"],extra_cuda_cflags=[f"-I{ROOT}/cpp",f"-I{ROOT}/cpp/include","-DENABLE_BF16=1"])

# Check the fake registration from the proposed Python diff using CPU fake
# tensors. This exercises dispatcher metadata only, with no CUDA tensors/context.
import torch
from torch._subclasses.fake_tensor import FakeTensorMode
fake_lines=files["tensorrt_llm/_torch/custom_ops/__init__.py"]
if not torch._C._dispatch_has_kernel_for_dispatch_key("trtllm::apertus_qk_norm_packed","Meta"):
    exec("\n".join(fake_lines),{"torch":torch})
with FakeTensorMode():
    q=torch.empty((17,6144),dtype=torch.bfloat16,device="cpu")
    qw=torch.empty((128,),dtype=torch.bfloat16,device="cpu")
    kw=torch.empty((128,),dtype=torch.bfloat16,device="cpu")
    out=torch.ops.trtllm.apertus_qk_norm_packed(q,qw,kw,1e-5)
    assert out.shape==q.shape and out.dtype==q.dtype and out.device==q.device
    assert out is not q



def kernel_fn(inputs):
    raise RuntimeError("CPU-only integration build probe; do not submit this file")
