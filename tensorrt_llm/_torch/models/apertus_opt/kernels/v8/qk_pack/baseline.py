"""Current QKNormRoPEAttention.apply_qk_norm -> Attention.convert_qkv.

Backend RoPE + KV-cache update is downstream of this measured subpath.
M>1 reshape copies Q and K exactly as the model does. FlashInfer is the
same norm implementation used by TRT-LLM RMSNorm.forward on this machine.
"""
import torch
import flashinfer

def kernel_fn(i):
    if i["qkv"].shape[0] == 0: return i["qkv"].clone()
    q,k,v = i["qkv"].split([4096,1024,1024],dim=-1)
    q = flashinfer.norm.rmsnorm(q.reshape(-1,128),i["qw"],eps=i["eps"])
    k = flashinfer.norm.rmsnorm(k.reshape(-1,128),i["kw"],eps=i["eps"])
    return torch.cat([q.reshape(-1,4096),k.reshape(-1,1024),v],dim=-1)
