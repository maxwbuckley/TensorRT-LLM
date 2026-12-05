"""Use existing FlashInfer 3D strided norm outputs; no new CUDA code.

Out-of-place packed output avoids input mutation on repeated graph replays.
Two norms write their final QKV slots, with a copy only for unchanged V.
"""
import torch
import flashinfer

def kernel_fn(i):
    x=i["qkv"]
    m=x.shape[0]
    out=torch.empty_like(x)
    if not m: return out
    flashinfer.norm.rmsnorm(x[:,:4096].view(m,32,128),i["qw"],eps=i["eps"],
                           out=out[:,:4096].view(m,32,128))
    flashinfer.norm.rmsnorm(x[:,4096:5120].view(m,8,128),i["kw"],eps=i["eps"],
                           out=out[:,4096:5120].view(m,8,128))
    out[:,5120:].copy_(x[:,5120:])
    return out
