"""Fuse Q/K reshape copies + 2 RMSNorm kernels + packed-QKV concatenation.

Contract: bit-exact with CURRENT TRT-LLM/FlashInfer norm path, not an idealized
FP32 norm. V must be bit-identical to input. Neither inputs nor weights may be
mutated (the harness replays multiple candidates on shared static inputs).
Backend RoPE/KV cache update is unchanged and excluded from both timings.
"""
import torch
import flashinfer
BASELINE="production.py"
INCUMBENT="production.py"
SHAPES=([{"name":f"decode m{m}","load":"decode","m":m,"weight":1.} for m in (1,16,64,128)]
       +[{"name":f"prefill m{m}","load":"prefill","m":m,"weight":1.} for m in (1024,4096,8192)])
TESTS=[{"name":f"tail m{m}","m":m} for m in (0,1,3,17,257)]
TESTS += [{"name":"zeros","m":3,"kind":"zero"},{"name":"small values","m":5,"kind":"small"},
          {"name":"sign and weight edges","m":7,"kind":"edges"},
          {"name":"all BF16 payloads in V","m":64,"kind":"v_bits"}]

def setup(): return {"eps":1e-5}

def make_inputs(shape,seed,state):
    g=torch.Generator(device="cuda").manual_seed(seed)
    x=torch.randn(shape["m"],6144,device="cuda",dtype=torch.bfloat16,generator=g)
    qw=(1+0.2*torch.randn(128,device="cuda",dtype=torch.bfloat16,generator=g)).to(torch.bfloat16)
    kw=(1+0.2*torch.randn(128,device="cuda",dtype=torch.bfloat16,generator=g)).to(torch.bfloat16)
    kind=shape.get("kind")
    if kind=="zero": x.zero_()
    if kind=="small": x*=1e-8
    if kind=="edges":
        x[:,::13]=0.; x[:,1::13]=-0.; qw[::3]=0.; qw[1::7]=-0.; kw[::3]=-1.
    if kind=="v_bits":
        # Every BF16 bit pattern in the unchanged V plane, including NaN
        # payloads, infinities and signed zero; Q/K remain finite.
        bits=torch.arange(65536,device="cuda",dtype=torch.int32).to(torch.int16)
        x[:,5120:]=bits.view(torch.bfloat16).reshape(64,1024)
    return {"qkv":x,"qw":qw,"kw":kw,**state}

def reference(i,state):
    if not i["qkv"].shape[0]: return i["qkv"].clone()
    q,k,v=i["qkv"].split([4096,1024,1024],dim=-1)
    q=flashinfer.norm.rmsnorm(q.reshape(-1,128),i["qw"],eps=i["eps"])
    k=flashinfer.norm.rmsnorm(k.reshape(-1,128),i["kw"],eps=i["eps"])
    return torch.cat([q.reshape(-1,4096),k.reshape(-1,1024),v],dim=-1)

def check(out,ref,inputs,state):
    if out.shape!=ref.shape or out.dtype!=ref.dtype: return False,"shape/dtype mismatch"
    bad=out.view(torch.int16)!=ref.view(torch.int16)
    n=int(bad.sum())
    return n==0,f"{n}/{ref.numel()} bit mismatches vs current path"

def cost(s): return {"flops":0,"bytes":4*s["m"]*6144}
