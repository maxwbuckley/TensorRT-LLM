"""Current path including multi-stream Q/K work for captured decode (M<=128).

Matches QKNormRoPEAttention.apply_qk_norm and maybe_execute_in_parallel with
with_multi_stream(True), as set by CUDA graph runner. Prefill remains serial.
Both paths retain flatten copies and final concatenation. Stream/event objects
are created in worker-only prepare(), never during CPU import/compile.
"""
import torch
import flashinfer


def prepare(state):
    state["parallel_state"]=(torch.cuda.Stream(),torch.cuda.Event(),torch.cuda.Event())


def kernel_fn(i):
    x=i["qkv"]
    m=x.shape[0]
    if not m: return x.clone()
    q,k,v=x.split([4096,1024,1024],dim=-1)
    def q_norm():
        return flashinfer.norm.rmsnorm(q.reshape(-1,128),i["qw"],eps=i["eps"])
    def k_norm():
        return flashinfer.norm.rmsnorm(k.reshape(-1,128),i["kw"],eps=i["eps"])
    if m<=128:
        aux,e0,e1=i["parallel_state"]
        e0.record()
        q=q_norm()
        with torch.cuda.stream(aux):
            e0.wait()
            k=k_norm()
            e1.record()
        e1.wait()
        if not torch.cuda.is_current_stream_capturing():
            k.record_stream(torch.cuda.current_stream())
    else:
        q=q_norm()
        k=k_norm()
    return torch.cat([q.reshape(-1,4096),k.reshape(-1,1024),v],dim=-1)
