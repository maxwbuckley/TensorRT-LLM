"""up_proj [M,4096] @ [21504,4096].T -> bf16 -> PR19737 xIELU.

STRICT contract: bit-exact final BF16 against CURRENT PyTorch/cuBLASLt BF16
GEMM followed by the PR19737 fp32 expression, including bf16 intermediate rounding.
No tolerance may hide an activation or GEMM mismatch. A supplemental fp32-
accumulated GEMM diagnostic uses bf16 unit roundoff u=2^-8: |e|<=2u*|ref|+u;
The final activated output is additionally compared directly to the activated
FP32-accumulated reference. Its bound propagates the GEMM BF16 rounding budget
through a conservative xIELU derivative bound and adds final BF16 rounding.
Neither numerical diagnostic overrides the strict final-output check.
"""
import math
import os
from pathlib import Path
import torch
import torch.nn.functional as F
BASELINE = "baseline.py"
INCUMBENT = "baseline.py"
MODEL = Path(os.path.expanduser(os.environ.get("APERTUS_MODEL", "~/models/swiss-ai/Apertus-v1.5-8B")))
SHAPES = [{"name": f"prefill m{m}", "load": "prefill", "weight": 1., "m": m, "n": 21504, "k": 4096}
          for m in (1024, 4096, 8192)]
TESTS = [{"name": f"test m{m}", "m": m, "n": 21504, "k": 4096} for m in (1, 17, 128, 257)]
TESTS += [{"name":"zero","m":256,"n":256,"k":128,"zero":True}]
def setup():
    """Post-softplus coefficients of layer 0, computed as XIELU.cache_derived_state does."""
    coeffs = {"alpha_p": math.log(math.expm1(0.8)), "alpha_n": math.log(math.expm1(0.3)),
              "beta": 0.5, "eps": -1e-6}
    try:
        import json
        from safetensors import safe_open
        idx = json.loads((MODEL / "model.safetensors.index.json").read_text())["weight_map"]
        for key in coeffs:
            name = next((k for k in idx if k.endswith(f"layers.0.mlp.act_fn.{key}")), None)
            if name:
                with safe_open(MODEL / idx[name], "pt") as f:
                    coeffs[key] = f.get_tensor(name).float().item()
    except Exception as e:  # fall back to the module defaults
        print(f"[xielu] checkpoint coefficients unavailable ({e}); using defaults")
    beta = torch.tensor(coeffs["beta"]).float().item()
    return {
        "a_p": F.softplus(torch.tensor(coeffs["alpha_p"]).float()).item(),
        "a_n": beta + F.softplus(torch.tensor(coeffs["alpha_n"]).float()).item(),
        "beta": beta,
        "eps": torch.tensor(coeffs["eps"]).float().item(),
    }



def make_inputs(shape, seed, state):
    g = torch.Generator(device="cuda").manual_seed(seed)
    m,n,k = (shape[d] for d in ("m","n","k"))
    x = torch.randn(m,k,device="cuda",dtype=torch.bfloat16,generator=g)
    w = (torch.randn(n,k,device="cuda",dtype=torch.bfloat16,generator=g)*0.02).to(torch.bfloat16)
    if shape.get("zero"): x.zero_()
    return {"x":x,"w":w,**state}

def reference(i, state):
    # BF16 intermediate exactly as current F.linear. Keep every expression step
    # separately rounded in fp32, matching the activation reference and CUDA op.
    gemm = F.linear(i["x"],i["w"])
    # Disable optional BF16 truncation of intermediate reductions for the
    # diagnostic reference only; baseline/candidate dispatch flags are restored.
    old_reduce=torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction
    try:
        torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction=False
        fp32=torch.mm(i["x"],i["w"].t(),out_dtype=torch.float32)
    finally:
        torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction=old_reduce
    # Unit roundoff for round-to-nearest BF16: u = 2^-8. Two u relative
    # plus one u absolute covers rounding and cancellation at unit input scale.
    limit=(2**-7)*fp32.abs() + 2**-8
    gemm_ok=((gemm.float()-fp32).abs() <= limit).all()
    def activate(x):
        pos=i["a_p"]*x*x+i["beta"]*x
        neg=(torch.expm1(torch.clamp_max(x,i["eps"]))-x)*i["a_n"]+i["beta"]*x
        return torch.where(x>0,pos,neg)
    target=activate(fp32)
    # On positive x: |phi'| <= 2|a_p|(|x|+limit)+|beta|. On negative
    # x: |phi'| <= |a_n|+|beta|, including the clamped near-zero segment.
    # Their sum safely bounds either branch across a rounding interval.
    lipschitz=2*abs(i["a_p"])*(fp32.abs()+limit)+abs(i["a_n"])+abs(i["beta"])
    # clamp_max at negative eps creates a tiny branch jump at zero. Include
    # that jump explicitly rather than assuming global differentiability.
    jump=abs(i["a_n"]*math.expm1(min(i["eps"],0.)))
    activation_limit=lipschitz*limit+jump+(2**-8)*target.abs()+2**-16
    x = gemm.float()
    p = i["a_p"]*x*x+i["beta"]*x
    n = (torch.expm1(torch.clamp_max(x,i["eps"]))-x)*i["a_n"]+i["beta"]*x
    return {"exact":torch.where(x>0,p,n).to(torch.bfloat16),"gemm_ok":gemm_ok,"fp32_activation":target,"activation_limit":activation_limit}

def check(out, ref, inputs, state):
    if not bool(ref["gemm_ok"]): return False,"current GEMM exceeds BF16-derived bound vs fp32 accumulation"
    if not bool(((out.float()-ref["fp32_activation"]).abs() <= ref["activation_limit"]).all()):
        return False,"activation output exceeds BF16-derived bound vs fp32-accumulated reference"
    ref=ref["exact"]
    if out.shape != ref.shape or out.dtype != ref.dtype: return False,"shape/dtype mismatch"
    bad = (out.view(torch.int16)!=ref.view(torch.int16)) & ~(torch.isnan(out)&torch.isnan(ref))
    n=int(bad.sum())
    return n==0, f"{n}/{ref.numel()} bit mismatches vs CURRENT BF16 GEMM -> PR19737 reference"

def cost(s):
    m,n,k=(s[d] for d in ("m","n","k"))
    return {"flops":2*m*n*k,"bytes":2*(m*k+n*k+m*n)}
