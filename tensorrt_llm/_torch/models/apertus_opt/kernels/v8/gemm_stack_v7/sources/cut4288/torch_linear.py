"""TRT-LLM UnquantizedLinearMethod's default path, no bias."""
import torch
import torch.nn.functional as F


def _linear(x, w):
    # Capture the fp32 reduction contract, then restore the worker's setting.
    previous = (torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction,
                torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction_split_k)
    try:
        torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = (False, True)
        return F.linear(x, w)
    finally:
        torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = previous


def _reference_terms(x, w):
    previous = torch.backends.cuda.matmul.allow_tf32
    try:
        torch.backends.cuda.matmul.allow_tf32 = False
        xf, wf = x.float(), w.float()
        return xf @ wf.T, xf.abs() @ wf.abs().T
    finally:
        torch.backends.cuda.matmul.allow_tf32 = previous


def kernel_fn(inputs):
    return _linear(inputs["x"], inputs["w"])
