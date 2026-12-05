"""Actual proposed LUT kernel+thop, compiled against TRT's CUTLASS headers."""
from pathlib import Path
import runpy
import torch
import torch.nn.functional as F
p=Path(__file__).resolve().parent
if not (p/'common.py').exists(): p=p.parent/'problem'
# This source is snapshotted into the problem directory before submission.
probe=p/'integration_lut_build.py'
ext=runpy.run_path(str(probe))['ext']
activation=runpy.run_path(str(p/'common.py'))['ext']


def prepare(state):
    if 'activation_lut' not in state:
        bits=torch.arange(65536,device='cuda',dtype=torch.int32).to(torch.int16)
        state['activation_lut']=(activation.xielu(bits.view(torch.bfloat16),state['a_p'],state['a_n'],state['beta'],state['eps']),)


def kernel_fn(i):
    x,w=i['x'],i['w']
    if x.shape[0]<256 or x.shape[0]>8192 or w.shape!=(21504,4096):
        return activation.xielu(F.linear(x,w),i['a_p'],i['a_n'],i['beta'],i['eps'])
    return ext.patch_adapter(x,w,i['activation_lut'][0])
