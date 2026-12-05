"""Current SM120 TRT-LLM BF16 path: F.linear -> PR19737 xIELU."""
import torch.nn.functional as F
from pathlib import Path
import runpy
p = Path(__file__).resolve().parent
common = p / "common.py"
if not common.exists():
    common = p.parent / "problem/common.py"
ext = runpy.run_path(str(common))["ext"]
def kernel_fn(i):
    return ext.xielu(F.linear(i["x"], i["w"]), i["a_p"], i["a_n"], i["beta"], i["eps"])
