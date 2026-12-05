"""128x128/4-stage GEMM + separate xIELU, matching the leading LUT tile."""
from pathlib import Path
import runpy
p = Path(__file__).resolve().parent
common = p / "common_lut.py"
if not common.exists():
    common = p.parent / "problem/common_lut.py"
ext = runpy.run_path(str(common))["ext"]
import torch.nn.functional as F
def kernel_fn(i):
    # Decode GEMV uses a different reduction order; its ceiling is too small.
    if i["x"].shape[0] < 256:
        return ext.xielu(F.linear(i["x"],i["w"]),i["a_p"],i["a_n"],i["beta"],i["eps"])
    return ext.unfused128(i["x"],i["w"],i["a_p"],i["a_n"],i["beta"],i["eps"])
