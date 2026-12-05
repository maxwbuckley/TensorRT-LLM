"""Half-warp producer with CuTe-compatible reduction and weight-add semantics."""
from pathlib import Path
import runpy
p=Path(__file__).resolve().parent
common=p/"common_cute_math.py"
if not common.exists(): common=p.parent/"problem/common_cute_math.py"
ext=runpy.run_path(str(common))["ext"]

def kernel_fn(i):
    return ext.packed(i["qkv"],i["qw"],i["kw"],i["qw"],i["qw"],i["eps"],False,8)
