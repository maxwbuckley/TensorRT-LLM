from pathlib import Path
import runpy
p=Path(__file__).resolve().parent
common=p/"common.py"
if not common.exists(): common=p.parent/"problem/common.py"
ext=runpy.run_path(str(common))["ext"]

def kernel_fn(i):
    return ext.packed(i["qkv"],i["qw"],i["kw"],i["qw"],i["qw"],i["eps"],False,4)
