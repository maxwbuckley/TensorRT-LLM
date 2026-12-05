"""Actual proposed packed-norm kernel and thop, for integration parity testing."""
from pathlib import Path
import runpy
p=Path(__file__).resolve().parent
if not (p/"integration_norm_build.py").exists(): p=p.parent/"problem"
ext=runpy.run_path(str(p/"integration_norm_build.py"))["ext"]


def kernel_fn(i):
    return ext.patch_adapter(i["qkv"],i["qw"],i["kw"],i["eps"])
