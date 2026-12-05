"""Generated BF16-only LUT tile/stage candidate; unchanged strict contract."""
from pathlib import Path
import sys
p=Path(__file__).resolve().parent
if not (p/'grid_lut_extension.py').exists():
    p=p.parent/'problem'
sys.path.insert(0,str(p))
from grid_lut_extension import prepare, run_variant

def kernel_fn(i):
    return run_variant(i,6)
