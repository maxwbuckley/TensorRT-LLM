"""Full-decision composition arm; use gemm_stack_v6 problem snapshot."""
import importlib.util
from pathlib import Path
_impl = None

def _load(directory):
    global _impl
    path = Path(directory) / "composition.py"
    spec = importlib.util.spec_from_file_location("v6_composition_selected", path)
    _impl = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(_impl)

if (Path(__file__).parent / "composition.py").exists():
    _load(Path(__file__).parent)

def prepare(state):
    _load(state["problem_dir"])
    _impl.prepare(state)

def kernel_fn(inputs):
    x, w = inputs['x'], inputs['w']
    key = (x.shape[0], w.shape[0], x.shape[1])
    return _impl.run(inputs, 'claude' if key in OVERRIDES else 'v5')

OVERRIDES = {(24, 4096, 4096): 'dsk_mid2', (24, 4096, 21504): 'dsk_mid2', (24, 6144, 4096): 'dsk_mid2', (32, 4096, 21504): 'dsk_mid2', (32, 6144, 4096): 'dsk_mid2', (40, 4096, 4096): 'dsk_mid2', (40, 6144, 4096): 'dsk_mid2', (40, 21504, 4096): 'dsk_mid2', (48, 4096, 21504): 'dsk_mid2', (48, 21504, 4096): 'dsk_mid2', (56, 4096, 4096): 'dsk_mid2', (56, 4096, 21504): 'dsk_mid2', (56, 6144, 4096): 'dsk_mid2', (64, 6144, 4096): 'dsk_mid2', (72, 4096, 21504): 'dsk_frozen1', (72, 6144, 4096): 'dsk_frozen1', (72, 21504, 4096): 'dsk_frozen1', (80, 4096, 21504): 'dsk_frozen1', (80, 6144, 4096): 'dsk_frozen1', (80, 21504, 4096): 'dsk_frozen1', (88, 4096, 4096): 'dsk_frozen1', (88, 4096, 21504): 'dsk_frozen1', (88, 6144, 4096): 'dsk_frozen1', (88, 21504, 4096): 'dsk_frozen1', (96, 4096, 4096): 'dsk_frozen1', (96, 4096, 21504): 'dsk_frozen1', (96, 6144, 4096): 'dsk_frozen1', (96, 21504, 4096): 'dsk_frozen1', (104, 4096, 21504): 'dsk_frozen1', (104, 6144, 4096): 'dsk_frozen1', (104, 21504, 4096): 'dsk_frozen1', (112, 21504, 4096): 'dsk_frozen1', (120, 4096, 21504): 'dsk_frozen1', (120, 6144, 4096): 'dsk_frozen1', (1024, 4096, 4096): 'ws_frozen', (1024, 4096, 21504): 'ws_frozen', (1024, 6144, 4096): 'ws_frozen', (2048, 4096, 4096): 'ws_frozen', (2048, 4096, 21504): 'ws_frozen', (2048, 6144, 4096): 'ws_frozen', (4096, 4096, 4096): 'ws_frozen', (4096, 4096, 21504): 'ws_frozen', (4096, 6144, 4096): 'ws_frozen', (8192, 4096, 4096): 'ws_frozen', (8192, 4096, 21504): 'ws_frozen', (8192, 6144, 4096): 'ws_frozen'}
