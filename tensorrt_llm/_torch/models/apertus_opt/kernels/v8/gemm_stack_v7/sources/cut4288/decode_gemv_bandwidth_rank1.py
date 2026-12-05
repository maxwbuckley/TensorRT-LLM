"""Frozen combined bf16 decode tactic table; no tuning during evaluation.

Helpers are snapshotted with the problem and pinned by source hash. Compile
all three helper tables and this file on CPU before submitting. M1 and every
unlisted case use the original fp32-reduction F.linear baseline.
"""
import hashlib
import importlib.util
from pathlib import Path
_HELPERS = {'lt': ('lt_table.py', 'b0d46ab1bddca60426a1396442a89f70daf11217650806d408da2328f1ba41e2'), 'stream': ('stream_table.py', '741f6c68d7a57d25e97129e2b86a74b228d13d28eece1c070c1a36ff48696fed'), 'cutlass': ('cutlass_table.py', '717cc6743fda57587134e33f9507642c19e02547ad93b4c8a026990196aa22eb'), 'up128': ('cutlass_up128.py', '0182b1794aa64742e0d8971c070e6133631ad3e2a09269a6088fa08c72554b7a'), 'sweep': ('decode_gemv_bandwidth_rank1_helper.py', 'd867994676402a7b6561d6e67eea3ddfec0470f46ba1ff7fe5adef6ee1c45d45')}
_ROUTES = {(16, 21504, 4096): 'cutlass', (128, 6144, 4096): 'cutlass', (128, 4096, 21504): 'cutlass', (256, 6144, 4096): 'cutlass', (256, 4096, 4096): 'cutlass', (256, 21504, 4096): 'cutlass', (256, 4096, 21504): 'cutlass', (16, 6144, 4096): 'lt', (16, 4096, 4096): 'stream', (16, 4096, 21504): 'stream', (32, 4096, 21504): 'stream', (128, 21504, 4096): 'up128', (1, 6144, 4096): 'sweep', (1, 4096, 4096): 'sweep', (1, 21504, 4096): 'sweep', (1, 4096, 21504): 'sweep', (2, 6144, 4096): 'sweep', (2, 4096, 4096): 'sweep', (2, 21504, 4096): 'sweep', (2, 4096, 21504): 'sweep', (3, 6144, 4096): 'sweep', (3, 4096, 4096): 'sweep', (3, 21504, 4096): 'sweep', (3, 4096, 21504): 'sweep', (4, 6144, 4096): 'sweep', (4, 4096, 4096): 'sweep', (4, 21504, 4096): 'sweep', (4, 4096, 21504): 'sweep', (5, 6144, 4096): 'sweep', (5, 4096, 4096): 'sweep', (5, 21504, 4096): 'sweep', (5, 4096, 21504): 'sweep', (6, 6144, 4096): 'sweep', (6, 4096, 4096): 'sweep', (6, 21504, 4096): 'sweep', (6, 4096, 21504): 'sweep', (7, 6144, 4096): 'sweep', (7, 4096, 4096): 'sweep', (7, 21504, 4096): 'sweep', (7, 4096, 21504): 'sweep', (8, 6144, 4096): 'sweep', (8, 4096, 4096): 'sweep', (8, 21504, 4096): 'sweep', (8, 4096, 21504): 'sweep'}
_LT_TACTICS = {(16, 6144, 4096): [67, 393, 1, 0, 0, 142, 35]}
_modules = {}

def _load_helpers(directory):
    for kind, (filename, expected) in _HELPERS.items():
        path = directory / filename
        actual = hashlib.sha256(path.read_bytes()).hexdigest()
        if actual != expected:
            raise RuntimeError(f'{filename} changed: re-freeze the table before evaluation')
        spec = importlib.util.spec_from_file_location(f'gemm_frozen_{kind}_{actual[:12]}', path)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        _modules[kind] = module
if all(((Path(__file__).parent / name).exists() for name, _ in _HELPERS.values())):
    _load_helpers(Path(__file__).parent)

def prepare(state):
    _load_helpers(Path(state['problem_dir']))
    _modules['lt']._TACTICS = _LT_TACTICS
    for module in _modules.values():
        module.prepare(state)

def kernel_fn(inputs):
    x, w = (inputs['x'], inputs['w'])
    route = _ROUTES.get((x.shape[0], w.shape[0], x.shape[1]))
    if route is None:
        return _modules['lt']._linear(x, w)
    return _modules[route].kernel_fn(inputs)
