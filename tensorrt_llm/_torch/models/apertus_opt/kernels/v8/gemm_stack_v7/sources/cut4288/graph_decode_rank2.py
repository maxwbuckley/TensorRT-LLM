"""Frozen quality-filtered combined bf16 decode tactic table; no tuning during evaluation.

Helpers are snapshotted with the problem and pinned by source hash. Compile
all three helper tables and this file on CPU before submitting. M1 and every
unlisted case use the original fp32-reduction F.linear baseline.
"""
import hashlib
import importlib.util
from pathlib import Path
_HELPERS = {'lt': ('lt_table.py', 'b0d46ab1bddca60426a1396442a89f70daf11217650806d408da2328f1ba41e2'), 'stream': ('stream_table.py', '741f6c68d7a57d25e97129e2b86a74b228d13d28eece1c070c1a36ff48696fed'), 'cutlass': ('cutlass_table.py', '717cc6743fda57587134e33f9507642c19e02547ad93b4c8a026990196aa22eb'), 'up128': ('cutlass_up128.py', '0182b1794aa64742e0d8971c070e6133631ad3e2a09269a6088fa08c72554b7a'), 'sweep0': ('sweep_winners_helper0.py', '54c2f15b032bde69b2bdef0112cc2ef8f7f7c76223beb6ade8ad4b80f414ea31'), 'sweep1': ('sweep_winners_helper1.py', '774f0f7e62c2e04b124d92aefe1960cda6811a9a6475198fd9bab389028678fb'), 'sweep2': ('sweep_winners_helper2.py', '6dc737a30605fc0a394e1e67f24d71700ee679121ee993043eff2a31d44b1a82'), 'sweep3': ('sweep_winners_helper3.py', '468e5121a13c48bcbdebc2404bbae4400d73eabd52bf60d22ce279df39e2d8de'), 'sweep4': ('sweep_winners_helper4.py', '4965953fae669b8dc9dd1dd5f06f1603a4c5e877a29d8c69e06ea2e9be06767b'), 'graph2': ('graph_decode_rank2_helper.py', '3f6364883aaade8ef0195c313bd5d0061519e4639d7be93df10a0f4bab90b077')}
_ROUTES = {(16, 21504, 4096): 'graph2', (256, 21504, 4096): 'cutlass', (64, 4096, 4096): 'graph2', (128, 4096, 4096): 'graph2', (96, 21504, 4096): 'graph2', (192, 4096, 4096): 'sweep1', (192, 4096, 21504): 'sweep1', (1, 6144, 4096): 'graph2', (1, 4096, 4096): 'graph2', (2, 6144, 4096): 'graph2', (1, 4096, 21504): 'graph2', (3, 4096, 4096): 'sweep3', (2, 21504, 4096): 'graph2', (3, 21504, 4096): 'sweep3', (3, 4096, 21504): 'sweep3', (4, 6144, 4096): 'graph2', (4, 21504, 4096): 'graph2', (5, 6144, 4096): 'sweep3', (5, 4096, 4096): 'sweep3', (5, 21504, 4096): 'sweep3', (6, 6144, 4096): 'sweep3', (6, 4096, 4096): 'sweep3', (6, 21504, 4096): 'sweep3', (7, 6144, 4096): 'sweep3', (7, 4096, 4096): 'sweep3', (7, 21504, 4096): 'sweep3', (8, 6144, 4096): 'graph2', (8, 4096, 4096): 'graph2', (1, 21504, 4096): 'graph2', (16, 6144, 4096): 'graph2', (16, 4096, 4096): 'graph2', (16, 4096, 21504): 'graph2', (32, 6144, 4096): 'graph2', (32, 4096, 4096): 'graph2', (32, 21504, 4096): 'graph2', (32, 4096, 21504): 'graph2', (64, 6144, 4096): 'graph2', (64, 21504, 4096): 'graph2', (64, 4096, 21504): 'graph2', (128, 6144, 4096): 'graph2', (128, 21504, 4096): 'graph2', (128, 4096, 21504): 'graph2', (2, 4096, 4096): 'graph2', (2, 4096, 21504): 'graph2', (4, 4096, 4096): 'graph2', (4, 4096, 21504): 'graph2', (8, 21504, 4096): 'graph2', (8, 4096, 21504): 'graph2', (96, 6144, 4096): 'graph2', (96, 4096, 4096): 'graph2', (96, 4096, 21504): 'graph2', (24, 6144, 4096): 'graph2', (24, 4096, 4096): 'graph2', (24, 21504, 4096): 'graph2', (24, 4096, 21504): 'graph2', (40, 6144, 4096): 'graph2', (40, 4096, 4096): 'graph2', (40, 21504, 4096): 'graph2', (40, 4096, 21504): 'graph2', (48, 6144, 4096): 'graph2', (48, 4096, 4096): 'graph2', (48, 21504, 4096): 'graph2', (48, 4096, 21504): 'graph2', (56, 6144, 4096): 'graph2', (56, 4096, 4096): 'graph2', (56, 21504, 4096): 'graph2', (56, 4096, 21504): 'graph2', (72, 6144, 4096): 'graph2', (72, 4096, 4096): 'graph2', (72, 21504, 4096): 'graph2', (72, 4096, 21504): 'graph2', (80, 6144, 4096): 'graph2', (80, 4096, 4096): 'graph2', (80, 21504, 4096): 'graph2', (80, 4096, 21504): 'graph2', (88, 6144, 4096): 'graph2', (88, 4096, 4096): 'graph2', (88, 21504, 4096): 'graph2', (88, 4096, 21504): 'graph2', (104, 6144, 4096): 'graph2', (104, 4096, 4096): 'graph2', (104, 21504, 4096): 'graph2', (104, 4096, 21504): 'graph2', (112, 6144, 4096): 'graph2', (112, 4096, 4096): 'graph2', (112, 21504, 4096): 'graph2', (112, 4096, 21504): 'graph2', (120, 6144, 4096): 'graph2', (120, 4096, 4096): 'graph2', (120, 21504, 4096): 'graph2', (120, 4096, 21504): 'graph2'}
_LT_TACTICS = {}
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
