import torch
import torch.nn.functional as F

def _linear(x, w):
    previous = (torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction, torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction_split_k)
    try:
        torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = (False, True)
        return F.linear(x, w)
    finally:
        torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = previous
'Source-pinned dispatch wrapper; empty routes retain strict F.linear.\n\nPer-shape sweep exports add helpers through the decode Runtime execute ABI.\nNothing is tuned during evaluation; all additions need a full decision.\n'
import hashlib
import importlib.util
from pathlib import Path
_HELPERS = {'graph1': ('graph_lm_rank1_helper.py', '4201b540d50be02d0ee1913bcd7904b58c58bcd7821161ec68ecb0e1f8135c8a'), 'graph2': ('graph_lm_rank2_helper.py', '92a9f48e152cc3c4253d5b1eadf0af3b2ed9243e370a4622e9ec5e64dfdc9043')}
_ROUTES = {(1, 131072, 4096): 'graph1', (40, 131072, 4096): 'graph2', (48, 131072, 4096): 'graph1', (56, 131072, 4096): 'graph1', (64, 131072, 4096): 'graph1', (72, 131072, 4096): 'graph1', (80, 131072, 4096): 'graph2', (88, 131072, 4096): 'graph2', (96, 131072, 4096): 'graph1', (104, 131072, 4096): 'graph1', (112, 131072, 4096): 'graph2', (120, 131072, 4096): 'graph2', (128, 131072, 4096): 'graph1'}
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
    for module in _modules.values():
        module.prepare(state)

def kernel_fn(inputs):
    x, w = (inputs['x'], inputs['w'])
    route = _ROUTES.get((x.shape[0], w.shape[0], x.shape[1]))
    if route is None:
        return _linear(x, w)
    return _modules[route].kernel_fn(inputs)
