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
_HELPERS = {'task3_0': ('task3_lm_head_helper0.py', '20ae610e8e6b36bc6a1280181303c1ee52678da4f362dc83c417fd075d0013bb')}
_ROUTES = {(1, 131072, 4096): 'task3_0', (17, 131072, 4096): 'task3_0', (29, 131072, 4096): 'task3_0', (35, 131072, 4096): 'task3_0', (36, 131072, 4096): 'task3_0', (37, 131072, 4096): 'task3_0', (38, 131072, 4096): 'task3_0', (39, 131072, 4096): 'task3_0', (40, 131072, 4096): 'task3_0', (41, 131072, 4096): 'task3_0', (42, 131072, 4096): 'task3_0', (43, 131072, 4096): 'task3_0', (44, 131072, 4096): 'task3_0', (46, 131072, 4096): 'task3_0', (47, 131072, 4096): 'task3_0'}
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
