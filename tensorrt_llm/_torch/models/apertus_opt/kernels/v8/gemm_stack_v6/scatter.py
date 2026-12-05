"""Correctness-only control: same DSK/WS math, different split/partition order."""
import importlib.util
from pathlib import Path
_impl = None


def _load(directory):
    global _impl
    spec = importlib.util.spec_from_file_location('v6_scatter_composition', Path(directory) / 'composition.py')
    _impl = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(_impl)
    for name in ('dsk_frozen1', 'dsk_mid2'):
        module = _impl._modules[name]
        module.ROUTES = {key: (cfg, split + 1) for key, (cfg, split) in module.ROUTES.items()}


if (Path(__file__).parent / 'composition.py').exists():
    _load(Path(__file__).parent)


def prepare(state):
    _load(state['problem_dir'])
    _impl.prepare(state)
    _impl._modules['ws_frozen']._state['sms'] -= 1


def kernel_fn(inputs):
    return _impl.run(inputs, 'claude')
