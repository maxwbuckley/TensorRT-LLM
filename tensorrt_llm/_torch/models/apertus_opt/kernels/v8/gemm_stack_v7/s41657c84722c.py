"""Task8 full decision arm s41657c84722c; only handoff-qualified keys may differ."""
import importlib.util
from pathlib import Path
_impl=None
def _load(directory):
    global _impl
    spec=importlib.util.spec_from_file_location('task8_s41657c84722c',Path(directory)/'composition.py')
    _impl=importlib.util.module_from_spec(spec);spec.loader.exec_module(_impl)
if (Path(__file__).parent/'composition.py').exists():_load(Path(__file__).parent)
def prepare(state):
    _load(state['problem_dir']);_impl.prepare(state, 's41657c84722c')
def kernel_fn(inputs):return _impl.run(inputs,'s41657c84722c')
