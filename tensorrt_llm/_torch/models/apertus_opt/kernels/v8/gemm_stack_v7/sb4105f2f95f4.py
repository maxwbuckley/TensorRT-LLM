"""Task8 full decision arm sb4105f2f95f4; only handoff-qualified keys may differ."""
import importlib.util
from pathlib import Path
_impl=None
def _load(directory):
    global _impl
    spec=importlib.util.spec_from_file_location('task8_sb4105f2f95f4',Path(directory)/'composition.py')
    _impl=importlib.util.module_from_spec(spec);spec.loader.exec_module(_impl)
if (Path(__file__).parent/'composition.py').exists():_load(Path(__file__).parent)
def prepare(state):
    _load(state['problem_dir']);_impl.prepare(state, 'sb4105f2f95f4')
def kernel_fn(inputs):return _impl.run(inputs,'sb4105f2f95f4')
