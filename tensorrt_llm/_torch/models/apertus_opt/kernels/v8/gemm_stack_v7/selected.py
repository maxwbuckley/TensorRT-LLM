"""Selected V7 per-key composition; full all-shape confirmation."""
import importlib.util
from pathlib import Path
_impl=None
ROUTES={(1, 4096, 4096): 'sb4105f2f95f4', (1, 4096, 21504): 'sda4b90fb57fc', (16, 6144, 4096): 'sb4105f2f95f4', (16, 4096, 21504): 'sb4105f2f95f4', (256, 6144, 4096): 's2c57a7081b21', (256, 4096, 4096): 's2c57a7081b21', (256, 4096, 21504): 's2c57a7081b21', (2, 6144, 4096): 'sb4105f2f95f4', (2, 4096, 4096): 'sb4105f2f95f4', (2, 21504, 4096): 's664c787baac2', (2, 4096, 21504): 'sd3dc53a08bed', (4, 4096, 4096): 'sb4105f2f95f4', (4, 4096, 21504): 's664c787baac2', (8, 21504, 4096): 's664c787baac2', (8, 4096, 21504): 's664c787baac2', (96, 6144, 4096): 'sb4105f2f95f4', (96, 4096, 4096): 'sb4105f2f95f4', (104, 6144, 4096): 'sd3dc53a08bed', (120, 6144, 4096): 'sd3dc53a08bed', (120, 4096, 21504): 's24d62f6d09f5', (1, 131072, 4096): 's41657c84722c'}

def _load(directory):
 global _impl
 spec=importlib.util.spec_from_file_location('task8_selected_composition',Path(directory)/'composition.py')
 _impl=importlib.util.module_from_spec(spec);spec.loader.exec_module(_impl)
if (Path(__file__).parent/'composition.py').exists():_load(Path(__file__).parent)
def prepare(state):
 _load(state['problem_dir']);_impl.prepare(state,'v6')
 for sid in set(ROUTES.values()):
  p=Path(state['problem_dir'])/_impl.MANIFEST['sources'][sid]['entry']
  _impl._modules[sid].prepare({**state,'problem_dir':str(p.parent)})
def kernel_fn(inputs):
 x,w=inputs['x'],inputs['w'];key=(x.shape[0],w.shape[0],x.shape[1])
 return _impl.run(inputs,ROUTES.get(key,'v6'))
