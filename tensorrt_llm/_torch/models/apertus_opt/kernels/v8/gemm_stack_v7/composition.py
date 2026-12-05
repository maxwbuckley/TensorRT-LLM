"""Source-pinned alternatives over the unchanged V6 operator composition.

Each alternative can run only on its explicitly qualified keys. All other
shapes use V6. No candidate gets credit for restoring an unqualified table.
"""
import hashlib
import importlib.util
import json
from pathlib import Path

HERE=Path(__file__).parent
MANIFEST=json.loads((HERE/'manifest.json').read_text())
_modules={}

def load(path,name):
    spec=importlib.util.spec_from_file_location('task8_'+name,path)
    mod=importlib.util.module_from_spec(spec);spec.loader.exec_module(mod)
    return mod

# Import CUDA sources on CPU at compile time; prepare is the only GPU setup.
_base=load(HERE/'v6/selected.py','v6')
for sid,source in MANIFEST['sources'].items():
    _modules[sid]=load(HERE/source['entry'],sid)
_keys={sid:{tuple(k) for k in s['keys']} for sid,s in MANIFEST['sources'].items()}

def prepare(state,arm):
    _base.prepare({**state,'problem_dir':str(HERE/'v6')})
    if arm!='v6':
        _modules[arm].prepare({**state,'problem_dir':str((HERE/MANIFEST['sources'][arm]['entry']).parent)})

def run(inputs,arm):
    x,w=inputs['x'],inputs['w'];key=(x.shape[0],w.shape[0],x.shape[1])
    if arm!='v6' and key in _keys[arm]:
        return _modules[arm].kernel_fn(inputs)
    return _base.kernel_fn(inputs)
