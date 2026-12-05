"""Diagnostic DSK overlay on qualified45. No model acceptance is supplied."""
import hashlib
import importlib.util
from pathlib import Path

_PINS = {'table': ('task6_route_pair_table.py', 'bdc79c3b092f676ce869c81738c09b30ab9e1c4b26e70c9f02a2a4b947c39513'), 'dsk': ('task6_dsk_frozen1.py', '665162884beb2d2194302deef7b3b6ce78987c888822a27bf49fd00c6035c0f8')}
_modules = {}

def _load(directory):
    for name,(filename,expected) in _PINS.items():
        path=Path(directory)/filename
        assert hashlib.sha256(path.read_bytes()).hexdigest()==expected,filename
        spec=importlib.util.spec_from_file_location('sweep_dsk_overlap_'+name,path)
        module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
        _modules[name]=module

if all((Path(__file__).parent/name).exists() for name,_ in _PINS.values()):
    _load(Path(__file__).parent)

def prepare(state):
    _load(state['problem_dir'])
    _modules['table'].prepare(state)
    _modules['dsk'].prepare(state)

def kernel_fn(inputs):
    x,w=inputs['x'],inputs['w']
    if _modules['dsk'].plan(x.shape[0],w.shape[0],x.shape[1]) is not None:
        return _modules['dsk'].kernel_fn(inputs)
    return _modules['table'].kernel_fn(inputs)
