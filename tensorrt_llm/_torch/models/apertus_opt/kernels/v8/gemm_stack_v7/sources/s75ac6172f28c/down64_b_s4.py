"""Deferred down64 experiment; original bf16/FP32 math, new static split count."""
import hashlib
import importlib.util
from pathlib import Path
_path=Path(__file__).resolve().parent/'helper.py'
assert hashlib.sha256(_path.read_bytes()).hexdigest()=='86317d8c341a226be4b45388f30998eab925e1157ef4c26bf1aa0c82b462e420'
_spec=importlib.util.spec_from_file_location('down64_b_s4',_path)
_helper=importlib.util.module_from_spec(_spec);_spec.loader.exec_module(_helper)
_helper.ROUTES={(64,4096,21504):('b',4)}
def prepare(state):_helper.prepare(state)
def kernel_fn(inputs):return _helper.kernel_fn(inputs)
