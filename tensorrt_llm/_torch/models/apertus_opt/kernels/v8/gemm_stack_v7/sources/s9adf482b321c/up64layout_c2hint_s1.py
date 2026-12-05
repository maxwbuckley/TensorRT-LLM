"""BF16/FP32 up64 register-tile/split experiment; no approximation."""
import hashlib
import importlib.util
from pathlib import Path
_path=Path(__file__).resolve().parent/'helper.py'
assert hashlib.sha256(_path.read_bytes()).hexdigest()=='afcb1865624a0af1a5f0bed317308fdffe176a7e621a55b1ad47cf27804dd7da'
_spec=importlib.util.spec_from_file_location('up64layout_c2hint_s1',_path)
_helper=importlib.util.module_from_spec(_spec);_spec.loader.exec_module(_helper)
_helper.ROUTES={(64,21504,4096):('c2hint',1)}
def prepare(state):_helper.prepare(state)
def kernel_fn(inputs):return _helper.kernel_fn(inputs)
