"""Full-decision composition arm; use gemm_stack_v6 problem snapshot."""
import importlib.util
from pathlib import Path
_impl = None

def _load(directory):
    global _impl
    path = Path(directory) / "composition.py"
    spec = importlib.util.spec_from_file_location("v6_composition_claude", path)
    _impl = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(_impl)

if (Path(__file__).parent / "composition.py").exists():
    _load(Path(__file__).parent)

def prepare(state):
    _load(state["problem_dir"])
    _impl.prepare(state)

def kernel_fn(inputs):
    return _impl.run(inputs, "claude")
