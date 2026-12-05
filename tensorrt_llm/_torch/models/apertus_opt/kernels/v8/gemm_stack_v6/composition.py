"""Source-pinned V5 versus accepted claude-attn routes in the same problem.

This is an operator experiment. Model phase guards, graph alias80, packed QK,
LUT and LM heads remain in the registered stack and require composed checks.
"""
import hashlib
import importlib.util
from pathlib import Path

DIRECTORY = Path(__file__).parent
PINS = {'cutlass_table.py': '717cc6743fda57587134e33f9507642c19e02547ad93b4c8a026990196aa22eb', 'cutlass_up128.py': '0182b1794aa64742e0d8971c070e6133631ad3e2a09269a6088fa08c72554b7a', 'dsk_frozen1.py': '665162884beb2d2194302deef7b3b6ce78987c888822a27bf49fd00c6035c0f8', 'dsk_mid2.py': 'fb6cc71fa5813a758cc6948e93cfad6bee2fa573ac24241f672f2fd969057b19', 'dsk_mid2p.py': 'b63fa95d7965243c274ea9c931a07ba2388c0394bc9041445bfea2c2e531d7e2', 'graph_decode_rank1_helper.py': '1d00a474b8767846c0babac11d2d78ed148a963d33935283c96923bb2e95905c', 'graph_decode_rank2_helper.py': '3f6364883aaade8ef0195c313bd5d0061519e4639d7be93df10a0f4bab90b077', 'lt_table.py': 'b0d46ab1bddca60426a1396442a89f70daf11217650806d408da2328f1ba41e2', 'stack_v5_table.py': '03864f0e0f5855bb8a4464e7cc18c3214c2df82697a81341fee584d64b7a0d46', 'stream_mma8.py': '4c0edd375bca387b08fc44a6b27c5eec3f4408682ef3a667abff071954fa68b1', 'stream_table.py': '741f6c68d7a57d25e97129e2b86a74b228d13d28eece1c070c1a36ff48696fed', 'sweep_winners_helper0.py': '54c2f15b032bde69b2bdef0112cc2ef8f7f7c76223beb6ade8ad4b80f414ea31', 'sweep_winners_helper1.py': '774f0f7e62c2e04b124d92aefe1960cda6811a9a6475198fd9bab389028678fb', 'sweep_winners_helper2.py': '6dc737a30605fc0a394e1e67f24d71700ee679121ee993043eff2a31d44b1a82', 'sweep_winners_helper3.py': '468e5121a13c48bcbdebc2404bbae4400d73eabd52bf60d22ce279df39e2d8de', 'sweep_winners_helper4.py': '4965953fae669b8dc9dd1dd5f06f1603a4c5e877a29d8c69e06ea2e9be06767b', 'task3_gemm_prefill_helper0.py': '0a2bff11f0a352a1ce9ab26614039d2809ae6cc2ec67ccdd3daaa1ee05a7c93c', 'torch_linear.py': 'ccb92f197fd1bdaa635d9c1096108f03fd33718c2a158ef01dc614e2cc6f699f', 'ws_frozen.py': 'f4ae5699049177b9a63493eadb8ee7000902dd79bcd02432a841dfc9563763c7'}  # populated by the CPU setup; full hashes include all helper bytes
_modules = {}


def load(name):
    path = DIRECTORY / (name + '.py')
    expected = PINS[path.name]
    if hashlib.sha256(path.read_bytes()).hexdigest() != expected:
        raise RuntimeError('V6 comparison source changed: ' + path.name)
    spec = importlib.util.spec_from_file_location('v6_' + name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


for _name in ('stack_v5_table', 'dsk_frozen1', 'dsk_mid2', 'ws_frozen'):
    _modules[_name] = load(_name)


def prepare(state):
    for module in _modules.values():
        module.prepare(state)


def alternative(key):
    if key in _modules['dsk_frozen1'].ROUTES:
        return 'dsk_frozen1'
    if key in _modules['dsk_mid2'].ROUTES:
        return 'dsk_mid2'
    if key[0] >= 1024 and key[1:] in ((6144, 4096), (4096, 4096), (4096, 21504)):
        return 'ws_frozen'
    return None


def run(inputs, arm):
    x, w = inputs['x'], inputs['w']
    key = (x.shape[0], w.shape[0], x.shape[1])
    name = alternative(key) if arm == 'claude' else None
    return _modules[name or 'stack_v5_table'].kernel_fn(inputs)
