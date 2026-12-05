"""Lossless bf16 c12w-v1 CPU codec (integer operations only).

Eight values occupy three uint32 words. Each retains sign, seven fraction
bits and four relative exponent bits. Bits 11..14 in the first three bf16
pairs carry the fourth pair. Escape CSR entries are (raw_bf16 << 16)|column;
they REPLACE decoded bits before any floating-point arithmetic. No additive
dot-product correction, scaling, or approximate arithmetic is permitted.
"""
from dataclasses import dataclass
import numpy as np

FORMAT = 'apertus-c12w-v1-rowcsr'


@dataclass
class Packed:
    words: np.ndarray
    rowptr: np.ndarray
    escapes: np.ndarray
    base: int
    shape: tuple

    @property
    def nbytes(self):
        return self.words.nbytes + self.rowptr.nbytes + self.escapes.nbytes + 4


def choose_base(bits):
    hist = np.bincount(((bits.reshape(-1) >> 7) & 255), minlength=256)
    # Include subnormals/zeros and nonfinite bit patterns without special math.
    counts = np.convolve(hist, np.ones(16, dtype=np.int64), mode='valid')
    return int(counts.argmax())


def pack(bits, base=None):
    bits = np.ascontiguousarray(bits, dtype=np.uint16)
    if bits.ndim != 2 or bits.shape[1] > 65535:
        raise ValueError('2D bits, K<=65535 required by row CSR')
    n, k = bits.shape
    base = choose_base(bits) if base is None else int(base)
    if not 0 <= base <= 240:
        raise ValueError('exponent window base must be 0..240')
    exp = (bits >> 7) & 255
    bad = (exp < base) | (exp >= base + 16)
    rr, cc = np.nonzero(bad)
    entries = ((bits[rr, cc].astype(np.uint32) << 16) | cc.astype(np.uint32))
    rowptr = np.empty(n + 1, dtype=np.uint32)
    rowptr[0] = 0
    np.cumsum(np.bincount(rr, minlength=n), out=rowptr[1:])
    # Pad each row to eight. Padding is never a logical model weight.
    code = np.zeros((n, (k + 7)//8*8), dtype=np.uint16)
    code[:, :k] = (bits & 0x807f) | (((exp - base) & 15) << 7)
    pairs = code.reshape(n, -1, 4, 2).astype(np.uint32)
    pairs = pairs[..., 0] | (pairs[..., 1] << 16)
    last = pairs[..., 3]
    words = pairs[..., :3].copy()
    words[..., 0] |= (last & 0x000f000f) << 11
    words[..., 1] |= (last & 0x00f000f0) << 7
    words[..., 2] |= ((last & 0x07000700) << 3) | ((last & 0x80008000) >> 1)
    return Packed(words, rowptr, entries, base, (n,k))


def unpack(p):
    w0, w1, w2 = (p.words[..., i] for i in range(3))
    pairs = np.empty((*w0.shape, 4), dtype=np.uint32)
    pairs[..., 0] = w0 & 0x87ff87ff
    pairs[..., 1] = w1 & 0x87ff87ff
    pairs[..., 2] = w2 & 0x87ff87ff
    pairs[..., 3] = ((w0 >> 11) & 0x000f000f) | ((w1 >> 7) & 0x00f000f0) | ((w2 >> 3) & 0x07000700) | ((w2 << 1) & 0x80008000)
    pairs += np.uint32(p.base * 0x00800080)
    out = np.empty((*pairs.shape, 2), dtype=np.uint16)
    out[..., 0] = pairs & 65535
    out[..., 1] = pairs >> 16
    out = out.reshape(p.shape[0], -1)[:, :p.shape[1]].copy()
    for row in range(p.shape[0]):
        e = p.escapes[p.rowptr[row]:p.rowptr[row+1]]
        out[row, e & 65535] = e >> 16
    return out
