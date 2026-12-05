"""c12w-v2: exact row bias for concentrated exponent-window outliers.

The v1 three-word/eight-value stream is unchanged. Every row stores its
packed-pair exponent bias (base*0x00800080, uint32). Rows with >4 escapes
under the tensor window get their own optimal16-exponent window. Sparse
escapes still replace original raw bits before any floating-point math.
"""
from dataclasses import dataclass
import importlib.util
from pathlib import Path
import sys
import numpy as np

spec=importlib.util.spec_from_file_location('c12w_parent_'+str(abs(hash(str(Path(__file__).parent)))),Path(__file__).with_name('codec.py'))
parent=importlib.util.module_from_spec(spec);sys.modules[spec.name]=parent;spec.loader.exec_module(parent)
FORMAT='apertus-c12w-v2-rowbias-csr'
choose_base=parent.choose_base


@dataclass
class Packed:
    words: np.ndarray
    rowptr: np.ndarray
    escapes: np.ndarray
    bias: np.ndarray
    base: int
    shape: tuple

    @property
    def nbytes(self):return self.words.nbytes+self.rowptr.nbytes+self.escapes.nbytes+self.bias.nbytes


def pack(bits,base=None,adaptive=True):
    bits=np.ascontiguousarray(bits,dtype=np.uint16)
    if bits.ndim!=2 or bits.shape[1]>65535:raise ValueError('2D bits, K<=65535 required')
    n,k=bits.shape;base=choose_base(bits) if base is None else int(base)
    if not 0<=base<=240:raise ValueError('exponent base0..240 required')
    exp=(bits>>7)&255;bases=np.full(n,base,dtype=np.uint16)
    bad=(exp<base)|(exp>=base+16)
    if adaptive:
        for row in np.flatnonzero(bad.sum(axis=1)>4):bases[row]=choose_base(bits[row])
    bad=(exp<bases[:,None])|(exp>=bases[:,None]+16)
    rr,cc=np.nonzero(bad)
    entries=(bits[rr,cc].astype(np.uint32)<<16)|cc.astype(np.uint32)
    ptr=np.empty(n+1,dtype=np.uint32);ptr[0]=0
    np.cumsum(np.bincount(rr,minlength=n),out=ptr[1:])
    relative=(bits&0x807f)|(((exp-bases[:,None])&15)<<7)
    encoded=parent.pack(relative,0)
    assert len(encoded.escapes)==0
    return Packed(encoded.words,ptr,entries,bases.astype(np.uint32)*np.uint32(0x00800080),base,(n,k))


def unpack(p):
    relative=parent.unpack(parent.Packed(p.words,np.zeros(p.shape[0]+1,dtype=np.uint32),
        np.empty(0,dtype=np.uint32),0,p.shape))
    bases=((p.bias&65535)>>7).astype(np.uint16)
    out=relative+bases[:,None]*np.uint16(128)
    for row in range(p.shape[0]):
        e=p.escapes[p.rowptr[row]:p.rowptr[row+1]];out[row,e&65535]=e>>16
    return out
