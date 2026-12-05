"""Lossless12-bit payload in SM120 m16n8k16 A-register ownership order.

Per16x16 weight tile:96 uint32 payload words, stored [pair_word][lane32].
Two tiles share4 header words [mask0,offset0,mask1,offset1]. A set lane bit
replaces that lane's complete8-weight fragment from an exact raw uint4.
Headers add0.25 bits/weight, plus sparse raw groups and row exponent biases.
No arithmetic correction or floating-point scaling is used.
"""
from dataclasses import dataclass
import importlib.util
from pathlib import Path
import sys
import numpy as np

spec=importlib.util.spec_from_file_location('c12w_mma_rows_'+str(abs(hash(str(Path(__file__).parent)))),Path(__file__).with_name('codec_rows.py'))
rows=importlib.util.module_from_spec(spec);sys.modules[spec.name]=rows;spec.loader.exec_module(rows)
FORMAT='apertus-c12w-v3-mma-registers'
choose_base=rows.choose_base


@dataclass
class Packed:
    words: np.ndarray
    header: np.ndarray
    payload: np.ndarray
    bias: np.ndarray
    base: int
    shape: tuple
    escape_weights: int

    @property
    def nbytes(self):return sum(a.nbytes for a in (self.words,self.header,self.payload,self.bias))


def fragments(matrix):
    n,k=matrix.shape;nb,kt=n//16,k//16
    tiles=matrix.reshape(nb,16,kt,16).transpose(0,2,1,3)
    lane=np.arange(32);r=lane//4;c=2*(lane%4)
    return np.stack([tiles[...,r,c],tiles[...,r,c+1],tiles[...,r+8,c],tiles[...,r+8,c+1],
        tiles[...,r,c+8],tiles[...,r,c+9],tiles[...,r+8,c+8],tiles[...,r+8,c+9]],axis=-1)


def pack(bits,base=None,adaptive=True):
    bits=np.ascontiguousarray(bits,dtype=np.uint16);n,k=bits.shape
    rowpack=rows.pack(bits,base,adaptive=adaptive);base=rowpack.base
    pn,pk=(n+15)//16*16,(k+31)//32*32;nb,kt=pn//16,pk//16
    bias=np.zeros(pn,dtype=np.uint32);bias[:n]=rowpack.bias
    bases=((bias&65535)>>7).astype(np.uint16)
    raw=np.zeros((pn,pk),dtype=np.uint16);raw[:n,:k]=bits
    exponents=(raw>>7)&255
    codes=(raw&0x807f)|(((exponents-bases[:,None])&15)<<7)
    bad=(exponents<bases[:,None])|(exponents>=bases[:,None]+16)
    codefrag=fragments(codes);badfrag=fragments(bad);rawfrag=fragments(raw)
    pairs=codefrag.reshape(nb,kt,32,4,2).astype(np.uint32)
    pairs=pairs[...,0]|(pairs[...,1]<<16);last=pairs[...,3]
    packed=pairs[...,:3].copy()
    packed[...,0]|=(last&0x000f000f)<<11
    packed[...,1]|=(last&0x00f000f0)<<7
    packed[...,2]|=((last&0x07000700)<<3)|((last&0x80008000)>>1)
    words=packed.transpose(0,1,3,2).copy()
    flags=badfrag.any(axis=-1)
    masks=(flags.astype(np.uint64)*(np.uint64(1)<<np.arange(32,dtype=np.uint64))).sum(axis=-1).astype(np.uint32)
    counts=flags.sum(axis=-1,dtype=np.uint32).reshape(-1)
    offsets=np.empty(nb*kt+1,dtype=np.uint32);offsets[0]=0;np.cumsum(counts,out=offsets[1:])
    header=np.empty((nb,kt//2,4),dtype=np.uint32)
    header[...,0]=masks[:,::2];header[...,2]=masks[:,1::2]
    prefix=offsets[:-1].reshape(nb,kt);header[...,1]=prefix[:,::2];header[...,3]=prefix[:,1::2]
    escaped=rawfrag[flags].reshape(-1,4,2).astype(np.uint32)
    payload=escaped[...,0]|(escaped[...,1]<<16)
    return Packed(words,header,payload,bias,base,(n,k),len(rowpack.escapes))


def unpack(p):
    n,k=p.shape;nb,kt=p.words.shape[:2];lane=np.arange(32);r=lane//4;c=2*(lane%4)
    w0,w1,w2=(p.words[:,:,i,:] for i in range(3))
    a=np.empty((nb,kt,32,4),dtype=np.uint32)
    a[...,0]=w0&0x87ff87ff;a[...,1]=w1&0x87ff87ff;a[...,2]=w2&0x87ff87ff
    a[...,3]=((w0>>11)&0x000f000f)|((w1>>7)&0x00f000f0)|((w2>>3)&0x07000700)|((w2<<1)&0x80008000)
    rr=np.arange(nb)[:,None]*16+r
    a[...,0]+=p.bias[rr][:,None,:];a[...,2]+=p.bias[rr][:,None,:]
    a[...,1]+=p.bias[rr+8][:,None,:];a[...,3]+=p.bias[rr+8][:,None,:]
    values=np.empty((*a.shape,2),dtype=np.uint16);values[...,0]=a&65535;values[...,1]=a>>16
    values=values.reshape(nb,kt,32,8)
    masks=np.empty((nb,kt),dtype=np.uint32);masks[:,::2]=p.header[...,0];masks[:,1::2]=p.header[...,2]
    flags=((masks[...,None]>>lane)&1).astype(bool)
    prefix=np.empty((nb,kt),dtype=np.uint32);prefix[:,::2]=p.header[...,1];prefix[:,1::2]=p.header[...,3]
    expected=np.cumsum(np.r_[0,flags.sum(axis=-1).reshape(-1)[:-1]],dtype=np.uint64)
    assert np.array_equal(prefix.reshape(-1),expected)
    assert int(flags.sum())==len(p.payload)
    rawpair=p.payload
    rawvalues=np.empty((*rawpair.shape,2),dtype=np.uint16);rawvalues[...,0]=rawpair&65535;rawvalues[...,1]=rawpair>>16
    values[flags]=rawvalues.reshape(-1,8)
    tiles=np.empty((nb,kt,16,16),dtype=np.uint16)
    for i,(row,col) in enumerate(((r,c),(r,c+1),(r+8,c),(r+8,c+1),(r,c+8),(r,c+9),(r+8,c+8),(r+8,c+9))):
        tiles[...,row,col]=values[...,i]
    return tiles.transpose(0,2,1,3).reshape(nb*16,kt*16)[:n,:k].copy()
