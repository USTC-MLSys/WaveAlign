"""Bounded-memory, bit-exact BF16 byte-shuffle / zstd chunk container."""
import ctypes as ct
import ctypes.util
import json
import os
from pathlib import Path
import struct
import numpy as np

MAGIC=b'BF16ZS01'
PAIR=struct.Struct('<II')
LIB=ct.CDLL(ctypes.util.find_library('zstd'))
LIB.ZSTD_compressBound.argtypes=[ct.c_size_t];LIB.ZSTD_compressBound.restype=ct.c_size_t
LIB.ZSTD_compress.argtypes=[ct.c_void_p,ct.c_size_t,ct.c_void_p,ct.c_size_t,ct.c_int];LIB.ZSTD_compress.restype=ct.c_size_t
LIB.ZSTD_decompress.argtypes=[ct.c_void_p,ct.c_size_t,ct.c_void_p,ct.c_size_t];LIB.ZSTD_decompress.restype=ct.c_size_t
LIB.ZSTD_isError.argtypes=[ct.c_size_t];LIB.ZSTD_isError.restype=ct.c_uint
LIB.ZSTD_getErrorName.argtypes=[ct.c_size_t];LIB.ZSTD_getErrorName.restype=ct.c_char_p


def checked(code):
    if LIB.ZSTD_isError(code):raise RuntimeError(LIB.ZSTD_getErrorName(code).decode())
    return code


def encode(raw):
    assert len(raw)%2==0
    shuffled=np.frombuffer(raw,dtype=np.uint8).reshape(-1,2).T.copy().tobytes()
    bound=LIB.ZSTD_compressBound(len(shuffled));buffer=ct.create_string_buffer(bound)
    size=checked(LIB.ZSTD_compress(buffer,bound,shuffled,len(shuffled),1))
    return buffer.raw[:size]


def decode(payload,size):
    buffer=ct.create_string_buffer(size)
    got=checked(LIB.ZSTD_decompress(buffer,size,payload,len(payload)));assert got==size
    return np.frombuffer(buffer.raw,dtype=np.uint8).reshape(2,-1).T.copy().tobytes()


class Writer:
    def __init__(self,path,shape):
        self.path=Path(path);self.tmp=self.path.with_suffix(self.path.suffix+'.part')
        assert not self.path.exists() and not self.tmp.exists(),self.path
        self.f=self.tmp.open('wb',buffering=4*1024**2)
        self.shape=list(shape);self.raw_bytes=0;self.chunks=0
        self.f.write(MAGIC)
        header=json.dumps(dict(shape=self.shape,dtype='bfloat16',layout='BHLD',byteorder='little',codec='zstd1-byte-shuffle'),sort_keys=True).encode()
        self.f.write(struct.pack('<I',len(header)));self.f.write(header)

    def append(self,raw):
        compressed=encode(raw)
        assert decode(compressed,len(raw))==raw,'codec roundtrip mismatch'
        self.raw_bytes+=len(raw);self.chunks+=1
        self.f.write(PAIR.pack(len(raw),len(compressed)));self.f.write(compressed)

    def finish(self):
        assert self.raw_bytes==int(np.prod(self.shape))*2
        self.f.write(PAIR.pack(0,0));self.f.flush();os.fsync(self.f.fileno());self.f.close()
        self.tmp.replace(self.path)
        return dict(path=str(self.path),shape=self.shape,dtype='bfloat16',layout='BHLD',raw_bytes=self.raw_bytes,
            compressed_bytes=self.path.stat().st_size,chunks=self.chunks,
            every_chunk_bitwise_roundtrip=True)


def iter_chunks(path):
    with Path(path).open('rb') as f:
        assert f.read(8)==MAGIC
        size=struct.unpack('<I',f.read(4))[0];header=json.loads(f.read(size))
        total=0
        while True:
            size,packed=PAIR.unpack(f.read(PAIR.size))
            if size==packed==0:break
            payload=f.read(packed);assert len(payload)==packed
            raw=decode(payload,size);total+=size;yield raw
        assert not f.read(1) and total==int(np.prod(header['shape']))*2


def verify(path,record):
    count=0
    for raw in iter_chunks(path):count+=len(raw)
    assert count==record['raw_bytes']
    return dict(raw_bytes=count,status='passed')


def load(path,record,device='cpu'):
    import torch
    count=int(np.prod(record['shape']));data=np.empty(count,dtype=np.uint16);offset=0
    for raw in iter_chunks(path):
        chunk=np.frombuffer(raw,dtype=np.uint16);data[offset:offset+len(chunk)]=chunk;offset+=len(chunk)
    assert offset==count
    return torch.from_numpy(data).view(torch.bfloat16).reshape(record['shape']).to(device)
