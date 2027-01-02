"""Experimental packed four-bit checkpoint. Retains the original INT8 layout at runtime.

The codebooks are fitted to existing weights, optionally weighted by activation
statistics from a separate development corpus. No training is performed.
With supplied statistics, bias terms receive a mean-error correction.
"""
import gzip
import argparse
import ctypes
import hashlib
from pathlib import Path
import re
import struct
import subprocess as sp
import tempfile
import zlib
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
MAGIC = b"NAK4v1\0\0"
ORIGINAL_SHA = "b68a86414a20c9c24d809efbc07c9afedf2da2daed280f99a903f99b90097728"


def matrices():
    text = (ROOT/"src/weights.h").read_text()
    found = [tuple(map(int,x)) for x in re.findall(r"\{(\d+),(\d+),(\d+),(\d+),(\d+),(\d+)\}", text)]
    result = sorted((m for m in found if m[2]+m[0]*m[1]==m[3]),key=lambda m:m[2])
    assert len(result)==276 and sum(k*n for k,n,*_ in result)==63801344
    return result


def groups(m, variant):
    k,n,w,*_=m
    if variant=="pairs":
        return 2
    if w<757888 or w>66451520:
        return 0
    return 1 if w<19161536 or w>62378752 else 2


def load_stats(path):
    stats={}
    if not path:
        return stats
    with (gzip.open(path,"rb") if path.suffix==".gz" else path.open("rb")) as f:
        while header:=f.read(12):
            w,k,count=struct.unpack("<III",header)
            if count:
                avg=np.frombuffer(f.read(8*k),dtype="<f8")/count
                square=np.frombuffer(f.read(8*k),dtype="<f8")/count
                stats[w]=(avg,np.maximum(square-avg*avg,0))
    return stats


def pack(source, target, variant, expanded, stats_path=None):
    stats=load_stats(stats_path)
    data=source.read_bytes()
    assert hashlib.sha256(data).hexdigest()==ORIGINAL_SHA
    mats=matrices()
    image=bytearray(data)
    payload=bytearray()
    prev=0
    with tempfile.TemporaryDirectory() as folder:
        lib=Path(folder)/"quant.so"
        sp.run(["gcc","-std=c11","-O3","-shared","-fPIC",ROOT/"tools/quantize.c","-lm","-o",lib],check=True)
        fit=ctypes.CDLL(str(lib)).quantize
        fit.argtypes=[ctypes.c_void_p,ctypes.c_int,ctypes.c_int,ctypes.c_int,ctypes.c_void_p,ctypes.c_void_p,ctypes.c_void_p,ctypes.c_void_p]
        fit.restype=None
        for k,n,w,s,correction,bias in mats:
            g=groups((k,n,w,s,correction,bias),variant)
            payload.extend(image[prev:w])
            payload.append(g)
            prev=w+k*n
            if g==0:
                payload.extend(image[w:prev])
                continue
            layout=np.frombuffer(data,dtype=np.int8,count=k*n,offset=w).reshape(n//16,k//4,16,4)
            rows=np.ascontiguousarray(layout.transpose(0,2,1,3).reshape(n,k))
            scales=np.frombuffer(data,dtype="<f4",count=n,offset=s)
            lut=np.empty((n//g,16),dtype=np.int8)
            codes=np.empty((n,k),dtype=np.uint8)
            mean,var=stats.get(w,(np.zeros(k),np.ones(k)))
            importance=np.ascontiguousarray(np.maximum(var,np.mean(var)*0.05+1e-8),dtype=np.float32)
            fit(rows.ctypes.data,k,n,g,scales.ctypes.data,importance.ctypes.data,lut.ctypes.data,codes.ctypes.data)
            payload.extend(lut.tobytes())
            payload.extend((codes[:,::2]|(codes[:,1::2]<<4)).tobytes())
            rec=lut[np.arange(n)[:,None]//g,codes]
            image[w:prev]=rec.reshape(n//16,16,k//4,4).transpose(0,2,1,3).tobytes()
            image[correction:correction+n*4]=rec.sum(axis=1,dtype=np.int32).astype("<i4").tobytes()
            if w in stats:
                original_bias=np.frombuffer(data,dtype="<f4",count=n,offset=bias)
                corrected=original_bias+(rows.astype(np.float64)-rec)@mean*scales
                image[bias:bias+n*4]=corrected.astype("<f4").tobytes()
        payload.extend(image[prev:])
    crc=zlib.crc32(image)
    packed=MAGIC+struct.pack("<II",len(image),crc)+payload
    target.write_bytes(packed)
    if expanded:
        expanded.write_bytes(image)
    print(variant,len(packed),hashlib.sha256(packed).hexdigest(),crc,hashlib.sha256(image).hexdigest(),flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("source",type=Path)
    p.add_argument("target",type=Path)
    p.add_argument("--variant",choices=["pairs","mixed"],default="mixed")
    p.add_argument("--expanded",type=Path)
    p.add_argument("--stats",type=Path)
    a=p.parse_args()
    pack(a.source,a.target,a.variant,a.expanded,a.stats)
