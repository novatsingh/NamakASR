"""Losslessly rearrange the calibrated 2.5 checkpoint for blocked W4A8 inference."""
import argparse
import hashlib
from pathlib import Path
import struct
import zlib
import numpy as np
from pack25 import matrices, groups

INPUT_SHA = '59bb63241eeb96e05971db7469e1b1ca4c4677d7f8d7bb56f90d65a87690d02f'

def pack(source, target):
    data=source.read_bytes()
    if hashlib.sha256(data).hexdigest()!=INPUT_SHA:
        raise ValueError("Expected the calibrated NamakASR 2.5 compact model")
    image=bytearray()
    p=16
    last=0
    for m in matrices():
        k,n,w,*_=m
        image.extend(data[p:p+w-last])
        p+=w-last
        group=data[p]
        p+=1
        if group!=groups(m,'mixed') or k%16 or n%16:
            raise ValueError("Unknown matrix layout")
        last=w+k*n
        if not group:
            image.extend(data[p:p+k*n])
            p+=k*n
            continue
        # Within each 16-channel tile the four lanes use channels 0,4,8,12.
        tables=np.frombuffer(data,np.uint8,n*16//group,p).reshape(n//16,4,4//group,16)
        image.extend(tables.transpose(0,2,1,3).tobytes())
        p+=tables.size
        pairs=np.frombuffer(data,np.uint8,n*k//2,p).reshape(n,k//2)
        p+=pairs.size
        codes=np.stack((pairs&15,pairs>>4),axis=-1).reshape(n//16,4,4,k//16,16)
        codes=codes.transpose(0,3,2,1,4)
        image.extend((codes[:,:,:2]|(codes[:,:,2:]<<4)).tobytes())
    image.extend(data[p:])
    # The leading 64 bytes are reserved by the original image.
    image[:16]=struct.pack('<8sII',b'NAK4v2',len(image),2)
    target.write_bytes(image)
    print(len(image),hashlib.sha256(image).hexdigest(),zlib.crc32(image))

if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('source',type=Path)
    parser.add_argument('target',type=Path)
    args=parser.parse_args()
    pack(args.source,args.target)
