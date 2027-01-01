"""Transcribe up to 64 independent short recordings per batch with one checkpoint."""
import json
import os
from pathlib import Path
import struct
import subprocess as sp
import sys
import wave

ROOT = Path(__file__).resolve().parent


def packet(clips):
    if not 1 <= len(clips) <= 64:
        raise ValueError('Batch size must be between 1 and 64')
    lengths = [len(p)//2 for p in clips]
    if any(len(p)%2 or not 2<=len(p)<=576000 for p in clips):
        raise ValueError('Batch clips must contain 1 sample to 18 seconds of PCM16')
    return struct.pack('<I'+'I'*len(clips),len(clips),*lengths) + b''.join(clips)


def read(path):
    with wave.open(path,'rb') as source:
        n=source.getnframes()
        if (source.getnchannels(),source.getsampwidth(),source.getframerate())!=(1,2,16000):
            raise ValueError('Expected mono 16 kHz PCM16 WAV')
        if not 1<=n<=288000:
            raise ValueError('Expected positive duration up to 18 seconds')
        raw=source.readframes(n)
        if len(raw)!=2*n:
            raise ValueError('Truncated recording')
        return raw


def request(worker, clips):
    worker.stdin.write(packet(clips))
    worker.stdin.flush()
    results=[]
    for _ in clips:
        header=worker.stdout.read(4)
        if len(header)!=4:
            raise RuntimeError('Batch worker exited')
        size,=struct.unpack('<I',header)
        answer=worker.stdout.read(size)
        if len(answer)!=size:
            raise RuntimeError('Incomplete batch reply')
        results.append(answer.decode())
    return results


def main(paths):
    if not paths:
        raise ValueError('Usage: ./namakssr --batch clip1.wav clip2.wav ...')
    name='namakssr-engine' if os.getenv('NAMAKSSR_ENGINE')=='namakssr-engine' else 'namakssr-avx2'
    with sp.Popen([ROOT/'bin'/name,ROOT/'models/namakssr-65m.q8','--batch'],
                  stdin=sp.PIPE,stdout=sp.PIPE) as worker:
        if worker.stdout.read(4)!=b'NB23':
            raise RuntimeError('Cannot start batch worker')
        for start in range(0,len(paths),64):
            group=paths[start:start+64]
            texts=request(worker,[read(path) for path in group])
            for path,text in zip(group,texts):
                print(json.dumps(dict(file=path,text=text),ensure_ascii=False),flush=True)
        worker.stdin.close()
        if worker.wait():
            raise RuntimeError('Batch worker failed')


if __name__=='__main__':
    try:
        main(sys.argv[1:])
    except (RuntimeError,OSError,EOFError,ValueError,wave.Error) as exc:
        raise SystemExit(str(exc))
