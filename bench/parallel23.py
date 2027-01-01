"""Throughput of independent requests with nine identical single-lane workers."""
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import os
from pathlib import Path
import queue
import struct
import subprocess as sp
import sys
import time

import soundfile as sf
from rapidfuzz.distance import Levenshtein
from normalizers import EnglishTextNormalizer

ROOT=Path(__file__).resolve().parents[1]
DIRECTORY=Path(sys.argv[1])
MODEL=ROOT/'models/namakssr-65m.q8'
NORMALIZE=EnglishTextNormalizer()
THREADS=9


def packet(path):
    a,rate=sf.read(path,dtype='int16')
    assert rate==16000 and a.ndim==1
    return struct.pack('<II',1,len(a))+a.astype('<i2').tobytes()


def request(worker, data):
    worker.stdin.write(data)
    worker.stdin.flush()
    size,=struct.unpack('<I',worker.stdout.read(4))
    reply=worker.stdout.read(size)
    assert len(reply)==size
    return reply.decode()


def score(engine,inputs,refs):
    binary=ROOT/'bin'/engine
    env={k:v for k,v in os.environ.items() if not k.startswith(('NAMAK','OMP_','GOMP_'))}
    env['NAMAK_THREADS']='1'
    jobs=queue.Queue()
    # Longest first limits tail idle time. No clipping or changing boundaries.
    for item in sorted(inputs.items(),key=lambda pair:-len(pair[1])):
        jobs.put(item)
    warm=packet(ROOT/'examples/train.wav')
    workers=[]
    def consume(worker):
        outputs={}
        while True:
            try:
                key,data=jobs.get_nowait()
            except queue.Empty:
                return outputs
            outputs[key]=request(worker,data)
    try:
        for _ in range(THREADS):
            p=sp.Popen([binary,MODEL,'--worker'],env=env,stdin=sp.PIPE,stdout=sp.PIPE,bufsize=1<<20)
            workers.append(p)
            assert p.stdout.read(4)==b'SA15'
            request(p,warm)
        with ThreadPoolExecutor(max_workers=THREADS) as pool:
            start=time.perf_counter_ns()
            texts={}
            for result in pool.map(consume,workers):
                texts.update(result)
            elapsed=(time.perf_counter_ns()-start)/1e9
    finally:
        for p in workers:
            p.stdin.close()
            assert p.wait()==0
    assert texts.keys()==refs.keys()
    edits=words=0
    output=hashlib.sha256()
    for key in sorted(refs):
        a=NORMALIZE(refs[key]).split()
        edits+=Levenshtein.distance(a,NORMALIZE(texts[key]).split())
        words+=len(a)
        output.update((key+'\n'+texts[key]+'\n').encode())
    assert words==53027
    return dict(engine=engine,engine_sha256=hashlib.sha256(binary.read_bytes()).hexdigest(),
                elapsed_s=elapsed,speed_x=duration/elapsed,words=words,edits=edits,
                wer_percent=round(100*edits/words,4),output_sha256=output.hexdigest())


refs={k:v for f in DIRECTORY.glob('*/*/*.trans.txt')
      for k,v in (line.split(' ',1) for line in f.read_text().splitlines())}
inputs={f.stem:packet(f) for f in sorted(DIRECTORY.glob('*/*/*.flac'))}
assert len(inputs)==2620 and inputs.keys()==refs.keys()
duration=sum(len(v)-8 for v in inputs.values())/32000
digest=hashlib.sha256()
for k,v in inputs.items():
    digest.update((k+'\n'+refs[k]+'\n').encode()+v)
results=[]
for engine in ['baseline22','namakssr-engine']:
    row=score(engine,inputs,refs)
    print(row,file=sys.stderr,flush=True)
    results.append(row)
print(json.dumps(dict(clips=len(inputs),seconds=duration,workers=THREADS,threads_per_worker=1,
                      affinity=sorted(os.sched_getaffinity(0)),corpus_sha256=digest.hexdigest(),
                      model_sha256=hashlib.sha256(MODEL.read_bytes()).hexdigest(),results=results),indent=2))
