"""Serial, independent utterances. Time the warm PCM request through the reply."""
import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import statistics
import struct
import subprocess
import sys
import time

import soundfile
from rapidfuzz.distance import Levenshtein
from normalizers import EnglishTextNormalizer

ROOT = Path(__file__).resolve().parents[1]


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def run(directory, name):
    model = ROOT/'models/namakssr-65m.q8'
    binary = ROOT/'bin'/name
    files = sorted(directory.glob('*/*/*.flac'))
    refs = {k:v for f in directory.glob('*/*/*.trans.txt')
            for k,v in (s.split(' ',1) for s in f.read_text().splitlines())}
    assert len(files) == len(refs) == 2620 and set(refs) == {f.stem for f in files}
    assert digest(model) == 'b68a86414a20c9c24d809efbc07c9afedf2da2daed280f99a903f99b90097728'
    normalize = EnglishTextNormalizer()
    corpus = hashlib.sha256()
    hypotheses = hashlib.sha256()
    times, speakers = [], {}
    env = {k:v for k,v in os.environ.items() if not k.startswith(('NAMAK','OMP_','GOMP_'))}
    env['NAMAK_THREADS'] = '9'
    with subprocess.Popen([binary,model,'--worker'],env=env,bufsize=1<<20,
                          stdin=subprocess.PIPE,stdout=subprocess.PIPE) as worker:
        assert worker.stdout.read(4)==b'SA15'
        def request(packet):
            start = time.perf_counter_ns()
            worker.stdin.write(packet)
            worker.stdin.flush()
            size, = struct.unpack('<I',worker.stdout.read(4))
            text = worker.stdout.read(size)
            elapsed = time.perf_counter_ns()-start
            assert len(text)==size
            return text.decode(),elapsed
        # Warm the model and threads with the bundled example outside the test set.
        a, sr = soundfile.read(ROOT/'examples/train.wav',dtype='int16')
        assert sr==16000
        request(struct.pack('<II',1,len(a))+a.astype('<i2').tobytes())
        for i, path in enumerate(files,1):
            pcm,sr = soundfile.read(path,dtype='int16')
            assert sr==16000 and pcm.ndim==1
            packet=struct.pack('<II',1,len(pcm))+pcm.astype('<i2').tobytes()
            ref=refs[path.stem]
            corpus.update((path.stem+'\n'+ref+'\n').encode()+packet)
            text,elapsed=request(packet)
            hypotheses.update((path.stem+'\n'+text+'\n').encode())
            times.append(elapsed/1e6)
            original,actual=normalize(ref).split(),normalize(text).split()
            group=speakers.setdefault(path.stem.split('-')[0],dict(clips=0,samples=0,words=0,
                                        insert=0,delete=0,replace=0))
            group['clips']+=1
            group['samples']+=len(pcm)
            group['words']+=len(original)
            for edit in Levenshtein.editops(original,actual):
                group[edit.tag]+=1
            if i%200==0:print(name,i,flush=True,file=sys.stderr)
        worker.stdin.close()
        assert worker.wait()==0
    total={key:sum(row[key] for row in speakers.values()) for key in group}
    assert len(speakers)==40 and total['words']==53027 and total['clips']==2620
    for row in [total,*speakers.values()]:
        row['edits']=row['insert']+row['delete']+row['replace']
        row['wer_percent']=round(100*row['edits']/row['words'],4)
    total.update(audio_seconds=total['samples']/16000,request_seconds=sum(times)/1000,
                 speed_x=total['samples']/16/sum(times),median_ms=statistics.median(times),
                 p95_ms=sorted(times)[math.ceil(.95*len(times))-1])
    return dict(engine=name,engine_sha256=digest(binary),model_sha256=digest(model),
                cpu=next(x.split(':')[1].strip() for x in Path('/proc/cpuinfo').read_text().splitlines()
                         if x.startswith('model name')),affinity=sorted(os.sched_getaffinity(0)),
                thread_limit=9,corpus_sha256=corpus.hexdigest(),output_sha256=hypotheses.hexdigest(),
                totals=total,speakers=speakers)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('directory',type=Path)
    parser.add_argument('engine',choices=['baseline22','namakasr-engine','namakssr-engine'])
    args=parser.parse_args()
    print(json.dumps(run(args.directory,args.engine.replace('namakasr-', 'namakssr-')),indent=2))
