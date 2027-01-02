"""Matched warm recognition measurements with independent reference transcripts."""
import argparse
import hashlib
from concurrent.futures import ThreadPoolExecutor
import json
import math
import os
from pathlib import Path
import queue
import statistics
import struct
import subprocess as sp
import time

import soundfile
from rapidfuzz.distance import Levenshtein
from normalizers import EnglishTextNormalizer

ROOT = Path(__file__).resolve().parents[1]
NORMALIZE = EnglishTextNormalizer()


def sha(path):
    with Path(path).open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def packet(path):
    pcm, rate = soundfile.read(path, dtype="int16")
    assert rate == 16000 and pcm.ndim == 1
    return struct.pack("<II", 1, len(pcm)) + pcm.astype("<i2").tobytes()


def request(worker, data):
    start = time.perf_counter_ns()
    worker.stdin.write(data)
    worker.stdin.flush()
    header = worker.stdout.read(4)
    if len(header) != 4:
        raise RuntimeError("Worker ended without a reply")
    size, = struct.unpack("<I", header)
    if size > 1 << 20:
        raise RuntimeError("Invalid reply size")
    raw = worker.stdout.read(size)
    if len(raw) != size:
        raise RuntimeError("Truncated reply")
    return raw.decode(), (time.perf_counter_ns()-start)/1e6


def score(directory, entries, workers, limit=0, rounds=1):
    refs = {k: v for f in directory.glob("*/*/*.trans.txt")
            for k, v in (line.split(" ", 1) for line in f.read_text().splitlines())}
    paths = sorted(directory.glob("*/*/*.flac"))
    assert len(paths) == len(refs) and set(refs) == {p.stem for p in paths}
    if limit:
        # Sample evenly across the sorted speaker/chapter list. Development only.
        paths = paths[::math.ceil(len(paths)/limit)]
    inputs = {p.stem: packet(p) for p in paths}
    refs = {k: refs[k] for k in inputs}
    digest = hashlib.sha256()
    for key, data in inputs.items():
        digest.update((key+"\n"+refs[key]+"\n").encode()+data)
    duration = sum(len(data)-8 for data in inputs.values())/32000
    results = []
    for rnd in range(rounds):
        for label, binary, model in (entries if rnd%2 == 0 else entries[::-1]):
            env = {k:v for k,v in os.environ.items() if not k.startswith(("NAMAK","OMP_","GOMP_"))}
            env["NAMAK_THREADS"] = "1" if workers > 1 else str(len(os.sched_getaffinity(0)))
            jobs = queue.Queue()
            for item in sorted(inputs.items(),key=lambda pair:-len(pair[1])) if workers > 1 else inputs.items():
                jobs.put(item)
            procs = []
            warm = packet(ROOT/"examples/train.wav")
            before = time.perf_counter()
            try:
                for _ in range(workers):
                    p = sp.Popen([binary,model,"--worker"],env=env,stdin=sp.PIPE,stdout=sp.PIPE,bufsize=1<<20)
                    procs.append(p)
                    assert p.stdout.read(4)==b"SA15"
                    request(p,warm)
                startup = time.perf_counter()-before
                def consume(p):
                    got={}
                    while True:
                        try:
                            key, data = jobs.get_nowait()
                        except queue.Empty:
                            return got
                        got[key] = request(p,data)
                start = time.perf_counter()
                with ThreadPoolExecutor(max_workers=workers) as pool:
                    texts={}
                    for rows in pool.map(consume,procs):
                        texts.update(rows)
                elapsed=time.perf_counter()-start
                rss = peak = pss = 0
                for p in procs:
                    stats = Path(f"/proc/{p.pid}/status").read_text().splitlines()
                    rss += int(next(x.split()[1] for x in stats if x.startswith("VmRSS:")))
                    peak += int(next(x.split()[1] for x in stats if x.startswith("VmHWM:")))
                    rollup = Path(f"/proc/{p.pid}/smaps_rollup").read_text().splitlines()
                    pss += int(next(x.split()[1] for x in rollup if x.startswith("Pss:")))
            finally:
                for p in procs:
                    p.stdin.close()
                    if p.wait(timeout=30):
                        raise RuntimeError("Worker failed")
            assert texts.keys()==refs.keys()
            hyp=hashlib.sha256()
            edits=words=0
            for key in sorted(refs):
                actual=texts[key][0]
                original=NORMALIZE(refs[key]).split()
                edits += Levenshtein.distance(original,NORMALIZE(actual).split())
                words += len(original)
                hyp.update((key+"\n"+actual+"\n").encode())
            times=sorted(t for s,t in texts.values())
            row=dict(label=label,round=rnd,engine_sha256=sha(binary),model_sha256=sha(model),
                     model_bytes=Path(model).stat().st_size,words=words,edits=edits,
                     wer_percent=round(100*edits/words,4),wall_seconds=elapsed,speed_x=duration/elapsed,
                     median_ms=statistics.median(times),p95_ms=times[math.ceil(.95*len(times))-1],
                     startup_and_warm_s=startup,sum_worker_rss_KiB=rss,sum_worker_peak_rss_KiB=peak,sum_worker_pss_KiB=pss,output_sha256=hyp.hexdigest())
            print(json.dumps(row),flush=True)
            results.append(row)
    return dict(dataset=directory.name,clips=len(inputs),seconds=duration,workers=workers,
                threads_per_worker=1 if workers>1 else len(os.sched_getaffinity(0)),
                cpu=next(x.split(":",1)[1].strip() for x in Path("/proc/cpuinfo").read_text().splitlines() if x.startswith("model name")),
                affinity=sorted(os.sched_getaffinity(0)),corpus_sha256=digest.hexdigest(),results=results)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory",type=Path)
    parser.add_argument("--entry",nargs=3,action="append",required=True,metavar=("LABEL","ENGINE","MODEL"))
    parser.add_argument("--workers",type=int,choices=[1,9],default=9)
    parser.add_argument("--limit",type=int,default=0)
    parser.add_argument("--rounds",type=int,default=1)
    parser.add_argument("--out",type=Path,required=True)
    args=parser.parse_args()
    assert not args.limit or args.directory.name.startswith("dev-")
    args.out.write_text(json.dumps(score(args.directory,args.entry,args.workers,args.limit,args.rounds),indent=2)+"\n")
