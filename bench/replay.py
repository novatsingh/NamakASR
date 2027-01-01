"""Replay one complete dev-other recording per speaker at normal speed."""
import argparse
import hashlib
import json
import math
from pathlib import Path
import statistics
import subprocess as sp
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from live import events, recognize
from live24 import first_word


def replay(clip, worker):
    lines = next(clip.parent.glob('*.trans.txt')).read_text().splitlines()
    ref = next(row.split(' ', 1)[1] for row in lines if row.startswith(clip.stem + ' '))
    pcm = sp.check_output(['ffmpeg', '-v', 'error', '-i', clip, '-ac', '1',
                           '-ar', '16000', '-f', 's16le', '-'])
    pos = 0
    started = time.perf_counter()

    def feed(samples):
        nonlocal pos
        frame = pcm[pos:pos + samples * 2]
        pos += len(frame)
        time.sleep(max(0, started + pos / 32000 - time.perf_counter()))
        return frame

    updates = []
    final = []
    for event in events(feed, lambda data: recognize(worker, data), None):
        stamp = round((time.perf_counter() - started) * 1000, 2)
        if final or event['text']:
            updates.append((stamp, first_word(' '.join(final + [event['text']]))))
        if event['final'] and event['text']:
            final.append(event['text'])
    finish = 1000 * (time.perf_counter() - started)
    correct = first_word(ref)
    stable = None
    for stamp, word in reversed(updates):
        if word != correct:
            break
        stable = stamp
    return dict(clip=clip.stem, reference=ref, transcript=' '.join(final),
                first_ms=updates[0][0] if updates else None,
                first_correct=bool(updates and updates[0][1] == correct),
                stable_correct_ms=stable, drain_ms=round(finish - len(pcm) / 32, 2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('dev_other', type=Path)
    args = parser.parse_args()
    clips = [sorted(folder.glob('*/*.flac'))[0]
             for folder in sorted(args.dev_other.iterdir()) if folder.is_dir()]
    tuned = json.loads((ROOT / 'docs/live24.json').read_text())['results']
    used = {row['clip'].split('-')[0] for row in tuned}
    if len(clips) != 33 or any(c.stem.split('-')[0] in used for c in clips):
        parser.error('Expected 33 speakers separate from the detector tuning set')
    engine = ROOT / 'bin/namakssr-engine'
    with sp.Popen([engine, ROOT / 'models/namakssr-65m.q8', '--adaptive'],
                  stdin=sp.PIPE, stdout=sp.PIPE) as worker:
        if worker.stdout.read(4) != b'NA20':
            raise RuntimeError('Worker startup failed')
        recognize(worker, bytes(32000))
        rows = [replay(clip, worker) for clip in clips]
        worker.stdin.close()
        if worker.wait():
            raise RuntimeError('Worker exited with an error')
    summary = dict(samples=len(rows), first_correct=sum(r['first_correct'] for r in rows),
                   engine_sha256=hashlib.sha256(engine.read_bytes()).hexdigest(),
                   cpu=next(x.split(':')[1].strip() for x in Path('/proc/cpuinfo').read_text().splitlines()
                            if x.startswith('model name')))
    for key in ('first_ms', 'stable_correct_ms', 'drain_ms'):
        times = sorted(r[key] for r in rows if r[key] is not None)
        summary[key] = dict(count=len(times), median=statistics.median(times) if times else None,
                            p95=times[math.ceil(len(times) * .95) - 1] if times else None)
    print(json.dumps(dict(summary=summary, results=rows), indent=2))


if __name__ == '__main__':
    main()
