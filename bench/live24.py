"""Replay one untrimmed real-time prefix per speaker into a warm Linux worker."""
import argparse
import array
import json
import os
from pathlib import Path
import re
import statistics
import subprocess as sp
import sys
import time

root=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(root))
from live import events,recognize

def first_word(text):
    words=re.findall('[a-z]+',text.lower())
    return words[0] if words else ''

def replay(clip,engine):
    data=sp.check_output(['ffmpeg','-v','error','-i',clip,'-t','2','-ac','1','-ar','16000','-f','s16le','-'])
    ref=next(line.split(maxsplit=1)[1] for line in next(clip.parent.glob('*.trans.txt')).read_text().splitlines() if line.startswith(clip.stem+' '))
    start=time.perf_counter()
    position=0
    onset=None
    def read(n):
        nonlocal position,onset
        frame=data[position:position+n*2]
        if frame and onset is None and sum(map(abs,array.array('h',frame))) >= len(frame)*60:
            onset=position/32
        position+=len(frame)
        time.sleep(max(0,start+position/32000-time.perf_counter()))
        return frame
    result={'clip':clip.stem}
    for event in events(read,lambda audio:recognize(engine,audio),None):
        elapsed=round(1000*(time.perf_counter()-start),1)
        if event['text'] and not event['final']:
            result.update(speech_ms=round(elapsed-onset,1) if onset is not None else None,first_ms=elapsed,onset_ms=onset,end_ms=event['end_ms'],
                          delay_ms=round(elapsed-event['end_ms'],1),
                          first_word_correct=first_word(event['text'])==first_word(ref))
            break
    return result

if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('test_clean',type=Path)
    args=parser.parse_args()
    clips=[sorted(p.glob('*/*.flac'))[0] for p in sorted(args.test_clean.iterdir()) if p.is_dir()]
    assert len(clips)==40
    binary=os.getenv('NAMAKSSR_ENGINE','namakssr-engine')
    with sp.Popen([root/'bin'/binary,root/'models/namakssr-65m.q8','--adaptive'],stdin=sp.PIPE,stdout=sp.PIPE) as worker:
        assert worker.stdout.read(4)==b'NA20'
        results=[replay(c,worker) for c in clips]
        worker.stdin.close()
        assert worker.wait()==0
    got=[r for r in results if 'first_ms' in r]
    stats=dict(engine=binary,cpu=next(line.split(':')[1].strip() for line in Path('/proc/cpuinfo').read_text().splitlines() if line.startswith('model name')),
        samples=len(results),partial_count=len(got),under_300=sum(r['first_ms']<300 for r in got),
        speech_under_300=sum(r['speech_ms'] is not None and r['speech_ms']<300 for r in got),
        median_speech_ms=statistics.median(r['speech_ms'] for r in got if r['speech_ms'] is not None),
        first_word_correct=sum(r['first_word_correct'] for r in got),
        correct_under_300=sum(r['first_word_correct'] and r['first_ms']<300 for r in got),
        median_first_ms=statistics.median(r['first_ms'] for r in got),
        median_delay_ms=statistics.median(r['delay_ms'] for r in got))
    print(json.dumps(dict(summary=stats,results=results),indent=2))
