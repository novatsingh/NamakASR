"""Offline integration tests for the 2.3 CLI and stream boundaries."""
from pathlib import Path
from tempfile import TemporaryDirectory
import json
import os
import struct
import subprocess as sp
import wave
from live import events, RATE

base = Path(__file__).resolve().parent
sample = base/'examples/train.wav'
expected = sample.with_suffix('.txt').read_text().strip()
with wave.open(str(sample)) as wav:
    audio = wav.readframes(wav.getnframes())


def invoke(*args, data=b'', ok=True):
    p = sp.run([base/'namakasr',*args],input=data,capture_output=True,timeout=90)
    assert (p.returncode==0)==ok and b'Traceback' not in p.stderr, p.stderr
    return [json.loads(row) for row in p.stdout.splitlines()] if ok else []


for name in ('namakasr','namakssr'):
    version = sp.check_output([base/name,'--version'],text=True)
    assert version.startswith('NamakASR 2.6.0 Live')
results=invoke('--live',sample,'--partial-ms','1200')
assert any(not r['final'] for r in results)
assert ' '.join(r['text'] for r in results if r['final'] and r['text'])==expected
raw_results=invoke('--live','--partial-ms','0',data=audio)
assert raw_results==[r for r in results if r['final']]
assert not invoke('--live',data=b'')
invoke('--live',data=b'x',ok=False)
invoke('--live','--partial-ms','-2',ok=False)

# A stream longer than the context window must commit contiguous samples
# even with no silence at all. Exercise the actual endpoint state machine.
for raw in (struct.pack('<h',1000)*(RATE*37+1),bytes(RATE*2*19),audio*9):
    pieces=[]
    cursor=0
    def read(n):
        global cursor
        chunk=raw[cursor:cursor+n*2]
        cursor+=len(chunk)
        return chunk
    rows=list(events(read,lambda chunk:pieces.append(chunk) or '',0))
    assert b''.join(pieces)==raw
    assert max(map(len,pieces))<=16*RATE*2
    assert all(x['end_ms']==y['start_ms'] for x,y in zip(rows,rows[1:]))

with TemporaryDirectory() as tmp:
    sil=Path(tmp)/'blank.wav'
    with wave.open(str(sil),'wb') as f:
        f.setparams((1,2,RATE,0,'NONE',''))
        f.writeframes(bytes(RATE*2))
    batch=invoke('--batch',sil,sample,sil,sample)
    assert [r['text'] for r in batch]==['',expected,'',expected]
    assert len(invoke('--batch',*([sil]*65)))==65
    invoke('--batch',sample.with_suffix('.txt'),ok=False)
    with wave.open(str(sil),'wb') as f:
        f.setparams((1,2,RATE,0,'NONE',''))
        f.writeframes(bytes(18*RATE*2+2))
    invoke('--batch',sil,ok=False)
print('Streaming revisions, phrase boundaries, input checks and ordered batches passed.')
