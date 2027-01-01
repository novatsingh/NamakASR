"""Pace the public recording into the packaged binary and time flushed text."""
import array, json, subprocess as sp, threading, time, wave, statistics
from pathlib import Path

def exercise(app, folder):
    with wave.open(str(folder/'train.wav')) as f:
        audio=f.readframes(f.getnframes())
    onset=next(i/32 for i in range(0,len(audio),640)
               if sum(map(abs,array.array('h',audio[i:i+640])))>=320*120)
    reference=Path('examples/train.txt').read_text().strip()
    assert sp.check_output([app,'--version'],cwd=folder,text=True).strip()=='NamakASR 2.4.1 Live'
    p=sp.Popen([app,'--live'],cwd=folder,stdin=sp.PIPE,stdout=sp.PIPE,stderr=sp.PIPE)
    assert p.stderr.readline().startswith(b'Listening')
    start=time.perf_counter()
    def feed():
        for i in range(0,len(audio),640):
            buf=audio[i:i+640]
            time.sleep(max(0,start+(i+len(buf))/32000-time.perf_counter()))
            p.stdin.write(buf)
            p.stdin.flush()
        p.stdin.close()
    sender=threading.Thread(target=feed)
    sender.start()
    first=None
    delays=[]
    committed=[]
    for row in p.stdout:
        stamp=(time.perf_counter()-start)*1000
        event=json.loads(row)
        if event['final']:
            if event['text']:committed.append(event['text'])
        elif event['text']:
            delays.append(round(stamp-event['end_ms'],1))
            if first is None:
                first=round(stamp,1)
                print('First partial:',event['text'],'after',first,'ms',flush=True)
    sender.join()
    assert p.wait(timeout=30)==0
    assert first and first<len(audio)/32 and len(delays)>1
    assert ' '.join(committed)==reference,committed
    print('Live replay passed. First partial ms:',first,'from activity ms:',round(first-onset,1),'median update delay ms:',statistics.median(delays),'final:',committed)
    for raw,ok in [(bytes(640*52),True),(b'x',False)]:
        test=sp.run([app,'--live'],cwd=folder,input=raw,capture_output=True,timeout=30)
        assert (test.returncode==0)==ok
        assert all(not json.loads(row)['text'] for row in test.stdout.splitlines())
