#!/usr/bin/env python3
"""One model load. Send a WAV path per line or pass a list on the command line."""
import os,sys,subprocess as sp,struct,wave,json,time
from pathlib import Path
root=Path(__file__).resolve().parent
def transcribe(worker,path):
 start=time.perf_counter()
 with wave.open(path,'rb') as w:
  n=w.getnframes()
  if (w.getframerate(),w.getnchannels(),w.getsampwidth())!=(16000,1,2) or not 1<=n<=288000:
   raise ValueError('Expected 16 kHz mono PCM16 WAV, up to 18 seconds')
  data=w.readframes(n)
  if len(data)!=n*2:raise ValueError('Truncated WAV')
 worker.stdin.write(struct.pack('<I',n)+data);worker.stdin.flush()
 size,cost,tokens=struct.unpack('<IfI',worker.stdout.read(12))
 output=worker.stdout.read(size)
 if len(output)!=size:raise RuntimeError('Incomplete reply')
 return dict(file=path,ms=round((time.perf_counter()-start)*1000,3),text=output.decode())
engine='namakssr-engine' if os.environ.get('NAMAKSSR_ENGINE')=='namakssr-engine' else 'namakssr-avx2'
with sp.Popen([root/'bin'/engine,root/'models/namakssr-65m.q8','--adaptive'],stdin=sp.PIPE,stdout=sp.PIPE) as w:
 if w.stdout.read(4)!=b'NA20':sys.exit('Startup failed')
 print('Ready for WAV paths',file=sys.stderr)
 failed=False
 for path in sys.argv[1:] or sys.stdin:
  path=path.rstrip('\r\n')
  if not path:continue
  try:print(json.dumps(transcribe(w,path),ensure_ascii=False),flush=True)
  except (ValueError,OSError,EOFError,wave.Error) as e:
   failed=True
   print(json.dumps(dict(file=path,error=str(e))),flush=True)
 w.stdin.close()
 if w.wait() or failed:sys.exit(1)
