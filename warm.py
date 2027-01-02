#!/usr/bin/env python3
"""One model load. Send a WAV path per line or pass a list on the command line."""
import sys,subprocess as sp,struct,wave,json,time
from pathlib import Path
from model import engine_name, model_path
from audio_input import short_clip
root=Path(__file__).resolve().parent
def transcribe(worker,path):
 start=time.perf_counter()
 data=short_clip(path);n=len(data)//2
 worker.stdin.write(struct.pack('<I',n)+data);worker.stdin.flush()
 size,cost,tokens=struct.unpack('<IfI',worker.stdout.read(12))
 output=worker.stdout.read(size)
 if len(output)!=size:raise RuntimeError('Incomplete reply')
 return dict(file=path,ms=round((time.perf_counter()-start)*1000,3),text=output.decode())
engine=engine_name()
with sp.Popen([root/'bin'/engine,model_path(),'--adaptive'],stdin=sp.PIPE,stdout=sp.PIPE) as w:
 if w.stdout.read(4)!=b'NA20':sys.exit('Startup failed')
 print('Ready for audio paths',file=sys.stderr)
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
