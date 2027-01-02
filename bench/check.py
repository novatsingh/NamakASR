"""Native streaming, blank, non-speech and CLI input checks, no network required."""
import os,subprocess as sp,sys,struct,wave,tempfile
from pathlib import Path
root=Path(__file__).resolve().parents[1]
exe=Path(sys.argv[1]).resolve() if len(sys.argv)>1 else root/'bin/namakasr25-engine'
if sys.argv[1:]==['--compat']:exe=root/'bin/namakasr25-avx2'
cmd=[exe,root/'models/namakssr-65m.q8']
def exact(p,n):
 z=p.stdout.read(n)
 assert len(z)==n
 return z
def synth(n):
 return (struct.pack('<16h',0,10,36,89,6,29,66,33,22,111,-108,54,9,-6,-17,0)*((n+15)//16))[:n*2]
with sp.Popen(cmd+['--worker'],stdin=sp.PIPE,stdout=sp.PIPE) as p:
 assert exact(p,4)==b'SA15'
 for n in (1,8000,15999,16000,159555,287999,288000,288001,400000,576123,1048500,295001,288000):
  x=synth(n)
  p.stdin.write(struct.pack('<II',1,n)+x);p.stdin.flush()
  length,=struct.unpack('<I',exact(p,4));text=exact(p,length).decode()
  print('valid reply',n,len(text))
 for n in (1,16000,288000,288001,1500001):
  p.stdin.write(struct.pack('<II',1,n)+bytes(2*n));p.stdin.flush()
  assert exact(p,4)==bytes(4)
 p.stdin.close();assert p.wait()==0
print('silence and mixed request lengths passed')
for args,data in [(['--batch'],struct.pack('<I',0)),(['--batch'],struct.pack('<II',1,288001)),(['--adaptive'],struct.pack('<I',288001)),(['--adaptive'],struct.pack('<I',16000)+b'x'),(['--worker'],struct.pack('<I',65))]:
 assert sp.run(cmd+args,input=data,capture_output=True).returncode==2
with tempfile.TemporaryDirectory() as td:
 f=Path(td)/'bad.wav';f.write_bytes(b'RIFF'+bytes(35))
 assert sp.run(cmd+[f],capture_output=True).returncode==2
 assert sp.run([exe,f,f],capture_output=True).returncode==2
print('invalid request, file and model checks passed')
