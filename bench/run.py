"""Run from a directory containing the five reconstructed pairs plus jfk.wav."""
import hashlib,json,math,os,platform,statistics as st,struct,subprocess as sp,sys,time,wave
from pathlib import Path
from normalizers import EnglishTextNormalizer
from rapidfuzz.distance import Levenshtein
R=Path(__file__).resolve().parents[1]/'bin'
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
clock=time.perf_counter_ns
modern='--fast23' in sys.argv
if modern:sys.argv.remove('--fast23')
names=['baseline22','namakssr-engine'] if modern else ['baseline21','baseline22']
model=R.parent/'models/namakssr-65m.q8'
ids=['1284','1995','260','1320','2094']
norm=EnglishTextNormalizer()
env={k:v for k,v in os.environ.items() if not k.startswith(('NAMAK_','NAMAK','SALT_','NOVA','OMP_','GOMP_'))}
env['NAMAK_THREADS']=env['SALT_THREADS']='9'
expected=['942234ce87f15fda','c7a7487a46689101','5e99b0c4092c9d1d','1396febaf5cfd2d8','69ffac1df2645b72','59dfb9a4acb36fe2a2affc14bacbee2920ff435cb13cc314a08c13f66ba7860e']
audio={}
for key,h in zip(ids+['jfk'],expected):
 path=key+'.wav'
 with wave.open(path) as w:
  assert (w.getframerate(),w.getsampwidth(),w.getnchannels())==(16000,2,1)
  assert sha(path).startswith(h)
  audio[key]={'sha256':sha(path),'seconds':w.getnframes()/16000}
 if key in ids:audio[key]['reference_sha256']=sha(key+'.txt')
duration=sum(audio[k]['seconds'] for k in ids[:3])
data={'audio':audio,'host':platform.platform(),'cpu':next(v.split(':')[1].strip() for v in open('/proc/cpuinfo') if v.startswith('model name')),'allowed_processors':sorted(os.sched_getaffinity(0)),'threads_max':9,'timed_audio_s':duration,'model_sha256':sha(model),'executables':{x:sha(R/x) for x in names},'results':{}}
assert data['model_sha256']=='b68a86414a20c9c24d809efbc07c9afedf2da2daed280f99a903f99b90097728'
assert data['executables']['baseline22']=='46fb6d41a0db02e66a15e56a9a4dc3d23521bb1e3cd0f973ace5208ca93c7db6'
if not modern:assert data['executables']['baseline21']=='903689e74d7d702c5f3117f18bfdfa00d390ac4e8cbe8131020a81d0784e5807'
res=data['results']
def cli(n,f):
 cmd=[R/n,model,f+'.wav']
 t=clock();p=sp.run(cmd,env=env,capture_output=True,check=True);elapsed=(clock()-t)/1e9
 out=p.stdout.decode().strip()
 row=res[n]
 if f in row['text']:assert out==row['text'][f], (n,f,"unstable output")
 else:row['text'][f]=out
 return {'seconds':elapsed,'log':p.stderr.decode().strip()}
def warm(n):
 ts=[]
 with sp.Popen([R/n,model,'--adaptive'],env=env,stdin=sp.PIPE,stdout=sp.PIPE) as p:
  assert p.stdout.read(4)==b'NA20'
  for _ in range(41):
   t=clock()
   with wave.open('jfk.wav','rb') as w:b=w.readframes(w.getnframes())
   p.stdin.write(struct.pack('<I',len(b)//2)+b);p.stdin.flush()
   length,cost,tokens=struct.unpack('<IfI',p.stdout.read(12))
   raw=p.stdout.read(length)
   ts.append((clock()-t)/1e6)
   assert raw.decode().strip()==res[n]['text']['jfk']
  p.stdin.close();assert p.wait()==0
 return {'excluded_first_ms':ts[0],'requests_ms':ts[1:],'median_ms':st.median(ts[1:]),'p95_ms':sorted(ts[1:])[37]}
for n in names:
 res[n]={'text':{},'cold_jfk':[],'rounds':[],'wer_by_file':{}}
for i in range(6 if modern else 3):
 for n in names[::1 if i%2==0 else -1]:
  run={f:cli(n,f) for f in ids[:3]}
  total=sum(v['seconds'] for v in run.values())
  res[n]['rounds'].append({'files':run,'total_s':total})
  print(n,i,round(total,4),round(duration/total,1),flush=True)
for i in range(5):
 for n in names[::1 if i%2 else -1]:res[n]['cold_jfk'].append(cli(n,'jfk'))
sessions={n:[] for n in names}
for i in range(4 if modern else 1):
 for n in (names if i%2==0 else names[::-1]):
  sessions[n].append(warm(n))
for n in names:
 r=res[n]
 ts=[t for session in sessions[n] for t in session['requests_ms']]
 r['warm']={'excluded_first_ms':[x['excluded_first_ms'] for x in sessions[n]],
            'requests_ms':ts,'median_ms':st.median(ts),'p95_ms':sorted(ts)[math.ceil(.95*len(ts))-1]}
 r['cold_jfk_median_ms']=1000*st.median(v['seconds'] for v in r['cold_jfk'])
 r['wall_s']=st.median(v['total_s'] for v in r['rounds'])
 r['speed']=duration/r['wall_s']
 r['extra_files']={f:cli(n,f) for f in ids[3:]}
 words=errors=0
 for f in ids:
  a=norm(Path(f+'.txt').read_text()).split();b=norm(r['text'][f]).split()
  edits=list(Levenshtein.editops(a,b));err=Levenshtein.distance(a,b)
  assert err==len(edits)
  words+=len(a);errors+=err
  r['wer_by_file'][f]={'words':len(a),'errors':err,'wer':100*err/len(a),**{k:sum(e.tag==k for e in edits) for k in ('insert','delete','replace')}}
 assert words==6825
 r.update(words=words,errors=errors,wer=errors*100/words)
 r['targets']={'speed':r['speed']>=(700 if modern else 600),'five_file_wer':r['wer']<2,'warm':r['warm']['median_ms']<40}
 print(n,r['speed'],errors,r['wer'],r['warm']['median_ms'],r['warm']['p95_ms'],flush=True)
if modern:
 for r in res.values():
  r['text_sha256']={k:hashlib.sha256(v.encode()).hexdigest() for k,v in r.pop('text').items()}
else:
 res['namakssr-engine']=res.pop('baseline22')
output=Path(sys.argv[1] if len(sys.argv)>1 else 'rerun.json')
with output.open('x') as f:json.dump(data,f,indent=2)
