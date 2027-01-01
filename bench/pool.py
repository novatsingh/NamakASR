"""Pass three paths from run.py. Writes a combined summary on stdout."""
import sys,json,statistics as st,math
data=[json.load(open(f)) for f in sys.argv[1:]]
assert len(data)==3
for d in data[1:]:
 for key in ('executables','audio','cpu','model_sha256','allowed_processors','timed_audio_s'):
  assert d[key]==data[0][key]
out={}
for name in ['baseline21','namakssr-engine']:
 runs=[d['results'][name] for d in data]
 assert all(d['text']==runs[0]['text'] for d in runs)
 t=[v['total_s'] for d in runs for v in d['rounds']]
 warm=[v for d in runs for v in d['warm']['requests_ms']]
 cold=[v['seconds']*1000 for d in runs for v in d['cold_jfk']]
 assert (len(t),len(warm),len(cold))==(9,120,15)
 dur=data[0]['timed_audio_s']
 x=out[name]=dict(speed=dur/st.median(t),wall_s=st.median(t),speed_by_round=[dur/u for u in t],wall_by_round_s=t,errors=runs[0]['errors'],wer=runs[0]['wer'],warm_median_ms=st.median(warm),warm_p95_ms=sorted(warm)[math.ceil(.95*len(warm))-1],cold_median_ms=st.median(cold),session_warm_ms=[d['warm']['median_ms'] for d in runs],session_speed=[d['speed'] for d in runs])
 x['targets']={'speed':x['speed']>=600,'wer':x['wer']<2,'warm':x['warm_median_ms']<40}
print(json.dumps(out,indent=2))
