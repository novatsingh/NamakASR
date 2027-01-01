"""Score each original LibriSpeech test-clean utterance independently."""
import argparse,hashlib,json,os,struct,subprocess as sp,sys
from pathlib import Path
import soundfile as sf
from rapidfuzz.distance import Levenshtein
from normalizers import EnglishTextNormalizer

root=Path(__file__).resolve().parents[1]
p=argparse.ArgumentParser(description=__doc__)
p.add_argument('directory',type=Path,help='Extracted LibriSpeech/test-clean')
p.add_argument('--engine',default='namakssr-engine',choices=['baseline22','namakasr-engine','namakasr-avx2','namakssr-engine','namakssr-avx2'])
args=p.parse_args()
audio=sorted(args.directory.glob('*/*/*.flac'))
refs={k:r for txt in args.directory.glob('*/*/*.trans.txt')
      for k,r in (line.split(' ',1) for line in txt.read_text().splitlines())}
if len(audio)!=2620 or set(refs)!={f.stem for f in audio}:sys.exit('Expected all 2,620 recordings with references')
model=root/'models/namakssr-65m.q8'
engine=root/'bin'/args.engine.replace('namakasr-', 'namakssr-')
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
norm=EnglishTextNormalizer()
def totals():return dict(utterances=0,samples=0,words=0,edits=0)
by_speaker={}
dev={'1284','1320','1995','2094','260'}
groups={'all':totals(),'outside_previous_five_speakers':totals()}
with sp.Popen([engine,model,'--worker'],stdin=sp.PIPE,stdout=sp.PIPE,
              env=dict(os.environ,NAMAK_THREADS='9'),bufsize=1<<20) as proc:
    assert proc.stdout.read(4)==b'SA15'
    for i,file in enumerate(audio):
        pcm,sr=sf.read(str(file),dtype='int16')
        assert sr==16000 and pcm.ndim==1
        proc.stdin.write(struct.pack('<II',1,len(pcm))+pcm.astype('<i2').tobytes())
        proc.stdin.flush()
        n,=struct.unpack('<I',proc.stdout.read(4))
        output=proc.stdout.read(n)
        assert len(output)==n
        a=norm(refs[file.stem]).split()
        edits=Levenshtein.distance(a,norm(output.decode()).split())
        speaker=file.stem.split('-')[0]
        rows=[groups['all'],by_speaker.setdefault(speaker,totals())]
        if speaker not in dev:rows.append(groups['outside_previous_five_speakers'])
        for row in rows:
            row['utterances']+=1
            row['samples']+=len(pcm)
            row['words']+=len(a)
            row['edits']+=edits
        if i%200==0:print(i,file.stem,file=sys.stderr,flush=True)
    proc.stdin.close()
    assert proc.wait()==0
for row in [*groups.values(),*by_speaker.values()]:
    row['wer_percent']=round(100*row['edits']/row['words'],4)
    row['seconds']=row.pop('samples')/16000
print(json.dumps(dict(dataset='LibriSpeech test-clean',unit='utterance',engine=engine.name,
    model_sha256=sha(model),engine_sha256=sha(engine),scores=groups,speakers=by_speaker),indent=2))
