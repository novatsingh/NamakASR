from pathlib import Path
import soundfile as sf,hashlib,wave
expected={'1284':(62,'942234ce87f15fda'),'1320':(58,'1396febaf5cfd2d8'),'1995':(71,'c7a7487a46689101'),'2094':(59,'69ffac1df2645b72'),'260':(81,'5e99b0c4092c9d1d')}
for sp,(n,h) in expected.items():
 root=Path('LibriSpeech/test-clean')/sp
 src=sorted(root.glob('*/*.flac'))[:n]
 refs=dict(l.split(' ',1) for p in root.glob('*/*.trans.txt') for l in p.read_text().splitlines())
 assert len(src)==n
 b=b''.join(sf.read(str(f),dtype='int16')[0].tobytes() for f in src)
 import struct
 # WAV INFO software tag from the upstream fixtures, independent of local FFmpeg version
 header=bytes.fromhex('57415645666d74201000000001000100803e0000007d0000020010004c4953541a000000494e464f495346540d000000')+b'Lavf63.1.102\0\0data'+struct.pack('<I',len(b))
 wav=b'RIFF'+struct.pack('<I',len(header)+len(b))+header+b
 assert hashlib.sha256(wav).hexdigest()[:16]==h
 Path(sp+'.wav').write_bytes(wav)
 Path(sp+'.txt').write_text(' '.join(refs[f.stem] for f in src))
 print(sp,len(b)/32000,h)
assert hashlib.sha256(Path('jfk.wav').read_bytes()).hexdigest()=='59dfb9a4acb36fe2a2affc14bacbee2920ff435cb13cc314a08c13f66ba7860e'
