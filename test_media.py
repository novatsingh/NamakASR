"""Exercise real encodings, resampling, command modes and invalid inputs."""
import json
from pathlib import Path
import shutil
import subprocess as sp
from tempfile import TemporaryDirectory

ROOT=Path(__file__).resolve().parent
SAMPLE=ROOT/'examples/train.wav'
EXPECTED=SAMPLE.with_suffix('.txt').read_text().strip()
FORMATS={
    'stereo24.wav':['-ar','44100','-ac','2','-c:a','pcm_s24le'],
    'float.wav':['-ar','48000','-c:a','pcm_f32le'],
    'mpeg2.mp3':['-ar','22050','-c:a','libmp3lame','-b:a','64k'],
    'audio.flac':['-ar','44100','-ac','2'],
    'audio.aac':['-c:a','aac','-b:a','128k'],
    'audio.m4a':['-c:a','aac','-b:a','128k'],
    'audio.ogg':['-c:a','libvorbis','-q:a','5'],
    'audio.opus':['-c:a','libopus','-b:a','64k'],
    'audio.aiff':['-ar','44100','-c:a','pcm_s16be'],
    'audio.wma':['-c:a','wmav2','-ar','44100','-b:a','128k'],
    'video.mp4':['-c:a','aac','-b:a','128k','-c:v','libx264'],
    'video.webm':['-c:a','libopus','-b:a','64k','-c:v','libvpx'],
}

def cli(*args):
    return sp.check_output([ROOT/'namakasr',*args],text=True,timeout=90).strip()

def main():
    if not shutil.which('ffmpeg'):
        raise SystemExit('Install FFmpeg to run media tests')
    with TemporaryDirectory(prefix='Namak audio ') as tmp:
        paths=[]
        for name,options in FORMATS.items():
            path=Path(tmp)/name
            video=['-f','lavfi','-i','color=c=black:s=64x64:r=5','-shortest'] if name.startswith('video') else []
            sp.run(['ffmpeg','-nostdin','-v','error','-y','-i',SAMPLE,*video,*options,path],check=True)
            text=cli(path)
            assert text==EXPECTED,(name,text,EXPECTED)
            paths.append(path)
            print(f'{name}: exact transcript',flush=True)
        for mode in ('--warm','--batch'):
            rows=[json.loads(x) for x in cli(mode,*paths).splitlines()]
            assert len(rows)==len(paths) and all(r['text']==EXPECTED for r in rows),rows
        final=[json.loads(x) for x in cli('--live',paths[3],'--partial-ms','0').splitlines()]
        assert ' '.join(x['text'] for x in final if x['final'] and x['text'])==EXPECTED
        corrupt=Path(tmp)/'invalid.wav'
        corrupt.write_bytes(b'RIFF'+bytes(64))
        assert sp.run([ROOT/'namakasr',corrupt],capture_output=True).returncode!=0
        assert sp.run([ROOT/'namakasr','--batch',corrupt],capture_output=True).returncode!=0
    print('All format, batch, warm, replay and invalid-file checks passed.')

if __name__=='__main__':main()
