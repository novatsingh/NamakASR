"""Read normalized mono 16 kHz PCM for batch, warm and file replay modes."""
from contextlib import contextmanager
from pathlib import Path
import subprocess as sp
import wave

RATE = 16000
MAX_SAMPLES = 3600*RATE
FORMATS = "aac,ac3,aiff,amr,ape,asf,au,avi,eac3,flac,matroska,webm,mov,mp4,m4a,3gp,3g2,mj2,mp3,mpeg,mpegts,ogg,wav,wv"


@contextmanager
def reader(path, maximum=MAX_SAMPLES):
    path=Path(path).resolve(strict=True)
    if not path.is_file() or not 0<path.stat().st_size<=256*1024*1024:
        raise ValueError("Choose a local audio or video file under 256 MiB")
    source=None
    try:
        source=wave.open(str(path),"rb")
    except (wave.Error,EOFError):
        pass
    if source:
        if (source.getnchannels(),source.getsampwidth(),source.getframerate())==(1,2,RATE):
            with source:
                if not 1<=source.getnframes()<=maximum:
                    raise ValueError("Input exceeds the duration limit or is empty")
                remaining=source.getnframes()
                def read(n):
                    nonlocal remaining
                    count=min(n,remaining)
                    raw=source.readframes(count)
                    if len(raw)!=count*2:
                        raise ValueError("Truncated PCM data")
                    remaining-=count
                    return raw
                yield read
            return
        source.close()
    args=["ffmpeg","-nostdin","-hide_banner","-v","error","-xerror",
          "-protocol_whitelist","file,pipe","-format_whitelist",FORMATS,
          "-i","file:"+str(path),"-map","0:a:0","-vn","-sn","-dn",
          "-t",str((maximum+2)/RATE),"-ac","1","-ar",str(RATE),"-f","s16le","pipe:1"]
    try:
        proc=sp.Popen(args,stdout=sp.PIPE)
    except FileNotFoundError:
        raise ValueError("Install FFmpeg to read this audio format") from None
    total=0
    def read(n):
        nonlocal total
        raw=proc.stdout.read(min(n*2,2*(maximum+1)-total))
        total+=len(raw)
        if total>maximum*2 or len(raw)%2:
            raise ValueError("Input exceeds the duration limit or has incomplete data")
        if not raw and proc.wait()!=0:
            raise ValueError("Cannot decode audio")
        return raw
    try:
        yield read
        if not total:
            raise ValueError("No audio samples decoded")
    finally:
        proc.stdout.close()
        if proc.poll() is None:
            proc.kill()
        proc.wait()


def short_clip(path, maximum=288000):
    with reader(path,maximum) as read:
        data=read(maximum+1)
        # Force the decoder to finish so corrupt/truncated inputs fail.
        if read(1):
            raise ValueError("Input exceeds the duration limit")
    if not data or len(data)%2 or len(data)>2*maximum:
        raise ValueError("Expected nonempty audio within the duration limit")
    return data
