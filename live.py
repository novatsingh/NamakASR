"""Incremental CPU transcription. One model per stream, bounded audio, revisable partials."""
import argparse
import array
import json
import os
from pathlib import Path
import struct
import subprocess as sp
import sys
import wave

ROOT = Path(__file__).resolve().parent
RATE = 16000
FRAME = RATE // 50


def recognize(worker, audio):
    n = len(audio) // 2
    if not 1 <= n <= RATE * 18:
        raise ValueError('Expected a nonempty window of up to 18 seconds')
    worker.stdin.write(struct.pack('<I', n) + audio)
    worker.stdin.flush()
    header = worker.stdout.read(12)
    if len(header) != 12:
        raise RuntimeError('Worker stopped before returning the transcript')
    size, _, _ = struct.unpack('<IfI', header)
    reply = worker.stdout.read(size)
    if len(reply) != size:
        raise RuntimeError('Truncated reply')
    return reply.decode().strip()


def events(reader, infer, partial_ms):
    # Re-decode only the open phrase. Use 20 ms amplitude estimates for
    # endpoints. At 16 s prefer the quietest recent window over a fixed cut.
    pending = bytearray()
    energy = []
    start = last = quiet = 0
    peak = voiced = 0
    onset = None
    def result(n, final):
        nonlocal last, start, peak, quiet, voiced, onset
        text = infer(bytes(pending[:n]))
        if voiced < 2:
            text = ''
        if not final:
            text = text.rstrip('.!?')
        item = dict(start_ms=start//32, end_ms=(start+n)//32,
                    final=final, text=text)
        if final:
            start += n
            del pending[:n]
            del energy[:(n+FRAME*2-1)//(FRAME*2)]
            peak = max(energy,default=0)
            quiet = last = 0
            onset = next((i for i,v in enumerate(energy) if v>=120),None)
            voiced = sum(v >= max(40,peak*.035) for v in energy)
        else:
            last = n
        return item

    while True:
        raw = reader(FRAME)
        if not raw:
            break
        if len(raw) % 2:
            raise ValueError('Incomplete PCM16 sample')
        samples = array.array('h',raw)
        if sys.byteorder!='little':
            samples.byteswap()
        level = sum(map(abs,samples)) / len(samples)
        peak = max(level, peak*.995)
        quiet = quiet+1 if level < max(40,peak*.035) else 0
        if level >= 120 and onset is None:
            onset = len(energy)
        voiced += int(quiet == 0)
        pending.extend(raw)
        energy.append(level)
        if len(energy) >= 800:
            cut = min(range(700,798),key=lambda i:sum(energy[i-2:i+3]))
            yield result(cut*FRAME*2,True)
        elif quiet >= 25 and len(pending) >= RATE*2:
            yield result(len(pending),True)
        elif partial_ms != 0 and voiced >= 2 and quiet < 5:
            # Same automatic cadence as src/live.namak. An explicit interval
            # continues to select a fixed cadence for existing API users.
            count = len(energy)
            step = 260 if not last or count < 100 else 500 if count < 250 else 1000 if count < 500 else 1600
            enough = count-onset>=12 if onset is not None else voiced>=25
            if enough and len(pending)-last >= (partial_ms or step)*32:
                yield result(len(pending),False)
    if pending:
        yield result(len(pending),True)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('wav',nargs='?',help='16 kHz mono PCM16 WAV. Omit for raw s16le on stdin')
    parser.add_argument('--partial-ms',type=int,default=None,help='Adaptive by default, 0 for final events only')
    args=parser.parse_args()
    if args.partial_ms and not 200<=args.partial_ms<=16000:
        parser.error('Choose 200..16000 ms or 0')
    engine = 'namakssr-engine' if os.getenv('NAMAKSSR_ENGINE')=='namakssr-engine' else 'namakssr-avx2'
    cmd = [ROOT/'bin'/engine,ROOT/'models/namakssr-65m.q8','--adaptive']
    source = wave.open(args.wav,'rb') if args.wav else None
    try:
        if source and (source.getframerate(),source.getnchannels(),source.getsampwidth())!=(RATE,1,2):
            parser.error('Use mono PCM16 WAV at 16 kHz')
        read = source.readframes if source else lambda n: sys.stdin.buffer.read(n*2)
        with sp.Popen(cmd,stdin=sp.PIPE,stdout=sp.PIPE) as worker:
            if worker.stdout.read(4)!=b'NA20':
                raise RuntimeError('Cannot initialize recognition worker')
            for event in events(read,lambda data:recognize(worker,data),args.partial_ms):
                print(json.dumps(event,ensure_ascii=False),flush=True)
            worker.stdin.close()
            if worker.wait():
                raise RuntimeError('Recognition worker failed')
    finally:
        if source:
            source.close()


if __name__=='__main__':
    try:
        main()
    except (RuntimeError,OSError,ValueError,EOFError,wave.Error) as error:
        sys.exit(str(error))
