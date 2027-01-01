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
    peak = 0
    def result(n, final):
        nonlocal last, start, peak, quiet
        text = infer(bytes(pending[:n]))
        item = dict(start_ms=start//32, end_ms=(start+n)//32,
                    final=final, text=text)
        if final:
            start += n
            del pending[:n]
            del energy[:(n+FRAME*2-1)//(FRAME*2)]
            peak = max(energy,default=0)
            quiet = last = 0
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
        pending.extend(raw)
        energy.append(level)
        if len(energy) >= 800:
            cut = min(range(700,798),key=lambda i:sum(energy[i-2:i+3]))
            yield result(cut*FRAME*2,True)
        elif quiet >= 25 and len(pending) >= RATE*2:
            yield result(len(pending),True)
        elif partial_ms and len(pending)-last >= partial_ms*32:
            yield result(len(pending),False)
    if pending:
        yield result(len(pending),True)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('wav',nargs='?',help='16 kHz mono PCM16 WAV. Omit for raw s16le on stdin')
    parser.add_argument('--partial-ms',type=int,default=800,help='0 for final events only')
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
