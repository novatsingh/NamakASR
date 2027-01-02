"""Collect activation moments from a development corpus using an instrumented build.

Run only on a separate development dataset. No transcripts are read. Use the
same pinned Namak toolchain to compile the isolated instrumentation copy.
"""
import argparse
import os
from pathlib import Path
import shutil
import struct
import subprocess as sp
import sys
import tempfile

import soundfile

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from toolchain import extract


def collect(directory,out):
    if not directory.name.startswith("dev-"):
        raise ValueError("Choose a development split")
    clips=sorted(directory.glob("*/*/*.flac"))[::21]
    with tempfile.TemporaryDirectory() as tmp:
        d=Path(tmp)
        shutil.copytree(ROOT/"src",d/"src")
        shutil.copy(ROOT/"tools/calibration.h",d/"src/calibration.h")
        p=d/"src/compact_layout.h"
        p.write_text("#ifndef CAL_LAYOUT\n#define CAL_LAYOUT\n"+p.read_text()+"#endif\n")
        p=d/"src/encoder.h"
        p.write_text(p.read_text().replace("static void run(Job a){",'#include "calibration.h"\nstatic void run(Job a){\n collect(&a);',1))
        p=d/"src/main.c"
        p.write_text(p.read_text().replace('if(!f)fail("Cannot open checkpoint");','atexit(save_stats);\n if(!f)fail("Cannot open checkpoint");',1))
        compiler=extract(d)/"namak.py"
        plan=sp.check_output([sys.executable,compiler,"emit","--strict",ROOT/"src/plan.namak"])
        (d/"plan.c").write_bytes(plan+b"\nint namakasr_plan(int n,int original){return (int)fn_pieces(n,original);}\nint namakasr_cut(int n,int f,int q){return (int)fn_clamp_cut(n,f,q);}\n")
        sp.run(["gcc","-O3","-std=gnu11","-Dmain=planner_example","-c",d/"plan.c","-o",d/"plan.o"],check=True)
        sp.run(["gcc","-DNAMAK_FAST23","-O3","-ffast-math","-fno-strict-aliasing","-std=gnu11",
                "-march=znver4","-mprefer-vector-width=512","-pthread","-fopenmp",d/"src/main.c",
                d/"src/audio.c",d/"plan.o","-lm","-Wl,-l:libdeflate.so.0","-o",d/"engine"],check=True)
        env=dict(os.environ,NAMAK_THREADS="1",NAMAK_CALIBRATION_OUTPUT=str(out.resolve()))
        with sp.Popen([d/"engine",ROOT/"models/namakssr-65m.q8","--worker"],stdin=sp.PIPE,
                      stdout=sp.PIPE,env=env) as proc:
            assert proc.stdout.read(4)==b"SA15"
            for i,clip in enumerate(clips):
                a,sr=soundfile.read(clip,dtype="int16")
                assert sr==16000 and a.ndim==1
                if len(a)>288000:continue
                proc.stdin.write(struct.pack("<II",1,len(a))+a.astype("<i2").tobytes());proc.stdin.flush()
                size,=struct.unpack("<I",proc.stdout.read(4))
                assert len(proc.stdout.read(size))==size
            proc.stdin.close()
            assert proc.wait()==0


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("directory",type=Path)
    p.add_argument("out",type=Path)
    a=p.parse_args();collect(a.directory,a.out)
