"""Package the current Linux CLI and verified calibrated checkpoint."""
import argparse
from pathlib import Path
import sys
import tarfile

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from model import verify

FILES=("namakasr","namakssr","VERSION","audio_input.py","model.py","batch.py","live.py","warm.py",
       "LICENSE","LICENSES.txt","NOTICE","licenses/SpeedASR.txt","examples/train.wav","examples/train.txt",
       "bin/namakasr26-avx2","bin/namakasr26-engine","docs/audio-formats.md","docs/streaming.md","models/README.md")

def package(model, target):
    verify(model,True)
    version=(ROOT/"VERSION").read_text().strip()
    name=f"NamakASR-{version}-Compact"
    with tarfile.open(target,"w:gz",compresslevel=9) as archive:
        for item in FILES:
            archive.add(ROOT/item,arcname=f"{name}/{item}",recursive=False)
        archive.add(model,arcname=f"{name}/models/namakasr-65m-v2.q4",recursive=False)
    if target.stat().st_size>=40_000_000:
        raise ValueError("Compact download exceeds 40 MB")
    print(f"{target.name}: {target.stat().st_size:,} bytes")

if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("model",type=Path)
    p.add_argument("target",type=Path)
    a=p.parse_args()
    package(a.model,a.target)
