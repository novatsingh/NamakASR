"""Run and verify the four-way Linux CPU regression benchmark."""
import argparse
import json
from pathlib import Path
from compare25 import ROOT, score


def compare(directory, rounds=1):
    q8=ROOT/"models/namakssr-65m.q8"
    entries=[
        ("2.6-W4",ROOT/"bin/namakasr26-engine",ROOT/"models/namakasr-65m-v2.q4"),
        ("2.5-Compact",ROOT/"bin/namakasr25-engine",ROOT/"models/namakasr-65m.q4"),
        ("2.5-Q8",ROOT/"bin/namakasr25-engine",q8),
        ("2.4.2",ROOT/"bin/namakssr-engine",q8),
    ]
    report=score(directory,entries,9,rounds=rounds)
    if report["clips"]!=2620 or report["corpus_sha256"]!="30e6292e975f22a59f2bf6e248a1513c6096119dee2c8ac47fe430ad46d83a3b":
        raise ValueError("Expected the full LibriSpeech test-clean corpus")
    for rnd in range(rounds):
        results={row["label"]:row for row in report["results"] if row["round"]==rnd}
        if results["2.6-W4"]["output_sha256"]!=results["2.5-Compact"]["output_sha256"]:
            raise ValueError("Compact transcript mismatch")
        if results["2.6-W4"]["edits"]>min(row["edits"] for row in results.values()):
            raise ValueError("Accuracy regression")
    return report


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("directory",type=Path)
    p.add_argument("--rounds",type=int,default=1)
    p.add_argument("--out",type=Path,required=True)
    args=p.parse_args()
    if args.rounds<1:p.error("Specify a positive round count")
    args.out.write_text(json.dumps(compare(args.directory,args.rounds),indent=2)+"\n")
