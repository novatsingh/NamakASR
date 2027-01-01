"""Offline smoke test on a compatible CPU."""
import json,subprocess,sys
from pathlib import Path
from model import ROOT,MODEL,verify
verify(MODEL)
def cli(*args):
    return subprocess.check_output([ROOT/'namakssr',*args],text=True).strip()
expected=(ROOT/'examples/train.txt').read_text().strip()
clip=ROOT/'examples/train.wav'
assert cli('--demo')==expected
warm=cli('--warm',clip,clip).splitlines()
assert len(warm)==2 and all(json.loads(line)['text']==expected for line in warm)
print('Passed model integrity, exact demo transcript and two warm requests.')
