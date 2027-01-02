"""Offline smoke test on a compatible CPU."""
import json,subprocess,sys
from pathlib import Path
from model import ROOT,COMPACT_SIZE,model_path,verify
checkpoint=model_path()
verify(checkpoint,checkpoint.stat().st_size==COMPACT_SIZE)
for cli_name in ('namakasr','namakssr'):
    output=subprocess.check_output([ROOT/cli_name,'--help'],text=True)
    assert output.startswith('Usage: ./namakasr ')
def cli(*args):
    return subprocess.check_output([ROOT/'namakasr',*args],text=True).strip()
expected=(ROOT/'examples/train.txt').read_text().strip()
clip=ROOT/'examples/train.wav'
assert cli('--demo')==expected
# A real audiobook sample exercises the MP3 path. Different CPU kernels may
# make different word choices, so check the opening rather than freezing errors.
bells = cli(ROOT / 'examples/bells.mp3')
assert bells.lower().startswith('as i approached the city'), bells
warm=cli('--warm',clip,clip).splitlines()
assert len(warm)==2 and all(json.loads(line)['text']==expected for line in warm)
print('Passed model integrity, exact demo transcript and two warm requests.')
