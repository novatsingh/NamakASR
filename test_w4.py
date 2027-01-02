"""Check file validation and equivalence on the selected Linux CPU path."""
import os
from pathlib import Path
import subprocess
import tempfile
from model import ROOT, COMPACT, verify

verify(COMPACT,True)
env=dict(os.environ, NAMAK_THREADS='1')
def demo(model, ok=True):
    proc=subprocess.run([ROOT/'namakasr','--demo'],capture_output=True,timeout=45,
                        env=dict(env,NAMAKASR_MODEL=str(model)))
    if ok:
        assert proc.returncode==0,proc.stderr
    else:
        assert proc.returncode==2 and not proc.stdout,proc.stderr
    return proc.stdout

old=ROOT/'models/namakasr-65m.q4'
assert demo(COMPACT)==demo(old)
with tempfile.TemporaryDirectory() as tmp:
    test=Path(tmp)/'broken.q4'
    with COMPACT.open('rb') as source:
        data=bytearray(source.read())
    data[1048576]^=1
    test.write_bytes(data)
    demo(test,False)
    test.write_bytes(data[:256])
    demo(test,False)
print("W4 legacy equivalence, checksum and truncation checks passed")
