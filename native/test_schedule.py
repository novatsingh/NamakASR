"""Check threshold edges against the cadence documented for the live worker."""
from pathlib import Path
import ctypes
import subprocess
import tempfile

with tempfile.TemporaryDirectory() as tmp:
    library = Path(tmp) / 'schedule.so'
    subprocess.run(['gcc', '-std=c11', '-Wall', '-Werror', '-shared', '-fPIC',
                    '-Inative', '-x', 'c', '-', '-o', library], check=True, text=True,
                   input="""#include "schedule.h"
                   uint64_t tick(uint64_t n, uint64_t d, uint64_t q, uint64_t f) {
                       return namak_live_tick(n, d, q, f);
                   }""")
    tick = ctypes.CDLL(str(library)).tick
    tick.argtypes = [ctypes.c_uint64] * 4
    tick.restype = ctypes.c_uint64
    for frames in range(1, 801):
        cadence = 13 if frames < 100 else 25 if frames < 250 else 50 if frames < 500 else 80
        for first in (0, 1):
            step = 13 if first else cadence
            for elapsed in (step - 1, step):
                for quiet in (24, 25):
                    commit = frames == 800 or (frames >= 50 and quiet >= 25)
                    expected = 2 if commit else int(elapsed >= step)
                    assert tick(frames, elapsed, quiet, first) == expected
print('6,400 portable scheduler boundary cases passed')
