"""Extract the pure live scheduler from the pinned Namak compiler."""
from pathlib import Path
import subprocess,sys
compiler = sys.argv[1]
assert subprocess.check_output([sys.executable,compiler,'--version'],text=True).strip()=='Namak 0.31.0'
code = subprocess.check_output([sys.executable,compiler,'emit','--strict','src/live.namak'],text=True)
start = code.index('static U fn_live_tick(')
source = code[start:code.index('\n}',start)+2]
assert 'namak_' not in source
Path('native/schedule.h').write_text('// Generated from src/live.namak by Namak 0.31.0.\n#include <stdbool.h>\n'+source+'\n')
