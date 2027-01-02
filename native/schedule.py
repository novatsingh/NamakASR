"""Generate the live scheduler from the same pinned compiler as Linux."""
from pathlib import Path
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from toolchain import extract


def generate(folder):
    compiler = extract(folder)/"namak.py"
    return subprocess.check_output([sys.executable, compiler, "emit", "--strict",
                                    "--header", "live_tick", ROOT/"src/live.namak"])


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as tmp:
        (ROOT/"native/schedule.h").write_bytes(generate(Path(tmp)))
