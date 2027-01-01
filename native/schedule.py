"""Generate a standalone scheduler with the pinned Namak header exporter."""
import hashlib
import io
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import urllib.request
import zipfile

ROOT = Path(__file__).resolve().parents[1]
COMMIT = '96e82b3bd74c66aa9cf5fd7d9de93fed590bc127'
URL = f'https://codeload.github.com/novatsingh/Namak/zip/{COMMIT}'
DIGEST = '3d97eae9b0d24ad77cd25ecf2ec6061d82d30d53b78335fe47c9c6b3e5fba8b7'


def generate(folder):
    local = os.getenv('NAMAK_HEADER_ARCHIVE')
    if local:
        data = Path(local).read_bytes()
    else:
        with urllib.request.urlopen(URL, timeout=60) as response:
            data = response.read(8 << 20)
    if hashlib.sha256(data).hexdigest() != DIGEST:
        raise ValueError('Namak 0.38 compiler archive checksum mismatch')
    with zipfile.ZipFile(io.BytesIO(data)) as archive:
        archive.extractall(folder)
    compiler = folder / f'Namak-{COMMIT}' / 'namak.py'
    return subprocess.check_output([sys.executable, compiler, 'emit', '--strict',
                                    '--header', 'live_tick', ROOT / 'src/live.namak'])


if __name__ == '__main__':
    with tempfile.TemporaryDirectory() as tmp:
        header = generate(Path(tmp))
        (ROOT / 'native/schedule.h').write_bytes(header)
