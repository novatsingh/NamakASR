"""Fetch the Namak 0.31 compiler archive for NamakASR or verify a local copy for offline builds."""
from pathlib import Path
import hashlib
import io
import os
import sys
import urllib.request
import zipfile

VERSION = '0.31.0'
SHA = 'cc02a5e534bd5cb5ed408f6b3044a1c29a137fa7c2420213569d3ef92ed304ba'
NAME = 'Namak-'+VERSION
URL = f'https://github.com/novatsingh/Namak/releases/download/v{VERSION}/{NAME}.zip'


def extract(dest):
    local = os.environ.get('NAMAK_ARCHIVE')
    if local:
        data = Path(local).read_bytes()
    else:
        with urllib.request.urlopen(URL, timeout=90) as response:
            data = response.read(8 << 20)
    if hashlib.sha256(data).hexdigest() != SHA:
        raise ValueError('Namak archive checksum mismatch')
    with zipfile.ZipFile(io.BytesIO(data)) as archive:
        for member in archive.namelist():
            if member.startswith((NAME+'/compiler/',NAME+'/tensor/')) or member==NAME+'/namak.py':
                archive.extract(member,dest)


if __name__=='__main__':
    extract(Path(sys.argv[1]))
