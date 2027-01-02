"""Verify and extract the pinned Namak compiler used by every 2.5 target."""
import hashlib
import io
import os
from pathlib import Path
import sys
import urllib.request
import zipfile

VERSION = "0.41.0"
COMMIT = "7b9d9ce4d852a2d2cd65451de2ed4b0be30b1611"
SHA = "2a091ae00fa25fbb536c419a3a6bfd33b35500e48d47300adacedf9bd1749906"
NAME = "Namak-" + COMMIT
URL = f"https://codeload.github.com/novatsingh/Namak/zip/{COMMIT}"


def extract(dest):
    local = os.environ.get("NAMAK_ARCHIVE") or os.environ.get("NAMAK_HEADER_ARCHIVE")
    if local:
        data = Path(local).read_bytes()
    else:
        with urllib.request.urlopen(URL, timeout=90) as response:
            data = response.read(8 << 20)
    if hashlib.sha256(data).hexdigest() != SHA:
        raise ValueError("Namak 0.41 compiler archive checksum mismatch")
    with zipfile.ZipFile(io.BytesIO(data)) as archive:
        for member in archive.namelist():
            if member.startswith((NAME+"/compiler/", NAME+"/tensor/")) or member == NAME+"/namak.py":
                archive.extract(member, dest)
    return Path(dest)/NAME


if __name__ == "__main__":
    print(extract(Path(sys.argv[1])))
