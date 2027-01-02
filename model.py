"""Install the public release model or a locally supplied file, with integrity checks."""
import argparse,hashlib,os,re,tempfile,urllib.request
from pathlib import Path

ROOT=Path(__file__).resolve().parent
NAME="namakssr-65m.q8"
MODEL=ROOT/"models"/NAME
SIZE=69877120
DIGEST="b68a86414a20c9c24d809efbc07c9afedf2da2daed280f99a903f99b90097728"

COMPACT=ROOT/"models"/"namakasr-65m-v2.q4"
COMPACT_SIZE=39989248
COMPACT_DIGEST="c5b18b82248b0ae0a15bed0a12b0736b0f771feae6a1cc95b86355ecea62e80f"

def model_path():
    return Path(os.getenv("NAMAKASR_MODEL") or (COMPACT if COMPACT.exists() else MODEL))

def engine_name():
    # Keep the on-disk names tied to the published benchmark checksums.
    selected=os.getenv('NAMAKASR_ENGINE',os.getenv('NAMAKSSR_ENGINE',''))
    return 'namakasr26-engine' if selected in ('namakasr-engine','namakssr-engine','namakasr26-engine') else 'namakasr26-avx2'

def verify(path,compact=False):
    size,digest=(COMPACT_SIZE,COMPACT_DIGEST) if compact else (SIZE,DIGEST)
    if path.stat().st_size!=size:
        raise ValueError("Unexpected file size")
    with path.open("rb") as f:
        if hashlib.file_digest(f,"sha256").hexdigest()!=digest:
            raise ValueError("Model checksum mismatch")

REVISION="1f1511f09d3f33d150595bef6eeb8a079fe3c2cd"

def download(repo, out):
    for index in range(14):
        url=f"https://raw.githubusercontent.com/{repo}/{REVISION}/part-{index:02d}"
        print(f"Fetching model part {index+1}/14", flush=True)
        with urllib.request.urlopen(url, timeout=90) as source:
            copy(source, out)

def copy(source, out):
    while chunk:=source.read(1<<20):
        if out.tell()+len(chunk)>SIZE:
            raise ValueError("Unexpected download size")
        out.write(chunk)

def install():
    parser=argparse.ArgumentParser(description=__doc__)
    group=parser.add_mutually_exclusive_group()
    group.add_argument("--file",type=Path,help="Existing local checkpoint")
    group.add_argument("--repo",help="GitHub owner/repository for v2.2.0")
    group.add_argument("--check",action="store_true",help="Verify the installed model offline")
    parser.add_argument("--compact",action="store_true",help="Install or verify the blocked W4 checkpoint")
    args=parser.parse_args()
    if args.compact:
        if args.check or (COMPACT.exists() and not args.file):
            verify(COMPACT,True)
        elif args.file:
            verify(args.file,True)
            COMPACT.parent.mkdir(exist_ok=True)
            with tempfile.TemporaryDirectory(dir=COMPACT.parent) as tmp:
                out=Path(tmp)/"model"
                with args.file.open("rb") as source,out.open("wb") as f: copy(source,f)
                verify(out,True)
                os.replace(out,COMPACT)
        else:
            url="https://github.com/novatsingh/NamakASR/releases/download/v2.6.0/"+COMPACT.name
            COMPACT.parent.mkdir(exist_ok=True)
            with tempfile.TemporaryDirectory(dir=COMPACT.parent) as tmp:
                out=Path(tmp)/"model"
                with urllib.request.urlopen(url,timeout=90) as source,out.open("wb") as f:
                    copy(source,f)
                verify(out,True)
                os.link(out,COMPACT)
        print("Compact W4 model verified.")
        return
    if MODEL.exists() or args.check:
        verify(MODEL)
        print("Installed model verified.")
        return
    local=args.file or ROOT.parent/"release-assets"/NAME
    repo=args.repo or "novatsingh/NamakASR"
    if not re.fullmatch(r"[\w.-]+/[\w.-]+",repo):
        parser.error("Expected a GitHub owner/repository")
    MODEL.parent.mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory(dir=MODEL.parent) as tmp:
        out=Path(tmp)/"download"
        with out.open("wb") as f:
            if args.file or (not args.repo and local.is_file()):
                with local.open("rb") as source:
                    copy(source,f)
            else:
                download(repo,f)
        verify(out)
        os.link(out,MODEL)
    print("Model installed and verified.")

if __name__=="__main__":
    try:install()
    except (ValueError,OSError) as e:raise SystemExit(f"Model setup failed ({e}). Check the model connection or use --file PATH.")
