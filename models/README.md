# English Q8 model

From the project root, run `python3 model.py`. It uses a sibling release asset when available and otherwise joins 14 parts from a [pinned revision](https://github.com/novatsingh/NamakASR/tree/1f1511f09d3f33d150595bef6eeb8a079fe3c2cd) of the model branch. The installer verifies the full size and SHA-256 before installation. For private or offline use, run `python3 model.py --file /path/to/english.q8`. Existing models are checked and never overwritten. Move a damaged model aside before reinstalling.

Expected size is 69,877,120 bytes. SHA-256 is `b68a86414a20c9c24d809efbc07c9afedf2da2daed280f99a903f99b90097728`.

This is the packed [SpeedASR-v1-65M](https://huggingface.co/SpeedAudio261119/SpeedASR-v1-65M/tree/276f8857aecf2667740567c73c83d681501eb534) model. Unconverted checkpoints are incompatible. See [terms](../licenses/SpeedASR.txt).

## Experimental 4-bit image

The 39,989,540-byte activation-calibrated packed checkpoint retains the network dimensions but reduces the precision of selected weight matrices. It is not the default. See the [2.5 comparison](../docs/benchmark25.md) before using it. It expands to 69,877,120 bytes in memory; it is not a 40 MB RAM target.

Download the optional `namakasr-65m.q4` asset from the 2.5 release once published, or create it using the original Q8 file and NumPy:

```sh
python3 -m pip install numpy==2.3.5
OPENBLAS_NUM_THREADS=1 python3 tools/pack25.py models/namakssr-65m.q8 models/namakasr-65m.q4 --stats tools/data/dev-clean-activation-moments.bin.gz
python3 model.py --compact --check
NAMAKASR_MODEL="$PWD/models/namakasr-65m.q4" ./namakasr --demo
```

For an existing downloaded file run `python3 model.py --compact --file PATH`. The installer verifies the exact size and SHA-256. The original Q8 checkpoint is retained.
