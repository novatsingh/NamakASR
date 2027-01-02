# English model files

## 2.6 blocked W4

Run `python3 model.py --compact` to install the verified release checkpoint. The 39,989,248-byte image uses 4-bit codebook indices on 272 encoder matrices. The native loader reads the packed data directly. Use `python3 model.py --compact --file PATH` to install a downloaded image offline. The SHA-256 is `c5b18b82248b0ae0a15bed0a12b0736b0f771feae6a1cc95b86355ecea62e80f`.

To generate it from an existing 2.5 calibrated checkpoint on a machine with NumPy, run

```sh
python3 tools/pack26.py models/namakasr-65m.q4 models/namakasr-65m-v2.q4
python3 model.py --compact --check
```

On Linux, `make compact` rebuilds both compact images from the Q8 checkpoint with GCC, Python and NumPy. The launcher prefers the 2.6 checkpoint, falls back to Q8, then accepts the 2.5 image. Set `NAMAKASR_MODEL` to select an explicit path.

## Original Q8 checkpoint

From the project root, run `python3 model.py`. It uses a sibling release asset when available and otherwise joins 14 parts from a [pinned revision](https://github.com/novatsingh/NamakASR/tree/1f1511f09d3f33d150595bef6eeb8a079fe3c2cd) of the model branch. The installer verifies the full size and SHA-256 before installation. For private or offline use, run `python3 model.py --file /path/to/english.q8`. Existing models are checked and never overwritten. Move a damaged model aside before reinstalling.

Expected size is 69,877,120 bytes. SHA-256 is `b68a86414a20c9c24d809efbc07c9afedf2da2daed280f99a903f99b90097728`.

This is the packed [SpeedASR-v1-65M](https://huggingface.co/SpeedAudio261119/SpeedASR-v1-65M/tree/276f8857aecf2667740567c73c83d681501eb534) model. Unconverted checkpoints are incompatible. See [terms](../licenses/SpeedASR.txt).

## Legacy packed image

Version 2.5 used a 39,989,540-byte image named `namakasr-65m.q4`. The compatibility loader expands this image to INT8 at startup. The [2.5 measurements](../docs/benchmark25.md) explain the difference.
