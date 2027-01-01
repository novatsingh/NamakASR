# English Q8 model

From the project root, run `python3 model.py`. It uses a sibling release asset when available and otherwise joins 14 parts from a [pinned revision](https://github.com/novatsingh/namakssr/tree/1f1511f09d3f33d150595bef6eeb8a079fe3c2cd) of the model branch. The installer verifies the full size and SHA-256 before installation. For private or offline use, run `python3 model.py --file /path/to/namakssr-65m.q8`. Existing models are checked and never overwritten. Move a damaged model aside before reinstalling.

Expected size is 69,877,120 bytes. SHA-256 is `b68a86414a20c9c24d809efbc07c9afedf2da2daed280f99a903f99b90097728`.

This is the packed [SpeedASR-v1-65M](https://huggingface.co/SpeedAudio261119/SpeedASR-v1-65M/tree/276f8857aecf2667740567c73c83d681501eb534) model. Unconverted checkpoints are incompatible. See [terms](../licenses/SpeedASR.txt).
