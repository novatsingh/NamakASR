# Activation calibration data

`dev-clean-activation-moments.bin.gz` contains only aggregate activation sums, squared sums and counts from the original Q8 model. They were collected using `tools/calibrate25.py` on every 21st sorted LibriSpeech dev-clean clip with at most 18 seconds of audio. No transcript labels or raw audio are included. The data make the compact checkpoint reproducible without rerunning expensive calibration on a specific CPU.

Source data: [LibriSpeech](https://www.openslr.org/12) (CC BY 4.0).

Compressed SHA-256: `311b26c98d8e2bc40edda2ba7c155707e60107ede4029cb639467753f7911000`.

Uncompressed SHA-256: `65fbf492415ea1b02c2318c3906fe8a385db0eef8df53f56f79c59772d1b80b0`.
