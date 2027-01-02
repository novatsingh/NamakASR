# NamakASR 2.5 evaluation

## Checkpoint choice

The 65M network and original Q8 checkpoint remain unchanged for the default release. The experimental mixed Q4 image preserves the stem and final matrices at eight bits and encodes selected weight matrices in four bits using fitted codebooks. It is 39,989,540 bytes (39.99 decimal MB), 42.77% smaller than the original checkpoint. The image expands once at load time to the original 69,877,120-byte tensor layout; it does not reduce inference RAM to 40 MB. This is storage quantization, not newly trained weights or a new model architecture.

The two initial compact candidates were compared on 676 clips sampled from LibriSpeech dev-clean, before the first test-clean run. The mixed candidate matched the Q8 development WER. On the entire 2,620-clip test-clean corpus, the mixed Q4 candidate added seven word edits (1,385 versus 1,378). The difference is 0.0132 percentage points. That does not satisfy a strict no-accuracy-loss requirement.

## Method

AMD EPYC 9V74 host, Linux x86-64, GCC 14 optimized Zen 4 engine, nine pinned logical CPUs (0–8) and nine independent warm workers (one thread per process). Both releases consumed the same decoded PCM clips, longest-first work queue, greedy work distribution, same reference text and English normalizer. All 53,027 reference words and 19,452.48 seconds of speech were included. Throughput is aggregate audio seconds divided by elapsed warm wall time; model loading, warmup, FLAC decode and scoring are excluded. Per-request latency includes local worker I/O and scheduling under nine-worker load; it is not microphone latency or a single-clip benchmark. RSS sums worker resident sets, potentially counting shared pages multiple times.

The [initial two-round experiment](benchmark25-compact.json) alternates Q8 and mixed Q4, and includes full model/engine/corpus/output hashes. The independently rebuilt 2.5 Q8 engine was subsequently compared with the original 2.4.2 binary. The historical 662x measurements used a different run and are not substituted for these fresh results. CPU scheduling and host load vary; a single paired run does not establish a definitive throughput advantage.

| Release | Model bytes | WER | Edits | Warm throughput |
| --- | ---: | ---: | ---: | ---: |
| 2.4.2 Q8 (fresh paired baseline) | 69,877,120 | 2.5987% | 1,378 | 310.01x |
| 2.5 Q8 (Namak 0.41) | 69,877,120 | 2.5987% | 1,378 | 331.21x |
| 2.5 mixed Q4 (two-round experiment) | 39,989,540 | 2.6119% | 1,385 | 334.19–351.74x |

The baseline in the two-round compact experiment was 319.69–379.81x. The compact version has slower cold loading; neither timing nor accuracy establishes a universal win. The 2.5 Q8 comparison produced exactly the same transcript digest as 2.4.2 across all files.

## Calibrated compact release

The calibrated image is also 39,989,540 bytes. It made 1,357 errors on test-clean (2.5591% WER), 21 fewer than the Q8 baseline. It was chosen for the optional compact distribution. This is a result on read English, not a general accuracy or losslessness claim. The compact release is not set as the default because the paired throughput was lower.

| Isolated comparison (compact first) | 2.4.2 Q8 | 2.5 calibrated Q4 |
| --- | ---: | ---: |
| Checkpoint size (decimal MB) | 69.88 | 39.99 |
| WER | 2.5987% | 2.5591% |
| Word edits | 1,378 | 1,357 |
| Nine-worker aggregate throughput | 406.47x | 368.55x |
| Wall time | 47.86 s | 52.78 s |
| Median request latency | 138.05 ms | 123.20 ms |
| p95 request latency | 394.80 ms | 507.49 ms |
| Startup + warmup, all nine workers | 0.83 s | 3.77 s |
| Sum worker RSS | 779.84 MiB | 779.76 MiB |

[Raw isolated comparison](benchmark25-calibrated.json). This run gives a 9.33% lower aggregate throughput despite a lower median request latency. Loading and RAM do not improve with packed-on-disk weights. The original Q8 model and historical binaries remain available. The previously reported 662x result is historical, not a measurement of 2.5.

The tested Linux compact download, including both current CPU executables and the calibrated model, was **38,064,630 bytes** (38.06 decimal MB) as a gzip archive. This is the compressed distribution size, not installed disk use or RAM. FFmpeg is a separate optional dependency; Windows, macOS and Android standard packages retain Q8. Linux compact archive smoke tests matched the sample on both optimized and AVX2 binaries.

## Reproduce

Install the verified Q8 checkpoint with `python3 model.py`, use `bash build.sh` with GCC 14, and obtain LibriSpeech test-clean separately. The benchmark needs Python 3.12 with soundfile, NumPy, rapidfuzz, regex and num2words. Use a supported AMD Zen 4 CPU for the optimized archive, or the matching AVX2 baseline/candidate on another compatible x86-64 CPU.

```sh
python3 -m pip install soundfile numpy rapidfuzz regex num2words
taskset -c 0-8 python3 bench/compare25.py /path/to/test-clean \
  --entry 2.4.2 bin/namakssr-engine models/namakssr-65m.q8 \
  --entry 2.5-q8 bin/namakasr25-engine models/namakssr-65m.q8 \
  --rounds 2 --out comparison.json
```

The old executables are deliberately retained with their published hashes. The optional compact model can be regenerated by following [model instructions](../models/README.md). The [development results](benchmark25-dev.json) include both initial compact variants. A subsequent activation-aware experiment used unlabelled development-clip moments, fitted weighted codebooks, and corrected mean bias errors. It was developed after the first test-clean experiment, so the second test-clean result is a regression check, not an untouched holdout. The [final-engine Q8 results](benchmark25-q8.json) include the first calibrated run (timing confounded by concurrent QA); the isolated comparison is reported below.
