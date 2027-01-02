# NamakASR 2.6 benchmark

The 2.6 compact engine transcribed 5.4 hours of LibriSpeech test-clean in 48.37 seconds with nine warm workers (402.14× real time). All 2,620 transcripts matched 2.5 Compact byte for byte. Combined proportional memory fell from 769.2 to 207.6 MiB, a 73.0% reduction. Throughput fell short of the 700× target.

## Same-host results

| Engine | Model bytes | WER | Edits | Throughput | PSS, MiB | RSS, MiB |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 2.4.2 | 69,877,120 | 2.5987% | 1,378 | 393.75× | 236.0 | 779.9 |
| 2.5-Q8 | 69,877,120 | 2.5987% | 1,378 | 350.80× | 235.9 | 779.8 |
| 2.5-Compact | 39,989,540 | 2.5591% | 1,357 | 389.27× | 769.2 | 780.0 |
| 2.6-W4 | 39,989,248 | 2.5591% | 1,357 | 402.14× | 207.6 | 523.6 |

| Engine | Warm wall time | Startup + warmup | Median request | p95 request |
| --- | ---: | ---: | ---: | ---: |
| 2.4.2 | 49.40 s | 0.76 s | 117.34 ms | 436.83 ms |
| 2.5-Q8 | 55.45 s | 0.72 s | 117.94 ms | 575.98 ms |
| 2.5-Compact | 49.97 s | 2.42 s | 122.73 ms | 421.16 ms |
| 2.6-W4 | 48.37 s | 0.69 s | 119.98 ms | 449.44 ms |

[Raw measurements and digests](benchmark26.json) include all four builds. CPU timing varies on a shared host. This was one sequential pass per build, in the order 2.6 W4, 2.5 Compact, 2.5 Q8 and 2.4.2. Small speed differences need repeated runs before drawing a conclusion. The compact model made 21 fewer word edits than the original Q8 model on 53,027 reference words. The 2.5 calibration was retained. This is a regression test on a familiar English corpus.

## Reverse-order check

A [second pass](benchmark26-reverse.json) tested the compact builds in the opposite order. The initial throughput advantage changed direction. Combining the same 19,452.48 audio seconds from each pass and dividing by the sum of both elapsed times gives a 0.22% difference in favor of 2.5 Compact. The two measurements do not establish a speed improvement.

| Compact build | First pass | Reverse pass | Combined throughput | PSS, reverse pass |
| --- | ---: | ---: | ---: | ---: |
| 2.5 | 389.27× | 414.30× | 401.40× | 769.2 MiB |
| 2.6 | 402.14× | 398.89× | 400.51× | 207.6 MiB |

All four compact outputs shared the same transcript digest. The second run reproduced the 73% proportional memory reduction. Startup and warmup for all nine workers took 0.67 seconds in 2.6 and 3.16 seconds in 2.5 Compact. The two Q8 builds were measured once in the four-way comparison.

## What changed

Version 2.5 Compact expands the file to a private INT8 image in each worker. Version 2.6 maps 39,989,248 bytes read-only. The encoder reads packed indices from 272 weight matrices and looks up the exact signed values from the 2.5 calibration tables. Its AVX-512 and AVX2 kernels decode up to 32 or 16 output channels at a time. The largest temporary weight tile is 60 KiB per active AVX-512 thread. The dot products use byte operands and 32-bit accumulation. The stem and final projection retain Q8. The decoder still has floating-point tensors. The portable apps use the same blocked weights and a scalar tile reader with platform-specific dot products.

The full comparison uses the optimized Linux executable. All 8,662 tiles were independently checked against the original expansion with the scalar, AVX2 and AVX-512 readers. Accuracy on other platforms, languages, noisy recordings or partial live results cannot be inferred from these numbers.

## Download size

The local 2.6 Linux Compact archive was 38,116,318 bytes, including both current x86-64 engines, the model, launcher, Python helpers, sample and license files. Installed size differs. The operating system, Python and optional FFmpeg are external dependencies. The larger Q8 Linux package includes the source tree and historical binaries.

## Measurement details

- AMD EPYC 9V74 virtual machine, Linux x86-64, CPU affinity 0–8. Nine independent processes, one thread per worker, same PCM and longest-first queue. The 2.6 binaries were built with GCC 14 and the pinned Namak 0.41 compiler. The older executables are the archived binaries with published checksums.
- All 19,452.48 seconds were included. Throughput divides original input duration by warm elapsed wall time. The timer covers worker I/O, recognition, segmentation and output collection. It excludes model loading, warmup, FLAC decoding and reference scoring. All versions use the same pause handling and English normalization.
- PSS sums proportional resident memory from Linux smaps_rollup after processing. RSS sums resident pages and counts shared mappings once for each worker. The raw JSON also records the sum of individual worker high-water marks. These measures exclude the Python controller and corpus cache. Request latency includes I/O under load. Startup includes sequential worker launches and a sample request per worker.

## Reproduce

Use a Linux host that supports the optimized Zen 4 executable. Install GCC, libgomp, libdeflate, Python 3.12 and [LibriSpeech test-clean](https://www.openslr.org/12). From the repository root run

```sh
python3 -m pip install numpy==2.3.5 soundfile rapidfuzz regex num2words
make compact
sha256sum -c SHA256SUMS
OPENBLAS_NUM_THREADS=1 taskset -c 0-8 python3 bench/compare26.py /path/to/LibriSpeech/test-clean --out comparison.json
```

Use `--rounds 2` to repeat the entire comparison in reverse order. To repeat only the compact pair in the order used for the second pass, run

```sh
OPENBLAS_NUM_THREADS=1 taskset -c 0-8 python3 bench/compare25.py /path/to/LibriSpeech/test-clean \
  --entry 2.5-Compact bin/namakasr25-engine models/namakasr-65m.q4 \
  --entry 2.6-W4 bin/namakasr26-engine models/namakasr-65m-v2.q4 \
  --out reverse.json
```

The harness checks the corpus digest, transcript parity and word errors. Rebuilding with another compiler can change the binary digest and floating-point behavior. The [original 2.5 report](benchmark25.md) documents the earlier calibration experiments.
