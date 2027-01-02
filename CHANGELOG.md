# Changelog

## 2.6.0

- Run the calibrated compact model from a blocked 4-bit image, sharing read-only model pages between Linux workers.
- Add AVX2 and AVX-512 tile decoders, a portable implementation, and exhaustive tile comparisons.
- Retain the original Q8 and 2.5 readers. Package the new compact model for the native apps.
- Report proportional memory, resident memory, transcript digests and timing in the four-way CPU comparison.

## 2.5.0

- Pin Namak 0.41 for Linux code generation and native live scheduling.
- Decode common local audio and video containers through optional FFmpeg on desktop and platform codecs on Android. Retain the native PCM16 WAV and MPEG-1 MP3 readers.
- Add a bounded, checksummed experimental packed model loader and a reproducible quantizer. Keep the original Q8 checkpoint as the default.
- Add format integration tests and a same-host corpus comparison.


## 2.4.2 Live

- Generate the portable scheduler through the Namak 0.38 header interface and check 6,400 boundary cases.
- Add an audiobook sample and measure time to a stable first word on a separate set of speakers.
- Check the installed Android version. Keep the model and existing Linux benchmark binaries.

## 2.4.1 Live

- Adopted the name NamakASR across the desktop apps, Android preview, browser, releases and documentation.
- Added `./namakasr` and retained the previous Linux command as an alias. Existing model files and inference binaries work unchanged.

## 2.4.0 Live

- Added local microphone input on Windows, macOS and Android, plus PCM input on desktops.
- Compiled the streaming schedule with Namak 0.31.0 and added a WebAssembly SIMD target for Namak Lab.
- Added speech activity checks, revisable drafts and real-time replay tests. Final phrases retain the decoder's case and punctuation.
- Kept the 2.3 Q8 weights and Linux inference binaries. No training was performed.

## 2.3.0 Fast

- Built the Linux planner and optimized joiner kernels with Namak 0.31.0. Kept the existing English model and weights.
- Added adaptive search, a prediction cache and selective rescoring to the decoder.
- Added Linux live PCM input, partial transcripts and ordered batches.
- Published the [2,620-clip comparison](docs/fast23.md). Long-file throughput and warm latency improved, while word errors and nine-worker runtime increased.

## 2.2.1

- Added standalone Windows x64 and universal macOS command-line packages with sample launchers.
- Added an offline Android preview for ARM64 and x86-64 with local file export.
- Added native sample checks and emulator UI tests.

## 2.2.0

- Rebuilt the 2.2 Fast runtime with Namak 0.19.0 and the original Q8 checkpoint.
- Added a model integrity check, an offline demo, a warm client and a paired comparison runner.
- Added an x86-64-v3 build alongside the Zen 4 engine, kept weights on a separate branch and retained upstream notices.
