# Changelog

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
