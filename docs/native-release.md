## NamakSSR 2.3 Fast

Transcribe English audio offline with the same 65M Q8 model. This release adds adaptive decoding, reuse of cached predictions and a second pass on uncertain segments. No model training was performed.

On the benchmark CPU, median long-file speed rose from 577.1× to 592.5× and warm latency fell from 57.2 to 50.7 ms. Nine-worker throughput fell from 682.6× to 662.6×. Across 2,620 clips the word error rate rose from 2.5855% to 2.5987%.

| Download | Start here |
| --- | --- |
| Windows x64 ZIP | Extract the folder and run `Start.cmd`. |
| macOS Universal ZIP | Extract and open `Start.command`. |
| Android APK | Install the preview and tap **Transcribe sample**. This build installs alongside 2.2.1. |
| Linux x64 tar.gz | Extract, enter the folder and run `./namakssr --demo`. Try `./namakssr --live examples/train.wav` for revisable output. |

All four packages include the model. The GitHub-generated source archives require model setup. Use the [full comparison](https://github.com/novatsingh/NamakSSR/blob/v2.3.0/docs/fast23.md) for results and limitations. Linux measurements apply only to the optimized engine. The Windows binary is unsigned, macOS uses an ad hoc signature and Android uses a temporary test certificate. Physical Android devices and Intel Macs were not exercised.

Verify checksums with SHA256SUMS.txt and provenance with `gh attestation verify FILE --repo novatsingh/NamakSSR`.
