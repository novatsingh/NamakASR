# NamakASR 2.6.0 Live

The 2.6 compact engine transcribed 5.4 hours of LibriSpeech test-clean in 48.37 seconds with nine warm workers (402.14× real time). All 2,620 transcripts matched 2.5 Compact byte for byte. Combined proportional memory fell from 769.2 to 207.6 MiB, a 73.0% reduction. Throughput fell short of the 700× target.

Choose the Linux Compact archive for W4, or the larger Linux source archive for Q8. Both support the older checkpoint formats. Windows, macOS and Android apps ship with the compact model. Desktop decoding beyond native WAV and MPEG-1 MP3 requires FFmpeg on PATH. Android uses installed system codecs.

Extract the full desktop archive. On Linux run `./namakasr --demo`. On Windows or macOS open the Live launcher. Android previews use temporary signing keys. Save transcripts before uninstalling an older preview.

[Benchmark and limitations](https://github.com/novatsingh/NamakASR/blob/v2.6.0/docs/benchmark26.md)
