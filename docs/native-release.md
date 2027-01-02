# NamakASR 2.5.0 Live

Linux code generation and the portable live scheduler use Namak 0.41. Desktop support for additional file formats requires FFmpeg on PATH; Android uses installed media codecs. The default SpeedASR Q8 checkpoint is unchanged. The experimental 39.99 MB activation-calibrated Q4 checkpoint is a separate asset, not a lossless substitute; The tested Linux compact package is 38.06 MB compressed; FFmpeg is a separate dependency. The compact model reduced WER from 2.5987% to 2.5591% on LibriSpeech test-clean, but had lower nine-worker throughput in a same-host comparison. See the benchmark in the repository.

Extract the complete archive. Windows and macOS users can open the Live launcher and press Enter to stop. On Android choose Start dictation. The APK uses a temporary test key; save transcripts before uninstalling an older preview.

On Linux run `./namakasr --demo`. Use `./namakasr examples/bells.mp3` for the audiobook example and `./namakasr --live examples/train.wav` for draft and final events.
