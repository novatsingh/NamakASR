# NamakASR 2.4.2 Live

The portable apps use a standalone scheduler exported by Namak 0.38. The English SpeedASR checkpoint and Linux inference binaries are unchanged. The repository includes a human-read audio example and a separate 33-speaker replay with raw transcripts.

Windows and macOS users can open the Live launcher and press Enter to stop. On Android choose Start dictation. The APK uses a temporary test key. Save your transcripts before removing an older preview if installation fails because of a signature change.

On Linux extract the complete archive and run `./namakasr --demo`. Use `./namakasr examples/bells.mp3` for the audiobook sample and `./namakasr --live examples/train.wav` for draft and final events.
