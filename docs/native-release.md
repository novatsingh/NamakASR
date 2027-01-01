## NamakSSR 2.4 Live

Use English dictation offline. The 65M Q8 model is unchanged. Namak 0.31.0 compiles the live scheduler. No new training was used.

| Device | Start dictation |
| --- | --- |
| Windows x64 | Extract the folder and run Live.cmd. |
| Mac Universal | Extract the folder and open Live.command. |
| Android 8+ | Install the APK, tap Start dictation and allow microphone access. The preview installs alongside 2.3. |
| Linux x64 | Use the [microphone guide](https://github.com/novatsingh/NamakSSR/blob/v2.4.0/docs/streaming.md) or try ./namakssr --live examples/train.wav. |

[Try Namak Lab](https://novatsingh.github.io/Namak/#listen) · [Build and replay tests](https://github.com/novatsingh/NamakSSR/actions/workflows/native.yml)

The first visible words are provisional. In a warm Linux replay with 40 speakers, median time to the first draft was 256.8 ms from detected activity and 530.5 ms including leading silence. The first word matched in 21/40 initial drafts. Other devices can take longer.

Packages include the model. Source archives require model setup. The Windows binary is unsigned, macOS uses ad hoc signing without notarization and Android uses a temporary test certificate. Tests used simulated audio, Apple Silicon and an Android 15 x86-64 emulator. Intel Macs and physical Android devices remain untested.
