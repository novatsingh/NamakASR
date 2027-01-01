<a href="https://novatsingh.github.io/Namak/#listen"><img src="docs/banner.svg" width="100%" alt="NamakASR 2.4.1 · Turn English speech into text."></a>

<p align="center">
  <a href="https://github.com/novatsingh/NamakASR/releases/latest"><img alt="Latest release" src="https://img.shields.io/github/v/release/novatsingh/NamakASR?style=flat-square&amp;labelColor=213b32&amp;color=287754"></a>
  <a href="https://github.com/novatsingh/NamakASR/actions/workflows/test.yml"><img alt="Tests" src="https://img.shields.io/github/actions/workflow/status/novatsingh/NamakASR/test.yml?branch=main&amp;style=flat-square&amp;labelColor=213b32&amp;color=287754"></a>
  <a href="https://github.com/novatsingh/NamakASR/releases"><img alt="Release downloads" src="https://img.shields.io/github/downloads/novatsingh/NamakASR/total?style=flat-square&amp;labelColor=213b32&amp;color=287754"></a>
  <a href="LICENSE"><img alt="License" src="https://img.shields.io/badge/license-MIT-23513d?style=flat-square&amp;labelColor=213b32&amp;color=287754"></a>
</p>

<p align="center"><a href="https://novatsingh.github.io/Namak/#listen"><strong>Try live dictation ↗</strong></a> · <a href="#quick-start">Quick start</a> · <a href="https://github.com/novatsingh/NamakASR/releases/latest">Downloads</a> · <a href="#measurements">Benchmarks</a> · <a href="docs/ROADMAP.md">Roadmap</a> · <a href="https://colab.research.google.com/github/novatsingh/NamakASR/blob/main/demo.ipynb">Colab</a></p>

**NamakASR** means Namak Automatic Speech Recognition. Version 2.4.1 renames NamakSSR 2.4.0 and keeps the same model. Existing Linux scripts can still use `./namakssr`.

Transcribe English speech as you talk. [Open Namak Lab](https://novatsingh.github.io/Namak/#listen) and choose **Start live** for on-device dictation. The browser loads a 70 MB model on demand. You can try **Live sample** without granting microphone access.

Live mode processes microphone audio locally. The separate **Transcribe** button for completed clips sends audio to a public Hugging Face Space. Use an offline app for private material.

[▶ Listen to the 4.6 second sample](https://raw.githubusercontent.com/novatsingh/namakasr/main/examples/train.wav) &nbsp; · &nbsp; [View the expected transcript](examples/train.txt)

> The train leaves at seven in the morning. Please meet me at the station.

## New in 2.4 Live

Windows, macOS and Android now support microphone dictation. The current phrase can change until you pause or stop. The decoder restores capitalization and punctuation. The 65M English model and Linux inference binaries are unchanged. Namak 0.31.0 compiles the live scheduler for the native apps and browser.

A warm Linux replay of 40 prefixes measured **256.8 ms** median from detected activity to first draft and **530.5 ms** from the beginning of the recording. The first word matched the reference in 21 of 40 initial drafts. Early text is provisional. [Method, scope and device instructions](docs/streaming.md) · [Raw measurements](docs/live24.json)

## Quick start

Download the file for your device. **Windows, Mac and Android packages include the model** and work offline without Python or an account.

| Device | Download | First run |
| --- | --- | --- |
| Windows x64 | [Windows ZIP](https://github.com/novatsingh/namakasr/releases/download/v2.4.1/NamakASR-2.4.1-Windows-x64.zip) | Extract the entire folder and double-click `Live.cmd`. |
| Mac with Apple Silicon or Intel | [Universal ZIP](https://github.com/novatsingh/namakasr/releases/download/v2.4.1/NamakASR-2.4.1-macOS-Universal.zip) | Extract the folder and open `Live.command`. |
| Android 8+ · ARM64 or x86-64 | [Android APK](https://github.com/novatsingh/namakasr/releases/download/v2.4.1/NamakASR-2.4.1-Android.apk) | Install the preview, open NamakASR and tap **Start dictation**. |
| Linux x86-64-v3 | [Optimized build](https://github.com/novatsingh/namakasr/releases/download/v2.4.1/NamakASR-2.4.1-Linux-x64.tar.gz) | Extract and run `./namakasr --demo` inside the folder. [Dependencies](#linux-setup) |

[Checksums](https://github.com/novatsingh/namakasr/releases/download/v2.4.1/SHA256SUMS.txt) · [Android screenshot](https://github.com/novatsingh/namakasr/releases/download/v2.4.1/preview.png) · [Build and test results](https://github.com/novatsingh/NamakASR/actions/workflows/native.yml)

<p align="center"><img src="https://github.com/novatsingh/NamakASR/releases/download/v2.4.1/preview.png" width="260" alt="NamakASR Android emulator screenshot from the 2.4.1 release test"></p>

### Use your own audio

On Android, tap **Choose audio** and select a compatible file. Tap **Transcribe selected audio** and save the transcript. All processing stays on the device.

On Windows or macOS, open a terminal in the extracted folder. Supply a mono 16 kHz PCM16 WAV or MPEG-1 Layer III MP3 and a new output filename. The result is a plain text transcript.

```sh
./namakasr recording.wav transcript.txt
```

Long files are split at quiet points. Review the transcript for errors, especially near pauses. Keep the data files alongside the executable. Windows also supports dragging your input onto `Start.cmd`.

<details>
<summary>Supported systems, signing and test coverage</summary>

- Windows x64 and Apple Silicon macOS passed native sample tests. The Mac binary also includes an Intel slice. The minimum macOS target is 11.
- The APK passed its sample test in an Android 15 x86-64 emulator. ARM64 is included. Physical Android devices and Intel Macs have not been tested.
- The Windows binary is unsigned. The Mac executable has an ad hoc signature and is not notarized. Your system may flag or block the download. Review the [source and build instructions](docs/portable.md) before using the preview.
- This Android preview uses a temporary signing certificate. Save your results before uninstalling. An update signed with another certificate will require a fresh install.
- The desktop and Android builds use portable CPU code. Linux-specific options and benchmark numbers below apply to the optimized build. Colab runs remotely.

</details>

On Windows and Mac, press Enter to finish dictation. The Start launchers still handle files. The Android preview installs alongside 2.3.0.

## Linux setup


On Ubuntu 24.04 or Debian 13, install the dependencies once. The setup command downloads and verifies the **69.9 MB English model**. Subsequent transcriptions work offline.

```sh
sudo apt-get update
sudo apt-get install -y git python3 make libdeflate0 libgomp1
git clone --depth 1 https://github.com/novatsingh/namakasr.git
cd namakasr
make setup
./namakasr --demo
```

You should see the sentence above. The launcher picks the optimized engine on compatible AMD CPUs and the AVX2 build on other x86-64-v3 machines. To force the compatibility build, use `NAMAKASR_COMPAT=1 ./namakasr --demo`.

## Live and batch input on Linux

```sh
./namakasr --live examples/train.wav
./namakasr --batch examples/train.wav examples/train.wav
```

Keep the latest partial for each phrase. Commit the text once when `final` is true. [Connect a microphone and handle revisions](docs/streaming.md).

## Advanced Linux options

```sh
./namakasr recording.wav > transcript.txt
./namakasr recording.mp3
./namakasr --warm examples/train.wav examples/train.wav
```

- File mode accepts mono 16 kHz PCM16 WAV or MPEG-1 Layer III MP3 up to one hour and 256 MiB. Convert other formats with `ffmpeg -i input.m4a -ac 1 -ar 16000 -c:a pcm_s16le recording.wav`.
- Warm mode keeps the model loaded. It receives complete WAV clips up to 18 seconds and returns one JSON record per request. Without filenames, enter a path per line. It measures final transcription time after audio is available.
- Set `NAMAK_THREADS` between 1 and 16 to control the long-file pool. The default is nine. Short requests use up to six threads.
- Long audio uses pause shortening. Set `NAMAKSSR_KEEP_PAUSES=1` if quiet speech goes missing. Review important transcripts. Non-speech may produce words.

## Historical file benchmarks

Both versions ran on the same AMD EPYC 9V74 host and used the identical 69,877,120-byte model. The full LibriSpeech test-clean comparison preserves all 2,620 utterance boundaries. The separate 11-second and long-file tests follow our earlier workload definitions.

| Measurement | 2.2 Fast | 2.3 Fast |
| --- | ---: | ---: |
| Word error rate · all 2,620 clips | 2.5855% | 2.5987% |
| Word edits · 53,027 words | 1,371 | 1,378 |
| Serial requests · all clips | 173.9× | 178.4× |
| Nine independent workers · all clips | 682.6× | 662.6× |
| Long files · median throughput | 577.1× | 592.5× |
| Warm 11 s clip · median | 57.2 ms | 50.7 ms |
| Warm 11 s clip · p95 | 83.3 ms | 72.1 ms |

The 2.3 engine made seven more word edits on this set. Results describe read English on one Linux CPU. Short requests, parallel throughput, long files and live microphone delay measure different things.

[Methods, targets and raw results](docs/fast23.md) · [2.2 results by speaker](docs/full22.json) · [2.3 results by speaker](docs/full23.json) · [Historical 2.1 comparison](docs/benchmark.md)

## How it works

```mermaid
flowchart LR
    A[Audio] --> B[16 kHz mono PCM]
    B --> C[Segment planner]
    C --> D[SpeedASR Q8]
    D --> E[Decode and merge]
    E --> F[Transcript]
```

## Test or rebuild

```sh
make test
NAMAKASR_COMPAT=1 make test
python3 bench/check.py bin/namakssr-avx2
```

To rebuild with GCC 14, use `bash build.sh --compat` for x86-64-v3 or `bash build.sh` for Zen 4. The build downloads and verifies Namak 0.31.0. For offline use, set `NAMAK_ARCHIVE` to the original [compiler ZIP](https://github.com/novatsingh/Namak/releases/download/v0.31.0/Namak-0.31.0.zip). The engine reuses the SpeedASR checkpoint without further training.

See [MIT terms](LICENSE) for original code, [model terms](licenses/SpeedASR.txt), [third-party attribution](NOTICE) and [contribution guidelines](CONTRIBUTING.md).

---

**Explore the Namak projects** &nbsp; [Namak](https://github.com/novatsingh/namak) &nbsp; · &nbsp; [NamakTTS](https://github.com/novatsingh/namaktts) &nbsp; · &nbsp; **NamakASR Live**
