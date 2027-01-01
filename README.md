# NamakASR 2.4.2 Live

NamakASR transcribes English speech on your device. It runs the quantized **SpeedASR 65M** checkpoint. This project builds the inference engine, segmentation, scheduling and apps around that model. The original model weights were trained upstream.

[Listen to a reader](examples/bells.mp3) · [Check the transcript](examples/README.md) · [Try live dictation](https://novatsingh.github.io/Namak/#listen)

In the audiobook sample the reader says “wending their way.” On Linux, the recognizer wrote “winding their way.” The separate train announcement is synthetic audio from NamakTTS. We use it to catch changes in the decoder.

## Quick start

Download the [latest package for your device](https://github.com/novatsingh/NamakASR/releases/latest). Extract the entire folder. The model is included.

| Device | Dictate | Transcribe a file |
| --- | --- | --- |
| Windows x64 | Open `Live.cmd` | Drop a recording onto `Start.cmd` |
| macOS, Apple Silicon or Intel | Open `Live.command` | Run `./namakasr input.wav result.txt` |
| Android 8+, ARM64 or x86-64 | Tap **Start dictation** | Tap **Choose audio** |
| Linux x86-64-v3 | [Pipe microphone audio](docs/streaming.md) | Run `./namakasr input.wav` |

Press Enter to finish desktop dictation. Wait for a final phrase before copying the result. Use a fresh output filename. The file reader accepts 16 kHz mono PCM16 WAV and MPEG-1 Layer III MP3.

Windows builds are unsigned. The Mac app has an ad hoc signature. Android previews use temporary signing keys. Save transcripts before uninstalling an older preview.

**Browser privacy** — Live dictation runs locally after the 70 MB download. The separate **Transcribe** button sends a completed clip to a public Hugging Face Space. Use the offline apps for private conversations.

## Linux setup

On Ubuntu 24.04 or Debian 13, install the dependencies and fetch the verified model once.

```sh
sudo apt-get install git python3 make libdeflate0 libgomp1
git clone --depth 1 https://github.com/novatsingh/NamakASR.git
cd NamakASR
make setup
./namakasr examples/bells.mp3
./namakasr --live examples/train.wav
```

In a live application, replace the open draft on each update. Append it to the transcript only when `final` is true. File playback through the CLI runs as fast as the CPU allows. See [the event format, batch mode and microphone setup](docs/streaming.md).

## How soon can you trust the first word?

We replayed [33 complete recordings](docs/dev-other.json), one per speaker from LibriSpeech dev-other. None of the speakers were in the 40-clip activity tuning set. The initial word was correct in **20 of 33** recordings. It eventually settled on the correct word in **31 of 33**.

| Linux replay on AMD EPYC 9V74 | Median | p95 | Samples |
| --- | ---: | ---: | ---: |
| Recording start to first nonempty text | 659.0 ms | 853.4 ms | 33 |
| Recording start to stable correct first word | 734.2 ms | 1353.6 ms | 31 |
| Final audio sample to drained stream | 50.8 ms | 139.5 ms | 33 |

The stable-word latency excludes recordings that never settled on the right word. We measured a warm worker with prerecorded audio. Microphone drivers, model loading and screen updates add costs. [Method and limitations](docs/streaming.md#complete-utterance-replay)

In the earlier [40-clip development check](docs/streaming.md#latency-check), the first draft arrived a median 256.8 ms after detected activity, or 530.5 ms from recording start. Only 21 of the 40 drafts began with the correct word. Those clips were also used to tune activity detection.

For completed recordings, the [2.4.2 rerun](docs/fast23.md#242-regression-check) reproduced 2.5987% word error on 2,620 LibriSpeech test-clean clips. That result describes read English with the existing Linux engine. It cannot predict the accuracy of an unfinished phrase in a noisy room.

## Test and rebuild

Run `make test` and `NAMAKASR_COMPAT=1 make test` after setup. The Linux launcher selects the optimized engine on compatible AMD processors. The historical `namakssr` filenames and launcher remain for compatibility with existing scripts and benchmark checksums. Some legacy worker diagnostics use that earlier name.

Rebuild with GCC 14 using `bash build.sh` or `bash build.sh --compat`. The Linux tensor and segment code uses pinned Namak 0.31. The [portable scheduler](docs/portable.md) uses the Namak 0.38 standalone header exporter. For offline builds supply `NAMAK_ARCHIVE` for the [0.31 release ZIP](https://github.com/novatsingh/Namak/releases/tag/v0.31.0) and `NAMAK_HEADER_ARCHIVE` for the [pinned 0.38 source ZIP](https://codeload.github.com/novatsingh/Namak/zip/96e82b3bd74c66aa9cf5fd7d9de93fed590bc127). The build verifies both archives.

[Changes](CHANGELOG.md) · [Contributing](CONTRIBUTING.md) · [MIT code](LICENSE) · [Model license](licenses/SpeedASR.txt) · [Audio credits](NOTICE)
