# NamakASR 2.6.0 Live

NamakASR transcribes English speech on your device. It runs the quantized **SpeedASR 65M** checkpoint. This project builds the inference engine, segmentation, scheduling and apps around that model. The original model weights were trained upstream.

[Listen to a reader](examples/bells.mp3) · [Check the transcript](examples/README.md) · [Try live dictation](https://novatsingh.github.io/Namak/#listen)

In the audiobook sample the reader says “wending their way.” On Linux, the recognizer wrote “winding their way.” The separate train announcement is synthetic audio from NamakTTS. We use it to catch changes in the decoder.

## Quick start

Download the [package for your device](https://github.com/novatsingh/NamakASR/releases/latest) and extract the entire folder. Choose **Linux x64 Compact** for the blocked 4-bit model. The larger Linux archive includes Q8 and the source tree. Windows, macOS and Android packages include the compact checkpoint.

| Device | Dictate | Transcribe a file |
| --- | --- | --- |
| Windows x64 | Open `Live.cmd` | Drop a recording onto `Start.cmd` |
| macOS, Apple Silicon or Intel | Open `Live.command` | Run `./namakasr input.wav result.txt` |
| Android 8+, ARM64 or x86-64 | Tap **Start dictation** | Tap **Choose audio** |
| Linux x86-64-v3 | [Pipe microphone audio](docs/streaming.md) | Run `./namakasr input.wav` |

Press Enter to finish desktop dictation. Wait for a final phrase before copying the result. Use a fresh output filename. The native fast path reads 16 kHz mono PCM16 WAV and MPEG-1 Layer III MP3. With FFmpeg installed on the desktop PATH, other WAV sample rates, stereo, FLAC, AAC/M4A, Ogg Vorbis/Opus, AIFF, WMA and audio tracks in MP4/WebM can be decoded offline. Android uses the device media codecs; format availability varies by OS and device. See [supported inputs](docs/audio-formats.md).

Windows builds are unsigned. The Mac app has an ad hoc signature. The Android Compact APK compresses the same model for download. Android previews use temporary signing keys, including separate keys for the two 2.6.0 APKs. Save transcripts before uninstalling an older preview.

**Browser privacy** — Live dictation runs locally after the 70 MB download. The separate **Transcribe** button sends a completed clip to a public Hugging Face Space. Use the offline apps for private conversations.

## Linux setup

On Ubuntu 24.04 or Debian 13, install the dependencies and fetch the verified model once.

```sh
sudo apt-get install git python3 make libdeflate0 libgomp1 ffmpeg
git clone --depth 1 https://github.com/novatsingh/NamakASR.git
cd NamakASR
make setup
./namakasr examples/bells.mp3
./namakasr --live examples/train.wav
```

In a live application, replace the open draft on each update. Append it to the transcript only when `final` is true. File playback through the CLI runs as fast as the CPU allows. See [the event format, batch mode and microphone setup](docs/streaming.md).

## Benchmark

Across two passes over LibriSpeech test-clean with nine warm workers, 2.6 ran at 400.51× real time versus 401.40× for 2.5 Compact. All 2,620 transcripts matched 2.5 Compact byte for byte. Combined proportional memory fell from 769.2 to 207.6 MiB, a 73.0% reduction. Throughput fell short of the 700× target.

The Linux Compact download is approximately 38.12 MB compressed. The blocked checkpoint is 39,989,248 bytes. [See the four-way benchmark, latency, memory and reproduction steps](docs/benchmark26.md). For offline installation or regeneration see [model files](models/README.md).

## Historical live latency (2.4.2)

We replayed [33 complete recordings](docs/dev-other.json), one per speaker from LibriSpeech dev-other. None of the speakers were in the 40-clip activity tuning set. The initial word was correct in **20 of 33** recordings. It eventually settled on the correct word in **31 of 33**.

| Linux replay on AMD EPYC 9V74 | Median | p95 | Samples |
| --- | ---: | ---: | ---: |
| Recording start to first nonempty text | 659.0 ms | 853.4 ms | 33 |
| Recording start to stable correct first word | 734.2 ms | 1353.6 ms | 31 |
| Final audio sample to drained stream | 50.8 ms | 139.5 ms | 33 |

The stable-word latency excludes recordings that never settled on the right word. We measured a warm worker with prerecorded audio. Microphone drivers, model loading and screen updates add costs. [Method and limitations](docs/streaming.md#complete-utterance-replay)

In the earlier [40-clip development check](docs/streaming.md#latency-check), the first draft arrived a median 256.8 ms after detected activity, or 530.5 ms from recording start. Only 21 of the 40 drafts began with the correct word. Those clips were also used to tune activity detection.

Historical 2.4.2 result: the [2.4.2 rerun](docs/fast23.md#242-regression-check) reproduced 2.5987% word error on 2,620 LibriSpeech test-clean clips. That result describes read English with the existing Linux engine. It cannot predict the accuracy of an unfinished phrase in a noisy room.

## Test and rebuild

Run `make test` and `NAMAKASR_COMPAT=1 make test` after setup. The Linux launcher selects the optimized engine on compatible AMD processors. The historical `namakssr` filenames and launcher remain for compatibility with existing scripts and benchmark checksums. Some legacy worker diagnostics use that earlier name.

Rebuild with GCC 14 using `bash build.sh` or `bash build.sh --compat`. Both the Linux tensor and segment code and the portable live scheduler use the pinned Namak 0.41 compiler. Supply `NAMAK_ARCHIVE` for an offline build from the [pinned source ZIP](https://codeload.github.com/novatsingh/Namak/zip/7b9d9ce4d852a2d2cd65451de2ed4b0be30b1611); the build verifies its SHA-256. The native inference runtime is still C with Namak-generated components. Run `python3 test_media.py` to verify the added desktop formats.

[Changes](CHANGELOG.md) · [Contributing](CONTRIBUTING.md) · [MIT code](LICENSE) · [Model license](licenses/SpeedASR.txt) · [Audio credits](NOTICE)
