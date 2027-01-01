![NamakSSR Fast](docs/banner.svg)

<p align="center"><strong>Turn English audio into text with a 65M-parameter model that runs on your CPU.</strong></p>
<p align="center"><a href="https://colab.research.google.com/github/novatsingh/namakssr/blob/main/demo.ipynb"><b>Open in Colab</b></a> · <a href="#quick-start">Quick start</a> · <a href="#results">Results</a> · <a href="models/README.md">Model</a> · <a href="https://github.com/novatsingh/namakssr/releases">Downloads</a> · <a href="LICENSE">License</a></p>

[▶ Listen to the 4.6 second sample](https://raw.githubusercontent.com/novatsingh/namakssr/main/examples/train.wav) &nbsp; · &nbsp; [View the expected transcript](examples/train.txt)

> The train leaves at seven in the morning. Please meet me at the station.

## Quick start

Download the file for your device. **Windows, Mac and Android packages include the model** and work offline without Python or an account.

| Device | Download | First run |
| --- | --- | --- |
| Windows x64 | [Windows ZIP](https://github.com/novatsingh/namakssr/releases/download/v2.2.1/NamakSSR-2.2.1-Windows-x64.zip) | Extract the entire folder and double-click `Start.cmd`. |
| Mac with Apple Silicon or Intel | [Universal ZIP](https://github.com/novatsingh/namakssr/releases/download/v2.2.1/NamakSSR-2.2.1-macOS-Universal.zip) | Extract the folder and open `Start.command`. |
| Android 8+ · ARM64 or x86-64 | [Android APK](https://github.com/novatsingh/namakssr/releases/download/v2.2.1/NamakSSR-2.2.1-Android.apk) | Install the preview, open NamakSSR and tap **Transcribe sample**. |
| Linux x86-64-v3 | [Optimized build](https://github.com/novatsingh/namakssr/releases/tag/v2.2.0) | Follow the [Linux instructions](#linux-setup). |

[Checksums](https://github.com/novatsingh/namakssr/releases/download/v2.2.1/SHA256SUMS.txt) · [Android screenshot](https://github.com/novatsingh/namakssr/releases/download/v2.2.1/preview.png) · [Build and test results](https://github.com/novatsingh/namakssr/actions/runs/53110564206)

### Use your own audio

On Android, tap **Choose audio** and select a compatible file. Tap **Transcribe selected audio** and save the transcript. All processing stays on the device.

On a computer, open a terminal in the extracted folder. Supply a mono 16 kHz PCM16 WAV or MPEG-1 Layer III MP3 and a new output filename. The result is a plain text transcript.

```sh
./namakssr recording.wav transcript.txt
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

## Linux setup


On Ubuntu 24.04 or Debian 13, install the dependencies once. The setup command downloads and verifies the **69.9 MB English model**. Subsequent transcriptions work offline.

```sh
sudo apt-get update
sudo apt-get install -y git python3 make libdeflate0 libgomp1
git clone --depth 1 https://github.com/novatsingh/namakssr.git
cd namakssr
make setup
./namakssr --demo
```

You should see the sentence above. The launcher picks the optimized engine on compatible AMD CPUs and the AVX2 build on other x86-64-v3 machines. To force the compatibility build, use `NAMAKSSR_COMPAT=1 ./namakssr --demo`.

## Advanced Linux options

```sh
./namakssr recording.wav > transcript.txt
./namakssr recording.mp3
./namakssr --warm examples/train.wav examples/train.wav
```

- File mode accepts mono 16 kHz PCM16 WAV or MPEG-1 Layer III MP3 up to one hour and 256 MiB. Convert other formats with `ffmpeg -i input.m4a -ac 1 -ar 16000 -c:a pcm_s16le recording.wav`.
- Warm mode keeps the model loaded. It receives complete WAV clips up to 18 seconds and returns one JSON record per request. Without filenames, enter a path per line. It measures final transcription time after audio is available.
- Set `NAMAK_THREADS` between 1 and 16 to control the long-file pool. The default is nine. Short requests use up to six threads.
- Long audio uses pause shortening. Set `NAMAKSSR_KEEP_PAUSES=1` if quiet speech goes missing. Review important transcripts. Non-speech may produce words.

## Results

The same AMD EPYC 9V74 host ran both versions with the same model. Throughput measures long files. Warm latency measures an 11-second clip after loading the model.

| Measure | 2.1 Fast | 2.2 Fast |
| --- | ---: | ---: |
| Median speed relative to audio duration | 468.8× | **564.4×** |
| Word error rate on five recordings | 2.344% | **2.315%** |
| Median warm latency | 128.8 ms | **53.1 ms** |

These figures describe the Zen 4 build on a small development set. The AVX2 build has separate functional checks. [Read the method and limitations](docs/benchmark.md) or [inspect the measurements](docs/results.json).

## Test or rebuild

```sh
make test
NAMAKSSR_COMPAT=1 make test
python3 bench/check.py bin/namakssr-avx2
```

To rebuild with GCC 14, use `bash build.sh --compat` for x86-64-v3 or `bash build.sh` for Zen 4. Namak 0.19.0 generates the segment planner and tensor kernels. The engine reuses the SpeedASR checkpoint without further training.

See [MIT terms](LICENSE) for original code, [model terms](licenses/SpeedASR.txt), [third-party attribution](NOTICE) and [contribution guidelines](CONTRIBUTING.md).

---

**Explore the Namak projects** &nbsp; [Namak](https://github.com/novatsingh/namak) &nbsp; · &nbsp; [NamakTTS](https://github.com/novatsingh/namaktts) &nbsp; · &nbsp; **NamakSSR Fast**
