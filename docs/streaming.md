# Live English dictation

- **Windows and macOS** — Unpack the folder, open `Live.cmd` or `Live.command`, allow microphone access and press Enter to finish. You can also pipe 16 kHz mono PCM16 into `namakasr --live` for JSON output. Keep the working directory beside the model.
- **Android** — Tap **Start dictation**, allow microphone access and tap **Stop** when finished. Capturing stops when the app leaves the foreground. Use **Live sample** without a microphone.
- **Browser** — Select **Start live** in [Namak Lab](https://novatsingh.github.io/Namak/#listen). Live audio stays in the browser.

## Linux

NamakASR 2.4 includes a local Linux stream reader. It prints one JSON event per line. Each event identifies the audio range in milliseconds, the current text and whether that range is final.

## Try a file first

```sh
./namakasr --live examples/train.wav
./namakasr --live examples/train.wav --partial-ms 0
```

The first command prints revisions. The second prints only the committed chunks. File playback processes data as fast as possible. For a live input on a Linux computer with ALSA capture tools, run the following command and speak into the selected microphone.

```sh
arecord -q -t raw -f S16_LE -c 1 -r 16000 -d 15 | ./namakasr --live
```

Other capture tools can pipe raw mono little-endian PCM16 at 16 kHz to standard input. End the pipe to commit the last phrase. No audio is sent to an online service by this command.

## Display the text

1. Keep committed text and one editable line.
2. On `final: false`, replace the editable line. Appending every partial will repeat words.
3. On `final: true`, commit the returned text once and clear the editable line. Empty text is valid during silence.

By default, the first draft requires 260 ms of buffered audio and roughly 240 ms after detected activity. Updates start at 260 ms intervals and slow to 500, 1,000 and 1,600 ms for longer phrases. Adjust with `--partial-ms 400`, or choose any value from 200 to 16000. Shorter intervals spend more CPU. The model stays loaded for the life of the process. The recognizer reprocesses the open phrase with each revision. It does not carry neural network activations across windows.

The reader checks 20 ms blocks. Approximately half a second of relative quiet after the first second can end a phrase. With continuous speech it chooses a recent low-energy boundary by 16 seconds. Input samples remain contiguous, but a cut can split a word. Times mark audio ranges, not word alignments. Backpressure can increase lag if recognition cannot keep up. The warm latency benchmark measures complete clips after they are available. It excludes microphone buffering, endpoint detection and the partial update interval.

## Many independent files

```sh
./namakasr --batch first.wav second.wav third.wav
./namakasr --warm first.wav second.wav
```

Both commands accept clips up to 18 seconds. Install FFmpeg for [additional input formats](audio-formats.md). Batch mode distributes files over CPU lanes, shares the checkpoint and returns results in input order. It groups up to 64 clips at a time. Warm mode processes one clip at a time. For longer recordings use `./namakasr recording.wav` or `--live`.

## Latency check

Run `python3 bench/live24.py /path/to/LibriSpeech/test-clean` with ffmpeg on an AVX-512 VNNI Linux machine. The [published run](live24.json) used a warm worker on AMD EPYC 9V74. For each of 40 speakers the first lexicographically sorted recording was replayed without trimming, at 20 ms intervals, up to the first nonempty partial or two seconds. This is a development check. The same prefixes were used to tune activity detection. Model loading, microphone drivers and rendering are outside this Linux measurement.

| From | Median to first nonempty draft | Under 300 ms |
| --- | ---: | ---: |
| Recording start, including leading silence | 530.5 ms | 8/40 |
| First 20 ms block with mean absolute PCM16 level at least 120 | 256.8 ms | 38/40 |

The activity threshold approximates speech onset. The median delay from the end of the audio in that draft to receiving its text was 14.1 ms. Only 21/40 first drafts began with the reference word, comparing lowercase English letters. Two drafts both began correctly and arrived within 300 ms of recording start. A draft can change substantially. These figures do not measure final accuracy or guarantee sub-300 ms latency on a device. Silence, environmental noise, short words and processing speed can change the outcome.

## Complete utterance replay

Run `python3 bench/replay.py /path/to/LibriSpeech/dev-other` on Linux with FFmpeg, the verified model and an AVX-512 VNNI host. [Raw results](dev-other.json) include the transcript and reference for the first lexicographically sorted recording per speaker. The script rejects overlap with the 40 speakers used to tune the activity detector. This is a separate developer-run check on read English. We did not retrain the checkpoint or tune the detector on these results.

The benchmark feeds complete recordings in 20 ms blocks paced against a monotonic clock. The worker receives one silent warm-up. The first timestamp includes leading silence and can be a draft or final event. The stable timestamp is the earliest update after which the first English word remains correct through the final event. Stable latency is conditional on eventual success. The last timer starts at the scheduled end of the recording and includes any processing backlog and the final flush. It does not measure endpoint delay after a person stops speaking midstream. The p95 uses nearest rank. The [MP3 demo](../examples/README.md) is a separate conversion of one reading. The benchmark decodes the original FLAC.
