# Transcribe from a microphone

NamakSSR 2.3 includes a local Linux stream reader. It prints one JSON event per line. Each event identifies the audio range in milliseconds, the current text and whether that range is final.

## Try a file first

```sh
./namakssr --live examples/train.wav
./namakssr --live examples/train.wav --partial-ms 0
```

The first command prints revisions. The second prints only the committed chunks. File playback processes data as fast as possible. For a live input on a Linux computer with ALSA capture tools, run the following command and speak into the selected microphone.

```sh
arecord -q -t raw -f S16_LE -c 1 -r 16000 -d 15 | ./namakssr --live
```

Other capture tools can pipe raw mono little-endian PCM16 at 16 kHz to standard input. End the pipe to commit the last phrase. No audio is sent to an online service by this command.

## Display the text

1. Keep committed text and one editable line.
2. On `final: false`, replace the editable line. Appending every partial will repeat words.
3. On `final: true`, commit the returned text once and clear the editable line. Empty text is valid during silence.

Partial updates default to 800 ms of audio. Adjust with `--partial-ms 400`, or choose any value from 200 to 16000. Shorter intervals spend more CPU. The model stays loaded for the life of the process. The recognizer reprocesses the open phrase with each revision. It does not carry neural network activations across windows.

The reader checks 20 ms blocks. Approximately half a second of relative quiet after the first second can end a phrase. With continuous speech it chooses a recent low-energy boundary by 16 seconds. Input samples remain contiguous, but a cut can split a word. Times mark audio ranges, not word alignments. Backpressure can increase lag if recognition cannot keep up. The warm latency benchmark measures complete clips after they are available. It excludes microphone buffering, endpoint detection and the partial update interval.

## Many independent files

```sh
./namakssr --batch first.wav second.wav third.wav
./namakssr --warm first.wav second.wav
```

Both commands accept 16 kHz mono PCM16 WAV clips up to 18 seconds. Batch mode distributes files over CPU lanes, shares the checkpoint and returns results in input order. It groups up to 64 clips at a time. Warm mode processes one clip at a time. For longer recordings use `./namakssr recording.wav` or `--live`. The desktop and Android previews use file input.
