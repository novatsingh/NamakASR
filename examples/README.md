# Two ways to hear the recognizer

[The bells recording](bells.mp3) is a real audiobook reading from [LibriSpeech](https://www.openslr.org/12/), dev-other 116-288045-0000. Reader Steven Collins. [Attribution and conversion](../NOTICE). The recording is licensed under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).

Run `./namakasr examples/bells.mp3` after model setup. The [captured Linux transcript](bells.txt) has “winding” in place of “wending.” Compare it with the corpus reference below.

> As I approached the city I heard bells ringing and a little later I found the streets astir with throngs of well dressed people in family groups wending their way hither and thither.

[The station announcement](train.wav) is synthetic. NamakTTS 0.7 generated the audio. The regression test compares it with [the expected transcript](train.txt). Use `./namakasr --live examples/train.wav` to inspect draft revisions, or [Namak Lab](https://novatsingh.github.io/Namak/#listen) for normal-speed playback.
