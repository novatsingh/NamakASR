# Local file formats

| Input | Desktop | Android |
| --- | --- | --- |
| 16 kHz mono PCM16 WAV, MPEG-1 Layer III MP3 | Built-in native decoder | Device codec; bundled WAV demo uses native decoder |
| Other WAV rates, channels and bit depths | FFmpeg | Device codec |
| FLAC, AAC (ADTS), M4A, Ogg Vorbis and Opus | FFmpeg | Device codec |
| AIFF, WMA, MP4, WebM | FFmpeg | Device codec, where supported |

Install FFmpeg separately and put its binary on PATH. No audio is uploaded. The first audio track is converted locally to mono PCM16 at 16 kHz. Batch and warm CLI modes use the same normalization and accept clips of at most 18 seconds. File transcription and live replay accept up to an hour and 256 MiB of input. Live microphone input and raw stdin remain PCM16, mono, 16 kHz. DRM-protected content, remote URLs and arbitrary playlists are not supported. Some rare codecs, corrupted files and containers may be unsupported.

```sh
./namakasr interview.m4a
./namakasr --batch short.flac short.opus
./namakasr --live meeting.webm
```

Desktop FFmpeg is optional and excluded from checkpoint and application size figures. Android decodes supported formats with MediaExtractor/MediaCodec and resamples on-device; exact capabilities depend on installed platform codecs. The browser demo has a separate input path and is unchanged by this release.
