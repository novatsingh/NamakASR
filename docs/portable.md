# Native NamakASR

The portable engine uses the 65M blocked W4 checkpoint, English feature extraction, encoder structure, vocabulary and beam search as the main engine. It consumes one audio stream at a time and uses a portable signed dot product. Long audio is split at quiet boundaries. The Linux performance measurements in the main README apply only to the optimized engine.

## Build

From the repository root use Python 3.11+ to run one of the commands below. Run `python3 model.py --compact` before building, or generate the image via `make compact` on Linux. The platform builds verify the SHA-256 before packaging.

| Host | Build |
| --- | --- |
| Windows with MinGW GCC | `python native/build.py windows` |
| macOS with Apple Clang | `python3 native/build.py mac` |
| Linux with Android SDK 35, build tools 35.0.0, NDK, JDK 17 | `python3 native/build.py android` |

Set ANDROID_HOME and ANDROID_NDK_HOME for the Android build. The APK uses a temporary preview certificate. Its private key is discarded. The Android application copies the bundled checkpoint into app storage on first use. Uninstalling removes that copy.

See the [workflow](../.github/workflows/native.yml) for the exact build steps. Desktop tests check an exact reference transcript and refusal to overwrite files. The Android emulator test taps Transcribe sample and checks for the reference text and the Save button. The generated C includes come from the shared source in [src](../src) using [prepare.py](../native/prepare.py).

[Model terms](../licenses/SpeedASR.txt) · [Project credits](../NOTICE)

## Version 2.6

`native/schedule.py` uses Namak 0.41.0 with `emit --strict --header live_tick` on `src/live.namak`. The exported function has no runtime dependencies. The Linux build regenerates the header and CI checks it for drift. Portable projection uses signed SIMD with a scalar fallback. Windows uses WinMM, macOS uses Audio Queue Services and Android uses AudioRecord. Android's application ID is `org.namak.namakasr.v24`.

Desktop CI sends the train recording to the packaged program at real-time cadence. The emulator replays the same audio through the installed JNI path and checks microphone start and stop separately. No physical microphone or speaker is required. The Windows and Mac tests exercise raw PCM input, not a physical capture driver.

To produce the browser reactor, install `ziglang==0.13.0` in a Python environment and run `python3 native/web.py`. Distribute `build/web/namakasr.wasm` with the verified Q8 checkpoint, model license and credits. The worker owns one module and processes one stream at a time.
