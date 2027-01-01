# Native NamakSSR

The portable engine uses the same 65M Q8 checkpoint, English feature extraction, encoder structure, vocabulary and beam search as the main engine. It consumes one audio stream at a time and uses a portable signed dot product. Long audio is split at quiet boundaries. The Linux performance measurements in the main README apply only to the optimized engine.

## Build

From the repository root use Python 3.11+ to run one of the commands below. Setup downloads and verifies the same model as the Linux build.

| Host | Build |
| --- | --- |
| Windows with MinGW GCC | `python native/build.py windows` |
| macOS with Apple Clang | `python3 native/build.py mac` |
| Linux with Android SDK 35, build tools 35.0.0, NDK, JDK 17 | `python3 native/build.py android` |

Set ANDROID_HOME and ANDROID_NDK_HOME for the Android build. The APK uses a temporary preview certificate. Its private key is discarded. The Android application copies the bundled checkpoint into app storage on first use. Uninstalling removes that copy.

See the [workflow](../.github/workflows/native.yml) for the exact build steps. Desktop tests check an exact reference transcript and refusal to overwrite files. The Android emulator test taps Transcribe sample and checks for the reference text and the Save button. The generated C includes come from the shared source in [src](../src) using [prepare.py](../native/prepare.py).

[Model terms](../licenses/SpeedASR.txt) · [Project credits](../NOTICE)

## Version 2.3

The mobile and desktop apps share the new prediction cache, adaptive beam and wider search on uncertain phrases. Their portable inference path retains the platform-specific projection and file segmentation. The Linux streaming reader, batch scheduler and AVX-512 fusion are separate. The Android preview has the application ID `org.namak.namakssr.v23` so that the older, separately signed preview can stay installed. The launcher label is NamakSSR 2.3.
