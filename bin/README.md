# NamakASR Linux engines

Use `./namakasr` in the project root. It selects a compatible CPU engine and loads the English model. Set `NAMAKASR_COMPAT=1` to select the AVX2 build.

The current engines are `namakasr25-engine` and `namakasr25-avx2`. The original internal filenames and binaries are preserved so the published [2.3 benchmarks](../docs/fast23.md) can be verified. Run `python3 bench/verify23.py` before rebuilding to check the original binaries against those measurements.
