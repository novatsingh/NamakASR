# Reproducing a recognition issue

Include the platform, app version, exact command, sample rate and the shortest shareable clip that reproduces the issue. Write down what the speaker said and what the recognizer returned. For live reports include the sequence of draft and final events. Keep recordings private unless everyone in them agreed to publication.

## Changes to the live path

- Edit [src/live.namak](src/live.namak) and regenerate the header with `python3 native/schedule.py`. Changing the scheduler also requires checking the corresponding cadence in [live.py](live.py).
- Run `make setup`, `make test` and `NAMAKASR_COMPAT=1 make test`. The [portable build](docs/portable.md) has separate device tests.
- For a latency change, use speakers outside the tuning set. Report the start of the timer, wrong or missing first words, revision behavior and end-of-stream delay. Keep raw events when diagnosing an error.
- Identify the model and dataset revision in recognition comparisons. Use identical normalization and clip boundaries when comparing word error rates.

[Private vulnerability reports](SECURITY.md) · [Open questions](docs/ROADMAP.md)
