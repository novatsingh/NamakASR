# NamakSSR 2.2 Fast benchmark

A fresh comparison ran both binaries sequentially on the same AMD EPYC 9V74 Linux host with nine available logical CPUs. Both used the same English SpeedASR Q8 checkpoint and beam width four. The renamed 2.2 executable produced the same text as the earlier 2.2 Fast build on all five recordings and the JFK clip. See [per-run measurements and transcript hashes](results.json).

| Metric | Original 2.1 Fast | NamakSSR 2.2 Fast |
| --- | ---: | ---: |
| Median throughput | 468.8× | 564.4× |
| Word edits | 160 | 158 |
| Word error rate | 2.344% | 2.315% |
| Median warm latency | 128.8 ms | 53.1 ms |
| Warm p95 | 150.4 ms | 82.0 ms |

This is one three-trial verification session on a shared host. Runtime varies with load and hardware. The gain of two word edits is too small to establish a general accuracy advantage. These results do not establish 600× sustained speed, sub-2% WER or sub-40 ms warm latency.

## What was measured

- Throughput uses speakers 1284, 1995 and 260 from LibriSpeech test-clean. The three original files total 1,431.560 seconds. Each trial sums launch-to-exit wall times across the three files. The denominator is the median of three totals. Quiet-pause removal is enabled for 2.2. Operating-system caches may be warm.
- WER adds speakers 1320 and 2094. The OpenAI Whisper English normalizer processes references and hypotheses. Sum word-level Levenshtein distances across files and divide by 6,825 normalized reference words. We used this subset during development, so it is a regression benchmark.
- Warm latency measures 40 requests for the 11-second JFK file after one excluded warm-up. It includes WAV reading, transfer and response. It does not measure a microphone stream. P95 is the 38th sorted result.
- The [upstream fixture recipe](https://github.com/Heman10x-NGU/whisper.blood/blob/main/tests/build_audio.py) defines the audio. The runner validates hashes. No Apple Metal engine ran on this Linux host.

## Reproduce

Run `make setup` first. Use a new working directory. Setup below downloads the public LibriSpeech test-clean archive and the whisper.cpp JFK clip. It requires curl, GNU tar, Python venv and network access.

```sh
root="$PWD"
python3 -m venv .venv
source .venv/bin/activate
python3 -m pip install -r bench/requirements.txt
mkdir rerun && cd rerun
bash "$root/bench/fetch.sh"
python3 "$root/bench/run.py" run1.json
```

Repeat with new output names for two more independent sessions. Run `python3 "$root/bench/pool.py" run1.json run2.json run3.json` to pool nine trials. Use the supplied 2.1 binary only as an archival comparison. It retains the historical NovaASR name and the original environment controls.

The project distributes no LibriSpeech audio. See [data and software credits](../NOTICE).
