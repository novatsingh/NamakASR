# NamakASR 2.2 Fast benchmark

This page records the earlier comparison. See [2.3 Fast vs 2.2 Fast](fast23.md) for the current results.

A fresh comparison ran both binaries sequentially on the same AMD EPYC 9V74 Linux host with nine available logical CPUs. Both used the same English SpeedASR Q8 checkpoint and beam width four. The renamed 2.2 executable produced the same text as the earlier 2.2 Fast build on all five recordings and the JFK clip. See [per-run measurements and transcript hashes](results.json).

| Metric | Original 2.1 Fast | NamakASR 2.2 Fast |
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

## Full test-clean

We also evaluated the full [LibriSpeech test-clean split](https://www.openslr.org/12/) with the optimized 2.2 worker. Each of the 2,620 source FLACs was decoded independently as mono 16 kHz PCM. We used the bundled Whisper English normalizer, summed word-level Levenshtein edit counts and divided by the total normalized reference words. The [scorer](../bench/corpus.py) checks the corpus size and recording IDs and reports model and engine hashes.

| Population | Clips | Reference words | Edits | WER |
| --- | ---: | ---: | ---: | ---: |
| All 40 speakers | 2,620 | 53,027 | 1,371 | 2.5855% |
| Excluding the five development speakers | 2,283 | 46,089 | 1,207 | 2.6188% |

The second row removes speakers 1284, 1320, 1995, 2094 and 260. These rows overlap. Both use original utterance boundaries. The five-recording development test above concatenated clips and used a different decoding path. Its WER is not directly comparable. No claims about the checkpoint's training set, noisy recordings or other languages follow from these results.

Run from the repository root on a compatible Zen 4 Linux system. Use an empty directory for the extracted data. The earlier fetch script extracts only five speakers, so extract the entire test-clean archive here.

```sh
make setup
python3 -m venv .venv
. .venv/bin/activate
python3 -m pip install -r bench/requirements.txt
mkdir full-clean
curl -fL --retry 3 https://www.openslr.org/resources/12/test-clean.tar.gz -o full-clean/test-clean.tar.gz
tar -xzf full-clean/test-clean.tar.gz -C full-clean
python3 bench/corpus.py full-clean/LibriSpeech/test-clean --engine baseline22 > my-scores.json
```

On a compatible x86-64-v3 CPU, replace `--engine baseline22` with `--engine namakasr-avx2` to test the current compatibility build to the scorer. Different implementations can produce different scores. Compare [the published speaker totals](corpus.json) and keep the license and attribution from [NOTICE](../NOTICE) with any redistributed data.
