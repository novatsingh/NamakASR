# NamakASR 2.3 Fast vs 2.2 Fast

| Measurement | 2.2 Fast | 2.3 Fast |
| --- | ---: | ---: |
| Word error rate · all 2,620 clips | 2.5855% | 2.5987% |
| Word edits · 53,027 words | 1,371 | 1,378 |
| Serial requests · all clips | 173.9× | 178.4× |
| Nine independent workers · all clips | 682.6× | 662.6× |
| Long files · median throughput | 577.1× | 592.5× |
| Warm 11 s clip · median | 57.2 ms | 50.7 ms |
| Warm 11 s clip · p95 | 83.3 ms | 72.1 ms |

The goals were 700× long-file speed, below 2% word error rate on the full corpus and below 40 ms median latency on the warm 11-second recording. **2.3 missed all three targets.** The median long-file speed improved 2.7% and median warm latency fell 11.4%. Nine-worker throughput dropped 2.9% and the new decoder made seven additional word errors.

## One model and the same CPU

Both engines used the unchanged SpeedASR English Q8 checkpoint on one AMD EPYC 9V74 Linux host, logical CPUs 0–8. No training, external language model, reference-driven corrections or transcript cache were used. The 2.2 executable in `bin/baseline22` has the same hash as the released engine. [Verify the numbers](../bench/verify23.py) against the checked-in binaries and measurement files.

<a id="full-test-clean"></a>

### All 2,620 original recordings

Each FLAC was decoded separately as mono 16 kHz PCM16. All 40 speakers and 53,027 normalized reference words are included. The inputs total 19,452.48 seconds. The same normalizer and edit distance scorer were used for both versions. Per-clip edit counts are summed before dividing by the total number of reference words.

| Errors | Insertions | Deletions | Substitutions | Total |
| --- | ---: | ---: | ---: | ---: |
| 2.2 | 102 | 203 | 1066 | 1371 |
| 2.3 | 100 | 206 | 1072 | 1378 |

The serial comparison used a persistent worker per version. The timer starts with a prepared request and ends on receipt of the text. FLAC decoding, model startup, sample warm-up and scoring are excluded. One uninterrupted pass per version took 111.89 s for 2.2 and 109.02 s for 2.3 in timed requests. Median clip times were 32.76 and 32.43 ms. Do not substitute these medians for the fixed 11-second latency test.

The parallel comparison used nine persistent processes per version, one lane each, processing the same independent recordings longest first. This measures aggregate throughput on nine CPUs, including IPC and scheduling. Model initialization and the initial decoding of FLAC to PCM are excluded. It uses more memory than the single-process CLI. Word error rates in this configuration were 2.5855% and 2.5987%. Both full-set runs are single passes on a shared host, so treat small timing differences cautiously.

[2.2 serial and per-speaker scores](full22.json) · [2.3 serial and per-speaker scores](full23.json) · [Parallel runs](parallel23.json)

### Fixed historical workloads

Six trials per engine alternate execution order. Each trial times three complete file invocations totaling 1431.560 seconds of input, including launch and model load. Both versions shorten pauses. Speed uses the original duration divided by median wall time. Across rounds, 2.2 ranged from 527.2× to 670.9× and 2.3 from 515.0× to 679.2×. On the five concatenated development files the respective error rates were 2.315% and 2.374%. These files overlap test-clean and are not extra independent evidence.

Warm latency uses four sessions per engine, alternating the order. Each session excludes one warm-up, then measures 40 complete requests on the same 11.00-second JFK WAV. Includes WAV reading, IPC, inference and reply. No microphone capture or endpoint delay. The p95 is the 152nd sorted time of 160. [Timings, input hashes and transcript hashes](speed23.json)

## What changed

- The Linux build verifies the Namak 0.31.0 compiler archive. Its strict planner chooses approximately 10-second jobs when pause shortening removed more than 3% of an input, otherwise 12 seconds. Quiet-point selection and remaining-duration constraints keep cuts bounded.
- On the optimized CPU path, activation and peak reduction share a pass. Workers get contiguous column tiles. The convolution stripe is 72 rows. Namak generates joiner kernels for one to four active hypotheses. A worker-local cache stores 32 recent three-token prediction vectors keyed by the complete context.
- The first beam keeps up to four paths and drops candidates more than eight log-score units behind. The second search runs with width eight on the same encoded features when there are tokens and normalized path cost exceeds 0.035. This is a heuristic. It can correct or introduce word errors.
- A check on 435 separate short dev-clean clips gave 187 edits with the first pass alone and 180 with the chosen second pass. Alternative search settings were checked after the initial test-clean evaluation. The release kept the initial policy. Treat test-clean as a regression set. No training or parameter updates took place.
- [Live input and batches](streaming.md) reuse loaded weights. The rolling stream re-decodes the open phrase. Mobile and desktop packages share the decoder changes and use portable CPU operations. Their speeds and accuracy can differ.

## Reproduce

Use a compatible Zen 4 Linux machine, Python 3.11+, nine available logical CPUs, GNU tar, curl and the dependencies in the [setup guide](../README.md#linux-setup). The nine-process test holds all decoded PCM in memory. The fetch script initially extracts only the five historical speakers. The next command extracts the full archive. Use a fresh directory.

```sh
make setup
python3 bench/verify23.py
python3 -m venv .venv
. .venv/bin/activate
python -m pip install -r bench/requirements.txt
root="$PWD"
mkdir rerun && cd rerun
bash "$root/bench/fetch.sh"
tar -xzf test-clean.tar.gz
python "$root/bench/full23.py" LibriSpeech/test-clean namakasr-engine > full23.json
python "$root/bench/full23.py" LibriSpeech/test-clean baseline22 > full22.json
python "$root/bench/parallel23.py" LibriSpeech/test-clean > parallel23.json
python "$root/bench/run.py" --fast23 speed23.json
```

Use the shipped executables to reproduce the recorded hashes. The results include model, audio and executable fingerprints. A local rebuild can change the binary hash. Read [the data attribution](../NOTICE) and [the earlier measurements](benchmark.md) for context.

## 2.4.2 regression check

We reran the optimized Linux worker on the 2,620 original test-clean clips. The [new run](file-check-2.4.2.json) and [2.3 baseline](full23.json) match on the model, worker, input and transcript SHA-256 digests and all 40 per-speaker counts.

| File recognition | 2.4.2 rerun |
| --- | ---: |
| Reference words | 53,027 |
| Insertions / deletions / substitutions | 100 / 206 / 1,072 |
| Word error rate | 2.5987% |
| Median / p95 request time | 33.64 / 113.40 ms |
| Serial throughput | 165.87× |

The first attempt stopped after the 1,600-clip progress message. The worker stream ended before the next reply header could be decoded. Its cause is unknown. A fresh process ran the full set from the beginning with exit code 0. No partial results are included. Other build work was running on the host. Use this run to check transcript stability. The timing conditions differed from the original benchmark.

Run `python3 bench/full23.py /path/to/LibriSpeech/test-clean namakasr-engine` with the benchmark dependencies on a compatible AVX-512 VNNI Linux machine. This checks completed utterances. See [the separate live replay](streaming.md#complete-utterance-replay) for first-word timing.
