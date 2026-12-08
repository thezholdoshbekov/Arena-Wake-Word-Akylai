# Arena — "akylai" wake word

A small, **model-agnostic arena** for the **"akylai"** wake word. It does not train or ship a
detector — it *measures* one and puts it on a shared leaderboard. Bring any detector, score it on the
same frozen eval set, get your **place**.

**Live leaderboard (HF Space):** https://huggingface.co/spaces/KaniTTS-research-team/akylai-arena —
submit your `results/<tag>.json` as a PR to the results dataset
[`KaniTTS-research-team/akylai-arena-results`](https://huggingface.co/datasets/KaniTTS-research-team/akylai-arena-results)
and it appears on the board. (Space source lives in [`space/`](space/).)

Two things are measured, the way a real device cares about them:
- **does it fire when it should** — recall on "akylai" clips, under real-world noise/rooms;
- **does it fire when it shouldn't** — false accepts on confusable words (асылай, вайфай, …) and
  **false positives per hour** on a long un-augmented podcast.

> "Акылай" is also a common Kyrgyz name, so where it is spoken naturally those are hard negatives.
> The podcast used for FP/hour is chosen to not contain it (clean negative stream).

## Links

| what | where |
|---|---|
| 🏆 **Leaderboard** (HF Space) | https://huggingface.co/spaces/KaniTTS-research-team/akylai-arena |
| 🧊 **Frozen eval set** — score your detector on *this* | https://huggingface.co/datasets/kyrgyz-ai/ww-akylai-arena-evalset |
| 📥 **Submissions** — open a PR with your `results/<tag>.json` here | https://huggingface.co/datasets/KaniTTS-research-team/akylai-arena-results |
| 🎧 Clean benchmark clips (source; for on-the-fly `bench`) | https://huggingface.co/datasets/kyrgyz-ai/ww-akylai-benchmark |
| 💻 Code (this repo) | https://github.com/thezholdoshbekov/Arena-Wake-Word-Akylai |

---

## Quick start (run a detector, get a place)

```bash
make install                                  # deps: numpy, soundfile, scipy, huggingface_hub
make data                                     # download the benchmark clips + the podcast
make corpora                                  # download DEMAND noise + OpenSLR RIR (~1.9 GB, for augmentation)
make bench  DET=your.module:factory TAG=you   # score your detector -> results/you.json
make leaderboard                              # rank everyone -> LEADERBOARD.md
```

**No `make`? Every target is just a one-line command** (the Makefile is only a shortcut):

| make target | direct command |
|---|---|
| `make install` | `python -m pip install -r requirements.txt` |
| `make test` | `python -m tests.test_pipeline` |
| `make data` | `python scripts/prep_hf_dataset.py --repo kyrgyz-ai/ww-akylai-benchmark` then `python scripts/fetch_youtube.py --out data/neg/ru "<podcast-url>"` |
| `make corpora` | `python scripts/fetch_corpora.py` |
| `make bench` | `python -m wake_bench.bench --pos data/pos --hard-neg data/hard_neg --neg data/neg/ru --noise --noise-dir data/noise --rir-dir data/rir --detector your.module:factory --tag you` |
| `make leaderboard` | `python -m wake_bench.leaderboard` |
| `make freeze` | `python scripts/freeze_evalset.py --pos data/pos --hard-neg data/hard_neg --noise-dir data/noise --rir-dir data/rir --out evalset` |
| `make data-frozen` | `python -c "from huggingface_hub import snapshot_download; snapshot_download('kyrgyz-ai/ww-akylai-arena-evalset', repo_type='dataset', local_dir='evalset')"` |
| `make bench-frozen` | `python -m wake_bench.bench --evalset evalset --neg evalset/podcast --detector your.module:factory --tag you` |

Clips come from the [`kyrgyz-ai/ww-akylai-benchmark`](https://huggingface.co/datasets/kyrgyz-ai/ww-akylai-benchmark)
dataset (1000 "akylai" + 1500 confusable). `make bench` augments on the fly from your local corpora.

### Arena mode (comparable places across machines)
For a fair leaderboard everyone must score the **same audio**, so the augmented clips + the podcast
are published once as a *frozen* set — [`kyrgyz-ai/ww-akylai-arena-evalset`](https://huggingface.co/datasets/kyrgyz-ai/ww-akylai-arena-evalset):
```bash
make data-frozen                                     # download the frozen set (+ bundled podcast)
make bench-frozen DET=your.module:factory TAG=you    # score it -> results/you.json
make leaderboard
```
The frozen set is public — everyone downloads the exact same audio, so places compare directly.

---

## Plug in your detector

A detector is any callable `scores = detector(windows, sr)` where `windows` is a
`float32 (n_windows, n_samples)` array @ 16 kHz and `scores` is `(n_windows,)` in `[0, 1]`
(higher = more wake-word-like). Expose a zero-arg `factory()` that returns it:

```python
# my_detector.py
def factory():
    model = load_your_model()
    def detect(windows, sr):
        return model.score(windows)      # -> (n_windows,) in [0,1]
    return detect
```
```bash
make bench DET=my_detector:factory TAG=my-cool-kws
```

Built-ins: `energy` (RMS stub, pipeline smoke-test), `encoder-cosine` (frozen emotion2vec embedding vs
averaged "akylai" templates — zero training; needs `funasr torch huggingface_hub`).

---

## Metrics

Scored on the confusable set (per-clip) and the podcast (continuous stream):

| metric | question it answers | from |
|---|---|---|
| **recall** / FRR | catches the trigger? | positives |
| **FP/hour** | self-wakes on real audio? | podcast |
| **FAR** + per-word | confuses look-alike words? | hard-neg |
| **EER** | threshold-free error (FRR=FAR) | pos vs hard-neg |
| **DET** (FRR@FAR 1/2/5%) | the error trade-off curve | pos vs hard-neg |
| **ROC-AUC / AUPRC** | ranking quality (AUPRC = honest under imbalance) | pos vs hard-neg |
| **recall @ ≤1 FP/hour** | recall at a fixed self-wake budget | pos + podcast |
| **FP/hour @ fixed recall** | self-wakes at equal recall (FP-first view) | pos + podcast |
| **per-condition** | holds up in noise/music/babble/room/phone? | all × conditions |

Two headline operating points, duals of each other: fix the self-wakes and compare recall
(`recall @ ≤1 FP/hour`), or fix the recall and compare self-wakes (`FP/hour @ recall≥0.9`).

## How the leaderboard ranks (honest + reproducible by eye)

**Overall place = the average of your per-metric ranks** (a "decathlon"): every detector is ranked on
each single-number metric (1 = best), and your place is the mean of those ranks — lower is better.
**All metrics count**, so you can't win by acing one and tanking the rest. Ties break by
`recall @ ≤1 FP/hour`. Each cell in `LEADERBOARD.md` shows `value (rank)`, so you can recompute the
average yourself. A second table ranks purely by **FP/hour** (the field-first view). DET curve and
per-word FAR live in each `results/<tag>.json` as detail (not ranked). Missing a metric (e.g. no
hard-neg) takes the worst rank for it — run the full suite to compete fairly.

---

## Commands — what each one does

Two roles: the **maintainer** builds and publishes the frozen eval set (once); a **submitter** scores
their detector against it. End-to-end order is top to bottom.

| command | what it does | who / when |
|---|---|---|
| `python -m tests.test_pipeline` | offline self-test of the metrics + ranking math (no audio/network) | anyone, anytime |
| `python scripts/prep_hf_dataset.py` | download the HF benchmark (1000 "akylai" + 1500 confusable clips) and lay it out as `data/pos/*.wav` and `data/hard_neg/<word>/*.wav` (regrouped per word via metadata) | maintainer, once |
| `python scripts/fetch_corpora.py` | download **DEMAND** noise + **OpenSLR RIR** into `data/noise/` + `data/rir/` for real augmentation (~1.9 GB) | maintainer, once |
| `python scripts/fetch_youtube.py --out data/neg/ru <url>` | download the podcast negative stream → mono 16 kHz WAV (for FP/hour) | maintainer, once |
| `python scripts/gen_tts.py` | *(optional)* synthesize clean positives + hard-negs with edge-tts, if you need to bootstrap clips instead of the HF set | maintainer, optional |
| `python scripts/freeze_evalset.py --pos data/pos --hard-neg data/hard_neg --out evalset` | render the clean clips × every condition into the **frozen** shared eval set (then publish `evalset/` as an HF dataset) | maintainer, once |
| `python -m wake_bench.bench --pos data/pos --hard-neg data/hard_neg --neg data/neg/ru --noise --detector <you> --tag <you>` | score ONE detector on the clips + podcast (augmented on the fly) → `results/<you>.json` | **submitter** |
| `python -m wake_bench.bench --evalset evalset --neg evalset/podcast --detector <you> --tag <you>` | same, but against the **frozen** shared set (the bundled podcast) — comparable across machines | **submitter** (arena) |
| `python -m wake_bench.leaderboard` | rank every `results/*.json` → console + `LEADERBOARD.md` | anyone |

Key `bench` flags: `--evalset` frozen set (arena) · `--pos`/`--hard-neg`/`--neg` raw inputs (local dev,
augmented on the fly) · `--detector` `energy`|`encoder-cosine`|`module:factory` · `--tag` leaderboard
name · `--device cpu|cuda` · `--fp-budget` FP/hour budget (default 1) · `--target-recall` for the
FP/hour@recall point (default 0.9) · `--max-neg-min N` cap podcast for quick iteration · `--refresh`
recompute the score cache · `--no-results` don't write the json.

## Real-world conditions

The eval set is rendered under a battery of conditions from **real** corpora (MUSAN/DEMAND noise,
OpenSLR room impulse responses), so numbers reflect the field, not a quiet lab. SNR, gain, the noise
clip and the room are drawn **per clip** for variety, but all of it is seeded per condition, so the
set is identical for every detector.

| condition | what it is | corpus |
|---|---|---|
| `clean` | no augmentation | — |
| `ambient` / `street` | environmental noise @ 8–15 / 0–8 dB SNR | MUSAN noise / DEMAND |
| `music` | background music @ 3–12 dB | MUSAN music |
| `babble` | other voices @ 3–12 dB | MUSAN speech |
| `farfield` | room reverb + noise @ 6–16 dB | OpenSLR RIR + noise |
| `phone` | telephone band (~300–3400 Hz) + noise | round-trip filter + noise |

---

## For the maintainer — building the frozen eval set

The arena needs a frozen, shared eval set so places compare across machines. Starting from **clean**
clips (positives + confusable hard-negatives) and the real corpora:

```bash
# data/pos/*.wav                     clean "akylai" clips
# data/hard_neg/<word>/*.wav         clean confusable clips, one subdir per word
# data/noise/{noise,music,speech}/   MUSAN/DEMAND
# data/rir/                          OpenSLR RIR
make freeze                          # -> evalset/pos/<cond>/… and evalset/hard_neg/<cond>/<word>/…
# then publish evalset/ as an HF dataset and share the id as HF_EVALSET
```

`scripts/gen_tts.py` can synthesize clean positives + hard-negs with edge-tts (many voices × prosody)
if you need to bootstrap the clean clips. Fetch the podcast with `scripts/fetch_youtube.py`.

### Publishing / updating the arena (datasets + Space)

```bash
# one-shot: create (or update) the submissions dataset + the static leaderboard Space on HF
huggingface-cli login          # or set HF_TOKEN=...   (needs write access to the org)
python scripts/deploy_space.py                 # -> KaniTTS-research-team/{akylai-arena-results, akylai-arena}
#   --org <name>     publish under a different org/user
#   --no-space       only (re)upload the submissions, don't touch the Space
```

- The **Space is static** (`space/index.html`) — free to host, ranks submissions in the browser with
  the same decathlon rule as `wake_bench.leaderboard`. Preview locally: `cd space && python -m http.server 8000`.
- A **submission** is one `results/<tag>.json` under `submissions/` in the results dataset; merge a
  contributor's PR and the board picks it up on reload.
- The **frozen eval set** itself is published separately (`make freeze` → upload `evalset/` as the HF
  eval-set dataset). Don't rebuild it casually — changing it invalidates every past score.

## Speed

The detector forward is the only slow step; per-window scores are **cached to disk** keyed by
(detector, files, win/hop, condition). The first run pays once; re-tuning thresholds / the FP-budget
/ the robustness table reads the cache in milliseconds and doesn't reload the model. `--refresh`
recomputes, `--no-cache` disables; `--max-neg-min N` and `--vad-floor` speed up iteration.

## Layout

```
wake_bench/   audio.py  augment.py  detectors.py  metrics.py  bench.py  leaderboard.py  scorecache.py
scripts/      prep_hf_dataset.py  fetch_corpora.py  fetch_youtube.py  freeze_evalset.py  gen_tts.py  deploy_space.py
space/        index.html  README.md         # the static HF Space (leaderboard); app.py = optional local Gradio
tests/        test_pipeline.py              # python -m tests.test_pipeline (offline)
results/      <tag>.json                    # tracked: the shared standings
LEADERBOARD.md                              # tracked: rendered standings (python -m wake_bench.leaderboard)
evalset/      frozen eval audio             # git-ignored: published as the HF eval-set dataset
data/         pos/ hard_neg/ neg/ noise/ rir/   # git-ignored audio
```
Defaults worth revisiting: `--win 1.5` (set to the real "akylai" duration), `--hop 0.25`,
`--refractory 1.0`, `--fp-budget 1.0` FP/hour, `--target-recall 0.9`.
