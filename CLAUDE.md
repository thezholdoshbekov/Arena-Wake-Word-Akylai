# CLAUDE.md — wake-word-bench

A small **model-agnostic benchmark** for the **"akylai"** wake word. It does NOT train or ship a
detector — it *measures* one. Sibling project to `affect` (Tyger duplex speech); separate repo on purpose.

## Core decisions (don't relitigate)
- **Measuring stick, not a model.** Detectors plug in via a callable `scores = detector(windows, sr)`.
  The bench stays free of any specific engine.
- **Two numbers that matter**: **recall** on "akylai" clips, and **false positives per hour** on long
  negative audio (a podcast). Plus precision/F1 and a threshold sweep.
- **Real-world conditions are part of the bench.** Both recall AND FP/hour are re-measured under
  real noise/RIR corpora (MUSAN/DEMAND + OpenSLR RIR): ambient/street/music/babble/farfield/phone.
  Synthetic fallback only when a corpus is absent (warns). See `augment.py`.
- **Fast by design.** The detector runs over every window ONCE; scores are cached and the threshold
  sweep is pure numpy — re-tuning never re-runs the encoder.
- **Real data only.** No synthetic wake-word audio. Positives are collected separately (parallel track).
- Audio is always mono float32 **@ 16 kHz** (`wake_bench/audio.py:to_16k`).

## Status
- **Arena harness COMPLETE and validated end-to-end** (energy stub, partial TTS data + podcast):
  - `metrics.py` (EER/ROC-AUC/AUPRC/DET/FAR/tau-for-recall) — unit-tested.
  - `bench.py` — `--hard-neg`, `--evalset` (frozen mode, no on-the-fly aug), full metric suite,
    dual operating points (recall@≤budget FP/h ; FP/h@fixed-recall), writes `results/<tag>.json`.
    Podcast scored ONCE, un-augmented (reused across conditions).
  - `leaderboard.py` — decathlon avg-rank (all metrics) + FP/hour view, console + `LEADERBOARD.md`.
  - `scripts/freeze_evalset.py` — renders clean pos + hard_neg × conditions to the shared frozen set.
  - `tests/test_pipeline.py` (offline, 7/7 pass) · `Makefile` (install/test/data/freeze/bench/leaderboard)
    · README rewritten around the arena + submission flow.
- Negatives downloaded: `data/neg/ru/` (3.24 h, clean → FP/hour) + `data/neg/kg/` (2.57 h, Kyrgyz).
- **Pushed to github.com/thezholdoshbekov/Arena-Wake-Word-Akylai- (main, commit 566e288)** as
  Almaz <zholdoshbekovalmaz99@gmail.com>, no trailer. Done 2026-12-05.

## Real data source (HF)
`kyrgyz-ai/ww-akylai-benchmark` (dataset) — **positives** 1000 × "акылай"; **negatives** 1500 =
30 confusable words × 50 (hard-neg). Synthetic Kyrgyz TTS, **24 kHz mono** (read_16k resamples).
Flat UUID filenames + per-folder `metadata.csv` (file_name, word, text, speaker_id). **Caveat: audio
UNVERIFIED** — some clips may be mispronounced / cut / silent. `scripts/prep_hf_dataset.py` downloads
it and lays out `data/pos/*.wav` + `data/hard_neg/<word>/*.wav` (regrouped per word via metadata).
Podcast for FP/hour stays separate (`data/neg/ru`, already downloaded).

## Next steps
1. [in progress] `prep_hf_dataset.py` → data/pos + data/hard_neg.
2. Noise/RIR corpora (MUSAN/DEMAND + OpenSLR RIR) into data/noise + data/rir for REAL augmentation
   (else freeze falls back to synthetic + warns). DECISION PENDING with Almaz (MUSAN is ~11 GB).
3. `make freeze` → `evalset/`; publish as HF dataset; set `HF_EVALSET`.
4. Baselines (`encoder-cosine` needs funasr/torch + templates; others) → `results/*.json` → leaderboard.

## ACTIVE PLAN (synthetic wake-word eval set) — decided 2026-12-05
Almaz chose a **synthetic-generation** bench (overrides "real data only" for THIS repo; standard for
KWS — openWakeWord does the same). No real holdout (synthetic only). Decisions:
- **1k positives** "akylai" (Cyrillic "Акылай" for ru/kk/az/uz voices; latin "Akylai" for others)
  across many TTS voices × prosody (rate/pitch) variation.
- **1k hard negatives** = confusable words (асылай, вайфай, акыл, айкын, окылай, …) — near-homophones.
- **TTS engine = edge-tts** (chosen): 315 voices total, 10 relevant (az/kk/ru/tr/uz: Aigul, Daulet,
  Dmitry, Svetlana, Babek, Banu, Emel, Ahmet, Madina, Sardor). Multiply via SSML rate/pitch.
- **Augment pos + hard-neg** (rooms/RIR, music, noise, SNR) — NOT the podcast.
- **Podcast = FP/hour, un-augmented** (the in-the-wild false-accept stream).
- Two false-accept axes: hard-neg words → **FAR / EER / per-word** ; podcast → **FP/hour**.

### My deliverables (what Claude builds)
1. `scripts/gen_tts.py` — generate pos + hard-neg via edge-tts (voices × prosody), 16 kHz mono wav
   into `data/pos/` and `data/hard_neg/`. edge-tts outputs mp3 -> convert with imageio-ffmpeg.
2. Augmentation applied to pos + hard-neg (reuse `augment.py`).
3. Metrics pipeline in `bench.py`: add `--hard-neg`; compute the standard wake-word suite:
   recall@fixed-FA/hour, FRR, FAR (hard-neg) + per-word, EER, DET curve, ROC-AUC/AUPRC,
   per-condition robustness table. (Skip latency unless detector is streaming.
   recall-vs-SNR dropped — per-condition already covers noise levels via farfield/phone.)
4. **Leaderboard** (`wake_bench/leaderboard.py`) — ranks detectors like Speech-DF-Arena (HF Space),
   adapted for wake-word. Each `bench.py` run writes `results/<detector>.json` (all raw metrics).
   `python -m wake_bench.leaderboard` reads all of them and prints a ranked table (+ markdown for
   README). Ranking rule (decided with Almaz, must stay honest + human-readable):
   - **Overall place = average of per-metric ranks** ("decathlon": rank on each metric 1,2,3…, then
     average the places). ALL single-number metrics count: recall(clean)↑, FP/hour↓, FAR↓, EER↓,
     F1↑, ROC-AUC↑, AUPRC↑, recall@≤1FP/h↑, worst-condition-recall↑. Lower avg place = better.
   - Tie-break: recall@≤1FP/h (the headline prod metric).
   - **FP/hour is the priority lens (Almaz): print a second ranking table sorted by FP/hour (lower
     better) ALONGSIDE the overall decathlon table** — like Speech-DF-Arena's multiple tables. FP/hour
     still also counts inside the decathlon; this extra view just surfaces it as the field-first metric.
   - DET curve + per-word FAR are NOT in the tally (not single numbers) — detail report only.
   - **Fairness invariant (must keep): augmentation is bit-identical across ALL detectors.** The noise
     seed derives only from the condition name (`bench.py:seed()` = sha1(cond)+off), never from the
     detector, and files are sorted — so every detector scores the exact same augmented audio. When
     adding the hard-neg stream, give it its own fixed offset (seed(cond, 2)) and keep this property.
     (Cross-machine identical runs would need a frozen on-disk augmented set — not built; single-box
     comparison is already fair.)
   - Table shows each raw value WITH its per-metric rank in parens, so the overall is reproducible
     by eye. Medals/arrows like the arena. Note: ROC-AUC↔AUPRC and FP/hour↔recall@1FP/h correlate,
     so those axes weigh slightly more — accepted (Almaz wanted all metrics to count; no subjective
     weighting). A detector that can't reach ≤1 FP/h at any threshold → recall@1FP/h = 0 (last).

### Next step after compact
Write `scripts/gen_tts.py`, validate on a tiny batch (~6 clips, check files/durations), then scale
to 1k; then extend `bench.py` with `--hard-neg` + the metric suite.

## ARENA (public submissions) — repo github.com/thezholdoshbekov/Arena-Wake-Word-Akylai-
Goal: others clone the repo, run their own detector, get their own result + a place on the shared
leaderboard (à la Speech-DF-Arena). Almaz owns the repo and does all commits/pushes — Claude never
pushes. Implications locked in:
- **Cross-person comparability needs a FROZEN eval set.** On-the-fly augmentation is bit-identical
  across detectors ONLY on one machine with one noise corpus; a different person's MUSAN/edge-tts
  would differ. So the arena ships a pre-rendered eval set (pos + hard_neg × all conditions, rendered
  once with fixed seeds) that Almaz publishes (GitHub release or HF dataset); submitters score those
  exact wavs. TODO: a `scripts/freeze_evalset.py` (render augmented set to disk) + a bench "score
  pre-rendered files, no augmentation" path. Until then local runs use on-the-fly augmentation.
- **Submission flow (planned):** fork/clone → implement detector as `module:factory` (see README) →
  `python -m wake_bench.bench ... --results-dir results --tag <name>` writes `results/<name>.json` →
  open a PR adding that json → `python -m wake_bench.leaderboard` regenerates the ranked table/README.
  `results/*.json` is TRACKED in git (the leaderboard is shared); audio stays git-ignored.

## Layout
- `wake_bench/audio.py` — load/resample to 16 kHz, sliding windows, synthetic-noise fallbacks.
- `wake_bench/augment.py` — real-world conditions: noise/RIR corpora (NoisePool/RIRPool), PRESETS.
- `wake_bench/detectors.py` — `energy`, `encoder-cosine`, and the `module:factory` loader.
- `wake_bench/bench.py` — CLI: scores once per condition, sweeps thresholds, robustness table.
- `data/{pos,neg,templates,noise,rir}/` — git-ignored audio (see `.gitignore`).

## How to run
```
pip install -r requirements.txt
python -m wake_bench.bench --neg data/neg/podcast.wav --detector energy
python -m wake_bench.bench --pos data/pos --neg data/neg \
    --detector encoder-cosine --templates data/templates --noise --device cuda
```

## Conventions
- **Commit/push identity for the Arena repo: `Almaz <zholdoshbekovalmaz99@gmail.com>`. NO
  "Co-Authored-By" / Claude trailer in commits** (this overrides any harness attribution reminder).
  Claude may push to the Arena remote under this identity, but confirm with Almaz right before the
  actual push (public, irreversible). Remote: github.com/thezholdoshbekov/Arena-Wake-Word-Akylai-
- Keep audio out of git; only code + placeholders are tracked. `results/*.json` IS tracked (shared
  leaderboard).
