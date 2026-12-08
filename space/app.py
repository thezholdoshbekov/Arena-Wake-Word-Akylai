"""Akylai Wake-Word Arena -- HF Space (Gradio).

Reads every submission (results/<tag>.json) from the RESULTS dataset on the Hub and ranks detectors
two ways: the OVERALL "decathlon" (average of per-metric ranks across all metrics) and the FP/hour
field-priority view. Same ranking rule as the GitHub repo's `python -m wake_bench.leaderboard`.

Submissions: a participant runs the frozen eval locally (`make bench-frozen`), gets results/<tag>.json,
and opens a PR to the RESULTS dataset adding that file under submissions/. A maintainer sanity-checks
and merges; this Space picks it up on the next restart/refresh.

Config (Space variables, NOT secrets -- everything here is public):
  RESULTS_REPO   HF dataset id holding the submitted jsons   (default KaniTTS-research-team/akylai-arena-results)
  EVALSET_REPO   HF dataset id of the frozen eval set        (default kyrgyz-ai/ww-akylai-arena-evalset)
  GITHUB_REPO    the arena code repo                          (default thezholdoshbekov/Arena-Wake-Word-Akylai-)
"""
import os
import pandas as pd
import gradio as gr
from huggingface_hub import snapshot_download

from leaderboard_core import (
    load_results, compute, overall_rows, overall_headers, fphour_rows, fphour_headers,
)

RESULTS_REPO = os.getenv("RESULTS_REPO", "KaniTTS-research-team/akylai-arena-results")
EVALSET_REPO = os.getenv("EVALSET_REPO", "kyrgyz-ai/ww-akylai-arena-evalset")
GITHUB_REPO = os.getenv("GITHUB_REPO", "thezholdoshbekov/Arena-Wake-Word-Akylai-")
GITHUB_URL = f"https://github.com/{GITHUB_REPO}"


def _load():
    """Download the results dataset and rank it. Returns (overall_df, fphour_df, n, error_or_None)."""
    try:
        local = snapshot_download(repo_id=RESULTS_REPO, repo_type="dataset")
    except Exception as e:  # dataset missing / network -- show an empty board, not a crash
        return None, None, 0, f"could not load results dataset `{RESULTS_REPO}`: {e}"
    recs = load_results(local)
    if not recs:
        return None, None, 0, None
    recs = compute(recs)
    odf = pd.DataFrame(overall_rows(recs), columns=overall_headers())
    fdf = pd.DataFrame(fphour_rows(recs), columns=fphour_headers())
    return odf, fdf, len(recs), None


INTRO = f"""
# 🗣️ Akylai Wake-Word Arena

A model-agnostic leaderboard for the **«акылай»** wake word. Every detector is scored on the **exact
same frozen, pre-augmented eval set** ([`{EVALSET_REPO}`](https://huggingface.co/datasets/{EVALSET_REPO})),
so a system's place depends only on the system -- not on whose noise corpus or random seed was installed.

Two things are measured the way a real device cares: **does it fire when it should** (recall on
«акылай» under real-world noise/rooms) and **does it fire when it shouldn't** (false accepts on
confusable names like *Асылай, Абылай*, and false positives per hour on a long podcast).

Code, data and the exact commands: **[{GITHUB_REPO}]({GITHUB_URL})**.
"""

RANK_EXPLAIN = """
### How the place is computed (honest + reproducible by eye)

**Overall place = the average of your per-metric ranks** (a "decathlon"): each detector is ranked on
*every* single-number metric (1 = best), and the place is the mean of those ranks -- lower is better.
**All metrics count**, so you can't win by acing one and tanking the rest. Ties break by
`recall @ ≤1 FP/hour`. Each cell shows `value (rank)`, so you can recompute the average yourself.

A second table is the **FP/hour view** -- the field-first priority: fewest self-wakes at a fixed
recall. A detector missing a metric takes the worst rank for it, so run the full suite to compete.
"""

METRICS_DOC = """
### The metrics

| metric | question it answers | from |
|---|---|---|
| **rec@FP** — recall @ ≤1 FP/hour | how often it catches the trigger at a usable false-wake budget | positives + podcast |
| **FP/h@R** — FP/hour @ fixed recall | self-wakes per hour at equal recall (field priority) | positives + podcast |
| **EER** | threshold-free error where miss-rate = false-accept-rate | pos vs confusables |
| **ROC** / **AUPRC** | ranking quality (AUPRC is honest under class imbalance) | pos vs confusables |
| **F1** | best balanced F1 over the threshold sweep | pos vs confusables |
| **FAR** | false accepts on confusable words at the operating point | confusables |
| **wcRec** — worst-condition recall | recall in the single worst acoustic condition (robustness) | all × conditions |

Conditions the eval set is rendered under: `clean, ambient, street, music, babble, farfield, phone`
(real DEMAND noise + OpenSLR room impulse responses; identical audio for everyone).
DET curve and per-word FAR live in each submission json as detail (not ranked).
"""


def submit_doc():
    return f"""
### Submit your detector

1. **Clone the arena** and install:
   ```bash
   git clone {GITHUB_URL}
   cd {GITHUB_REPO.split('/')[-1]} && pip install -r requirements.txt
   ```
2. **Get the frozen eval set** (the same audio everyone is scored on):
   ```bash
   make data-frozen
   ```
3. **Wrap your detector** as `scores = detector(windows, sr)` with a zero-arg `factory()`, then score it:
   ```bash
   make bench-frozen DET=your_module:factory TAG=your-system-name
   ```
   This writes `results/your-system-name.json`.
4. **Submit** that json by opening a Pull Request to the results dataset
   **[`{RESULTS_REPO}`](https://huggingface.co/datasets/{RESULTS_REPO})**, adding your file under
   `submissions/your-system-name.json`. A maintainer sanity-checks it and merges; the board updates
   on the next refresh.

**Fair-play rules**
- Do **not** train, fine-tune, or tune thresholds on the frozen eval set — it is a held-out test set.
- One checkpoint, one config, scored consistently across all conditions.
- The json must come from an unmodified `wake_bench.bench --evalset` run (so FP/hour uses the shared podcast).
"""


def build():
    odf, fdf, n, err = _load()
    with gr.Blocks(theme=gr.themes.Soft(text_size=gr.themes.sizes.text_md), title="Akylai Wake-Word Arena") as demo:
        gr.Markdown(INTRO)
        if err:
            gr.Markdown(f"> ⚠️ {err}")

        with gr.Tabs():
            with gr.Tab("🏆 Leaderboard"):
                gr.Markdown(RANK_EXPLAIN)
                if n == 0:
                    gr.Markdown("_No submissions yet — be the first (see the **Submit** tab)._")
                else:
                    gr.Markdown(f"**{n}** system(s) submitted.")
                    gr.Markdown("#### Overall — average rank across all metrics (lower = better)")
                    gr.Dataframe(value=odf, interactive=False, wrap=True, elem_id="overall-table")
                    gr.Markdown("#### FP/hour view — fewer self-wakes at fixed recall (field priority)")
                    gr.Dataframe(value=fdf, interactive=False, wrap=True, elem_id="fphour-table")

            with gr.Tab("📏 Metrics"):
                gr.Markdown(METRICS_DOC)

            with gr.Tab("📤 Submit"):
                gr.Markdown(submit_doc())

            with gr.Tab("ℹ️ About"):
                gr.Markdown(INTRO)
                gr.Markdown(
                    "**«Акылай»** is also a common Kyrgyz name, so where it is spoken naturally those are "
                    "hard negatives. The podcast used for FP/hour is chosen not to contain the trigger "
                    "(a clean negative stream)."
                )
    return demo


if __name__ == "__main__":
    build().launch()
