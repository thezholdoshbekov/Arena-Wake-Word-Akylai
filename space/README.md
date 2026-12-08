---
title: Akylai Wake-Word Arena
emoji: 🗣️
colorFrom: indigo
colorTo: green
sdk: static
pinned: false
license: apache-2.0
short_description: Model-agnostic leaderboard for the «akylai» wake word
---

# Akylai Wake-Word Arena

Static leaderboard Space for the **«акылай»** wake word. Every detector is scored on the **same
frozen, pre-augmented eval set** ([`kyrgyz-ai/ww-akylai-arena-evalset`](https://huggingface.co/datasets/kyrgyz-ai/ww-akylai-arena-evalset)),
so a system's place depends only on the system.

- **Overall place** = average of per-metric ranks across all metrics (a "decathlon"), lower = better.
- **FP/hour view** = fewest self-wakes at fixed recall (the field-first priority).

`index.html` fetches every submission from the results dataset
([`KaniTTS-research-team/akylai-arena-results`](https://huggingface.co/datasets/KaniTTS-research-team/akylai-arena-results))
**client-side** and ranks them in the browser with the same rule as the GitHub repo's
`python -m wake_bench.leaderboard`. No server needed — it's a free static Space.

Code, data and the exact commands: **https://github.com/thezholdoshbekov/Arena-Wake-Word-Akylai**

## Config
Edit the three constants at the top of the `<script>` in `index.html`:
`RESULTS_REPO`, `EVALSET_REPO`, `GITHUB_REPO`.

## Optional: run it as a Gradio app locally
`app.py` + `leaderboard_core.py` are an equivalent **Gradio** version of the board (same ranking) you
can run on your own machine; they are not used by the static Space:
```bash
pip install -r requirements.txt
python app.py
```
