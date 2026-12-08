---
title: Akylai Wake-Word Arena
emoji: 🗣️
colorFrom: indigo
colorTo: green
sdk: gradio
sdk_version: 4.44.0
app_file: app.py
pinned: false
license: apache-2.0
short_description: Model-agnostic leaderboard for the «akylai» wake word
---

# Akylai Wake-Word Arena

Leaderboard Space for the **«акылай»** wake word. Every detector is scored on the **same frozen,
pre-augmented eval set** ([`kyrgyz-ai/ww-akylai-arena-evalset`](https://huggingface.co/datasets/kyrgyz-ai/ww-akylai-arena-evalset)),
so a system's place depends only on the system.

- **Overall place** = average of per-metric ranks across all metrics (a "decathlon"), lower = better.
- **FP/hour view** = fewest self-wakes at fixed recall (the field-first priority).

Reads submissions from the results dataset (`RESULTS_REPO`, default
`KaniTTS-research-team/akylai-arena-results`) and ranks them with the same rule as the GitHub repo's
`python -m wake_bench.leaderboard`.

Code, data and the exact commands: **https://github.com/thezholdoshbekov/Arena-Wake-Word-Akylai-**

## Config (Space variables — public, not secrets)
| var | default | meaning |
|---|---|---|
| `RESULTS_REPO` | `KaniTTS-research-team/akylai-arena-results` | dataset of submitted `results/<tag>.json` |
| `EVALSET_REPO` | `kyrgyz-ai/ww-akylai-arena-evalset` | the frozen eval set |
| `GITHUB_REPO` | `thezholdoshbekov/Arena-Wake-Word-Akylai-` | arena code repo |

## Local run
```bash
pip install -r requirements.txt
python app.py
```
