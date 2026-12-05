# Arena leaderboard - akylai wake word

Rank = **average of per-metric ranks** across all metrics (lower = better). Each cell shows `value (rank)`. Ties break by recall@≤budget FP/hour.

## Overall

| # | system | avg rank | rec@FP | FP/h@R | EER | ROC | AUPRC | F1 | FAR | wcRec |
|---|---|---|---|---|---|---|---|---|---|---|
| 1 | 🥇 energy | 1.00 | 0.000 (1.0) | 216.000 (1.0) | 0.500 (1.0) | 0.500 (1.0) | 0.998 (1.0) | 0.571 (1.0) | 1.000 (1.0) | 1.000 (1.0) |

## FP/hour view (field priority: fewer self-wakes at fixed recall)

| # | system | FP/h @ recall | recall @ ≤budget FP/h | target recall |
|---|---|---|---|---|
| 1 | energy | 216.000 | 0.000 | 0.9 |

### Metrics

- **rec@FP** recall at ≤budget FP/hour · **FP/h@R** FP/hour at fixed recall · **EER** equal error rate · **ROC**/**AUPRC** ranking quality · **F1** max balanced F1 · **FAR** false-accept on confusables · **wcRec** worst-condition recall.
- DET curve and per-word FAR are in each `results/<tag>.json` (detail, not ranked).
