"""Ranking core for the akylai Arena Space.

Vendored from wake_bench/leaderboard.py so the Space has no audio/torch deps -- it only reads the
submitted results/*.json and ranks them. Keep the METRICS list and the ranking rule IN SYNC with
wake_bench/leaderboard.py (same decathlon: avg of per-metric ranks; ties break by recall@budget).
"""
import os
import json
import glob

# (json key, short label, direction) -- every single-number metric feeds the overall average rank.
METRICS = [
    ("recall_at_budget", "rec@FP", "higher"),  # recall @ <= budget FP/hour  (usability)
    ("fphr_at_recall",   "FP/h@R", "lower"),   # FP/hour @ fixed recall      (field priority)
    ("eer",              "EER",    "lower"),   # equal error rate (vs confusables)
    ("roc_auc",          "ROC",    "higher"),
    ("auprc",            "AUPRC",  "higher"),
    ("maxf1",            "F1",     "higher"),
    ("far_at_op",        "FAR",    "lower"),   # false-accept on confusables @ operating point
    ("worst_cond_recall","wcRec",  "higher"),  # recall in the worst acoustic condition (robustness)
]


def load_results(results_dir):
    recs = []
    for p in sorted(glob.glob(os.path.join(results_dir, "**", "*.json"), recursive=True)):
        try:
            with open(p, encoding="utf-8") as fh:
                d = json.load(fh)
            if not isinstance(d, dict):
                continue
            d.setdefault("tag", os.path.splitext(os.path.basename(p))[0])
            recs.append(d)
        except (json.JSONDecodeError, OSError):
            continue
    return recs


def rank_column(recs, key, direction):
    """Map tag -> rank (1=best). Ties share the average rank; a missing value gets the worst rank."""
    n = len(recs)
    present = [(r["tag"], r.get(key)) for r in recs if isinstance(r.get(key), (int, float))]
    present.sort(key=lambda t: t[1], reverse=(direction == "higher"))
    ranks, i = {}, 0
    while i < len(present):
        j = i
        while j + 1 < len(present) and present[j + 1][1] == present[i][1]:
            j += 1
        avg = (i + j) / 2 + 1
        for k in range(i, j + 1):
            ranks[present[k][0]] = avg
        i = j + 1
    for r in recs:
        ranks.setdefault(r["tag"], n)
    return ranks


def compute(recs):
    """Attach per-metric ranks and the overall average rank. Returns the list sorted best-first."""
    rank_by_metric = {key: rank_column(recs, key, d) for key, _, d in METRICS}
    for r in recs:
        per = [rank_by_metric[key][r["tag"]] for key, _, _ in METRICS]
        r["_ranks"] = {key: rank_by_metric[key][r["tag"]] for key, _, _ in METRICS}
        r["_overall"] = sum(per) / len(per)
    recs.sort(key=lambda r: (r["_overall"], -(r.get("recall_at_budget") or 0)))
    return recs


def _fmt(v):
    return "-" if not isinstance(v, (int, float)) else f"{v:.3f}"


def overall_rows(recs):
    """List of rows for the overall table: Rank, System, Avg rank, then value(rank) per metric."""
    emoji = {1: "🥇", 2: "🥈", 3: "🥉"}
    rows = []
    for i, r in enumerate(recs, 1):
        tag = f"{emoji.get(i, '')} {r['tag']}".strip()
        cells = [f"{_fmt(r.get(key))} ({r['_ranks'][key]:.1f})" for key, _, _ in METRICS]
        rows.append([i, tag, f"{r['_overall']:.2f}"] + cells)
    return rows


def overall_headers():
    return ["#", "System", "Avg rank"] + [lbl for _, lbl, _ in METRICS]


def fphour_rows(recs):
    """List of rows for the FP/hour (field-priority) view, ordered by FP/hour @ fixed recall."""
    ordered = sorted(
        recs,
        key=lambda r: (r.get("fphr_at_recall") if isinstance(r.get("fphr_at_recall"), (int, float)) else float("inf")),
    )
    rows = []
    for i, r in enumerate(ordered, 1):
        rows.append([
            i, r["tag"], _fmt(r.get("fphr_at_recall")),
            _fmt(r.get("recall_at_budget")), str(r.get("target_recall", "-")),
        ])
    return rows


def fphour_headers():
    return ["#", "System", "FP/h @ recall", "recall @ ≤budget FP/h", "target recall"]
