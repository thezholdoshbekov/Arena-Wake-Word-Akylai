"""Arena leaderboard: rank every detector in results/*.json and render the standings.

Each `wake_bench.bench` run drops a results/<tag>.json. This reads them all and ranks detectors two
ways (both printed, and written to LEADERBOARD.md):

  1. OVERALL  -- "decathlon": rank every detector on EACH single-number metric (1=best), then the
     place is the AVERAGE of those per-metric ranks (lower = better). ALL metrics count, so you can't
     win by acing one and tanking the rest. Ties break by recall@<=budget FP/hour (the headline).
  2. FP/HOUR  -- the field-first view Almaz asked to foreground: ranked by FP/hour @ fixed recall
     (lower = fewer self-wakes at equal recall).

Honest + reproducible by eye: each raw value is shown WITH its per-metric rank in (parens), so you
can recompute the average yourself. A detector missing a metric (e.g. ran without --hard-neg) takes
the worst rank for it -- run the full suite to compete fairly. DET curve + per-word FAR are detail,
not ranked.

  python -m wake_bench.leaderboard                 # read ./results, print + write LEADERBOARD.md
  python -m wake_bench.leaderboard --results-dir results --out LEADERBOARD.md
"""
import os
import csv
import json
import glob
import argparse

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
MEDALS = {1: "1st", 2: "2nd", 3: "3rd"}  # ascii; rendered as emoji in markdown


def load_results(results_dir):
    recs = []
    for p in sorted(glob.glob(os.path.join(results_dir, "*.json"))):
        try:
            with open(p, encoding="utf-8") as fh:
                d = json.load(fh)
            d.setdefault("tag", os.path.splitext(os.path.basename(p))[0])
            recs.append(d)
        except (json.JSONDecodeError, OSError) as e:
            print(f"  [skip] {p}: {e}", flush=True)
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
        avg = (i + j) / 2 + 1  # positions i..j (0-based) -> average of ranks (i+1)..(j+1)
        for k in range(i, j + 1):
            ranks[present[k][0]] = avg
        i = j + 1
    for r in recs:  # missing metric -> worst rank (penalize incomplete runs)
        ranks.setdefault(r["tag"], n)
    return ranks


def compute(recs):
    """Attach per-metric ranks and the overall average rank to each record. Returns sorted list."""
    rank_by_metric = {key: rank_column(recs, key, d) for key, _, d in METRICS}
    for r in recs:
        per = [rank_by_metric[key][r["tag"]] for key, _, _ in METRICS]
        r["_ranks"] = {key: rank_by_metric[key][r["tag"]] for key, _, _ in METRICS}
        r["_overall"] = sum(per) / len(per)
    # sort by overall (asc), tie-break by recall@budget (desc)
    recs.sort(key=lambda r: (r["_overall"], -(r.get("recall_at_budget") or 0)))
    return recs


def _fmt(v):
    return "  -  " if not isinstance(v, (int, float)) else f"{v:.3f}"


def print_overall(recs):
    print("\n==== LEADERBOARD - overall (avg rank across all metrics; lower = better) ====", flush=True)
    head = f"{'#':>2} {'system':<20}{'avg':>6}  " + "".join(f"{lbl:>13}" for _, lbl, _ in METRICS)
    print(head, flush=True)
    for i, r in enumerate(recs, 1):
        medal = MEDALS.get(i, "")
        cells = "".join(f"{_fmt(r.get(key))}({r['_ranks'][key]:.1f}){'':>1}" for key, _, _ in METRICS)
        print(f"{i:>2} {(medal + ' ' + r['tag'])[:20]:<20}{r['_overall']:>6.2f}  {cells}", flush=True)
    print("  (each cell = value(rank);  avg = mean of the ranks;  ties break by rec@FP)", flush=True)


def print_fphour(recs):
    print("\n==== FP/hour view (fewer self-wakes at fixed recall; lower = better) ====", flush=True)
    ordered = sorted(recs, key=lambda r: (r.get("fphr_at_recall") if isinstance(r.get("fphr_at_recall"), (int, float)) else float("inf")))
    print(f"{'#':>2} {'system':<22}{'FP/h@recall':>12}{'rec@FP':>9}{'tgtRecall':>11}", flush=True)
    for i, r in enumerate(ordered, 1):
        print(f"{i:>2} {r['tag'][:22]:<22}{_fmt(r.get('fphr_at_recall')):>12}"
              f"{_fmt(r.get('recall_at_budget')):>9}{str(r.get('target_recall','-')):>11}", flush=True)


def to_markdown(recs):
    emoji = {1: "🥇", 2: "🥈", 3: "🥉"}
    lines = ["# Arena leaderboard - akylai wake word", "",
             "Rank = **average of per-metric ranks** across all metrics (lower = better). "
             "Each cell shows `value (rank)`. Ties break by recall@≤budget FP/hour.", "",
             "## Overall", ""]
    hdr = ["#", "system", "avg rank"] + [lbl for _, lbl, _ in METRICS]
    lines.append("| " + " | ".join(hdr) + " |")
    lines.append("|" + "|".join(["---"] * len(hdr)) + "|")
    for i, r in enumerate(recs, 1):
        tag = f"{emoji.get(i,'')} {r['tag']}".strip()
        cells = [f"{_fmt(r.get(key))} ({r['_ranks'][key]:.1f})" for key, _, _ in METRICS]
        lines.append("| " + " | ".join([str(i), tag, f"{r['_overall']:.2f}"] + cells) + " |")
    lines += ["", "## FP/hour view (field priority: fewer self-wakes at fixed recall)", "",
              "| # | system | FP/h @ recall | recall @ ≤budget FP/h | target recall |",
              "|---|---|---|---|---|"]
    for i, r in enumerate(sorted(recs, key=lambda r: (r.get("fphr_at_recall") if isinstance(r.get("fphr_at_recall"), (int, float)) else float("inf"))), 1):
        lines.append(f"| {i} | {r['tag']} | {_fmt(r.get('fphr_at_recall'))} | "
                     f"{_fmt(r.get('recall_at_budget'))} | {r.get('target_recall','-')} |")
    lines += ["", "### Metrics", "",
              "- **rec@FP** recall at ≤budget FP/hour · **FP/h@R** FP/hour at fixed recall · "
              "**EER** equal error rate · **ROC**/**AUPRC** ranking quality · **F1** max balanced F1 · "
              "**FAR** false-accept on confusables · **wcRec** worst-condition recall.",
              "- DET curve and per-word FAR are in each `results/<tag>.json` (detail, not ranked).", ""]
    return "\n".join(lines)


def main():
    ap = argparse.ArgumentParser(description="rank detectors from results/*.json")
    ap.add_argument("--results-dir", default="results")
    ap.add_argument("--out", default="LEADERBOARD.md", help="markdown output ('' to skip)")
    ap.add_argument("--csv", default="", help="optional CSV dump of the overall table")
    args = ap.parse_args()

    recs = load_results(args.results_dir)
    if not recs:
        raise SystemExit(f"no results/*.json in {args.results_dir} - run wake_bench.bench first")
    recs = compute(recs)
    print(f"ranked {len(recs)} detector(s) from {args.results_dir}", flush=True)
    print_overall(recs)
    print_fphour(recs)

    if args.out:
        with open(args.out, "w", encoding="utf-8") as fh:
            fh.write(to_markdown(recs))
        print(f"\nwrote {args.out}", flush=True)
    if args.csv:
        with open(args.csv, "w", newline="", encoding="utf-8") as fh:
            w = csv.writer(fh)
            w.writerow(["rank", "system", "avg_rank"] + [k for k, _, _ in METRICS])
            for i, r in enumerate(recs, 1):
                w.writerow([i, r["tag"], f"{r['_overall']:.3f}"] + [r.get(k) for k, _, _ in METRICS])
        print(f"wrote {args.csv}", flush=True)


if __name__ == "__main__":
    main()
