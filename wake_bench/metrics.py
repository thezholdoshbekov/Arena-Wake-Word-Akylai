"""Pure-numpy wake-word metrics on per-clip scores (no sklearn, instant to recompute).

Two score populations feed these: POSITIVES (per-clip max score on "akylai" clips) and NEGATIVES
(per-clip max score on confusable hard-negative words). A higher score = more wake-word-like.

  FRR(tau) = P(pos <= tau)    a true "akylai" missed  (false reject)
  FAR(tau) = P(neg >  tau)    a confusable word fired  (false accept)

Threshold-free summaries (EER, ROC-AUC, AUPRC) compare the two populations across ALL thresholds, so
they don't depend on where tau is set. FP/hour is NOT here — it lives on the continuous negative
stream (podcast) in bench.py, a different kind of measurement (events per hour, not a per-clip rate).
"""
import numpy as np


def recall_at(pos, tau):
    """Recall (true-accept rate) at a threshold: fraction of positive clips that fire."""
    pos = np.asarray(pos, float)
    return float(np.mean(pos > tau)) if len(pos) else float("nan")


def far_at(neg, tau):
    """False-accept rate at a threshold: fraction of confusable clips that fire."""
    neg = np.asarray(neg, float)
    return float(np.mean(neg > tau)) if len(neg) else float("nan")


def _sweep(pos, neg):
    """Over every distinct score return (thr, far, frr). far=P(neg>thr) decreasing, frr=P(pos<=thr)
    increasing. A sentinel below the minimum gives the (far=1, frr=0) end of the curve."""
    pos = np.sort(np.asarray(pos, float))
    neg = np.sort(np.asarray(neg, float))
    thr = np.unique(np.concatenate([pos, neg]))
    thr = np.concatenate([[thr[0] - 1e-6], thr])
    frr = np.searchsorted(pos, thr, side="right") / len(pos)
    far = (len(neg) - np.searchsorted(neg, thr, side="right")) / len(neg)
    return thr, far, frr


def eer(pos, neg):
    """Equal Error Rate and the threshold at it: where FRR == FAR. Linearly interpolated at the
    crossing (exact equality rarely lands on a discrete score). Returns (eer, tau). Lower is better."""
    pos, neg = np.asarray(pos, float), np.asarray(neg, float)
    if not len(pos) or not len(neg):
        return float("nan"), float("nan")
    thr, far, frr = _sweep(pos, neg)
    diff = frr - far
    sign = np.sign(diff)
    sign[sign == 0] = 1
    cross = np.where(np.diff(sign) != 0)[0]
    if len(cross):
        k = cross[0]
        d0, d1 = diff[k], diff[k + 1]
        a = d0 / (d0 - d1) if (d0 - d1) != 0 else 0.0
        return float(far[k] + a * (far[k + 1] - far[k])), float(thr[k] + a * (thr[k + 1] - thr[k]))
    k = int(np.argmin(np.abs(diff)))
    return float((far[k] + frr[k]) / 2), float(thr[k])


def roc_auc(pos, neg):
    """Area under the ROC curve = P(score(random pos) > score(random neg)). Rank-based (ties averaged).
    1.0 = perfect separation, 0.5 = chance. Higher is better."""
    pos, neg = np.asarray(pos, float), np.asarray(neg, float)
    if not len(pos) or not len(neg):
        return float("nan")
    from scipy.stats import rankdata
    r = rankdata(np.concatenate([pos, neg]))
    rp = r[:len(pos)].sum()
    return float((rp - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg)))


def auprc(pos, neg):
    """Average precision (area under precision-recall). Honest under class imbalance where ROC-AUC
    looks optimistic. Baseline = positive prevalence, not 0.5. Higher is better."""
    pos, neg = np.asarray(pos, float), np.asarray(neg, float)
    if not len(pos) or not len(neg):
        return float("nan")
    scores = np.concatenate([pos, neg])
    labels = np.concatenate([np.ones(len(pos)), np.zeros(len(neg))])
    order = np.argsort(-scores, kind="mergesort")  # stable: ties don't bias precision
    labels = labels[order]
    tp = np.cumsum(labels)
    fp = np.cumsum(1 - labels)
    recall = tp / tp[-1]
    precision = tp / (tp + fp)
    rprev = np.concatenate([[0.0], recall[:-1]])
    return float(np.sum((recall - rprev) * precision))


def det_points(pos, neg, far_targets=(0.01, 0.02, 0.05)):
    """A compact DET-curve summary: FRR at each target FAR (the lowest-threshold point meeting it)."""
    pos, neg = np.asarray(pos, float), np.asarray(neg, float)
    if not len(pos) or not len(neg):
        return {t: float("nan") for t in far_targets}
    thr, far, frr = _sweep(pos, neg)
    out = {}
    for ft in far_targets:
        ok = np.where(far <= ft)[0]
        out[ft] = float(frr[ok[0]]) if len(ok) else float("nan")
    return out


def tau_for_recall(pos, target_recall):
    """Highest threshold that still keeps recall >= target (so FP is minimized at that recall). Used
    for the 'FP/hour @ fixed recall' operating point. nan if even tau=0 can't reach the target."""
    pos = np.sort(np.asarray(pos, float))
    if not len(pos):
        return float("nan")
    n = len(pos)
    # recall(tau) = fraction(pos > tau); as tau rises recall falls. Find the largest tau with
    # recall >= target. At thr = pos[k], recall = (n-1-k)/n ... use a scan over candidate thresholds.
    cand = np.concatenate([[pos[0] - 1e-6], pos])
    rec = (n - np.searchsorted(pos, cand, side="right")) / n
    ok = np.where(rec >= target_recall)[0]
    return float(cand[ok[-1]]) if len(ok) else float("nan")
