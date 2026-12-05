"""Fast, offline self-test of the bench internals (no audio, no network).

Checks the pure-numpy metrics, the debounce counter, balanced F1, and the leaderboard ranking on
synthetic inputs with known answers. Run via `make test` or `python -m tests.test_pipeline`.
"""
import numpy as np

from wake_bench import metrics as m
from wake_bench import leaderboard as lb
from wake_bench.bench import count_events, f1_balanced


def _close(a, b, tol=1e-6):
    return abs(a - b) <= tol


def test_metrics_separated():
    rng = np.random.RandomState(0)
    pos = rng.normal(0.8, 0.1, 2000).clip(0, 1)
    neg = rng.normal(0.2, 0.1, 2000).clip(0, 1)
    eer, _ = m.eer(pos, neg)
    assert eer < 0.05, eer
    assert m.roc_auc(pos, neg) > 0.98
    assert m.auprc(pos, neg) > 0.98
    assert m.far_at(neg, 0.5) < 0.05
    assert m.recall_at(pos, 0.5) > 0.95


def test_metrics_chance():
    rng = np.random.RandomState(1)
    pos = rng.normal(0.5, 0.15, 2000).clip(0, 1)
    neg = rng.normal(0.5, 0.15, 2000).clip(0, 1)
    assert 0.4 < m.eer(pos, neg)[0] < 0.6
    assert 0.45 < m.roc_auc(pos, neg) < 0.55


def test_roc_auc_identity():
    # perfectly separable -> AUC exactly 1.0 ; fully reversed -> 0.0
    assert _close(m.roc_auc([1.0, 0.9], [0.1, 0.2]), 1.0)
    assert _close(m.roc_auc([0.1, 0.2], [0.9, 1.0]), 0.0)


def test_tau_for_recall():
    pos = np.linspace(0, 1, 101)  # recall(tau) = fraction > tau
    tau = m.tau_for_recall(pos, 0.9)
    assert m.recall_at(pos, tau) >= 0.9
    # a stricter target must not give a lower threshold
    assert m.tau_for_recall(pos, 0.5) >= tau


def test_count_events_debounce():
    # five windows above threshold within 1s -> ONE event with a 1s refractory
    scores = np.array([0.9, 0.9, 0.9, 0.9, 0.9])
    times = np.array([0.0, 0.2, 0.4, 0.6, 0.8])
    assert count_events(scores, times, 0.5, 1.0) == 1
    # spread 2s apart -> each is its own event
    times2 = np.array([0.0, 2.0, 4.0, 6.0, 8.0])
    assert count_events(scores, times2, 0.5, 1.0) == 5
    assert count_events(scores, times, 0.95, 1.0) == 0  # none above threshold


def test_f1_balanced():
    pos = np.array([0.9] * 10)
    neg = np.array([0.1] * 10)
    assert _close(f1_balanced(pos, neg, 0.5), 1.0)   # perfect split
    assert f1_balanced(pos, np.array([0.9] * 10), 0.5) < 1.0  # neg also fires -> precision drops


def test_leaderboard_ranking():
    recs = [
        dict(tag="good", recall_at_budget=0.91, fphr_at_recall=0.7, eer=0.05, roc_auc=0.98,
             auprc=0.95, maxf1=0.93, far_at_op=0.05, worst_cond_recall=0.74),
        dict(tag="mid", recall_at_budget=0.87, fphr_at_recall=0.9, eer=0.06, roc_auc=0.96,
             auprc=0.92, maxf1=0.90, far_at_op=0.08, worst_cond_recall=0.78),
        dict(tag="bad", recall_at_budget=0.0, fphr_at_recall=48.0, eer=0.50, roc_auc=0.50,
             auprc=0.49, maxf1=0.67, far_at_op=1.0, worst_cond_recall=0.0),
    ]
    ranked = lb.compute(recs)
    assert [r["tag"] for r in ranked] == ["good", "mid", "bad"]
    assert ranked[0]["_overall"] < ranked[1]["_overall"] < ranked[2]["_overall"]
    # missing metric -> worst rank for that column
    recs2 = [dict(tag="full", eer=0.1), dict(tag="partial")]  # partial lacks eer
    lb.compute(recs2)
    rk = {r["tag"]: r["_ranks"]["eer"] for r in recs2}
    assert rk["full"] < rk["partial"]


def main():
    tests = [v for k, v in sorted(globals().items()) if k.startswith("test_") and callable(v)]
    failed = 0
    for t in tests:
        try:
            t()
            print(f"  PASS {t.__name__}")
        except AssertionError as e:
            failed += 1
            print(f"  FAIL {t.__name__}: {e}")
    print(f"\n{len(tests) - failed}/{len(tests)} passed")
    raise SystemExit(1 if failed else 0)


if __name__ == "__main__":
    main()
