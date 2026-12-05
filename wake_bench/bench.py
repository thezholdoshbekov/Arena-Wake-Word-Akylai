"""Wake-word benchmark for the "akylai" trigger — model-agnostic, real-world noise-aware, fast.

This does NOT train or ship a wake-word model. It is the measuring stick: feed it a detector +
audio and it reports how often the detector FIRES when it should (recall on "akylai" clips) and how
often it fires when it SHOULDN'T (false positives per hour on a long negative stream, e.g. a
podcast). Both are re-measured under real-world conditions (TV/music, babble, street, room reverb,
telephone) built from REAL noise/RIR corpora — see augment.py.

Positives are collected separately — the bench runs with whatever you have:
negatives-only -> FP/hour ; positives-only -> recall.

Speed (so you never wait hours twice):
  - Per-window scores are cached to disk (--cache-dir). The heavy detector pass over hours of audio
    happens ONCE; later runs (new thresholds, FP-budget, robustness table) read the cache in ms and
    do not even load the model. --refresh recomputes, --no-cache disables.
  - --max-neg-min N runs on the first N minutes of negatives for fast iteration (full hours only
    for the final number). --vad-floor skips silent windows (no detector call).
  - Each condition re-scores the audio once (noise changes the waveform) -> pass a subset via
    --conditions if the encoder detector makes the full battery slow.

Metrics (per threshold / per condition):
    recall   = positives detected / total        (a clip counts if ANY window fires)
    FP       = negative trigger events (refractory-debounced)
    FP/hour  = FP / hours of negative audio
    prec     = TP / (TP + FP) ,  F1 = 2*prec*recall/(prec+recall)

Usage:
  python -m wake_bench.bench --neg data/neg/podcast.wav --detector energy
  python -m wake_bench.bench --pos data/pos --neg data/neg --detector encoder-cosine \
      --templates data/templates --noise --noise-dir data/noise --rir-dir data/rir --device cuda
"""
import os
import json
import time
import argparse
import numpy as np

from .audio import read_16k, list_audio, frame, TARGET_SR
from .detectors import load_detector
from .augment import NoisePool, RIRPool, apply_condition, PRESETS, DEFAULT_CONDITIONS
from . import scorecache
from . import metrics


def count_events(scores, times, thr, refractory_s):
    """Debounced trigger count: a window above `thr` fires only if `refractory_s` has passed since
    the last fire, so one keyword (spanning several windows) is one event, not many."""
    idx = np.where(scores > thr)[0]
    if len(idx) == 0:
        return 0
    events, last = 0, -1e18
    for i in idx:
        if times[i] - last >= refractory_s:
            events += 1
            last = times[i]
    return events


def _score(detector, w, sr, win, hop, batch, vad_floor=0.0):
    """Window a waveform and score every window (batched). Windows whose RMS is below `vad_floor`
    are skipped (score 0, no detector call) — cheap way to avoid the heavy encoder on silence.
    Returns (scores, window_start_times_s)."""
    W = frame(np.asarray(w, np.float32), win, hop)
    sc = np.zeros(len(W), np.float32)
    active = np.arange(len(W))
    if vad_floor > 0:
        rms = np.sqrt(np.mean(W.astype(np.float32) ** 2, axis=1) + 1e-12)
        active = np.where(rms >= vad_floor)[0]
    for b in range(0, len(active), batch):
        idx = active[b:b + batch]
        sc[idx] = detector(W[idx], sr)
    return sc, np.arange(len(W)) * (hop / sr)


def _read_neg(neg_files, max_neg_min):
    """Yield (waveform, sr) for negatives, capped to max_neg_min total (0 = all)."""
    cap = max_neg_min * 60.0
    got = 0.0
    for f in neg_files:
        w, sr = read_16k(f)
        if cap:
            if got >= cap:
                break
            room = int((cap - got) * sr)
            if len(w) > room:
                w = w[:room]
        got += len(w) / sr
        yield w, sr


def neg_scores_cond(detector, neg_files, cond, pools, win, hop, batch, rng, max_neg_min, vad_floor,
                    augment=True):
    """Detector scores over the (optionally augmented) negative stream. Returns (scores, times, hours).
    augment=False (frozen eval set) scores the files as-is — they are already augmented on disk."""
    np_, rp = pools
    scores, times, total_s, offs = [], [], 0.0, 0.0
    for w, sr in _read_neg(neg_files, max_neg_min):
        total_s += len(w) / sr
        if cond != "clean" and augment:
            w = apply_condition(w, sr, cond, np_, rp, rng)
        sc, starts = _score(detector, w, sr, win, hop, batch, vad_floor)
        scores.append(sc)
        times.append(starts + offs)
        offs += (starts[-1] if len(starts) else 0.0) + 3600.0  # gap => no cross-file debounce
    if not scores:
        return np.array([]), np.array([]), 0.0
    return np.concatenate(scores), np.concatenate(times), total_s / 3600.0


def pos_scores_cond(detector, pos_files, cond, pools, win, hop, batch, rng, vad_floor, augment=True):
    """Per-clip max window score under one condition. Returns array(n_clips).
    augment=False scores files as-is (frozen eval set)."""
    np_, rp = pools
    out = []
    for f in pos_files:
        w, sr = read_16k(f)
        if cond != "clean" and augment:
            w = apply_condition(w, sr, cond, np_, rp, rng)
        sc, _ = _score(detector, w, sr, win, hop, batch, vad_floor)
        out.append(float(sc.max()))
    return np.asarray(out, np.float32)


def hardneg_groups(hn_dir):
    """{word: [files]} grouped by the immediate subdir under hn_dir (data/hard_neg/<word>/*.wav).
    Files sitting directly in hn_dir fall under '_root'. Deterministic (sorted) for reproducibility."""
    groups = {}
    for f in list_audio(hn_dir):
        rel = os.path.relpath(f, hn_dir).replace("\\", "/")
        word = rel.split("/")[0] if "/" in rel else "_root"
        groups.setdefault(word, []).append(f)
    return {w: sorted(groups[w]) for w in sorted(groups)}


def hardneg_scores_cond(detector, groups, cond, pools, win, hop, batch, rng, vad_floor, augment=True):
    """Per-clip max score per confusable word under one condition. Returns dict{word: array(n_clips)}.
    Same per-clip-max logic as positives, so the two populations are directly comparable.
    augment=False scores files as-is (frozen eval set)."""
    np_, rp = pools
    out = {}
    for word in groups:  # groups already sorted -> rng draw order is fixed across detectors
        arr = []
        for f in groups[word]:
            w, sr = read_16k(f)
            if cond != "clean" and augment:
                w = apply_condition(w, sr, cond, np_, rp, rng)
            sc, _ = _score(detector, w, sr, win, hop, batch, vad_floor)
            arr.append(float(sc.max()))
        out[word] = np.asarray(arr, np.float32)
    return out


def _hn_pack(d):
    """Flatten {word: array} to cache-able arrays (concat scores + per-word counts + word names)."""
    words = list(d)
    counts = np.array([len(d[w]) for w in words], np.int64)
    scores = np.concatenate([d[w] for w in words]) if words else np.zeros(0, np.float32)
    return dict(hn_scores=scores.astype(np.float32), hn_counts=counts, hn_words=np.array(words, dtype=object))


def _hn_unpack(c):
    words, counts, scores = list(c["hn_words"]), c["hn_counts"], c["hn_scores"]
    out, i = {}, 0
    for w, n in zip(words, counts):
        out[str(w)] = scores[i:i + int(n)]
        i += int(n)
    return out


def f1_balanced(pos, neg, tau):
    """F1 at tau using confusable clips as negatives (balanced sets — unlike the podcast-stream F1)."""
    pos, neg = np.asarray(pos, float), np.asarray(neg, float)
    if not len(pos) or not len(neg):
        return float("nan")
    rec = float(np.mean(pos > tau))
    tp, fp = rec * len(pos), float(np.sum(neg > tau))
    prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    return (2 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0


def _j(x):
    """JSON-safe: NaN/inf -> None (so results files are valid JSON for any reader)."""
    try:
        xf = float(x)
        return None if (xf != xf or xf in (float("inf"), float("-inf"))) else xf
    except (TypeError, ValueError):
        return x


def metrics_at(pos_arr, neg, tau, refractory):
    """(recall, FP, FP/hr, precision, F1) at one threshold for one condition."""
    neg_sc, neg_t, neg_hr = neg
    has_pos = pos_arr is not None and len(pos_arr)
    rec = float(np.mean(pos_arr > tau)) if has_pos else float("nan")
    fp = count_events(neg_sc, neg_t, tau, refractory) if len(neg_sc) else 0
    fp_hr = fp / neg_hr if neg_hr else float("nan")
    tp = int(round(rec * len(pos_arr))) if has_pos else 0
    prec = tp / (tp + fp) if (tp + fp) else float("nan")
    f1 = (2 * prec * rec / (prec + rec)) if (has_pos and (prec + rec) > 0) else float("nan")
    return rec, fp, fp_hr, prec, f1


def main():
    ap = argparse.ArgumentParser(description="wake-word bench for 'akylai'")
    ap.add_argument("--pos", help="dir/file of 'akylai' clips (recall). Optional")
    ap.add_argument("--neg", help="long negative audio, e.g. a podcast (FP/hour). Optional")
    ap.add_argument("--hard-neg", help="dir of confusable words, grouped in per-word subdirs "
                    "(FAR/EER/DET/ROC/AUPRC + per-word FAR). Optional")
    ap.add_argument("--evalset", help="FROZEN pre-rendered eval set (arena mode): dir with "
                    "pos/<cond>/ and hard_neg/<cond>/<word>/ already-augmented wavs. No on-the-fly "
                    "augmentation — scores depend only on the detector, so places are comparable "
                    "across machines. Overrides --pos/--hard-neg/--noise/--conditions.")
    ap.add_argument("--detector", default="energy", help="energy | encoder-cosine | module:factory")
    ap.add_argument("--templates", help="dir of 'akylai' examples (required by encoder-cosine)")
    ap.add_argument("--device", default="cpu", help="cpu | cuda (for encoder-cosine)")
    ap.add_argument("--win", type=float, default=1.5, help="window length, seconds")
    ap.add_argument("--hop", type=float, default=0.25, help="window hop, seconds")
    ap.add_argument("--batch", type=int, default=64, help="detector batch size (windows)")
    ap.add_argument("--refractory", type=float, default=1.0, help="debounce between triggers, seconds")
    ap.add_argument("--noise", action="store_true", help="run the real-world condition battery")
    ap.add_argument("--conditions", default="", help=f"comma list; default clean, or all with --noise: {','.join(DEFAULT_CONDITIONS)}")
    ap.add_argument("--noise-dir", default="data/noise", help="real noise corpus (MUSAN/DEMAND); subdirs noise/music/speech")
    ap.add_argument("--rir-dir", default="data/rir", help="real room impulse responses (OpenSLR RIR)")
    ap.add_argument("--fp-budget", type=float, default=1.0, help="target FP/hour for the operating point")
    ap.add_argument("--taus", default="", help="comma-list of thresholds; default = 0.05..0.95")
    ap.add_argument("--cache-dir", default="cache", help="where per-window scores are cached")
    ap.add_argument("--no-cache", action="store_true", help="do not read or write the score cache")
    ap.add_argument("--refresh", action="store_true", help="recompute scores and overwrite the cache")
    ap.add_argument("--max-neg-min", type=float, default=0.0, help="cap negative audio to N minutes (quick iteration; 0=all)")
    ap.add_argument("--vad-floor", type=float, default=0.0, help="skip windows with RMS below this (no detector call -> score 0)")
    ap.add_argument("--target-recall", type=float, default=0.9, help="fixed recall for the 'FP/hour @ recall' operating point")
    ap.add_argument("--results-dir", default="results", help="write a <tag>.json metrics record here for the leaderboard")
    ap.add_argument("--tag", default="", help="name for this run in the leaderboard (default = detector)")
    ap.add_argument("--no-results", action="store_true", help="do not write the leaderboard json")
    args = ap.parse_args()

    if not args.pos and not args.neg and not args.evalset:
        raise SystemExit("give --pos and/or --neg (or --evalset for the frozen arena set)")
    win, hop = int(args.win * TARGET_SR), int(args.hop * TARGET_SR)
    taus = [float(x) for x in args.taus.split(",")] if args.taus else list(np.round(np.arange(0.05, 0.96, 0.05), 2))

    # Per-condition positive files and hard-neg groups.
    #  normal mode: one base set, augmented on the fly per condition (needs the noise/RIR pools).
    #  frozen mode: pre-rendered pos/<cond>/ + hard_neg/<cond>/<word>/ scored AS-IS (arena: scores
    #               depend only on the detector, so places compare across machines).
    frozen = bool(args.evalset)
    pools = (None, None) if frozen else (NoisePool(args.noise_dir), RIRPool(args.rir_dir))
    if frozen:
        pos_root, hn_root = os.path.join(args.evalset, "pos"), os.path.join(args.evalset, "hard_neg")
        def _subconds(root):
            return sorted(d for d in os.listdir(root) if os.path.isdir(os.path.join(root, d))) if os.path.isdir(root) else []
        conds_pos, conds_hn = _subconds(pos_root), _subconds(hn_root)
        conditions = conds_pos or conds_hn
        if not conditions:
            raise SystemExit(f"--evalset {args.evalset}: expected pos/<cond>/ and/or hard_neg/<cond>/<word>/ dirs")
        pos_files_of = {c: list_audio(os.path.join(pos_root, c)) for c in conds_pos}
        hn_grp_of = {c: hardneg_groups(os.path.join(hn_root, c)) for c in conds_hn}
        augment_flag = False
        print(f"detector={args.detector}  FROZEN eval set={args.evalset} (no on-the-fly augmentation)", flush=True)
        print(f"conditions={conditions}", flush=True)
    else:
        if args.conditions:
            conditions = [c.strip() for c in args.conditions.split(",") if c.strip()]
            bad = [c for c in conditions if c not in PRESETS]
            if bad:
                raise SystemExit(f"unknown condition(s) {bad}; choices: {list(PRESETS)}")
        else:
            conditions = DEFAULT_CONDITIONS if args.noise else ["clean"]
        pf = list_audio(args.pos) if args.pos else []
        hg = hardneg_groups(args.hard_neg) if args.hard_neg else {}
        pos_files_of = {c: pf for c in conditions}
        hn_grp_of = {c: hg for c in conditions}
        augment_flag = True
        print(f"detector={args.detector}  win={args.win}s hop={args.hop}s refractory={args.refractory}s", flush=True)
        if conditions != ["clean"]:
            np_, rp = pools
            print(f"conditions={conditions}", flush=True)
            print(f"  noise corpus: {'yes' if np_.available() else 'MISSING -> synthetic'} ({args.noise_dir})  "
                  f"RIR: {'yes' if rp.available() else 'MISSING -> synthetic'} ({args.rir_dir})", flush=True)

    neg_files = list_audio(args.neg) if args.neg else []
    have_pos = any(pos_files_of.get(c) for c in conditions)
    have_hn = any(hn_grp_of.get(c) for c in conditions)
    have_neg = bool(neg_files)
    c0 = conditions[0]
    n_pos_ref = len(pos_files_of.get(c0, [])) if have_pos else 0
    n_hn_ref = sum(len(v) for v in hn_grp_of.get(c0, {}).values()) if have_hn else 0
    if have_neg:
        print(f"negatives: {len(neg_files)} file(s)" + (f", capped to {args.max_neg_min:g} min" if args.max_neg_min else ""), flush=True)
    if have_pos:
        print(f"positives: {n_pos_ref} clip(s)/condition", flush=True)
    if have_hn:
        print(f"hard-negs: {n_hn_ref} clip(s)/condition across {len(hn_grp_of.get(c0, {}))} word(s)", flush=True)

    # ---- score every condition ONCE; cache the per-window scores to disk ----
    # The detector forward over hours of audio is the only slow step and depends only on
    # (detector, files, win/hop, condition, vad). Cache it -> reruns (new thresholds / FP-budget /
    # robustness table) are instant, and if every entry is cached we never even load the model.
    det_sig = dict(detector=args.detector, win=args.win, hop=args.hop, vad=args.vad_floor,
                   templates=scorecache.file_sig(list_audio(args.templates)) if args.templates else None)
    neg_sig = scorecache.file_sig(neg_files)
    use_cache = not args.no_cache

    def seed(cond, off):  # reproducible, order-independent augmentation draw per condition
        import hashlib as _h
        return (int(_h.sha1(cond.encode()).hexdigest()[:8], 16) + off) % (2 ** 31)

    _det = [None]
    def det():
        if _det[0] is None:
            _det[0] = load_detector(args.detector, templates=args.templates, device=args.device)
        return _det[0]

    t0 = time.time()
    POS, NEG, HN = {}, {}, {}
    hits = miss = 0

    # The podcast (negative stream) is NEVER augmented — FP/hour is measured on the real, un-touched
    # stream (per plan). So score it ONCE and reuse for every condition's FP/hour; across the
    # robustness table only recall changes, not the podcast.
    neg_once = (np.array([]), np.array([]), 0.0)
    if have_neg:
        k = scorecache.key(kind="neg", det=det_sig, files=neg_sig, mnm=args.max_neg_min)
        c = scorecache.load(args.cache_dir, k) if (use_cache and not args.refresh) else None
        if c is not None:
            neg_once = (c["scores"], c["times"], float(c["hours"])); hits += 1
        else:
            neg_once = neg_scores_cond(det(), neg_files, "clean", pools, win, hop, args.batch,
                                       None, args.max_neg_min, args.vad_floor, augment=False)
            if use_cache: scorecache.save(args.cache_dir, k, scores=neg_once[0], times=neg_once[1], hours=neg_once[2])
            miss += 1

    for cond in conditions:
        NEG[cond] = neg_once
        if have_hn and hn_grp_of.get(cond):
            grp = hn_grp_of[cond]
            sig = scorecache.file_sig([f for fs in grp.values() for f in fs])
            k = scorecache.key(kind="hn", det=det_sig, files=sig, cond=cond, frozen=frozen)
            c = scorecache.load(args.cache_dir, k) if (use_cache and not args.refresh) else None
            if c is not None:
                HN[cond] = _hn_unpack(c); hits += 1
            else:
                HN[cond] = hardneg_scores_cond(det(), grp, cond, pools, win, hop, args.batch,
                                               np.random.RandomState(seed(cond, 2)), args.vad_floor, augment_flag)
                if use_cache: scorecache.save(args.cache_dir, k, **_hn_pack(HN[cond]))
                miss += 1
        if have_pos and pos_files_of.get(cond):
            pf = pos_files_of[cond]
            k = scorecache.key(kind="pos", det=det_sig, files=scorecache.file_sig(pf), cond=cond, frozen=frozen)
            c = scorecache.load(args.cache_dir, k) if (use_cache and not args.refresh) else None
            if c is not None:
                POS[cond] = c["pos"]; hits += 1
            else:
                POS[cond] = pos_scores_cond(det(), pf, cond, pools, win, hop, args.batch,
                                            np.random.RandomState(seed(cond, 0)), args.vad_floor, augment_flag)
                if use_cache: scorecache.save(args.cache_dir, k, pos=POS[cond])
                miss += 1
    neg_hr = neg_once[2]
    if have_neg:
        print(f"  {neg_hr:.2f} h of negative audio", flush=True)
    cache_note = "no-cache" if args.no_cache else f"cache {hits} hit / {miss} computed ({args.cache_dir})"
    print(f"\n(scoring took {time.time()-t0:.1f}s; {cache_note}; model {'loaded' if _det[0] else 'not loaded'})\n", flush=True)

    ref = "clean" if "clean" in conditions else conditions[0]

    # ---- threshold sweep on the reference condition (choose tau) ----
    print(f"==== threshold sweep ({ref}) ====", flush=True)
    print(f"{'tau':>5}{'recall':>8}{'FP':>6}{'FP/hr':>8}{'prec':>7}{'F1':>7}", flush=True)
    rows = []
    for tau in taus:
        rec, fp, fp_hr, prec, f1 = metrics_at(POS.get(ref), NEG[ref], tau, args.refractory)
        rows.append(dict(tau=tau, rec=rec, fp=fp, fp_hr=fp_hr, prec=prec, f1=f1))
        rs = f"{rec:>8.3f}" if have_pos else f"{'-':>8}"
        fs = f"{fp:>6d}{fp_hr:>8.2f}" if have_neg else f"{'-':>6}{'-':>8}"
        ps = f"{prec:>7.3f}{f1:>7.3f}" if have_pos else f"{'-':>7}{'-':>7}"
        print(f"{tau:>5.2f}{rs}{fs}{ps}", flush=True)

    # pick the operating tau: best F1 if we have both; else recall@budget; else lowest tau
    if have_pos and have_neg:
        op = max(rows, key=lambda r: (r["f1"] if r["f1"] == r["f1"] else -1))
        op_why = "max-F1"
    elif have_pos:
        op, op_why = rows[0], "recall-only"
    else:
        ok = [r for r in rows if not (r["fp_hr"] != r["fp_hr"]) and r["fp_hr"] <= args.fp_budget]
        op = (min(ok, key=lambda r: r["tau"]) if ok else rows[-1])
        op_why = f"<= {args.fp_budget:g} FP/hr" if have_neg else "lowest"
    tau_op = op["tau"]

    # ---- robustness across conditions at the operating tau ----
    if len(conditions) > 1:
        print(f"\n==== robustness @ tau={tau_op:.2f} ({op_why}) ====", flush=True)
        print(f"{'condition':>10}{'recall':>8}{'FP':>6}{'FP/hr':>8}{'prec':>7}{'F1':>7}", flush=True)
        for cond in conditions:
            rec, fp, fp_hr, prec, f1 = metrics_at(POS.get(cond), NEG[cond], tau_op, args.refractory)
            rs = f"{rec:>8.3f}" if have_pos else f"{'-':>8}"
            fs = f"{fp:>6d}{fp_hr:>8.2f}" if have_neg else f"{'-':>6}{'-':>8}"
            ps = f"{prec:>7.3f}{f1:>7.3f}" if have_pos else f"{'-':>7}{'-':>7}"
            print(f"{cond:>10}{rs}{fs}{ps}", flush=True)

    # ---- operating points: the two dual headline numbers ----
    # recall @ <= budget FP/hour : fix false wakes (threshold from the podcast), compare recall.
    # FP/hour @ >= target recall  : fix recall (threshold from positives), compare false wakes.
    # tau_star (the recall@budget threshold) is THE operating point FAR / worst-condition use.
    print("\n==== operating points ====", flush=True)
    tau_star, recall_at_budget = None, float("nan")
    fphr_at_recall, tau_r = float("nan"), float("nan")
    if have_pos and have_neg:
        ok = [r for r in rows if r["fp_hr"] == r["fp_hr"] and r["fp_hr"] <= args.fp_budget]
        if ok:
            best = max(ok, key=lambda r: r["rec"])
            tau_star, recall_at_budget = best["tau"], best["rec"]
            print(f"  recall @ <= {args.fp_budget:g} FP/hr : recall={recall_at_budget:.3f} "
                  f"at tau={tau_star:.2f} (FP/hr={best['fp_hr']:.2f})  [{ref}]", flush=True)
        else:
            print(f"  recall @ <= {args.fp_budget:g} FP/hr : UNREACHABLE (detector can't get that "
                  f"quiet) -> recall scored 0  [{ref}]", flush=True)
            recall_at_budget = 0.0
        tau_r = metrics.tau_for_recall(POS[ref], args.target_recall)
        if tau_r == tau_r:
            fp_r = count_events(NEG[ref][0], NEG[ref][1], tau_r, args.refractory)
            fphr_at_recall = fp_r / neg_hr if neg_hr else float("nan")
            print(f"  FP/hr @ recall >= {args.target_recall:g} : FP/hr={fphr_at_recall:.2f} "
                  f"at tau={tau_r:.2f}  [{ref}]   <- FP/hour priority view", flush=True)
        else:
            print(f"  FP/hr @ recall >= {args.target_recall:g} : recall never reaches target", flush=True)
        print(f"  max-F1 (stream)         : F1={op['f1']:.3f} at tau={op['tau']:.2f} "
              f"(recall={op['rec']:.3f}, FP/hr={op['fp_hr']:.2f})  [{ref}]", flush=True)
    elif have_pos:
        print("  (recall only - add --neg for FP/hour)", flush=True)
    elif have_neg:
        print("  (FP/hour only - add --pos for recall)", flush=True)

    # operating threshold used for FAR / worst-condition: tau_star if we have it, else the sweep op
    tau_use = tau_star if tau_star is not None else tau_op

    # ---- confusable (hard-neg) metrics: FAR / EER / DET / ROC-AUC / AUPRC + per-word FAR ----
    hn_metrics, per_word_far, det = {}, {}, {}
    if have_hn and have_pos:
        pos_ref = POS[ref]
        hn_ref = np.concatenate([HN[ref][w] for w in HN[ref]]) if HN.get(ref) else np.zeros(0, np.float32)
        eer_v, eer_tau = metrics.eer(pos_ref, hn_ref)
        auc, ap = metrics.roc_auc(pos_ref, hn_ref), metrics.auprc(pos_ref, hn_ref)
        maxf1 = max((f1_balanced(pos_ref, hn_ref, t) for t in taus), default=float("nan"))
        far_star = metrics.far_at(hn_ref, tau_use)
        det = metrics.det_points(pos_ref, hn_ref)
        hn_metrics = dict(eer=eer_v, roc_auc=auc, auprc=ap, maxf1=maxf1, far_at_op=far_star)
        print(f"\n==== confusable (hard-neg) @ tau={tau_use:.2f} ====", flush=True)
        print(f"  EER={eer_v:.3f} (tau={eer_tau:.2f})   ROC-AUC={auc:.3f}   AUPRC={ap:.3f}   "
              f"max-F1={maxf1:.3f}", flush=True)
        print(f"  FAR @ op = {far_star:.3f}   |   DET: " +
              "  ".join(f"FRR@FAR{int(k*100)}%={v:.3f}" for k, v in det.items()), flush=True)
        print("  per-word FAR @ op:", flush=True)
        for word in HN[ref]:
            fw = metrics.far_at(HN[ref][word], tau_use)
            per_word_far[word] = fw
            print(f"    {word:>12}  {fw:.3f}  (n={len(HN[ref][word])})", flush=True)
    elif have_hn:
        print("\n  (hard-neg given but no --pos - EER/ROC/AUPRC need positives)", flush=True)

    # worst-condition recall at the operating threshold (robustness floor for the leaderboard)
    worst_cond_recall, per_condition = float("nan"), {}
    if have_pos:
        recs = {}
        for cond in conditions:
            r, _, fh, _, _ = metrics_at(POS.get(cond), NEG[cond], tau_use, args.refractory)
            recs[cond] = r
            per_condition[cond] = dict(recall=_j(r), fp_hr=_j(fh))
        worst_cond_recall = min(recs.values()) if recs else float("nan")

    # ---- write the leaderboard record ----
    if not args.no_results and (have_pos or have_neg):
        tag = args.tag or args.detector.replace(":", "_").replace("/", "_").replace("\\", "_")
        rec_json = dict(
            tag=tag, detector=args.detector, created=time.strftime("%Y-%m-%d %H:%M:%S"),
            win=args.win, hop=args.hop, refractory=args.refractory,
            fp_budget=args.fp_budget, target_recall=args.target_recall,
            conditions=conditions, neg_hours=_j(neg_hr),
            n_pos=n_pos_ref, n_hardneg=n_hn_ref, frozen=frozen,
            # --- decathlon metrics (the leaderboard ranks on these) ---
            recall_at_budget=_j(recall_at_budget), tau_star=_j(tau_star),
            fphr_at_recall=_j(fphr_at_recall),
            eer=_j(hn_metrics.get("eer")), roc_auc=_j(hn_metrics.get("roc_auc")),
            auprc=_j(hn_metrics.get("auprc")), maxf1=_j(hn_metrics.get("maxf1")),
            far_at_op=_j(hn_metrics.get("far_at_op")), worst_cond_recall=_j(worst_cond_recall),
            # --- detail (not ranked) ---
            per_word_far={w: _j(v) for w, v in per_word_far.items()},
            det={f"frr_at_far_{int(k*100)}": _j(v) for k, v in det.items()},
            per_condition=per_condition,
        )
        os.makedirs(args.results_dir, exist_ok=True)
        out = os.path.join(args.results_dir, f"{tag}.json")
        with open(out, "w", encoding="utf-8") as fh:
            json.dump(rec_json, fh, indent=2, ensure_ascii=False)
        print(f"\nwrote {out}  (run `python -m wake_bench.leaderboard` to rank)", flush=True)


if __name__ == "__main__":
    main()
