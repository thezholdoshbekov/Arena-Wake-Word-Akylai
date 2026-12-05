"""Freeze a reproducible, pre-augmented eval set for the Arena.

Takes CLEAN clips you provide (positives + confusable hard-negatives) and renders them under every
real-world condition ONCE, writing 16 kHz mono WAVs to disk. The result is the shared arena set:
submitters download it and score the exact same audio, so a detector's place depends ONLY on the
detector, not on whose MUSAN/edge-tts/RIR happened to be installed.

  in :  --pos  <dir of clean akylai clips>
        --hard-neg <dir with per-word subdirs: <word>/*.wav>
        --noise-dir data/noise   --rir-dir data/rir   (real corpora for augmentation)
  out:  <out>/pos/<cond>/<name>.wav
        <out>/hard_neg/<cond>/<word>/<name>.wav
        <out>/manifest.json   (provenance: conditions, counts, seed scheme, corpus signature)

Determinism: augmentation draws (SNR, gain, which noise file/offset, which room) come from a
RandomState seeded ONLY by the condition name (same scheme as wake_bench.bench), so re-running on the
same corpora reproduces byte-for-byte. 'clean' is copied through unchanged.

  python scripts/freeze_evalset.py --pos data/pos --hard-neg data/hard_neg \
      --noise-dir data/noise --rir-dir data/rir --out evalset
"""
import os
import sys
import json
import argparse
import hashlib
import numpy as np
import soundfile as sf

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from wake_bench.audio import read_16k, list_audio, TARGET_SR
from wake_bench.augment import NoisePool, RIRPool, apply_condition, PRESETS, DEFAULT_CONDITIONS


def seed(cond, off):
    """Same per-condition seed scheme as wake_bench.bench (order-independent, reproducible)."""
    return (int(hashlib.sha1(cond.encode()).hexdigest()[:8], 16) + off) % (2 ** 31)


def _write(path, w):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    sf.write(path, np.clip(w, -1.0, 1.0).astype(np.float32), TARGET_SR, subtype="PCM_16")


def _render_stream(files_or_groups, out_root, conditions, pools, off, grouped):
    """Render one stream (positives: list of files; hard-neg: {word: [files]}) under each condition."""
    n = 0
    for cond in conditions:
        rng = np.random.RandomState(seed(cond, off))  # one stream per condition -> fixed draw order
        items = files_or_groups.items() if grouped else [("", files_or_groups)]
        for word, files in items:
            for f in sorted(files):
                w, sr = read_16k(f)
                if cond != "clean":
                    w = apply_condition(w, sr, cond, pools[0], pools[1], rng)
                name = os.path.splitext(os.path.basename(f))[0] + ".wav"
                sub = os.path.join(out_root, cond, word, name) if grouped else os.path.join(out_root, cond, name)
                _write(sub, w)
                n += 1
    return n


def main():
    ap = argparse.ArgumentParser(description="freeze a pre-augmented arena eval set")
    ap.add_argument("--pos", help="dir of clean positive 'akylai' clips")
    ap.add_argument("--hard-neg", help="dir of clean confusable clips, per-word subdirs")
    ap.add_argument("--out", default="evalset", help="output eval-set dir")
    ap.add_argument("--noise-dir", default="data/noise")
    ap.add_argument("--rir-dir", default="data/rir")
    ap.add_argument("--conditions", default="", help=f"comma list; default all: {','.join(DEFAULT_CONDITIONS)}")
    args = ap.parse_args()

    if not args.pos and not args.hard_neg:
        raise SystemExit("give --pos and/or --hard-neg")
    conditions = ([c.strip() for c in args.conditions.split(",") if c.strip()]
                  if args.conditions else DEFAULT_CONDITIONS)
    bad = [c for c in conditions if c not in PRESETS]
    if bad:
        raise SystemExit(f"unknown condition(s) {bad}; choices: {list(PRESETS)}")

    pools = (NoisePool(args.noise_dir), RIRPool(args.rir_dir))
    noise_ok, rir_ok = pools[0].available(), pools[1].available()
    print(f"conditions={conditions}", flush=True)
    print(f"  noise corpus: {'yes' if noise_ok else 'MISSING -> synthetic'} ({args.noise_dir})  "
          f"RIR: {'yes' if rir_ok else 'MISSING -> synthetic'} ({args.rir_dir})", flush=True)
    if not (noise_ok and rir_ok):
        print("  [warn] a real corpus is missing -> the frozen set would use synthetic fallback and "
              "would NOT be a faithful real-world set. Install MUSAN/DEMAND + OpenSLR RIR first.", flush=True)

    manifest = dict(conditions=conditions, target_sr=TARGET_SR, seed_scheme="sha1(cond)+off",
                    noise_corpus=noise_ok, rir_corpus=rir_ok)

    if args.pos:
        pos_files = list_audio(args.pos)
        print(f"positives: {len(pos_files)} clean clips -> {len(pos_files)*len(conditions)} rendered", flush=True)
        manifest["n_pos_clean"] = len(pos_files)
        manifest["n_pos_rendered"] = _render_stream(pos_files, os.path.join(args.out, "pos"),
                                                     conditions, pools, off=0, grouped=False)
    if args.hard_neg:
        groups = {}
        for f in list_audio(args.hard_neg):
            rel = os.path.relpath(f, args.hard_neg).replace("\\", "/")
            word = rel.split("/")[0] if "/" in rel else "_root"
            groups.setdefault(word, []).append(f)
        nclean = sum(len(v) for v in groups.values())
        print(f"hard-negs: {nclean} clean clips across {len(groups)} words -> "
              f"{nclean*len(conditions)} rendered", flush=True)
        manifest["n_hardneg_clean"] = nclean
        manifest["hardneg_words"] = sorted(groups)
        manifest["n_hardneg_rendered"] = _render_stream(groups, os.path.join(args.out, "hard_neg"),
                                                         conditions, pools, off=2, grouped=True)

    os.makedirs(args.out, exist_ok=True)
    with open(os.path.join(args.out, "manifest.json"), "w", encoding="utf-8") as fh:
        json.dump(manifest, fh, indent=2, ensure_ascii=False)
    print(f"\nfrozen eval set -> {args.out}  (manifest.json written)", flush=True)
    print("upload this dir (e.g. HF dataset); submitters run: "
          "python -m wake_bench.bench --evalset <dir> --neg <podcast> --detector <theirs>", flush=True)


if __name__ == "__main__":
    main()
