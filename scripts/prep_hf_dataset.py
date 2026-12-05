"""Download the HF benchmark dataset and lay it out the way the bench expects.

  positives/*.wav                 -> <pos-out>/<file>.wav                (clean recall set)
  negatives/*.wav + metadata.csv  -> <hardneg-out>/<word>/<file>.wav     (grouped per confusable word)

The HF set stores negatives flat with UUID names; `negatives/metadata.csv` maps each file to its
`word`, so we regroup into per-word subdirs -> the bench can report per-word FAR. Audio is left as-is
(24 kHz etc.); read_16k resamples at scoring/freeze time.

  pip install huggingface_hub
  python scripts/prep_hf_dataset.py            # -> data/pos, data/hard_neg
"""
import os
import csv
import shutil
import argparse


def _words_layout(src_dir, out_dir, grouped):
    """Copy wavs from src_dir into out_dir. If grouped, read metadata.csv and nest under <word>/."""
    meta = os.path.join(src_dir, "metadata.csv")
    rows = list(csv.DictReader(open(meta, encoding="utf-8"))) if os.path.exists(meta) else []
    by_file = {r["file_name"]: r for r in rows}
    n, words = 0, set()
    for f in sorted(os.listdir(src_dir)):
        if not f.endswith(".wav"):
            continue
        if grouped:
            word = (by_file.get(f, {}).get("word") or "_unknown").strip()
            word = "".join(c for c in word if c not in '\\/:*?"<>|').strip() or "_unknown"
            words.add(word)
            dst = os.path.join(out_dir, word, f)
        else:
            dst = os.path.join(out_dir, f)
        os.makedirs(os.path.dirname(dst), exist_ok=True)
        shutil.copyfile(os.path.join(src_dir, f), dst)
        n += 1
    return n, len(words)


def main():
    ap = argparse.ArgumentParser(description="download + lay out the HF akylai benchmark")
    ap.add_argument("--repo", default="kyrgyz-ai/ww-akylai-benchmark")
    ap.add_argument("--staging", default="data/_hf", help="where to snapshot the raw dataset")
    ap.add_argument("--pos-out", default="data/pos")
    ap.add_argument("--hardneg-out", default="data/hard_neg")
    args = ap.parse_args()

    from huggingface_hub import snapshot_download
    print(f"downloading {args.repo} -> {args.staging} ...", flush=True)
    root = snapshot_download(args.repo, repo_type="dataset", local_dir=args.staging)

    pos_src, neg_src = os.path.join(root, "positives"), os.path.join(root, "negatives")
    if os.path.isdir(pos_src):
        n, _ = _words_layout(pos_src, args.pos_out, grouped=False)
        print(f"positives: {n} clips -> {args.pos_out}", flush=True)
    if os.path.isdir(neg_src):
        n, w = _words_layout(neg_src, args.hardneg_out, grouped=True)
        print(f"hard-negs: {n} clips across {w} words -> {args.hardneg_out}", flush=True)
    print("done. next: install noise/RIR corpora, then `python scripts/freeze_evalset.py "
          "--pos data/pos --hard-neg data/hard_neg --out evalset`", flush=True)


if __name__ == "__main__":
    main()
