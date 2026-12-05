"""Disk cache for the expensive step: a detector's per-window scores.

The heavy cost is running the detector (e.g. the emotion2vec encoder) over every sliding window of
hours of audio. That output depends only on (detector identity, the exact audio files, win/hop,
condition, vad floor) — NOT on the threshold. So we compute it once, cache it keyed by those inputs,
and every later run (new thresholds, new FP-budget, the robustness table) reads the cache in
milliseconds. If every needed entry is cached, the caller never even loads the model.

Mirrors affect's extract->cache->train split: pay for the forward pass once.
"""
import os
import json
import hashlib
import numpy as np


def file_sig(paths):
    """A stable signature of a file list: (name, size, mtime) each. Changes if any file changes."""
    out = []
    for p in sorted(paths):
        try:
            st = os.stat(p)
            out.append([os.path.basename(p), st.st_size, int(st.st_mtime)])
        except OSError:
            out.append([os.path.basename(p), -1, -1])
    return out


def key(**parts):
    """Short stable hash of the cache inputs (any JSON-able kwargs)."""
    blob = json.dumps(parts, sort_keys=True, default=str).encode()
    return hashlib.sha1(blob).hexdigest()[:16]


def path(cache_dir, k):
    return os.path.join(cache_dir, f"scores_{k}.npz")


def load(cache_dir, k):
    """Return the cached payload dict, or None if absent."""
    p = path(cache_dir, k)
    if not os.path.exists(p):
        return None
    d = np.load(p, allow_pickle=True)
    return {name: d[name] for name in d.files}


def save(cache_dir, k, **payload):
    os.makedirs(cache_dir, exist_ok=True)
    np.savez_compressed(path(cache_dir, k), **payload)
