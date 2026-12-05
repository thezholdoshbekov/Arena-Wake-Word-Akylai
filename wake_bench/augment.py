"""Real-world augmentation for the wake-word bench.

The bare bench (clean audio) overstates how good a detector is — in the field the trigger competes
with TV/music, other voices (babble), street/car noise, room reverb, and the telephone channel.
This module recreates those conditions by mixing in REAL background recordings (MUSAN / DEMAND) at a
target SNR and convolving with REAL room impulse responses (OpenSLR RIR). If a real corpus is not
present it falls back to synthetic noise with a loud warning, so the bench still runs — but the
honest numbers need the real corpora.

Corpus layout (point --noise-dir / --rir-dir at these; audio is git-ignored):
  data/noise/
    noise/   ambient / environmental (MUSAN noise, DEMAND)   -> "ambient", "street"
    music/   MUSAN music                                      -> "music"
    speech/  MUSAN speech (used as babble)                    -> "babble"
  data/rir/  *.wav room impulse responses (OpenSLR RIR)       -> "farfield"

A "condition" is a named recipe of {noise subdir, SNR dB, room RIR, telephone band}. Applied to a
positive clip it asks "does the trigger survive?"; applied to the negative stream it asks "does the
noise cause false triggers?". Everything is seeded (RandomState) so a run is reproducible.
"""
import os
import numpy as np

from .audio import read_16k, list_audio, _white, _reverb, TARGET_SR

# condition -> recipe. noise = subdir under --noise-dir (None = no additive noise);
# snr = target SNR in dB, either a scalar or a (lo, hi) RANGE drawn per clip for variety;
# rir = convolve a room impulse response; phone = telephone band-limit; gain = (lo, hi) dB level
# jitter per clip (mic distance / recording level). Ranges + NoisePool's random file+offset and
# RIRPool's random room mean no two clips get the same augmentation — yet it's all seeded per
# condition (see bench.py:seed), so EVERY detector gets the exact same varied set (fair compare).
PRESETS = {
    "clean":    dict(),
    "ambient":  dict(noise="noise",  snr=(8, 15),  gain=(-6, 6)),
    "street":   dict(noise="noise",  snr=(0, 8),   gain=(-6, 6)),
    "music":    dict(noise="music",  snr=(3, 12),  gain=(-6, 6)),
    "babble":   dict(noise="speech", snr=(3, 12),  gain=(-6, 6)),
    "farfield": dict(noise="noise",  snr=(6, 16),  gain=(-9, 3), rir=True),
    "phone":    dict(noise="noise",  snr=(8, 18),  gain=(-6, 6), phone=True),
}
DEFAULT_CONDITIONS = ["clean", "ambient", "street", "music", "babble", "farfield", "phone"]


class NoisePool:
    """Indexes a noise corpus by subdir and samples length-matched segments (random file + offset,
    tiled if the file is too short). Decoded files are cached (capped) so many clips stay fast."""

    def __init__(self, root, cache_cap=64):
        self.root = root
        self.by_subdir, self.all = {}, []
        if root and os.path.isdir(root):
            for f in list_audio(root):
                self.all.append(f)
                sub = os.path.relpath(f, root).replace("\\", "/").split("/")[0]
                self.by_subdir.setdefault(sub, []).append(f)
        self._cache, self._cap = {}, cache_cap

    def available(self):
        return len(self.all) > 0

    def _read(self, f):
        if f not in self._cache:
            if len(self._cache) >= self._cap:
                self._cache.clear()
            self._cache[f] = read_16k(f)[0]
        return self._cache[f]

    def sample(self, n, rng, subdir=None):
        files = self.by_subdir.get(subdir) or self.all
        if not files:
            return None
        nw = self._read(files[rng.randint(len(files))])
        if len(nw) < n:
            nw = np.tile(nw, int(np.ceil(n / max(len(nw), 1))))
        off = rng.randint(0, len(nw) - n + 1)
        return nw[off:off + n].astype(np.float32)


class RIRPool:
    def __init__(self, root):
        self.files = list_audio(root) if (root and os.path.isdir(root)) else []
        self._cache = {}

    def available(self):
        return len(self.files) > 0

    def sample(self, rng):
        f = self.files[rng.randint(len(self.files))]
        if f not in self._cache:
            h = read_16k(f)[0]
            self._cache[f] = (h / (np.max(np.abs(h)) + 1e-9)).astype(np.float32)
        return self._cache[f]


def _mix_snr(w, noise, snr_db):
    """Add `noise` to `w` scaled to a target SNR (dB), measured on signal vs noise power."""
    ps = float(np.mean(w ** 2)) + 1e-12
    pn = float(np.mean(noise ** 2)) + 1e-12
    g = np.sqrt(ps / (pn * (10 ** (snr_db / 10))))
    return (w + g * noise).astype(np.float32)


def _convolve_rir(w, rir):
    from scipy.signal import fftconvolve
    y = fftconvolve(w, rir)[:len(w)].astype(np.float32)
    return y / (np.max(np.abs(y)) + 1e-9) * (np.max(np.abs(w)) + 1e-9)


def _phone(w, sr):
    """Telephone channel: band-limit to ~300-3400 Hz via an 8 kHz round-trip + high-pass."""
    from math import gcd
    from scipy.signal import resample_poly, butter, sosfilt
    g = gcd(sr, 8000)
    down = resample_poly(w, 8000 // g, sr // g)
    up = resample_poly(down, sr // g, 8000 // g).astype(np.float32)[:len(w)]
    if len(up) < len(w):
        up = np.concatenate([up, np.zeros(len(w) - len(up), np.float32)])
    sos = butter(4, 300 / (sr / 2), btype="highpass", output="sos")
    return sosfilt(sos, up).astype(np.float32)


def _draw(v, rng):
    """A scalar passes through; a (lo, hi) range is drawn uniformly (per-clip variety)."""
    return float(rng.uniform(*v)) if isinstance(v, (tuple, list)) else float(v)


def apply_condition(w, sr, cond, noise_pool, rir_pool, rng):
    """Return `w` augmented per PRESETS[cond]. SNR/gain are drawn per clip from their ranges and the
    noise file/offset + room are random, so the set is varied; all of it is seeded per condition
    (bench.py), so the SAME varied clip is served to every detector. Real corpora when present;
    synthetic fallback + warn."""
    rec = PRESETS[cond]
    y = np.asarray(w, np.float32)
    if rec.get("rir"):
        if rir_pool is not None and rir_pool.available():
            y = _convolve_rir(y, rir_pool.sample(rng))
        else:
            _warn_once("rir", "no RIR corpus (--rir-dir) -> synthetic reverb")
            y = _reverb(y, sr)
    if "snr" in rec:
        snr_db = _draw(rec["snr"], rng)
        noise = noise_pool.sample(len(y), rng, rec.get("noise")) if noise_pool is not None else None
        if noise is not None:
            y = _mix_snr(y, noise, snr_db)
        else:
            _warn_once("noise", "no noise corpus (--noise-dir) -> synthetic white noise")
            y = _white(y, snr_db, rng)
    if rec.get("phone"):
        y = _phone(y, sr)
    if "gain" in rec:  # per-clip level jitter (mic distance / recording level)
        y = (y * (10 ** (_draw(rec["gain"], rng) / 20))).astype(np.float32)
    return y


_WARNED = set()


def _warn_once(key, msg):
    if key not in _WARNED:
        _WARNED.add(key)
        print(f"  [warn] {msg}", flush=True)
