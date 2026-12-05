"""Audio I/O + windowing + noise augmentation for the wake-word bench.

All audio is brought to mono float32 @ 16 kHz (the rate speech encoders expect; feeding native
48 kHz gives pitched-up, broken features). The noise recipe (clean + white@{15,8,5}dB + reverb)
is the robustness set the bench uses to ask: does the trigger survive real mic noise?
"""
import os
import numpy as np
import soundfile as sf

TARGET_SR = 16000
AUDIO_EXT = (".wav", ".ogg", ".flac", ".mp3", ".m4a", ".opus")


def to_16k(w, sr):
    """Resample a mono waveform to 16 kHz (no-op if already there)."""
    w = np.asarray(w, np.float32)
    if int(sr) != TARGET_SR:
        from math import gcd
        from scipy.signal import resample_poly
        g = gcd(int(sr), TARGET_SR)
        w = resample_poly(w, TARGET_SR // g, int(sr) // g).astype(np.float32)
    return w, TARGET_SR


def read_16k(path):
    """Load any audio file as mono float32 @ 16 kHz."""
    w, sr = sf.read(path)
    if np.ndim(w) > 1:
        w = w.mean(1)
    w, sr = to_16k(np.asarray(w, np.float32), sr)
    return np.asarray(w, np.float32), sr


def list_audio(path):
    """A file -> [file]; a directory -> every audio file under it (recursive, sorted)."""
    if os.path.isfile(path):
        return [path]
    out = []
    for root, _, files in os.walk(path):
        out += [os.path.join(root, f) for f in files if f.lower().endswith(AUDIO_EXT)]
    return sorted(out)


def frame(x, win, hop):
    """Zero-copy sliding windows (n_windows, win) via stride tricks. Pads a short clip to one window."""
    x = np.asarray(x, np.float32)
    if len(x) < win:
        x = np.concatenate([x, np.zeros(win - len(x), np.float32)])
    n = 1 + (len(x) - win) // hop
    return np.lib.stride_tricks.as_strided(
        x, (n, win), (x.strides[0] * hop, x.strides[0]), writeable=False)


# ---- noise augmentation (robustness conditions) ----
_RIR = None


def _reverb(w, sr):
    global _RIR
    if _RIR is None:
        rng = np.random.RandomState(0)
        t = np.arange(int(0.3 * sr))
        h = (rng.randn(len(t)) * np.exp(-t / (0.08 * sr))).astype(np.float32)
        h[0] = 1.0
        _RIR = h / np.sqrt((h ** 2).sum())
    y = np.convolve(w, _RIR)[:len(w)].astype(np.float32)
    return y / (np.max(np.abs(y)) + 1e-9) * (np.max(np.abs(w)) + 1e-9)


def _white(w, snr_db, rng):
    ps = float(np.mean(w ** 2)) + 1e-12
    noise = rng.normal(0, np.sqrt(ps / (10 ** (snr_db / 10))), len(w)).astype(np.float32)
    return (w + noise).astype(np.float32)

# Real-world conditions (real noise/RIR corpora) live in augment.py; _white/_reverb here are only
# the synthetic fallback used when no corpus is provided.
