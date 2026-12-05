"""Wake-word detectors — the model-agnostic plug point.

A detector is any callable:
    scores = detector(windows, sr)
      windows : float32 array (n_windows, n_samples) @ 16 kHz, OR a 1-D clip (treated as 1 window)
      returns : float array (n_windows,) in [0,1] — higher = "more likely the wake word"

Built-ins:
  energy          : trivial RMS score — NOT a real model, only smoke-tests the pipeline.
  encoder-cosine  : zero-training baseline — embed each window with a frozen speech encoder
                    (emotion2vec_plus_large) and score = max cosine to averaged 'akylai' templates.

Custom: --detector your.module:factory  where factory() returns the callable above.
"""
import importlib
import numpy as np

from .audio import read_16k, list_audio, TARGET_SR


def load_detector(spec, templates=None, device="cpu"):
    if spec == "energy":
        return energy_detector()
    if spec == "encoder-cosine":
        if not templates:
            raise SystemExit("encoder-cosine needs --templates DIR of 'akylai' example clips")
        return encoder_cosine_detector(templates, device)
    if ":" not in spec:
        raise SystemExit(f"--detector '{spec}' must be a builtin (energy|encoder-cosine) or module:factory")
    mod, _, attr = spec.partition(":")
    return getattr(importlib.import_module(mod), attr)()


def energy_detector():
    """Trivial RMS-energy score in [0,1]. Proves windowing / caching / threshold sweep / FP-hour
    before a real detector lands — it is not a wake-word model."""
    def score(windows, sr):
        W = np.atleast_2d(np.asarray(windows, np.float32))
        rms = np.sqrt(np.mean(W ** 2, axis=1) + 1e-9)
        return np.clip(rms / (rms.max() + 1e-9), 0, 1)
    return score


def encoder_cosine_detector(templates_path, device):
    """Frozen-encoder cosine baseline (no training). Lazy-imports funasr so the energy path stays light."""
    from funasr import AutoModel
    model = AutoModel(model="emotion2vec/emotion2vec_plus_large", hub="hf",
                      disable_update=True, device=device)

    def embed(batch, sr):
        out = []
        for w in batch:
            r = model.generate(np.asarray(w, np.float32), granularity="utterance",
                               extract_embedding=True, sr=sr, disable_pbar=True)
            out.append(np.asarray(r[0]["feats"], np.float32))
        E = np.stack(out)
        return E / (np.linalg.norm(E, axis=1, keepdims=True) + 1e-9)

    tfiles = list_audio(templates_path)
    if not tfiles:
        raise SystemExit(f"no template clips found in {templates_path}")
    tmpl = embed([read_16k(f)[0] for f in tfiles], TARGET_SR)
    proto = tmpl.mean(0, keepdims=True)
    proto /= (np.linalg.norm(proto) + 1e-9)
    print(f"  [encoder-cosine] {len(tfiles)} template clip(s) -> 1 prototype", flush=True)

    def score(windows, sr):
        W = np.atleast_2d(np.asarray(windows, np.float32))
        cos = embed(W, sr) @ proto.T            # [-1,1]
        return np.clip((cos[:, 0] + 1) / 2, 0, 1)
    return score
