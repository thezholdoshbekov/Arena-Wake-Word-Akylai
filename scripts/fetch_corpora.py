"""Fetch REAL augmentation corpora: DEMAND environmental noise + OpenSLR room impulse responses.

Lays them out where augment.py expects:
  data/noise/noise/   <- DEMAND street/office/park/station (ambient, street, farfield, phone)
  data/noise/speech/  <- DEMAND cafeteria/meeting (babble = other voices)
  data/rir/           <- OpenSLR slr28 simulated small/medium-room RIRs (farfield reverb)

DEMAND has NO music, so the `music` condition still falls back to synthetic (the bench warns). To get
real music, add MUSAN music into data/noise/music/ separately.

Downloads are big (~1.9 GB total): OpenSLR RIR ~1.3 GB + six DEMAND 16 kHz envs ~0.6 GB. Each zip is
deleted after extraction. Idempotent: existing outputs are skipped.

  python scripts/fetch_corpora.py                 # everything
  python scripts/fetch_corpora.py --skip-rir      # DEMAND only
"""
import os
import sys
import zipfile
import argparse
import urllib.request

DEMAND = {  # env -> category under data/noise/
    "STRAFFIC": "noise", "OOFFICE": "noise", "NPARK": "noise", "PSTATION": "noise",
    "PCAFETER": "speech", "OMEETING": "speech",
}
DEMAND_URL = "https://zenodo.org/records/1227121/files/{env}_16k.zip?download=1"
RIR_URL = "https://www.openslr.org/resources/28/rirs_noises.zip"


def _download(url, dest):
    os.makedirs(os.path.dirname(dest), exist_ok=True)
    print(f"  downloading {os.path.basename(dest)} ...", flush=True)
    last = [0]

    def hook(blocks, bs, total):
        done = blocks * bs
        pct = (done / total * 100) if total > 0 else 0
        if pct - last[0] >= 5 or done >= total:
            last[0] = pct
            print(f"    {done/1e6:7.0f} MB{f' / {total/1e6:.0f} ({pct:.0f}%)' if total>0 else ''}", flush=True)

    urllib.request.urlretrieve(url, dest, reporthook=hook)


def fetch_demand(tmp):
    for env, cat in DEMAND.items():
        out = os.path.join("data", "noise", cat, f"{env}.wav")
        if os.path.exists(out):
            print(f"  {env}: already present, skip", flush=True)
            continue
        zp = os.path.join(tmp, f"{env}_16k.zip")
        try:
            _download(DEMAND_URL.format(env=env), zp)
            with zipfile.ZipFile(zp) as z:
                # each env zip extracts to <ENV>/ch01.wav .. ch16.wav ; keep one channel
                ch = next((n for n in z.namelist() if n.lower().endswith("ch01.wav")), None)
                if ch is None:
                    print(f"  [warn] {env}: no ch01.wav in zip", flush=True)
                    continue
                os.makedirs(os.path.dirname(out), exist_ok=True)
                with z.open(ch) as src, open(out, "wb") as dst:
                    dst.write(src.read())
            print(f"  {env} -> {out}", flush=True)
        except Exception as e:
            print(f"  FAIL {env}: {e}", file=sys.stderr, flush=True)
        finally:
            if os.path.exists(zp):
                os.remove(zp)


def fetch_rir(tmp, every=40):
    if os.path.isdir("data/rir") and any(f.endswith(".wav") for f in os.listdir("data/rir")):
        print("  RIR: data/rir already populated, skip", flush=True)
        return
    zp = os.path.join(tmp, "rirs_noises.zip")
    try:
        _download(RIR_URL, zp)
        os.makedirs("data/rir", exist_ok=True)
        with zipfile.ZipFile(zp) as z:
            cand = [n for n in z.namelist() if n.endswith(".wav")
                    and ("simulated_rirs/smallroom/" in n or "simulated_rirs/mediumroom/" in n)]
            picked = cand[::every] or cand[:300]  # sample a few hundred for variety
            for i, n in enumerate(picked):
                with z.open(n) as src, open(os.path.join("data/rir", f"rir_{i:04d}.wav"), "wb") as dst:
                    dst.write(src.read())
        print(f"  RIR: extracted {len(picked)} room impulse responses -> data/rir", flush=True)
    except Exception as e:
        print(f"  FAIL RIR: {e}", file=sys.stderr, flush=True)
    finally:
        if os.path.exists(zp):
            os.remove(zp)


def main():
    ap = argparse.ArgumentParser(description="fetch DEMAND noise + OpenSLR RIR corpora")
    ap.add_argument("--tmp", default="data/_corpora_tmp", help="scratch dir for zips (auto-cleaned)")
    ap.add_argument("--skip-rir", action="store_true")
    ap.add_argument("--skip-demand", action="store_true")
    args = ap.parse_args()
    os.makedirs(args.tmp, exist_ok=True)
    if not args.skip_demand:
        print("DEMAND noise:", flush=True)
        fetch_demand(args.tmp)
    if not args.skip_rir:
        print("OpenSLR RIR:", flush=True)
        fetch_rir(args.tmp)
    try:
        os.rmdir(args.tmp)
    except OSError:
        pass
    print("\ncorpora ready. next: python scripts/freeze_evalset.py --pos data/pos "
          "--hard-neg data/hard_neg --noise-dir data/noise --rir-dir data/rir --out evalset", flush=True)


if __name__ == "__main__":
    main()
