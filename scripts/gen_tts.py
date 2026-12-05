"""Generate the synthetic wake-word eval set via edge-tts (Microsoft TTS).

Positives  = the trigger "akylai" (Cyrillic "Акылай" for ru/kk voices, Latin "Akylai" for az/tr/uz)
             -> data/pos/akylai_####.wav          (recall set)
Hard-negs  = confusable near-homophones (асылай, акыл, вайфай, …), grouped per word
             -> data/hard_neg/<word>/<word>_###.wav   (FAR / EER / DET set; per-word via subdir)

Diversity comes from (voice x spelling x speech-rate x pitch), drawn with a seeded RNG so a clip is
unique and the run is reproducible. Everything is written as mono 16 kHz WAV (edge-tts emits mp3 ->
converted with the ffmpeg bundled by imageio-ffmpeg). Augmentation (rooms/noise/SNR) is NOT applied
here — bench.py applies the real-world conditions on the fly at scoring time.

  pip install edge-tts imageio-ffmpeg
  python scripts/gen_tts.py --smoke                 # ~6 clips, sanity check first
  python scripts/gen_tts.py --n-pos 1000 --n-hard 1000

Needs network (edge-tts calls the Azure TTS endpoint). No account / key required.
"""
import os
import sys
import asyncio
import argparse
import tempfile
import subprocess

# voice -> script the voice's language expects. Kazakh/Russian = Cyrillic; Azerbaijani/Turkish/Uzbek
# = Latin. Feeding the wrong script makes the voice spell it out or mangle the vowels.
VOICES = [
    ("ru-RU-SvetlanaNeural", "cyr"),
    ("ru-RU-DmitryNeural",   "cyr"),
    ("kk-KZ-AigulNeural",    "cyr"),
    ("kk-KZ-DauletNeural",   "cyr"),
    ("az-AZ-BanuNeural",     "lat"),
    ("az-AZ-BabekNeural",    "lat"),
    ("tr-TR-EmelNeural",     "lat"),
    ("tr-TR-AhmetNeural",    "lat"),
    ("uz-UZ-MadinaNeural",   "lat"),
    ("uz-UZ-SardorNeural",   "lat"),
]

# trigger spellings (trailing punctuation shifts prosody: statement / question / call)
POS_FORMS = {"cyr": ["Акылай", "Акылай.", "Акылай!", "Акылай?"],
             "lat": ["Akylai", "Akylai.", "Akylai!", "Akylai?"]}

# confusable hard negatives: (latin slug for filename/grouping, {cyr, lat} text). Near-homophones of
# a-ky-lai — swapped onset/coda, rhyming -ай names, and the user's "вайфай".
HARD_NEG = [
    ("asylai",  {"cyr": "Асылай",  "lat": "Asylai"}),
    ("akyl",    {"cyr": "Акыл",    "lat": "Akyl"}),
    ("akylga",  {"cyr": "Акылга",  "lat": "Akylga"}),
    ("aikyn",   {"cyr": "Айкын",   "lat": "Aikyn"}),
    ("altynai", {"cyr": "Алтынай", "lat": "Altynai"}),
    ("okylai",  {"cyr": "Окылай",  "lat": "Okylai"}),
    ("apylai",  {"cyr": "Апылай",  "lat": "Apylai"}),
    ("bakylai", {"cyr": "Бакылай", "lat": "Bakylai"}),
    ("makylai", {"cyr": "Макылай", "lat": "Makylai"}),
    ("sakylai", {"cyr": "Сакылай", "lat": "Sakylai"}),
    ("askylai", {"cyr": "Аскылай", "lat": "Askylai"}),
    ("akymai",  {"cyr": "Акымай",  "lat": "Akymai"}),
    ("ukulai",  {"cyr": "Укулай",  "lat": "Ukulai"}),
    ("kamylai", {"cyr": "Камылай", "lat": "Kamylai"}),
    ("vaifai",  {"cyr": "Вайфай",  "lat": "Vaifai"}),
    ("aidylai", {"cyr": "Айдылай", "lat": "Aidylai"}),
]


def ffmpeg_exe():
    try:
        import imageio_ffmpeg
        return imageio_ffmpeg.get_ffmpeg_exe()
    except ImportError:
        return "ffmpeg"  # fall back to a system ffmpeg on PATH


def _prosody(rng):
    """A random (rate, pitch) pair in edge-tts' signed string format."""
    return f"{rng.randint(-25, 20):+d}%", f"{rng.randint(-15, 20):+d}Hz"


def build_jobs(n_pos, n_hard, out_pos, out_hard, rng):
    """Return a list of (text, voice, rate, pitch, wav_path) to synthesize."""
    jobs = []
    # positives: random (voice, spelling, prosody) per clip
    for i in range(n_pos):
        voice, script = VOICES[rng.randrange(len(VOICES))]
        text = POS_FORMS[script][rng.randrange(len(POS_FORMS[script]))]
        rate, pitch = _prosody(rng)
        jobs.append((text, voice, rate, pitch, os.path.join(out_pos, f"akylai_{i:04d}.wav")))
    # hard negatives: spread n_hard across the confusable words, each grouped in its own subdir
    per = max(1, n_hard // len(HARD_NEG))
    k = 0
    for slug, forms in HARD_NEG:
        wdir = os.path.join(out_hard, slug)
        for j in range(per):
            if k >= n_hard:
                break
            voice, script = VOICES[rng.randrange(len(VOICES))]
            rate, pitch = _prosody(rng)
            jobs.append((forms[script], voice, rate, pitch, os.path.join(wdir, f"{slug}_{j:03d}.wav")))
            k += 1
    return jobs


async def _synth(text, voice, rate, pitch, mp3_path):
    import edge_tts
    await edge_tts.Communicate(text, voice, rate=rate, pitch=pitch).save(mp3_path)


def _to_wav(ffmpeg, mp3, wav, sr):
    subprocess.run([ffmpeg, "-y", "-loglevel", "error", "-i", mp3, "-ac", "1", "-ar", str(sr), wav],
                   check=True)


async def run(jobs, sr, ffmpeg, concurrency, retries):
    sem = asyncio.Semaphore(concurrency)
    done = {"n": 0, "fail": 0, "skip": 0}
    total = len(jobs)
    with tempfile.TemporaryDirectory() as td:
        async def one(idx, job):
            text, voice, rate, pitch, wav = job
            if os.path.exists(wav) and os.path.getsize(wav) >= 1200:  # re-run fills only the gaps
                done["n"] += 1
                done["skip"] += 1
                return
            os.makedirs(os.path.dirname(wav), exist_ok=True)
            mp3 = os.path.join(td, f"{idx}.mp3")
            last = None
            async with sem:
                for attempt in range(retries):
                    try:
                        await _synth(text, voice, rate, pitch, mp3)
                        await asyncio.to_thread(_to_wav, ffmpeg, mp3, wav, sr)
                        if os.path.getsize(wav) < 1200:  # ~<40ms -> TTS produced nothing usable
                            raise RuntimeError("empty/too-short wav")
                        last = None
                        break
                    except Exception as e:  # 1006 close / rate-limit is transient -> back off & retry
                        last = e
                        await asyncio.sleep(1.5 * (attempt + 1))
                    finally:
                        if os.path.exists(mp3):
                            os.remove(mp3)
                if last is not None:
                    done["fail"] += 1
                    print(f"  FAIL [{voice} {rate} {pitch}] {wav}: {last}", file=sys.stderr, flush=True)
            done["n"] += 1
            if done["n"] % 50 == 0 or done["n"] == total:
                print(f"  {done['n']}/{total}  ({done['skip']} skipped, {done['fail']} failed)", flush=True)
        await asyncio.gather(*(one(i, j) for i, j in enumerate(jobs)))
    return done


def main():
    ap = argparse.ArgumentParser(description="edge-tts -> synthetic akylai positives + hard negatives")
    ap.add_argument("--n-pos", type=int, default=1000)
    ap.add_argument("--n-hard", type=int, default=1000)
    ap.add_argument("--out-pos", default="data/pos")
    ap.add_argument("--out-hard", default="data/hard_neg")
    ap.add_argument("--sr", type=int, default=16000)
    ap.add_argument("--concurrency", type=int, default=8)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--smoke", action="store_true", help="tiny batch (3 pos + 3 hard) to sanity-check")
    args = ap.parse_args()

    import random
    rng = random.Random(args.seed)
    n_pos, n_hard = (3, 3) if args.smoke else (args.n_pos, args.n_hard)
    jobs = build_jobs(n_pos, n_hard, args.out_pos, args.out_hard, rng)
    ffmpeg = ffmpeg_exe()
    print(f"generating {n_pos} positives + {n_hard} hard-negs = {len(jobs)} clips "
          f"(concurrency {args.concurrency}) -> {args.out_pos}, {args.out_hard}", flush=True)
    done = asyncio.run(run(jobs, args.sr, ffmpeg, args.concurrency))
    print(f"done: {done['n'] - done['fail']} ok, {done['fail']} failed", flush=True)
    if done["fail"]:
        sys.exit(1)


if __name__ == "__main__":
    main()
