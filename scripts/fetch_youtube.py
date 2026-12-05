"""Fetch YouTube audio into the bench as mono 16 kHz WAV (negative stream material).

Downloads best audio with yt-dlp and converts to the bench's format (mono, 16 kHz) with ffmpeg.
Output lands in --out (default data/neg/) named <video_id>.wav, which is git-ignored.

  pip install yt-dlp imageio-ffmpeg     # imageio-ffmpeg ships a static ffmpeg, no system install
  python scripts/fetch_youtube.py "https://www.youtube.com/watch?v=..." [more URLs...]
  python scripts/fetch_youtube.py --out data/neg --sr 16000 URL

NOTE: use for negatives only after checking the wake word "akylai" is not spoken in the clip (the
name "Акылай" can appear in Kyrgyz speech — those segments are hard negatives, not clean ones).
"""
import os
import sys
import argparse
import subprocess
import tempfile


def fetch(url, outdir, sr, ffmpeg):
    import yt_dlp
    os.makedirs(outdir, exist_ok=True)
    with tempfile.TemporaryDirectory() as td:
        opts = {"format": "bestaudio/best", "outtmpl": os.path.join(td, "%(id)s.%(ext)s"),
                "quiet": True, "no_warnings": True, "ffmpeg_location": ffmpeg}
        with yt_dlp.YoutubeDL(opts) as ydl:
            info = ydl.extract_info(url, download=True)
            raw = ydl.prepare_filename(info)
        vid, title, dur = info["id"], info.get("title", ""), info.get("duration", 0)
        out = os.path.join(outdir, f"{vid}.wav")
        subprocess.run([ffmpeg, "-y", "-loglevel", "error", "-i", raw,
                        "-ac", "1", "-ar", str(sr), out], check=True)
        mb = os.path.getsize(out) / 1e6
        safe_title = title[:60].encode("ascii", "replace").decode("ascii")  # cp-console can't print Cyrillic/Kyrgyz
        print(f"  saved {out}  ({dur // 60:.0f}m{dur % 60:02.0f}s, {mb:.1f} MB)  <- {safe_title}", flush=True)
        return out


def main():
    ap = argparse.ArgumentParser(description="YouTube -> mono 16 kHz WAV for the wake-word bench")
    ap.add_argument("urls", nargs="+")
    ap.add_argument("--out", default="data/neg", help="output dir (default data/neg)")
    ap.add_argument("--sr", type=int, default=16000)
    args = ap.parse_args()
    try:
        import imageio_ffmpeg
        ffmpeg = imageio_ffmpeg.get_ffmpeg_exe()
    except ImportError:
        ffmpeg = "ffmpeg"  # fall back to a system ffmpeg on PATH
    for url in args.urls:
        print(f"fetching {url}", flush=True)
        try:
            fetch(url, args.out, args.sr, ffmpeg)
        except Exception as e:
            print(f"  FAILED: {e}", file=sys.stderr, flush=True)


if __name__ == "__main__":
    main()
