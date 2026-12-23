"""One command: home recording in, studio-style voice out.

Usage: python clean_voice.py <input video or audio> <output> [options]
  --profile profile.json   EQ learned by learn_profile.py (match a recording you love). Optional.
  --upscale                rebuild the missing top end with AudioSR (upscale.py, needs its own env + GPU)
  --duck -20               lower um/uh by this many dB (0 = leave them alone). Default -20.
  --no-denoise             skip noise removal
  --loudness -14           target loudness in LUFS (-14 suits YouTube/X/TikTok)
If the input is a video, the cleaned audio is put back into a copy of it (picture untouched).

Steps: noise removal (DeepFilterNet) -> lower ums (fillers.py) -> your EQ profile -> gentle compression
       -> optional AudioSR top end -> loudness. Each step writes a wav in <output>_steps/ so you can A/B them.
"""
import argparse
import json
import os
import re
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ap = argparse.ArgumentParser()
ap.add_argument("input"); ap.add_argument("output")
ap.add_argument("--profile"); ap.add_argument("--upscale", action="store_true")
ap.add_argument("--duck", type=float, default=-20.0); ap.add_argument("--no-denoise", action="store_true")
ap.add_argument("--loudness", type=float, default=-14.0)
a = ap.parse_args()

out = Path(a.output)
steps = out.parent / (out.stem + "_steps"); steps.mkdir(parents=True, exist_ok=True)
ff = lambda *args: subprocess.run(["ffmpeg", "-v", "error", "-y", *args], check=True)
ENV = {**os.environ, "TQDM_DISABLE": "1"}  # keep the console readable (AudioSR prints a progress bar per chunk)
py = lambda script, *args, exe=sys.executable: subprocess.run([exe, str(HERE / script), *map(str, args)], check=True, env=ENV)

cur = steps / "0-original.wav"
ff("-i", a.input, "-vn", "-ac", "1", "-ar", "48000", str(cur))
print("1/5 extracted audio")

if not a.no_denoise:
    nxt = steps / "1-denoised.wav"; py("denoise.py", cur, nxt); cur = nxt
    print("2/5 noise removed")

if a.duck:
    nxt = steps / "2-ums-lowered.wav"; py("fillers.py", cur, nxt, a.duck, steps / "0-original.wav"); cur = nxt
    print("3/5 ums lowered")

eq = json.load(open(a.profile))["eq"] if a.profile else "highpass=f=70:poles=2"
nxt = steps / "3-eq.wav"
ff("-i", str(cur), "-af", eq + ",acompressor=threshold=-20dB:ratio=2:attack=15:release=200:makeup=1.5,alimiter=limit=0.95", str(nxt))
cur = nxt
print("4/5 tone matched" + (" to your profile" if a.profile else ""))

if a.upscale:
    nxt = steps / "4-upscaled.wav"
    exe = os.environ.get("AUDIOSR_PYTHON", sys.executable)  # path to the python inside the AudioSR env
    py("upscale.py", cur, nxt, exe=exe); cur = nxt
    print("5/5 top end rebuilt (AudioSR)")

final = steps / "5-final.wav"
levelled = steps / "_levelled.wav"
ff("-i", str(cur), "-af", f"loudnorm=I={a.loudness}:TP=-1.5:LRA=9,aresample=48000", str(levelled))
# loudnorm alone can land 2-3 dB quiet on speech with long pauses: measure the result and make up the rest,
# with a limiter at 4x the sample rate, so peaks between samples also stay at or below about -1.5 dBTP
gain = 0.0
for _ in range(5):
    ff("-i", str(levelled), "-af", f"volume={gain:.2f}dB,aresample=192000,alimiter=limit=0.8:level=false,aresample=48000", str(final))
    log = subprocess.run(["ffmpeg", "-hide_banner", "-nostats", "-i", str(final), "-af", "ebur128", "-f", "null", "-"],
                         capture_output=True, text=True, errors="replace").stderr
    got = float(re.findall(r"I:\s+(-?[\d.]+) LUFS", log)[-1])
    if abs(a.loudness - got) < 0.3 or got < -60:  # close enough, or silence
        break
    gain = min(max(gain + a.loudness - got, -10.0), 10.0)
levelled.unlink(missing_ok=True)
is_video = subprocess.run(["ffprobe", "-v", "error", "-select_streams", "v", "-show_entries", "stream=index", "-of", "csv=p=0",
                           a.input], capture_output=True, text=True).stdout.strip() != ""
if is_video:
    ff("-i", a.input, "-i", str(final), "-map", "0:v", "-map", "1:a", "-c:v", "copy", "-c:a", "aac", "-b:a", "256k", "-ac", "2", str(out))
else:
    ff("-i", str(final), str(out))
print(f"loudness {got:.1f} LUFS (target {a.loudness:g})")
print(f"done: {out}   (each step is in {steps})")
