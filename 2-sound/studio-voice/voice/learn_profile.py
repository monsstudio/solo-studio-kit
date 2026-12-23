"""Learn an EQ profile that makes your home mic sound like a recording of you that you love.

1. Pick a reference: any clean recording of YOUR voice you like (a podcast you were on, a studio session...).
2. At home, read the same words out loud (print its transcript; the order can differ, skipped lines are fine).
3. Run:  python learn_profile.py <reference audio/video> <home take audio/video> <out_dir> [min_words=6]

Both files are transcribed (faster-whisper), identical phrases are found, and only those are compared, so tone
differences come from the mic and room, not from different words. Writes into out_dir:
  pairs.json        the matched phrases with their times in both files
  ref_matched.wav / take_matched.wav   the same phrases back to back
  compare.png       tone chart, before and after the fitted EQ
  profile.json      {"eq": "<ffmpeg filter chain>", ...}   <- used by clean_voice.py
  listen.wav        reference, your take, your take + profile (20 s each, loudness matched)
"""
import difflib
import json
import re
import subprocess
import sys
import warnings
from pathlib import Path

warnings.filterwarnings("ignore")
import librosa  # noqa: E402
import numpy as np  # noqa: E402
import soundfile as sf  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
from measure import BANDS, SR, measure  # noqa: E402

ref_path, take_path, out = sys.argv[1], sys.argv[2], Path(sys.argv[3])
MIN_WORDS = int(sys.argv[4]) if len(sys.argv) > 4 else 6
out.mkdir(parents=True, exist_ok=True)
norm = lambda t: re.sub(r"[^a-z0-9]", "", t.lower())


def words(path, cache):
    if cache.exists():
        return json.load(open(cache))
    import stt
    w = stt.words(path)
    json.dump(w, open(cache, "w"))
    return w


rw = [w for w in words(ref_path, out / "ref.words.json") if norm(w["w"])]
tw = [w for w in words(take_path, out / "take.words.json") if norm(w["w"])]

# identical phrases of at least MIN_WORDS words, in either order
sm = difflib.SequenceMatcher(None, [norm(w["w"]) for w in rw], [norm(w["w"]) for w in tw], autojunk=False)
pairs = [{"text": " ".join(w["w"] for w in rw[a:a + n]), "ref": [rw[a]["s"], rw[a + n - 1]["e"]],
          "take": [tw[b]["s"], tw[b + n - 1]["e"]]}
         for a, b, n in sm.get_matching_blocks() if n >= MIN_WORDS]
if not pairs:
    sys.exit("No matching phrases found. Read the same words as the reference (at least a minute of them).")
json.dump(pairs, open(out / "pairs.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
secs = sum(p["take"][1] - p["take"][0] for p in pairs)
print(f"{len(pairs)} matching phrases, {secs:.0f} s of identical speech")
if secs < 30:
    print("  (under 30 s: the profile will be rough; read more of the reference)")

ry, _ = librosa.load(ref_path, sr=SR, mono=True)
ty, _ = librosa.load(take_path, sr=SR, mono=True)
cut = lambda y, a, b: y[int(max(0, a - 0.05) * SR):int((b + 0.1) * SR)]
gap = np.zeros(int(0.3 * SR))
R = np.concatenate([np.r_[cut(ry, *p["ref"]), gap] for p in pairs])
T = np.concatenate([np.r_[cut(ty, *p["take"]), gap] for p in pairs])
sf.write(out / "ref_matched.wav", R, SR)
sf.write(out / "take_matched.wav", T, SR)

# fit 1/3-octave EQ iteratively (up to 8 kHz; above that a home mic often has nothing to boost, see upscale.py)
FIT = [b for b in BANDS if 100 <= b <= 8000]  # below 100 Hz is cut anyway (rumble, desk bumps)
LIMIT = 10.0


def chain(g):
    hp = "highpass=f=70:poles=2"
    return ",".join([hp] + [f"equalizer=f={b}:t=o:w=0.33:g={g[b]:.1f}" for b in FIT if abs(g[b]) >= 0.3])


def ff(src, dst, af):
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", str(src), "-af", af, "-ar", str(SR), str(dst)], check=True)


ref, rcen, rroom = measure(R)
g = {b: 0.0 for b in FIT}
tmp = out / "_fit.wav"
for p in range(6):
    ff(out / "take_matched.wav", tmp, chain(g) + ",alimiter=limit=0.95")
    cur, cen, room = measure(librosa.load(tmp, sr=SR)[0])
    err = {b: cur[BANDS.index(b)] - ref[BANDS.index(b)] for b in FIT}
    print(f"pass {p + 1}: largest tone gap {max(abs(v) for v in err.values()):.1f} dB")
    for b in FIT:
        g[b] = float(np.clip(g[b] - 0.7 * err[b], -LIMIT, LIMIT))
tmp.unlink(missing_ok=True)
eq = chain(g)
json.dump({"eq": eq, "gains_db": g, "matched_seconds": secs, "reference": Path(ref_path).name}, open(out / "profile.json", "w"), indent=1)

ff(out / "take_matched.wav", out / "take_matched_eq.wav", eq + ",alimiter=limit=0.95")
subprocess.run([sys.executable, str(Path(__file__).parent / "measure.py"), str(out / "compare.png"),
                f"Reference={out / 'ref_matched.wav'}", f"Home take={out / 'take_matched.wav'}",
                f"Home take + profile={out / 'take_matched_eq.wav'}"], check=True)
lufs = "loudnorm=I=-18:TP=-2:LRA=11"
parts = [out / "ref_matched.wav", out / "take_matched.wav", out / "take_matched_eq.wav"]
inputs = sum((["-t", "20", "-i", str(x)] for x in parts), [])
fc = "".join(f"[{i}]{lufs},aresample={SR}[a{i}];" for i in range(3)) + "[a0][a1][a2]concat=n=3:v=0:a=1"
subprocess.run(["ffmpeg", "-v", "error", "-y", *inputs, "-filter_complex", fc, str(out / "listen.wav")], check=True)
print(f"profile written: {out / 'profile.json'}")
