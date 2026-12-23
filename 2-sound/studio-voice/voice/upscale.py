"""Rebuild the missing top end (above ~8 kHz) of a voice track with AudioSR (MIT, https://github.com/haoheliu/versatile_audio_super_resolution).
Laptop and webcam mics often cut everything above 8 kHz; this brings back the "air" a studio mic records.
Runs in its own Python environment (see README). Needs an NVIDIA GPU; about 0.75x real time on a laptop RTX 5080.

Usage: python upscale.py <in.wav> <out.wav>
Long audio is processed in 10.24 s chunks with 0.64 s crossfades; silent chunks are skipped and stay silent.
"""
import subprocess
import sys
import time

import numpy as _np
for _n, _t in (("float", float), ("int", int), ("complex", complex), ("bool", bool), ("object", object)):
    if not hasattr(_np, _n):
        setattr(_np, _n, _t)
import numpy as np  # noqa: E402
import soundfile as sf  # noqa: E402
from audiosr import build_model, super_resolution  # noqa: E402

SR, CH, OV = 48000, int(10.24 * 48000), int(0.64 * 48000)
src, dst = sys.argv[1], sys.argv[2]
mono48 = dst + ".in48k.wav"  # AudioSR wants 48 kHz mono; low-pass at 7.9 kHz so it rebuilds a clean top
subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", src, "-ac", "1", "-ar", str(SR), "-af", "lowpass=f=7900:poles=2", mono48], check=True)
x, sr = sf.read(mono48, dtype="float32")
n = len(x)
model = build_model(model_name="speech", device="cuda")
out, wsum = np.zeros(n, np.float32), np.zeros(n, np.float32)
tmp = dst + ".chunk.wav"
t0, start, k = time.time(), 0, 0
steps = (n - OV) // (CH - OV) + 1
while start < n:
    end = min(n, start + CH)
    piece = x[start:end]
    if np.abs(piece).max() < 1e-4:
        y = np.zeros(end - start, np.float32)  # silent chunk: nothing to rebuild
    else:
        sf.write(tmp, np.pad(piece, (0, CH - len(piece))), SR)
        y = np.squeeze(super_resolution(model, tmp, seed=42, guidance_scale=3.5, ddim_steps=50, latent_t_per_second=12.8))
        y = np.asarray(y, np.float32)[: end - start]
        if len(y) < end - start:
            y = np.pad(y, (0, end - start - len(y)))
    w = np.ones(end - start, np.float32)
    if start > 0:
        w[:OV] = np.linspace(0, 1, OV)
    if end < n:
        w[-OV:] = np.linspace(1, 0, OV)
    out[start:end] += y * w
    wsum[start:end] += w
    k += 1
    if k % 10 == 0:
        el = time.time() - t0
        print(f"{k}/{steps} chunks, {el / 60:.1f} min, about {el / k * (steps - k) / 60:.0f} min left", flush=True)
    if end == n:
        break
    start += CH - OV
out /= np.maximum(wsum, 1e-6)
# keep digital-silence spans (>= 80 ms) silent in the output
quiet = np.abs(x) < 1e-4
edges = np.flatnonzero(np.diff(np.r_[0, quiet.astype(np.int8), 0]))
for a, b in zip(edges[::2], edges[1::2]):
    if b - a >= int(0.08 * SR):
        out[a:b] = 0
sf.write(dst, out, SR, subtype="PCM_24")
import os
for f in (tmp, mono48):
    if os.path.exists(f):
        os.remove(f)
print(f"done in {(time.time() - t0) / 60:.1f} min")
