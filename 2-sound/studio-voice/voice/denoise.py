"""Remove room/fan noise from a voice track with DeepFilterNet3, keeping the voice natural.
Usage: python denoise.py <in.wav> <out.wav> [atten_lim_db]
atten_lim_db caps how much noise is removed (default 18 dB). A cap keeps the voice from sounding processed.
Long audio is processed in 60 s chunks with a 1 s crossfade (some GPUs refuse very long sequences).
"""
import sys
import warnings

warnings.filterwarnings("ignore")
import torch  # noqa: E402
from df.enhance import enhance, init_df, load_audio, save_audio  # noqa: E402

src, dst = sys.argv[1], sys.argv[2]
lim = float(sys.argv[3]) if len(sys.argv) > 3 else 18.0
model, state, _ = init_df(log_level="ERROR")
sr = state.sr()
audio, _ = load_audio(src, sr=sr)  # (channels, samples)
CHUNK, OVL = 60 * sr, 1 * sr
n = audio.shape[-1]
if n <= CHUNK + OVL:
    out = enhance(model, state, audio.contiguous(), atten_lim_db=lim)
else:
    out = torch.zeros_like(audio)
    weight = torch.zeros(n)
    start = 0
    while True:
        end = min(n, start + CHUNK + OVL)
        piece = enhance(model, state, audio[..., start:end].contiguous(), atten_lim_db=lim)
        L = end - start
        w = torch.ones(L)
        if start > 0:
            w[:OVL] = torch.linspace(0, 1, OVL)  # fade in over the overlap with the previous chunk
        if end < n:
            w[-OVL:] = torch.linspace(1, 0, OVL)  # fade out into the next chunk
        out[..., start:end] += piece[..., :L] * w
        weight[start:end] += w
        if end == n:
            break
        start += CHUNK
    out = out / weight.clamp(min=1e-6)
save_audio(dst, out, sr)
