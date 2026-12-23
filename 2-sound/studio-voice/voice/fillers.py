"""Lower "um" / "uh" by 20 dB instead of cutting them out.

Cutting fillers (or muting them to silence) makes speech sound like a bad connection: the room sound drops out
mid-sentence. Lowering them keeps the room tone underneath, so the edit is close to invisible.

Usage: python fillers.py <in.wav> <out.wav> [duck_db=-20] [words.json]
The 4th argument can also be another recording to listen to, such as the one before noise removal: denoising can hide
ums from the speech model.
Writes <out>.words.json too (all words with times, fillers included) so captions can leave the ums out.
"""
import json
import re
import sys
import warnings

warnings.filterwarnings("ignore")
import numpy as np  # noqa: E402
import sys as _sys
from pathlib import Path as _P
_sys.path.insert(0, str(_P(__file__).resolve().parent))
import soundfile as sf  # noqa: E402

FILLERS = {"um", "umm", "uh", "uhh", "erm", "er", "ah", "hmm", "mm", "eh"}
tok = lambda w: re.sub(r"[^a-z']", "", w.lower())


is_filler = lambda w: tok(w["w"]) in FILLERS


def confirmed(plain, heard, slack=0.6):
    """Fillers from `heard` whose neighbouring real words are also next to each other, at the same time, in `plain`."""
    real, out = [w for w in plain if not is_filler(w)], []

    def places(w):
        return {i for i, p in enumerate(real) if tok(p["w"]) == tok(w["w"]) and abs(p["s"] - w["s"]) < slack}

    for i, w in enumerate(heard):
        if not is_filler(w):
            continue
        before = next((x for x in reversed(heard[:i]) if not is_filler(x)), None)
        after = next((x for x in heard[i + 1:] if not is_filler(x)), None)
        if before and after and any(k + 1 in places(after) for k in places(before)):
            out.append(w)
    return out


def transcribe_with_fillers(path):
    """Whisper leaves out some ums. A prompt full of them makes it write more down, but that pass can also skip whole
    sentences or invent ums on top of real words. So the plain pass is the one we trust, and an um from the prompted
    pass only counts when the words around it match the plain pass."""
    import stt
    plain = stt.words(path)
    heard = stt.words(path, prompt="Umm, so, uh, I was like, hmm, uh, let me think. Um, okay.")
    have = [w for w in plain if is_filler(w)]
    extra = [w for w in confirmed(plain, heard) if all(w["e"] <= h["s"] or w["s"] >= h["e"] for h in have)]
    return sorted(plain + extra, key=lambda w: w["s"])


def filler_spans(words, guard=0.04, min_len=0.08):
    """Filler spans kept `guard` s clear of the real words around them (Whisper often stretches a filler's timing)."""
    spans = []
    for i, w in enumerate(words):
        if tok(w["w"]) not in FILLERS:
            continue
        s0, e0 = w["s"], w["e"]
        prev = next((x for x in reversed(words[:i]) if tok(x["w"]) not in FILLERS), None)
        nxt = next((x for x in words[i + 1:] if tok(x["w"]) not in FILLERS), None)
        if prev:
            s0 = max(s0, prev["e"] + guard)
        if nxt:
            e0 = min(e0, nxt["s"] - guard)
        if e0 - s0 >= min_len:
            spans.append((s0, e0))
    return spans


def duck(x, sr, spans, floor_db=-20.0, fade=0.03):
    g = np.ones(len(x), np.float32)
    fl, nf = 10 ** (floor_db / 20), int(fade * sr)
    for s0, e0 in spans:
        i, j = int(s0 * sr), min(len(x), int(e0 * sr))
        if j - i <= 2 * nf:
            continue
        down = fl + (1 - fl) * np.cos(np.linspace(0, np.pi / 2, nf)) ** 2
        g[i:i + nf] = np.minimum(g[i:i + nf], down)
        g[i + nf:j - nf] = np.minimum(g[i + nf:j - nf], fl)
        g[j - nf:j] = np.minimum(g[j - nf:j], down[::-1])
    return x * (g if x.ndim == 1 else g[:, None])


if __name__ == "__main__":
    src, dst = sys.argv[1], sys.argv[2]
    floor = float(sys.argv[3]) if len(sys.argv) > 3 else -20.0
    other = sys.argv[4] if len(sys.argv) > 4 else src
    words = json.load(open(other)) if other.endswith(".json") else transcribe_with_fillers(other)
    x, sr = sf.read(src, dtype="float32")
    spans = filler_spans(words)
    sf.write(dst, duck(x, sr, spans, floor), sr)
    json.dump(words, open(dst + ".words.json", "w"), indent=0)
    print(f"lowered {len(spans)} um/uh by {-floor:.0f} dB")
