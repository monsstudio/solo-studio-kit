"""Measure a voice recording: tone (1/3-octave spectrum of speech only), brightness, and speech-over-room level.
Compare several recordings on one chart; the first one is the reference.

Usage: python measure.py <chart.png> <label=file[@start-end]> [<label=file[@start-end]> ...]
Example: python measure.py compare.png "Studio=studio.wav" "Laptop=laptop.wav@10-70"
"""
import sys
import warnings

warnings.filterwarnings("ignore")
import librosa  # noqa: E402
import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

SR, N, HOP = 48000, 4096, 1024
BANDS = [63, 80, 100, 125, 160, 200, 250, 315, 400, 500, 630, 800, 1000, 1250, 1600, 2000, 2500, 3150, 4000, 5000,
         6300, 8000, 10000, 12500]


def load(spec):
    label, rest = spec.split("=", 1)
    path, off, dur = rest, 0.0, None
    if "@" in rest:
        path, rng = rest.rsplit("@", 1)
        a, b = (float(x) for x in rng.split("-"))
        off, dur = a, b - a
    y, _ = librosa.load(path, sr=SR, mono=True, offset=off, duration=dur)
    return label, y


def measure(y):
    """Returns (band_db[], brightness_hz, speech_over_room_db). Bands are level-matched at 1 kHz."""
    S = np.abs(librosa.stft(y, n_fft=N, hop_length=HOP)) ** 2
    db = 10 * np.log10(S.sum(0) + 1e-12)
    live = db > -100                                      # ignore only true digital silence (cut or muted spots)
    speech = live & (db > np.percentile(db[live], 60))    # loudest 40% of frames = speech
    pause = live & (db < np.percentile(db[live], 10))     # quietest 10% = the room between words
    ltas = S[:, speech].mean(1)
    f = librosa.fft_frequencies(sr=SR, n_fft=N)
    band = []
    for c in BANDS:
        m = (f >= c / 2 ** (1 / 6)) & (f < c * 2 ** (1 / 6))
        band.append(10 * np.log10(ltas[m].mean() + 1e-15))
    band = np.array(band)
    band -= band[BANDS.index(1000)]
    cen = float((f * ltas).sum() / ltas.sum())
    room = float(np.median(db[speech]) - np.median(db[pause]))
    return band, cen, room


def main():
    out, specs = sys.argv[1], sys.argv[2:]
    loaded = [load(s) for s in specs]
    res = [(lab, *measure(y)) for lab, y in loaded]
    ref = res[0][1]
    fig, ax = plt.subplots(1, 2, figsize=(15, 5.5))
    for k, (lab, band, cen, room) in enumerate(res):
        ax[0].semilogx(BANDS, band, marker="o", color=f"C{k}",
                       label=f"{lab} (brightness {cen:.0f} Hz, speech over room {room:.0f} dB)")
        if k:
            ax[1].semilogx(BANDS, band - ref, marker="o", color=f"C{k}", label=f"{lab} minus {res[0][0]}")
    ax[0].set_title("Voice tone (speech only, matched at 1 kHz)")
    ax[1].set_title(f"Difference from {res[0][0]} (0 = same)")
    ax[1].axhline(0, color="k", lw=1)
    ax[1].axhspan(-2, 2, color="g", alpha=0.08)
    for a in ax:
        a.set_xlabel("Hz"); a.set_ylabel("dB"); a.grid(True, which="both", alpha=0.3); a.legend(fontsize=8)
        a.set_xticks([63, 125, 250, 500, 1000, 2000, 4000, 8000])
        a.set_xticklabels(["63", "125", "250", "500", "1k", "2k", "4k", "8k"])
    plt.tight_layout(); plt.savefig(out, dpi=110)
    print(f"{'band Hz':>8} " + " ".join(f"{lab[:14]:>14}" for lab, *_ in res[1:]))
    for i, c in enumerate(BANDS):
        print(f"{c:>8} " + " ".join(f"{r[1][i] - ref[i]:>+14.1f}" for r in res[1:]))
    for (lab, band, cen, room), (_, y) in zip(res, loaded):
        gated = np.mean(np.abs(y) < 1e-6) > 0.05
        note = "  (has digital silence, e.g. a noise gate: ignore this room figure)" if gated else ""
        print(f"{lab}: brightness {cen:.0f} Hz, speech over room {room:.1f} dB{note}")


if __name__ == "__main__":
    main()
