"""Draw a before/after picture of a recording: how much sound there is at each pitch, over time.

Usage: python before_after.py <before> <after> <picture.png> [start-end seconds]
Both files are set to the same loudness first, so the picture shows what changed, not which one is louder.
"""
import sys
import warnings

warnings.filterwarnings("ignore")
import librosa  # noqa: E402
import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

SR, N, HOP = 48000, 2048, 512


def spec(path, off, dur):
    y, _ = librosa.load(path, sr=SR, mono=True, offset=off, duration=dur)
    y = y / (np.sqrt(np.mean(y ** 2)) + 1e-9)
    return 20 * np.log10(np.abs(librosa.stft(y, n_fft=N, hop_length=HOP)) + 1e-6)


def main():
    before, after, out = sys.argv[1:4]
    off, dur = 0.0, None
    if len(sys.argv) > 4:
        a, b = (float(x) for x in sys.argv[4].split("-"))
        off, dur = a, b - a
    A, B = spec(before, off, dur), spec(after, off, dur)
    top = max(A.max(), B.max())
    fig, ax = plt.subplots(1, 2, figsize=(13, 4.6), sharey=True, facecolor="#0d1117")
    for x, S, title in ((ax[0], A, "Before"), (ax[1], B, "After")):
        x.imshow(S, origin="lower", aspect="auto", cmap="magma", vmin=top - 85, vmax=top,
                 extent=[0, S.shape[1] * HOP / SR, 0, SR / 2000])
        x.set_ylim(0, 16)
        x.set_title(title, color="white", fontsize=18, pad=10)
        x.set_xlabel("seconds", color="#c9d1d9")
        x.tick_params(colors="#c9d1d9")
    ax[0].set_ylabel("pitch (kHz)", color="#c9d1d9")
    plt.tight_layout()
    plt.savefig(out, dpi=110, facecolor=fig.get_facecolor())
    print("saved", out)


if __name__ == "__main__":
    main()
