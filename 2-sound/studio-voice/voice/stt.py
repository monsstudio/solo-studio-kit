"""Speech-to-text with word times (faster-whisper), GPU if it works, otherwise CPU.
Usage: python stt.py <audio or video>   (prints the transcript, e.g. to read back for learn_profile.py)
"""
from functools import lru_cache

import numpy as np


@lru_cache(maxsize=1)
def load_whisper():
    # Import torch first: on Windows its CUDA 12 libraries (cublas64_12.dll) are what faster-whisper needs on the GPU.
    try:
        import torch  # noqa: F401
    except ImportError:
        pass
    from faster_whisper import WhisperModel
    try:
        m = WhisperModel("large-v3", device="cuda", compute_type="float16")
        list(m.transcribe(np.zeros(16000, np.float32), language="en")[0])  # the GPU only fails on first use
        return m
    except Exception as e:
        print(f"(GPU speech recognition unavailable: {str(e)[:80]}; using CPU, slower)")
        return WhisperModel("medium", device="cpu", compute_type="int8")


def words(path, prompt=None):
    m = load_whisper()
    segs, _ = m.transcribe(str(path), word_timestamps=True, vad_filter=True, condition_on_previous_text=False,
                           initial_prompt=prompt)
    return [{"w": w.word.strip(), "s": w.start, "e": w.end} for s in segs for w in s.words]


if __name__ == "__main__":
    import sys
    ws = words(sys.argv[1])
    print(" ".join(w["w"] for w in ws))
