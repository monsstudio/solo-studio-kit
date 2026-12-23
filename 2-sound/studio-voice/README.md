# studio-voice

Part of [solo-studio-kit](../../README.md). Works by itself: run every command below from this folder.

**Make a laptop or webcam mic sound like the studio recording you wish you had.** Free, open models, one command.

![Before and after: the laptop mic records nothing above 8 kHz; the cleaned version has sound all the way up](docs/before-after.png)

*Eight seconds of speech from a laptop mic, before and after. Brighter means louder. The laptop recorded nothing above 8 kHz; the last step rebuilds it.*

```
python voice/clean_voice.py my-video.mp4 my-video-clean.mp4 --profile my-profile/profile.json --upscale
```

## Ask your AI agent to set it up

Not a coder? Paste this into Claude Code, or any AI agent that can run commands on your computer:

```
Set up studio-voice from https://github.com/monsstudio/solo-studio-kit for me. It's in the folder 2-sound/studio-voice.
1. Clone the repo, go to that folder, and read its README and the scripts in voice/ before running anything.
2. Check what my computer has: Python 3.11, ffmpeg, free disk space, and an NVIDIA GPU. Tell me what's missing and ask before installing anything.
3. Create the venv and install the requirements as the README says. Leave out AudioSR (--upscale) for now: it needs its own environment, a GPU and a 6 GB download.
4. Ask me for a recording of my own voice. Work on a copy, and run clean_voice.py on the first 60 seconds.
5. Make a before/after picture with voice/before_after.py, and tell me where both files are so I can listen.
6. If I like it, offer to make my own voice profile, then to add AudioSR.
If a step fails, show me the error and explain it in plain words before trying a fix.
```

## What it does

In order (every step is saved as a wav so you can A/B it):

| Step | Tool | Why |
|---|---|---|
| 1. Remove room noise | [DeepFilterNet3](https://github.com/Rikorose/DeepFilterNet) | Fans, AC, street. Capped at 18 dB so your voice doesn't sound processed. |
| 2. Lower the ums | [faster-whisper](https://github.com/SYSTRAN/faster-whisper) + `fillers.py` | Turns "um / uh" down 20 dB instead of cutting them. Cutting sounds like a bad connection. |
| 3. Match your tone | `learn_profile.py` | An EQ learned from **you**: the same words read on your home mic and in a recording you love. |
| 4. Rebuild the top end | [AudioSR](https://github.com/haoheliu/versatile_audio_super_resolution) (optional) | Many laptop mics record nothing above 8 kHz. AudioSR regenerates that "air". |
| 5. Loudness | ffmpeg `loudnorm` | -14 LUFS, the level YouTube, X and TikTok play at. |

## What we measured

From our own test, a laptop mic matched to a better-mic recording of the same person reading the same 252 seconds of text:

- **Tone:** before the profile the laptop was off by up to 12 dB between 100 Hz and 8 kHz. After it, every band from 125 Hz to 8 kHz is within **±0.9 dB**.
- **Top end:** the laptop recorded **-40 dB** above 8 kHz (basically nothing). AudioSR rebuilds it without adding hiss: quiet parts stay about 43 dB below speech before and after.
- **Speed** (laptop RTX 5080): 60 s of audio takes about 2 minutes with every step on, under 30 s without `--upscale`. The first `--upscale` run after a restart is slower while the model loads: 24 s of audio once took us over 4 minutes.

## Recording tips (these matter more than any software)

Things a radio studio taught us:

1. **Mic close and slightly below your mouth**, a hand-width away. Distance is the biggest difference between "studio" and "room".
2. **Small, soft room.** Curtains, a couch and a bookshelf beat an empty office. Bare walls make echo no plugin fully removes.
3. **Don't move around or touch the desk.** Taps and bumps land right in the mic.
4. **Keep the level out of the red.** Clipping can't be repaired.
5. **Turn off the noise gate** in OBS/Zoom if you can, and let step 1 handle noise. A gate chops word endings.

## Install

Needs Python 3.11, [ffmpeg](https://ffmpeg.org/download.html) on your PATH, and ideally an NVIDIA GPU (everything except AudioSR also runs on CPU, just slower).

```
git clone https://github.com/monsstudio/solo-studio-kit.git
cd solo-studio-kit/2-sound/studio-voice
python -m venv venv
venv\Scripts\activate            # macOS/Linux: source venv/bin/activate
pip install torch==2.8.0 torchaudio==2.8.0 --index-url https://download.pytorch.org/whl/cu128   # CPU only: drop --index-url
pip install -r requirements.txt
```

AudioSR pins older libraries, so give it **its own environment**:

```
python -m venv audiosr-venv
audiosr-venv\Scripts\activate
pip install torch==2.8.0 torchaudio==2.8.0 --index-url https://download.pytorch.org/whl/cu128
pip install audiosr==0.0.7 "numpy<2" matplotlib
```

The first run downloads the AudioSR model (about 6 GB). `upscale.py` already patches the old numpy names AudioSR still uses.

Then tell `clean_voice.py` where it is: `set AUDIOSR_PYTHON=C:\path\to\audiosr-venv\Scripts\python.exe` (macOS/Linux: `export AUDIOSR_PYTHON=...`).

## Make your profile (once per mic and room, about 10 minutes)

1. Pick a **reference**: any clean recording of **your own voice** you like (a podcast you were on, a studio session, a good-mic take).
2. Get its transcript (or run `python voice/stt.py`; YouTube auto-captions also work) and **read the same words** on your home setup. A few minutes is plenty; order and skipped lines don't matter.
3. Run:
   ```
   python voice/learn_profile.py reference.mp3 home-take.mp4 my-profile
   ```
   You get `profile.json`, a before/after chart `compare.png`, and `listen.wav` (reference, home, home + profile, 20 s each).

Only identical phrases are compared, so the profile captures your mic and room, not differences in what you said.

## Other tools

```
python voice/measure.py chart.png "Studio=studio.wav" "Home=home.wav@10-70"   # tone chart, any number of files
python voice/before_after.py before.wav after.wav picture.png [start-end]     # the picture at the top of this page
python voice/denoise.py in.wav out.wav [max_dB]                              # noise removal only
python voice/fillers.py in.wav out.wav [-20]                                 # um/uh lowering only
python voice/upscale.py in.wav out.wav                                       # AudioSR only (in its env)
```

## Honest limits

- **Ums:** it catches most, not all, and very short ones barely change. It only lowers an um when the words around it check out, so real words are left alone. English only for now.
- The profile matches **tone**, not the room. Heavy echo needs a better room or a mic closer to you.
- AudioSR **invents** the top end from what it learned. On voice it sounds natural; check music or sound effects by ear.
- Use reference recordings of **your own voice** that you have the right to use.

## Credits and license

Our code is MIT (see LICENSE). This folder contains no code or models from the projects below: you install them yourself, and each keeps its own license.

| Project | Used for | License |
|---|---|---|
| [DeepFilterNet](https://github.com/Rikorose/DeepFilterNet) | noise removal | MIT or Apache-2.0 |
| [faster-whisper](https://github.com/SYSTRAN/faster-whisper) and [OpenAI Whisper](https://github.com/openai/whisper) models | speech to text | MIT |
| [AudioSR](https://github.com/haoheliu/versatile_audio_super_resolution) | rebuilding the top end | MIT (code), Apache-2.0 (model page) |
| [FFmpeg](https://ffmpeg.org) | EQ, compression, loudness | LGPL or GPL, depending on your build |
| [PyTorch](https://github.com/pytorch/pytorch) | running the models | BSD-style |
| [librosa](https://github.com/librosa/librosa) | audio analysis | ISC |
| [python-soundfile](https://github.com/bastibe/python-soundfile) | reading and writing audio | BSD-3-Clause |
| [NumPy](https://github.com/numpy/numpy) | the math | BSD-3-Clause |
| [Matplotlib](https://github.com/matplotlib/matplotlib) | charts | Matplotlib license (BSD-compatible) |

Not affiliated with any of these projects.

Built by the team behind EtherFantasy while making our own dev videos at home.
