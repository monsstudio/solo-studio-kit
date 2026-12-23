# solo-studio-kit

**Make videos and game content like a studio, on your own.** Free tools, one folder per step.

![Before and after: a laptop mic records nothing above 8 kHz; after studio-voice there is sound all the way up](2-sound/studio-voice/docs/before-after.png)

*The same eight seconds from a laptop mic, before and after [studio-voice](2-sound/studio-voice). Brighter means louder.*

## What do you want to do?

The folders follow the order you make something in.

| I want to... | Go to | What you get |
|---|---|---|
| record myself or my game | `1-record` | Coming: a one-click recording setup, and a webcam-driven 3D avatar |
| **sound better** | **[2-sound](2-sound/studio-voice)** | **Ready: studio-voice makes a laptop or webcam mic sound like a studio recording** |
| cut a long recording into clips | `3-edit` | Coming: one long talk in, short captioned clips out |
| add captions people can read | `4-captions` | Coming: captions that say what you meant, without the ums |
| make characters and pictures that match | `5-art` | Coming here. Ready now in their own repos: [221 creature stickers](https://github.com/monsstudio/stickers), [symbols and hex wallpapers](https://github.com/monsstudio/patterns), and [image restyling](https://github.com/blockchainsuperheroes/imgen-api) |
| get it seen | `6-publish` | Coming: titles, thumbnails and an upload checklist |

Each tool works by itself. Take one and ignore the rest.

## Ask your AI agent

You don't need to code. Paste this into Claude Code, or any AI agent that can run commands on your computer:

```
Help me use https://github.com/monsstudio/solo-studio-kit.
1. Clone it and read the top README. Ask me what I want to make, then pick the one tool that fits. If that tool is marked "Coming", tell me so instead of building your own version.
2. Read that tool's README and scripts before running anything.
3. Check what my computer already has. Tell me what's missing, how big each download is, and ask before installing anything.
4. Set the tool up inside its own folder and run it on a copy of my file, never the original.
5. Show me the result next to the original and tell me where both files are.
If a step fails, show me the error and explain it in plain words before trying a fix.
```

Each tool's README has its own, more exact prompt.

## Start here: studio-voice

Needs Python 3.11 and [ffmpeg](https://ffmpeg.org/download.html). An NVIDIA GPU makes it faster but isn't required.

```
git clone https://github.com/monsstudio/solo-studio-kit.git
cd solo-studio-kit/2-sound/studio-voice
python -m venv venv
venv\Scripts\activate            # macOS/Linux: source venv/bin/activate
pip install torch==2.8.0 torchaudio==2.8.0 --index-url https://download.pytorch.org/whl/cu128   # CPU only: drop --index-url
pip install -r requirements.txt
python voice/clean_voice.py my-video.mp4 my-video-clean.mp4
```

That removes the room noise, turns down the ums and sets the loudness. The [full guide](2-sound/studio-voice) adds a profile of your own voice and rebuilds the high sounds a laptop mic misses.

## Credits and licenses

Our code is MIT (see [LICENSE](LICENSE)). Each tool's README lists the open projects it builds on and their licenses. The stickers and patterns are CC BY 4.0: credit "Mons Studio / EtherFantasy".

This is part of how we build [EtherFantasy: Awakening](https://launcher.pentagon.games) with a tiny team.

[Mons Studio by Pentagon Games](https://pentagon.games)
