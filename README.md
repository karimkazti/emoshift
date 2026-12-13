# EmoShift

**Open-Source Emotional Voice Shifter for CPU & Low-VRAM GPUs**

Generated an AI voice line (or recorded your own take), got the exact voice identity you wanted, **but the emotion fell flat**? **EmoShift** shifts the emotional delivery of an existing voice clip — *Sad, Angry, Happy, Fearful, Whisper, or Calm* — without re-generating from scratch or needing an expensive GPU.

## Why EmoShift?

- **CPU-First & Low-VRAM Friendly:** Works out of the box on any CPU with the built-in **Prosody DSP Engine**, and upgrades cleanly to **Seed-VC v2** neural emotion/acting transfer on a CPU (offline) or 4–6 GB VRAM GPU.
- **Two Complementary Workflows:**
  1. **Emotion Shift:** Upload a neutral voice clip -> choose an emotion (`sad`, `angry`, `happy`, `fearful`, `whisper`, `calm`) -> shift pacing, pitch, timbre, and emotional delivery.
  2. **Act-to-Character (Direct Performance):** Act out the exact sadness, anger, or trembling breath on your own microphone, and transfer your performance directly onto your AI character's voice.
- **Automatic Long-Audio Chunking:** Splits clips longer than 24 seconds on natural silence pauses and stitches them back with smooth crossfades.

## Architecture

| Mode | Engine | Hardware | Speed | Best For |
| :--- | :--- | :--- | :--- | :--- |
| **Fast CPU** | Built-in Prosody DSP (`librosa` + `scipy`) | Any CPU (0 GB VRAM) | ~1–2s per clip | Instant previews & subtle pacing/tone shifts |
| **Neural Style** | `Seed-VC v2` (`--convert-style True`) | CPU (offline) or 4–6 GB GPU | ~10–45s per clip | True emotional transfer from 5–15s reference clips |
| **Act-to-Character** | `Seed-VC` (`--convert-style False`) | CPU (offline) or 4–6 GB GPU | ~10–45s per clip | Anime/game dubbing — act it yourself, keep character voice |

## Quickstart

### 1. Install Core (Pure CPU — takes ~20 seconds)

```bash
git clone https://github.com/karimkazti/emoshift.git
cd emoshift
python -m venv .venv
# Windows:
.venv\Scripts\activate
# macOS / Linux:
source .venv/bin/activate

pip install -r requirements.txt
python app.py
```

On Windows, you can also double-click **`run.bat`** to set up the virtual environment and launch the WebUI at `http://127.0.0.1:7860`.

### 2. Optional: Enable Neural Mode (Seed-VC v2)

For studio-grade neural emotion transfer and Act-to-Character dubbing:

```bash
python setup_seedvc.py
```

Then drop 5–15 second reference clips into `presets/emotions/` (`sad.wav`, `angry.wav`, etc.) or upload them directly in **Tab 3** of the WebUI.

## CLI Usage

```bash
# Instant CPU shift to Sad
python cli.py mia_neutral.wav -e sad -i 1.0 -o mia_sad.wav

# Neural emotion transfer (Seed-VC v2)
python cli.py mia_neutral.wav --engine seedvc --mode emotion -e sad -o mia_sad_neural.wav

# Act-to-Character (your mic acting -> character voice)
python cli.py my_acted_take.wav --engine seedvc --mode act --target mia_voice_ref.wav -o mia_acted.wav
```

## Roadmap

- [x] Pure-CPU Emotional Prosody DSP Engine (6 presets)
- [x] Silence-aware chunking & crossfade stitching
- [x] Seed-VC v2 Neural Emotion & Act-to-Character wrapper
- [x] Gradio WebUI & CLI
- [ ] Optional Vevo-Style backend plugin
- [ ] Optional Step-Audio-EditX (`int4` / `int8`) high-VRAM plugin
- [ ] Bundled CC0 open-source English emotion reference pack

## License

MIT License — see [LICENSE](LICENSE).
