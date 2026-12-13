"""Emotion definitions and reference clip discovery for EmoShift."""

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Optional


@dataclass(frozen=True)
class EmotionProfile:
    """Acoustic profile used by the CPU DSP engine and UI hints."""

    key: str
    label: str
    description: str
    tempo_rate: float          # <1.0 slower, >1.0 faster
    pitch_semitones: float     # semitone shift
    tremolo_hz: float          # subtle vocal quiver frequency (0 = off)
    tremolo_depth: float       # 0.0 to 0.25
    brightness_db: float       # high-shelf EQ tilt in dB
    warmth_db: float           # low-mid EQ tilt in dB
    drive: float               # soft saturation for intensity (1.0 = clean)
    breath_mix: float          # subtle whisper breathiness (0.0 = off)
    length_adjust: float       # Seed-VC v2 length_adjust hint (>1 slower, <1 faster)


EMOTION_PRESETS: Dict[str, EmotionProfile] = {
    "sad": EmotionProfile(
        key="sad",
        label="Sad / Heartbroken",
        description="Slower pacing, softer highs, slight downward pitch, and gentle vocal tremor.",
        tempo_rate=0.87,
        pitch_semitones=-1.4,
        tremolo_hz=4.8,
        tremolo_depth=0.09,
        brightness_db=-4.5,
        warmth_db=2.0,
        drive=1.0,
        breath_mix=0.015,
        length_adjust=1.15,
    ),
    "angry": EmotionProfile(
        key="angry",
        label="Angry / Tense",
        description="Faster forceful pacing, punchy upper-mids, crisp dynamics, and slight grit.",
        tempo_rate=1.13,
        pitch_semitones=1.1,
        tremolo_hz=0.0,
        tremolo_depth=0.0,
        brightness_db=4.0,
        warmth_db=1.5,
        drive=1.55,
        breath_mix=0.0,
        length_adjust=0.88,
    ),
    "happy": EmotionProfile(
        key="happy",
        label="Happy / Upbeat",
        description="Brighter tone, lively tempo, and lifted pitch contour.",
        tempo_rate=1.09,
        pitch_semitones=1.8,
        tremolo_hz=0.0,
        tremolo_depth=0.0,
        brightness_db=3.5,
        warmth_db=-0.5,
        drive=1.05,
        breath_mix=0.0,
        length_adjust=0.92,
    ),
    "fearful": EmotionProfile(
        key="fearful",
        label="Fearful / Anxious",
        description="Slightly rushed, higher tense pitch, and noticeable nervous quiver.",
        tempo_rate=1.08,
        pitch_semitones=2.1,
        tremolo_hz=6.5,
        tremolo_depth=0.14,
        brightness_db=1.5,
        warmth_db=-3.0,
        drive=1.0,
        breath_mix=0.025,
        length_adjust=0.94,
    ),
    "whisper": EmotionProfile(
        key="whisper",
        label="Whisper / Secretive",
        description="Intimate, hushed delivery with reduced low-end and airy breath texture.",
        tempo_rate=0.91,
        pitch_semitones=-0.6,
        tremolo_hz=0.0,
        tremolo_depth=0.0,
        brightness_db=2.5,
        warmth_db=-7.5,
        drive=1.0,
        breath_mix=0.07,
        length_adjust=1.08,
    ),
    "calm": EmotionProfile(
        key="calm",
        label="Calm / Composed",
        description="Steady unhurried delivery with warm, smooth tonal balance.",
        tempo_rate=0.94,
        pitch_semitones=-0.7,
        tremolo_hz=0.0,
        tremolo_depth=0.0,
        brightness_db=-2.0,
        warmth_db=2.5,
        drive=1.0,
        breath_mix=0.0,
        length_adjust=1.05,
    ),
}


def get_presets_dir() -> Path:
    return Path(__file__).resolve().parent.parent / "presets" / "emotions"


def list_emotion_references(presets_dir: Optional[Path] = None) -> Dict[str, Path]:
    """Return a mapping of emotion key -> WAV/FLAC/MP3 reference clip path."""
    folder = presets_dir or get_presets_dir()
    refs: Dict[str, Path] = {}
    if not folder.exists():
        return refs
    for ext in ("*.wav", "*.flac", "*.mp3", "*.ogg"):
        for file_path in sorted(folder.glob(ext)):
            key = file_path.stem.lower()
            refs[key] = file_path
    return refs
