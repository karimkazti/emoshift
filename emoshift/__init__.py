"""EmoShift - Open-Source Emotional Voice Shifter for CPU & Low-VRAM GPUs."""

__version__ = "0.1.0"

from .presets import EMOTION_PRESETS, list_emotion_references
from .dsp_engine import shift_emotion_dsp
from .seedvc_engine import SeedVCEngine

__all__ = [
    "__version__",
    "EMOTION_PRESETS",
    "list_emotion_references",
    "shift_emotion_dsp",
    "SeedVCEngine",
]
