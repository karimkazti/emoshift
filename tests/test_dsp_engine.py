"""Unit tests for the pure-CPU Prosody DSP engine."""

import numpy as np
from emoshift.dsp_engine import transform_waveform_dsp
from emoshift.presets import EMOTION_PRESETS


def test_all_emotions_transform_cleanly():
    sr = 24000
    t = np.linspace(0.0, 1.5, int(sr * 1.5), endpoint=False, dtype=np.float32)
    # Synthetic speech-like harmonic tone
    wave = (0.5 * np.sin(2 * np.pi * 220 * t) + 0.25 * np.sin(2 * np.pi * 440 * t)).astype(np.float32)

    for emotion in EMOTION_PRESETS:
        out = transform_waveform_dsp(wave, sr=sr, emotion=emotion, intensity=1.0)
        assert out.size > 0, f"Empty output for {emotion}"
        assert np.isfinite(out).all(), f"Non-finite values in {emotion}"
        assert float(np.max(np.abs(out))) <= 0.96, f"Clipping detected in {emotion}"


if __name__ == "__main__":
    test_all_emotions_transform_cleanly()
    print("All DSP emotion tests passed!")
