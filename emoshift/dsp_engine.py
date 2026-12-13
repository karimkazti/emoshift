"""Pure-CPU Emotional Prosody DSP Engine (zero GPU required, instant preview)."""

from pathlib import Path
from typing import Optional
import numpy as np
import librosa
from scipy.signal import butter, sosfiltfilt

from .audio_utils import load_audio_mono, normalize_peak, save_audio
from .presets import EMOTION_PRESETS, EmotionProfile


def _apply_tilt_eq(
    audio: np.ndarray,
    sr: int,
    warmth_db: float,
    brightness_db: float,
) -> np.ndarray:
    """Apply gentle low-mid warmth and high-frequency brightness shaping."""
    out = audio.copy()
    nyquist = sr * 0.5

    if abs(warmth_db) > 0.1 and 450.0 < nyquist:
        sos_low = butter(2, 450.0 / nyquist, btype="lowpass", output="sos")
        low_band = sosfiltfilt(sos_low, out)
        gain = 10.0 ** (warmth_db / 20.0) - 1.0
        out = out + low_band * gain * 0.5

    if abs(brightness_db) > 0.1 and 3200.0 < nyquist:
        sos_high = butter(2, 3200.0 / nyquist, btype="highpass", output="sos")
        high_band = sosfiltfilt(sos_high, out)
        gain = 10.0 ** (brightness_db / 20.0) - 1.0
        out = out + high_band * gain * 0.5

    return out.astype(np.float32)


def _apply_tremolo(audio: np.ndarray, sr: int, hz: float, depth: float) -> np.ndarray:
    """Apply subtle emotional vocal quiver on voiced regions."""
    if hz <= 0.0 or depth <= 0.0:
        return audio
    t = np.arange(len(audio), dtype=np.float32) / float(sr)
    lfo = 1.0 - depth * 0.5 * (1.0 + np.sin(2.0 * np.pi * hz * t))
    return (audio * lfo).astype(np.float32)


def _apply_breath_texture(audio: np.ndarray, sr: int, mix: float) -> np.ndarray:
    """Blend speech-envelope-following airiness for whisper/sad tones."""
    if mix <= 0.0:
        return audio
    rng = np.random.default_rng(42)
    noise = rng.normal(0.0, 1.0, size=len(audio)).astype(np.float32)
    nyquist = sr * 0.5
    sos = butter(2, [1400.0 / nyquist, min(7500.0 / nyquist, 0.95)], btype="bandpass", output="sos")
    airy_noise = sosfiltfilt(sos, noise)

    # Envelope follower so breathiness only occurs while speaking
    env = np.abs(audio)
    win = max(1, int(sr * 0.02))
    kernel = np.ones(win, dtype=np.float32) / float(win)
    smooth_env = np.convolve(env, kernel, mode="same")
    return (audio + airy_noise * smooth_env * mix * 3.0).astype(np.float32)


def _apply_soft_drive(audio: np.ndarray, drive: float) -> np.ndarray:
    """Subtle warm saturation for angry/forceful intensity."""
    if drive <= 1.01:
        return audio
    return (np.tanh(audio * drive) / np.tanh(drive)).astype(np.float32)


def transform_waveform_dsp(
    audio: np.ndarray,
    sr: int,
    emotion: str = "sad",
    intensity: float = 1.0,
    tempo_override: Optional[float] = None,
    pitch_override: Optional[float] = None,
) -> np.ndarray:
    """Apply emotional prosody DSP transformation to a mono float32 waveform."""
    key = emotion.lower().strip()
    if key not in EMOTION_PRESETS:
        raise ValueError(f"Unknown emotion '{emotion}'. Choose from: {list(EMOTION_PRESETS.keys())}")

    profile: EmotionProfile = EMOTION_PRESETS[key]
    intensity = float(np.clip(intensity, 0.0, 1.5))

    # 1. Tempo / pacing adjustment
    rate = tempo_override if tempo_override is not None else 1.0 + (profile.tempo_rate - 1.0) * intensity
    rate = float(np.clip(rate, 0.65, 1.45))
    y = librosa.effects.time_stretch(audio, rate=rate) if abs(rate - 1.0) > 0.01 else audio.copy()

    # 2. Pitch adjustment
    semitones = pitch_override if pitch_override is not None else profile.pitch_semitones * intensity
    semitones = float(np.clip(semitones, -6.0, 6.0))
    if abs(semitones) > 0.05:
        y = librosa.effects.pitch_shift(y, sr=sr, n_steps=semitones)

    # 3. Tonal EQ shaping (warmth + brightness)
    y = _apply_tilt_eq(
        y,
        sr=sr,
        warmth_db=profile.warmth_db * intensity,
        brightness_db=profile.brightness_db * intensity,
    )

    # 4. Vocal tremor & breathiness
    y = _apply_tremolo(y, sr=sr, hz=profile.tremolo_hz, depth=profile.tremolo_depth * intensity)
    y = _apply_breath_texture(y, sr=sr, mix=profile.breath_mix * intensity)

    # 5. Soft saturation for energetic/angry delivery
    drive = 1.0 + (profile.drive - 1.0) * intensity
    y = _apply_soft_drive(y, drive=drive)

    return normalize_peak(y, target_peak=0.95)


def shift_emotion_dsp(
    input_path: str | Path,
    output_path: str | Path,
    emotion: str = "sad",
    intensity: float = 1.0,
    tempo_override: Optional[float] = None,
    pitch_override: Optional[float] = None,
) -> Path:
    """Load an audio file, shift its emotional prosody on CPU, and save to WAV."""
    y, sr = load_audio_mono(input_path, target_sr=24000)
    shifted = transform_waveform_dsp(
        y,
        sr=sr,
        emotion=emotion,
        intensity=intensity,
        tempo_override=tempo_override,
        pitch_override=pitch_override,
    )
    return save_audio(output_path, shifted, sr=sr)
