"""Audio loading, normalization, and silence-aware chunking utilities."""

from pathlib import Path
from typing import List, Tuple
import numpy as np
import soundfile as sf
import librosa


def load_audio_mono(path: str | Path, target_sr: int = 24000) -> Tuple[np.ndarray, int]:
    """Load an audio file as float32 mono at target_sr."""
    y, sr = librosa.load(str(path), sr=target_sr, mono=True)
    return y.astype(np.float32), sr


def save_audio(path: str | Path, audio: np.ndarray, sr: int = 24000) -> Path:
    """Save float32 audio safely with peak limiting to prevent clipping."""
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    cleaned = normalize_peak(audio, target_peak=0.95)
    sf.write(str(out_path), cleaned, sr, subtype="PCM_16")
    return out_path


def normalize_peak(audio: np.ndarray, target_peak: float = 0.95) -> np.ndarray:
    """Normalize audio peak safely without introducing NaNs."""
    if audio.size == 0:
        return audio.astype(np.float32)
    audio = np.nan_to_num(audio, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)
    peak = float(np.max(np.abs(audio)))
    if peak < 1e-7:
        return audio
    return (audio * (target_peak / peak)).astype(np.float32)


def split_long_audio(
    audio: np.ndarray,
    sr: int,
    max_chunk_sec: float = 24.0,
    top_db: int = 28,
) -> List[np.ndarray]:
    """Split audio longer than max_chunk_sec on natural silence boundaries."""
    max_samples = int(max_chunk_sec * sr)
    if len(audio) <= max_samples:
        return [audio]

    intervals = librosa.effects.split(audio, top_db=top_db)
    if len(intervals) == 0:
        return [audio[i : i + max_samples] for i in range(0, len(audio), max_samples)]

    chunks: List[np.ndarray] = []
    current_start = int(intervals[0][0])
    current_end = int(intervals[0][1])

    for start, end in intervals[1:]:
        start, end = int(start), int(end)
        if end - current_start <= max_samples:
            current_end = end
        else:
            chunks.append(audio[current_start:current_end])
            current_start = start
            current_end = end

    chunks.append(audio[current_start:current_end])
    return chunks


def stitch_chunks(chunks: List[np.ndarray], sr: int, crossfade_ms: float = 25.0) -> np.ndarray:
    """Concatenate processed chunks with a smooth linear crossfade."""
    if not chunks:
        return np.zeros(0, dtype=np.float32)
    if len(chunks) == 1:
        return chunks[0].astype(np.float32)

    fade_len = int(sr * (crossfade_ms / 1000.0))
    output = chunks[0].astype(np.float32)

    for nxt in chunks[1:]:
        nxt = nxt.astype(np.float32)
        actual_fade = min(fade_len, len(output) // 4, len(nxt) // 4)
        if actual_fade > 1:
            fade_out = np.linspace(1.0, 0.0, actual_fade, dtype=np.float32)
            fade_in = np.linspace(0.0, 1.0, actual_fade, dtype=np.float32)
            blended = output[-actual_fade:] * fade_out + nxt[:actual_fade] * fade_in
            output = np.concatenate([output[:-actual_fade], blended, nxt[actual_fade:]])
        else:
            output = np.concatenate([output, nxt])

    return output.astype(np.float32)
