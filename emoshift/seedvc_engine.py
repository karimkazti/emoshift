"""Optional Seed-VC v2 Neural Engine for Studio-Grade Emotion & Acting Transfer."""

import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Optional

from .audio_utils import load_audio_mono, save_audio, split_long_audio, stitch_chunks
from .presets import EMOTION_PRESETS


class SeedVCNotInstalledError(RuntimeError):
    """Raised when the optional Seed-VC backend has not been set up yet."""


class SeedVCEngine:
    """CPU & Low-VRAM GPU wrapper around Plachtaa/seed-vc (v2 style + v1 timbre)."""

    def __init__(self, seedvc_dir: Optional[str | Path] = None) -> None:
        default_dir = Path(__file__).resolve().parent.parent / "backends" / "seed-vc"
        env_dir = os.environ.get("EMOSHIFT_SEEDVC_DIR")
        self.seedvc_dir = Path(seedvc_dir or env_dir or default_dir)

    def is_available(self) -> bool:
        return (self.seedvc_dir / "inference_v2.py").exists() or (self.seedvc_dir / "inference.py").exists()

    def _require_installed(self) -> None:
        if not self.is_available():
            raise SeedVCNotInstalledError(
                "Seed-VC neural backend is not installed yet. "
                "Run `python setup_seedvc.py` once to install it (works on CPU or 4-6GB GPU)."
            )

    def _detect_fp16(self) -> bool:
        try:
            import torch
            return bool(torch.cuda.is_available())
        except Exception:
            return False

    def convert(
        self,
        source_path: str | Path,
        target_reference_path: str | Path,
        output_path: str | Path,
        convert_style: bool = True,
        diffusion_steps: int = 30,
        length_adjust: float = 1.0,
        intelligibility_cfg_rate: float = 0.7,
        similarity_cfg_rate: float = 0.7,
        emotion_hint: Optional[str] = None,
    ) -> Path:
        """Run Seed-VC v2 conversion with automatic silence-aware chunking for long audio.

        Args:
            source_path: Input speech audio to transform (or your acted mic recording).
            target_reference_path: Reference clip providing emotion/style (if convert_style=True)
                or target character timbre (in Act-to-Character mode, convert_style=False).
            output_path: Destination WAV path.
            convert_style: True to transfer style/emotion; False for timbre-only conversion.
            diffusion_steps: 20-30 for fast CPU/low-VRAM, 50 for higher quality.
            length_adjust: >1.0 slows speech (sad), <1.0 speeds up (angry).
            emotion_hint: Optional emotion key to auto-suggest length_adjust if 1.0.
        """
        self._require_installed()

        if emotion_hint and abs(length_adjust - 1.0) < 1e-3:
            key = emotion_hint.lower().strip()
            if key in EMOTION_PRESETS:
                length_adjust = EMOTION_PRESETS[key].length_adjust

        script = self.seedvc_dir / ("inference_v2.py" if (self.seedvc_dir / "inference_v2.py").exists() else "inference.py")
        use_fp16 = self._detect_fp16()

        y, sr = load_audio_mono(source_path, target_sr=24000)
        chunks = split_long_audio(y, sr=sr, max_chunk_sec=24.0)
        processed_chunks = []

        with tempfile.TemporaryDirectory(prefix="emoshift_svc_") as tmp:
            tmp_dir = Path(tmp)
            for idx, chunk in enumerate(chunks):
                chunk_in = save_audio(tmp_dir / f"in_{idx}.wav", chunk, sr=sr)
                chunk_out_dir = tmp_dir / f"out_{idx}"
                chunk_out_dir.mkdir(parents=True, exist_ok=True)

                cmd = [
                    sys.executable,
                    str(script),
                    "--source", str(chunk_in),
                    "--target", str(Path(target_reference_path).resolve()),
                    "--output", str(chunk_out_dir),
                    "--diffusion-steps", str(int(diffusion_steps)),
                    "--length-adjust", f"{length_adjust:.2f}",
                    "--intelligibility-cfg-rate", f"{intelligibility_cfg_rate:.2f}",
                    "--similarity-cfg-rate", f"{similarity_cfg_rate:.2f}",
                    "--fp16", "True" if use_fp16 else "False",
                ]
                if script.name == "inference_v2.py":
                    cmd.extend(["--convert-style", "True" if convert_style else "False"])

                result = subprocess.run(
                    cmd,
                    cwd=str(self.seedvc_dir),
                    capture_output=True,
                    text=True,
                )
                if result.returncode != 0:
                    raise RuntimeError(
                        f"Seed-VC failed on chunk {idx} (exit {result.returncode}):\n"
                        f"{result.stderr.strip() or result.stdout.strip()}"
                    )

                wavs = sorted(chunk_out_dir.glob("*.wav"))
                if not wavs:
                    raise RuntimeError(f"Seed-VC finished without producing a WAV file in {chunk_out_dir}")
                out_y, _ = load_audio_mono(wavs[0], target_sr=sr)
                processed_chunks.append(out_y)

        final_audio = stitch_chunks(processed_chunks, sr=sr)
        return save_audio(output_path, final_audio, sr=sr)
