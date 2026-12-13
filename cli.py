"""Command-line interface for EmoShift."""

import argparse
from pathlib import Path

from emoshift import EMOTION_PRESETS, SeedVCEngine, list_emotion_references, shift_emotion_dsp


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="emoshift",
        description="EmoShift: Shift the emotion of any voice clip on CPU or low-VRAM GPU.",
    )
    parser.add_argument("input", type=Path, help="Path to the input WAV/MP3/FLAC audio clip.")
    parser.add_argument("-o", "--output", type=Path, required=True, help="Output WAV file path.")
    parser.add_argument(
        "-e", "--emotion",
        choices=list(EMOTION_PRESETS.keys()),
        default="sad",
        help="Target emotion preset (default: sad).",
    )
    parser.add_argument(
        "--engine",
        choices=["dsp", "seedvc"],
        default="dsp",
        help="dsp = instant CPU prosody engine; seedvc = neural Seed-VC v2 transfer.",
    )
    parser.add_argument(
        "--mode",
        choices=["emotion", "act"],
        default="emotion",
        help="For seedvc: 'emotion' transfers style from reference; 'act' transfers your acting to --target voice.",
    )
    parser.add_argument("-i", "--intensity", type=float, default=1.0, help="Intensity for DSP mode (0.2 to 1.5).")
    parser.add_argument("--target", type=Path, default=None, help="Reference WAV for seedvc mode.")
    parser.add_argument("--steps", type=int, default=30, help="Diffusion steps for seedvc (default: 30).")
    parser.add_argument("--length-adjust", type=float, default=1.0, help="Pacing multiplier for seedvc.")
    return parser


def main() -> None:
    args = build_parser().parse_args()
    if args.engine == "dsp":
        out = shift_emotion_dsp(
            input_path=args.input,
            output_path=args.output,
            emotion=args.emotion,
            intensity=args.intensity,
        )
        print(f"Saved DSP emotion-shifted audio ({args.emotion}) -> {out}")
        return

    engine = SeedVCEngine()
    ref = args.target or list_emotion_references().get(args.emotion)
    if not ref:
        raise SystemExit(
            f"No reference WAV provided for '{args.emotion}'. Pass --target <file.wav> or add presets/emotions/{args.emotion}.wav"
        )

    out = engine.convert(
        source_path=args.input,
        target_reference_path=ref,
        output_path=args.output,
        convert_style=(args.mode == "emotion"),
        diffusion_steps=args.steps,
        length_adjust=args.length_adjust,
        emotion_hint=args.emotion if args.mode == "emotion" else None,
    )
    print(f"Saved Seed-VC neural output -> {out}")


if __name__ == "__main__":
    main()
