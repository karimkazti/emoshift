"""EmoShift Gradio WebUI - Emotional Voice Shifter for CPU & Low-VRAM GPUs."""

import inspect
import shutil
import time
from pathlib import Path
import gradio as gr

from emoshift import EMOTION_PRESETS, SeedVCEngine, list_emotion_references, shift_emotion_dsp
from emoshift.presets import get_presets_dir

OUTPUT_DIR = Path(__file__).resolve().parent / "outputs"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

seedvc = SeedVCEngine()
EMOTION_CHOICES = [(f"{p.label} ({k})", k) for k, p in EMOTION_PRESETS.items()]


def run_emotion_shift(
    audio_path: str | None,
    emotion: str,
    engine: str,
    intensity: float,
    custom_ref_path: str | None,
    diffusion_steps: int,
):
    if not audio_path:
        return None, "Please upload an input audio clip first."

    ts = int(time.time())
    out_path = OUTPUT_DIR / f"emoshift_{emotion}_{ts}.wav"

    try:
        if engine == "Fast CPU (Prosody DSP)":
            shift_emotion_dsp(
                input_path=audio_path,
                output_path=out_path,
                emotion=emotion,
                intensity=intensity,
            )
            return str(out_path), f"Shifted to '{emotion}' on CPU (DSP) in instant mode -> {out_path.name}"

        # Neural Seed-VC v2 mode
        refs = list_emotion_references()
        ref_file = Path(custom_ref_path) if custom_ref_path else refs.get(emotion)
        if not ref_file or not ref_file.exists():
            return None, (
                f"No emotion reference clip found for '{emotion}'. "
                "Upload a 5-15s Reference Emotion Clip below, or drop a WAV file into presets/emotions/"
                f"{emotion}.wav."
            )

        seedvc.convert(
            source_path=audio_path,
            target_reference_path=ref_file,
            output_path=out_path,
            convert_style=True,
            diffusion_steps=diffusion_steps,
            emotion_hint=emotion,
        )
        return str(out_path), f"Neural emotion transfer ('{emotion}') complete -> {out_path.name}"
    except Exception as exc:
        return None, f"Error: {exc}"


def run_act_to_character(
    acted_audio: str | None,
    character_voice_ref: str | None,
    diffusion_steps: int,
    length_adjust: float,
):
    if not acted_audio or not character_voice_ref:
        return None, "Please provide BOTH your acted voice recording and the target character voice reference."

    ts = int(time.time())
    out_path = OUTPUT_DIR / f"acted_transfer_{ts}.wav"
    try:
        seedvc.convert(
            source_path=acted_audio,
            target_reference_path=character_voice_ref,
            output_path=out_path,
            convert_style=False,
            diffusion_steps=diffusion_steps,
            length_adjust=length_adjust,
        )
        return str(out_path), f"Converted your acting into target character voice -> {out_path.name}"
    except Exception as exc:
        return None, f"Error: {exc}"


def save_emotion_preset(emotion_key: str, ref_audio: str | None) -> str:
    if not ref_audio:
        return "Please upload a 5-15 second reference clip first."
    dest = get_presets_dir() / f"{emotion_key}.wav"
    dest.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(ref_audio, dest)
    return f"Saved reference clip for '{emotion_key}' -> {dest.name}"


def format_preset_status() -> str:
    refs = list_emotion_references()
    lines = []
    for key, profile in EMOTION_PRESETS.items():
        status = f"Ready ({refs[key].name})" if key in refs else "Not set (optional for Seed-VC neural mode)"
        lines.append(f"- **{profile.label}** (`{key}`): {status}")
    return "\n".join(lines)


with gr.Blocks(title="EmoShift — Emotional Voice Shifter") as demo:
    gr.Markdown(
        "# EmoShift\n"
        "Open-source **Emotional Voice Shifter** for AI voices & recordings — designed for **CPU & low-VRAM GPUs**.\n"
        f"Neural Backend (Seed-VC v2): **{'Installed' if seedvc.is_available() else 'Not installed (run python setup_seedvc.py)'}**"
    )

    with gr.Tab("1. Emotion Shift"):
        with gr.Row():
            with gr.Column():
                in_audio = gr.Audio(label="Input Audio (Neutral / AI Voice Clip)", type="filepath")
                emotion_dd = gr.Dropdown(label="Target Emotion", choices=EMOTION_CHOICES, value="sad")
                engine_radio = gr.Radio(
                    label="Engine",
                    choices=["Fast CPU (Prosody DSP)", "Neural Style Transfer (Seed-VC v2)"],
                    value="Fast CPU (Prosody DSP)",
                )
                intensity_sl = gr.Slider(0.2, 1.5, value=1.0, step=0.05, label="Emotion Intensity (CPU DSP)")
                with gr.Accordion("Neural Mode Options (Seed-VC v2)", open=False):
                    custom_ref = gr.Audio(label="Optional Custom Emotion Reference Clip (5-15s)", type="filepath")
                    steps_sl = gr.Slider(15, 60, value=30, step=5, label="Diffusion Steps (20-30 = faster on CPU/low-VRAM)")
                shift_btn = gr.Button("Shift Emotion", variant="primary")
            with gr.Column():
                out_audio = gr.Audio(label="Shifted Output", type="filepath")
                status_box = gr.Textbox(label="Status", interactive=False)

        shift_btn.click(
            fn=run_emotion_shift,
            inputs=[in_audio, emotion_dd, engine_radio, intensity_sl, custom_ref, steps_sl],
            outputs=[out_audio, status_box],
        )

    with gr.Tab("2. Act-to-Character (Direct Performance)"):
        gr.Markdown(
            "Record the exact emotion yourself (sad, angry, whispering, trembling) and convert it into your "
            "AI character's voice (e.g., Mia or Tsaki) using **Seed-VC**."
        )
        with gr.Row():
            with gr.Column():
                acted_in = gr.Audio(label="Your Acted Recording (Mic or Upload)", sources=["microphone", "upload"], type="filepath")
                char_ref = gr.Audio(label="Target Character Voice Reference (5-20s clean clip)", type="filepath")
                act_steps = gr.Slider(15, 60, value=30, step=5, label="Diffusion Steps")
                act_len = gr.Slider(0.75, 1.3, value=1.0, step=0.05, label="Length Adjust (>1 slower, <1 faster)")
                act_btn = gr.Button("Transfer Acting to Character Voice", variant="primary")
            with gr.Column():
                act_out = gr.Audio(label="Character Performance Output", type="filepath")
                act_status = gr.Textbox(label="Status", interactive=False)

        act_btn.click(
            fn=run_act_to_character,
            inputs=[acted_in, char_ref, act_steps, act_len],
            outputs=[act_out, act_status],
        )

    with gr.Tab("3. Emotion Reference Library"):
        preset_md = gr.Markdown(format_preset_status())
        with gr.Row():
            preset_key = gr.Dropdown(label="Emotion Slot", choices=EMOTION_CHOICES, value="sad")
            preset_file = gr.Audio(label="Upload Reference WAV (5-15s)", type="filepath")
        save_preset_btn = gr.Button("Save Reference Clip")
        preset_msg = gr.Textbox(label="Result", interactive=False)
        save_preset_btn.click(fn=save_emotion_preset, inputs=[preset_key, preset_file], outputs=preset_msg).then(
            fn=format_preset_status, outputs=preset_md
        )


def launch_app(share: bool = False, server_name: str = "127.0.0.1", server_port: int = 7860) -> None:
    kwargs = {"share": share}
    if not share:
        kwargs["server_name"] = server_name
        kwargs["server_port"] = server_port
    if "theme" in inspect.signature(demo.launch).parameters:
        kwargs["theme"] = gr.themes.Soft()
    demo.launch(**kwargs)


if __name__ == "__main__":
    launch_app()
