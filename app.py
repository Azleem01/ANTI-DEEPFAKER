"""
app.py
Local Gradio UI for the anti-deepfake image protection tool.

On a machine WITHOUT a GPU:
  - The UI loads and is fully interactive for layout testing.
  - Clicking "Protect" shows a Kaggle redirect message instead of running.

On a machine WITH a GPU:
  - The full protection pipeline runs locally.
  - Models are loaded on first click and cached for subsequent runs.

Launch:  python app.py
"""

import torch
import gradio as gr
import numpy as np
from PIL import Image
from pathlib import Path
import tempfile

HAS_GPU = torch.cuda.is_available()

# Module-level model cache so models survive across Gradio calls
_model_cache = {"vae": None, "clip": None, "device": None}

KAGGLE_URL = "https://www.kaggle.com/"

KAGGLE_MESSAGE = (
    "**No GPU detected on this machine.**\n\n"
    "Protection requires a GPU to run in a reasonable time.  "
    "Please upload your image to the Kaggle notebook and run it there:\n\n"
    f"[Open Kaggle Notebook]({KAGGLE_URL})"
)


# ── Model cache helpers ───────────────────────────────────────────────────

def _get_models(method: str):
    """Load and cache VAE / CLIP models on first call."""
    import protect

    dev = _model_cache["device"] or protect.get_device()
    _model_cache["device"] = dev

    if method in ("vae", "both") and _model_cache["vae"] is None:
        _model_cache["vae"] = protect.load_vae(dev)

    if method in ("clip", "both") and _model_cache["clip"] is None:
        _model_cache["clip"] = protect.load_clip(dev)

    return _model_cache["vae"], _model_cache["clip"]


# ── Gradio handler ────────────────────────────────────────────────────────

def on_protect(image: Image.Image, method: str, strength: str):
    """
    Handler for the Protect button.

    On CPU-only machines: returns a message directing the user to Kaggle.
    On GPU machines: runs the full protect_image pipeline.

    Args:
        image    : PIL image from the upload component.
        method   : "vae", "clip", or "both".
        strength : "low", "medium", or "high".

    Returns:
        Tuple of (status_message, protected_pil, download_path).
    """
    if not HAS_GPU:
        return KAGGLE_MESSAGE, None, None

    if image is None:
        return "Please upload an image first.", None, None

    try:
        import protect

        # Save upload to a temp file (protect_image works with paths)
        with tempfile.NamedTemporaryFile(suffix=".png", delete=False) as f:
            input_path = f.name
        image.save(input_path)

        output_path = str(Path(input_path).with_stem("protected"))

        vae, clip_model = _get_models(method)

        # Use compute_perturbation directly (models already loaded)
        from utils.image_utils import load_image, save_image

        device = _model_cache["device"]
        x_orig = load_image(input_path, device)

        x_protected = protect.compute_perturbation(
            x_orig,
            method=method,
            strength=strength,
            vae=vae,
            clip_model=clip_model,
        )

        save_image(x_protected, output_path)
        protected_pil = Image.open(output_path).convert("RGB")

        delta = (x_protected.float() - x_orig.float()).abs()
        max_p = delta.max().item() * 255
        status = (
            f"Protection complete.\n"
            f"Method: {method} | Strength: {strength}\n"
            f"Max perturbation: {max_p:.1f}/255"
        )
        return status, protected_pil, output_path

    except Exception as e:
        return f"Error: {e}", None, None


def on_diff(original: Image.Image, protected: Image.Image):
    """Generate and return a visual perturbation map."""
    if original is None or protected is None:
        return None

    a = np.array(original.convert("RGB").resize((512, 512)), dtype=np.float32)
    b = np.array(protected.convert("RGB").resize((512, 512)), dtype=np.float32)
    diff = np.clip(np.abs(a - b) * 10, 0, 255).astype(np.uint8)
    return Image.fromarray(diff)


# ── UI layout ─────────────────────────────────────────────────────────────

def build_ui():
    gpu_label = (
        f"GPU detected: {torch.cuda.get_device_name(0)}" if HAS_GPU
        else "No GPU detected — running in preview mode (protection runs on Kaggle)"
    )

    with gr.Blocks(title="Anti-Deepfake Image Protector") as demo:
        gr.Markdown("# Anti-Deepfake Image Protector")
        gr.Markdown(
            "Add imperceptible adversarial noise to your image so that "
            "AI image editors (Stable Diffusion) can no longer manipulate it realistically."
        )
        gr.Markdown(f"**Status:** {gpu_label}")

        with gr.Row():
            # ── Left column: controls ─────────────────────────────────────
            with gr.Column(scale=1):
                upload = gr.Image(
                    label="Upload image to protect",
                    type="pil",
                    height=300,
                )
                method = gr.Dropdown(
                    label="Protection method",
                    choices=["vae", "clip", "both"],
                    value="vae",
                    info=(
                        "vae  = VAE encoder attack (fast, strong)\n"
                        "clip = CLIP encoder attack (semantic disruption)\n"
                        "both = Combined — strongest protection"
                    ),
                )
                strength = gr.Dropdown(
                    label="Protection strength",
                    choices=["low", "medium", "high"],
                    value="medium",
                    info=(
                        "low    = ε=8/255,  50 steps  (~2 min on T4)\n"
                        "medium = ε=16/255, 100 steps (~4 min on T4)\n"
                        "high   = ε=32/255, 200 steps (~8 min on T4)"
                    ),
                )
                protect_btn = gr.Button("Protect Image", variant="primary")
                status_box  = gr.Markdown(label="Status")

            # ── Right column: outputs ─────────────────────────────────────
            with gr.Column(scale=2):
                with gr.Row():
                    original_out  = gr.Image(label="Original",  type="pil", height=300)
                    protected_out = gr.Image(label="Protected", type="pil", height=300)
                diff_out  = gr.Image(label="Perturbation map (×10 amplified)", height=200)
                download  = gr.File(label="Download protected image")

        # ── Event wiring ──────────────────────────────────────────────────
        upload.change(fn=lambda img: img, inputs=upload, outputs=original_out)

        protect_btn.click(
            fn=on_protect,
            inputs=[upload, method, strength],
            outputs=[status_box, protected_out, download],
        )

        protected_out.change(
            fn=on_diff,
            inputs=[upload, protected_out],
            outputs=diff_out,
        )

    return demo


if __name__ == "__main__":
    demo = build_ui()
    demo.launch(server_name="0.0.0.0", server_port=7860, share=False)
