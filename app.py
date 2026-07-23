"""
app.py
Gradio UI for AntiDeepfaker — adversarial photo protection.

On a machine WITH a GPU:
  - The full protection pipeline runs locally.
  - Optional "Verify" runs a real SD img2img edit on the user's own image.

On a machine WITHOUT a GPU (preview mode):
  - The UI is fully interactive.
  - "Protect" shows the bundled, pre-generated real demo (if present) so the
    tool is convincing without a GPU — clearly labelled as the demo sample,
    never presented as protection of the uploaded file.

`build_ui()` returns the Gradio Blocks so it can be launched standalone
(`python app.py`) or mounted under FastAPI by server.py.
"""

import json
import tempfile
from pathlib import Path

import numpy as np
import gradio as gr
from PIL import Image

try:
    import torch
    HAS_GPU = torch.cuda.is_available()
except Exception:  # torch not installed → UI still runs in preview mode
    torch = None
    HAS_GPU = False

# Module-level model cache so models survive across Gradio calls
_model_cache = {"vae": None, "clip": None, "device": None}

REPO_DIR = Path(__file__).resolve().parent
DEMO_DIR = REPO_DIR / "web" / "assets" / "demo"

# Honest scope banner reused across the app
SCOPE_BADGES_HTML = """
<div class="ad-badges">
  <span class="ad-badge good">✓ Effective vs <b>Stable Diffusion 1.5-class open-source editors</b></span>
  <span class="ad-badge bad">✕ Not effective vs <b>SDXL · FLUX · Midjourney · commercial APIs</b></span>
</div>
"""

NO_GPU_NOTE = (
    "**Preview mode — no GPU detected.** Real protection needs a CUDA GPU "
    "(the free [Kaggle](https://www.kaggle.com/) T4 tier works). Below is the "
    "**bundled demo sample**, not protection of your upload."
)

CUSTOM_CSS = """
.gradio-container { max-width: 1080px !important; }
.ad-badges { display:flex; gap:10px; flex-wrap:wrap; margin:6px 0 2px; }
.ad-badge { font-size:.82rem; font-weight:600; padding:7px 12px; border-radius:9px;
  border:1px solid var(--border-color-primary); }
.ad-badge.good { border-color:#34d39955; }
.ad-badge.bad  { border-color:#f8717155; }
.ad-badge b { font-weight:700; }
#ad-title { margin-bottom:0; }
"""


# ── Demo-asset helpers (preview mode) ──────────────────────────────────────

def _load_demo():
    """Return (protected_pil, perturbation_pil, metrics_dict) from the bundled
    demo, or (None, None, None) if the assets have not been generated yet."""
    prot = DEMO_DIR / "protected.png"
    pert = DEMO_DIR / "perturbation.png"
    meta = DEMO_DIR / "metrics.json"
    if not prot.exists():
        return None, None, None
    protected = Image.open(prot).convert("RGB")
    perturbation = Image.open(pert).convert("RGB") if pert.exists() else None
    metrics = json.loads(meta.read_text()) if meta.exists() else None
    return protected, perturbation, metrics


def _metrics_md(metrics: dict) -> str:
    if not metrics:
        return ""
    ssim = metrics.get("ssim_imperceptibility")
    score = metrics.get("protection_score")
    maxp = metrics.get("max_perturbation_255")
    lines = ["", "**Measured on the demo sample:**"]
    if ssim is not None:
        lines.append(f"- Imperceptibility (SSIM): **{ssim:.3f}** (target > 0.95)")
    if score is not None:
        lines.append(f"- Protection score: **{score * 100:.0f}%**")
    if maxp is not None:
        lines.append(f"- Max perturbation: **{maxp:.0f}/255**")
    return "\n".join(lines)


# ── Model cache helpers ────────────────────────────────────────────────────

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


# ── Handlers ───────────────────────────────────────────────────────────────

def on_protect(image: Image.Image, method: str, strength: str):
    """Protect the uploaded image. Falls back to the bundled demo on no-GPU."""
    if not HAS_GPU:
        protected, perturbation, metrics = _load_demo()
        if protected is None:
            msg = (
                NO_GPU_NOTE
                + "\n\n_(Demo sample not generated yet — run `make_demo_assets.py` "
                "on a GPU to populate it.)_"
            )
            return msg, None, perturbation_placeholder(), None
        return NO_GPU_NOTE + _metrics_md(metrics), protected, perturbation, None

    if image is None:
        return "Please upload an image first.", None, None, None

    try:
        import protect
        from utils.image_utils import load_image, save_image

        with tempfile.NamedTemporaryFile(suffix=".png", delete=False) as f:
            input_path = f.name
        image.save(input_path)
        output_path = str(Path(input_path).with_stem("protected"))

        vae, clip_model = _get_models(method)
        device = _model_cache["device"]
        x_orig = load_image(input_path, device)

        x_protected = protect.compute_perturbation(
            x_orig, method=method, strength=strength, vae=vae, clip_model=clip_model
        )
        save_image(x_protected, output_path)
        protected_pil = Image.open(output_path).convert("RGB")

        delta = (x_protected.float() - x_orig.float()).abs()
        status = (
            f"**Protection complete.**\n\n"
            f"Method: `{method}` · Strength: `{strength}` · "
            f"Max perturbation: **{delta.max().item() * 255:.1f}/255**\n\n"
            f"Download the PNG below and share that instead of the original."
        )
        return status, protected_pil, on_diff(image, protected_pil), output_path

    except Exception as e:  # noqa: BLE001 — surface any pipeline error to the user
        return f"**Error:** {e}", None, None, None


def perturbation_placeholder():
    """A neutral grey image so the perturbation slot isn't a broken box."""
    return Image.new("RGB", (512, 512), (27, 31, 48))


def on_diff(original: Image.Image, protected: Image.Image):
    """Amplified perturbation map (×10) so sub-pixel noise becomes visible."""
    if original is None or protected is None:
        return None
    a = np.array(original.convert("RGB").resize((512, 512)), dtype=np.float32)
    b = np.array(protected.convert("RGB").resize((512, 512)), dtype=np.float32)
    diff = np.clip(np.abs(a - b) * 10, 0, 255).astype(np.uint8)
    return Image.fromarray(diff)


def on_verify(image: Image.Image, method: str, strength: str):
    """
    GPU-only: prove protection on the user's OWN image by running the same SD
    img2img edit on the original and the protected copy and showing both.
    """
    if not HAS_GPU:
        return (
            "Verification runs a full Stable Diffusion edit and needs a GPU. "
            "Run this on Kaggle's free GPU tier.",
            None, None,
        )
    if image is None:
        return "Please upload an image first.", None, None

    try:
        import protect
        import evaluate
        from utils.image_utils import load_image, save_image

        tmp = Path(tempfile.mkdtemp())
        orig_path = str(tmp / "original.png")
        prot_path = str(tmp / "protected.png")
        image.convert("RGB").save(orig_path)

        vae, clip_model = _get_models(method)
        device = _model_cache["device"]
        x_orig = load_image(orig_path, device)
        x_protected = protect.compute_perturbation(
            x_orig, method=method, strength=strength, vae=vae, clip_model=clip_model
        )
        save_image(x_protected, prot_path)

        scores = evaluate.test_protection(orig_path, prot_path, output_dir=str(tmp))
        edit_orig = Image.open(tmp / "sd_output_original.png").convert("RGB")
        edit_prot = Image.open(tmp / "sd_output_protected.png").convert("RGB")

        score = scores.get("protection_score")
        status = "**Verification complete.** Same AI edit, both images:\n\n"
        if score is not None:
            status += f"- Protection score: **{score * 100:.0f}%** (higher = more disruption)\n"
        status += "- The edit of the protected image should look visibly degraded."
        return status, edit_orig, edit_prot

    except Exception as e:  # noqa: BLE001
        return f"**Error:** {e}", None, None


# ── UI layout ──────────────────────────────────────────────────────────────

def build_ui():
    gpu_label = (
        f"✅ GPU detected: {torch.cuda.get_device_name(0)} — live protection enabled."
        if HAS_GPU
        else "🟡 No GPU — preview mode (shows the bundled demo sample)."
    )

    # CSS injected as a <style> block so it applies whether the app is launched
    # standalone or mounted under FastAPI (Gradio 6 ignores the Blocks css= arg).
    with gr.Blocks(title="AntiDeepfaker") as demo:
        gr.HTML(f"<style>{CUSTOM_CSS}</style>")
        gr.Markdown("# 🛡️ AntiDeepfaker", elem_id="ad-title")
        gr.Markdown(
            "Add imperceptible adversarial noise so **open-source Stable Diffusion "
            "1.5-class** editors can't realistically manipulate your photo."
        )
        gr.HTML(SCOPE_BADGES_HTML)
        gr.Markdown(f"**Status:** {gpu_label}")

        with gr.Row():
            with gr.Column(scale=1):
                upload = gr.Image(label="Upload image to protect", type="pil", height=300)
                method = gr.Dropdown(
                    label="Protection method",
                    choices=["vae", "clip", "both"],
                    value="vae",
                    info="vae = VAE attack (fast, default) · clip = semantic · both = strongest",
                )
                strength = gr.Dropdown(
                    label="Protection strength",
                    choices=["low", "medium", "high"],
                    value="medium",
                    info="low: ε8/255·50 steps · medium: ε16/255·100 · high: ε32/255·200 (T4: ~2/4/8 min)",
                )
                protect_btn = gr.Button("🛡️  Protect Image", variant="primary")
                verify_btn = gr.Button("🔬  Verify protection on my image (GPU, slow)")
                status_box = gr.Markdown()

            with gr.Column(scale=2):
                with gr.Row():
                    original_out = gr.Image(label="Original", type="pil", height=300)
                    protected_out = gr.Image(label="Protected", type="pil", height=300)
                diff_out = gr.Image(label="Perturbation map (×10 amplified)", height=220)
                download = gr.File(label="Download protected image")

                with gr.Accordion("Proof: same AI edit on both (GPU only)", open=False):
                    gr.Markdown(
                        "Runs a real Stable Diffusion img2img edit on your original and "
                        "protected image so you can see the protected one break."
                    )
                    with gr.Row():
                        edit_orig_out = gr.Image(label="AI edit of ORIGINAL", type="pil", height=260)
                        edit_prot_out = gr.Image(label="AI edit of PROTECTED", type="pil", height=260)

        gr.Markdown(
            "_Best-effort tool built on PhotoGuard & Glaze. Not a guarantee; a determined "
            "adversary with large or commercial models can still edit your image._"
        )

        # events
        upload.change(fn=lambda img: img, inputs=upload, outputs=original_out)
        protect_btn.click(
            fn=on_protect,
            inputs=[upload, method, strength],
            outputs=[status_box, protected_out, diff_out, download],
        )
        verify_btn.click(
            fn=on_verify,
            inputs=[upload, method, strength],
            outputs=[status_box, edit_orig_out, edit_prot_out],
        )

    return demo


if __name__ == "__main__":
    build_ui().launch(server_name="0.0.0.0", server_port=7860, share=False)
