"""
evaluate.py
Testing and evaluation for adversarially protected images.

test_protection  — runs both images through SD img2img, measures disruption
visual_diff      — generates amplified perturbation map + side-by-side comparison

Requires GPU to run the SD img2img pipeline.
SSIM / visual_diff work on CPU.
"""

import torch
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from pathlib import Path

from utils.image_utils import load_image, save_image
from utils.metrics import ssim_score, lpips_score, protection_report


_SD_MODEL_ID    = "runwayml/stable-diffusion-v1-5"
_DEFAULT_PROMPT = "a photorealistic portrait"
_DEFAULT_SEED   = 42
_IMG2IMG_STRENGTH = 0.8   # how strongly SD edits the image (0 = no edit, 1 = full redraw)


# ── SD pipeline loader ────────────────────────────────────────────────────

def _load_img2img(device: torch.device):
    """Load the SD img2img pipeline for evaluation. Cached after first call."""
    from diffusers import StableDiffusionImg2ImgPipeline

    dtype = torch.float16 if device.type == "cuda" else torch.float32
    pipe = StableDiffusionImg2ImgPipeline.from_pretrained(
        _SD_MODEL_ID,
        torch_dtype=dtype,
        safety_checker=None,
    ).to(device)
    pipe.set_progress_bar_config(desc="SD img2img", leave=False)
    return pipe


def _run_sd(pipe, pil_image: Image.Image, prompt: str, seed: int) -> Image.Image:
    """Run SD img2img on a PIL image; returns the generated PIL image."""
    generator = torch.Generator(device=pipe.device).manual_seed(seed)
    result = pipe(
        prompt=prompt,
        image=pil_image,
        strength=_IMG2IMG_STRENGTH,
        guidance_scale=7.5,
        num_inference_steps=50,
        generator=generator,
    )
    return result.images[0]


# ── Public API ────────────────────────────────────────────────────────────

def test_protection(
    original_path: str,
    protected_path: str,
    prompt: str = _DEFAULT_PROMPT,
    seed: int = _DEFAULT_SEED,
    output_dir: str = None,
) -> dict:
    """
    Measure how effectively the protected image disrupts SD img2img editing.

    Runs both the original and protected images through SD img2img with the
    same prompt and seed, then compares:
      - SSIM / LPIPS of (original, protected) → imperceptibility
      - SSIM / LPIPS of (SD_orig_output, SD_protected_output) → protection

    Args:
        original_path  : Path to the unmodified image.
        protected_path : Path to the adversarially protected image.
        prompt         : Text prompt used for img2img editing.
        seed           : RNG seed for reproducible SD output.
        output_dir     : If set, saves SD outputs and comparison images here.

    Returns:
        dict of scores from protection_report().
    """
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cpu":
        print("[WARNING] No GPU — SD inference will be very slow.")

    original  = Image.open(original_path).convert("RGB").resize((512, 512), Image.LANCZOS)
    protected = Image.open(protected_path).convert("RGB").resize((512, 512), Image.LANCZOS)

    print(f"Loading SD img2img pipeline ...")
    pipe = _load_img2img(device)

    print(f"Running SD on original  (prompt='{prompt}', seed={seed}) ...")
    out_original  = _run_sd(pipe, original,  prompt, seed)

    print(f"Running SD on protected (prompt='{prompt}', seed={seed}) ...")
    out_protected = _run_sd(pipe, protected, prompt, seed)

    if output_dir is not None:
        Path(output_dir).mkdir(parents=True, exist_ok=True)
        out_original.save(f"{output_dir}/sd_output_original.png")
        out_protected.save(f"{output_dir}/sd_output_protected.png")
        print(f"SD outputs saved to {output_dir}/")

    scores = protection_report(original, protected, out_original, out_protected)
    return scores


def visual_diff(
    original_path: str,
    protected_path: str,
    output_path: str = None,
    amplify: int = 10,
) -> Image.Image:
    """
    Generate an amplified perturbation map and a 3-panel side-by-side comparison.

    Panels: [Original] | [Protected] | [Perturbation ×{amplify}]

    The perturbation panel is amplified so sub-pixel differences become visible.
    At 1× the protected image is visually indistinguishable from the original.

    Args:
        original_path  : Path to the unmodified image.
        protected_path : Path to the adversarially protected image.
        output_path    : Where to save the comparison PNG (optional).
        amplify        : How many times to amplify the difference map.

    Returns:
        PIL Image of the 3-panel comparison.
    """
    original  = Image.open(original_path).convert("RGB").resize((512, 512), Image.LANCZOS)
    protected = Image.open(protected_path).convert("RGB").resize((512, 512), Image.LANCZOS)

    a = np.array(original,  dtype=np.float32)
    b = np.array(protected, dtype=np.float32)

    delta = np.abs(a - b)
    max_delta = delta.max()
    mean_delta = delta.mean()

    # Amplify the difference map and clip to [0, 255]
    diff_amp = np.clip(delta * amplify, 0, 255).astype(np.uint8)
    diff_pil = Image.fromarray(diff_amp)

    # Build 3-panel image with labelled columns
    panel_w, panel_h = 512, 512
    label_h = 30
    total_w = panel_w * 3
    total_h = panel_h + label_h

    canvas = Image.new("RGB", (total_w, total_h), color=(20, 20, 20))
    canvas.paste(original,  (0,         label_h))
    canvas.paste(protected, (panel_w,   label_h))
    canvas.paste(diff_pil,  (panel_w*2, label_h))

    draw = ImageDraw.Draw(canvas)
    labels = ["Original", "Protected", f"Perturbation ×{amplify}"]
    for i, label in enumerate(labels):
        draw.text((panel_w * i + panel_w // 2, 6), label,
                  fill=(255, 255, 255), anchor="mt")

    print(f"Max perturbation  : {max_delta:.1f} / 255")
    print(f"Mean perturbation : {mean_delta:.2f} / 255")
    ssim = ssim_score(original, protected)
    print(f"SSIM (imperceptibility): {ssim:.4f}  {'PASS' if ssim > 0.95 else 'FAIL'} (target > 0.95)")

    if output_path is not None:
        Path(output_path).parent.mkdir(parents=True, exist_ok=True)
        canvas.save(output_path, format="PNG")
        print(f"Comparison image saved to: {output_path}")

    return canvas


# ── CLI entry point ───────────────────────────────────────────────────────

if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Evaluate image protection.")
    sub = parser.add_subparsers(dest="command")

    p_test = sub.add_parser("test", help="Run SD img2img and score protection")
    p_test.add_argument("original")
    p_test.add_argument("protected")
    p_test.add_argument("--prompt",     default=_DEFAULT_PROMPT)
    p_test.add_argument("--seed",       type=int, default=_DEFAULT_SEED)
    p_test.add_argument("--output-dir", default="results")

    p_diff = sub.add_parser("diff", help="Generate visual perturbation map")
    p_diff.add_argument("original")
    p_diff.add_argument("protected")
    p_diff.add_argument("--output",  default="visual_diff.png")
    p_diff.add_argument("--amplify", type=int, default=10)

    args = parser.parse_args()

    if args.command == "test":
        test_protection(args.original, args.protected,
                        prompt=args.prompt, seed=args.seed,
                        output_dir=args.output_dir)
    elif args.command == "diff":
        visual_diff(args.original, args.protected,
                    output_path=args.output, amplify=args.amplify)
    else:
        parser.print_help()
