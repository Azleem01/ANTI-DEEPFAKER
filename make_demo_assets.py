"""
make_demo_assets.py
Generate the REAL before/after demo shown on the landing page.

This must run on a GPU (the free Kaggle T4 tier works). It produces genuine
outputs of this tool — nothing here is faked. Until it is run once, the landing
page shows clearly-labelled PLACEHOLDER panels.

Outputs written to web/assets/demo/:
  original.png            — the input, resized to 512×512
  protected.png           — the adversarially protected copy
  perturbation.png        — amplified (×10) difference map
  sd_edit_original.png    — SD img2img edit of the original (clean)
  sd_edit_protected.png   — SD img2img edit of the protected image (garbled)
  metrics.json            — SSIM / LPIPS / perturbation / protection score

Usage:
  python make_demo_assets.py path/to/sample.jpg
  python make_demo_assets.py path/to/sample.jpg --method vae --strength medium \
      --prompt "a photorealistic portrait"
"""

import argparse
import json
from pathlib import Path

from PIL import Image

import protect
import evaluate
from utils.image_utils import load_image, save_image

REPO_DIR = Path(__file__).resolve().parent
DEMO_DIR = REPO_DIR / "web" / "assets" / "demo"


def main():
    ap = argparse.ArgumentParser(description="Generate real landing-page demo assets.")
    ap.add_argument("input", help="Path to a sample image (use one you own / public-domain)")
    ap.add_argument("--method", default="vae", choices=["vae", "clip", "both"])
    ap.add_argument("--strength", default="medium", choices=["low", "medium", "high"])
    ap.add_argument("--prompt", default="a photorealistic portrait",
                    help="Prompt for the SD img2img proof edit")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    DEMO_DIR.mkdir(parents=True, exist_ok=True)
    device = protect.get_device()
    if device.type == "cpu":
        print("[WARNING] No GPU detected — this will be extremely slow. Use Kaggle's GPU tier.")

    # 1. Original (normalised to the pipeline's 512×512)
    original = Image.open(args.input).convert("RGB").resize((512, 512), Image.LANCZOS)
    original_path = DEMO_DIR / "original.png"
    original.save(original_path)

    # 2. Protect
    print(f"Protecting with method={args.method}, strength={args.strength} ...")
    vae = protect.load_vae(device) if args.method in ("vae", "both") else None
    clip_model = protect.load_clip(device) if args.method in ("clip", "both") else None
    x_orig = load_image(str(original_path), device)
    x_protected = protect.compute_perturbation(
        x_orig, method=args.method, strength=args.strength, vae=vae, clip_model=clip_model
    )
    protected_path = DEMO_DIR / "protected.png"
    save_image(x_protected, str(protected_path))

    # 3. Perturbation map (reuse evaluate.visual_diff's amplify logic via on-disk read)
    import numpy as np
    a = np.array(original, dtype=np.float32)
    b = np.array(Image.open(protected_path).convert("RGB"), dtype=np.float32)
    pert = np.clip(np.abs(a - b) * 10, 0, 255).astype(np.uint8)
    Image.fromarray(pert).save(DEMO_DIR / "perturbation.png")

    # 4. Real SD img2img proof on both + scores
    print("Running SD img2img proof on original and protected ...")
    scores = evaluate.test_protection(
        str(original_path), str(protected_path),
        prompt=args.prompt, seed=args.seed, output_dir=str(DEMO_DIR),
    )
    # test_protection saves sd_output_{original,protected}.png — rename to the
    # names the landing page expects.
    for src, dst in [("sd_output_original.png", "sd_edit_original.png"),
                     ("sd_output_protected.png", "sd_edit_protected.png")]:
        s = DEMO_DIR / src
        if s.exists():
            s.replace(DEMO_DIR / dst)

    # 5. Metrics for the landing page
    meta = {
        "method": args.method,
        "strength": args.strength,
        "prompt": args.prompt,
        "seed": args.seed,
        **scores,
    }
    (DEMO_DIR / "metrics.json").write_text(json.dumps(meta, indent=2))

    print(f"\nDemo assets written to {DEMO_DIR}")
    print("Commit them (web/assets/** is whitelisted in .gitignore) to publish the real demo.")


if __name__ == "__main__":
    main()
