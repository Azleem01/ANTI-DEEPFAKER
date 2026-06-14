"""
protect.py
Core adversarial image protection logic.

Attack methods
  vae  — PGD against SD v1.5 VAE encoder (PhotoGuard-style)
  clip — PGD against CLIP ViT-L/14 image encoder (Glaze-style)
  both — Combined VAE + CLIP attack for maximum protection

All heavy computation requires a GPU.  The code auto-detects the device
and falls back to CPU, but CPU runs are impractically slow (hours vs minutes).

Pixel perturbations are bounded by an L-inf epsilon ball and are applied
entirely in pixel space [0, 1] — the latent/embedding space is only used
to compute the loss and its gradient.
"""

import torch
import torch.nn.functional as F
import numpy as np
from PIL import Image
from pathlib import Path
from tqdm import tqdm


# ── Strength presets ──────────────────────────────────────────────────────
#
# epsilon   : max per-pixel change (L-inf bound, in [0,1] scale)
# step_size : PGD step size per iteration
# num_steps : number of PGD iterations
#
# Rule of thumb: step_size ≈ epsilon / 8  gives good convergence without
# overshooting.  num_steps trades compute for protection strength.

PRESETS = {
    "low":    {"epsilon": 8  / 255, "step_size": 0.5 / 255, "num_steps": 50},
    "medium": {"epsilon": 16 / 255, "step_size": 1.0 / 255, "num_steps": 100},
    "high":   {"epsilon": 32 / 255, "step_size": 2.0 / 255, "num_steps": 200},
}

_SD_MODEL_ID   = "runwayml/stable-diffusion-v1-5"
_CLIP_MODEL_ID = "openai/clip-vit-large-patch14"

# CLIP preprocessing constants (from the original OpenAI release)
_CLIP_MEAN = [0.48145466, 0.4578275,  0.40821073]
_CLIP_STD  = [0.26862954, 0.26130258, 0.27577711]


# ── Device ────────────────────────────────────────────────────────────────

def get_device() -> torch.device:
    """Return the best available device (CUDA > CPU)."""
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


# ── Model loaders ─────────────────────────────────────────────────────────

def load_vae(device: torch.device = None):
    """
    Load only the VAE component from SD v1.5.

    Loading the VAE alone (~335 MB fp16) instead of the full pipeline
    (~4 GB) saves significant VRAM and avoids downloading the UNet/text
    encoder weights that we never use for this attack.
    """
    from diffusers import AutoencoderKL

    if device is None:
        device = get_device()
    dtype = torch.float16 if device.type == "cuda" else torch.float32
    print(f"Loading VAE from {_SD_MODEL_ID} → {device} ({dtype}) ...")
    vae = AutoencoderKL.from_pretrained(
        _SD_MODEL_ID, subfolder="vae", torch_dtype=dtype
    ).to(device)
    vae.eval()
    for p in vae.parameters():
        p.requires_grad_(False)
    print("VAE ready.")
    return vae


def load_clip(device: torch.device = None):
    """
    Load the CLIP ViT-L/14 model used as SD's text/image encoder.

    We only call get_image_features() during the attack; the text encoder
    weights are loaded but never touched.  A future optimisation would be
    to load only the vision tower.
    """
    from transformers import CLIPModel

    if device is None:
        device = get_device()
    dtype = torch.float16 if device.type == "cuda" else torch.float32
    print(f"Loading CLIP from {_CLIP_MODEL_ID} → {device} ({dtype}) ...")
    model = CLIPModel.from_pretrained(
        _CLIP_MODEL_ID, torch_dtype=dtype
    ).to(device)
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)
    print("CLIP ready.")
    return model


# ── Image helpers ─────────────────────────────────────────────────────────

def _pil_to_tensor(img: Image.Image, device: torch.device) -> torch.Tensor:
    """PIL RGB → float32 tensor [1, 3, 512, 512] in [0, 1]."""
    img = img.convert("RGB").resize((512, 512), Image.LANCZOS)
    arr = np.array(img, dtype=np.float32) / 255.0
    return torch.from_numpy(arr).permute(2, 0, 1).unsqueeze(0).to(device)


def _tensor_to_pil(t: torch.Tensor) -> Image.Image:
    """Float tensor [1, 3, H, W] in [0, 1] → PIL RGB image."""
    arr = t.float().squeeze(0).permute(1, 2, 0).clamp(0, 1).cpu().numpy()
    return Image.fromarray((arr * 255).astype(np.uint8))


def _to_vae_range(x: torch.Tensor) -> torch.Tensor:
    """[0, 1] → [-1, 1] (SD VAE expected pixel range)."""
    return 2.0 * x - 1.0


def _to_clip_input(x: torch.Tensor) -> torch.Tensor:
    """[0, 1] float32 → CLIP-normalised 224×224, same device as x."""
    x = F.interpolate(x, size=(224, 224), mode="bilinear", align_corners=False)
    mean = torch.tensor(_CLIP_MEAN, device=x.device, dtype=x.dtype).view(1, 3, 1, 1)
    std  = torch.tensor(_CLIP_STD,  device=x.device, dtype=x.dtype).view(1, 3, 1, 1)
    return (x - mean) / std


# ── PGD core ──────────────────────────────────────────────────────────────

def _pgd(x_orig, loss_fn, epsilon, step_size, num_steps, desc="PGD"):
    """
    L-inf PGD in [0, 1] pixel space.  Minimises loss_fn(x_adv) subject to:
      ||x_adv - x_orig||_inf  ≤  epsilon
      0  ≤  x_adv  ≤  1

    Random init inside the epsilon ball avoids getting stuck at the original
    image's gradient saddle point (standard PGD practice).
    """
    x_orig = x_orig.float().detach()
    noise  = (torch.rand_like(x_orig) * 2 - 1) * epsilon
    x_adv  = (x_orig + noise).clamp(0, 1)

    for _ in tqdm(range(num_steps), desc=desc, unit="step", leave=True):
        x_adv = x_adv.requires_grad_(True)
        loss  = loss_fn(x_adv)
        grad  = torch.autograd.grad(loss, x_adv)[0]

        with torch.no_grad():
            x_adv = x_adv - grad.sign() * step_size
            # Project back onto the L-inf epsilon ball centred on x_orig
            x_adv = torch.minimum(
                torch.maximum(x_adv, x_orig - epsilon),
                x_orig + epsilon,
            ).clamp(0, 1).detach()

    return x_adv


# ── Loss functions ────────────────────────────────────────────────────────

def _vae_loss(x_adv, vae, target_latent):
    """
    Minimise the L2 distance between the adversarial image's VAE latent
    and a fixed target latent (uniform grey).  Driving the latent toward
    grey disrupts SD's ability to reconstruct the original content.
    """
    # torch.autocast keeps the VAE in fp16 on CUDA while gradients stay
    # in fp32, avoiding the precision collapse of a manual fp16 cast.
    device_type = x_adv.device.type
    with torch.autocast(device_type, enabled=(device_type == "cuda"), dtype=torch.float16):  # P100 needs float16 not bfloat16
        latent = vae.encode(_to_vae_range(x_adv)).latent_dist.mean
    return (latent.float() - target_latent).norm()


def _clip_loss(x_adv, clip_model, orig_emb):
    """
    Maximise the L2 distance between the adversarial image's CLIP embedding
    and the original image's CLIP embedding.  The negated norm is minimised
    by PGD, so the embedding drifts semantically away from its true meaning.
    """
    device_type = x_adv.device.type
    x_in = _to_clip_input(x_adv)
    with torch.autocast(device_type, enabled=(device_type == "cuda"), dtype=torch.float16):  # P100 needs float16 not bfloat16
        emb = clip_model.get_image_features(pixel_values=x_in)
    emb = emb.float()
    emb = emb / emb.norm(dim=-1, keepdim=True)
    return -(emb - orig_emb).norm()


# ── Per-method attack runners ─────────────────────────────────────────────

def _attack_vae(x_orig, vae, epsilon, step_size, num_steps):
    device_type = x_orig.device.type
    with torch.no_grad():
        grey = torch.full_like(x_orig, 0.5)
        with torch.autocast(device_type, enabled=(device_type == "cuda"), dtype=torch.float16):  # P100 needs float16 not bfloat16
            target = vae.encode(_to_vae_range(grey)).latent_dist.mean
        target = target.float().detach()
    return _pgd(x_orig, lambda x: _vae_loss(x, vae, target),
                epsilon, step_size, num_steps, "VAE attack")


def _attack_clip(x_orig, clip_model, epsilon, step_size, num_steps):
    device_type = x_orig.device.type
    with torch.no_grad():
        x_in = _to_clip_input(x_orig)
        with torch.autocast(device_type, enabled=(device_type == "cuda"), dtype=torch.float16):  # P100 needs float16 not bfloat16
            orig_emb = clip_model.get_image_features(pixel_values=x_in)
        orig_emb = orig_emb.float()
        orig_emb = (orig_emb / orig_emb.norm(dim=-1, keepdim=True)).detach()
    return _pgd(x_orig, lambda x: _clip_loss(x, clip_model, orig_emb),
                epsilon, step_size, num_steps, "CLIP attack")


def _attack_both(x_orig, vae, clip_model, epsilon, step_size, num_steps):
    """Single PGD loop that optimises VAE and CLIP losses jointly."""
    device_type = x_orig.device.type
    with torch.no_grad():
        grey = torch.full_like(x_orig, 0.5)
        with torch.autocast(device_type, enabled=(device_type == "cuda"), dtype=torch.float16):  # P100 needs float16 not bfloat16
            target_latent = vae.encode(_to_vae_range(grey)).latent_dist.mean
            orig_emb = clip_model.get_image_features(
                pixel_values=_to_clip_input(x_orig)
            )
        target_latent = target_latent.float().detach()
        orig_emb = orig_emb.float()
        orig_emb = (orig_emb / orig_emb.norm(dim=-1, keepdim=True)).detach()

    def combined(x):
        return (_vae_loss(x, vae, target_latent)
                + _clip_loss(x, clip_model, orig_emb))

    return _pgd(x_orig, combined, epsilon, step_size, num_steps, "VAE+CLIP attack")


# ── Public API ────────────────────────────────────────────────────────────

def compute_perturbation(
    image_tensor,
    method="vae",
    strength="medium",
    vae=None,
    clip_model=None,
    epsilon=None,
    step_size=None,
    num_steps=None,
):
    """
    Apply adversarial perturbation to a pre-loaded image tensor.

    Useful when calling from a notebook where models are already loaded —
    avoids reloading models on every call.

    Args:
        image_tensor : float32 [1, 3, 512, 512] in [0, 1], on the target device.
        method       : "vae", "clip", or "both".
        strength     : "low", "medium", or "high".
        vae          : Loaded VAE (required for method vae / both).
        clip_model   : Loaded CLIP model (required for method clip / both).
        epsilon      : Override preset epsilon (L-inf bound, in [0,1] scale).
        step_size    : Override preset PGD step size.
        num_steps    : Override preset number of PGD iterations.

    Returns:
        Protected float32 tensor [1, 3, 512, 512] in [0, 1], detached.
    """
    if method not in ("vae", "clip", "both"):
        raise ValueError(f"method must be 'vae', 'clip', or 'both' — got '{method}'")
    if strength not in PRESETS:
        raise ValueError(f"strength must be one of {list(PRESETS)} — got '{strength}'")

    p    = PRESETS[strength]
    eps  = epsilon    if epsilon    is not None else p["epsilon"]
    step = step_size  if step_size  is not None else p["step_size"]
    n    = num_steps  if num_steps  is not None else p["num_steps"]
    x    = image_tensor.float()

    if method == "vae":
        if vae is None:
            raise ValueError("vae model required for method='vae'")
        return _attack_vae(x, vae, eps, step, n)

    if method == "clip":
        if clip_model is None:
            raise ValueError("clip_model required for method='clip'")
        return _attack_clip(x, clip_model, eps, step, n)

    # method == "both"
    if vae is None or clip_model is None:
        raise ValueError("Both vae and clip_model required for method='both'")
    return _attack_both(x, vae, clip_model, eps, step, n)


def protect_image(
    input_path,
    output_path,
    method="vae",
    strength="medium",
    epsilon=None,
    step_size=None,
    num_steps=None,
):
    """
    Full pipeline: load image → protect → save.

    Args:
        input_path  : Path to the input image (any PIL-supported format).
        output_path : Path to save the protected image (PNG recommended).
        method      : "vae", "clip", or "both".
        strength    : "low", "medium", or "high".
        epsilon / step_size / num_steps : Optional overrides for preset values.
    """
    device = get_device()

    if device.type == "cpu":
        print("[WARNING] No GPU detected. Protection will be extremely slow on CPU.")
        print("          Consider running on Kaggle for GPU-accelerated protection.")

    # Load only the model(s) required for the chosen method
    vae        = load_vae(device)   if method in ("vae",  "both") else None
    clip_model = load_clip(device)  if method in ("clip", "both") else None

    print(f"\nLoading image: {input_path}")
    x_orig = _pil_to_tensor(Image.open(input_path), device)

    print(f"Running {method} attack | strength={strength} ...")
    x_protected = compute_perturbation(
        x_orig,
        method=method,
        strength=strength,
        vae=vae,
        clip_model=clip_model,
        epsilon=epsilon,
        step_size=step_size,
        num_steps=num_steps,
    )

    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    _tensor_to_pil(x_protected).save(output_path, format="PNG")

    delta = (x_protected.float() - x_orig.float()).abs()
    print(f"\nSaved  : {output_path}")
    print(f"Max perturbation  : {delta.max().item() * 255:.2f} / 255")
    print(f"Mean perturbation : {delta.mean().item() * 255:.4f} / 255")


# ── CLI entry point ───────────────────────────────────────────────────────

if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(
        description="Protect an image from AI manipulation."
    )
    parser.add_argument("input",    help="Path to input image")
    parser.add_argument("output",   help="Path to save protected image")
    parser.add_argument("--method",   default="vae",    choices=["vae", "clip", "both"])
    parser.add_argument("--strength", default="medium", choices=["low", "medium", "high"])
    parser.add_argument("--epsilon",   type=float, default=None)
    parser.add_argument("--step-size", type=float, default=None)
    parser.add_argument("--num-steps", type=int,   default=None)
    args = parser.parse_args()

    protect_image(
        args.input,
        args.output,
        method=args.method,
        strength=args.strength,
        epsilon=args.epsilon,
        step_size=args.step_size,
        num_steps=args.num_steps,
    )
