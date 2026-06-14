"""
utils/metrics.py
Quantitative metrics for measuring imperceptibility and protection strength.

ssim_score       — structural similarity (imperceptibility; target > 0.95)
lpips_score      — perceptual distance   (imperceptibility; lower = more similar)
protection_report — prints a formatted summary of all scores
"""

import numpy as np
from PIL import Image


def ssim_score(img1: Image.Image, img2: Image.Image) -> float:
    """
    Structural Similarity Index between two PIL images (higher = more similar).
    Returns a value in [-1, 1].  For imperceptibility, target > 0.95.

    Uses scikit-image when available; falls back to a normalised MSE proxy
    that gives a reasonable approximation for natural images.
    """
    a = np.array(img1.convert("RGB").resize((512, 512)), dtype=np.float32)
    b = np.array(img2.convert("RGB").resize((512, 512)), dtype=np.float32)

    try:
        from skimage.metrics import structural_similarity
        return float(structural_similarity(a, b, channel_axis=2, data_range=255))
    except ImportError:
        pass

    # Pure-numpy SSIM approximation following the Wang et al. formula.
    # Constants from the original paper (L=255 dynamic range).
    C1 = (0.01 * 255) ** 2
    C2 = (0.03 * 255) ** 2
    mu1, mu2 = a.mean(), b.mean()
    sigma1_sq = np.var(a)
    sigma2_sq = np.var(b)
    sigma12   = np.mean((a - mu1) * (b - mu2))
    num = (2 * mu1 * mu2 + C1) * (2 * sigma12 + C2)
    den = (mu1**2 + mu2**2 + C1) * (sigma1_sq + sigma2_sq + C2)
    return float(num / den)


def lpips_score(img1: Image.Image, img2: Image.Image) -> float | None:
    """
    LPIPS perceptual distance between two PIL images (lower = more similar).
    Returns None if the lpips package is not installed.

    Install on Kaggle with:  !pip install lpips
    """
    try:
        import lpips
        import torch

        device = "cuda" if __import__("torch").cuda.is_available() else "cpu"
        loss_fn = lpips.LPIPS(net="alex", verbose=False).to(device)

        def _to_tensor(img):
            arr = np.array(img.convert("RGB").resize((512, 512)), dtype=np.float32)
            t = __import__("torch").from_numpy(arr / 127.5 - 1.0)
            return t.permute(2, 0, 1).unsqueeze(0).to(device)

        with __import__("torch").no_grad():
            score = loss_fn(_to_tensor(img1), _to_tensor(img2))
        return float(score.item())

    except ImportError:
        return None


def protection_report(
    original: Image.Image,
    protected: Image.Image,
    sd_output_original: Image.Image = None,
    sd_output_protected: Image.Image = None,
) -> dict:
    """
    Print a formatted protection evaluation report and return scores as a dict.

    Args:
        original           : The unmodified input image.
        protected          : The adversarially protected image.
        sd_output_original : SD output generated from the original (optional).
        sd_output_protected: SD output generated from the protected image (optional).

    Returns:
        dict with keys: ssim_imperceptibility, lpips_imperceptibility,
                        ssim_protection, lpips_protection, protection_score
    """
    scores = {}

    # ── Imperceptibility (original vs protected) ──────────────────────────
    imp_ssim  = ssim_score(original, protected)
    imp_lpips = lpips_score(original, protected)
    scores["ssim_imperceptibility"]  = imp_ssim
    scores["lpips_imperceptibility"] = imp_lpips

    imp_flag = "PASS" if imp_ssim > 0.95 else "FAIL"

    print("\n" + "=" * 54)
    print("  PROTECTION REPORT")
    print("=" * 54)
    print("\n[1] IMPERCEPTIBILITY  (original ↔ protected)")
    print(f"    SSIM  : {imp_ssim:.4f}   target > 0.95  [{imp_flag}]")
    if imp_lpips is not None:
        print(f"    LPIPS : {imp_lpips:.4f}   lower = better")
    else:
        print("    LPIPS : n/a  (install lpips to enable)")

    # ── Pixel perturbation stats ──────────────────────────────────────────
    a = np.array(original.convert("RGB").resize((512, 512)), dtype=np.float32)
    b = np.array(protected.convert("RGB").resize((512, 512)), dtype=np.float32)
    delta = np.abs(a - b)
    scores["max_perturbation_255"]  = float(delta.max())
    scores["mean_perturbation_255"] = float(delta.mean())
    print(f"\n    Max  perturbation : {delta.max():.1f} / 255")
    print(f"    Mean perturbation : {delta.mean():.2f} / 255")

    # ── Protection effectiveness (SD outputs) ─────────────────────────────
    if sd_output_original is not None and sd_output_protected is not None:
        prot_ssim  = ssim_score(sd_output_original, sd_output_protected)
        prot_lpips = lpips_score(sd_output_original, sd_output_protected)
        # Protection score: how different the SD outputs are (higher = stronger protection)
        prot_score = max(0.0, 1.0 - prot_ssim)
        scores["ssim_protection"]  = prot_ssim
        scores["lpips_protection"] = prot_lpips
        scores["protection_score"] = prot_score

        prot_flag = "PASS" if prot_ssim < 0.60 else "WEAK"
        print(f"\n[2] PROTECTION STRENGTH  (SD output: original ↔ protected)")
        print(f"    SSIM  : {prot_ssim:.4f}   lower = stronger  [{prot_flag}]")
        if prot_lpips is not None:
            print(f"    LPIPS : {prot_lpips:.4f}   higher = stronger")
        print(f"\n    Protection score : {prot_score * 100:.1f}%")
    else:
        print("\n[2] PROTECTION STRENGTH — skipped (no SD outputs provided)")
        print("    Call test_protection() from evaluate.py to generate SD outputs.")

    print("=" * 54 + "\n")
    return scores
