# Anti-Deepfake Image Protector

Protect your photos from AI manipulation before you share them online.

---

## 1. What This Tool Does

This tool adds an invisible shield to your image. The change is imperceptible to the human eye (SSIM > 0.95), but it derails AI image editors like Stable Diffusion. When someone tries to use the protected image as a starting point for AI-generated content — face swaps, nudification, style transfers — the output looks garbled or unrealistic instead of the intended result.

It does **not** add a visible watermark. It does **not** degrade image quality in any way you can see. The protection lives in subtle pixel-level noise that only affects AI models.

---

## 2. How It Works

The tool runs a **Projected Gradient Descent (PGD)** adversarial attack against the encoders inside Stable Diffusion:

- **VAE attack** (default, recommended): Drives the image's VAE latent representation toward a uniform grey target. SD's UNet then generates from a corrupted latent and produces distorted output. Inspired by [PhotoGuard (Salman et al., 2023)](#credits).
- **CLIP attack**: Shifts the CLIP image embedding away from its true semantic meaning, causing text-guided generation to misinterpret the image content. Inspired by [Glaze (Shan et al., 2023)](#credits).
- **Combined (both)**: Runs a single PGD loop minimising both losses jointly — strongest protection, highest VRAM cost.

The perturbation is bounded by an L-inf epsilon ball so pixel changes stay within a tight range (8–32 out of 255). All computation happens in pixel space; only the gradient signal comes from the model's internals.

---

## 3. Installation

Requires Python 3.9+ and a CUDA GPU (8 GB VRAM minimum for `vae`, 12 GB for `both`).

```bash
git clone <this-repo>
cd antideepfake
pip install diffusers==0.30.3 transformers>=4.35.0 accelerate>=0.24.0 \
            gradio lpips scikit-image tqdm torch torchvision
```

Models download automatically from HuggingFace on first run:
- VAE only: ~335 MB
- CLIP: ~890 MB
- Both: ~1.2 GB total

---

## 4. Running Locally (app.py)

```bash
python app.py
```

Then open `http://localhost:7860` in your browser.

- Upload your image with the file picker
- Choose a **Protection method** (VAE recommended)
- Choose a **Protection strength** (Medium recommended for daily use)
- Click **Protect Image**
- Download the protected PNG

**No GPU?** The UI loads and shows a redirect message. Protection itself runs on Kaggle (see below) — the local app is purely for convenience when you have a GPU.

---

## 5. Running on Kaggle (step by step)

Kaggle gives free GPU access. This is the recommended path for most users.

1. Go to [kaggle.com](https://www.kaggle.com) and sign in (free account)
2. Create a new notebook and upload `kaggle_runner.ipynb`
3. In the Kaggle sidebar, click **Settings → Accelerator → GPU T4 x2** and save
4. Upload your image: click **+ Add Data** in the sidebar → upload your file
5. In **Cell 5**, set `INPUT_PATH` to your uploaded image path:
   ```python
   INPUT_PATH = "/kaggle/input/your-dataset/your-image.jpg"
   ```
6. In **Cell 4**, set your method and strength:
   ```python
   METHOD   = "vae"      # "vae" | "clip" | "both"
   STRENGTH = "medium"   # "low" | "medium" | "high"
   ```
7. Click **Run All** (Cell menu → Run All) or Shift+Enter through each cell
8. When done, click the **Output** tab in the Kaggle sidebar
9. Download `protected_output.png`

All test results are saved under `/kaggle/working/test_results/`.

---

## 6. Command Line Usage

Protect a single image:

```bash
python protect.py input.jpg output_protected.png
python protect.py input.jpg output_protected.png --method vae --strength medium
python protect.py input.jpg output_protected.png --method both --strength high
```

Evaluate protection (runs SD img2img on both images and reports scores):

```bash
python evaluate.py test original.jpg protected.png --output-dir results/
python evaluate.py diff original.jpg protected.png --output visual_diff.png
```

All arguments:

| Flag | Default | Options |
|---|---|---|
| `--method` | `vae` | `vae`, `clip`, `both` |
| `--strength` | `medium` | `low`, `medium`, `high` |
| `--epsilon` | preset | float in [0, 1] — overrides preset |
| `--step-size` | preset | float in [0, 1] |
| `--num-steps` | preset | integer |

---

## 7. Protection Strength Guide

| Strength | Max pixel change | PGD steps | T4 GPU time | Notes |
|---|---|---|---|---|
| `low` | 8/255 | 50 | ~2 min | Fastest; defeats weak editors |
| `medium` | 16/255 | 100 | ~4 min | Recommended for daily use |
| `high` | 32/255 | 200 | ~8 min | Maximum protection; barely visible |

**Choosing a strength:**

- `low` is enough to disrupt most casual AI editing tools. SSIM stays above 0.99.
- `medium` is the right default. It defeats SD img2img at standard settings and survives JPEG re-encoding at quality 80.
- `high` is for maximum protection — use before sharing images you consider high-risk. The perturbation remains imperceptible but is at the upper edge of what's safe.

The `both` method (VAE + CLIP combined) adds another layer on top of strength. If protection matters most, use `both` at `high`.

---

## 8. Known Limitations

**Does not protect against:**
- High-quality inpainting pipelines that mask your face and regenerate it from text only
- SDXL, FLUX, or other models not included in the attack (see Roadmap)
- Adversarial purification — an adversary who specifically runs a denoising step to strip perturbations before editing
- Very aggressive JPEG compression below quality 50 (perturbation may degrade)

**Other notes:**
- Images are resized to 512 × 512 internally. Very high-resolution originals lose detail before protection.
- The VAE attack targets SD v1.5. Protection may be weaker on SD 2.x and unverified on SDXL.
- CLIP attack effectiveness depends on the model's text-image alignment; prompt-specific bypasses may exist.
- This is a best-effort tool. Determined adversaries with technical resources may find workarounds.

---

## 9. Roadmap

- [ ] **SDXL support** — Port the VAE attack to SD XL's larger VAE and test against SDXL img2img
- [ ] **Gemini / GPT-4V robustness** — Evaluate whether protection confuses vision-language models that accept images as input
- [ ] **Robustness improvements** — Ensemble attack across multiple model versions to harden against model-specific bypasses
- [ ] **Higher resolution** — Attack in latent tiles to support images larger than 512 × 512 without downscaling
- [ ] **Faster inference** — Investigate momentum PGD and adaptive step sizes to cut step count without losing effectiveness

---

## 10. Credits

This tool builds on two foundational research papers:

**PhotoGuard** — Salman, H., Khaddaj, A., Leclerc, G., Ilyas, A., & Madry, A. (2023). *Raising the Cost of Malicious AI-Powered Image Editing.* [arxiv.org/abs/2302.06588](https://arxiv.org/abs/2302.06588)

The VAE attack in `protect.py` directly implements the encoder attack described in this paper: drive the latent encoding of the image toward a fixed target (uniform grey) so the diffusion model generates from a corrupted latent.

**Glaze** — Shan, S., Cryan, J., Wenger, E., Zheng, H., Hanocka, R., & Zhao, B. (2023). *Glaze: Protecting Artists from Style Mimicry by Text-to-Image Models.* [arxiv.org/abs/2302.04222](https://arxiv.org/abs/2302.04222)

The CLIP attack in `protect.py` adapts Glaze's approach of shifting CLIP image embeddings to disrupt semantic understanding.
