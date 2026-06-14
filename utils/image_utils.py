"""
utils/image_utils.py
Image loading, saving, and preprocessing helpers.

All functions operate in [0, 1] float32 tensor space unless stated otherwise.
Tensor shape convention: [1, 3, H, W].
"""

import torch
import torch.nn.functional as F
import numpy as np
from PIL import Image
from pathlib import Path


_CLIP_MEAN = [0.48145466, 0.4578275,  0.40821073]
_CLIP_STD  = [0.26862954, 0.26130258, 0.27577711]


def load_image(path: str, device: torch.device = None) -> torch.Tensor:
    """
    Load an image from disk → float32 tensor [1, 3, 512, 512] in [0, 1].
    Resizes to 512×512 (SD's expected input resolution).
    """
    if device is None:
        device = torch.device("cpu")
    img = Image.open(path).convert("RGB").resize((512, 512), Image.LANCZOS)
    arr = np.array(img, dtype=np.float32) / 255.0
    return torch.from_numpy(arr).permute(2, 0, 1).unsqueeze(0).to(device)


def save_image(tensor: torch.Tensor, path: str) -> None:
    """
    Save a float32 tensor [1, 3, H, W] in [0, 1] as a PNG file.
    Creates parent directories if they do not exist.
    """
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    arr = tensor.float().squeeze(0).permute(1, 2, 0).clamp(0, 1).cpu().numpy()
    Image.fromarray((arr * 255).astype(np.uint8)).save(path, format="PNG")


def preprocess_for_vae(image: torch.Tensor) -> torch.Tensor:
    """
    Convert a [0, 1] float32 tensor to SD VAE input range [-1, 1].
    Does not resize — caller is responsible for ensuring 512×512 input.
    """
    return 2.0 * image - 1.0


def preprocess_for_clip(image: torch.Tensor) -> torch.Tensor:
    """
    Resize to 224×224 and apply CLIP normalisation to a [0, 1] float32 tensor.
    Returns a tensor ready to pass as pixel_values to a CLIPModel.
    """
    x = F.interpolate(image, size=(224, 224), mode="bilinear", align_corners=False)
    mean = torch.tensor(_CLIP_MEAN, device=x.device, dtype=x.dtype).view(1, 3, 1, 1)
    std  = torch.tensor(_CLIP_STD,  device=x.device, dtype=x.dtype).view(1, 3, 1, 1)
    return (x - mean) / std
