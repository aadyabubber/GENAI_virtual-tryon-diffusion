"""Shared test set-up (pytest reads this file automatically).
The real app needs ~11 GB of models and the 4 GB VITON-HD zip. Tests must be fast and work offline, so we
swap in TINY random models with the same shapes of inputs/outputs, and a small fake VITON-HD zip."""
import io
import os
import sys
import zipfile

import pytest
import torch
from PIL import Image, ImageDraw

SPACE_DIR = os.path.join(os.path.dirname(__file__), "..", "hf_space")
sys.path.insert(0, os.path.abspath(SPACE_DIR))

import vton_core as V  # noqa: E402  (needs the path above first)


def make_tiny_models(device="cpu"):
    from diffusers import AutoencoderKL, DDIMScheduler, DDPMScheduler, UNet2DConditionModel
    torch.manual_seed(0)
    vae = AutoencoderKL(block_out_channels=(32, 32, 32, 32), down_block_types=("DownEncoderBlock2D",) * 4,
                        up_block_types=("UpDecoderBlock2D",) * 4, latent_channels=4, norm_num_groups=8,
                        sample_size=64).to(device).eval()
    unet = UNet2DConditionModel(block_out_channels=(32, 64), layers_per_block=1, in_channels=9, out_channels=4,
                                down_block_types=("CrossAttnDownBlock2D", "DownBlock2D"),
                                up_block_types=("UpBlock2D", "CrossAttnUpBlock2D"),
                                cross_attention_dim=32, norm_num_groups=8, attention_head_dim=4).to(device)
    V.init_adapter(unet)
    return vae, unet, V.get_attention_modules(unet), DDPMScheduler(), DDIMScheduler()


@pytest.fixture
def tiny_models():
    return make_tiny_models()


def make_fake_viton_zip(path, n=60):
    """Same folder layout as zalando-hd-resized.zip, but n small made-up people and garments."""
    def jpg(img):
        b = io.BytesIO()
        img.save(b, "JPEG")
        return b.getvalue()
    with zipfile.ZipFile(path, "w") as z:
        z.writestr("zalando/test_pairs.txt", "\n".join(f"{i:05d}_00.jpg {(i * 7) % n:05d}_00.jpg" for i in range(n)))
        for i in range(n):
            name = f"{i:05d}_00.jpg"
            p = Image.new("RGB", (384, 512), (200, 180, 160))
            ImageDraw.Draw(p).rectangle([100, 150, 280, 350], fill=(20, 40, 200))
            a = p.copy()
            ImageDraw.Draw(a).rectangle([90, 140, 290, 360], fill=(128, 128, 128))
            c = Image.new("RGB", (384, 512), "white")
            ImageDraw.Draw(c).ellipse([75, 100, 300, 425], fill=(255, 0, (i * 3) % 255))
            z.writestr(f"zalando/test/image/{name}", jpg(p))
            z.writestr(f"zalando/test/agnostic-v3.2/{name}", jpg(a))
            z.writestr(f"zalando/test/cloth/{name}", jpg(c))
    return path
