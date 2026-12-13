# ===== garment_gen.py : type words -> get a flat garment product photo =====
# Written for: torch (the preinstalled one on Kaggle), diffusers==0.43.0, transformers==5.24.1
# Model: SDXL-Turbo, a Stable Diffusion XL that was "distilled" (taught by a bigger teacher model)
# so it can paint a picture in 1 to 4 steps instead of 30 to 50.
import numpy as np
import torch
from PIL import Image, ImageOps

H, W = 512, 384   # VITON-HD garment pictures are 384 wide x 512 tall, same as the try-on model

TEXT_MODEL = "stabilityai/sdxl-turbo"
FP16_VAE = "madebyollin/sdxl-vae-fp16-fix"   # the normal SDXL VAE overflows in fp16 (black/NaN pictures); this copy doesn't

# The words we wrap around what you type. They tell the model "catalog photo, garment only, white background",
# which is exactly what the VITON-HD garment pictures look like (the try-on model only ever saw those).
PROMPT = ("product photo of a {desc}, upper-body top, flat lay, garment only, front view, whole garment visible, centered, "
          "isolated on pure white background, soft studio lighting, clothing catalog")
# No "no person / no mannequin" words: with guidance 0 there is no "negative" side, so writing "mannequin"
# can actually ADD a mannequin. Describe what you want, not what you don't.
# CLIP (the text reader) only reads the first 77 tokens (about 50 words). The template is about 30, so keep
# your description short: anything past the limit is silently cut off.


# The try-on model learned ONLY tops (VITON-HD is upper-body photos, and its masks cover only the top half).
# These words mean "not a top", so the app warns you before you design one.
NOT_TOPS = ("dress", "gown", "skirt", "trouser", "pant", "jean", "short", "legging", "jumpsuit", "romper",
            "overall", "shoe", "boot", "sneaker", "heel", "sock", "hat", "cap", "bag", "scarf", "saree", "sari", "lehenga")

TOPS = ("shirt", "blouse", "top", "tee", "sweater", "jumper", "hoodie", "sweatshirt", "cardigan", "jacket",
        "blazer", "coat", "vest", "tank", "camisole", "polo", "tunic", "kurta", "crop", "pullover", "turtleneck")

def not_a_top(desc):
    """Return the 'not a top' word in the description (e.g. 'dress'), or None if it looks like a top.
    If ANY top word is there we trust it: 'dress shirt', 'denim jeans jacket', 'short sleeve tee' are all tops."""
    words = str(desc).lower().replace("-", " ").split()
    if any(w.startswith(t) for w in words for t in TOPS):
        return None
    for w in words:
        for bad in NOT_TOPS:
            if w.startswith(bad):
                return bad
    return None


def pick_device():
    """Use the SECOND T4 if there is one, so the garment maker and the try-on model never fight over memory."""
    if not torch.cuda.is_available():
        return "cpu"
    return "cuda:1" if torch.cuda.device_count() > 1 else "cuda:0"


def to_viton_style(img, white=235, margin=0.06):
    """Square SDXL picture -> 384x512 VITON-HD-style garment picture.
    1. Find the garment: any pixel that is NOT almost white (some colour channel below `white`).
    2. Cut a box tightly around it (ignoring stray specks: a row/column needs >= 1% garment pixels to count).
    3. Add a small white border (`margin` = 6% of the garment's size) and pad with white to 3 wide x 4 tall.
    4. Resize to 384x512."""
    img = img.convert("RGB")
    a = np.asarray(img)
    fg = a.min(axis=2) < white                       # True where it's garment (not background)
    rows = np.where(fg.mean(axis=1) > 0.01)[0]
    cols = np.where(fg.mean(axis=0) > 0.01)[0]
    if len(rows) > 10 and len(cols) > 10:            # found something garment-sized
        top, bottom, left, right = rows[0], rows[-1] + 1, cols[0], cols[-1] + 1
        m = int(margin * max(bottom - top, right - left))
        img = ImageOps.expand(img.crop((left, top, right, bottom)), border=m, fill=(255, 255, 255))
    return ImageOps.pad(img, (W, H), Image.BICUBIC, color=(255, 255, 255))


class GarmentMaker:
    """Loads SDXL-Turbo once; .make() turns a description into n garment pictures."""

    def __init__(self, device=None, model_id=TEXT_MODEL, vae_id=FP16_VAE):
        from diffusers import AutoPipelineForText2Image, AutoencoderKL
        self.device = device or pick_device()
        cuda = self.device.startswith("cuda")
        # T4 has no fast bf16, so fp16 on GPU; plain fp32 on CPU (CPU fp16 is slow and patchy)
        self.dtype = torch.float16 if cuda else torch.float32
        extra = {}
        if cuda:
            extra["variant"] = "fp16"                # download the half-size fp16 files (about 7 GB instead of 14)
            try:
                extra["vae"] = AutoencoderKL.from_pretrained(vae_id, dtype=self.dtype)
            except Exception as e:                   # no fix-VAE? diffusers then decodes in fp32 by itself (slower, still fine)
                print("fp16-fix VAE not available, using the built-in one:", e)
        self.pipe = AutoPipelineForText2Image.from_pretrained(model_id, dtype=self.dtype, **extra).to(self.device)
        self.pipe.set_progress_bar_config(disable=True)

    @torch.no_grad()
    def make(self, desc, n=4, seed=0, steps=4, raw=False):
        """desc: e.g. 'red floral summer blouse with puff sleeves'. Returns n PIL pictures (384x512 unless raw)."""
        desc = " ".join(str(desc).split())
        if not desc:
            raise ValueError("Type a garment description first.")
        prompt = PROMPT.format(desc=desc)
        # one random-number generator per picture -> picture k always looks the same for the same seed + k
        gens = [torch.Generator(self.device).manual_seed(int(seed) + k) for k in range(int(n))]
        out = self.pipe(prompt=[prompt] * int(n), num_inference_steps=int(steps), guidance_scale=0.0,
                        height=512, width=512, generator=gens).images
        return out if raw else [to_viton_style(im) for im in out]
