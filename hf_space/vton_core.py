# ===== vton_core.py : everything the notebooks share =====
# Written for: torch (the preinstalled one on Colab or Kaggle), diffusers==0.43.0, accelerate==1.16.0, safetensors==0.8.0
import os, random
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image, ImageFilter

# ---------------------------------------------------------------- data
def load_pairs(root, split):
    """Read train_pairs.txt / test_pairs.txt -> list of (person_file, cloth_file)."""
    with open(os.path.join(root, f"{split}_pairs.txt")) as f:
        return [tuple(line.split()) for line in f if line.strip()]

def make_mask(person_img, agnostic_img, thresh=30):
    """VITON-HD ships an 'agnostic' photo where the clothing area is painted grey.
    Where the agnostic photo differs from the real photo = the area to repaint."""
    a = np.asarray(person_img, dtype=np.int16)
    b = np.asarray(agnostic_img, dtype=np.int16)
    diff = np.abs(a - b).sum(axis=2) > thresh
    m = Image.fromarray((diff * 255).astype(np.uint8))
    # remove JPEG speckles, close small holes, and grow the mask slightly so edges get repainted too
    m = m.filter(ImageFilter.MinFilter(3)).filter(ImageFilter.MaxFilter(11)).filter(ImageFilter.MinFilter(5))
    return m

PARSE_LABELS = (5, 6, 7, 14, 15)   # upper clothes, dress, coat, left arm, right arm (VITON-HD label map)

def make_mask_from_parse(parse_img):
    """Backup plan if the zip has no agnostic-v3.2 folder: build the mask from the body-part map."""
    lab = np.asarray(parse_img)
    m = np.isin(lab, PARSE_LABELS)
    m = Image.fromarray((m * 255).astype(np.uint8))
    return m.filter(ImageFilter.MaxFilter(15))

def to_tensor(img):            # PIL RGB -> float tensor in [-1, 1], shape 3xHxW
    x = torch.from_numpy(np.asarray(img, dtype=np.float32) / 127.5 - 1.0)
    return x.permute(2, 0, 1).contiguous()

def to_pil(x):                 # tensor in [-1, 1], 3xHxW -> PIL
    x = ((x.float().clamp(-1, 1) + 1) * 127.5).round().byte().permute(1, 2, 0).cpu().numpy()
    return Image.fromarray(x)

class VitonHD(torch.utils.data.Dataset):
    """Returns person, cloth (both 3xHxW in [-1,1]) and mask (1xHxW, 1 = repaint)."""
    def __init__(self, root, split="train", size=(512, 384), paired=True, limit=None):
        self.dir = os.path.join(root, split)
        self.size = size
        pairs = load_pairs(root, split)
        if paired:                       # paired = person wears the same cloth (has ground truth)
            pairs = [(p, p) for p, _ in pairs]
        self.pairs = pairs[:limit] if limit else pairs
        self.use_agnostic = os.path.isdir(os.path.join(self.dir, "agnostic-v3.2"))

    def __len__(self):
        return len(self.pairs)

    def __getitem__(self, i):
        pname, cname = self.pairs[i]
        H, W = self.size
        person = Image.open(os.path.join(self.dir, "image", pname)).convert("RGB")
        cloth = Image.open(os.path.join(self.dir, "cloth", cname)).convert("RGB")
        if self.use_agnostic:
            agn = Image.open(os.path.join(self.dir, "agnostic-v3.2", pname)).convert("RGB")
            mask = make_mask(person, agn)
        else:
            parse = Image.open(os.path.join(self.dir, "image-parse-v3", pname.replace(".jpg", ".png")))
            mask = make_mask_from_parse(parse)
        person = person.resize((W, H), Image.BICUBIC)
        cloth = cloth.resize((W, H), Image.BICUBIC)
        mask = mask.resize((W, H), Image.NEAREST)
        m = torch.from_numpy((np.asarray(mask) > 127).astype(np.float32))[None]
        return {"person": to_tensor(person), "cloth": to_tensor(cloth), "mask": m, "name": pname}

# ---------------------------------------------------------------- model
class SkipAttnProcessor(torch.nn.Module):
    """CatVTON removes text cross-attention: this processor just passes the input through."""
    def __init__(self, *args, **kwargs):
        super().__init__()
    def __call__(self, attn, hidden_states, encoder_hidden_states=None, attention_mask=None, temb=None, *args, **kwargs):
        return hidden_states

def init_adapter(unet):
    """Self-attention (attn1) keeps the normal processor; cross-attention (attn2) is skipped.
    Same logic as CatVTON's model/utils.py, so the official weights load into it."""
    from diffusers.models.attention_processor import AttnProcessor2_0
    procs = {}
    for name in unet.attn_processors.keys():
        procs[name] = AttnProcessor2_0() if name.endswith("attn1.processor") else SkipAttnProcessor()
    unet.set_attn_processor(procs)

def get_attention_modules(unet):
    """Every module whose name contains 'attn1' (the self-attention layers), CatVTON's exact rule.
    Note: sub-layers (to_q, to_k...) are appended too, so parameters appear more than once; that's
    fine (they are the same tensors) and is needed so the official checkpoint's keys line up."""
    mods = torch.nn.ModuleList()
    for name, m in unet.named_modules():
        if "attn1" in name:
            mods.append(m)
    return mods

def count_params(module):
    seen, n = set(), 0
    for p in module.parameters():          # parameters() already de-duplicates shared tensors
        n += p.numel()
    return n

BASE_MODEL = "stable-diffusion-v1-5/stable-diffusion-inpainting"   # runwayml/ was deleted in 2024; this is the official mirror
VAE_MODEL = "stabilityai/sd-vae-ft-mse"                           # the VAE CatVTON uses
CATVTON_REPO = "zhengchong/CatVTON"
CATVTON_SUBFOLDER = "vitonhd-16k-512"                             # official weights trained on VITON-HD at 512x384

def load_models(device="cuda"):
    from diffusers import AutoencoderKL, UNet2DConditionModel, DDPMScheduler, DDIMScheduler
    vae = AutoencoderKL.from_pretrained(VAE_MODEL).to(device).eval()
    unet = UNet2DConditionModel.from_pretrained(BASE_MODEL, subfolder="unet").to(device)
    init_adapter(unet)
    train_sched = DDPMScheduler.from_pretrained(BASE_MODEL, subfolder="scheduler")
    infer_sched = DDIMScheduler.from_pretrained(BASE_MODEL, subfolder="scheduler")
    vae.requires_grad_(False)
    unet.requires_grad_(False)
    attn = get_attention_modules(unet)
    attn.requires_grad_(True)
    return vae, unet, attn, train_sched, infer_sched

def _attn_blocks(attn):
    """The 16 real self-attention blocks (the list also holds their sub-layers; skip those)."""
    return [m for m in attn if hasattr(m, "to_q")]

def load_attention(attn, path):
    """Load attention weights saved in CatVTON's format (official file or our own checkpoint).
    The file labels block b as 0, 8, 16, ... (CatVTON's diffusers version had 8 entries per block).
    Newer diffusers adds extra sub-layers, so we can't trust those labels as list positions.
    Instead: the k-th smallest label in the file -> the k-th self-attention block. Then copy each
    tensor by name, checking shapes, and confirm EVERY trainable tensor changed."""
    from safetensors.torch import load_file
    sd = load_file(path)
    blocks = _attn_blocks(attn)
    ids = sorted({int(k.split(".")[0]) for k in sd})
    assert len(ids) == len(blocks), f"file has {len(ids)} blocks, model has {len(blocks)}"
    rank = {old: new for new, old in enumerate(ids)}
    with torch.no_grad():
        for k, v in sd.items():
            i, name = k.split(".", 1)
            p = blocks[rank[int(i)]].get_parameter(name)
            assert p.shape == v.shape, f"{k}: file {tuple(v.shape)} vs model {tuple(p.shape)}"
            p.copy_(v.to(p.device, p.dtype))
    # Proof step: every tensor in the model must now EQUAL the file, and every trainable tensor must be covered.
    match = sum(torch.equal(blocks[rank[int(k.split(".")[0])]].get_parameter(k.split(".", 1)[1]).detach().cpu(),
                            v.to(blocks[0].to_q.weight.dtype)) for k, v in sd.items())
    total = sum(1 for _ in attn.parameters())
    print(f"loaded {path}: {match}/{len(sd)} tensors match the file (model has {total} trainable tensors)")
    assert match == len(sd) == total, "Not every attention weight was loaded - stop and check the file/keys."

def save_attention(attn, path):
    """Save in the same format as the official CatVTON file, so load_attention reads both."""
    from safetensors.torch import save_file
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    sd = {f"{8 * b}.{n}": p.detach().float().cpu().contiguous()
          for b, blk in enumerate(_attn_blocks(attn)) for n, p in blk.named_parameters()}
    save_file(sd, path, metadata={"format": "pt"})

# ---------------------------------------------------------------- the CatVTON trick
@torch.no_grad()
def encode(vae, x):
    return vae.encode(x.to(vae.dtype)).latent_dist.sample() * vae.config.scaling_factor

def build_unet_input(noisy, mask, masked_person_lat, cloth_lat):
    """Stack along HEIGHT (dim=-2): top half = person, bottom half = garment.
    UNet input = 9 channels: noisy latent (4) + mask (1) + masked image latent (4)."""
    m = F.interpolate(mask, size=masked_person_lat.shape[-2:], mode="nearest")
    mask_cat = torch.cat([m, torch.zeros_like(m)], dim=-2)              # garment half never repainted
    cond_cat = torch.cat([masked_person_lat, cloth_lat], dim=-2)
    return torch.cat([noisy, mask_cat, cond_cat], dim=1)

def training_loss(batch, vae, unet, sched, device, cond_drop=0.1, t=None, seed=None, masked_only=False):
    """One diffusion training step: hide noise in the clean latent, ask the UNet to find it.
    t / seed are only fixed for the evaluation loss, so before/after numbers are comparable."""
    person = batch["person"].to(device)
    cloth = batch["cloth"].to(device)
    mask = batch["mask"].to(device)
    masked_person = person * (1 - mask)                     # grey-out the area to repaint

    with torch.no_grad():
        target_person = encode(vae, person).float()
        cloth_lat = encode(vae, cloth).float()
        masked_lat = encode(vae, masked_person).float()

    # classifier-free guidance: 10% of the time hide the garment so the model also learns "no garment"
    if cond_drop > 0:
        drop = (torch.rand(cloth_lat.shape[0], 1, 1, 1, device=device) < cond_drop).float()
        cond_cloth = cloth_lat * (1 - drop)
    else:
        cond_cloth = cloth_lat

    x0 = torch.cat([target_person, cloth_lat], dim=-2)          # the clean "answer"
    g = torch.Generator(device=device).manual_seed(seed) if seed is not None else None
    noise = torch.randn(x0.shape, generator=g, device=device)
    if t is None:
        t = torch.randint(0, sched.config.num_train_timesteps, (x0.shape[0],), device=device)
    t = t.long()
    noisy = sched.add_noise(x0, noise, t)

    inp = build_unet_input(noisy, mask, masked_lat, cond_cloth)
    pred = unet(inp, t, encoder_hidden_states=None, return_dict=False)[0]
    if masked_only:   # score only the repainted area of the person: the part try-on is about
        m = F.interpolate(mask, size=masked_lat.shape[-2:], mode="nearest")
        w = torch.cat([m, torch.zeros_like(m)], dim=-2).expand_as(pred)
        return (((pred.float() - noise.float()) ** 2) * w).sum() / w.sum().clamp(min=1)
    return F.mse_loss(pred.float(), noise.float())

def autocast(device, dtype):
    return torch.autocast(device_type="cuda", dtype=dtype, enabled=(device == "cuda"))

def train_step(batch, vae, unet, sched, attn, opt, device, dtype, scaler=None, accum=1, step_now=True):
    """Forward + backward. Call with step_now=True on the last micro-batch of each accumulation group."""
    with autocast(device, dtype):
        loss = training_loss(batch, vae, unet, sched, device) / accum
    if scaler is not None:
        scaler.scale(loss).backward()
    else:
        loss.backward()
    if step_now:
        if scaler is not None:
            scaler.unscale_(opt)
        torch.nn.utils.clip_grad_norm_(attn.parameters(), 1.0)   # stops rare huge updates
        if scaler is not None:
            scaler.step(opt); scaler.update()
        else:
            opt.step()
        opt.zero_grad(set_to_none=True)
    return loss.item() * accum

@torch.no_grad()
def eval_loss(batch, vae, unet, sched, device, dtype, timesteps=(100, 300, 500, 700, 900)):
    """Same noise, same timesteps every time, scored on the masked area only
    -> a number you can compare before vs after training."""
    unet.eval()
    B = batch["person"].shape[0]
    out = []
    for i, ts in enumerate(timesteps):
        t = torch.full((B,), ts, device=device)
        torch.manual_seed(1234 + i)                 # also fixes the VAE's random sampling
        with autocast(device, dtype):
            out.append(training_loss(batch, vae, unet, sched, device, cond_drop=0, t=t, seed=1234 + i, masked_only=True).item())
    unet.train()
    return float(np.mean(out))

@torch.no_grad()
def tryon(person, cloth, mask, vae, unet, sched, steps=50, guidance=2.5, seed=42, device="cuda"):
    """person, cloth: Bx3xHxW in [-1,1]; mask: Bx1xHxW. Returns Bx3xHxW in [-1,1]."""
    person, cloth, mask = person.to(device), cloth.to(device), mask.to(device)
    masked_lat = encode(vae, person * (1 - mask))
    cloth_lat = encode(vae, cloth)
    g = torch.Generator(device=device).manual_seed(seed)
    B, C, h, w = masked_lat.shape
    lat = torch.randn((B, C, h * 2, w), generator=g, device=device, dtype=masked_lat.dtype)
    sched.set_timesteps(steps, device=device)
    lat = lat * sched.init_noise_sigma
    for t in sched.timesteps:
        inp_c = build_unet_input(lat, mask, masked_lat, cloth_lat)
        if guidance > 1:
            inp_u = build_unet_input(lat, mask, masked_lat, torch.zeros_like(cloth_lat))
            out = unet(torch.cat([inp_u, inp_c]), t, encoder_hidden_states=None, return_dict=False)[0]
            eps_u, eps_c = out.chunk(2)
            eps = eps_u + guidance * (eps_c - eps_u)
        else:
            eps = unet(inp_c, t, encoder_hidden_states=None, return_dict=False)[0]
        lat = sched.step(eps, t, lat).prev_sample
    person_lat = lat[:, :, :h]                                  # keep the top (person) half
    img = vae.decode(person_lat.to(vae.dtype) / vae.config.scaling_factor).sample
    return img.clamp(-1, 1)