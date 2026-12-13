# ===== eval_tools.py : the four scores (SSIM, LPIPS, FID, KID), written so you can read the math =====
import os
import numpy as np
import torch
from PIL import Image

def pick_test_indices(n_total, n_eval, skip_first=16):
    """n_eval test pairs spread evenly over the whole test list. The first 16 are skipped because
    Day 2 looked at them during training (eval loss and picture grids): no peeking."""
    return sorted(set(np.linspace(skip_first, n_total - 1, n_eval).round().astype(int).tolist()))

def load_images(paths, size=(512, 384)):
    """Files -> one uint8 tensor N x 3 x H x W (numbers 0..255), resized exactly like the training data."""
    H, W = size
    arr = [np.asarray(Image.open(p).convert("RGB").resize((W, H), Image.BICUBIC)) for p in paths]
    return torch.from_numpy(np.stack(arr)).permute(0, 3, 1, 2).contiguous()

# ---------------------------------------------------------------- paired: SSIM and LPIPS, one number per picture
@torch.no_grad()
def paired_scores(fake_u8, real_u8, device, bs=16):
    from torchmetrics.image import StructuralSimilarityIndexMeasure
    from torchmetrics.image.lpip import LearnedPerceptualImagePatchSimilarity
    ssim = StructuralSimilarityIndexMeasure(data_range=1.0, reduction="none").to(device)
    lpips = LearnedPerceptualImagePatchSimilarity(net_type="alex", normalize=True, reduction="none").to(device)
    s_all, l_all = [], []
    for i in range(0, len(fake_u8), bs):
        f = fake_u8[i:i + bs].to(device).float() / 255
        r = real_u8[i:i + bs].to(device).float() / 255
        s_all.append(ssim(f, r).reshape(-1).cpu()); ssim.reset()
        l_all.append(lpips(f, r).reshape(-1).cpu()); lpips.reset()
    return torch.cat(s_all).numpy(), torch.cat(l_all).numpy()

def mean_ci(x):
    """Average and its 95% 'wobble' range: 1.96 x standard deviation / sqrt(number of pictures)."""
    x = np.asarray(x, dtype=np.float64)
    return float(x.mean()), float(1.96 * x.std(ddof=1) / np.sqrt(len(x)))

# ---------------------------------------------------------------- unpaired: FID and KID, one number per GROUP of pictures
_INCEPTION = None
@torch.no_grad()
def inception_features(imgs_u8, device, bs=32):
    """Each picture -> 2048 numbers that describe 'what is in it' (from InceptionV3, the standard FID network)."""
    global _INCEPTION
    if _INCEPTION is None:
        from torchmetrics.image.fid import FrechetInceptionDistance
        _INCEPTION = FrechetInceptionDistance(feature=2048).inception
    net = _INCEPTION.to(device).eval()
    out = [net(imgs_u8[i:i + bs].to(device)).double().cpu() for i in range(0, len(imgs_u8), bs)]
    return torch.cat(out).numpy()

def fid(f_real, f_fake):
    """FID = |mu_r - mu_f|^2 + trace(S_r + S_f - 2 sqrt(S_r S_f))
    mu = the average picture-description, S = how the descriptions spread (covariance)."""
    mu_r, mu_f = f_real.mean(0), f_fake.mean(0)
    s_r, s_f = np.cov(f_real, rowvar=False), np.cov(f_fake, rowvar=False)
    # trace(sqrt(S_r S_f)) = sum of the square roots of the eigenvalues of S_r S_f (same trick torchmetrics uses)
    eig = np.linalg.eigvals(s_r @ s_f)
    tr_covmean = np.sqrt(np.clip(eig.real, 0, None)).sum()
    return float(((mu_r - mu_f) ** 2).sum() + np.trace(s_r) + np.trace(s_f) - 2 * tr_covmean)

def kid(f_real, f_fake, subsets=100, subset_size=100, seed=0):
    """KID = MMD^2 with the kernel k(x, y) = (x.y / 2048 + 1)^3, averaged over random groups of 100.
    Unlike FID it has no built-in bias from using few pictures, so it is fairer at our size."""
    rng = np.random.default_rng(seed)
    d = f_real.shape[1]
    m = min(subset_size, len(f_real), len(f_fake))
    vals = []
    for _ in range(subsets):
        x = f_real[rng.choice(len(f_real), m, replace=False)]
        y = f_fake[rng.choice(len(f_fake), m, replace=False)]
        kxx, kyy, kxy = (x @ x.T / d + 1) ** 3, (y @ y.T / d + 1) ** 3, (x @ y.T / d + 1) ** 3
        # average similarity inside each group (leaving out each picture compared with itself) minus across groups
        vals.append((kxx.sum() - np.trace(kxx)) / (m * (m - 1)) + (kyy.sum() - np.trace(kyy)) / (m * (m - 1)) - 2 * kxy.mean())
    return float(np.mean(vals)), float(np.std(vals))
