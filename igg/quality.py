"""Generative quality (cadrage §2.6), measured on VALIDATION pairs only.

All metrics use the RAW DDPM output (no recomposition), in [0, 1] pixel units:

  offmask_mse / psnr / ssim   preservation: how much the healthy region was altered
  seam_mse                    artefacts: error in a 3-px ring just OUTSIDE the mask
  adherence                   share of the total change energy that lies inside m
  inmask_change               mean |gen - x| inside m: is a defect actually drawn?
  diversity_lpips             mean pairwise LPIPS between 4 samples of the same (x, m)
  memorisation                nearest-neighbour distance to a pool of TRAINING samples,
                              relative to the same distance for real procedural samples
"""
from __future__ import annotations

import cv2
import numpy as np
import torch
import torch.nn.functional as F

from .diffusion import ddim_sample


# --------------------------------------------------------------------------- generation
@torch.no_grad()
def generate(model, sch, X, M, steps=50, seed=0, batch=256, recompose=False):
    """DDIM samples for tensors X, M in model space. Returns [-1,1] tensor on X.device."""
    out = []
    g = torch.Generator(device=X.device).manual_seed(seed)
    for i in range(0, len(X), batch):
        out.append(ddim_sample(model, sch, X[i:i + batch], M[i:i + batch], steps, g, recompose))
    return torch.cat(out)


# --------------------------------------------------------------------------- pixel metrics
def _ssim_map(a, b, sigma=1.5):
    """Per-pixel SSIM (Gaussian window), a, b in [0,1], shape (B,3,H,W) -> (B,1,H,W)."""
    k = 11
    ax = torch.arange(k, device=a.device) - k // 2
    w = torch.exp(-(ax ** 2) / (2 * sigma ** 2)); w = (w / w.sum())
    w2 = (w[:, None] * w[None, :])[None, None].repeat(3, 1, 1, 1)
    f = lambda t: F.conv2d(t, w2, padding=k // 2, groups=3)
    mu_a, mu_b = f(a), f(b)
    va = f(a * a) - mu_a ** 2; vb = f(b * b) - mu_b ** 2; cov = f(a * b) - mu_a * mu_b
    c1, c2 = 0.01 ** 2, 0.03 ** 2
    s = ((2 * mu_a * mu_b + c1) * (2 * cov + c2)) / ((mu_a ** 2 + mu_b ** 2 + c1) * (va + vb + c2))
    return s.mean(1, keepdim=True)


def ring(M, width=3):
    """Band of `width` px just outside the mask (where seams appear)."""
    k = 2 * width + 1
    dil = F.max_pool2d(M, k, stride=1, padding=width)
    return (dil - M).clamp(0, 1)


def pixel_metrics(G, X, M):
    """Per-sample metrics. G, X in [-1,1], M in {0,1}. Returns dict of numpy arrays."""
    g, x = (G + 1) / 2, (X + 1) / 2
    se = ((g - x) ** 2).mean(1, keepdim=True)                     # (B,1,H,W)
    out_w = 1 - M
    rw = ring(M)
    s = lambda t, w: (t * w).flatten(1).sum(1) / w.flatten(1).sum(1).clamp(min=1)
    off = s(se, out_w)
    ssim = s(_ssim_map(g, x), out_w)
    return {
        "offmask_mse": off.cpu().numpy(),
        "offmask_psnr": (10 * torch.log10(1 / off.clamp(min=1e-10))).cpu().numpy(),
        "offmask_ssim": ssim.cpu().numpy(),
        "seam_mse": s(se, rw).cpu().numpy(),
        "adherence": ((se * M).flatten(1).sum(1) / se.flatten(1).sum(1).clamp(min=1e-12)).cpu().numpy(),
        "inmask_change": s((g - x).abs().mean(1, keepdim=True), M).cpu().numpy(),
    }


# --------------------------------------------------------------------------- diversity
_LPIPS = None


def lpips_model(device):
    global _LPIPS
    if _LPIPS is None:
        import lpips  # pip install lpips (AlexNet backbone, used for EVALUATION only)
        _LPIPS = lpips.LPIPS(net="alex", verbose=False).to(device).eval()
    return _LPIPS


@torch.no_grad()
def pairwise_lpips(samples):
    """samples: (K, B, 3, H, W) in [-1,1] -> mean LPIPS over the K(K-1)/2 pairs, per item."""
    net = lpips_model(samples.device)
    K = samples.shape[0]
    d = []
    for i in range(K):
        for j in range(i + 1, K):
            d.append(net(samples[i], samples[j]).flatten())
    return torch.stack(d).mean(0).cpu().numpy()


# --------------------------------------------------------------------------- memorisation
@torch.no_grad()
def nn_distance(queries, pool, batch=512):
    """L2 distance (per pixel RMS, [0,1] units) from each query to its nearest pool item."""
    q = ((queries + 1) / 2).flatten(1)
    p = ((pool + 1) / 2).flatten(1)
    best = []
    for i in range(0, len(q), batch):
        best.append(torch.cdist(q[i:i + batch], p).min(1).values)
    return (torch.cat(best) / q.shape[1] ** 0.5).cpu().numpy()


def summarise(d: dict) -> dict:
    return {k: float(np.mean(v)) for k, v in d.items()}
