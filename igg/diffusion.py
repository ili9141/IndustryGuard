"""Conditional DDPM for inpainting: noise schedule, the three losses, DDIM sampling.

Notation (cadrage §2.4)
    y      target defective patch, x the healthy condition, m the mask, all in [-1, 1] / {0,1}
    y_t    = sqrt(abar_t) y + sqrt(1 - abar_t) eps,     eps ~ N(0, I)
    eps_θ  = UNet([y_t, x, m], t)
    ŷ0     = (y_t - sqrt(1 - abar_t) eps_θ) / sqrt(abar_t)

Losses
    A  L = E || eps - eps_θ ||²
    B  L = L_A + λp E[ w_t || (1 - m) ⊙ (ŷ0 - x) ||² ]                with w_t = abar_t
    C  L = E || (1 + λm m) ⊙ (eps - eps_θ) ||² + the same preservation term

Why w_t = abar_t: since y = x outside m, ŷ0 - x = -(sqrt(1-abar)/sqrt(abar)) (eps_θ - eps)
there, so w_t (ŷ0 - x)² = (1 - abar_t)(eps - eps_θ)²: bounded at every t. Without the
weight the term explodes as abar_t -> 0 (very noisy steps). It also means the B term is,
exactly, an extra weight (λp (1 - abar_t)) on the noise error OUTSIDE the mask — worth
keeping in mind when reading the ablation.
"""
from __future__ import annotations

import math

import torch
import torch.nn.functional as F


class Schedule:
    """Cosine schedule (Nichol & Dhariwal 2021): keeps information longer than the linear
    schedule at low resolution, which matters for 64x64 patches."""

    def __init__(self, T: int = 1000, s: float = 0.008, device="cpu"):
        t = torch.arange(T + 1, dtype=torch.float64)
        f = torch.cos(((t / T) + s) / (1 + s) * math.pi / 2) ** 2
        abar = f / f[0]
        betas = (1 - abar[1:] / abar[:-1]).clamp(max=0.999)
        self.T = T
        self.abar = torch.cumprod(1 - betas, 0).float().to(device)

    def to(self, device):
        self.abar = self.abar.to(device)
        return self


def _bc(v: torch.Tensor) -> torch.Tensor:
    return v[:, None, None, None]


def q_sample(sch: Schedule, y0, t, eps):
    ab = _bc(sch.abar[t])
    return ab.sqrt() * y0 + (1 - ab).sqrt() * eps


def loss_fn(model, sch: Schedule, x, m, y, config: str, lambda_p: float = 1.0,
            lambda_m: float = 2.0, generator=None):
    """One training loss for configuration A, B or C. x, y in [-1,1] (B,3,H,W); m (B,1,H,W)."""
    b = y.shape[0]
    t = torch.randint(0, sch.T, (b,), device=y.device, generator=generator)
    eps = torch.randn(y.shape, device=y.device, generator=generator)
    yt = q_sample(sch, y, t, eps)
    eps_hat = model(torch.cat([yt, x, m], 1), t).float()

    err = eps - eps_hat
    if config == "C":
        l_eps = ((1 + lambda_m * m) * err).pow(2).mean()
    else:
        l_eps = err.pow(2).mean()
    logs = {"l_eps": l_eps.detach()}
    loss = l_eps
    if config in ("B", "C"):
        ab = _bc(sch.abar[t])
        y0_hat = (yt - (1 - ab).sqrt() * eps_hat) / ab.sqrt()
        l_pres = (ab * ((1 - m) * (y0_hat - x)).pow(2)).mean()
        loss = loss + lambda_p * l_pres
        logs["l_pres"] = l_pres.detach()
    return loss, logs


@torch.no_grad()
def ddim_sample(model, sch: Schedule, x, m, steps: int = 50, generator=None,
                recompose: bool = False):
    """Deterministic DDIM (eta = 0), Song et al. 2021.

    recompose=False -> the RAW model output (used for every quality metric, cadrage §2.4).
    recompose=True  -> RePaint-style: after each step the region outside m is replaced by
                       the healthy x noised to the same level (Lugmayr et al. 2022), E3.
    """
    dev = x.device
    ts = torch.linspace(sch.T - 1, 0, steps, device=dev).round().long()
    y = torch.randn(x.shape, device=dev, generator=generator)
    for i, t in enumerate(ts):
        tb = t.repeat(x.shape[0])
        with torch.autocast(device_type=dev.type, dtype=torch.float16, enabled=dev.type == "cuda"):
            eps = model(torch.cat([y, x, m], 1), tb).float()
        ab = sch.abar[t]
        y0 = ((y - (1 - ab).sqrt() * eps) / ab.sqrt()).clamp(-1, 1)
        if i == len(ts) - 1:
            y = y0
            break
        eps = (y - ab.sqrt() * y0) / (1 - ab).sqrt()
        ab_prev = sch.abar[ts[i + 1]]
        y = ab_prev.sqrt() * y0 + (1 - ab_prev).sqrt() * eps
        if recompose:
            noise = torch.randn(x.shape, device=dev, generator=generator)
            known = ab_prev.sqrt() * x + (1 - ab_prev).sqrt() * noise
            y = m * y + (1 - m) * known
    if recompose:
        y = m * y + (1 - m) * x
    return y


class EMA:
    """Exponential moving average of the weights; samples are drawn from the EMA copy."""

    def __init__(self, model, decay: float = 0.999):
        import copy
        self.decay = decay
        self.model = copy.deepcopy(model).eval()
        for p in self.model.parameters():
            p.requires_grad_(False)

    @torch.no_grad()
    def update(self, model, step: int | None = None):
        # Warm-up (as in the original DDPM code): a fixed 0.999 keeps 0.999^2000 = 13.5 % of the
        # RANDOM initial weights after a 2,000-step pilot, which is enough to ruin samples.
        d = self.decay if step is None else min(self.decay, (1 + step) / (10 + step))
        for e, p in zip(self.model.parameters(), model.parameters()):
            e.mul_(d).add_(p.detach(), alpha=1 - d)
        for e, b in zip(self.model.buffers(), model.buffers()):
            e.copy_(b)
