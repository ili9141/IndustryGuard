"""Diagnose a checkpoint: sample with the RAW weights and with the EMA weights, with DDIM
and with plain DDPM ancestral sampling, on the same validation pairs.

    python -m igg.diagnose --ckpt path/to/last.pt --out diag
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from .data import find_mvtec_root, load_healthy, make_split
from .diffusion import Schedule, ddim_sample
from .pairs import batch_to_tensors, fixed_pairs
from .train_ddpm import VAL_SEED, save_grid
from .unet import ddpm_unet


@torch.no_grad()
def ddpm_ancestral(model, sch, x, m, generator=None):
    """Reference sampler (Ho et al. 2020, Alg. 2) — 1000 steps, no DDIM shortcut."""
    abar = sch.abar
    alpha = torch.cat([abar[:1], abar[1:] / abar[:-1]])
    y = torch.randn(x.shape, device=x.device, generator=generator)
    for t in range(sch.T - 1, -1, -1):
        tb = torch.full((x.shape[0],), t, device=x.device, dtype=torch.long)
        eps = model(torch.cat([y, x, m], 1), tb).float()
        mean = (y - (1 - alpha[t]) / (1 - abar[t]).sqrt() * eps) / alpha[t].sqrt()
        if t > 0:
            var = (1 - abar[t - 1]) / (1 - abar[t]) * (1 - alpha[t])
            y = mean + var.sqrt() * torch.randn(x.shape, device=x.device, generator=generator)
        else:
            y = mean
    return y.clamp(-1, 1)


def offmask(G, X, M):
    return float((((G - X) ** 2).mean(1, keepdim=True) * (1 - M)).sum() / (1 - M).sum() / 4)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--out", default="diag")
    ap.add_argument("--n", type=int, default=8)
    ap.add_argument("--ancestral", action="store_true")
    a = ap.parse_args()
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    root = find_mvtec_root()
    split = make_split(root, Path("splits/split.json"))
    val = load_healthy(root, split, "val")
    xs, ms, ys = [], [], []
    for fam, seed in (("line", VAL_SEED), ("blob", VAL_SEED + 1)):
        x, m, y, _ = fixed_pairs(val, a.n // 2, seed, fam)
        xs.append(x); ms.append(m); ys.append(y)
    X, M, Y = batch_to_tensors(np.concatenate(xs), np.concatenate(ms), np.concatenate(ys), dev)

    s = torch.load(a.ckpt, map_location=dev)
    sch = Schedule(device=dev)
    report = {"step": s["step"]}
    for name in ("model", "ema"):
        net = ddpm_unet().to(dev).eval()
        net.load_state_dict(s[name])
        # one-step check: at small t, does the network denoise the TRUE target?
        for t in (10, 200, 600):
            tb = torch.full((len(X),), t, device=dev, dtype=torch.long)
            eps = torch.randn(Y.shape, device=dev, generator=torch.Generator(device=dev).manual_seed(t))
            ab = sch.abar[t]
            yt = ab.sqrt() * Y + (1 - ab).sqrt() * eps
            e = net(torch.cat([yt, X, M], 1), tb).float()
            report[f"{name}_eps_mse_t{t}"] = float(((e - eps) ** 2).mean())
        g = torch.Generator(device=dev).manual_seed(0)
        G = ddim_sample(net, sch, X, M, steps=50, generator=g)
        report[f"{name}_ddim50_offmask"] = offmask(G, X, M)
        save_grid(out / f"{name}_ddim50.png", X, M, Y, G)
        if a.ancestral:
            g = torch.Generator(device=dev).manual_seed(0)
            G = ddpm_ancestral(net, sch, X, M, g)
            report[f"{name}_ddpm1000_offmask"] = offmask(G, X, M)
            save_grid(out / f"{name}_ddpm1000.png", X, M, Y, G)
    print(json.dumps(report, indent=1))
    (out / "report.json").write_text(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()
