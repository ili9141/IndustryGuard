"""Train one DDPM inpainting configuration (A, B or C).

    python -m igg.train_ddpm --config C --steps 30000 --out runs/C

Equal budget across configurations: same architecture, steps, batch size, learning
rate, seed, data stream (PairStream is deterministic per index) and noise stream.
Only the loss differs.

Kaggle safety: a hard wall-clock cap (--time-cap-min). If it is reached the run saves
and stops cleanly, and the number of steps actually done is recorded in meta.json.
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from .data import find_mvtec_root, load_healthy, make_split
from .diffusion import EMA, Schedule, ddim_sample, loss_fn
from .pairs import PairStream, batch_to_tensors, fixed_pairs
from .unet import ddpm_unet, n_params

VAL_SEED = 1000  # validation pairs are drawn from the VAL images with this seed


def save_grid(path: Path, x, m, y, gen):
    """Rows: healthy x | mask | procedural target y | generated (raw) | |gen - x|."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    def show(t):
        return ((t.permute(0, 2, 3, 1).cpu().numpy() + 1) / 2).clip(0, 1)

    xs, ys, gs = show(x), show(y), show(gen)
    ms = m[:, 0].cpu().numpy()
    diff = np.abs(gs - xs).mean(-1)
    n = xs.shape[0]
    fig, ax = plt.subplots(5, n, figsize=(1.3 * n, 6.8))
    for j in range(n):
        for r, (img, cmap) in enumerate([(xs[j], None), (ms[j], "gray"), (ys[j], None),
                                         (gs[j], None), (diff[j], "magma")]):
            ax[r, j].imshow(img, cmap=cmap, vmin=0, vmax=1 if r < 4 else 0.5)
            ax[r, j].axis("off")
    for r, name in enumerate(["healthy x", "mask m", "procedural y", "DDPM (raw)", "|gen - x|"]):
        ax[r, 0].set_title(name, fontsize=7, loc="left")
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", choices=["A", "B", "C"], required=True)
    ap.add_argument("--steps", type=int, default=30000)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--warmup", type=int, default=500)
    ap.add_argument("--ema", type=float, default=0.999)
    ap.add_argument("--lambda-p", type=float, default=1.0)
    ap.add_argument("--lambda-m", type=float, default=2.0)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--data", default=None)
    ap.add_argument("--split", default="splits/split.json")
    ap.add_argument("--out", required=True)
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--time-cap-min", type=float, default=150)
    ap.add_argument("--ckpt-every-min", type=float, default=15)
    ap.add_argument("--log-every", type=int, default=50)
    ap.add_argument("--sample-steps", type=int, default=50)
    ap.add_argument("--sample-every", type=int, default=5000, help="intermediate sample grids")
    args = ap.parse_args()

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    torch.backends.cudnn.benchmark = True

    root = find_mvtec_root(args.data)
    split = make_split(root, Path(args.split))
    healthy = load_healthy(root, split, "train")
    val = load_healthy(root, split, "val")
    print({c: v.shape for c, v in healthy.items()}, "val", {c: v.shape for c, v in val.items()},
          flush=True)

    model = ddpm_unet().to(dev)
    ema = EMA(model, args.ema)
    sch = Schedule(device=dev)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.0)
    scaler = torch.amp.GradScaler("cuda", enabled=dev.type == "cuda")
    gen = torch.Generator(device=dev).manual_seed(args.seed)
    step = 0

    ckpt = out / "last.pt"
    if ckpt.exists():  # resume
        s = torch.load(ckpt, map_location=dev)
        model.load_state_dict(s["model"]); ema.model.load_state_dict(s["ema"])
        opt.load_state_dict(s["opt"]); scaler.load_state_dict(s["scaler"])
        gen.set_state(s["gen"].cpu()); step = s["step"]  # generator state is a CPU ByteTensor
        print(f"resumed at step {step}", flush=True)
    start_step = step

    def save(path):
        torch.save({"model": model.state_dict(), "ema": ema.model.state_dict(),
                    "opt": opt.state_dict(), "scaler": scaler.state_dict(),
                    "gen": gen.get_state(), "step": step}, path)

    ds = PairStream(healthy, (args.steps - step) * args.batch, base_seed=args.seed,
                    offset=step * args.batch)
    dl = DataLoader(ds, batch_size=args.batch, shuffle=False, num_workers=args.workers,
                    pin_memory=dev.type == "cuda", drop_last=True,
                    persistent_workers=args.workers > 0, prefetch_factor=4 if args.workers else None)

    meta = {"config": args.config, "args": vars(args), "params": n_params(model),
            "device": torch.cuda.get_device_name(0) if dev.type == "cuda" else "cpu",
            "torch": torch.__version__}
    print(json.dumps(meta), flush=True)

    # fixed validation pairs (val images, never seen in training): 8 lines + 8 blobs
    xs, ms, ys = [], [], []
    for fam, seed in (("line", VAL_SEED), ("blob", VAL_SEED + 1)):
        x, m, y, _ = fixed_pairs(val, 8, seed, fam)
        xs.append(x); ms.append(m); ys.append(y)
    VX, VM, VY = batch_to_tensors(np.concatenate(xs), np.concatenate(ms), np.concatenate(ys), dev)

    def snapshot(name):
        g = torch.Generator(device=dev).manual_seed(0)
        G = ddim_sample(ema.model, sch, VX, VM, steps=args.sample_steps, generator=g)
        save_grid(out / name, VX, VM, VY, G)
        return G

    log = open(out / "train_log.jsonl", "a")
    t0 = time.time()
    last_ckpt = t0
    stopped_by_cap = False
    acc = {}
    model.train()
    t_ready = time.time()
    wait = 0.0
    for x, m, y in dl:
        wait += time.time() - t_ready  # time spent waiting for the data workers
        x, m, y = (v.to(dev, non_blocking=True) for v in (x, m, y))
        lr = args.lr * min(1.0, (step + 1) / args.warmup)
        for g in opt.param_groups:
            g["lr"] = lr
        with torch.autocast(device_type=dev.type, dtype=torch.float16, enabled=dev.type == "cuda"):
            loss, logs = loss_fn(model, sch, x, m, y, args.config, args.lambda_p, args.lambda_m, gen)
        opt.zero_grad(set_to_none=True)
        scaler.scale(loss).backward()
        scaler.unscale_(opt)
        gnorm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        scaler.step(opt)
        scaler.update()
        ema.update(model, step)
        step += 1

        for k, v in {"loss": loss.detach(), **logs}.items():
            acc[k] = acc.get(k, 0.0) + float(v)
        if step % args.log_every == 0:
            el = time.time() - t0
            rec = {"step": step, "elapsed_s": round(el, 1), "lr": lr, "gnorm": float(gnorm),
                   "data_wait_s": round(wait / args.log_every, 4),
                   **{k: v / args.log_every for k, v in acc.items()}}
            acc, wait = {}, 0.0
            log.write(json.dumps(rec) + "\n"); log.flush()
            print(rec, flush=True)
        if args.sample_every and step % args.sample_every == 0:
            snapshot(f"samples_{args.config}_step{step:06d}.png")
            model.train()
        if time.time() - last_ckpt > args.ckpt_every_min * 60:
            save(ckpt); last_ckpt = time.time()
        if time.time() - t0 > args.time_cap_min * 60:
            stopped_by_cap = True
            print(f"time cap reached at step {step}", flush=True)
            break
        t_ready = time.time()

    train_s = time.time() - t0
    save(ckpt)
    torch.save(ema.model.state_dict(), out / f"ema_{args.config}.pt")

    G = snapshot(f"samples_{args.config}.png")
    off = (((G - VX) ** 2).mean(1, keepdim=True) * (1 - VM)).sum() / (1 - VM).sum() / 4
    inside = (((G - VX) ** 2).mean(1, keepdim=True) * VM).sum() / VM.sum() / 4

    meta.update(steps_done=step, train_seconds=round(train_s, 1),
                sec_per_step=round(train_s / max(1, step - start_step), 4),
                stopped_by_time_cap=stopped_by_cap,
                quick_val={"offmask_mse01": float(off), "inmask_mse01": float(inside)})
    (out / "meta.json").write_text(json.dumps(meta, indent=1))
    print(json.dumps(meta), flush=True)


if __name__ == "__main__":
    main()
