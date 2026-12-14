"""Utility of synthetic defects: one lightweight segmenter, several training conditions,
evaluated on REAL defects of the reserved MVTec AD test set (cadrage §2.7).

Conditions (same segmenter, same number of optimisation steps, same seeds):
    Proc         N healthy patches + N procedural defects                 (base)
    Proc+Aug     base + r·N classically augmented copies of base defects
    Proc+Proc    base + r·N NEW procedural defects on the extra (x_i, m_i)   <- control
    Proc+DDPM    base + r·N DDPM defects on the SAME extra (x_i, m_i)
The Proc+Proc control isolates what the DDPM adds over simply drawing more procedural
defects (the limitation fiche 03 asks us to address).

Metrics on the real test set (256x256 full images, never used for training, tuning
or thresholds): pixel AUROC (primary, fixed a priori), image AUROC, IoU at the
threshold chosen on the procedural VALIDATION set. 95 % CIs by bootstrap over test images.
"""
from __future__ import annotations

import time

import numpy as np
import torch
import torch.nn.functional as F
from sklearn.metrics import roc_auc_score

from .unet import seg_unet

NBINS = 8192
LOGIT_LO, LOGIT_HI = -80.0, 17.0   # float32 sigmoid saturates at ~1 - 6e-8 (logit ~16.6)


# --------------------------------------------------------------------------- data
def classical_augment(x, m, rng):
    """Flips / 90° rotations + brightness, contrast and Gaussian noise. x (N,H,W,3) [0,1]."""
    x, m = x.copy(), m.copy()
    for i in range(len(x)):
        k = int(rng.integers(4))
        x[i] = np.rot90(x[i], k); m[i] = np.rot90(m[i], k)
        if rng.integers(2):
            x[i] = x[i][:, ::-1]; m[i] = m[i][:, ::-1]
        c = rng.uniform(0.8, 1.2); b = rng.uniform(-0.08, 0.08)
        x[i] = np.clip((x[i] - x[i].mean()) * c + x[i].mean() + b
                       + rng.normal(0, 0.02, x[i].shape), 0, 1)
    return x.astype(np.float32), m.astype(np.float32)


def to_t(x, m, device):
    X = torch.from_numpy(np.ascontiguousarray(x)).permute(0, 3, 1, 2).float().to(device)
    M = torch.from_numpy(np.ascontiguousarray(m))[:, None].float().to(device)
    return X, M


# --------------------------------------------------------------------------- training
def dice_bce(logits, target):
    bce = F.binary_cross_entropy_with_logits(logits, target)
    p = torch.sigmoid(logits)
    inter = (p * target).sum((1, 2, 3))
    dice = 1 - (2 * inter + 1) / (p.sum((1, 2, 3)) + target.sum((1, 2, 3)) + 1)
    return bce + dice.mean()


def train_segmenter(X, M, steps=3000, batch=64, lr=1e-3, seed=0, device="cuda"):
    """X (N,3,64,64) in [0,1], M (N,1,64,64) on device. Fixed step budget for every condition."""
    torch.manual_seed(seed)
    model = seg_unet().to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=lr, total_steps=steps, pct_start=0.1)
    g = torch.Generator(device="cpu").manual_seed(seed)
    # fp16 autocast needs a GradScaler: the first full run (2026-12-13) trained without one,
    # and of four leather runs one ended with NaN weights and the others scattered from
    # 0.54 to 0.95 pixel AUROC across seeds. The scaler skips any step whose gradients
    # overflow, and the clip bounds the rest.
    use_amp = device != "cpu"
    torch.backends.cudnn.benchmark = True   # fixed input shape: let cuDNN pick its fastest kernels
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
    model.train()
    model.loss_log = []
    t0 = time.time()
    for step in range(steps):
        idx = torch.randint(0, len(X), (batch,), generator=g).to(device)
        with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=use_amp):
            loss = dice_bce(model(X[idx] * 2 - 1).float(), M[idx])
        opt.zero_grad(set_to_none=True)
        scaler.scale(loss).backward()
        scaler.unscale_(opt)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        scaler.step(opt); scaler.update(); sched.step()
        if step % 250 == 0 or step == steps - 1:
            model.loss_log.append((step, float(loss.detach())))
    if not all(torch.isfinite(p).all() for p in model.parameters()):
        raise FloatingPointError(f"segmenter seed {seed}: non-finite weights after training")
    model.eval()
    return model, time.time() - t0


@torch.no_grad()
def predict(model, images, device="cuda", batch=16):
    """images uint8 (N,H,W,3) or float [0,1] -> probability maps (N,H,W) float32."""
    out = []
    for i in range(0, len(images), batch):
        x = torch.from_numpy(np.asarray(images[i:i + batch])).float().to(device)
        if x.max() > 1.5:
            x = x / 255.0
        x = x.permute(0, 3, 1, 2) * 2 - 1
        out.append(torch.sigmoid(model(x)).float()[:, 0].cpu())
    return torch.cat(out).numpy()


# --------------------------------------------------------------------------- metrics
def choose_threshold(prob, mask):
    """Threshold maximising dataset-level IoU on the procedural VALIDATION set."""
    best = (0.5, -1.0)
    for t in np.linspace(0.05, 0.95, 19):
        pred = prob > t
        inter = np.logical_and(pred, mask > 0).sum()
        union = np.logical_or(pred, mask > 0).sum()
        iou = inter / max(union, 1)
        if iou > best[1]:
            best = (float(t), float(iou))
    return best


def image_score(prob, k=100):
    """Image-level anomaly score: mean of the k most anomalous pixels."""
    flat = prob.reshape(len(prob), -1)
    return np.sort(flat, 1)[:, -k:].mean(1)


def evaluate(prob, test, threshold):
    masks, labels = test["masks"], test["labels"]
    pix = roc_auc_score(masks.reshape(-1), prob.reshape(-1))
    img = roc_auc_score(labels, image_score(prob))
    d = labels == 1
    pred = prob[d] > threshold
    inter = np.logical_and(pred, masks[d] > 0).sum()
    union = np.logical_or(pred, masks[d] > 0).sum()
    per_type = {}
    for t in np.unique(test["types"]):
        if t == "good":
            continue
        sel = (test["types"] == t) | (labels == 0)
        per_type[str(t)] = float(roc_auc_score(masks[sel].reshape(-1), prob[sel].reshape(-1)))
    return {"pixel_auroc": float(pix), "image_auroc": float(img),
            "iou": float(inter / max(union, 1)), "pixel_auroc_by_type": per_type}


def score_bins(prob):
    """Bin index of each pixel score, on the LOGIT scale.

    Corrected 2026-12-14: the first full run binned the probability itself into 2048 equal
    bins. Almost every pixel of a real test image scores below 1/2048, so positives and
    negatives tied in bin 0 and the binned AUROC came out ~0.01-0.07 BELOW the exact one;
    the bootstrap intervals then often did not contain their own point estimate (leather
    Proc: mean 0.8775, interval [0.808, 0.884]). Logit bins keep small scores apart;
    `binned_vs_exact` in igg/utility.py checks the agreement on every run."""
    p = np.clip(prob.astype(np.float64), 1e-30, 1 - 1e-7)
    z = np.log(p) - np.log1p(-p)
    b = ((z - LOGIT_LO) / (LOGIT_HI - LOGIT_LO) * NBINS).astype(np.int64)
    return np.clip(b, 0, NBINS - 1)


def histograms(prob, masks):
    """Per-image histograms of positive / negative pixel scores (for a fast bootstrap)."""
    b = score_bins(prob).reshape(len(prob), -1)
    m = masks.reshape(len(masks), -1) > 0
    pos = np.stack([np.bincount(b[i][m[i]], minlength=NBINS) for i in range(len(b))])
    neg = np.stack([np.bincount(b[i][~m[i]], minlength=NBINS) for i in range(len(b))])
    return pos.astype(np.int32), neg.astype(np.int32)


def auroc_from_hist(pos, neg):
    """AUROC from binned score histograms (ties counted as 1/2). pos, neg: (..., NBINS)."""
    pos, neg = np.asarray(pos, np.float64), np.asarray(neg, np.float64)
    cneg = np.cumsum(neg, -1) - neg
    num = (pos * (cneg + 0.5 * neg)).sum(-1)
    return num / np.maximum(pos.sum(-1) * neg.sum(-1), 1)


def bootstrap(hists_by_run: dict, n=1000, seed=0):
    """hists_by_run: {condition: [(pos, neg) per seed]}. Resamples TEST IMAGES (same draw
    for every condition, so differences are paired) and returns, per condition, the 95 %
    interval of the seed-averaged pixel AUROC, plus the resampled values for paired deltas."""
    any_pos = next(iter(hists_by_run.values()))[0][0]
    n_img = len(any_pos)
    rng = np.random.default_rng(seed)
    draws = rng.integers(0, n_img, (n, n_img))
    W = np.stack([np.bincount(d, minlength=n_img) for d in draws]).astype(np.float64)  # (n, n_img)
    vals = {}
    for cond, runs in hists_by_run.items():
        v = np.zeros(n)
        for pos, neg in runs:
            v += auroc_from_hist(W @ pos.astype(np.float64), W @ neg.astype(np.float64))
        vals[cond] = v / len(runs)
    ci = {c: (float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))) for c, v in vals.items()}
    return ci, vals
