"""Build the segmenter's training sets for each utility condition (one category at a time).

    base   = N healthy patches (empty masks) + N procedural defects        -> Proc
    extra  = N_extra (x_i, m_i) pairs drawn ONCE from the train images; condition
             Proc+Proc fills them with procedural defects, Proc+DDPM with DDPM defects.
             Ratio r uses the first r·N of them, so r = 0.5 is a subset of r = 1.
    aug    = r·N classically augmented copies of base defects               -> Proc+Aug

Everything is seeded; the DDPM is trained on the same train images only, so it has
access to no real data the segmenter does not also have.
"""
from __future__ import annotations

import numpy as np
import torch

from .data import random_patch, to_unit
from .procedural import make_defect
from .quality import generate
from .segment import classical_augment

BASE_SEED, EXTRA_SEED, AUG_SEED, PP_SEED = 2001, 2002, 2003, 2004


def base_set(images: np.ndarray, n: int):
    rng = np.random.default_rng(BASE_SEED)
    xs, ms = [], []
    for i in range(n):  # healthy patches
        x, _ = random_patch(images, rng)
        xs.append(to_unit(x)); ms.append(np.zeros(x.shape[:2], np.float32))
    for i in range(n):  # procedural defects
        x, _ = random_patch(images, rng)
        d, _ = random_patch(images, rng)
        y, m, _ = make_defect(to_unit(x), seed=int(rng.integers(2**31)), donor=to_unit(d))
        xs.append(y); ms.append(m)
    return np.stack(xs), np.stack(ms)


def extra_pairs(images: np.ndarray, n: int):
    """The (x_i, m_i, family_i) shared by Proc+Proc and Proc+DDPM, + a donor per pair."""
    rng = np.random.default_rng(EXTRA_SEED)
    xs, ms, donors, fams = [], [], [], []
    for i in range(n):
        x, _ = random_patch(images, rng)
        d, _ = random_patch(images, rng)
        fam = ("line", "blob")[i % 2]
        _, m, _ = make_defect(to_unit(x), seed=int(rng.integers(2**31)), family=fam,
                              donor=to_unit(d))
        xs.append(to_unit(x)); ms.append(m); donors.append(to_unit(d)); fams.append(fam)
    return np.stack(xs), np.stack(ms), np.stack(donors), fams


def fill_procedural(x, m, donors, fams):
    """Proc+Proc: a NEW procedural defect on each given (x_i, m_i) (same mask, new operator draw)."""
    ys = []
    for i in range(len(x)):
        y, _, _ = make_defect(x[i], seed=PP_SEED * 100000 + i, family=fams[i],
                              donor=donors[i], mask=m[i])
        ys.append(y)
    return np.stack(ys)


def fill_ddpm(model, sch, x, m, steps=50, seed=0, device="cuda"):
    """Proc+DDPM: DDPM inpainting of each (x_i, m_i), composited so that the label is
    exactly m (the raw output is what the quality metrics measure; see quality.py)."""
    X = torch.from_numpy(x).permute(0, 3, 1, 2).to(device) * 2 - 1
    M = torch.from_numpy(m)[:, None].to(device)
    G = generate(model, sch, X, M, steps=steps, seed=seed)
    G = M * G + (1 - M) * X
    return ((G + 1) / 2).clamp(0, 1).permute(0, 2, 3, 1).cpu().numpy().astype(np.float32)


def aug_set(base_x, base_m, n_extra: int):
    """Proc+Aug: n_extra augmented copies of randomly chosen BASE DEFECT patches."""
    rng = np.random.default_rng(AUG_SEED)
    half = len(base_x) // 2  # second half of the base set = the defects
    idx = half + rng.integers(0, half, n_extra)
    return classical_augment(base_x[idx], base_m[idx], rng)


def build_sets(images: np.ndarray, n_base: int, ratios, dd: dict, selected: str):
    """Every utility condition's training set for one category, as {name: (x, m)}.

    dd = {config: DDPM fills of extra_pairs(images, n_base)}, computed once by the notebook.
    Everything else is rebuilt here from its fixed seed, so the notebook and the per-GPU
    workers (igg/utility.py) get byte-identical sets without shipping gigabytes between them.
    """
    bx, bm = base_set(images, n_base)
    ex, em, edon, efam = extra_pairs(images, n_base)
    ax_, am_ = aug_set(bx, bm, n_base)
    pp = fill_procedural(ex, em, edon, efam)
    S = {"Proc": (bx, bm)}
    for r in ratios:
        k = int(r * n_base)
        S[f"Proc+Aug {r}"] = (np.concatenate([bx, ax_[:k]]), np.concatenate([bm, am_[:k]]))
        S[f"Proc+Proc {r}"] = (np.concatenate([bx, pp[:k]]), np.concatenate([bm, em[:k]]))
        S[f"Proc+DDPM {r}"] = (np.concatenate([bx, dd[selected][:k]]), np.concatenate([bm, em[:k]]))
    for c in sorted(dd):
        if c != selected:
            S[f"Proc+DDPM[{c}] 1.0"] = (np.concatenate([bx, dd[c]]), np.concatenate([bm, em]))
    return S, (ex, em, pp)
