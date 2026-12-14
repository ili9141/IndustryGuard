"""Torch datasets of procedural triplets (x, m, y).

`PairStream` is deterministic per index: sample i is built from the seed (base_seed, i).
With the same base seed and a sequential sampler, configurations A, B and C see
EXACTLY the same patches, masks and defects in the same order — the equal-budget,
same-data condition of the ablation (cadrage §2.4).
"""
from __future__ import annotations

import cv2
import numpy as np
import torch
from torch.utils.data import Dataset

from .data import random_patch, to_unit
from .procedural import make_defect

cv2.setNumThreads(0)  # data workers run in parallel already


def to_tensor(img_hwc01: np.ndarray) -> torch.Tensor:
    """float [0,1] HWC -> float [-1,1] CHW."""
    return torch.from_numpy(np.ascontiguousarray(img_hwc01)).permute(2, 0, 1) * 2 - 1


def build_sample(healthy: dict, seed_seq, family: str | None = None):
    """One procedural triplet from a seed sequence. Returns x, m, y (float [0,1]) and metadata."""
    rng = np.random.default_rng(seed_seq)
    cats = sorted(healthy)
    cat = cats[int(rng.integers(len(cats)))]
    x, src = random_patch(healthy[cat], rng)
    donor, _ = random_patch(healthy[cat], rng)
    y, m, meta = make_defect(to_unit(x), seed=int(rng.integers(2**31)), family=family,
                             donor=to_unit(donor))
    meta.update(category=cat, source=src)
    return to_unit(x), m, y, meta


class PairStream(Dataset):
    def __init__(self, healthy: dict, length: int, base_seed: int = 0,
                 family: str | None = None, offset: int = 0):
        self.healthy = healthy        # {category: uint8 (N,256,256,3)}
        self.length = length
        self.base_seed = base_seed
        self.family = family
        self.offset = offset          # resume: skip the samples already consumed

    def __len__(self):
        return self.length

    def __getitem__(self, i):
        x, m, y, _ = build_sample(self.healthy, [self.base_seed, self.offset + i], self.family)
        return to_tensor(x), torch.from_numpy(m)[None], to_tensor(y)


def fixed_pairs(healthy: dict, n: int, base_seed: int, family: str | None = None):
    """A frozen list of n triplets (+ metadata): validation and evaluation sets."""
    xs, ms, ys, metas = [], [], [], []
    for i in range(n):
        x, m, y, meta = build_sample(healthy, [base_seed, i], family)
        xs.append(x); ms.append(m); ys.append(y); metas.append(meta)
    return np.stack(xs), np.stack(ms), np.stack(ys), metas


def batch_to_tensors(x, m, y, device):
    """numpy [0,1] stacks -> tensors in model space ([-1,1], masks (B,1,H,W))."""
    X = torch.from_numpy(x).permute(0, 3, 1, 2).to(device) * 2 - 1
    M = torch.from_numpy(m)[:, None].to(device)
    Y = torch.from_numpy(y).permute(0, 3, 1, 2).to(device) * 2 - 1
    return X, M, Y
