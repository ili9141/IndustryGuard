"""MVTec AD loading, the frozen train/val split and patch sampling.

Rules this module enforces (cadrage §2.2):
  * the healthy *train* folder is split BY IMAGE into train / val (80/20, seed 0)
    before any synthesis, and the file lists are written to disk;
  * the official *test* folder (real defects) is only ever read by
    `load_test_set`, which is called by the final evaluation and nothing else.
"""
from __future__ import annotations

import json
import os
from pathlib import Path

import cv2
import numpy as np

from . import CATEGORIES, IMG, PATCH


# --------------------------------------------------------------------------- discovery
def find_mvtec_root(hint: str | None = None) -> Path:
    """Return the folder that contains `leather/train/good`.

    Looks at `hint`, then $IGG_DATA, then anything under /kaggle/input (depth <= 4),
    because the Kaggle mirrors of MVTec AD nest the categories at different depths.
    """
    for base in [hint, os.environ.get("IGG_DATA"), "/kaggle/input"]:
        if not base or not Path(base).is_dir():
            continue
        base = Path(base)
        for root, dirs, _ in os.walk(base):
            if Path(root, "leather", "train", "good").is_dir():
                return Path(root)
            if root.count(os.sep) - str(base).count(os.sep) >= 4:
                dirs[:] = []
    raise FileNotFoundError("MVTec AD not found: pass a path or set IGG_DATA")


def _read_rgb(path: Path, size: int = IMG) -> np.ndarray:
    img = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if img is None:
        raise IOError(f"cannot read {path}")
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    return cv2.resize(img, (size, size), interpolation=cv2.INTER_AREA)


# --------------------------------------------------------------------------- split
def make_split(root: Path, out: Path, seed: int = 0, val_frac: float = 0.2,
               categories=CATEGORIES) -> dict:
    """Frozen per-image split of the healthy train folder. Written once, then reused."""
    if out.exists():
        return json.loads(out.read_text())
    rng = np.random.default_rng(seed)
    split = {}
    for cat in categories:
        files = sorted(p.name for p in (root / cat / "train" / "good").glob("*.png"))
        idx = rng.permutation(len(files))
        n_val = int(round(val_frac * len(files)))
        split[cat] = {
            "train": sorted(files[i] for i in idx[n_val:]),
            "val": sorted(files[i] for i in idx[:n_val]),
        }
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(split, indent=1))
    return split


def load_healthy(root: Path, split: dict, part: str, categories=CATEGORIES) -> dict:
    """{category: uint8 array (N, 256, 256, 3)} for part in {'train', 'val'}."""
    return {
        cat: np.stack([_read_rgb(root / cat / "train" / "good" / f) for f in split[cat][part]])
        for cat in categories
    }


# --------------------------------------------------------------------------- patches
def random_patch(images: np.ndarray, rng: np.random.Generator, size: int = PATCH,
                 augment: bool = True) -> tuple[np.ndarray, dict]:
    """One random crop (with flips / 90° rotations) from a stack of images."""
    i = int(rng.integers(len(images)))
    r = int(rng.integers(IMG - size + 1))
    c = int(rng.integers(IMG - size + 1))
    p = images[i, r:r + size, c:c + size]
    k, flip = 0, False
    if augment:
        k = int(rng.integers(4))
        flip = bool(rng.integers(2))
        p = np.rot90(p, k)
        if flip:
            p = p[:, ::-1]
    return np.ascontiguousarray(p), {"img": i, "row": r, "col": c, "rot90": k, "flip": flip}


def to_unit(x: np.ndarray) -> np.ndarray:
    """uint8 HWC -> float32 HWC in [0, 1]."""
    return x.astype(np.float32) / 255.0


# --------------------------------------------------------------------------- real test set
def load_test_set(root: Path, cat: str, size: int = IMG) -> dict:
    """Official MVTec test set (real defects). RESERVED FOR THE FINAL EVALUATION.

    Returns images (N,256,256,3 uint8), masks (N,256,256 uint8 {0,1}),
    labels (N,) 0 = good / 1 = defective, and the defect type of each image.
    """
    imgs, masks, labels, types = [], [], [], []
    for tdir in sorted((root / cat / "test").iterdir()):
        for f in sorted(tdir.glob("*.png")):
            imgs.append(_read_rgb(f, size))
            if tdir.name == "good":
                masks.append(np.zeros((size, size), np.uint8))
                labels.append(0)
            else:
                g = cv2.imread(str(root / cat / "ground_truth" / tdir.name / f"{f.stem}_mask.png"),
                               cv2.IMREAD_GRAYSCALE)
                g = cv2.resize(g, (size, size), interpolation=cv2.INTER_NEAREST)
                masks.append((g > 127).astype(np.uint8))
                labels.append(1)
            types.append(tdir.name)
    return {"images": np.stack(imgs), "masks": np.stack(masks),
            "labels": np.array(labels), "types": np.array(types)}
