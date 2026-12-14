"""Protocol P: procedural masks and defect operators.

A sample is a triplet (x, m, y):
    x  healthy 64x64 patch, float32 HWC in [0, 1]
    m  binary mask, float32 HW in {0, 1}
    y  defective patch, with y == x EXACTLY outside m (asserted below)

Mask families (imposed by fiche 03)
    line  thin strokes: cubic Bézier curve, 1-3 px thick
    blob  closed shape: jittered polygon, then smoothed (blur + threshold)

Operators (cadrage §2.3)
    scratch     darken or brighten along the stroke                (line family)
    stain       pull colour / intensity towards a tint, soft profile (blob family)
    alteration  blur, noise, or transplant of another healthy region (both families)

Every sample carries metadata (seed, family, operator, severity, parameters) so it can
be regenerated exactly. Parameter ranges are fixed a priori, never tuned on real defects.
"""
from __future__ import annotations

import cv2
import numpy as np

from . import PATCH

SEVERITY_AMPLITUDE = {1: 0.15, 2: 0.30, 3: 0.50}
FAMILIES = ("line", "blob")
OPERATORS = {"line": ("scratch", "alteration"), "blob": ("stain", "alteration")}


# --------------------------------------------------------------------------- masks
def line_mask(rng: np.random.Generator, size: int = PATCH) -> tuple[np.ndarray, dict]:
    """Thin stroke along a cubic Bézier curve, 1-3 px thick."""
    for _ in range(20):
        p0 = rng.uniform(0.1 * size, 0.9 * size, 2)
        ang = rng.uniform(0, np.pi)
        length = rng.uniform(0.35 * size, 0.9 * size)
        d = np.array([np.cos(ang), np.sin(ang)])
        n = np.array([-d[1], d[0]])
        p3 = p0 + d * length
        p1 = p0 + d * length / 3 + n * rng.uniform(-0.3, 0.3) * length
        p2 = p0 + d * 2 * length / 3 + n * rng.uniform(-0.3, 0.3) * length
        t = np.linspace(0, 1, 120)[:, None]
        pts = ((1 - t) ** 3 * p0 + 3 * (1 - t) ** 2 * t * p1
               + 3 * (1 - t) * t ** 2 * p2 + t ** 3 * p3)
        thick = int(rng.integers(1, 4))
        m = np.zeros((size, size), np.uint8)
        cv2.polylines(m, [np.round(pts).astype(np.int32)], False, 1, thickness=thick)
        if m.sum() >= 12:
            return m.astype(np.float32), {"thickness": thick, "length": float(length),
                                          "angle": float(ang)}
    raise RuntimeError("line mask failed")


def blob_mask(rng: np.random.Generator, size: int = PATCH) -> tuple[np.ndarray, dict]:
    """Closed shape: polygon with jittered radii, Gaussian-smoothed and re-thresholded."""
    for _ in range(20):
        c = rng.uniform(0.25 * size, 0.75 * size, 2)
        r = rng.uniform(0.08 * size, 0.25 * size)
        k = int(rng.integers(7, 13))
        ang = np.sort(rng.uniform(0, 2 * np.pi, k))
        rad = r * (1 + rng.uniform(-0.45, 0.45, k))
        pts = np.stack([c[0] + rad * np.cos(ang), c[1] + rad * np.sin(ang)], 1)
        m = np.zeros((size, size), np.float32)
        cv2.fillPoly(m, [np.round(pts).astype(np.int32)], 1.0)
        m = (cv2.GaussianBlur(m, (0, 0), 2.0) > 0.5).astype(np.float32)
        if m.sum() >= 30:
            return m, {"radius": float(r), "vertices": k}
    raise RuntimeError("blob mask failed")


def make_mask(family: str, rng: np.random.Generator, size: int = PATCH):
    return line_mask(rng, size) if family == "line" else blob_mask(rng, size)


# --------------------------------------------------------------------------- operators
def _profile(m: np.ndarray, sigma: float) -> np.ndarray:
    """Soft profile INSIDE the mask: 1 in the core, fading towards the border, 0 outside."""
    p = cv2.GaussianBlur(m, (0, 0), sigma) * m
    return p / max(float(p.max()), 1e-6)


def apply_operator(x: np.ndarray, m: np.ndarray, family: str, op: str, severity: int,
                   rng: np.random.Generator, donor: np.ndarray | None = None):
    """Return (y, params). x float32 HWC [0,1]; donor = another healthy patch (transplant)."""
    a = SEVERITY_AMPLITUDE[severity]
    p = _profile(m, 0.8 if family == "line" else 2.0)[..., None]
    params = {"amplitude": a}

    if op == "scratch":
        sign = float(rng.choice([-1.0, 1.0]))
        tint = 1 + rng.uniform(-0.15, 0.15, 3)
        y = x + sign * a * p * tint
        params.update(sign=sign)
    elif op == "stain":
        # Shift the patch's OWN colour (darker / lighter / slightly tinted) and keep the
        # grain: real colour and liquid defects on leather / tile are not saturated paint.
        # (A first version pulled towards a random RGB colour: purple and cyan blobs that
        # no real test defect resembles — corrected 2026-12-13 after inspecting a grid.)
        mean = x.reshape(-1, 3).mean(0)
        target = np.clip(mean * rng.uniform(0.45, 1.35) + rng.uniform(-0.12, 0.12, 3), 0, 1)
        alpha = min(1.0, 2.0 * a)
        y = x + alpha * p * (target - mean).astype(np.float32)
        params.update(target=target.round(3).tolist(), alpha=alpha)
    elif op == "alteration":
        kind = str(rng.choice(["blur", "noise", "transplant"] if donor is not None
                              else ["blur", "noise"]))
        alpha = min(1.0, 2.0 * a)
        if kind == "blur":
            xb = cv2.GaussianBlur(x, (0, 0), float(rng.uniform(1.5, 3.0)))
            y = x + alpha * p * (xb - x)
            # a blur alone is nearly invisible on a flat region: add a small shift
            y = y + rng.choice([-1, 1]) * 0.3 * a * p
        elif kind == "noise":
            y = x + p * a * 0.6 * rng.standard_normal(x.shape).astype(np.float32)
        else:
            # healthy-on-healthy is invisible on a stochastic texture: offset the donor's
            # brightness so the transplanted region is actually a (CutPaste-like) defect
            shift = float(rng.choice([-1, 1])) * rng.uniform(0.5, 1.0) * a
            y = x * (1 - alpha * p) + np.clip(donor + shift, 0, 1) * alpha * p
            params.update(shift=shift)
        params.update(kind=kind, alpha=alpha)
    else:
        raise ValueError(op)

    y = np.clip(y, 0.0, 1.0).astype(np.float32)
    # hard guarantee of protocol P: identical outside the mask
    y = np.where(m[..., None] > 0, y, x)
    return y, params


def make_defect(x: np.ndarray, seed: int, family: str | None = None, op: str | None = None,
                severity: int | None = None, donor: np.ndarray | None = None,
                mask: np.ndarray | None = None):
    """Full procedural sample from a healthy patch. Deterministic in `seed`.

    `mask` lets a caller reuse a given mask (Proc+Proc control uses the SAME masks
    as Proc+DDPM). Returns (y, m, meta).
    """
    rng = np.random.default_rng(seed)
    family = family or str(rng.choice(FAMILIES))
    if mask is None:
        m, mparams = make_mask(family, rng, x.shape[0])
    else:
        m, mparams = mask.astype(np.float32), {"given": True}
    op = op or str(rng.choice(OPERATORS[family]))
    severity = severity or int(rng.integers(1, 4))
    y, oparams = apply_operator(x, m, family, op, severity, rng, donor)
    assert np.array_equal(y[m == 0], x[m == 0]), "protocol P violated: y != x outside m"
    meta = {"seed": int(seed), "family": family, "operator": op, "severity": severity,
            "mask": mparams, "op": oparams}
    return y, m, meta
