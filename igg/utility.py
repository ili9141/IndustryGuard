"""The utility study for ONE category, run as its own process so that leather and tile
train in parallel on the two GPUs of a Kaggle T4 x2 machine.

A segmenter run takes ~6 min on a T4 (measured 2026-12-14: 370 s of training, 13 s to
predict and score). 2 categories x 9 conditions x 3 seeds = 54 runs is ~6 h on one GPU,
~3 h on two. A process per GPU rather than threads: CUDA cannot be used in a forked child
once the parent has touched it, and the notebook already has (DDPM sampling).

    python -m igg.utility job.json     # written by the notebook, section 7
"""
import json
import pickle
import sys
import time
from pathlib import Path

import numpy as np
import torch

from . import conditions, data, segment


def run_category(cat, sets, valseg, test, seeds, steps, device, log=print):
    """Train one segmenter per (condition, seed); score it on the REAL test set.
    Threshold chosen on the procedural validation set, never on the test set."""
    res, hist, probs = [], {}, {}
    t0 = time.time()
    for cond, (sx, sm) in sets.items():
        X, M = segment.to_t(sx, sm, device)
        for seed in seeds:
            model, secs = segment.train_segmenter(X, M, steps=steps, seed=seed, device=device.type)
            vprob = segment.predict(model, valseg[0], device.type)
            thr, viou = segment.choose_threshold(vprob, valseg[1])
            prob = segment.predict(model, test["images"], device.type)
            ev = segment.evaluate(prob, test, thr)
            res.append({"category": cat, "condition": cond, "seed": seed, "threshold": thr,
                        "val_iou": viou, "train_s": secs, **ev})
            h = segment.histograms(prob, test["masks"])
            hist.setdefault(cond, []).append(h)
            binned = float(segment.auroc_from_hist(h[0].sum(0), h[1].sum(0)))
            ev["pixel_auroc_binned"] = binned
            if abs(binned - ev["pixel_auroc"]) > 0.002:   # the bootstrap must describe this run
                log(f"WARNING binned AUROC {binned:.4f} differs from exact {ev['pixel_auroc']:.4f}")
            if seed == 0:
                probs[cond] = prob.astype(np.float16)
            log(f"[{(time.time() - t0) / 60:5.1f} min] {cat:7s} {cond:20s} seed {seed}  "
                f"pixel AUROC {ev['pixel_auroc']:.4f}  image AUROC {ev['image_auroc']:.4f}  "
                f"IoU {ev['iou']:.4f}  (binned {binned:.4f})")
        del X, M
    return res, hist, probs


def main(job_path: str) -> None:
    job = json.loads(Path(job_path).read_text())
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    cat = job["category"]
    root = data.find_mvtec_root()
    split = json.loads(Path(job["split"]).read_text())
    h_tr = data.load_healthy(root, split, "train", (cat,))[cat]
    h_va = data.load_healthy(root, split, "val", (cat,))[cat]
    test = data.load_test_set(root, cat)
    dd = dict(np.load(job["ddpm_fills"]))
    sets, _ = conditions.build_sets(h_tr, job["n_base"], job["ratios"], dd, job["selected"])
    valseg = conditions.base_set(h_va, job["n_valseg"])
    print(cat, {k: len(v[0]) for k, v in sets.items()}, "on", device,
          torch.cuda.get_device_name(0) if device.type == "cuda" else "", flush=True)
    out = run_category(cat, sets, valseg, test, job["seeds"], job["steps"], device,
                       log=lambda s: print(s, flush=True))
    with open(job["out"], "wb") as f:
        pickle.dump(out, f)
    if job.get("hist_out"):   # kept so the intervals can be recomputed without retraining
        res, hist, _ = out
        np.savez_compressed(job["hist_out"], **{f"{c}|seed{i}|{k}": h[j] for c, hs in hist.items()
                                                for i, h in enumerate(hs) for j, k in enumerate(("pos", "neg"))})
    print("done", flush=True)


if __name__ == "__main__":
    main(sys.argv[1])
