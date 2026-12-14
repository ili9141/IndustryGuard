"""Probe: is the segmenter stable across seeds, and where does a run's time go?

Trains the base condition (Proc) for one category with several seeds, exactly as the
notebook does, and prints the loss trajectory, the training / prediction / scoring times
and the test metrics of each seed.

    python -m igg.seg_probe leather 0 1 2
"""
import sys
import time
from pathlib import Path

import numpy as np
import torch

from . import conditions, data, segment


def main(cat: str, seeds: list[int], n_base: int = 2000, steps: int = 3000) -> None:
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    root = data.find_mvtec_root()
    split = data.make_split(root, Path("splits/split.json"))
    h_tr = data.load_healthy(root, split, "train", (cat,))[cat]
    h_va = data.load_healthy(root, split, "val", (cat,))[cat]
    test = data.load_test_set(root, cat)
    bx, bm = conditions.base_set(h_tr, n_base)
    vx, vm = conditions.base_set(h_va, 500)
    X, M = segment.to_t(bx, bm, dev)
    print(cat, "train", X.shape, "defect share", float(bm[n_base:].mean()), flush=True)
    for seed in seeds:
        model, t_train = segment.train_segmenter(X, M, steps=steps, seed=seed, device=dev.type)
        print(f"seed {seed} loss", [(s, round(l, 4)) for s, l in model.loss_log], flush=True)
        t = time.time()
        vprob = segment.predict(model, vx, dev.type)
        thr, viou = segment.choose_threshold(vprob, vm)
        prob = segment.predict(model, test["images"], dev.type)
        t_pred = time.time() - t
        t = time.time()
        ev = segment.evaluate(prob, test, thr)
        t_eval = time.time() - t
        healthy = prob[test["labels"] == 0]
        print(f"seed {seed}: train {t_train:.0f}s predict {t_pred:.0f}s score {t_eval:.0f}s | "
              f"pixel AUROC {ev['pixel_auroc']:.4f} image AUROC {ev['image_auroc']:.4f} "
              f"IoU {ev['iou']:.4f} | val IoU {viou:.3f} thr {thr:.2f} | "
              f"healthy-test mean prob {healthy.mean():.4f}, share > thr {(healthy > thr).mean():.4f}",
              flush=True)


if __name__ == "__main__":
    main(sys.argv[1], [int(s) for s in sys.argv[2:]])
