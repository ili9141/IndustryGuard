"""Generative quality of one or more trained DDPM runs, outside the notebook.

Used for the seed study: A, B and C were first trained with seed 0 (the notebook's
Table "quality"), then again with seeds 1 and 2. This script measures the new runs with
EXACTLY the notebook's protocol (section 5):

  - the same validation pairs: pairs.fixed_pairs(H_VA, 256, 4000 + family index, family)
  - the same sampling: 50 DDIM steps, noise seed 0, raw output (no recomposition)
  - the same metrics: quality.pixel_metrics + quality.summarise
  - the same diversity: 4 samples (noise seeds 1-4) on the first 64 masks, pairwise LPIPS

Re-running it on the seed-0 weights must reproduce the notebook's numbers: that is the
check that the protocol was copied correctly.

    python -m igg.seed_quality --run A_s1=A_s1/ema_A.pt --run B_s1=B_s1/ema_B.pt --out ../out/q
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import torch

from . import data, diffusion, pairs, quality, unet

N_EVAL, N_DIV, DDIM_STEPS = 256, 64, 50
FAMILIES = ["line", "blob"]


def find_weights(pattern: str) -> Path:
    """First file under /kaggle/input (or the current folder) whose path ends with `pattern`."""
    for base in (Path("/kaggle/input"), Path("..")):
        if base.is_dir():
            hits = sorted(p for p in base.rglob(Path(pattern).name) if p.as_posix().endswith(pattern))
            if hits:
                return hits[0]
    raise SystemExit(f"weights not found: {pattern}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", action="append", required=True, help="LABEL=path/ending/ema_X.pt")
    ap.add_argument("--out", required=True)
    ap.add_argument("--no-diversity", action="store_true")
    args = ap.parse_args()

    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    root = data.find_mvtec_root()
    split = data.make_split(root, Path("splits/split.json"))
    h_va = data.load_healthy(root, split, "val")
    sch = diffusion.Schedule(device=dev)

    evals = {}
    for fi, fam in enumerate(FAMILIES):
        x, m, y, _ = pairs.fixed_pairs(h_va, N_EVAL, 4000 + fi, fam)
        evals[fam] = pairs.batch_to_tensors(x, m, y, dev)

    result = {"protocol": {"n_eval": N_EVAL, "n_div": N_DIV, "ddim_steps": DDIM_STEPS,
                           "pair_seeds": {"line": 4000, "blob": 4001}}, "runs": {}}
    result["procedural"] = {fam: quality.summarise(quality.pixel_metrics(Y, X, M))
                            for fam, (X, M, Y) in evals.items()}

    for spec in args.run:
        label, pattern = spec.split("=", 1)
        path = find_weights(pattern)
        model = unet.ddpm_unet().to(dev)
        model.load_state_dict(torch.load(path, map_location=dev))
        model.eval()
        t0 = time.time()
        run = {"weights": path.as_posix()}
        for fam, (X, M, Y) in evals.items():
            G = quality.generate(model, sch, X, M, steps=DDIM_STEPS, seed=0)
            run[fam] = quality.summarise(quality.pixel_metrics(G, X, M))
            if not args.no_diversity:
                S = torch.stack([quality.generate(model, sch, X[:N_DIV], M[:N_DIV], steps=DDIM_STEPS, seed=s)
                                 for s in range(1, 5)])
                run[fam]["diversity_lpips"] = float(quality.pairwise_lpips(S).mean())
        run["seconds"] = time.time() - t0
        result["runs"][label] = run
        print(label, json.dumps({f: run[f] for f in FAMILIES}), flush=True)

    (out / "seed_quality.json").write_text(json.dumps(result, indent=1))
    print("wrote", out / "seed_quality.json", flush=True)


if __name__ == "__main__":
    main()
