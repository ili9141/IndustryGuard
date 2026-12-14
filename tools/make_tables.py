"""Write the article's result tables from the executed notebook's own outputs.

Numbers are never typed by hand: Tables III-V are generated from results/results.json and,
for the paired differences (whose bootstrap draws are not stored), from the markdown table
the notebook printed. The professor checks the article against the notebook, so both must
come from the same run.

    python tools/make_tables.py outputs/<run>      # writes paper/tables/*.tex
"""
import json
import re
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
TABLES = ROOT / "paper" / "tables"


def esc(s: str) -> str:
    return s.replace("_", r"\_").replace("%", r"\%").replace("&", r"\&")


def quality(R) -> str:
    rows = defaultdict(lambda: defaultdict(list))
    for r in R["quality"]:
        for k, v in r.items():
            if k not in ("config", "family"):
                rows[r["config"]][k].append(v)
    div, mem = R["diversity_lpips"], R["memorisation"]
    body = []
    for cfg, m in rows.items():
        mean = {k: float(np.mean(v)) for k, v in m.items()}
        psnr = "$\\infty$" if mean["offmask_mse"] == 0 else f"{mean['offmask_psnr']:.1f}"
        base = cfg.split(" ")[0]
        d = [div.get(f"{base}|{f}") for f in ("line", "blob")] if "recomp" not in cfg else [None, None]
        dtxt = " / ".join("--" if x is None else f"{x:.3f}" for x in d)
        nn = mem.get(cfg, {}).get("nn_ratio") if cfg in mem else None
        nntxt = "--" if nn is None or (isinstance(nn, float) and np.isnan(nn)) else f"{nn:.2f}"
        best = cfg == R["selected"]
        name = f"\\textbf{{{esc(cfg)}}}" if best else esc(cfg)
        body.append(f"{name} & {mean['offmask_mse']:.4f} & {psnr} & {mean['offmask_ssim']:.3f} & "
                    f"{mean['seam_mse']:.4f} & {mean['adherence']:.2f} & {mean['inmask_change']:.3f} & "
                    f"{dtxt} & {nntxt} \\\\")
    n = R["sizes"]["N_EVAL"]
    return rf"""\begin{{table*}}[t]
\centering
\caption{{Generative quality on {n} line + {n} blob validation pairs (mean over both families; raw DDPM
output, DDIM 50 steps). Off-mask: lower MSE / higher PSNR, SSIM is better. Adherence: share of the change
energy inside $m$. In-mask change: mean $|y-x|$ inside $m$. LPIPS diversity: lines / blobs, 4 samples per
$(x,m)$. NN ratio: nearest-neighbour distance to the training pool relative to procedural samples
($<1$ would indicate copying). In bold: the configuration selected by the a-priori rule.}}
\label{{tab:quality}}
\footnotesize
\begin{{tabular}}{{lcccccccc}}
\toprule
 & off-mask MSE & PSNR (dB) & SSIM & seam MSE & adherence & in-mask change & LPIPS div. & NN ratio \\
\midrule
{chr(10).join(body)}
\bottomrule
\end{{tabular}}
\end{{table*}}
"""


def utility(R) -> str:
    by = defaultdict(lambda: defaultdict(list))
    order = []
    for r in R["utility_runs"]:
        key = (r["category"], r["condition"])
        if key not in order:
            order.append(key)
        for k in ("pixel_auroc", "image_auroc", "iou"):
            by[key][k].append(r[k])
    body, last = [], None
    for cat, cond in order:
        if last and cat != last:
            body.append("\\midrule")
        last = cat
        m = by[(cat, cond)]
        lo, hi = R["utility_ci"][cat][cond]
        f = lambda k: f"{np.mean(m[k]):.3f} $\\pm$ {np.std(m[k]):.3f}"
        body.append(f"{cat} & {esc(cond)} & {f('pixel_auroc')} & [{lo:.3f}, {hi:.3f}] & "
                    f"{f('image_auroc')} & {f('iou')} \\\\")
    s = R["sizes"]
    return rf"""\begin{{table*}}[t]
\centering
\caption{{Segmentation of the REAL MVTec AD test defects (full $256\times256$ images). Mean $\pm$ std over
{len(s['SEEDS'])} seeds, {s['SEG_STEPS']:,} steps for every condition. CI: 95\,\% bootstrap interval of the
seed-averaged pixel AUROC (1,000 resamples of test images, identical across conditions). Proc+DDPM uses the
selected configuration ({R['selected']}); Proc+DDPM[X] uses configuration X at $r=1$.}}
\label{{tab:utility}}
\footnotesize
\begin{{tabular}}{{llcccc}}
\toprule
category & condition & pixel AUROC & 95\,\% CI & image AUROC & IoU \\
\midrule
{chr(10).join(body)}
\bottomrule
\end{{tabular}}
\end{{table*}}
"""


def deltas(nb_path: Path) -> str:
    nb = json.loads(nb_path.read_text(encoding="utf-8"))
    md = None
    for c in nb["cells"]:
        for o in c.get("outputs", []):
            t = "".join(o.get("data", {}).get("text/markdown", []))
            if "Δ pixel AUROC" in t:
                md = t
    if md is None:
        raise SystemExit("paired-difference table not found in the notebook")
    body, last = [], None
    for line in md.splitlines()[2:]:
        cells = [x.strip() for x in line.strip("|").split("|")]
        if len(cells) < 5:
            continue
        cat, comp, d, ci, verdict = cells[:5]
        if last and cat != last:
            body.append("\\midrule")
        last = cat
        comp = esc(comp).replace("−", "$-$")
        v = {"gain": "\\textbf{gain}", "loss": "\\textbf{loss}"}.get(verdict, "n.s.")
        body.append(f"{cat} & {comp} & {float(d):+.4f} & {ci.replace('[', '[').replace(']', ']')} & {v} \\\\")
    return rf"""\begin{{table}}[t]
\centering
\caption{{Paired differences in seed-averaged pixel AUROC (same bootstrap draws for both conditions).
n.s.: the 95\,\% interval contains 0.}}
\label{{tab:deltas}}
\scriptsize
\setlength{{\tabcolsep}}{{3pt}}
\begin{{tabular}}{{llccc}}
\toprule
 & comparison & $\Delta$ & 95\,\% CI & verdict \\
\midrule
{chr(10).join(body)}
\bottomrule
\end{{tabular}}
\end{{table}}
"""


def main(run: str) -> None:
    run = Path(run)
    R = json.loads((run / "results" / "results.json").read_text(encoding="utf-8"))
    TABLES.mkdir(parents=True, exist_ok=True)
    (TABLES / "quality.tex").write_text(quality(R), encoding="utf-8")
    (TABLES / "utility.tex").write_text(utility(R), encoding="utf-8")
    (TABLES / "deltas.tex").write_text(deltas(run / "IndustryGuardGenPlus.ipynb"), encoding="utf-8")
    print("written", sorted(p.name for p in TABLES.iterdir()))


if __name__ == "__main__":
    main(sys.argv[1])
