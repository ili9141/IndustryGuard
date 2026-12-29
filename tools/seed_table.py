"""Seed study: collect the seed_quality.json files into results/seeds.json and write the table.

    python tools/seed_table.py outputs/ig-seedq-ab1 outputs/ig-seedq-ab2 outputs/ig-seedq-c
    python tools/seed_table.py            # rebuild the table from results/seeds.json alone

Each folder is a downloaded Kaggle output of `python -m igg.seed_quality`. Seed 0 is re-evaluated
there too: its numbers must equal results.json["quality"] (they do, to the last digit, on GPU),
which is the check that the protocol is the notebook's.
"""
from __future__ import annotations

import json
import statistics as st
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SEEDS_JSON = ROOT / "results" / "seeds.json"
TABLE = ROOT / "paper" / "tables" / "seeds.tex"
CONFIGS, SEEDS, FAMILIES = "ABC", (0, 1, 2), ("line", "blob")


def collect(folders: list[str]) -> dict:
    runs, protocol = {}, None
    for folder in folders:
        for f in sorted(Path(folder).rglob("seed_quality.json")):
            d = json.loads(f.read_text())
            protocol = protocol or d["protocol"]
            for label, r in d["runs"].items():
                runs[label] = {fam: r[fam] for fam in FAMILIES}
    missing = [f"{c}_s{s}" for c in CONFIGS for s in SEEDS if f"{c}_s{s}" not in runs]
    if missing:
        raise SystemExit(f"missing runs: {missing}")
    return {"protocol": protocol, "runs": runs}


def check_seed0(runs: dict) -> None:
    ref = {(r["config"], r["family"]): r for r in json.loads((ROOT / "results" / "results.json").read_text())["quality"]}
    for c in CONFIGS:
        for fam in FAMILIES:
            for m in ("offmask_mse", "offmask_psnr", "offmask_ssim", "seam_mse", "adherence", "inmask_change"):
                a, b = runs[f"{c}_s0"][fam][m], ref[(c, fam)][m]
                if abs(a - b) > 1e-6 * max(1.0, abs(b)):
                    raise SystemExit(f"seed 0 does not reproduce the notebook: {c} {fam} {m} {a} != {b}")


def fam_mean(runs: dict, c: str, s: int, m: str) -> float:
    return sum(runs[f"{c}_s{s}"][fam][m] for fam in FAMILIES) / len(FAMILIES)


def table(runs: dict) -> str:
    rows = []
    for c in CONFIGS:
        mse = [fam_mean(runs, c, s, "offmask_mse") for s in SEEDS]
        adh = [fam_mean(runs, c, s, "adherence") for s in SEEDS]
        div = [fam_mean(runs, c, s, "diversity_lpips") for s in SEEDS]
        name = r"\textbf{B}" if c == "B" else c
        mse = [1e3 * v for v in mse]  # in units of 1e-3, so the table fits one column
        rows.append(f"{name} & {' / '.join(f'{v:.1f}' for v in mse)} & "
                    f"{st.mean(mse):.1f} $\\pm$ {st.stdev(mse):.1f} & "
                    f"{st.mean(adh):.2f} $\\pm$ {st.stdev(adh):.2f} & "
                    f"{st.mean(div):.3f} $\\pm$ {st.stdev(div):.3f} \\\\")
    body = "\n".join(rows)
    return rf"""\begin{{table}}[t]
\centering
\caption{{Seed study. A, B and C retrained with seeds 1 and 2, everything else identical, and evaluated
with the protocol of Table~\ref{{tab:quality}} (same pairs, same sampling noise; mean over both
families). Seed 0 is the run of Table~\ref{{tab:quality}}. Off-mask MSE in units of $10^{{-3}}$.
Mean $\pm$ std over the three seeds.}}
\label{{tab:seeds}}
\scriptsize
\setlength{{\tabcolsep}}{{3pt}}
\begin{{tabular}}{{lcccc}}
\toprule
 & off-mask MSE & off-mask MSE & adherence & LPIPS div. \\
 & seed 0 / 1 / 2 & mean $\pm$ std & mean $\pm$ std & mean $\pm$ std \\
\midrule
{body}
\bottomrule
\end{{tabular}}
\end{{table}}
"""


def main() -> None:
    if len(sys.argv) > 1:
        data = collect(sys.argv[1:])
        SEEDS_JSON.write_text(json.dumps(data, indent=1), encoding="utf-8")
        print(f"-> {SEEDS_JSON}")
    data = json.loads(SEEDS_JSON.read_text())
    check_seed0(data["runs"])
    TABLE.write_text(table(data["runs"]), encoding="utf-8")
    print(f"-> {TABLE}")


if __name__ == "__main__":
    main()
