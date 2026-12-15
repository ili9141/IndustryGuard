"""Build IndustryGuardGenPlus.ipynb, the deliverable notebook (run end to end on Kaggle).

Kept as a builder so the notebook's text and code are reviewable as one Python file;
the executed copy (with every output) is what goes in the repository.
"""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
cells = []


def md(s):
    cells.append({"cell_type": "markdown", "metadata": {}, "source": s.strip("\n").splitlines(True)})


def code(s):
    cells.append({"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [],
                  "source": s.strip("\n").splitlines(True)})


# =========================================================================== 0. intro
md(r"""
# IndustryGuard Gen+ — Controlled industrial defect synthesis by diffusion inpainting

**Team** (EMSI, AI & Data Science, 2026–2027): Ilias Ait Barrehil (DDPM model and training) · Mohamed Aymane Badia (utility study) · Adil Bouhoum (quality evaluation, GPU runs) · Achraf Abderrazik (writing, integration) · Othmane Moumen (data, protocol P)

**Question.** Can a conditional DDPM, trained from scratch, insert plausible defects *only* inside a
designated mask of a healthy texture — and do those synthetic defects help a segmenter find
**real** defects better than simply drawing more procedural ones?

**Pipeline of this notebook**

| § | Step | What is measured |
|---|---|---|
| 1 | Data: MVTec AD *leather* and *tile*, frozen train / val split | counts, examples |
| 2 | Protocol P: procedural masks (thin lines, blobs) and defect operators | triplets (x, m, y) |
| 3 | Model: conditional U-Net DDPM, losses **A / B / C** | architecture, schedule |
| 4 | Training (run as separate GPU jobs, logs loaded here) | loss curves, budget |
| 5–6 | Generative quality of A / B / C on validation pairs | preservation, adherence, seams, diversity, memorisation |
| 7 | Utility: one segmenter trained under **Proc / Proc+Aug / Proc+Proc / Proc+DDPM** | pixel & image AUROC, IoU, bootstrap CIs on the **real** test defects |
| 8 | Export of the generated data | |

**Rules.** The official MVTec *test* folder (real defects) is read only in §7 for the final
evaluation: never for training, tuning, thresholds or model selection. All comparisons use the
same data, budget and seeds. Everything below was produced by this notebook; the numbers quoted in
the article are copied from these outputs.
""")

code(r"""
import os, sys, json, time
from pathlib import Path
import numpy as np
import torch
import matplotlib.pyplot as plt

sys.path.insert(0, str(Path.cwd()))
from igg import data, procedural, pairs, unet, diffusion, quality, segment, conditions, utility
from igg.nbutil import find, show_source, table, to_img, read_jsonl

DRY = os.environ.get("IGG_DRY") == "1"          # tiny smoke-test mode (CPU)
DEV = torch.device("cuda" if torch.cuda.is_available() else "cpu")
torch.manual_seed(0); np.random.seed(0)
plt.rcParams.update({"figure.dpi": 110, "font.size": 9})

# ---- experiment sizes (fixed before looking at any test result) ----
CATS        = ["leather", "tile"]
N_EVAL      = 32  if DRY else 256    # validation pairs per mask family (quality)
N_DIV       = 8   if DRY else 64     # masks for the diversity study (4 samples each)
N_POOL      = 256 if DRY else 4000   # training pool for the memorisation check
N_BASE      = 64  if DRY else 2000   # Proc: N healthy + N procedural defect patches
N_VALSEG    = 64  if DRY else 500    # procedural validation patches (threshold)
RATIOS      = [0.5, 1.0]             # synthetic / real ratio, relative to N_BASE
SEEDS       = [0] if DRY else [0, 1, 2]
SEG_STEPS   = 20  if DRY else 3000   # identical optimisation budget for every condition
DDIM_STEPS  = 5   if DRY else 50
OUT         = Path("/kaggle/working") if Path("/kaggle/working").is_dir() else Path("outputs_nb")
OUT.mkdir(exist_ok=True, parents=True)
FIGS        = OUT / "figures"; FIGS.mkdir(exist_ok=True)

def show(name):
    # every figure is also written to OUT/figures/<name>.png and .pdf, for the article
    plt.tight_layout()
    for ext in ("png", "pdf"):
        plt.savefig(FIGS / f"{name}.{ext}", dpi=200, bbox_inches="tight")
    plt.show()

print("torch", torch.__version__, "| device", DEV,
      torch.cuda.get_device_name(0) if DEV.type == "cuda" else "", "| DRY" if DRY else "")
""")

# =========================================================================== 1. data
md(r"""
## 1. Data — MVTec AD, *leather* and *tile*

MVTec AD (Bergmann et al., CVPR 2019 / IJCV 2021) is the reference benchmark for industrial
anomaly detection: 15 categories, a **train** folder with healthy images only and a **test** folder
with healthy and defective images annotated at the pixel level. We keep two colour textures with
contrasting structure: *leather* (organic, near-homogeneous) and *tile* (stochastic, granular).

* Images are resized to **256 × 256** (area interpolation); the DDPM works on **64 × 64 patches**.
* The healthy train folder is split **by image** into train / val (80 / 20, seed 0) *before any
  synthesis*; the file lists are frozen in `splits/split.json`.
* License: CC BY-NC-SA 4.0 — the source images are not redistributed, only scripts and file lists.
""")

code(r"""
root = data.find_mvtec_root()
split = data.make_split(root, Path("splits/split.json"))
H_TR = data.load_healthy(root, split, "train")     # {cat: uint8 (N,256,256,3)}
H_VA = data.load_healthy(root, split, "val")
TEST = {c: data.load_test_set(root, c) for c in CATS}   # used ONLY in section 7

rows = []
for c in CATS:
    t = TEST[c]
    types = {k: int(v) for k, v in zip(*np.unique(t["types"][t["labels"] == 1], return_counts=True))}
    rows.append({"category": c, "train (healthy)": len(H_TR[c]), "val (healthy)": len(H_VA[c]),
                 "test healthy": int((t["labels"] == 0).sum()), "test defective": int(t["labels"].sum()),
                 "real defect types (test)": ", ".join(f"{k} {v}" for k, v in types.items())})
table(rows)
print("data root:", root)
""")

code(r"""
fig, ax = plt.subplots(2, 7, figsize=(13, 4))
for r, c in enumerate(CATS):
    for j in range(3):
        ax[r, j].imshow(H_TR[c][j]); ax[r, j].set_title(f"{c} healthy", fontsize=7)
    t = TEST[c]; d = np.where(t["labels"] == 1)[0]
    pick = d[np.linspace(0, len(d) - 1, 4).astype(int)]
    for j, i in enumerate(pick):
        ax[r, 3 + j].imshow(t["images"][i])
        ax[r, 3 + j].contour(t["masks"][i], levels=[0.5], colors="red", linewidths=0.8)
        ax[r, 3 + j].set_title(f"real: {t['types'][i]}", fontsize=7)
for a in ax.flat: a.axis("off")
fig.suptitle("Healthy training images and real test defects (red: ground-truth mask; illustration only)")
show("fig_data")
""")

# =========================================================================== 2. protocol P
md(r"""
## 2. Protocol P — procedural masks and defects

A training example is a triplet **(x, m, y)**: a healthy patch *x*, a binary mask *m*, and a
defective patch *y* that is **identical to x outside m** (asserted for every sample).

* **Mask families** (imposed): *thin lines* — cubic Bézier curves 1–3 px thick; *blobs* — jittered
  polygons, Gaussian-smoothed and re-thresholded.
* **Operators**: *scratch* (darken / brighten along the stroke), *stain* (shift of the patch's own
  colour with a soft profile, grain preserved), *local alteration* (blur, noise, or transplant of
  another healthy region with a brightness offset, in the spirit of CutPaste / DRAEM).
* **Severity** 1–3 scales the amplitude. Each sample carries its metadata (seed, family, operator,
  parameters), so any sample can be regenerated exactly. Ranges are fixed a priori, never tuned on
  real defects.
""")

code(r"""
show_source(procedural.line_mask, procedural.blob_mask, procedural.apply_operator)
""")

code(r"""
fig, ax = plt.subplots(6, 8, figsize=(12, 9))
for ci, c in enumerate(CATS):
    for fi, fam in enumerate(["line", "blob"]):
        x, m, y, meta = pairs.fixed_pairs({c: H_VA[c]}, 4, 500 + 10 * ci + fi, fam)
        for j in range(4):
            col = fi * 4 + j
            ax[3 * ci + 0, col].imshow(x[j]); ax[3 * ci + 1, col].imshow(m[j], cmap="gray")
            ax[3 * ci + 2, col].imshow(y[j])
            ax[3 * ci + 0, col].set_title(f"{c} · {fam}", fontsize=7)
            ax[3 * ci + 2, col].set_title(f"{meta[j]['operator']} s{meta[j]['severity']}", fontsize=7)
for a in ax.flat: a.axis("off")
for r, n in enumerate(["x", "m", "y"] * 2): ax[r, 0].text(-8, 32, n, fontsize=10, ha="right")
fig.suptitle("Procedural triplets (x healthy, m mask, y defective) on validation patches")
show("fig_protocol")

# statistics of the generator over 2,000 samples
_, m2, _, meta2 = pairs.fixed_pairs(H_TR, 300 if DRY else 2000, 7)
fam = np.array([d["family"] for d in meta2]); op = np.array([d["operator"] for d in meta2])
rows = [{"family": f, "share": float((fam == f).mean()),
         "mask area (% of patch)": float(m2[fam == f].mean() * 100),
         "operators": ", ".join(f"{o} {int(((fam == f) & (op == o)).sum())}" for o in np.unique(op[fam == f]))}
        for f in ["line", "blob"]]
table(rows, fmt="{:.2f}")
""")

# =========================================================================== 3. model
md(r"""
## 3. Model — conditional DDPM for inpainting

**Forward process** (Ho et al., 2020): $y_t = \sqrt{\bar\alpha_t}\,y + \sqrt{1-\bar\alpha_t}\,\varepsilon$,
$\varepsilon\sim\mathcal N(0,I)$, with the **cosine schedule** of Nichol & Dhariwal (2021), $T = 1000$.

**Denoiser**: a U-Net trained from scratch. Input = $[y_t, x, m]$ concatenated (3 + 3 + 1 = **7
channels**) + the timestep embedding; output = the predicted noise $\varepsilon_\theta$ (3 channels).
Residual blocks (GroupNorm → SiLU → conv, timestep added between the two convolutions), 4
resolutions (64 → 32 → 16 → 8, widths 64-128-128-256), self-attention at 16 × 16 and 8 × 8,
skip connections at every level. The healthy condition *x* also tells the model which category it
is working on, so one model serves both textures.

**The three imposed configurations** differ **only in the loss**:

| | Loss | Hypothesis |
|---|---|---|
| **A** | $\mathbb E\lVert\varepsilon-\varepsilon_\theta\rVert^2$ | concatenating (x, m) suffices to localise the defect |
| **B** | A $+\ \lambda_p\,\mathbb E[w_t\lVert(1-m)\odot(\hat y_0-x)\rVert^2]$ | an explicit term preserves the healthy region |
| **C** | $\mathbb E\lVert(1+\lambda_m m)\odot(\varepsilon-\varepsilon_\theta)\rVert^2$ + the B term | over-weighting the (minority) defect pixels improves them |

with $\hat y_0 = (y_t-\sqrt{1-\bar\alpha_t}\,\varepsilon_\theta)/\sqrt{\bar\alpha_t}$, $w_t=\bar\alpha_t$,
$\lambda_p = 1$, $\lambda_m = 2$ (fixed a priori). Sampling uses **DDIM** (Song et al., 2021),
deterministic, 50 steps.

*Note on B.* Because $y = x$ outside $m$, one can show
$w_t\,(\hat y_0 - x)^2 = (1-\bar\alpha_t)(\varepsilon-\varepsilon_\theta)^2$ there: the preservation term
is exactly an extra weight $\lambda_p(1-\bar\alpha_t)$ on the noise error **outside** the mask,
strongest at the noisiest steps. This is why $w_t=\bar\alpha_t$ keeps it bounded.
""")

code(r"""
net = unet.ddpm_unet()
print(f"DDPM U-Net: {unet.n_params(net)/1e6:.2f} M parameters  |  segmenter: {unet.n_params(unet.seg_unet())/1e6:.2f} M")
sch = diffusion.Schedule(device=DEV)
ab = sch.abar.cpu().numpy()
fig, ax = plt.subplots(1, 2, figsize=(9, 2.8))
ax[0].plot(ab, label=r"$\bar\alpha_t$ (cosine)"); ax[0].plot(1 - ab, label=r"$1-\bar\alpha_t$: B-term weight outside $m$")
ax[0].set_xlabel("t"); ax[0].legend(fontsize=7)
ax[1].bar(["A", "B", "C"], [1, 1, (1 + 2) ** 2], color=["#888", "#888", "#c33"])
ax[1].set_title(r"noise-error weight inside $m$ ($(1+\lambda_m)^2$ for C)", fontsize=8)
show("fig_schedule")
show_source(diffusion.loss_fn, diffusion.ddim_sample)
""")

# =========================================================================== 4. training
md(r"""
## 4. Training — equal budget for A, B and C

Each configuration was trained in its own GPU job (`python -m igg.train_ddpm --config X`) with the
**same** architecture, number of steps, batch size (64), learning rate (2e-4, AdamW, 500 warm-up
steps), EMA (0.999), mixed precision, seed, and the **same stream of training triplets**: the data
loader is deterministic per index, so A, B and C saw identical patches, masks and defects in the
same order. Training triplets are generated on the fly from the *train* images only. The cells
below load the EMA weights, the logs and the run metadata produced by those jobs.
""")

code(r"""
CFGS = ["A", "B", "C"]
MODELS, METAS, LOGS = {}, {}, {}
for c in CFGS:
    p = find(f"ema_{c}.pt")
    m = unet.ddpm_unet().to(DEV)
    if p is not None:
        m.load_state_dict(torch.load(p, map_location=DEV))
        METAS[c] = json.loads((p.parent / "meta.json").read_text())
        LOGS[c] = read_jsonl(p.parent / "train_log.jsonl")
    elif not DRY:
        raise FileNotFoundError(f"ema_{c}.pt not found")
    MODELS[c] = m.eval()

if METAS:
    table([{"config": c, "steps": m["steps_done"], "batch": m["args"]["batch"],
            "train time (min)": m["train_seconds"] / 60, "s / step": m["sec_per_step"],
            "stopped by time cap": m["stopped_by_time_cap"], "GPU": m["device"],
            "params (M)": m["params"] / 1e6} for c, m in METAS.items()], fmt="{:.3f}")
if LOGS:
    fig, ax = plt.subplots(1, 2, figsize=(10, 3))
    for c, L in LOGS.items():
        s = [r["step"] for r in L]
        ax[0].plot(s, [r["l_eps"] for r in L], label=c, lw=1)
        if "l_pres" in L[0]:
            ax[1].plot(s, [r["l_pres"] for r in L], label=c, lw=1)
    ax[0].set_yscale("log"); ax[0].set_title("noise-prediction loss (C: mask-weighted)"); ax[0].legend()
    ax[1].set_yscale("log"); ax[1].set_title("preservation term (B, C)"); ax[1].legend()
    for a in ax: a.set_xlabel("step")
    show("fig_losses")
""")

# =========================================================================== 5. samples
md(r"""
## 5. Generated defects — same validation pairs for every configuration

Validation pairs come from the **val** images (never seen in training): `N_EVAL` thin-line masks and
`N_EVAL` blob masks. Every model starts from the same noise (seed 0). The *raw* output is shown —
no pasting back of the healthy region — because the point of B and C is to preserve it by
themselves.
""")

code(r"""
EVAL = {}
for fi, fam in enumerate(["line", "blob"]):
    x, m, y, meta = pairs.fixed_pairs(H_VA, N_EVAL, 4000 + fi, fam)
    X, M, Y = pairs.batch_to_tensors(x, m, y, DEV)
    EVAL[fam] = {"X": X, "M": M, "Y": Y, "meta": meta}

t0 = time.time()
GEN = {c: {fam: quality.generate(MODELS[c], sch, E["X"], E["M"], steps=DDIM_STEPS, seed=0)
           for fam, E in EVAL.items()} for c in CFGS}
REC = {c: {fam: quality.generate(MODELS[c], sch, E["X"], E["M"], steps=DDIM_STEPS, seed=0, recompose=True)
           for fam, E in EVAL.items()} for c in CFGS}
print(f"{2 * len(CFGS) * 2 * N_EVAL} samples in {time.time() - t0:.0f} s ({DDIM_STEPS} DDIM steps)")

idx = [0, 1, 2, 3]
fig, ax = plt.subplots(7, 8, figsize=(12, 10.5))
names = ["healthy x", "mask m", "procedural y", "A (raw)", "B (raw)", "C (raw)", "|C - x|"]
for fi, fam in enumerate(["line", "blob"]):
    E = EVAL[fam]
    for j, i in enumerate(idx):
        col = fi * 4 + j
        imgs = [to_img(E["X"][i]), E["M"][i, 0].cpu().numpy(), to_img(E["Y"][i]),
                to_img(GEN["A"][fam][i]), to_img(GEN["B"][fam][i]), to_img(GEN["C"][fam][i]),
                np.abs(to_img(GEN["C"][fam][i]) - to_img(E["X"][i])).mean(-1)]
        for r, im in enumerate(imgs):
            ax[r, col].imshow(im, cmap="gray" if r in (1,) else ("magma" if r == 6 else None),
                              vmin=0, vmax=1 if r < 6 else 0.4)
            ax[r, col].axis("off")
        ax[0, col].set_title(f"{E['meta'][i]['category']} · {fam}", fontsize=7)
for r, n in enumerate(names): ax[r, 0].text(-6, 32, n, fontsize=8, ha="right", va="center")
show("fig_samples")
""")

# =========================================================================== 6. quality
md(r"""
## 6. Generative quality — ablation A / B / C × {thin lines, blobs}

Metrics (pixel values in [0, 1], raw output, validation pairs):

* **off-mask MSE / PSNR / SSIM** — preservation of the healthy region (the fiche's central requirement);
* **seam MSE** — error in the 3-px ring just outside the mask (border artefacts);
* **adherence** — share of the total change energy that lies inside *m*;
* **in-mask change** — mean |gen − x| inside *m*: is a visible defect actually drawn?
* **diversity** — mean pairwise LPIPS between 4 samples for the same (x, m), compared with 4 draws
  of the procedural operator on the same masks;
* **memorisation** — distance from each generated patch to its nearest neighbour in a pool of
  `N_POOL` *training* triplets, relative to the same distance for real procedural validation samples
  (ratio ≈ 1: no copying; « near-duplicates » = generated samples closer than the 1st percentile of
  the reference distances).

The row **procedural** is the reference: the operator itself (off-mask error 0 by construction).
**Selection rule, fixed before running:** the configuration used for the utility study is the one with
the lowest mean off-mask MSE among those whose in-mask change is at least half that of the
procedural operator (i.e. that still draw a defect).
""")

code(r"""
QROWS, QM = [], {}
for fam, E in EVAL.items():
    ref = quality.pixel_metrics(E["Y"], E["X"], E["M"])
    QM[("procedural", fam)] = ref
    QROWS.append({"config": "procedural", "family": fam, **quality.summarise(ref)})
    for c in CFGS:
        for tag, G in (("", GEN), (" + recomp.", REC)):
            if tag and c != "C":
                continue
            qm = quality.pixel_metrics(G[c][fam], E["X"], E["M"])
            QM[(c + tag, fam)] = qm
            QROWS.append({"config": c + tag, "family": fam, **quality.summarise(qm)})
table(QROWS, ["config", "family", "offmask_mse", "offmask_psnr", "offmask_ssim", "seam_mse",
              "adherence", "inmask_change"], fmt="{:.5f}")
""")

code(r"""
# diversity: 4 DDPM samples (seeds 1-4) vs 4 procedural draws on the same (x, m)
DIV = {}
for fam, E in EVAL.items():
    X, M = E["X"][:N_DIV], E["M"][:N_DIV]
    for c in CFGS:
        S = torch.stack([quality.generate(MODELS[c], sch, X, M, steps=DDIM_STEPS, seed=s) for s in range(1, 5)])
        DIV[(c, fam)] = float(quality.pairwise_lpips(S).mean())
    xs = (to_img(X)).astype(np.float32); ms = M[:, 0].cpu().numpy()
    rng = np.random.default_rng(9)
    draws = []
    for s in range(4):
        ys = []
        for i in range(len(xs)):
            cat = E["meta"][i]["category"]
            donor, _ = data.random_patch(H_VA[cat], rng)
            y, _, _ = procedural.make_defect(xs[i], seed=1000 * s + i, family=fam,
                                             donor=data.to_unit(donor), mask=ms[i])
            ys.append(y)
        draws.append(torch.from_numpy(np.stack(ys)).permute(0, 3, 1, 2).to(DEV) * 2 - 1)
    DIV[("procedural", fam)] = float(quality.pairwise_lpips(torch.stack(draws)).mean())

# memorisation: nearest neighbour in a pool of TRAINING triplets
xp, mp, yp, _ = pairs.fixed_pairs(H_TR, N_POOL, 3000)
POOL = torch.from_numpy(yp).permute(0, 3, 1, 2).to(DEV) * 2 - 1
REF = torch.cat([EVAL[f]["Y"] for f in EVAL])
d_ref = quality.nn_distance(REF, POOL)
thr = np.percentile(d_ref, 1)
MEM = {}
for c in CFGS:
    d = quality.nn_distance(torch.cat([GEN[c][f] for f in EVAL]), POOL)
    MEM[c] = {"nn_ratio": float(np.median(d) / np.median(d_ref)), "near_dup": float((d < thr).mean())}

table([{"config": c, "LPIPS div. (lines)": DIV[(c, "line")], "LPIPS div. (blobs)": DIV[(c, "blob")],
        "NN ratio (memorisation)": MEM.get(c, {}).get("nn_ratio", float("nan")),
        "near-duplicates": MEM.get(c, {}).get("near_dup", float("nan"))}
       for c in ["procedural"] + CFGS], fmt="{:.4f}")
""")

code(r"""
proc_change = np.mean([QM[("procedural", f)]["inmask_change"].mean() for f in EVAL])
score = {c: np.mean([QM[(c, f)]["offmask_mse"].mean() for f in EVAL]) for c in CFGS}
ok = [c for c in CFGS if np.mean([QM[(c, f)]["inmask_change"].mean() for f in EVAL]) >= 0.5 * proc_change]
SELECTED = min(ok or CFGS, key=score.get)
print("mean off-mask MSE:", {c: round(float(v), 6) for c, v in score.items()})
print("configs that draw a visible defect:", ok)
print("SELECTED for the utility study:", SELECTED)
""")

# =========================================================================== 7. utility
md(r"""
## 7. Utility — do synthetic defects help detect **real** defects?

One lightweight segmenter (compact U-Net, 3 levels, 2.03 M parameters, trained from scratch, BCE +
Dice, **one model per category**) is trained under each condition, with the **same 3,000
optimisation steps** (batch 64, AdamW, one-cycle LR 1e-3) and three seeds:

| condition | training set |
|---|---|
| **Proc** | `N_BASE` healthy patches + `N_BASE` procedural defects |
| **Proc+Aug (r)** | Proc + r·N augmented copies (flips, rotations, brightness / contrast, noise) of Proc defects |
| **Proc+Proc (r)** | Proc + r·N **new procedural** defects on a shared set of extra (x_i, m_i) — *the control* |
| **Proc+DDPM (r)** | Proc + r·N **DDPM** defects on the **same** extra (x_i, m_i) |

r ∈ {0.5, 1}. Proc+Proc answers the limitation stated in fiche 03: in protocol P the DDPM learns the
distribution of procedural defects, so its value must be shown **against drawing more procedural
defects**, not only against the base set. DDPM defects are pasted back onto *x* outside *m*, so their
label is exactly *m*. We also train on DDPM defects from each of A, B and C (r = 1) to relate
generative quality to utility.

Evaluation: full 256 × 256 images of the **real** MVTec test set. Primary metric fixed a priori:
**pixel AUROC**; also image AUROC (score = mean of the 100 highest pixel probabilities) and IoU at the
threshold that maximises IoU on a **procedural validation set** (val images). 95 % confidence
intervals: bootstrap over test images (1,000 resamples, the same draws for every condition, so
differences are paired). The bootstrap works on per-image histograms of the pixel scores, binned on
the **logit** scale (8,192 bins) so that the binned AUROC equals the exact one; each run logs both.
""")

code(r"""
show_source(segment.dice_bce, segment.train_segmenter)
""")

code(r"""
# DDPM fills of the shared extra (x_i, m_i), for every config; then every condition's set.
SETS, TMP = {}, Path("/tmp/igg") if Path("/tmp").is_dir() else OUT / "_tmp"
TMP.mkdir(parents=True, exist_ok=True)
t0 = time.time()
for cat in CATS:
    ex, em, _, _ = conditions.extra_pairs(H_TR[cat], N_BASE)
    dd = {c: conditions.fill_ddpm(MODELS[c], sch, ex, em, steps=DDIM_STEPS, seed=0, device=DEV)
          for c in CFGS}
    np.savez(TMP / f"ddpm_fills_{cat}.npz", **dd)
    S, (ex, em, pp) = conditions.build_sets(H_TR[cat], N_BASE, RATIOS, dd, SELECTED)
    SETS[cat] = {"sets": S, "extra": (ex, em, pp, dd)}
    print(cat, {k: len(v[0]) for k, v in S.items()})
print(f"built in {time.time() - t0:.0f} s")
""")

md(r"""
Each category is trained in its **own process on its own GPU** (`igg/utility.py`): 54 segmenter runs
of ~6 min each would take ~6 h on one T4. The worker rebuilds exactly the sets above from their fixed
seeds and the saved DDPM fills, and runs the loop below.
""")

code(r"""
show_source(conditions.build_sets, utility.run_category)
""")

code(r"""
import subprocess, pickle
n_gpu = torch.cuda.device_count()
(OUT / "results").mkdir(exist_ok=True)
procs = []
t0 = time.time()
for i, cat in enumerate(CATS):
    job = {"category": cat, "split": "splits/split.json", "ddpm_fills": str(TMP / f"ddpm_fills_{cat}.npz"),
           "n_base": N_BASE, "n_valseg": N_VALSEG, "ratios": RATIOS, "seeds": SEEDS,
           "steps": SEG_STEPS, "selected": SELECTED, "out": str(TMP / f"utility_{cat}.pkl"),
           "hist_out": str(OUT / "results" / f"hist_{cat}.npz")}
    (TMP / f"job_{cat}.json").write_text(json.dumps(job))
    env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(i % max(n_gpu, 1)), PYTHONUNBUFFERED="1")
    log = open(TMP / f"utility_{cat}.log", "w")
    procs.append((cat, subprocess.Popen([sys.executable, "-m", "igg.utility", str(TMP / f"job_{cat}.json")],
                                        env=env, stdout=log, stderr=subprocess.STDOUT), log))
    if n_gpu < 2:          # one GPU (or CPU): one category at a time
        procs[-1][1].wait()
for cat, p, log in procs:
    p.wait(); log.close()
    print((TMP / f"utility_{cat}.log").read_text())
    assert p.returncode == 0, f"{cat} worker failed"
print(f"utility study: {(time.time() - t0) / 60:.0f} min on {max(n_gpu, 1)} device(s)")

RES, HIST, PROBS = [], {}, {}
for cat in CATS:
    res, hist, probs = pickle.load(open(TMP / f"utility_{cat}.pkl", "rb"))
    RES += res
    HIST.update({(cat, c): v for c, v in hist.items()})
    PROBS.update({(cat, c): v for c, v in probs.items()})
VALSEG = {cat: conditions.base_set(H_VA[cat], N_VALSEG) for cat in CATS}
json.dump(RES, open(OUT / "utility_runs.json", "w"), indent=1)
""")

code(r"""
def agg(cat, cond, key):
    v = np.array([r[key] for r in RES if r["category"] == cat and r["condition"] == cond])
    return v.mean(), v.std()

CI, BOOT = {}, {}
for cat in CATS:
    ci, vals = segment.bootstrap({k[1]: v for k, v in HIST.items() if k[0] == cat}, n=200 if DRY else 1000)
    CI[cat], BOOT[cat] = ci, vals

rows = []
for cat in CATS:
    for cond in SETS[cat]["sets"]:
        pm, ps = agg(cat, cond, "pixel_auroc"); im, is_ = agg(cat, cond, "image_auroc"); jm, js = agg(cat, cond, "iou")
        lo, hi = CI[cat][cond]
        rows.append({"category": cat, "condition": cond,
                     "pixel AUROC": f"{pm:.4f} ± {ps:.4f}", "95 % CI": f"[{lo:.4f}, {hi:.4f}]",
                     "image AUROC": f"{im:.4f} ± {is_:.4f}", "IoU": f"{jm:.4f} ± {js:.4f}"})
table(rows)
""")

code(r"""
# paired differences (same bootstrap draws): does the DDPM add anything?
rows = []
for cat in CATS:
    v = BOOT[cat]
    for r in RATIOS:
        for a, b in [(f"Proc+DDPM {r}", "Proc"), (f"Proc+DDPM {r}", f"Proc+Proc {r}"),
                     (f"Proc+Proc {r}", "Proc"), (f"Proc+Aug {r}", "Proc")]:
            d = v[a] - v[b]
            lo, hi = np.percentile(d, [2.5, 97.5])
            rows.append({"category": cat, "comparison": f"{a}  −  {b}", "Δ pixel AUROC": float(d.mean()),
                         "95 % CI": f"[{lo:+.4f}, {hi:+.4f}]",
                         "verdict": "gain" if lo > 0 else ("loss" if hi < 0 else "no significant difference")})
table(rows)
""")

code(r"""
# per real-defect type (seed-averaged pixel AUROC), main conditions at r = 1
main = ["Proc", "Proc+Aug 1.0", "Proc+Proc 1.0", "Proc+DDPM 1.0"]
rows = []
for cat in CATS:
    types = sorted(RES[[r["category"] for r in RES].index(cat)]["pixel_auroc_by_type"])
    for t in types:
        row = {"category": cat, "real defect type": t}
        for cond in main:
            row[cond] = float(np.mean([r["pixel_auroc_by_type"][t] for r in RES
                                       if r["category"] == cat and r["condition"] == cond]))
        rows.append(row)
table(rows)
""")

code(r"""
# qualitative: real test defects, predictions of the seed-0 segmenters
fig, ax = plt.subplots(2 * 3, 6, figsize=(12, 12))
conds = ["Proc", "Proc+Proc 1.0", "Proc+DDPM 1.0"]
for ci, cat in enumerate(CATS):
    t = TEST[cat]
    d = np.where(t["labels"] == 1)[0]
    pick = d[np.linspace(0, len(d) - 1, 3).astype(int)]
    for k, i in enumerate(pick):
        r = 3 * ci + k
        ax[r, 0].imshow(t["images"][i]); ax[r, 0].set_title(f"{cat}: {t['types'][i]}", fontsize=7)
        ax[r, 1].imshow(t["masks"][i], cmap="gray"); ax[r, 1].set_title("ground truth", fontsize=7)
        for j, cond in enumerate(conds):
            ax[r, 2 + j].imshow(PROBS[(cat, cond)][i].astype(np.float32), cmap="magma", vmin=0, vmax=1)
            ax[r, 2 + j].set_title(cond, fontsize=7)
        ax[r, 5].imshow(np.abs(PROBS[(cat, "Proc+DDPM 1.0")][i].astype(np.float32)
                               - PROBS[(cat, "Proc+Proc 1.0")][i].astype(np.float32)), cmap="viridis", vmin=0, vmax=1)
        ax[r, 5].set_title("|DDPM − Proc+Proc|", fontsize=7)
for a in ax.flat: a.axis("off")
fig.suptitle("Real test defects and segmenter probability maps (seed 0)")
show("fig_seg_qualitative")
""")

code(r"""
# synthetic training examples actually given to the segmenter (extra set, r = 1)
fig, ax = plt.subplots(4, 8, figsize=(12, 6.3))
for ci, cat in enumerate(CATS):
    ex, em, pp, dd = SETS[cat]["extra"]
    for j in range(8):
        ax[2 * ci, j].imshow(pp[j]); ax[2 * ci, j].set_title(f"{cat} Proc+Proc", fontsize=6)
        ax[2 * ci + 1, j].imshow(dd[SELECTED][j]); ax[2 * ci + 1, j].set_title(f"{cat} DDPM {SELECTED}", fontsize=6)
        for a, img in ((ax[2 * ci, j], pp[j]), (ax[2 * ci + 1, j], dd[SELECTED][j])):
            a.contour(em[j], levels=[0.5], colors="cyan", linewidths=0.5)
for a in ax.flat: a.axis("off")
fig.suptitle("Same extra (x_i, m_i): procedural fill (control) vs DDPM fill (cyan: mask)")
show("fig_seg_training_examples")
""")

# =========================================================================== 8. export
md(r"""
## 8. Generated data and results export

The DDPM-generated defects used in §7 (configuration `SELECTED`, r = 1, both categories) are saved
with their masks and metadata in `generated/`, together with a PNG sheet per category. They are
derivatives of MVTec AD and are shared under the same CC BY-NC-SA 4.0 licence, with attribution.
All metrics are written to `results/results.json`.
""")

code(r"""
gen_dir = OUT / "generated"; gen_dir.mkdir(exist_ok=True)
for cat in CATS:
    ex, em, pp, dd = SETS[cat]["extra"]
    np.savez_compressed(gen_dir / f"{cat}_ddpm_{SELECTED}.npz",
                        images=(dd[SELECTED] * 255).round().astype(np.uint8),
                        masks=em.astype(np.uint8), healthy=(ex * 255).round().astype(np.uint8))
    n_rows = min(8, len(dd[SELECTED]) // 16)
    sheet = np.concatenate([np.concatenate(list(dd[SELECTED][r * 16:(r + 1) * 16]), 1)
                            for r in range(n_rows)], 0)
    plt.imsave(gen_dir / f"{cat}_ddpm_{SELECTED}_sheet.png", sheet.clip(0, 1))
    json.dump({"category": cat, "config": SELECTED, "n": int(len(em)), "ddim_steps": DDIM_STEPS,
               "families": ["line", "blob"] * (len(em) // 2), "source": "MVTec AD train split (see splits/split.json)",
               "license": "CC BY-NC-SA 4.0, derivative of MVTec AD (Bergmann et al.)"},
              open(gen_dir / f"{cat}_ddpm_{SELECTED}.json", "w"), indent=1)

res_dir = OUT / "results"; res_dir.mkdir(exist_ok=True)
json.dump({"selected": SELECTED, "train_meta": METAS,
           "quality": [{k: (float(v) if isinstance(v, (float, np.floating)) else v) for k, v in r.items()} for r in QROWS],
           "diversity_lpips": {f"{c}|{f}": v for (c, f), v in DIV.items()}, "memorisation": MEM,
           "utility_runs": RES, "utility_ci": CI,
           "sizes": {"N_EVAL": N_EVAL, "N_BASE": N_BASE, "SEEDS": SEEDS, "SEG_STEPS": SEG_STEPS,
                     "DDIM_STEPS": DDIM_STEPS}},
          open(res_dir / "results.json", "w"), indent=1, default=float)
print("written:", sorted(p.name for p in gen_dir.iterdir()), "+ results/results.json")
""")

md(r"""
## 9. Reading the results

The interpretation (which configuration preserves the healthy region best and why, whether DDPM
defects beat the procedural control, per-type behaviour and limitations) is developed in the
article; every number it quotes comes from the tables above.
""")

nb = {"cells": cells,
      "metadata": {"kernelspec": {"name": "python3", "display_name": "Python 3", "language": "python"},
                   "language_info": {"name": "python"}},
      "nbformat": 4, "nbformat_minor": 5}
out = ROOT / "IndustryGuardGenPlus.ipynb"
out.write_text(json.dumps(nb, indent=1, ensure_ascii=False), encoding="utf-8")
print("->", out, len(cells), "cells")
