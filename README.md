# IndustryGuard Gen+

Projet du module **IA générative visuelle** (EMSI, 2026-2027), fiche 03.

The idea: train a diffusion model (DDPM) from scratch that adds a defect to a healthy
industrial texture, **only inside a mask we choose**, without touching the rest of the image.
Then check two things:

1. are the generated defects good? (background kept, defect really inside the mask, diversity, no copying)
2. do they help a segmentation model find **real** defects on MVTec AD?

We worked on two categories of MVTec AD: **leather** and **tile**, with 64x64 patches.

👉 The main file is **`IndustryGuardGenPlus.ipynb`**. It is already executed, so all the
outputs (tables, figures) are visible. The numbers in the article come from it.

## What we compared

Same model, same data, same number of steps for the three versions. Only the loss changes:

- **A**: the normal DDPM loss, ‖ε − ε̂‖²
- **B**: A + a term that punishes any change outside the mask (λp = 1)
- **C**: like B, but the defect pixels count more in the loss (λm = 2)

We fixed λp and λm before training (we did not have the GPU time to tune them).

## Results (short version)

- **B is the best for quality.** The error outside the mask is 0.0030, against 0.0081 for A and
  0.0196 for C. A and C tend to change the colour of the whole patch, B doesn't.
- None of the models copies its training data (nearest-neighbour check).
- **Segmentation of real defects** (pixel AUROC, mean of 3 seeds, extra data ratio 1):

  | | Proc only | + more Proc | + DDPM (B) |
  |---|---|---|---|
  | leather | 0.888 | 0.902 | 0.910 |
  | tile | 0.938 | 0.938 | 0.949 |

  On tile, the DDPM defects give about +0.011, and the bootstrap interval excludes 0. On
  leather the differences are not significant. The gain on tile is small, about the same size
  as the variation between seeds, so we don't want to oversell it. The details are in the
  article (Discussion).

The full tables are in the notebook (sections 6 and 7) and in `results/results.json`.

## Repo structure

```
IndustryGuardGenPlus.ipynb   executed notebook (the deliverable)
igg/                         our code, imported by the notebook
  data.py, pairs.py            loading MVTec, patches
  procedural.py                procedural masks (lines, blobs) and defects (scratch, stain, alteration)
  unet.py                      DDPM U-Net (18.5M params) + small segmentation U-Net (2.0M)
  diffusion.py                 cosine schedule, losses A/B/C, DDIM sampling, EMA
  train_ddpm.py                training script
  quality.py                   quality metrics
  seed_quality.py              quality of the seed-study runs, same protocol as the notebook
  segment.py, conditions.py, utility.py   segmentation experiment
splits/split.json            our train/val split (fixed, so everyone uses the same images)
generated/                   generated defects (.npz) + preview images
results/                     all metrics as json
figures/                     figures used in the article
paper/                       the article (LaTeX, IEEE template)
tools/                       scripts to run things on Kaggle and build the notebook/tables
```

## How to run it

We didn't have a good enough GPU locally, so everything ran on **Kaggle** (2x Tesla T4,
PyTorch 2.11) with the dataset [`ipythonx/mvtec-ad`](https://www.kaggle.com/datasets/ipythonx/mvtec-ad).

**1. Train the three models** (about 2h30 each; A and B together on the two GPUs of one session, C on another):

```bash
COMMON="--steps 18000 --time-cap-min 175 --ckpt-every-min 15 --log-every 100 --sample-every 3000 --workers 2"
python tools/kaggle_job.py push 1 ig-ab \
  --job "A:0:-m igg.train_ddpm --config A --out ../out/A $COMMON" \
  --job "B:1:-m igg.train_ddpm --config B --out ../out/B $COMMON"
python tools/kaggle_job.py push 1 ig-cfg-c --job "C:0:-m igg.train_ddpm --config C --out ../out/C $COMMON"
```

**2. Run the notebook** with the checkpoints mounted (about 3h30; the segmentation part
uses both GPUs, one for leather and one for tile):

```bash
python tools/kaggle_job.py push 1 ig-final --setup "pip install -q lpips" \
  --kernel-source <user>/ig-ab --kernel-source <user>/ig-cfg-c \
  --job "NB:-1:-m jupyter nbconvert --to notebook --execute IndustryGuardGenPlus.ipynb --output-dir /kaggle/working --ExecutePreprocessor.timeout=-1"
```

**3. Build the article tables** from the downloaded outputs (so we don't copy numbers by hand):

```bash
python tools/make_tables.py <downloaded folder>
```

**4. Seed study** (A, B and C retrained with seeds 1 and 2, then measured exactly like the notebook).
Train like step 1 with `--seed 1` / `--seed 2` and `--out ../out/A_s1` etc., then evaluate each run;
the seed-0 weights are evaluated again as a check, they must give the notebook's numbers:

```bash
python tools/kaggle_job.py push 1 ig-seedq-ab1 --no-notebook --setup "pip install -q lpips" \
  --kernel-source <user>/ig-seed1-ab --kernel-source <user>/ig-share-ab \
  --job "Q0:0:-m igg.seed_quality --run A_s0=/A/ema_A.pt --run B_s0=/B/ema_B.pt --out ../out/q_s0ab" \
  --job "Q1:1:-m igg.seed_quality --run A_s1=A_s1/ema_A.pt --run B_s1=B_s1/ema_B.pt --out ../out/q_s1ab"
# same for A_s2/B_s2 and C_s0/C_s1/C_s2, then:
python tools/seed_table.py <downloaded folders>   # -> results/seeds.json + paper/tables/seeds.tex
```

Locally, set `IGG_DATA` (MVTec folder) and `IGG_ARTEFACTS` (folder with `ema_A.pt`,
`ema_B.pt`, `ema_C.pt`). With `IGG_DRY=1` the notebook runs on CPU with tiny
sizes (it took about 1h30 on a Kaggle CPU). That's only useful to check that nothing crashes, the results mean nothing.

## Problems we ran into

Writing these down because each one cost us time:

- **Our first samples were pure noise**, even though training looked fine. The EMA (decay 0.999)
  still contained a lot of the random initialisation after 2,000 steps. We fixed it with an
  EMA warm-up.
- **The segmenter sometimes ended with NaN weights** (fp16 without a GradScaler), and results
  jumped from 0.54 to 0.95 between seeds. Adding a GradScaler + gradient clipping fixed it.
- **Our first confidence intervals did not contain the mean.** The AUROC was computed from
  histograms with linear bins, and almost all the pixels fell into the first bin. We switched to
  bins on the logit scale and checked against an exact AUROC.
- **Our evaluation numbers changed on CPU.** Re-running the seed-0 models on a CPU gave numbers up
  to 8 % off: the CPU and the GPU don't draw the same random noise from the same seed. On GPU they
  matched the notebook exactly, so all the seed-study evaluations ran on GPU.
- Kaggle can't mount another account's private outputs, so we had to re-publish the
  checkpoints in a public kernel (`igg/share.py`).

## Limits / what we would do next

- Each DDPM was trained with 3 seeds (0, 1, 2). B is the best at every seed, but the seed changes
  the results a lot (up to 7x for A), and 3 seeds are not enough to say if A is better than C.
  The segmentation part still uses only the seed-0 model.
- Only 64x64 patches and two categories (both textures).
- The DDPM only learns from our procedural defects, so it can't invent defects that don't look like them.
- 3 seeds for the segmenter is not much. With more we could say if the tile gain is real.
- The segmenter makes false positives on the image borders, which makes the image-level AUROC unreliable.

## Team

| | Part |
|---|---|
| Ilias Ait Barrehil | DDPM model: architecture, losses A/B/C, EMA, sampling, training |
| Mohamed Aymane Badia | Segmentation experiment: segmenter, conditions, Proc+Proc control, bootstrap |
| Adil Bouhoum | Quality evaluation, choice of the configuration, Kaggle runs |
| Achraf Abderrazik | Related work, intro and discussion of the article, notebook + repo |
| Othmane Moumen | Dataset, train/val split, procedural defect generator |

## Licence

MVTec AD is under CC BY-NC-SA 4.0, so we don't redistribute the original images. The
generated patches in `generated/` come from them and follow the same licence.
