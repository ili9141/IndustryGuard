# IndustryGuard Gen+

Conditional DDPM inpainting for synthetic industrial defects, trained from scratch on
MVTec AD (*leather*, *tile*). Given a healthy patch `x` and a mask `m`, the model draws a
defect inside `m` and leaves the rest of the patch unchanged. We compare three training
losses (A, B, C), measure the quality of the generated defects, and test whether they help
a segmenter find **real** defects better than procedural ones.

**Start with [`IndustryGuardGenPlus.ipynb`](IndustryGuardGenPlus.ipynb).** It is the
executed notebook, and every number and figure in the article comes from its outputs.

## The three configurations

All three share the architecture, data stream, steps, batch, learning rate and seed. Only
the loss changes.

| Config | Loss |
|---|---|
| A | ‖ε − ε̂‖² (standard DDPM) |
| B | A + λp · E[ᾱ_t ‖(1 − m) ⊙ (ŷ₀ − x)‖²] (preserve the background) |
| C | ‖(1 + λm·m) ⊙ (ε − ε̂)‖² + the B term (weight the defect pixels) |

λp = 1 and λm = 2 were fixed before training.

## Repository

| Path | Content |
|---|---|
| `IndustryGuardGenPlus.ipynb` | the deliverable: data, protocol P, model, samples, quality, utility, export |
| `igg/` | the package the notebook and the training jobs import |
| `igg/procedural.py` | protocol P: masks (lines, blobs), operators (scratch, stain, alteration) |
| `igg/unet.py` | the DDPM U-Net (18.5 M params) and the segmenter U-Net |
| `igg/diffusion.py` | cosine schedule, the A/B/C losses, DDIM sampler, EMA |
| `igg/train_ddpm.py` | training script (resumable, time-capped) |
| `igg/quality.py`, `igg/segment.py`, `igg/conditions.py` | evaluation |
| `splits/split.json` | frozen train/val split of the healthy images (by image, 80/20, seed 0) |
| `generated/` | generated defect patches (`.npz` + contact sheets) and their metadata |
| `results/results.json` | every metric reported in the article |
| `figures/` | the figures used in the article |
| `tools/kaggle_job.py` | runs the training and the notebook on Kaggle GPUs |
| `tools/make_notebook.py` | builds the notebook from source |
| `paper/` | the article (LaTeX, IEEE conference template) |

## Reproducing

Everything ran on Kaggle (Tesla T4, PyTorch 2.11, Python 3.13) with the
[`ipythonx/mvtec-ad`](https://www.kaggle.com/datasets/ipythonx/mvtec-ad) dataset.

```bash
# train A and B on the two GPUs of one session, C on another (≈ 2.5 h each)
COMMON="--steps 18000 --time-cap-min 175 --ckpt-every-min 15 --log-every 100 --sample-every 3000 --workers 2"
python tools/kaggle_job.py push 1 ig-ab \
  --job "A:0:-m igg.train_ddpm --config A --out ../out/A $COMMON" \
  --job "B:1:-m igg.train_ddpm --config B --out ../out/B $COMMON"
python tools/kaggle_job.py push 1 ig-cfg-c --job "C:0:-m igg.train_ddpm --config C --out ../out/C $COMMON"

# run the notebook on GPU with the three checkpoints mounted. GPU -1 leaves both T4s
# visible: section 7 trains leather and tile in parallel, one worker per GPU (≈ 4 h in total)
python tools/kaggle_job.py push 1 ig-final --setup "pip install -q lpips" \
  --kernel-source <user>/ig-ab --kernel-source <user>/ig-cfg-c \
  --job "NB:-1:-m jupyter nbconvert --to notebook --execute IndustryGuardGenPlus.ipynb --output-dir /kaggle/working --ExecutePreprocessor.timeout=-1"
```

Kaggle cannot mount another account's private output. If the runs live on different
accounts, re-publish a checkpoint with `python -m igg.share ema_C.pt ../out/C` in a public
CPU kernel (`--cpu --public`) and mount that kernel instead.

The article's result tables are generated from the executed notebook, not typed by hand:
`python tools/make_tables.py <downloaded run folder>` writes `paper/tables/*.tex`.

The notebook also runs end to end on a CPU in a few minutes with `IGG_DRY=1`. That mode
uses tiny sizes and is only a smoke test.

To run it locally, point `IGG_DATA` at an MVTec AD folder and `IGG_ARTEFACTS` at a folder
holding `ema_A.pt`, `ema_B.pt` and `ema_C.pt`.

## Team

EMSI, Artificial Intelligence and Data Science, 2026–2027.

| Member | Part | Main files |
|---|---|---|
| Ilias Berhil | Conditional DDPM: architecture, losses A/B/C, EMA, DDIM sampling, training | `igg/unet.py`, `igg/diffusion.py`, `igg/train_ddpm.py` |
| Mohamed Aymane Badia | Segmentation utility study: segmenter, conditions, Proc+Proc control, bootstrap CIs | `igg/segment.py`, `igg/conditions.py`, `igg/utility.py` |
| Adil Bouhoum | Generative quality evaluation, selection rule, GPU runs on Kaggle | `igg/quality.py`, `tools/kaggle_job.py` |
| Achraf Abderrazik | Related work, introduction and discussion, notebook and repository integration | `tools/make_notebook.py`, `tools/make_tables.py`, `paper/` |
| Othmane Moumen | Dataset, train/val split, procedural defect generator (protocol P) | `igg/data.py`, `igg/procedural.py`, `igg/pairs.py`, `splits/` |

## Licence

MVTec AD is CC BY-NC-SA 4.0: the source images are not redistributed here. The generated patches in `generated/` are derived from them and carry
the same licence.
