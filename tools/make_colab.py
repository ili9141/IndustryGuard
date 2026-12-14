"""Build colab/train_colab.ipynb: a self-contained Colab notebook that trains one DDPM
configuration (fallback when Kaggle GPUs are queued).

The igg/ package is embedded (same bundle as the Kaggle runner), the data comes from
Kaggle through the API (on Colab's network), and every artefact is written to Google
Drive so a disconnect only costs the time since the last checkpoint (training resumes).
"""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
from kaggle_job import bundle  # noqa: E402


def md(s):
    return {"cell_type": "markdown", "metadata": {}, "source": s.strip().splitlines(True)}


def code(s):
    return {"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [],
            "source": s.strip().splitlines(True)}


cells = [
    md("""
# IndustryGuard Gen+ — train one DDPM configuration on Colab

1. **Runtime → Change runtime type → T4 GPU.**
2. Add a Colab secret (key icon, left bar) named `KAGGLE_API_TOKEN` holding a Kaggle token, with notebook access on.
3. Set `CONFIG` below (`A`, `B` or `C`), then **Runtime → Run all**.

Outputs go to Google Drive, `MyDrive/industryguard/<CONFIG>`. If Colab disconnects, run all again: training resumes from the last checkpoint.
"""),
    code("""
CONFIG = "A"      # A, B or C
STEPS = 30000     # identical for A, B and C (equal budget) — set from the pilot
TIME_CAP_MIN = 170
"""),
    code("""
from google.colab import drive, userdata
import os, subprocess
drive.mount('/content/drive')
OUT = f"/content/drive/MyDrive/industryguard/{CONFIG}"
os.makedirs(OUT, exist_ok=True)
os.environ["KAGGLE_API_TOKEN"] = userdata.get("KAGGLE_API_TOKEN")
!nvidia-smi --query-gpu=name,memory.total --format=csv
"""),
    code("""
# MVTec AD from Kaggle (only leather + tile are extracted)
if not os.path.isdir("/content/mvtec/leather"):
    !pip -q install -U kaggle
    !kaggle datasets download ipythonx/mvtec-ad -p /content/dl --quiet
    !mkdir -p /content/mvtec && cd /content/mvtec && unzip -q /content/dl/mvtec-ad.zip "leather/*" "tile/*" "*/leather/*" "*/tile/*" || true
    !find /content/mvtec -maxdepth 3 -type d -name train | head
"""),
    code("""
# the igg package, embedded (identical to the code pushed to Kaggle)
import base64, io, zipfile
BUNDLE = "%s"
zipfile.ZipFile(io.BytesIO(base64.b64decode(BUNDLE))).extractall("/content/src")
%%cd /content/src
""" % bundle()),
    code("""
!python -m igg.train_ddpm --config $CONFIG --steps $STEPS --out "$OUT" --data /content/mvtec \\
    --time-cap-min $TIME_CAP_MIN --workers 2 --log-every 100
"""),
    code("""
from IPython.display import Image, display
import json
print(json.dumps(json.load(open(f"{OUT}/meta.json")), indent=1))
display(Image(f"{OUT}/samples_{CONFIG}.png"))
"""),
]

nb = {"cells": cells, "metadata": {"accelerator": "GPU", "kernelspec": {"name": "python3",
      "display_name": "Python 3"}, "language_info": {"name": "python"}},
      "nbformat": 4, "nbformat_minor": 5}
out = ROOT / "colab" / "train_colab.ipynb"
out.parent.mkdir(exist_ok=True)
out.write_text(json.dumps(nb, indent=1), encoding="utf-8")
print("->", out)
