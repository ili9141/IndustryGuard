"""Small helpers for the notebook: locating artefacts, showing source, tables, images."""
from __future__ import annotations

import inspect
import json
import os
from pathlib import Path

import numpy as np

SEARCH = [Path("/kaggle/input"), Path("../out"), Path("out"), Path("/kaggle/working/out")]


def find(name: str) -> Path | None:
    """First file called `name` under the known artefact folders (Kaggle inputs, ../out)."""
    extra = os.environ.get("IGG_ARTEFACTS")
    for base in ([Path(extra)] if extra else []) + SEARCH:
        if base.is_dir():
            for p in base.rglob(name):
                return p
    return None


def show_source(*objs):
    """Render the source of functions / classes in the notebook, so the code that produced
    each result is visible next to it (the implementation lives in the igg/ package)."""
    from IPython.display import Markdown, display
    for o in objs:
        src = inspect.getsource(o)
        display(Markdown(f"`{o.__module__}.{o.__qualname__}`\n```python\n{src}```"))


def table(rows: list[dict], cols: list[str] | None = None, fmt: str = "{:.4f}"):
    """Markdown table from a list of dicts (pandas-free, renders on GitHub)."""
    from IPython.display import Markdown, display
    cols = cols or list(rows[0])
    f = lambda v: fmt.format(v) if isinstance(v, (float, np.floating)) else str(v)
    lines = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    lines += ["| " + " | ".join(f(r.get(c, "")) for c in cols) + " |" for r in rows]
    display(Markdown("\n".join(lines)))


def read_jsonl(path: Path) -> list[dict]:
    return [json.loads(l) for l in Path(path).read_text().splitlines() if l.strip()]


def to_img(t):
    """[-1,1] CHW / BCHW tensor -> [0,1] HWC / BHWC numpy."""
    a = t.detach().float().cpu().numpy()
    a = np.moveaxis(a, -3, -1)
    return ((a + 1) / 2).clip(0, 1)
