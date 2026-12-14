"""Re-publish one trained run's files from a mounted kernel output.

Kaggle cannot mount another account's PRIVATE kernel output, and config C was trained on
a different account than A and B. A one-minute CPU kernel on C's account mounts its own
run and copies the checkpoint plus its log and meta into a public kernel output, which
the final notebook can then mount beside A and B. Nothing passes through a local machine.

    python -m igg.share ema_C.pt ../out/C
"""
import shutil
import sys
from pathlib import Path


def main(name: str, dest: str) -> None:
    hits = sorted(Path("/kaggle/input").rglob(name))
    if not hits:
        raise SystemExit(f"{name} not found under /kaggle/input")
    src = hits[0].parent
    out = Path(dest)
    out.mkdir(parents=True, exist_ok=True)
    for f in src.iterdir():
        if f.is_file() and f.name != "last.pt":  # the resume checkpoint is not needed
            shutil.copy2(f, out / f.name)
            print("copied", f.name, f.stat().st_size, flush=True)


if __name__ == "__main__":
    main(*sys.argv[1:3])
