"""Minimize the I5 input archive and keep its checkpoint, hook and scoring harness."""
import argparse
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
import subprocess
from zipfile import ZipFile, ZipInfo, ZIP_DEFLATED

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
I5 = ROOT / "results/molecular_2d_replication_gpu"
BASE_SHA = "83ca4496640e274541b2995cfd9a373e5093ec60d20c9de66938dc151ed27872"
TIER = "PRELIMINARY / EXPLORATORY"


def digest(b):
    return sha256(b).hexdigest()


def clean():
    if subprocess.check_output(["git", "status", "--porcelain"], cwd=ROOT):
        raise RuntimeError("Use a clean checkout for measurement")
    return subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()


def original():
    raw = (I5 / "i5.zip").read_bytes()
    if digest(raw) != BASE_SHA:
        raise ValueError("Unexpected I5 input bundle")
    with ZipFile(BytesIO(raw)) as z:
        return {k: z.read(k) for k in z.namelist()}


def make(dest):
    commit = clean()
    base = original()
    with np.load(BytesIO(base["inputs.npz"])) as a:
        buf = BytesIO()
        np.savez_compressed(buf, **{k: a[k] for k in
                            ("live_x","live_q","prompts","host","start","ids","lengths")})
    old = 'residual=geo["residual"],states=full[768:]'
    src = base["ladder.py"].decode()
    if src.count(old) != 1:
        raise ValueError("I5 runner changed")
    # Save the full reference states for local ablations. Keep the native test states separate.
    src = src.replace(old, 'refs=full[:768],states=full[768:]')
    compile(src, "ladder.py", "exec")
    files = {"inputs.npz": buf.getvalue(), "ladder.py": src.encode(), "numerics.py": base["numerics.py"],
             "models.json": json.dumps({"7": json.loads(base["models.json"])["7"]}).encode(),
             "projection.py": (HERE/"projection.py").read_bytes(), "PROTOCOL.md": (HERE/"PROTOCOL.md").read_bytes()}
    meta = dict(tier=TIER, commit=commit, i5=BASE_SHA, files={k:digest(v) for k,v in files.items()})
    files["bundle.json"] = json.dumps(meta, sort_keys=True, indent=1).encode()
    with ZipFile(dest, "x") as z:
        for k,v in files.items():
            z.writestr(ZipInfo(k), v, compress_type=ZIP_DEFLATED)
    pin = digest(dest.read_bytes())
    dest.with_suffix(".sha256").write_text(f"{pin}  {dest.name}\n")
    print(dest.name, pin)


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("dest", type=Path)
    make(cli.parse_args().dest)
