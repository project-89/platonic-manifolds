"""Descriptive loss identity for the archived predictions. No fitting or selection."""
import json
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
OUT = ROOT / "results/geometry_of_number/living_wave"


def contributions(y, original, revised):
    change = revised - original
    norm = np.sum(y*y, axis=1) + y.shape[1]*.015**2
    align = 2*(y-original)*change / norm[:, None]
    size = change*change / norm[:, None]
    actual = ((original-y)**2 - (revised-y)**2)/norm[:, None]
    np.testing.assert_allclose(align-size, actual, rtol=1e-12, atol=1e-14)
    a, b = align.sum(axis=1), size.sum(axis=1)
    return dict(n=len(y), cross=float(a.mean()), squared_change=float(b.mean()),
                improvement=float((a-b).mean()), helps=int((a>b).sum()),
                overshoots=int(((a>0) & (a<=b)).sum()), wrong_direction=int((a<=0).sum()),
                thirds=[float(z.sum(axis=1).mean()) for z in np.split(actual, 3, axis=1)])


def analyze():
    meta = json.loads((OUT/"raw.json").read_bytes())
    strong = np.array([r["amplitude"] == .48 for r in meta])
    with np.load(OUT/"traces.npz") as t, np.load(OUT/"forecasts.npz") as p:
        y = t["truth"]
        # Interventions use identical estimated release positions and velocities.
        changes = (("cut", "live"), ("reset", "cut"), ("cut_uniform", "cut"),
                   ("mean_path", "live"), ("shuffle", "live"))
        return {a+"_to_"+b: {name:contributions(y[sel],p[a][sel],p[b][sel])
                             for name,sel in (("all",slice(None)), ("weak",~strong), ("strong",strong))}
                for a,b in changes}


if __name__ == "__main__":
    json.dump(analyze(), sys.stdout, indent=2, sort_keys=True, allow_nan=False)
    print()
