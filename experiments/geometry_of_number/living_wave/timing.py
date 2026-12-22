"""Post-run descriptive timing check. Only read the existing archive.
Small-delay approximation y(t-lag) ~ y(t) - lag * y'(t). Remove the
component parallel to y so that changing amplitude alone cannot make lag.
"""
import json
import sys
from pathlib import Path

import numpy as np

OUT = Path(__file__).resolve().parents[3]/"results/geometry_of_number/living_wave"


def dot(x, y):
    return np.sum(x*y, axis=1)


def separate(y, prediction):
    derivative = np.gradient(y, 0.1, axis=1, edge_order=2)
    v = derivative - y * (dot(y,derivative)/dot(y,y))[:,None]
    e = prediction - y
    lag = -dot(e,v)/dot(v,v)
    amplitude = dot(e,y)/dot(y,y)
    leftover = e - amplitude[:,None]*y + lag[:,None]*v
    scale = dot(y,y)+y.shape[1]*.015**2
    pieces = np.stack([amplitude**2*dot(y,y), lag**2*dot(v,v),
                       dot(leftover,leftover)]) / scale
    np.testing.assert_allclose(pieces.sum(axis=0), dot(e,e)/scale, rtol=1e-12)
    return dict(median_lag=float(np.median(lag)), positive=int(sum(lag>0)),
                amplitude=float(pieces[0].mean()), timing=float(pieces[1].mean()),
                remaining=float(pieces[2].mean()), lag=lag.tolist())


def read():
    rows = json.loads((OUT/"raw.json").read_bytes())
    high = np.array([r["amplitude"] == .48 for r in rows])
    k = np.array([r["k"] for r in rows])
    results = {"scope":"PRELIMINARY / EXPLORATORY. Post-run projections only."}
    with np.load(OUT/"traces.npz") as t, np.load(OUT/"forecasts.npz") as a:
        for label, sel in (("weak",~high), ("strong",high)):
            written = t["live_release"][2,sel]
            final = t["live_end"][2,sel]
            corr = [float(np.corrcoef(ka,kb)[0,1]) for ka,kb in zip(written, k[sel])]
            ks = ("live","cut","reset","frozen","elastic","rational","kalman")
            results[label] = dict(seeds=[r["seed"] for i,r in enumerate(rows) if sel[i]],
                mean_release=float(written.mean()), mean_end=float(final.mean()),
                mean_within_ring_corr=float(np.mean(corr)), ring_corr=corr,
                arms={name:separate(t["truth"][sel], a[name][sel]) for name in ks})
    return results


if __name__ == "__main__":
    json.dump(read(), sys.stdout, indent=2, sort_keys=True, allow_nan=False)
    print()
