"""Post hoc. Inspect the direction of each retained difference in the target chart."""
import argparse
import json

import numpy as np

from experiments.molecular_2d_contrasts.measure import dot, targets
from experiments.molecular_2d_anchors.bundle import clean
from .measure import TIER, polar
from .prepare import HERE, design, digest
from .selection import POLICIES


def length(v):
    return np.linalg.norm(v, axis=1)


def measure():
    panel, sets = design()
    data = dict(np.load(HERE/"charts.npz"))
    raw = dict(np.load(HERE/"scores/margins.npz"))
    geo = dict(np.load(HERE/"scores/geometry.npz"))
    x, q = data["live_x"], data["live_q"]
    y, truth, _, _, _ = targets(HERE, data)
    # Every unique within-contest pair contributes once, regardless of who wins.
    pairs = {tuple(edge): k for k, edge in enumerate(raw["edges"])}
    fwd = np.flatnonzero(raw["edges"][:, 0] < raw["edges"][:, 1])
    i, j = raw["edges"][fwd].T
    rev = np.array([pairs[b, a] for a, b in zip(i, j)])
    assert len(fwd) == 3 * panel["primary"] + panel["near"]
    assert geo["valid"].all()
    rows = dict(i=i, j=j, retention=geo["contest"][:2, fwd])
    for key, train, t in (("state", y, truth), ("atlas", data["zeronn_x"], data["zeronn_q"])):
        dt = t[i] - t[j]
        for fit, ix in enumerate(sets[:2]):
            unit, radius, rank = polar(x[ix], train[ix], q)
            assert rank == len(ix) and np.all(radius > 1e-12)
            m = raw[key+"_live"][fit]
            for form, r in (("normalized", np.ones_like(radius)), ("raw", radius)):
                dz = unit[i] * r[i, None] - unit[j] * r[j, None]
                signed = m[fwd] * r[i] + m[rev] * r[j]
                np.testing.assert_allclose(signed, dot(dz, dt), atol=1e-12, rtol=0)
                if form == "raw":
                    retained = (length(dz) / length(q[i]-q[j]))**2
                    np.testing.assert_allclose(retained, rows["retention"][fit], atol=1e-10, rtol=0)
                scale = length(dz) * length(dt)
                if not np.all(scale > 1e-12):
                    raise ValueError("Undefined angle on this panel")
                name = f"{key}_{form}_{POLICIES[fit]}_"
                rows[name+"sum"] = signed
                rows[name+"cosine"] = signed / scale
                rows[name+"length"] = length(dz)
    return rows


def summary(rows):
    n = design()[0]["primary"] * 3
    out = dict(tier=TIER, analysis="post hoc", margins=digest(HERE/"scores/margins.npz"))
    for part, s in (("triples", slice(None, n)), ("similar", slice(n, None))):
        d = out[part] = {}
        more = np.diff(rows["retention"][:, s], axis=0)[0] < -1e-10
        d.update(pairs=len(more), retained_more=int(more.sum()))
        for key in ("state", "atlas"):
            for form in ("raw", "normalized"):
                a = d[key+"_"+form] = {}
                for m in ("sum", "cosine", "length"):
                    v, w = [rows[f"{key}_{form}_{fit}_{m}"][s] for fit in POLICIES[:2]]
                    a[m] = dict(local5=float(v.mean()), individual=float(w.mean()),
                                improved_given_more=int(((v-w > 1e-10) & more).sum()))
    return json.dumps(out, indent=1, allow_nan=False)+"\n"


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("--write", action="store_true")
    args = cli.parse_args()
    root = HERE/"direction"
    if args.write:
        commit = clean()
        root.mkdir()
        (root/"run.json").write_text(json.dumps(dict(tier=TIER, commit=commit,
              report=digest(HERE/"report.json")), indent=1)+"\n")
    values = measure()
    if args.write:
        np.savez_compressed(root/"rows.npz", **values)
        (root/"summary.json").write_text(summary(values))
    with np.load(root/"rows.npz") as archived:
        for k, v in values.items():
            np.testing.assert_array_equal(v, archived[k])
    if (root/"summary.json").read_text() != summary(values):
        raise ValueError("Summary mismatch")
    print("Reproduced post hoc pair directions", digest(root/"summary.json"))
