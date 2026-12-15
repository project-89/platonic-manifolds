"""I5E. Refit only the orientation inside two fixed spans."""
import json
from pathlib import Path
import sys

import numpy as np
from scipy.linalg import svd

from experiments.molecular_2d_anchors.bundle import TIER, clean
from experiments.molecular_2d_differences.measure import polar
from experiments.molecular_2d_matrix.prepare import save
from experiments.molecular_2d_matrix.views import unit
from .prepare import PANEL, SELECTION, design, digest
from .targets import build

UNIFORM, BLOCK = 999, 199
MAIN = ("state", "atlas")
CONTROLS = ("individual_state", "individual_atlas", "fixed", "fp", "gaussian0")


def permutations(lengths, n=UNIFORM, b=BLOCK):
    rng = np.random.default_rng(891725)
    order = np.arange(len(lengths))
    draws = [order] + [rng.permutation(order) for _ in range(n)]
    rng = np.random.default_rng(891726)
    groups = [np.flatnonzero(lengths == k) for k in np.unique(lengths)]
    for _ in range(b):
        pi = order.copy()
        for ids in groups:
            pi[ids] = rng.permutation(ids)
        draws.append(pi)
    return np.stack(draws)


def length(a):
    return np.linalg.norm(a,axis=1)


def delta(a):
    return a[0::2] - a[1::2]


def directed(z, d):
    """One column per query, both donor roles, against the same two names."""
    left = np.einsum("ij,ij->i",z[0::2],d)
    right = -np.einsum("ij,ij->i",z[1::2],d)
    return np.column_stack((left,right)).ravel()


def measure_maps(x, y, q, candidates, draws):
    u, r = np.linalg.qr(x.T, mode="reduced")
    v, s = np.linalg.qr(y.T, mode="reduced")
    a = q @ u
    radius = length(a)
    if np.min(radius) <= 1e-12:
        raise ValueError("Unprojectable query")
    w = unit(a)
    raw_dist, unit_dist = length(delta(a)), length(delta(w))
    dy = {k:delta(t) @ v for k,t in candidates.items()}
    out = dict(radius=radius, raw_distance=raw_dist, distance=unit_dist,
               min_ratio=np.empty(len(draws)), drift=np.empty((len(draws),3)))
    for k,d in dy.items():
        out[k] = np.empty((len(draws), len(q)))
        out[k+"_target"] = length(delta(candidates[k]))
        out[k+"_projected"] = length(d)
    for h,pi in enumerate(draws):
        left, values, right = svd(r @ s[:,pi].T, full_matrices=False, lapack_driver="gesvd")
        out["min_ratio"][h] = values[-1]/values[0]
        if not values[-1] > 1e-10*values[0]:
            raise ValueError("Rank loss under reference permutation")
        z = w @ (left @ right)
        raw = radius[:,None] * z
        out["drift"][h] = [np.max(np.abs(length(raw)-radius)),
                           np.max(np.abs(length(delta(raw))-raw_dist)),
                           np.max(np.abs(length(delta(z))-unit_dist))]
        if h in (0,1,len(draws)-1):
            full, norm, rank = polar(x,y[pi],q)
            if rank != len(x):
                raise ValueError("Full chart rank mismatch")
            np.testing.assert_allclose(norm, radius, atol=1e-10, rtol=0)
            np.testing.assert_allclose(z @ v.T, full, atol=1e-10, rtol=0)
        for k,d in dy.items():
            out[k][h] = directed(z,d)
            if h in (0,1,len(draws)-1):
                np.testing.assert_allclose(out[k][h], directed(full,delta(candidates[k])),
                                           atol=1e-10,rtol=0)
    if out["drift"].max() > 1e-10:
        raise ValueError("Orientation changed distances")
    return out


def write(dest, name, data):
    if not all(np.all(np.isfinite(a)) for a in data.values()):
        raise ValueError("Nonfinite "+name)
    np.savez_compressed(dest/(name+".npz"), **data)


def measure(work, dest):
    commit = clean()
    p, sets = design()
    meta = json.loads((work/"inputs.json").read_bytes())
    for k,pin in meta["files"].items():
        if digest(work/k)!=pin:
            raise ValueError(k)
    lock = json.loads((work/"pre.json").read_bytes())
    if lock["panel"]!=PANEL or lock["selection"]!=SELECTION:
        raise ValueError("Unexpected panel or anchors")
    if digest(work/"features/features.npz")!=json.loads((work/"features/manifest.json").read_bytes())["features.npz"]:
        raise ValueError("Feature archive changed")
    prompts = np.load(work/"prompts.npz")
    start = int(prompts["start"])
    # The six subject slots are left padded with the standalone space ID.
    lengths = (prompts["prompts"][:,start:start+6] != 220).sum(1)
    np.testing.assert_array_equal(lengths[768:],[r["length"] for r in p["rows"]])
    draws = permutations(lengths[sets[0]])
    dest.mkdir()
    save(dest/"pre.json", dict(commit=commit, tier=TIER, panel=PANEL, selection=SELECTION,
                               inputs=digest(work/"inputs.json"), qwen=digest(work/"qwen.json"),
                               uniform=UNIFORM, blocked=BLOCK))
    data = dict(np.load(work/"charts.npz"))
    state, atlas, checks = build(work,data)
    extra = dict(index=sets, permutations=draws, lengths=lengths[sets[0]], **checks)
    for key,(_,t,spell,cv) in zip(MAIN,(state,atlas)):
        extra[key+"_cv"] = cv
        extra[key+"_spelling"] = directed(spell,delta(t["raw"]))
    write(dest,"setup",extra)
    for name in MAIN+CONTROLS:
        ix = sets[int(name.startswith("individual"))]
        source = name if name in ("fixed","fp") else "live"
        target = atlas if name.endswith("atlas") else state
        y, truth = target[:2]
        if name == "gaussian0":
            y, truth = data[name+"_x"], dict(raw=data[name+"_q"])
        elif name in CONTROLS:
            truth = {k:v for k,v in truth.items() if k!="calibrated"}
        values = measure_maps(data[source+"_x"][ix], y[ix], data[source+"_q"], truth,
                              draws if name in MAIN else draws[:200])
        write(dest, name, values)
        print(name, len(values["min_ratio"]), "fits, max drift", values["drift"].max(), flush=True)
    save(dest/"lock.json", dict(tier=TIER, pre_run_bundle_sha256=digest(dest/"pre.json"),
         files={k.name:digest(k) for k in sorted(dest.glob("*.npz"))}))
    print("Scored", digest(dest/"lock.json"))


if __name__ == "__main__":
    measure(*map(Path,sys.argv[1:]))
