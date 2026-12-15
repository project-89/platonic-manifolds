"""CPU replay of selected 2D maps against frozen I5A states and ZeroNN."""
import argparse
from io import BytesIO
import json
from pathlib import Path

import numpy as np
import scipy
from scipy.linalg import svd

from experiments.molecular_2d_anchors.bundle import ROOT, I5, TIER, clean, digest, original
from experiments.molecular_2d_anchors.measure import MANIFEST, Refit, checked, cosine, panel, qwen_data
from experiments.molecular_2d_anchors.projection import PATHS, SIZES, polar, select
from experiments.molecular_2d_sites.maps import _sources
from .selection import design, squared, tanimoto

PRIOR = ROOT / "results/molecular_2d_anchors"
ANCHORS = "39793101a366a82b74189ea2133b696f05368c5358c7c095d23bdcf1475c0279"


def pins(root, expected):
    lines = checked(root/"receipts.sha256", expected).decode().splitlines()
    return {name.removeprefix("./"): h for h,name in map(str.split, lines)}


def write(path, data):
    with path.open("x") as f:
        f.write(json.dumps(data, indent=1, allow_nan=False) + "\n")


def geometry(x, q, sim, tc, ix):
    _, s, vt = svd(x[ix], full_matrices=False)
    rank = int(np.sum(s > s[0]*1e-10))
    basis = vt[:rank].T
    return dict(rank=rank, pool=squared(x @ basis).mean(), energy=squared(q @ basis),
                nearest=sim[:,ix].max(1), tanimoto=tc[:,ix].max(1))


def shuffles(n):
    rng = np.random.default_rng([891717,n])
    for _ in range(4):
        perm = rng.permutation(n)
        while np.any(perm == np.arange(n)):
            perm = rng.permutation(n)
        yield perm


def scores(data, targets, source, gauss, residual, ix, stability):
    x, q = data["live_x"], data["live_q"]
    row = {}
    if not stability and len(ix) > 1:
        a, test = source.chart(ix)
        row["swap"] = ix[np.array(list(shuffles(len(ix))))]
    for key, (y, t, other) in targets.items():
        pred, length, rank = polar(x[ix], y[ix], q)
        row[key] = cosine(pred,t)
        row[key+"_length"] = length
        row[key+"_rank"] = rank
        if stability:
            continue
        for k in ("fixed", "fp"):
            z = polar(data[k+"_x"][ix], y[ix], data[k+"_q"])[0]
            row[key+"_"+k] = cosine(z,t)
        if key == "state":
            row["residual"] = cosine(pred,residual)
        if len(ix) > 1:
            b, truth = other.chart(ix)
            row[key+"_refit"] = cosine(polar(a,b,test)[0], truth)
            wrong = [polar(x[ix], y[j], q)[0] for j in row["swap"]]
            row[key+"_shuffle"] = np.stack([cosine(z,t) for z in wrong])
            if key == "state":
                row["residual_shuffle"] = np.stack([cosine(z,residual) for z in wrong])
    if not stability:
        row["gaussian"] = np.stack([
            cosine(polar(x[ix],data[k+"_x"][ix],q)[0],gauss[k])
            for k in (f"gaussian{i}" for i in range(8))])
    return row


def check_full(row):
    for kind in ("state", "atlas"):
        with np.load(PRIOR/kind/"n768.npz") as z:
            for k in ("live","refit","fixed","fp","live_length"):
                arm = kind + {"live":"", "live_length":"_length"}.get(k, "_"+k)
                np.testing.assert_allclose(row[arm], z[k][0], atol=1e-9, rtol=0)
            if kind == "state":
                np.testing.assert_allclose(row["residual"],z["residual"][0],atol=1e-9,rtol=0)
            else:
                for j,v in enumerate(row["gaussian"]):
                    np.testing.assert_allclose(v,z[f"gaussian{j}"][0],atol=1e-9,rtol=0)


def run(dest):
    commit = clean()
    dest.mkdir()
    tr = np.array(panel()["train"])
    phys, words = _sources()
    raw = original()["inputs.npz"]
    with np.load(BytesIO(raw)) as z:
        x = z["live_x"]
    fp = phys["fp"][tr]
    plan = design(x,fp)
    write(dest/"selection.json",plan)
    print("Selection locked", digest((dest/"selection.json").read_bytes()), flush=True)

    prior = pins(PRIOR, ANCHORS)
    for name,h in prior.items():
        if name.endswith((".zip",".npz","lock.json")):
            checked(PRIOR/name,h)
    sig = pins(I5, MANIFEST)
    f = dict(np.load(BytesIO(checked(I5/"features/features.npz", sig["features/features.npz"]))))
    gauss = dict(np.load(BytesIO(checked(I5/"bridge/targets.npz",sig["bridge/targets.npz"]))))
    with np.load(BytesIO(raw)) as z:
        data = {k:z[k] for k in z.files if k.endswith("_x") or
                k in ("ids","lengths","live_q","fixed_q","fp_q","name_q","spelling_q")}
    source = Refit(phys["live"][tr],f["live"])
    y, t, residual, native = qwen_data(PRIOR,data,sig)
    targets = dict(state=(y,t,native),
                   atlas=(data["zeronn_x"],data["name_q"],Refit(words["atlas"][tr],f["atlas"])))
    q = data["live_q"]
    sim, tc = q @ x.T, tanimoto(f["fp"],fp)

    def save(name, **row):
        if not all(np.isfinite(a).all() for a in row.values()):
            raise ValueError(name)
        np.savez_compressed(dest/(name+".npz"), **row)

    for n in SIZES:
        random = []
        for j in range(1 if n == 768 else PATHS):
            ix = select(j,n)[0]
            random.append(dict(index=ix, **geometry(x,q,sim,tc,ix)))
        save(f"random_{n}", **{k:np.stack([r[k] for r in random]) for k in random[0]})
    for name, ids in plan["indices"].items():
        ix = np.array(ids)
        geo = geometry(x,q,sim,tc,ix)
        row = scores(data,targets,source,gauss,residual,ix,name.startswith("subset"))
        if len(ix) == 768:
            check_full(row)
        save(name,index=ix,**geo,**row)
        print(name, "complete", flush=True)
    files = {p.name:digest(p.read_bytes()) for p in sorted(dest.iterdir())}
    write(dest/"lock.json", dict(tier=TIER, commit=commit, i5=MANIFEST, i5a=ANCHORS, files=files,
                                 numpy=np.__version__, scipy=scipy.__version__))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("dest",type=Path)
    run(parser.parse_args().dest)
