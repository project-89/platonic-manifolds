"""Score new correspondence fits on the unchanged I5 triples. No model required for the atlas."""
import argparse
from io import BytesIO
import json
from pathlib import Path
from zipfile import ZipFile

import numpy as np
from scipy.linalg import eigh

from .bundle import ROOT, I5, clean, digest, original
from .projection import PATHS, SIZES, arm, decoder_jobs, polar, select
from experiments.molecular_2d_intervention.maps import _chart
from experiments.molecular_2d_matrix.views import rotate
from experiments.molecular_2d_sites.maps import _sources

PANEL = "4c0cfaa0027d72d908a0c0d6582245199d01dc3e7822672863583543de3a50d5"
HISTORY = "71a15d6d08e61e86a8336e682f56ea49eb66ba15d6a6bf287da0dc13c30c2654"
MANIFEST = "a5b69359105fac6c3c516cf5d47d836ea0435ef8bc15d10fb10736c44395ca6b"


def checked(path, expected):
    raw = path.read_bytes()
    if digest(raw) != expected:
        raise ValueError(path.name)
    return raw


def panel():
    p = json.loads(checked(I5 / "panel/panel.json", PANEL))
    h = json.loads(checked(ROOT / "experiments/r3d_v1_molecular_resonance/cache/r3d_v1_1_cohort_dataset.json",
                          HISTORY))["items"]
    ix = p["train"]
    ref = {h[i]["ik14"] for i in ix}
    test = {r["ik14"] for r in p["rows"]}
    if len(ix) != 768 or len(set(ix)) != 768 or len(test) != 903 or ref & test:
        raise ValueError("Reference split")
    return p


def unit(a):
    n = np.linalg.norm(a, axis=1, keepdims=True)
    if not np.isfinite(n).all() or np.min(n) < 1e-12:
        raise ValueError("Degenerate input")
    return a/n


class Refit:
    """Precache inner products only. Each local centering and PCA sees its own reference subset."""
    def __init__(self, train, test, native=False):
        x = train.reshape(len(train), -1).astype(float)
        z = test.reshape(len(test), -1).astype(float)
        self.gram = x @ x.T
        self.cross = z @ x.T
        self.sq = np.einsum("ij,ij->i", z, z)
        self.native = native

    def chart(self, ix):
        gram = self.gram[np.ix_(ix, ix)]
        mean = gram.mean(0)
        g = gram - mean - mean[:, None] + mean.mean()
        vals, axes = eigh(g, driver="evd")
        d = min(256, len(ix)-1, int(np.sum(vals > vals[-1]*1e-12)))
        if not d:
            raise ValueError("No centered fit")
        values = np.sqrt(vals[-d:][::-1])
        basis = axes[:, -d:][:, ::-1]
        x = unit(basis * values)
        cross = self.cross[:, ix]
        center = cross.mean(1, keepdims=True)
        q = (cross - center - mean + mean.mean()) @ (basis/values)
        # Compare in native residual space. Do not reward short projections of candidates.
        if self.native:
            q /= np.sqrt(self.sq[:, None] - 2*center + mean.mean())
        else:
            q = unit(q)
        return x, q


def cosine(q, t):
    return np.einsum("aid,ajd->aij", q.reshape(-1,3,q.shape[1]), t.reshape(-1,3,t.shape[1]))


def qwen_data(directory, data, pins):
    zip_path = directory/"qwen-7.zip"
    with ZipFile(zip_path) as z, ZipFile(directory/"anchor.zip") as source:
        meta = json.loads(z.read("run.json"))
        scores = z.read("scores.npz")
        if (meta["scores_sha256"] != digest(scores) or meta["bundle_sha256"] != digest(source.read("bundle.json"))
                or meta["size"] != "7" or meta["cut"] != 7 or meta["precision"] != "BF16"):
            raise ValueError("Wrong GPU data")
    with np.load(BytesIO(scores)) as a:
        for k in ("ids", "lengths"):
            np.testing.assert_array_equal(a[k], data[k])
        refs, targets = a["refs"], a["states"]
        expected = [arm(*job) for job in decoder_jobs()] + ["native","shared","unpatched","named"]
        if a["arms"].tolist() != expected or not np.isfinite(a["token_logp"]).all():
            raise ValueError("Missing decoder run")
    with ZipFile(BytesIO(checked(I5/"qwen-7.zip", pins["qwen-7.zip"]))) as z:
        with np.load(BytesIO(z.read("scores.npz"))) as old:
            np.testing.assert_array_equal(targets, old["states"])
    x = refs.astype(float).reshape(768,-1)
    y, mu, basis = _chart(x)
    test = targets.astype(float).reshape(903,-1)
    t = unit(test - mu) @ basis
    # Privileged target diagnostic only. Keep the spelling prediction fixed across all molecular maps.
    spell = data["spelling_q"] @ rotate(data["spelling_x"], y)[0]
    correction = (mu + np.linalg.norm(x-mu,axis=1).mean() * (spell @ basis.T)).astype(np.float32)
    residual = unit(test - correction) @ basis
    return y, t, residual, Refit(refs, targets, native=True)


def run(kind, directory, dest):
    commit = clean()
    pins = {name.removeprefix("./"): h for h,name in (l.split() for l in
            checked(I5/"receipts.sha256", MANIFEST).decode().splitlines())}
    p = panel()
    tr = np.array(p["train"])
    phys, words = _sources()
    f = np.load(BytesIO(checked(I5/"features/features.npz", pins["features/features.npz"])))
    data = dict(np.load(BytesIO(original()["inputs.npz"])))
    source = Refit(phys["live"][tr], f["live"])
    atlas = kind == "atlas"
    if atlas:
        y, target = data["zeronn_x"], data["name_q"]
        other = Refit(words["atlas"][tr], f["atlas"])
        gauss = dict(np.load(BytesIO(checked(I5/"bridge/targets.npz", pins["bridge/targets.npz"]))))
    else:
        y, target, residual, other = qwen_data(directory, data, pins)
    dest.mkdir()
    x, q = data["live_x"], data["live_q"]
    records = []
    for n in SIZES:
        slots = {}
        for j in range(1 if n == 768 else PATHS):
            ix, alt = select(j, n)
            row = {"index": ix}
            def measure(key, xfit, yfit, query, candidates):
                pred, length, rank = polar(xfit, yfit, query)
                row[key] = cosine(pred, candidates)
                if key in ("live", "refit"):
                    row[key+"_length"] = length
                    row[key+"_rank"] = rank
                return pred

            pred = measure("live", x[ix], y[ix], q, target)
            for k in ("fixed", "fp"):
                measure(k, data[k+"_x"][ix], y[ix], data[k+"_q"], target)
            if atlas:
                for i in range(8):
                    k = "gaussian"+str(i)
                    measure(k, x[ix], data[k+"_x"][ix], q, gauss[k])
            else:
                row["residual"] = cosine(pred, residual)
            if alt is not None:
                row["swap"] = alt
                mismatch = measure("shuffle", x[ix], y[alt], q, target)
                if not atlas:
                    row["residual_shuffle"] = cosine(mismatch, residual)
                a, test = source.chart(ix)
                b, truth = other.chart(ix)
                row["widths"] = [a.shape[1], b.shape[1]]
                measure("refit", a, b, test, truth)
                perm = np.argsort(ix)[np.searchsorted(np.sort(ix), alt)]
                np.testing.assert_array_equal(ix[perm], alt)
                measure("refit_shuffle", a, b[perm], test, truth)
            if n == 768:
                np.testing.assert_allclose(row["refit"], row["live"], atol=1e-7)
                if atlas:
                    with np.load(BytesIO(checked(I5/"bridge/scores.npz",pins["bridge/scores.npz"]))) as old:
                        for key in ("live","fixed","fp",*(f"gaussian{i}" for i in range(8))):
                            np.testing.assert_allclose(row[key], old[key], atol=1e-9)
            if not all(np.isfinite(v).all() for v in row.values()):
                raise ValueError("Nonfinite output")
            for k,v in row.items():
                slots.setdefault(k, []).append(v)
        filename = dest/f"n{n}.npz"
        np.savez_compressed(filename, **slots)
        records.append([filename.name, digest(filename.read_bytes())])
        print(kind, n, "complete", flush=True)
    (dest/"lock.json").write_text(json.dumps(dict(commit=commit, i5=MANIFEST, data=records,
             gpu=None if atlas else digest((directory/"qwen-7.zip").read_bytes())), indent=1)+"\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("kind", choices=("atlas", "state"))
    parser.add_argument("directory", type=Path)
    parser.add_argument("dest", type=Path)
    opt = parser.parse_args()
    run(opt.kind, opt.directory, opt.dest)
