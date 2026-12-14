"""Post hoc decomposition of the unrotated M2D-L2 similarities."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import gzip
import json
from pathlib import Path
import subprocess

import numpy as np

from .study import TASKS, centered_gram
from .views import ROOT, SLICES, TEXT, MAIN, SEEDS, molecular, pooled, views, sha
from experiments.molecular_2d_scaling import cohort, sweep

RAW = ROOT / "results/molecular_2d_zeronn/raw"
CODES = [MAIN] + [f"tokens{i}" for i in range(len(SEEDS))]


def exact_tokens():
    with np.load(TEXT) as d, np.load(SLICES) as h:
        ids = d["ids"]
        rows = dict(name=[[r] for r in json.loads(str(d["names"]))],
                    mech=json.loads(str(d["phrases"])))
        basis = np.eye(len(ids))
        return {k: pooled([[np.searchsorted(ids, p) for p in row] for row in rs],
                          basis, h["p1"]) for k, rs in rows.items()}


def blocks(x, labels):
    c = np.unique(labels, return_inverse=True)[1]
    i, j = np.where(~np.eye(len(c), dtype=bool))
    ij = c[i] * (c.max() + 1) + c[j]
    y = np.zeros_like(x)
    y[i, j] = (np.bincount(ij, weights=x[i, j]) / np.maximum(1, np.bincount(ij)))[ij]
    return y


def decompose(x, y, lex, labels):
    """Each term has the original CKA units. No renormalization of residuals."""
    cx, cy = blocks(x, labels), blocks(y, labels)
    a, b = x - cx, y - cy
    l = lex - blocks(lex, labels)
    l = l / np.linalg.norm(l)
    alpha, beta = np.vdot(a, l), np.vdot(b, l)
    return dict(cka=float(np.vdot(x, y)), same_class=float(np.vdot(cx, cy)),
                shared=float(alpha * beta), residual=float(np.vdot(a-alpha*l, b-beta*l)))


def init(meta, features, texts, exact):
    global DATA
    DATA = meta, features, texts, exact


def worker(job):
    f, d = job
    meta, features, texts, exact = DATA
    folds, y = np.asarray(meta["folds"]), np.asarray(meta["labels"])
    order, seed = cohort.training(f, d, folds, cohort.EXTRA)
    tr = order[:768]
    te = np.flatnonzero(folds == f)
    kt, cross, _ = sweep.graph(*features, tr, te)
    q = sweep.capital(kt, cross, 256, seed)[1]["live"]
    r = json.loads(gzip.decompress((RAW / f"f{f}d{d}.json.gz").read_bytes()))
    results = {}
    for task, ts in texts.items():
        rows = np.array(r[task]["test"])
        x = centered_gram(q[np.searchsorted(te, rows)])
        lex = centered_gram(exact[task][rows])
        for code in CODES:
            ref = r[task]["scores"][code + "/live"]
            s = decompose(x, centered_gram(ts[code][rows]), lex, y[rows])
            total = s["same_class"] + s["shared"] + s["residual"]
            np.testing.assert_allclose([s["cka"], s["same_class"], total],
                                       [ref["cka"], ref["same_class"], ref["cka"]],
                                       atol=2e-12, rtol=0.)
            results[task + "/" + code] = s
    return dict(fold=f, draw=d, rows=results)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path)
    p.add_argument("--workers", type=int, default=4)
    args = p.parse_args()

    def git(*cmd):
        return subprocess.check_output(["git", *cmd], text=True, cwd=ROOT).strip()

    if git("status", "--porcelain") or args.out.resolve().is_relative_to(ROOT):
        raise SystemExit("Use a clean snapshot with output outside the checkout")
    meta, features = molecular()
    texts, _ = views()
    keep = {t: {k: v[k] for k in CODES} for t, v in texts.items()}
    with ProcessPoolExecutor(args.workers, initializer=init,
                             initargs=(meta, features, keep, exact_tokens())) as pool:
        trials = list(pool.map(worker, TASKS))
    means = {}
    for task in texts:
        for name, codes in [(MAIN, [MAIN]), ("tokens", CODES[1:])]:
            rows = [t["rows"][task + "/" + code] for t in trials for code in codes]
            means[task + "/" + name] = {k: float(np.mean([v[k] for v in rows])) for k in rows[0]}
    sweep.write(args.out, dict(tier=sweep.TIER, post_hoc=True, commit=git("rev-parse", "HEAD"),
                               pre_run_bundle_sha256=sha(RAW/"lock.json"), means=means, trials=trials))


if __name__ == "__main__":
    main()
