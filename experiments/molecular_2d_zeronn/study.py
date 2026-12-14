"""M2D-L2 · Structure directly into analytical language geometry."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import gzip
import json
import os
from pathlib import Path
import platform
import subprocess

import numpy as np
import scipy

from experiments.molecular_2d_scaling import cohort, sweep
from experiments.molecular_2d_alignment.align import frame, project, rotate, score
from .views import HERE, ROOT, SEEDS, MAIN, molecular, sha, unit, views

TASKS = [(f, d) for f in range(cohort.FOLDS) for d in range(cohort.DRAWS)]
LARGE = ("spec768", "u2", MAIN)


def centered_gram(z):
    """Hollow U-centering, for debiased linear CKA on one held-out fold."""
    k = z @ z.T
    n = len(z)
    np.fill_diagonal(k, 0.)
    a = k.sum(1) / (n - 2)
    k -= a[:, None] + a[None, :] - a.sum() / (n - 1)
    np.fill_diagonal(k, 0.)
    return k / np.linalg.norm(k)


def association(x, y, labels):
    """No fitted correspondences. Exact mean after exchange within label blocks."""
    a, b = centered_gram(x), centered_gram(y)
    groups = np.unique(labels, return_inverse=True)[1]
    mask = ~np.eye(len(groups), dtype=bool)
    block = (groups[:, None] * (groups.max() + 1) + groups)[mask]
    count = np.bincount(block)
    left = np.bincount(block, weights=a[mask])
    right = np.bincount(block, weights=b[mask])
    return dict(cka=float(np.sum(a * b)), same_class=float((left / np.maximum(count, 1)) @ right))


def permute(labels, seed, within=False):
    rng = np.random.default_rng(seed)
    if not within:
        return rng.permutation(len(labels))
    out = np.arange(len(labels))
    for c in np.unique(labels):
        take = np.flatnonzero(labels == c)
        out[take] = rng.permutation(take)
    return out


def indices(te, labels, groups, keys, task):
    ids = np.arange(len(te))
    if task == "mech":
        ids = ids[keys[te] >= 0]
    rows = te[ids]
    i, j = sweep.pairs(labels[rows], groups[rows])
    if task == "mech":
        keep = keys[rows[i]] != keys[rows[j]]
        i, j = i[keep], j[keep]
    return ids, (i, j)


def evaluate(task, targets, rows, train, query, source, labels, groups, keys, seed):
    keep, ij = indices(query, labels, groups, keys, task)
    test = query[keep]
    fit = np.arange(len(train))
    if task == "mech":
        fit = fit[keys[train] >= 0]
    refs = train[fit]
    r = 256 if task == "name" else 64
    chart = project(source[fit], np.vstack((rows["live"][keep], rows["fixed"][keep])))
    a, all_queries = frame(chart, r)
    b, frozen = np.vsplit(all_queries, 2)
    small_a, small_queries = frame(chart, 64)
    small_b = small_queries[:len(test)]
    perm = [permute(labels[refs], seed * 100 + i) for i in range(len(SEEDS))]
    same = [permute(labels[refs], seed * 100 + i, True) for i in range(len(SEEDS))]
    # One random row per drug, reused for every occurrence across folds and draws.
    noise = []
    for code in SEEDS:
        x = unit(np.random.default_rng(code + 500).standard_normal((len(labels), 256)))
        noise.append((x[test], *frame(project(x[refs], x[test]), r)))
    raw = {}
    for tag, t in targets.items():
        target = project(t[refs], t[test])
        if r > target[2]:
            raise ValueError("Insufficient target rank")
        c = frame(target, r)[0]
        # Measure against the same complete centered target space at all widths.
        d = target[1][:, :r] / np.linalg.norm(t[test] - t[refs].mean(0), axis=1, keepdims=True)

        def record(key, prediction):
            raw[f"{tag}/{key}"] = score(prediction, d, ij, retrieval=task == "name")

        rotation = rotate(a, c)
        record("live", b @ rotation)
        record("fixed", frozen @ rotation)
        raw[f"{tag}/live"].update(association(rows["live"][keep], t[test], labels[test]))
        if task == "name" and not tag.startswith("tokens"):
            # Smaller map, exact same evaluation candidates.
            small = rotate(small_a, frame(target, 64)[0])
            raw[f"{tag}/r64"] = score(small_b @ small, d[:, :64], ij)
        for i in range(len(SEEDS)):
            if tag in LARGE:
                record(f"shuffle{i}", b @ rotate(a, c[perm[i]]))
                record(f"within{i}", b @ rotate(a, c[same[i]]))
            if tag in LARGE or tag == f"tokens{i}":
                rnd, tx, qx = noise[i]
                record(f"noise{i}", qx @ rotate(tx, c))
                raw[f"{tag}/noise{i}"].update(association(rnd, t[test], labels[test]))
    return dict(refs=refs.tolist(), test=test.tolist(), scores=raw)


def init(meta, features, targets, out):
    global DATA
    DATA = meta, features, targets, out


def run(job):
    fold, draw = job
    meta, features, targets, out = DATA
    folds, labels, groups, keys = (np.array(meta[k]) for k in ("folds", "labels", "groups", "sets"))
    order, seed = cohort.training(fold, draw, folds, cohort.EXTRA)
    tr, te = order[:768], np.flatnonzero(folds == fold)
    kt, cross, _ = sweep.graph(*features, tr, te)
    x, q, info = sweep.capital(kt, cross, 256, seed)
    data = dict(fold=fold, draw=draw, seed=seed, capital=info)
    for task, ts in targets.items():
        data[task] = evaluate(task, ts, q, tr, te, x, labels, groups, keys, seed)
    encoded = json.dumps(data, sort_keys=True, allow_nan=False, separators=(",", ":")).encode()
    with (out / f"f{fold}d{draw}.json.gz").open("xb") as handle:
        with gzip.GzipFile(filename="", fileobj=handle, mode="wb", mtime=0) as gz:
            gz.write(encoded)
    print(f"fold={fold} draw={draw} complete", flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("out", type=Path)
    ap.add_argument("--workers", type=int, default=4)
    args = ap.parse_args()

    def git(*args):
        return subprocess.check_output(["git", *args], text=True, cwd=ROOT).strip()

    if git("status", "--porcelain") or args.out.resolve().is_relative_to(ROOT):
        raise SystemExit("Use a clean snapshot with new external output")
    for env in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
        if os.getenv(env) != "1":
            raise SystemExit(f"Set {env}=1")
    inputs = HERE / "inputs.sha256"
    for line in inputs.read_text().splitlines():
        expected, name = line.split()
        if sha(ROOT / name) != expected:
            raise ValueError(name)
    args.out.mkdir(parents=True, exist_ok=False)
    lock = args.out / "lock.json"
    sweep.write(lock, dict(study="M2D-L2", commit=git("rev-parse", "HEAD"), tier=sweep.TIER,
                           tree=git("rev-parse", "HEAD^{tree}"), inputs=sha(inputs)))
    meta, feats = molecular()
    targets, keys = views()
    meta.update(pre_run_bundle_sha256=sha(lock), python=platform.python_version(),
                numpy=np.__version__, scipy=scipy.__version__, sets=keys.tolist(), code_seeds=SEEDS)
    sweep.write(args.out / "cohort.json", meta)
    with ProcessPoolExecutor(args.workers, initializer=init, initargs=(meta, feats, targets, args.out)) as pool:
        list(pool.map(run, TASKS))


if __name__ == "__main__":
    main()
