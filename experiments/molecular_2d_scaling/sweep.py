"""Run the crossed 2D development study. No conformers, target training or remote calls."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
import json
import os
from pathlib import Path
import platform
import subprocess

import numpy as np
import scipy
from scipy.optimize import brentq
from scipy.spatial.distance import cdist
from scipy.special import i0e, i1e

from .cohort import ALL_SIZES, DIMS, DRAWS, FOLDS, HERE, ROOT, SIZES, prepare, training
from experiments.zero_nn_e7_frontier.probe_e7c_name_alignment import KNN, query_edges
from zero_nn.coherence_capital import insert_online_coherence_capital as insert
from zero_nn.coherence_capital import solve_coherence_capital_lohe
from zero_nn.procrustes import fit_rigid_procrustes

FIXED_K = brentq(lambda x: i1e(x) / i0e(x) - 2 * x / KNN, 1e-6, KNN / 2)
ARMS = ("raw", "profile", "fixed", "gain", "saturated", "live")
TIER = "PRELIMINARY / EXPLORATORY"


def graph(kernel, desc, tr, te):
    """E7c kernel. Fit descriptor scales and reference degrees on anchors alone."""
    n = len(tr)
    rows = np.r_[tr, te]
    x = (desc[rows] - desc[tr].mean(0)) / np.maximum(desc[tr].std(0), 1e-6)
    sim = kernel[np.ix_(rows, tr)] + 0.10 * np.exp(-cdist(x, x[:n], "sqeuclidean") / 30)
    np.fill_diagonal(sim[:n], 0.0)
    support = np.argpartition(-sim, KNN, axis=1)[:, :KNN]
    edges = np.zeros_like(sim)
    i = np.arange(len(sim))[:, None]
    edges[i, support] = sim[i, support]
    symmetric = np.maximum(edges[:n], edges[:n].T)
    d = 1 / np.sqrt(symmetric.sum(1))
    kt = (symmetric * d[:, None]) * d[None, :]
    cross = (edges * (1 / np.sqrt(edges.sum(1)))[:, None]) * d[None, :]
    if not np.isfinite(cross).all() or np.any(np.diag(cross)):
        raise ValueError("Invalid LOO graph")
    return (kt + kt.T) / 2, cross, sim[n:]


def predict(sim, y):
    """Unweighted 10-NN. Vote ties go to the closest tying class in prefix order."""
    nearest = np.argsort(-sim, axis=1, kind="stable")[:, :10]
    votes = y[nearest]
    counts = (votes[:, :, None] == votes[:, None, :]).sum(2)
    return votes[np.arange(len(votes)), counts.argmax(1)]


def pairs(labels, groups):
    a, b = np.triu_indices(len(labels), k=1)
    take = (labels[a] == labels[b]) & (groups[a] != groups[b])
    return a[take], b[take]


def assignments(x, y, ij):
    """Per-pair outcomes in upper triangle order. 2 matched, 1 tied, 0 swapped."""
    i, j = ij
    diff = np.sum((x[i] - x[j]) * (y[i] - y[j]), axis=1)
    if not np.isfinite(diff).all():
        raise ValueError("Nonfinite swap margin")
    return (np.sign(diff) + ord("1")).astype(np.uint8).tobytes().decode("ascii")


def readouts(z, queries, tr, te, y, ij, targets, raw=None):
    """All primary arms share the same two labeled pools. Chart size stays at 16."""
    m = SIZES[0]
    labels = y[tr[:SIZES[-1]]]
    out = {}
    for arm, q in queries.items():
        sim = q @ z.T
        if not np.isfinite(sim).all():
            raise ValueError("Nonfinite similarity")
        out[arm] = {k: predict(sim[:, :n], labels[:n]).tolist()
                    for k, n in (("fixed_labels", m), ("available", len(labels)))}
    if raw is not None:
        out["raw"] = {k: predict(raw[:, :n], labels[:n]).tolist()
                      for k, n in (("fixed_labels", m), ("available", len(labels)))}
    for key, h in targets.items():
        chart = fit_rigid_procrustes(z[:m], h[tr[:m]], d_proj=16)
        projection = chart.project_target(h[te])
        for arm, q in queries.items():
            out[arm][key] = assignments(chart.transform_source(q), projection, ij)
    return out


def capital(kt, cross, dim, seed, steps=400):
    n = len(kt)
    # Nested Gaussian coordinates, renormalized to each sphere by the solver.
    init = np.random.default_rng(seed).standard_normal((n, max(DIMS)))[:, :dim]
    _, bath = solve_coherence_capital_lohe(kt, dim=dim, p=0.5, steps=steps, seed=seed,
                                           Z_init=init)
    initial = cross[n:]
    live = query_edges(initial, bath, 8)
    motion = np.linalg.norm(live - initial) / np.linalg.norm(initial)
    if not bath.monotone_legal or not motion > 0:
        raise ValueError("Invalid Capital trajectory or stationary query")
    gain = np.linalg.norm(live, axis=1) / np.linalg.norm(initial, axis=1)
    edges = {"fixed": initial, "gain": initial * gain[:, None],
             "saturated": (initial > 0) * FIXED_K, "live": live}
    info = dict(pr=float(bath.pr), motion=float(motion), stop=bath.stop_reason,
                converged=bool(bath.converged), steps=int(bath.n_accepted_steps),
                relative_gradient=float(bath.final_rel_grad))
    # Extra context never supplies labels or pairs for fitting charts.
    z = insert(cross[:min(n, SIZES[-1])], bath)
    return z, {arm: insert(k, bath) for arm, k in edges.items()}, info


def write(path, obj):
    with path.open("x") as f:
        json.dump(obj, f, sort_keys=True, allow_nan=False, separators=(",", ":"))
        f.write("\n")


def initialize(meta, features):
    global DATA
    DATA = (meta, features)


def run(task):
    fold, draw, output = task
    meta, (kernel, desc, targets, names) = DATA
    y, groups, folds = (np.asarray(meta[k]) for k in ("labels", "groups", "folds"))
    te = np.flatnonzero(folds == fold)
    order, seed = training(fold, draw, folds, len(meta["extra_ids"]))
    ij = pairs(y[te], groups[te])
    receipt = dict(fold=fold, draw=draw, seed=seed, train=order.tolist(), test=te.tolist(),
                   pairs=np.stack([te[ij[0]], te[ij[1]]], axis=1).tolist(), sizes={})
    refs = order[:SIZES[0]]
    # Spelling baseline uses the same fixed chart anchors as every molecular chart.
    spell = readouts(names[np.ix_(refs, refs)], {"spelling": names[np.ix_(te, refs)]},
                     refs, te, y, ij, targets)["spelling"]
    receipt["spelling"] = {key: spell[key] for key in targets}
    for n in meta["sizes"]:
        tr = order[:n]
        kt, cross, raw = graph(kernel, desc, tr, te)
        profile = cross / np.linalg.norm(cross, axis=1, keepdims=True)
        base = readouts(profile[:n], {"profile": profile[n:]}, tr, te, y, ij, targets, raw)
        fits = {}
        for d in meta["dims"]:
            z, q, diagnostics = capital(kt, cross, d, seed, steps=meta.get("step_cap", 400))
            fits[d] = dict(diagnostics=diagnostics, arms=readouts(z, q, tr, te, y, ij, targets))
        receipt["sizes"][n] = dict(base=base, fits=fits)
        print(f"fold {fold} draw {draw} N={n} complete", flush=True)
    write(output / f"fold{fold}_draw{draw}.json", receipt)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--long-corners", action="store_true",
                    help="Re-run the four main grid corners with 1,600 solver steps")
    args = ap.parse_args()

    def git(*cmd):
        return subprocess.check_output(["git", *cmd], cwd=ROOT, text=True).strip()

    if git("status", "--porcelain") or args.out.resolve().is_relative_to(ROOT):
        raise SystemExit("Use a clean checkout with a fresh output directory outside it")
    for key in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "MKL_NUM_THREADS"):
        if os.environ.get(key) != "1":
            raise SystemExit(f"Set {key}=1")
    args.out.mkdir(parents=True, exist_ok=False)
    lock = dict(commit=git("rev-parse", "HEAD"), tree=git("rev-parse", "HEAD^{tree}"),
                inputs=sha256((HERE / "inputs.sha256").read_bytes()).hexdigest())
    write(args.out / "lock.json", lock)
    meta, features = prepare()
    meta.update(tier=TIER, python=platform.python_version(), numpy=np.__version__,
                scipy=scipy.__version__, fixed_k=FIXED_K, dims=DIMS, sizes=ALL_SIZES,
                pre_run_bundle_sha256=sha256((args.out / "lock.json").read_bytes()).hexdigest())
    if args.long_corners:
        meta.update(sizes=(SIZES[0], SIZES[-1]), dims=(DIMS[0], DIMS[-1]), step_cap=1600)
    write(args.out / "cohort.json", meta)
    tasks = [(f, r, args.out) for f in range(FOLDS) for r in range(DRAWS)]
    with ProcessPoolExecutor(args.workers, initializer=initialize, initargs=(meta, features)) as pool:
        list(pool.map(run, tasks))


if __name__ == "__main__":
    main()
