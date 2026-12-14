"""M2D-02. Compare 2D representations at fixed size and follow each readout."""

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

from experiments.molecular_2d_scaling import sweep as baseline
from .representations import (BASE, D, METHODS, N, POOLS, ROOT, blocks, features,
                              kernel, source)

STAGES = ("direct", "dense", "sparse", "degree", "pull", "fixed", "live")
CONTROLS = ("gain", "supercritical", "shuffled", "quiet")


def normalize(x):
    lengths = np.linalg.norm(x, axis=1, keepdims=True)
    return x / np.where(lengths > 0, lengths, 1.)


def shuffle_ratios(initial, live, seed):
    """Permute multipliers within a query, retaining its support and final norm."""
    rng = np.random.default_rng(seed)
    shuffled = initial.copy()
    for a, b in zip(shuffled, live):
        keep = a > 0
        a[keep] *= rng.permutation(b[keep] / a[keep])
        a *= np.linalg.norm(b) / np.linalg.norm(a)
    return shuffled


def coordinates(kt, cross, seed):
    n = kt.shape[0]
    init = np.random.default_rng(seed).standard_normal((n, max(source.DIMS)))[:, :D]
    _, bath = baseline.solve_coherence_capital_lohe(
        kt, dim=D, p=.5, steps=400, seed=seed, Z_init=init)
    anchors = bath.Z_anchors.copy()
    q = cross[n:]
    live = baseline.query_edges(q, bath, 8)
    motion = np.linalg.norm(live - q) / np.linalg.norm(q)
    if not bath.monotone_legal or not motion > 0:
        raise ValueError("Illegal anchor trajectory or stationary update")
    mult = np.linalg.norm(live, axis=1) / np.linalg.norm(q, axis=1)
    insert = baseline.insert
    z = insert(cross[:n], bath)
    x = {
        "fixed": insert(q, bath),
        "live": insert(live, bath),
        "gain": insert(q * mult[:, None], bath),
        "supercritical": insert((q > 0) * baseline.FIXED_K, bath),
        "shuffled": insert(shuffle_ratios(q, live, seed), bath),
        "quiet": insert(q, bath, query_steps=9 * 40),
    }
    pull = insert(cross, bath, query_steps=0)
    if not np.array_equal(anchors, bath.Z_anchors):
        raise ValueError("Query changed the training bath")
    diag = dict(pr=float(bath.pr), converged=bool(bath.converged),
                stop=bath.stop_reason, gradient=float(bath.final_rel_grad),
                motion=float(motion), initial_pull_norm=np.linalg.norm(q @ anchors, axis=1).tolist())
    return z, x, pull, diag


def record(sim, labels, raw_top):
    """All query rows remain in the denominator, including any exact cutoff ties."""
    if not np.isfinite(sim).all():
        raise ValueError("Nonfinite similarity")
    nearest = np.argsort(-sim, axis=1, kind="stable")[:, :11]
    top = nearest[:, :10]
    last = np.take_along_axis(sim, nearest[:, 9:11], axis=1)
    return dict(pred=baseline.predict(sim, labels).tolist(),
                tied=(last[:, 0] == last[:, 1]).tolist(),
                zero_cut=(last[:, 0] == 0).tolist(),
                retained=(top[:, :, None] == raw_top[:, None, :]).sum((1, 2)).tolist())


def compare(sim, train_labels, seed):
    n = len(train_labels)
    kt, sparse, cross = blocks(sim)
    z, vectors, pull, diag = coordinates(kt, cross, seed)
    scores = {"direct": sim[n:]}
    for name, arr in (("dense", sim), ("sparse", sparse), ("degree", cross)):
        a = normalize(arr)
        scores[name] = a[n:] @ a[:n].T
    scores["pull"] = pull[n:] @ pull[:n].T
    for name, q in vectors.items():
        scores[name] = q @ z.T
    out = {}
    for m in POOLS:
        direct = scores["direct"][:, :m]
        raw_top = np.argsort(-direct, axis=1, kind="stable")[:, :10]
        out[str(m)] = {key: record(score[:, :m], train_labels[:m], raw_top)
                       for key, score in scores.items()}
        out[str(m)]["positive_edges"] = (sparse[n:, :m] > 0).sum(1).tolist()
    diag["row_max"] = sim[n:].max(1).tolist()
    diag["sparse_mass"] = sparse[n:].sum(1).tolist()
    diag["degree_norm"] = np.linalg.norm(cross[n:], axis=1).tolist()
    return dict(readouts=out, diagnostics=diag)


def split(meta, fold, draw):
    folds = np.array(meta["folds"])
    groups = np.array(meta["groups"])
    tr, seed = source.training(fold, draw, folds, len(meta["extra_ids"]))
    tr = tr[:N]
    te = np.flatnonzero(folds == fold)
    parent = json.loads((BASE / f"raw/fold{fold}_draw{draw}.json").read_bytes())
    if (parent["train"][:N] != tr.tolist() or parent["test"] != te.tolist()
            or seed != parent["seed"] or np.intersect1d(groups[tr], groups[te]).size):
        raise ValueError("M2D-01 split mismatch")
    return tr, te, seed


def initialize(meta, inputs):
    global DATA
    DATA = meta, inputs


def run(task):
    fold, draw, out = task
    meta, inputs = DATA
    tr, te, seed = split(meta, fold, draw)
    y = np.asarray(meta["labels"])[tr]
    data = dict(fold=fold, draw=draw, seed=seed, train=tr.tolist(), test=te.tolist(), methods={})
    for name in METHODS:
        data["methods"][name] = compare(kernel(inputs, name, tr, te), y, seed)
        print(f"fold {fold} draw {draw} {name} complete", flush=True)
    baseline.write(out / f"fold{fold}_draw{draw}.json", data)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--workers", type=int, default=4)
    args = ap.parse_args()

    def git(*cmd):
        return subprocess.check_output(["git", *cmd], cwd=ROOT, text=True).strip()

    if git("status", "--porcelain") or args.out.resolve().is_relative_to(ROOT):
        raise SystemExit("A clean tree and fresh external destination are required")
    for key in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "MKL_NUM_THREADS"):
        if os.environ.get(key) != "1":
            raise SystemExit(f"Set {key}=1")
    args.out.mkdir(parents=True, exist_ok=False)
    lock = dict(commit=git("rev-parse", "HEAD"), tree=git("rev-parse", "HEAD^{tree}"),
                parent=sha256((BASE / "receipts.sha256").read_bytes()).hexdigest(),
                inputs=sha256((source.HERE / "inputs.sha256").read_bytes()).hexdigest(),
                methods=METHODS, steps=400, n=N, d=D, pools=POOLS)
    baseline.write(args.out / "lock.json", lock)
    meta, inputs, diag = features()
    diag.update(tier=baseline.TIER, python=platform.python_version(), numpy=np.__version__,
                scipy=scipy.__version__,
                pre_run_bundle_sha256=sha256((args.out / "lock.json").read_bytes()).hexdigest())
    baseline.write(args.out / "environment.json", diag)
    tasks = [(f, r, args.out) for f in range(source.FOLDS) for r in range(source.DRAWS)]
    with ProcessPoolExecutor(args.workers, initializer=initialize, initargs=(meta, inputs)) as pool:
        list(pool.map(run, tasks))


if __name__ == "__main__":
    main()
