"""M2D-L1. Alignment scaling on the same grouped splits as M2D-01."""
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
from .align import Alignment
from .language import HERE, digest, prepare_text, unit

WIDTHS = (16, 32, 64, 128, 256)
TASKS = [(f, d) for f in range(cohort.FOLDS) for d in range(cohort.DRAWS)]


def schedule(n, d):
    """Keep the old narrow readout, then separately open the fit and the chart."""
    for m in sorted({128, min(n, 768)}):
        top = min(d, m // 2)
        ranks = [16, top]
        if (n, d, m) == (768, 256, 768):
            ranks = WIDTHS
        yield m, ranks


def init(meta, features, target, mech_id, out):
    global DATA
    DATA = meta, features, target, mech_id, out


def run(task):
    from experiments.zero_nn_e7_frontier.build_e7_frozen_artifacts import bv4
    meta, (kernel, desc, names), targets, mech_id, out = DATA
    fold, draw = task
    y, g, folds = (np.array(meta[k]) for k in ("labels", "groups", "folds"))
    te = np.flatnonzero(folds == fold)
    order, seed = cohort.training(fold, draw, folds, len(meta["extra_ids"]))
    tr = order[:768]
    if set(g[tr]) & set(g[te]):
        raise ValueError("Structure group overlap")
    ij = sweep.pairs(y[te], g[te])
    study = Alignment(targets, tr, te, ij, mech_id, seed)
    study.text_controls(768, WIDTHS)
    study.text_controls(128, (16, 64))
    diagnostics = {}
    for n in cohort.ALL_SIZES:
        kt, cross, _ = sweep.graph(kernel, desc, order[:n], te)
        for d in (cohort.DIMS if n <= 768 else (256,)):
            z, q, info = sweep.capital(kt, cross, d, seed)
            diagnostics[f"{n}/{d}"] = info
            for m, ranks in schedule(n, d):
                extra = (n, d, m) == (768, 256, 768)
                study.measure(f"live/{n}/{d}", z, q["live"], m, ranks,
                              controls=extra, shuffled=extra)
                if m == min(n, 768):
                    study.measure(f"fixed/{n}/{d}", z, q["fixed"], m, ranks)
        if n == 768:
            # Graph profiles including a dense control and spelling. Diagonal zero.
            norm = (desc[np.r_[tr, te]] - desc[tr].mean(0)) / np.maximum(desc[tr].std(0), 1e-6)
            dense = kernel[np.ix_(np.r_[tr, te], tr)] + 0.1 * np.exp(
                -sweep.cdist(norm, norm[:n], "sqeuclidean") / 30)
            np.fill_diagonal(dense[:n], 0.)
            for tag, rows in (("dense", dense), ("sparse", unit(cross)),
                              ("spelling", names[np.ix_(np.r_[tr, te], tr)])):
                study.measure(f"{tag}/768/768", rows[:n], rows[n:], n, WIDTHS)
            for d in (128, 256):
                # Fixed iteration counts prevent any cross-query early stopping.
                lohe, stats = bv4.inductive_lohe_ncm_sym_loo(kt, cross, D=d,
                                                              gamma_nem=10., seed=42, tol=0.)
                diagnostics[f"lohe/{d}"] = stats
                nys = bv4.inductive_nystrom_sym_loo(kt, cross, D=d, diffusion_t=.5)
                for key, z in (("lohe", lohe), ("nystrom", nys)):
                    z = z.astype(float)
                    study.measure(f"{key}/768/{d}", z[:n], z[n:], n, [16, d])
        print(f"fold={fold} draw={draw} N={n} done", flush=True)
    item = dict(seed=seed, fold=fold, draw=draw, train=order.tolist(), test=te.tolist(),
                diagnostics=diagnostics, records=study.records)
    payload = json.dumps(item, allow_nan=False, sort_keys=True, separators=(",", ":")).encode()
    with (out / f"f{fold}d{draw}.json.gz").open("xb") as f:
        with gzip.GzipFile(filename="", mode="wb", fileobj=f, mtime=0, compresslevel=5) as gz:
            gz.write(payload)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=5)
    args = parser.parse_args()

    def git(*args):
        return subprocess.check_output(["git", *args], text=True, cwd=cohort.ROOT).strip()

    if git("status", "--porcelain") or args.out.resolve().is_relative_to(cohort.ROOT):
        raise SystemExit("Use a clean checkout with fresh output outside it")
    for env in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS",
                "VECLIB_MAXIMUM_THREADS"):
        if os.getenv(env) != "1":
            raise SystemExit(f"Set {env}=1")
    inputs = HERE / "inputs.sha256"
    for line in inputs.read_text().splitlines():
        expected, path = line.split()
        if digest(cohort.ROOT / path) != expected:
            raise ValueError(path)
    args.out.mkdir(parents=True, exist_ok=False)
    lock = dict(commit=git("rev-parse", "HEAD"), tree=git("rev-parse", "HEAD^{tree}"),
                inputs=digest(inputs), tier=sweep.TIER, study="M2D-L1")
    sweep.write(args.out / "lock.json", lock)
    meta, (kernel, desc, _, names) = cohort.prepare()
    target, mech_id, missing = prepare_text()
    with np.load(cohort.sources()[1], allow_pickle=False) as archive:
        for tag, field in (("q10", "H_qwen_L10"), ("q14", "H_qwen_L14"),
                           ("bio", "H_biomedbert_bare"), ("scrambled", "H_biomedbert_scrambled")):
            target[tag] = archive[field].astype(float)
    if any(len(x) != len(meta["labels"]) or not np.isfinite(x).all() for x in target.values()):
        raise ValueError("Bad target array")
    meta.update(pre_run_bundle_sha256=digest(args.out / "lock.json"),
                python=platform.python_version(), numpy=np.__version__, scipy=scipy.__version__,
                mech_id=mech_id.tolist(), atlas_missing=missing)
    sweep.write(args.out / "cohort.json", meta)
    args_init = (meta, (kernel, desc, names), target, mech_id, args.out)
    with ProcessPoolExecutor(args.workers, initializer=init, initargs=args_init) as pool:
        list(pool.map(run, TASKS))


if __name__ == "__main__":
    main()
