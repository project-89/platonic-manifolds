"""Post hoc M2D-L1 readout. Score every width against the same full target vectors.

Replay only N=M=768, D=256. Fit the original source and target charts.
A unit prediction in R axes lifted through Vt[:R] stays unit. Its cosine
with a centered full-space candidate equals its inner product with that
candidate's R coefficients divided by the candidate's full centered norm.
Compare direct, via ZeroNN and via random token codes at each fixed width.
"""
import argparse
from concurrent.futures import ProcessPoolExecutor
import gzip
import json
import os
from pathlib import Path
import subprocess

import numpy as np

from experiments.molecular_2d_scaling import cohort, sweep
from .align import BRIDGE, LLM, frame, project, rotate, score
from .language import HERE, digest, prepare_text
from .study import TASKS, WIDTHS

BASE = cohort.ROOT / "results/molecular_2d_alignment/raw"


def init(meta, features, targets, output):
    global DATA
    DATA = meta, features, targets, output


def replay(task):
    fold, draw = task
    meta, (kernel, desc), targets, output = DATA
    old = json.loads(gzip.decompress((BASE / f"f{fold}d{draw}.json.gz").read_bytes()))
    folds = np.array(meta["folds"])
    order, seed = cohort.training(fold, draw, folds, len(meta["extra_ids"]))
    tr = order[:768]
    te = np.flatnonzero(folds == fold)
    if order.tolist() != old["train"] or te.tolist() != old["test"]:
        raise ValueError("Split changed")
    kt, cross, _ = sweep.graph(kernel, desc, tr, te)
    x, q, _ = sweep.capital(kt, cross, 256, seed)
    graph = project(x, q["live"])
    held = {key: project(target[tr], target[te]) for key, target in targets.items()}
    ij = sweep.pairs(np.array(meta["labels"])[te], np.array(meta["groups"])[te])
    scores = {}
    for width in WIDTHS:
        a, b = frame(graph, width)
        paths = {}
        for text in (BRIDGE, "random"):
            c, _ = frame(held[text], width)
            paths[text] = b @ rotate(a, c), c
        for key in (*LLM, BRIDGE, "cc512"):
            t = targets[key]
            y = t[te] - t[tr].mean(0)
            full = held[key][1][:, :width] / np.linalg.norm(y, axis=1, keepdims=True)
            c, d = frame(held[key], width)
            direct = b @ rotate(a, c)
            prefix = f"live/768/256/768/{width}/"
            before = old["records"][prefix + key]
            for name, value in score(direct, d, ij).items():
                if before[name] != value:
                    raise ValueError("Original retrieval did not reproduce")
            scores[f"{width}/direct/{key}"] = score(direct, full, ij)
            if key in LLM:
                for text, (predicted, middle) in paths.items():
                    via = predicted @ rotate(middle, c)
                    scores[f"{width}/{text}/{key}"] = score(via, full, ij)
    sweep.write(output / f"f{fold}d{draw}.json",
                dict(test=te.tolist(), fold=fold, draw=draw, scores=scores))


def summarize(path):
    totals = {}
    for f, d in TASKS:
        data = json.loads((path / f"f{f}d{d}.json").read_bytes())
        for k, row in data["scores"].items():
            vals = totals.setdefault(k, np.zeros((cohort.DRAWS, 4)))
            ranks = np.array(row["ahead"])
            ties = np.array(row["tied"])
            vals[d] += [len(ranks), sum(row["cos"]), np.clip((1-ranks)/ties, 0, 1).sum(),
                        np.clip((10-ranks)/ties, 0, 1).sum()]
    result = {}
    for k, v in totals.items():
        if not np.all(v[:, 0] == 1011):
            raise ValueError("Missing test scores")
        val = v[:, 1:] / v[:, :1]
        result[k] = dict(zip(("cosine", "top1", "top10"), val.mean(0)))
        result[k]["top10_draws"] = val[:, 2].tolist()
    return dict(tier=sweep.TIER, post_hoc=True, cells=result, pre_run_bundle_sha256=digest(path/"lock.json"))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("output", type=Path)
    ap.add_argument("--summarize", action="store_true")
    args = ap.parse_args()
    out = args.output
    if args.summarize:
        print(json.dumps(summarize(out), indent=1, sort_keys=True, allow_nan=False))
        return

    def git(*cmd):
        return subprocess.check_output(["git", *cmd], cwd=cohort.ROOT, text=True).strip()

    if git("status", "--porcelain") or out.resolve().is_relative_to(cohort.ROOT):
        raise SystemExit("Use a clean checkout with fresh external output")
    for env in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
        if os.getenv(env) != "1":
            raise SystemExit(f"Set {env}=1")
    for path in (HERE / "inputs.sha256", BASE.parent / "receipts.sha256"):
        for line in path.read_text().splitlines():
            sha, name = line.split()
            if digest((cohort.ROOT if path.parent == HERE else path.parent) / name) != sha:
                raise ValueError(name)
    out.mkdir(parents=True, exist_ok=False)
    sweep.write(out / "lock.json", dict(commit=git("rev-parse", "HEAD"),
                original_lock=digest(BASE/"lock.json"), tier=sweep.TIER, post_hoc=True))
    meta, (kernel, desc, _, _) = cohort.prepare()
    views = prepare_text()[0]
    targets = {k: views[k] for k in (BRIDGE, "cc512", "random")}
    with np.load(cohort.sources()[1]) as z:
        targets.update(q10=z["H_qwen_L10"].astype(float), q14=z["H_qwen_L14"].astype(float),
                       bio=z["H_biomedbert_bare"].astype(float))
    with ProcessPoolExecutor(5, initializer=init, initargs=(meta, (kernel, desc), targets, out)) as pool:
        list(pool.map(replay, TASKS))


if __name__ == "__main__":
    main()
