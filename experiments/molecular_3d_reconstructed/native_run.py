"""Run one CPU-only M3D-03 pilot, recompute its summary, or replay with reversed arm order."""

import argparse
from hashlib import sha256
import json
import os
import platform
import resource
import subprocess
import time

import numpy as np
import scipy

from .adapter import HERE, INPUTS, ROOT, RESULTS, digest, require
from .native_atlas import FAMILIES, SEED, holdout, states
from .native_paths import load_paths
from .native_summary import summarize

PLAN = "8810ecc34df98fe0fa52bf88beae5ce6eadc5a20"
AMENDMENT = "21b02c616869617c8555bb11df9b293e3735d3f1"
FILES = ("NATIVE_PROTOCOL.md", "NATIVE_ATLAS.md", "lean/NativeAtlas.lean", "check_native_lean.sh",
         "native_inputs.sha256", "NATIVE_AMENDMENT.md", "lean/TraceSwap.lean",
         "NATIVE_REVIEW_R1.md", "native_atlas.py", "native_paths.py", "native_summary.py",
         "native_run.py", "test_native.py")
TIER = "PRELIMINARY / EXPLORATORY"
ARCHIVE = INPUTS / "exp_lp096_results.json"


def encode(obj):
    return (json.dumps(obj, allow_nan=False, sort_keys=True, separators=(",", ":")) + "\n").encode()


def lock():
    def git(*args):
        return subprocess.check_output(["git", *args], cwd=ROOT, text=True).strip()

    for key in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "MKL_NUM_THREADS"):
        require(os.environ.get(key) == "1", f"Set {key}=1")
    names = [str((HERE / s).relative_to(ROOT)) for s in FILES]
    inputs = {}
    for line in (HERE / "native_inputs.sha256").read_text().splitlines():
        expected, path = line.split()
        require(digest(ROOT / path) == expected, f"Input drift {path}")
        inputs[path] = expected
    require((INPUTS / (ARCHIVE.name + ".sha256")).read_text().split() ==
            [digest(ARCHIVE), ARCHIVE.name], "LP096 sidecar drift")
    git("ls-files", "--error-unmatch", "--", *names, *inputs)
    require(not git("status", "--porcelain", "--", *names, *inputs), "Uncommitted study changes")
    git("diff", "--exit-code", PLAN, "HEAD", "--", *names[:5], *inputs)
    git("diff", "--exit-code", AMENDMENT, "HEAD", "--", *names[5:8])
    rev = git("log", "-1", "--format=%H", "--", *names)
    git("diff", "--exit-code", rev, "--", *names, *inputs)
    return dict(tier=TIER, plan=PLAN, amendment=AMENDMENT, commit=rev, tree=git("rev-parse", rev + "^{tree}"),
                sources={key: digest(ROOT / key) for key in names}, inputs=inputs,
                seeds=[SEED + i for i in range(len(FAMILIES))], shuffle_seed=SEED,
                python=platform.python_version(), numpy=np.__version__, scipy=scipy.__version__,
                machine=platform.machine(), system=platform.system())


def check(folder):
    for line in (folder / "receipts.sha256").read_text().splitlines():
        expected, name = line.split()
        require(digest(folder / name) == expected, f"Receipt drift {name}")


def reconstruct(folder):
    raw = json.loads((folder / "raw.json").read_bytes())
    bundle = digest(folder / "lock.json")
    require(raw["pre_run_bundle_sha256"] == bundle, "Mixed bundles")
    summary = summarize(raw)
    summary["pre_run_bundle_sha256"] = bundle
    primary = [fold["diagnostics"]["live"] for fold in raw["folds"]]
    motion = np.concatenate([d["motion"] for d in primary])
    summary["diagnostics"] = dict(
        converged=sum(d["converged"] for d in primary), stops=[d["stop"] for d in primary],
        steps=[d["steps"] for d in primary], gradients=[d["gradient"] for d in primary],
        pr=[d["pr"] for d in primary], motion_range=[float(motion.min()), float(motion.max())],
        forward_error=max(p["parity"]["forward_max_abs"] for p in raw["paths"]),
        area_error=max(max(p["parity"]["hysteresis_abs_error"].values()) for p in raw["paths"]))
    return summary


def run(folder, record):
    start = time.perf_counter()
    sealed = lock()
    files = {}
    if record:
        folder.mkdir(exist_ok=False)
    else:
        check(folder)

    def emit(name, obj):
        data = encode(obj)
        if record:
            with (folder / name).open("xb") as f:
                f.write(data)
        else:
            require(data == (folder / name).read_bytes(), f"Replay mismatch {name}")
        files[name] = sha256(data).hexdigest()

    emit("lock.json", sealed)
    header = dict(tier=TIER, pre_run_bundle_sha256=files["lock.json"])
    paths = load_paths(ARCHIVE)
    print("LP096 trace parity OK", files["lock.json"], flush=True)
    features = {p["id"]: states(p) for p in paths}
    folds = []
    for family in FAMILIES:
        folds.append(holdout(paths, features, family, reverse=not record))
        print("Held out", family, flush=True)
    shuffled = {rid: x["shuffle"][:, :, :, -1].tolist() for rid, x in features.items()}
    emit("raw.json", dict(**header, paths=paths, shuffle=shuffled, folds=folds))
    summary = reconstruct(folder)
    require(sealed == lock(), "Run files changed")
    emit("summary.json", summary)
    if record:
        rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        emit("resources.json", dict(**header, wall_seconds=time.perf_counter() - start,
                                    peak_rss_bytes=rss if platform.system() == "Darwin" else rss * 1024,
                                    workers=1, blas_threads=1, accelerator=False,
                                    fits=sum(len(f["diagnostics"]) for f in folds),
                                    rows_per_readout=summary["counts"]["rows"], abstentions=0))
        with (folder / "receipts.sha256").open("x") as f:
            for name, checksum in files.items():
                f.write(f"{checksum}  {name}\n")
    check(folder)
    print("recorded" if record else "verified", summary["verdict"], files["summary.json"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    for action in ("record", "verify", "summarize"):
        mode.add_argument("--" + action, metavar="NAME")
    args = parser.parse_args()
    name = args.record or args.verify or args.summarize
    require(name.isidentifier(), "Provide a simple local run name")
    if args.summarize:
        check(RESULTS / name)
        summary = reconstruct(RESULTS / name)
        require(encode(summary) == (RESULTS / name / "summary.json").read_bytes(), "Summary mismatch")
        print("summary verified", summary["verdict"], sha256(encode(summary)).hexdigest())
    else:
        run(RESULTS / name, record=args.record is not None)
