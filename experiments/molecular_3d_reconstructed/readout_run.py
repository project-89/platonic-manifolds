"""M3D-04, CPU only. Record once, re-score archived rows or replay the original arm order reversed."""

import argparse
import gzip
from hashlib import sha256
import json
import os
import platform
import resource
import subprocess
import time

import numpy as np
import scipy

from .adapter import HERE, RESULTS, ROOT, digest, require
from .native_run import TIER, check, encode
from .native_summary import summarize
from .readout import predict
from .readout_matrices import replay_matrices
from .readout_summary import reconstruct

PLAN = "5304247318e201ceb38c435ba00a23440a6efcc5"
SOURCES = ("READOUT_PROTOCOL.md", "readout_inputs.sha256", "lean/Readout.lean",
           "readout.py", "readout_matrices.py", "readout_summary.py", "readout_run.py",
           "test_readout.py")
PARENT = RESULTS / "native01"
AUDIT = RESULTS / "native01_readout/audit.json"


def lock():
    def git(*args):
        return subprocess.check_output(["git", *args], cwd=ROOT, text=True).strip()

    for var in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "MKL_NUM_THREADS"):
        require(os.environ.get(var) == "1", f"Set {var}=1")
    names = [str((HERE / s).relative_to(ROOT)) for s in SOURCES]
    inputs = {}
    for line in (HERE / "readout_inputs.sha256").read_text().splitlines():
        expected, path = line.split()
        require(digest(ROOT / path) == expected, f"Input drift {path}")
        inputs[path] = expected
    git("ls-files", "--error-unmatch", "--", *names, *inputs)
    require(not git("status", "--porcelain", "--", *names, *inputs), "Uncommitted study changes")
    git("diff", "--exit-code", PLAN, "HEAD", "--", *names[:3], *inputs)
    rev = git("log", "-1", "--format=%H", "--", *names)
    git("diff", "--exit-code", rev, "--", *names, *inputs)
    return dict(tier=TIER, plan=PLAN, commit=rev, tree=git("rev-parse", rev + "^{tree}"),
                sources={p: digest(ROOT / p) for p in names}, inputs=inputs,
                replay_seeds=json.loads((PARENT / "lock.json").read_bytes())["seeds"],
                python=platform.python_version(), numpy=np.__version__, scipy=scipy.__version__,
                machine=platform.machine(), system=platform.system())


def previous():
    check(PARENT)
    old = json.loads((PARENT / "raw.json").read_bytes())
    require(encode(summarize(old)["methods"]) ==
            encode(json.loads((PARENT / "summary.json").read_bytes())["methods"]),
            "Archived hard scores changed")
    return old


def read_summary(folder):
    raw = json.loads(gzip.decompress((folder / "raw.json.gz").read_bytes()))
    require(raw["pre_run_bundle_sha256"] == digest(folder / "lock.json")
            and raw["parent_sha256"] == digest(PARENT / "raw.json")
            and raw["mask_sha256"] == digest(AUDIT), "Mismatched bundle")
    return reconstruct(previous(), raw, json.loads(AUDIT.read_bytes()))


def run(folder, record):
    start = time.perf_counter()
    sealed = lock()
    old = previous()
    files = {}
    if record:
        folder.mkdir(exist_ok=False)
    else:
        check(folder)

    def emit(name, obj):
        data = encode(obj)
        if name.endswith(".gz"):
            data = gzip.compress(data, compresslevel=6, mtime=0)
        if record:
            with (folder / name).open("xb") as f:
                f.write(data)
        else:
            require(data == (folder / name).read_bytes(), f"Replay mismatch {name}")
        files[name] = sha256(data).hexdigest()

    emit("lock.json", sealed)
    header = dict(tier=TIER, pre_run_bundle_sha256=files["lock.json"])
    print("Locked", files["lock.json"], flush=True)
    folds = []
    for fold, matrices, train in replay_matrices(old, reverse=not record):
        folds.append(predict(fold, matrices, train))
        print(fold["family"], "hard votes reproduced", flush=True)
    emit("raw.json.gz", dict(**header, parent_sha256=digest(PARENT / "raw.json"),
                             mask_sha256=digest(AUDIT), folds=folds))
    summary = read_summary(folder)
    require(sealed == lock(), "Study inputs changed during run")
    emit("summary.json", summary)
    if record:
        rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        emit("resources.json", dict(**header, wall_seconds=time.perf_counter() - start,
                                    peak_rss_bytes=rss if platform.system() == "Darwin" else rss * 1024,
                                    workers=1, blas_threads=1, accelerator=False,
                                    fits_replayed=sum(len(f["diagnostics"]) for f in old["folds"]),
                                    predictions=sum(len(d["beta"]) for f in folds
                                                    for d in f["diagnostics"].values()),
                                    abstentions=0))
        with (folder / "receipts.sha256").open("x") as f:
            for name, checksum in files.items():
                f.write(f"{checksum}  {name}\n")
    check(folder)
    print("recorded" if record else "verified", summary["gate"]["readout"],
          summary["gate"]["transfer"], files["summary.json"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    for action in ("record", "verify", "summarize"):
        mode.add_argument("--" + action, metavar="NAME")
    args = parser.parse_args()
    name = args.record or args.verify or args.summarize
    require(name.isidentifier(), "Use a simple run directory name")
    if args.summarize:
        check(RESULTS / name)
        summary = read_summary(RESULTS / name)
        require(encode(summary) == (RESULTS / name / "summary.json").read_bytes(), "Summary mismatch")
        print("summary verified", sha256(encode(summary)).hexdigest())
    else:
        run(RESULTS / name, record=args.record is not None)
