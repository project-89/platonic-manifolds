"""M3D-06. Preserve each checkpoint immediately and recompute from raw rows."""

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

from .adapter import HERE, ROOT, RESULTS, digest, require
from .native_run import TIER, check, encode
from .settling_atlas import checkpoint
from .settling_summary import BUDGETS, summarize
from .transition_run import FOLDER as PARENT
from .transition_summary import summarize as score

PLAN = "247d86040989ecb8c860a7665d9619928da60d0a"
FILES = ("SETTLING_PROTOCOL.md", "lean/Settling.lean", "settling_inputs.sha256",
         "settling_atlas.py", "settling_summary.py", "settling_run.py", "test_settling.py")
FOLDER = RESULTS / "settling01"


def lock():
    def git(*args):
        return subprocess.check_output(["git", *args], cwd=ROOT, text=True).strip()

    for key in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "MKL_NUM_THREADS"):
        require(os.environ.get(key) == "1", f"Set {key}=1")
    inputs = {}
    for line in (HERE / "settling_inputs.sha256").read_text().splitlines():
        expected, path = line.split()
        require(digest(ROOT / path) == expected, f"Input drift {path}")
        inputs[path] = expected
    names = [str((HERE / name).relative_to(ROOT)) for name in FILES]
    git("ls-files", "--error-unmatch", "--", *names, *inputs)
    require(not git("status", "--porcelain", "--", *names, *inputs), "Uncommitted study changes")
    git("diff", "--exit-code", PLAN, "HEAD", "--", *names[:3], *inputs)
    rev = git("log", "-1", "--format=%H", "--", *names)
    git("diff", "--exit-code", rev, "--", *names, *inputs)
    return dict(tier=TIER, plan=PLAN, commit=rev, tree=git("rev-parse", rev + "^{tree}"),
                inputs=inputs, sources={p: digest(ROOT / p) for p in names}, budgets=BUDGETS,
                seeds=json.loads((PARENT / "lock.json").read_bytes())["seeds"],
                python=platform.python_version(), numpy=np.__version__, scipy=scipy.__version__,
                system=platform.system(), machine=platform.machine())


def load_parent():
    check(PARENT)
    old = json.loads(gzip.decompress((PARENT / "raw.json.gz").read_bytes()))
    expected = json.loads((PARENT / "summary.json").read_bytes())
    expected.pop("previous_energy_max_abs")
    require(old["pre_run_bundle_sha256"] == digest(PARENT / "lock.json")
            and encode(score(old)) == encode(expected), "M3D-05 score mismatch")
    return old


def reconstruct():
    parent = load_parent()
    records = [json.loads(gzip.decompress((FOLDER / f"step_{n}.json.gz").read_bytes()))
               for n in BUDGETS]
    bundle = digest(FOLDER / "lock.json")
    require(all(row["pre_run_bundle_sha256"] == bundle for row in records), "Different run locks")
    return summarize(parent, records)


def run(record):
    start = time.perf_counter()
    sealed = lock()
    parent = load_parent()
    if record:
        FOLDER.mkdir(exist_ok=False)
    else:
        check(FOLDER)
    files = {}

    def emit(name, obj):
        data = encode(obj)
        if name.endswith(".gz"):
            data = gzip.compress(data, compresslevel=6, mtime=0)
        if record:
            with (FOLDER / name).open("xb") as stream:
                stream.write(data)
        else:
            require(data == (FOLDER / name).read_bytes(), f"Replay mismatch {name}")
        files[name] = sha256(data).hexdigest()

    emit("lock.json", sealed)
    bundle = files["lock.json"]
    print("Locked", bundle, flush=True)
    previous, costs = None, {}
    for budget in BUDGETS:
        t0 = time.perf_counter()
        row = checkpoint(parent, previous, budget, bundle, reverse=not record)
        emit(f"step_{budget}.json.gz", row)
        solves = [d for fold in row["folds"] for d in fold["diagnostics"].values()]
        costs[str(budget)] = dict(fits=len(solves), accepted=sum(d["steps"] for d in solves),
                                  queries=sum(len(d["motion"]) for d in solves),
                                  predictions_per_target=sum(len(v["capped"]) for f in row["folds"]
                                                             for v in f["votes"].values()),
                                  wall_seconds=time.perf_counter() - t0)
        print("Checked", budget, "steps,", sum(d["converged"] for d in solves),
              "solver flags of", len(solves), flush=True)
        previous = row
    summary = reconstruct()
    require(sealed == lock(), "Study inputs changed during run")
    emit("summary.json", summary)
    if record:
        rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        emit("resources.json", dict(tier=TIER, pre_run_bundle_sha256=bundle, budgets=costs,
                                    wall_seconds=time.perf_counter() - start,
                                    peak_rss_bytes=rss if platform.system() == "Darwin" else rss * 1024,
                                    workers=1, blas_threads=1, accelerator=False, abstentions=0))
        with (FOLDER / "receipts.sha256").open("x") as stream:
            for name, checksum in files.items():
                stream.write(f"{checksum}  {name}\n")
    check(FOLDER)
    print("recorded" if record else "verified", files["summary.json"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("record", "verify", "summarize"))
    action = parser.parse_args().action
    if action == "summarize":
        check(FOLDER)
        data = encode(reconstruct())
        require(data == (FOLDER / "summary.json").read_bytes(), "Summary mismatch")
        print("summary verified", sha256(data).hexdigest())
    else:
        run(action == "record")
