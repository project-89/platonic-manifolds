"""M3D-10. Record or replay the common-grid stability comparison."""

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
from .insertion_trace import SEED
from .grid_atlas import CELLS, CROSS, EXTRA, NREF, WIDTH, P, Q, BUDGET, measure
from .grid_states import GRIDS, HORIZON, WINDOW
from .grid_summary import PAIRS, summarize
from .settling_run import load_parent

PLAN = "c4f4849f3e4d3cf306b7c8c5ce7613d924eeacb3"
FILES = ("GRID_PROTOCOL.md", "grid_inputs.sha256", "grid_states.py", "grid_drive.py",
         "grid_atlas.py", "grid_summary.py", "grid_run.py", "test_grid.py", "GRID_REVIEW_R1.md")
FOLDER = RESULTS / "grid01"


def lock():
    def git(*args):
        return subprocess.check_output(["git", *args], cwd=ROOT, text=True).strip()

    for key in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "MKL_NUM_THREADS"):
        require(os.environ.get(key) == "1", f"Set {key}=1")
    inputs = {}
    for line in (HERE / "grid_inputs.sha256").read_text().splitlines():
        expected, path = line.split()
        require(digest(ROOT / path) == expected, f"Input drift {path}")
        inputs[path] = expected
    names = [str((HERE / name).relative_to(ROOT)) for name in FILES]
    git("ls-files", "--error-unmatch", "--", *names, *inputs)
    require(not git("status", "--porcelain", "--", *names, *inputs), "Uncommitted study changes")
    git("diff", "--exit-code", PLAN, "HEAD", "--", *names[:2], *inputs)
    rev = git("log", "-1", "--format=%H", "--", *names)
    git("diff", "--exit-code", rev, "--", *names, *inputs)
    return dict(tier=TIER, plan=PLAN, commit=rev, tree=git("rev-parse", rev + "^{tree}"),
                inputs=inputs, sources={p: digest(ROOT / p) for p in names}, grids=GRIDS,
                horizon=HORIZON, window=WINDOW, width=WIDTH, p=P, q=Q, budget=BUDGET,
                seeds=[SEED, SEED+1], cells=CELLS, alternate=EXTRA, crossed=CROSS, comparisons=PAIRS,
                python=platform.python_version(), numpy=np.__version__, scipy=scipy.__version__,
                system=platform.system(), machine=platform.machine())


def reconstruct():
    bundle = digest(FOLDER / "lock.json")
    raw = json.loads(gzip.decompress((FOLDER / "raw.json.gz").read_bytes()))
    require(raw["pre_run_bundle_sha256"] == bundle, "Run lock drift")
    return dict(tier=TIER, pre_run_bundle_sha256=bundle, **summarize(raw))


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
    row = measure(parent, bundle, reverse=not record)
    emit("raw.json.gz", row)
    n = len(row["ids"]) - NREF
    costs = dict(reference_solves=len(row["fits"]), reference_rows=NREF, query_rows=n,
                 directed_rows=len(row["ids"]), query_insertions=n * (len(row["fits"])+len(CROSS)),
                 votes_per_endpoint=3*n*(len(row["fits"])+len(CROSS)))
    del row
    summary = reconstruct()
    require(sealed == lock(), "Study inputs changed during run")
    emit("summary.json", summary)
    if record:
        rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        emit("resources.json", dict(tier=TIER, pre_run_bundle_sha256=bundle, counts=costs,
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
        require(encode(lock()) == (FOLDER / "lock.json").read_bytes(), "Lock mismatch")
        check(FOLDER)
        data = encode(reconstruct())
        require(data == (FOLDER / "summary.json").read_bytes(), "Summary mismatch")
        print("summary verified", sha256(data).hexdigest())
    else:
        run(action == "record")
