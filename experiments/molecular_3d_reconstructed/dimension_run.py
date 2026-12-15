"""M3D-07. Record or replay the paired spectral comparisons on sealed paths."""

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
from .dimension_atlas import BUDGET, measure
from .dimension_summary import CELLS, summarize
from .settling_run import FOLDER as BASE, load_parent

PLAN = "f5b1338a78bbef60174aed72ce76a2f0936dc783"
FILES = ("DIMENSION_PROTOCOL.md", "lean/Dimension.lean", "dimension_inputs.sha256",
         "dimension_atlas.py", "dimension_spectra.py", "dimension_summary.py",
         "dimension_run.py", "test_dimension.py")
FOLDER = RESULTS / "dimension01"


def lock():
    def git(*args):
        return subprocess.check_output(["git", *args], cwd=ROOT, text=True).strip()

    for key in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "MKL_NUM_THREADS"):
        require(os.environ.get(key) == "1", f"Set {key}=1")
    inputs = {}
    for line in (HERE / "dimension_inputs.sha256").read_text().splitlines():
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
                inputs=inputs, sources={p: digest(ROOT / p) for p in names}, cells=CELLS, budget=BUDGET,
                seeds=json.loads((BASE / "lock.json").read_bytes())["seeds"],
                python=platform.python_version(), numpy=np.__version__, scipy=scipy.__version__,
                system=platform.system(), machine=platform.machine())


def baseline_endpoint():
    old = json.loads(gzip.decompress((BASE / "step_6400.json.gz").read_bytes()))
    require(old["budget"] == BUDGET and old["pre_run_bundle_sha256"] == digest(BASE / "lock.json"),
            "Mismatch in settling baseline")
    return old


def reconstruct():
    parent = load_parent()
    records = [json.loads(gzip.decompress((FOLDER / f"{name}.json.gz").read_bytes()))
               for name, _, _ in CELLS]
    bundle = digest(FOLDER / "lock.json")
    require(all(row["pre_run_bundle_sha256"] == bundle for row in records), "Different run locks")
    summary = summarize(parent, records)
    earlier = json.loads((BASE / "summary.json").read_bytes())["checkpoints"][str(BUDGET)]["scores"]
    baseline = summary["cells"]["d16_half"]["scores"]
    require(encode(baseline["endpoints"]) == encode(earlier["endpoints"]), "Original scores changed")
    return summary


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
    baseline, costs = baseline_endpoint(), {}
    for cell in CELLS:
        t0 = time.perf_counter()
        row = measure(parent, baseline, cell, bundle, reverse=not record)
        name = row["name"]
        emit(f"{name}.json.gz", row)
        costs[name] = dict(reference_solves=row["solves"],
                           arm_fits=sum(len(f["diagnostics"]) for f in row["folds"]),
                           queries=sum(len(d["motion"]) for f in row["folds"]
                                       for d in f["diagnostics"].values()),
                           predictions_per_target=sum(len(v["capped"]) for f in row["folds"]
                                                      for v in f["votes"].values()),
                           extra_queries_per_target=sum(len(x["capped"]) for x in row["crossed"]),
                           wall_seconds=time.perf_counter() - t0)
        print("Checked", name, "reference solves", row["solves"], flush=True)
    summary = reconstruct()
    require(sealed == lock(), "Study inputs changed during run")
    emit("summary.json", summary)
    if record:
        rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        emit("resources.json", dict(tier=TIER, pre_run_bundle_sha256=bundle, cells=costs,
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
