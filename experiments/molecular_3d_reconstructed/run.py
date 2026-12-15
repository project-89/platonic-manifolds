"""Record one new local M3D-01 directory or replay an existing one in memory."""

import argparse
from hashlib import sha256
import json
import os
import platform
import resource
import subprocess
import time

import numpy as np
import rdkit
import scipy

from . import coverage
from .adapter import HERE, ROOT, RESULTS, FormFactors, digest, require
from .pilot import TIER, check_legacy, measure_row, summarize

PLAN = "bcf37eb2dd540b114e7d70356c3f2a08dab21afd"
SOURCES = ("inputs.sha256", "PROTOCOL.md", "adapter.py", "coverage.py", "pilot.py", "run.py", "test_bridge.py")


def encode(obj):
    return (json.dumps(obj, sort_keys=True, separators=(",", ":"), allow_nan=False) + "\n").encode()


def lock():
    def git(*args):
        return subprocess.check_output(["git", *args], cwd=ROOT, text=True).strip()

    for key in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "MKL_NUM_THREADS"):
        require(os.environ.get(key) == "1", f"Set {key}=1")
    sources = [str((HERE / s).relative_to(ROOT)) for s in SOURCES]
    paths = []
    for line in (HERE / "inputs.sha256").read_text().splitlines():
        expected, name = line.split()
        require(digest(ROOT / name) == expected, f"Input mismatch {name}")
        paths.append(name)
    require(not git("status", "--porcelain", "--", *sources, *paths), "Modified run files")
    git("diff", "--exit-code", PLAN, "HEAD", "--", *sources[:2], *paths)
    # Path-scoped commit remains stable when an unrelated 2D commit lands on main.
    revision = git("log", "-1", "--format=%H", "--", *sources)
    git("diff", "--exit-code", revision, "--", *sources, *paths)
    return dict(tier=TIER, plan=PLAN, commit=revision, tree=git("rev-parse", revision + "^{tree}"),
                sources={name: digest(ROOT / name) for name in sources},
                python=platform.python_version(), numpy=np.__version__, scipy=scipy.__version__,
                rdkit=rdkit.__version__, machine=platform.machine(), system=platform.system())


def run(folder, record):
    start = time.perf_counter()
    files = {}
    if record:
        folder.mkdir(exist_ok=False)
    else:
        for line in (folder / "receipts.sha256").read_text().splitlines():
            expected, name = line.split()
            require(digest(folder / name) == expected, f"Corrupt receipt {name}")

    def emit(name, obj):
        data = encode(obj)
        if record:
            with (folder / name).open("xb") as f:
                f.write(data)
        else:
            require(data == (folder / name).read_bytes(), f"Replay mismatch {name}")
        files[name] = sha256(data).hexdigest()

    emit("lock.json", lock())
    table = FormFactors()
    legacy = check_legacy(table)
    audit, geometries = coverage.audit()
    raw = dict(tier=TIER, pre_run_bundle_sha256=files["lock.json"], atomic=table.audit,
               legacy=legacy, coverage=audit, permutation=table.donors, spectra=[])
    if audit["passed"]:
        raw["spectra"] = [measure_row(table, i, geometries[i]) for i in audit["panel"]]
    emit("raw.json", raw)
    summary = summarize(json.loads((folder / "raw.json").read_bytes()))
    emit("summary.json", summary)
    if record:
        rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        emit("resources.json", dict(tier=TIER, wall_seconds=time.perf_counter() - start,
                                    peak_rss_bytes=rss if platform.system() == "Darwin" else rss * 1024,
                                    processes=1, cpu_threads=1, accelerator=False))
        with (folder / "receipts.sha256").open("x") as f:
            for name, checksum in files.items():
                f.write(f"{checksum}  {name}\n")
    print("recorded" if record else "verified", files)
    print({k: v for k, v in summary.items() if k != "paired"})
    require(summary["bridge"] == "PASS", "Bridge checks failed. See raw.json.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--record", metavar="NAME")
    mode.add_argument("--verify", metavar="NAME")
    args = parser.parse_args()
    name = args.record or args.verify
    require(name.isidentifier(), "Use a new simple directory name, e.g. pilot01")
    run(RESULTS / name, record=args.record is not None)
