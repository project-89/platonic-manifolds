"""M3D-09. Record or replay fixed-map feature and link interventions."""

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
from .insertion_trace import MAPS, RULES, SEED
from .origins_probe import BASE, BLOCKS, FULL, SEEDS, SLOTS, measure
from .origins_summary import summarize
from .settling_run import load_parent

PLAN = "b3b5056c49c4a04ddd0dc22b4d5a9ba4578b9ac6"
FILES = ("ORIGINS_PROTOCOL.md", "origins_inputs.sha256", "origins_probe.py", "origins_work.py",
         "origins_summary.py", "origins_run.py", "test_origins.py", "ORIGINS_REVIEW_R1.md")
FOLDER = RESULTS / "origins01"


def lock():
    def git(*args):
        return subprocess.check_output(["git", *args], cwd=ROOT, text=True).strip()

    for key in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "MKL_NUM_THREADS"):
        require(os.environ.get(key) == "1", f"Set {key}=1")
    check(BASE)
    inputs = {}
    for line in (HERE / "origins_inputs.sha256").read_text().splitlines():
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
                inputs=inputs, sources={p: digest(ROOT / p) for p in names}, maps=MAPS,
                rules=RULES, prior_seed=SEED, shuffle_seeds=SEEDS, blocks=BLOCKS,
                block_order=list(BLOCKS), slots=SLOTS, outer_updates=8, inner_budget=40,
                python=platform.python_version(), numpy=np.__version__, scipy=scipy.__version__,
                system=platform.system(), machine=platform.machine())


def reconstruct():
    bundle = digest(FOLDER / "lock.json")
    maps = {}
    for name, p in MAPS.items():
        row = json.loads(gzip.decompress((FOLDER / f"{name}.json.gz").read_bytes()))
        require(row["name"] == name and row["p"] == p and row["pre_run_bundle_sha256"] == bundle,
                "Mixed trace bundles")
        maps[name] = summarize(row)
    return dict(tier=TIER, pre_run_bundle_sha256=bundle, maps=maps,
                primary=maps["d16_one"]["primary"])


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
    costs = {}
    for name in MAPS:
        t0 = time.perf_counter()
        row = measure(parent, name, bundle, reverse=not record)
        emit(f"{name}.json.gz", row)
        n = len(row["queries"])
        count = (FULL + 1 + len(BLOCKS) + len(SLOTS)) if name == "d16_one" else 0
        costs[name] = dict(reference_solves=0, query_rows=n, masks_or_omissions=count,
                           archived_placements=9 * len(RULES) * n, pull_only_placements=9 * n,
                           adaptive_placements=count * len(RULES) * 9 * n,
                           terminal_checks=(len(SEEDS) + 3) * len(RULES) * n,
                           wall_seconds=time.perf_counter() - t0)
        del row
        print("Checked", name, flush=True)
    summary = reconstruct()
    require(sealed == lock(), "Study inputs changed during run")
    emit("summary.json", summary)
    if record:
        rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        emit("resources.json", dict(tier=TIER, pre_run_bundle_sha256=bundle, maps=costs,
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
