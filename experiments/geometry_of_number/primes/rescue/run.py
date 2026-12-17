"""Run, rescore or byte-replay the fixed R-P3 panel plan."""
import argparse
import gzip
import json
import os
import platform
import resource
import sys
import time

import numpy as np
import scipy

from ...living.study import require
from ..run import BASE, OUTPUT, ROOT, SOURCES as P1, digest, encode, git, pack, unpack
from ..robustness.measure import ARMS
from .policy import trial
from .score import rescore, summary
from .worlds import CASES, DOMAIN, FIXTURE, LEVELS, PATHS, archive_masks, register, world

RESULTS = OUTPUT/"rescue"
PRIOR = "6c2020505272b2248971c1d1f05376e9bf7015f6"
HERE = BASE/"primes"
REUSED = [*P1, HERE/"robustness/measure.py", HERE/"robustness/PROTOCOL.md"]
SOURCES = REUSED + [HERE/"rescue"/name for name in
                    ("worlds.py", "policy.py", "score.py", "run.py", "test_rescue.py",
                     "PROTOCOL.md", "REVIEW.md")]


def lock(commit):
    require(git("rev-parse", commit+"^{commit}").decode().strip() == commit, "full lock SHA")
    files = {}
    for path in SOURCES:
        name = str(path)
        data = (ROOT/path).read_bytes()
        require(git("show", commit+":"+name) == data, "source "+name)
        if path in REUSED:
            require(git("show", PRIOR+":"+name) == data, "P2 source "+name)
        files[name] = digest(data)
    bundle = dict(files=files, parent_study=PRIOR, fixture=FIXTURE, cases=CASES, levels=LEVELS,
                  paths=PATHS, domain=DOMAIN, arms=ARMS)
    return dict(commit=commit, pre_run_bundle_sha256=digest(encode(bundle)), **bundle,
                tier="PRELIMINARY / EXPLORATORY", python=platform.python_version(),
                scipy=scipy.__version__, numpy=np.__version__, machine=platform.machine(),
                platform=sys.platform)


def serialize(case, data):
    raw, readings = trial(case, data)
    text = json.dumps(readings, sort_keys=True, allow_nan=False, separators=(",", ":")).encode()
    return pack(raw), gzip.compress(text, compresslevel=4, mtime=0)


def execute(folder, mode, commit):
    header = lock(commit)
    hashes = {}
    if mode == "run":
        folder.mkdir(parents=True, exist_ok=False)

    def receipt(name, blob):
        if mode == "run":
            with (folder/name).open("xb") as f:
                f.write(blob)
        else:
            require(blob == (folder/name).read_bytes(), "receipt "+name)
        hashes[name] = digest(blob)

    receipt("lock.json", encode(header))
    seen = archive_masks()

    def one(case):
        data = world(case)
        mask_ids = register(data, seen)
        names = [str(case[-1])+ext for ext in (".npz", ".json.gz")]
        blobs = (tuple((folder/name).read_bytes() for name in names) if mode == "check" else
                 serialize(case, data))
        for name, blob in zip(names, blobs):
            receipt(name, blob)
        if case == FIXTURE and mode == "run":
            require(tuple((folder/name).read_bytes() for name in names) == serialize(case, data),
                    "fixture replay")
        rows, panel = rescore(case, data, unpack(blobs[0]), json.loads(gzip.decompress(blobs[1])))
        panel["mask_sha256"] = mask_ids
        return rows, panel

    fixture, smoke = one(FIXTURE)
    require(smoke["health"]["valid"] and len(fixture) == 1+PATHS*(len(LEVELS)-1), "fixture")
    rows, panels = [], []
    for case in CASES:
        block, panel = one(case)
        rows.extend(block)
        panels.append(panel)
    report = summary(rows, panels)
    receipt("report.json", encode(report))
    manifest = "".join(f"{h}  {name}\n" for name, h in sorted(hashes.items()))
    receipt("receipts.sha256", manifest.encode())
    return dict(commit=commit, mode=mode, decisions=report["decisions"], files=len(hashes),
                readings=len(CASES)*len(fixture)*len(ARMS), receipts_sha256=hashes["receipts.sha256"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("run", "check", "replay"))
    parser.add_argument("commit")
    parser.add_argument("--name", choices=("run", "retry"), default="run")
    args = parser.parse_args()
    require(os.environ.get("PYTHONHASHSEED") == "0" and all(os.environ.get(k) == "1" for k in
            ("VECLIB_MAXIMUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS")),
            "set hash seed and math environment")
    if args.mode != "check":
        require(not git("status", "--porcelain", "--untracked-files=all"), "dirty checkout")
    if args.mode == "run":
        require(args.commit == git("rev-parse", "HEAD").decode().strip(), "wrong HEAD")
    start = time.perf_counter()
    log = execute(RESULTS/args.name, args.mode, args.commit)
    log.update(seconds=time.perf_counter()-start, platform=sys.platform, optimized=sys.flags.optimize,
               maxrss_native=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
    timing = RESULTS/(args.name+"-"+args.mode+".json")
    if args.mode != "check" and not timing.exists():
        with timing.open("xb") as f:
            f.write(encode(log))
    print(encode(log).decode(), end="")


if __name__ == "__main__":
    main()
