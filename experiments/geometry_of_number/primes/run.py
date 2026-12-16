"""Execute from a clean local commit. Replay in memory against archived bytes."""
import argparse
import hashlib
import io
import json
import os
from pathlib import Path
import platform
import resource
import subprocess
import sys
import time

import numpy as np
import scipy

from ..living.study import require
from .boxes import CASES, FIXTURE, check_plan
from .score import rescore, summary, trial


ROOT = Path(__file__).resolve().parents[3]
BASE = Path("experiments/geometry_of_number")
OUTPUT = ROOT/"results/geometry_of_number/primes"
SOURCES = [BASE/"primes"/name for name in (
    "PROTOCOL.md", "REVIEW.md", "boxes.py", "measure.py", "reader.py", "run.py",
    "score.py", "test_primes.py"
)] + [BASE/"living"/name for name in ("study.py", "flow.py", "evaluate.py", "worlds.py")]


def encode(value):
    return (json.dumps(value, indent=2, sort_keys=True, allow_nan=False)+"\n").encode()


def digest(data):
    return hashlib.sha256(data).hexdigest()


def git(*args):
    return subprocess.check_output(["git", *args], cwd=ROOT)


def lock(commit):
    check_plan()
    require(git("rev-parse", commit+"^{commit}").decode().strip() == commit, "full commit required")
    hashes = {}
    for path in SOURCES:
        data = git("show", commit+":"+str(path))
        require(data == (ROOT/path).read_bytes(), "source drift "+str(path))
        hashes[str(path)] = digest(data)
    return dict(commit=commit, files=hashes, pre_run_bundle_sha256=digest(encode(hashes)),
                python=platform.python_version(), numpy=np.__version__, scipy=scipy.__version__,
                platform=sys.platform, machine=platform.machine(), fixture=FIXTURE, cases=CASES,
                tier="PRELIMINARY / EXPLORATORY")


def pack(raw):
    buf = io.BytesIO()
    np.savez_compressed(buf, **raw)
    return buf.getvalue()


def unpack(data):
    with np.load(io.BytesIO(data), allow_pickle=False) as handle:
        raw = dict(handle)
    require(all(np.isfinite(a).all() for a in raw.values()), "nonfinite observation")
    return raw


def execute(folder, mode, commit):
    hashes = {}

    def receipt(name, data):
        path = folder/name
        if mode == "run":
            with path.open("xb") as f:
                f.write(data)
        else:
            require(data == path.read_bytes(), "receipt mismatch "+name)
        hashes[name] = digest(data)

    header = lock(commit)
    if mode == "run":
        folder.mkdir(parents=True, exist_ok=False)
    receipt("lock.json", encode(header))

    def panel(case):
        name = str(case[-1])+".npz"
        data = (folder/name).read_bytes() if mode == "check" else pack(trial(case))
        receipt(name, data)
        if mode == "run" and case == FIXTURE:
            require(digest((folder/name).read_bytes()) == hashes[name], "fixture digest")
            require(pack(trial(case)) == data, "fixture replay")
        return rescore(case, unpack(data))

    fixture = panel(FIXTURE)
    require(fixture["health"]["valid"], "fixture failed, preserve raw and stop")
    report = summary(fixture, [panel(case) for case in CASES])
    receipt("report.json", encode(report))
    manifest = "".join(f"{h}  {name}\n" for name, h in sorted(hashes.items()))
    receipt("receipts.sha256", manifest.encode())
    return dict(commit=commit, mode=mode, files=len(hashes), decisions=report["decisions"],
                receipts_sha256=hashes["receipts.sha256"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("run", "check", "replay"))
    parser.add_argument("commit")
    parser.add_argument("--name", default="run", choices=("run", "retry"))
    args = parser.parse_args()
    require(all(os.environ.get(k) == "1" for k in ("VECLIB_MAXIMUM_THREADS", "OPENBLAS_NUM_THREADS",
                "MKL_NUM_THREADS", "OMP_NUM_THREADS")), "use single threaded math")
    require(os.environ.get("PYTHONHASHSEED") == "0", "set PYTHONHASHSEED=0")
    if args.mode != "check":
        require(not git("status", "--porcelain", "--untracked-files=all"), "dirty worktree")
    if args.mode == "run":
        require(args.commit == git("rev-parse", "HEAD").decode().strip(), "wrong HEAD")
    start = time.perf_counter()
    log = execute(OUTPUT/args.name, args.mode, args.commit)
    log.update(seconds=time.perf_counter()-start, optimized=sys.flags.optimize,
               maxrss_native=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
               platform=sys.platform)
    timing = OUTPUT/(args.name+"-"+args.mode+".json")
    if args.mode != "check" and not timing.exists():
        with timing.open("xb") as handle:
            handle.write(encode(log))
    print(encode(log).decode(), end="")


if __name__ == "__main__":
    main()
