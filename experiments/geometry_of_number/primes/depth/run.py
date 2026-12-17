"""Local clean lock, archived counterfactuals, exact rescore and byte replay."""
import argparse
import gzip
from hashlib import sha256
import json
import os
from pathlib import Path
import platform
import resource
import subprocess
import sys
import time

import numpy as np

from ..square.panels import ARCHIVE, PRIMES, ROOT, base, fingerprint, permute
from ..square.reader import require
from .study import BUDGET, CASE, rescore, trial


PRIOR = "aaddd73094400315038836d29285349706a4b5da"
HERE = Path(__file__).resolve().parent.relative_to(ROOT)
RESULTS = ROOT / PRIMES / "depth"
SOURCES = [HERE / f for f in ("search.py", "study.py", "run.py", "test_depth.py",
                               "PROTOCOL.md", "REVIEW.md")]
REUSED = [HERE.parent/p for p in ("square/reader.py", "square/panels.py", "second/search.py",
                                  "square/PROTOCOL.md", "second/PROTOCOL.md")]
REUSED.append(ARCHIVE[CASE[0]])


def git(*args):
    return subprocess.check_output(["git", *args], cwd=ROOT)


def encode(data, compact=False):
    return (json.dumps(data, sort_keys=True, allow_nan=False, indent=None if compact else 2,
                       separators=(",", ":") if compact else None)+"\n").encode()


def lock(commit):
    require(git("rev-parse", commit+"^{commit}").decode().strip() == commit, "full SHA")
    hashes = {}
    for path in [*SOURCES, *REUSED]:
        data = (ROOT/path).read_bytes()
        require(git("show", commit+":"+str(path)) == data, "source drift")
        if path in REUSED:
            require(git("show", PRIOR+":"+str(path)) == data, "archived input drift")
        hashes[str(path)] = sha256(data).hexdigest()
    bundle = dict(case=CASE, budget=BUDGET, files=hashes, prior=PRIOR)
    return dict(**bundle, commit=commit, pre_run_bundle_sha256=sha256(encode(bundle)).hexdigest(),
                python=platform.python_version(), numpy=np.__version__, platform=sys.platform,
                machine=platform.machine(), tier="PRELIMINARY / EXPLORATORY")


def execute(folder, mode, commit):
    header = lock(commit)
    if mode == "run":
        folder.mkdir(parents=True, exist_ok=False)
    digests = {}

    def receipt(name, blob):
        path = folder/name
        if mode == "run":
            with path.open("xb") as f:
                f.write(blob)
        else:
            require(path.read_bytes() == blob, name)
        digests[name] = sha256(blob).hexdigest()

    receipt("lock.json", encode(header))
    # Check freshness relative to the same labeled source and its R-P4/P5 views.
    source, seed = CASE
    previous = {fingerprint(base(source)[1])}
    for p in (418000, 418001, 518000, 518001):
        previous.add(fingerprint(permute((source, p))["visible"]))
    require(fingerprint(permute(CASE)["visible"]) not in previous, "labeled view overlap")
    rawfile = "worlds.json.gz"
    blob = ((folder/rawfile).read_bytes() if mode == "check" else
            gzip.compress(encode(trial(), True), compresslevel=5, mtime=0))
    receipt(rawfile, blob)
    raw = json.loads(gzip.decompress(blob))
    summary = rescore(raw)
    receipt("report.json", encode(summary))
    manifest = "".join(f"{h}  {f}\n" for f, h in sorted(digests.items()))
    receipt("receipts.sha256", manifest.encode())
    return dict(commit=commit, mode=mode, files=len(digests), decisions=summary["decisions"],
                depth=summary["depth"], receipts_sha256=digests["receipts.sha256"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("run", "check", "replay"))
    parser.add_argument("commit")
    parser.add_argument("--name", choices=("run", "retry"), default="run")
    args = parser.parse_args()
    require(os.environ.get("PYTHONHASHSEED") == "0", "set PYTHONHASHSEED=0")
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
