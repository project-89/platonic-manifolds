"""Lock R-P2 inputs, sweep the sensor, or check or replay the raw reading files."""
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
from ..boxes import CASES, FIXTURE, check_plan, partition
from ..run import BASE, OUTPUT, ROOT, digest, encode, git, unpack
from .measure import ARMS, DOMAIN, LEVELS, PATHS, panel
from .score import assess, summary


PRIOR = OUTPUT/"run"
RESULTS = OUTPUT/"robustness"
P1_SHA = "0e23a905122a4d85157e1b984ecb0297a20af165c9260a6b724031a21c4101aa"
P1_COMMIT = "d671a89475ef5f06c4915a51eaff77ea0d4777d9"
SOURCES = [BASE/"primes/robustness"/name for name in
           ("PROTOCOL.md", "REVIEW.md", "measure.py", "score.py", "run.py", "test_sweep.py")]


def inputs():
    manifest = (PRIOR/"receipts.sha256").read_bytes()
    require(digest(manifest) == P1_SHA, "P1 manifest")
    hashes = {name: h for h, name in (line.split() for line in manifest.decode().splitlines())}
    for name, h in hashes.items():
        require(digest((PRIOR/name).read_bytes()) == h, "P1 "+name)
    check_plan()
    original = json.loads((PRIOR/"lock.json").read_bytes())
    require(original["cases"] == list(map(list, CASES)) and original["fixture"] == list(FIXTURE),
            "original seeds")
    return original


def lock(commit):
    require(git("rev-parse", commit+"^{commit}").decode().strip() == commit, "full commit")
    original = inputs()
    files = dict(original["files"])
    for path in SOURCES:
        files[str(path)] = digest((ROOT/path).read_bytes())
    for name, h in files.items():
        require(digest(git("show", commit+":"+name)) == digest((ROOT/name).read_bytes()) == h,
                "source "+name)
    bundle = dict(files=files, source_commit=P1_COMMIT, source_manifest_sha256=P1_SHA,
                  cases=CASES, fixture=FIXTURE, levels=LEVELS, paths=PATHS, domain=DOMAIN, arms=ARMS)
    return dict(commit=commit, pre_run_bundle_sha256=digest(encode(bundle)), **bundle,
                tier="PRELIMINARY / EXPLORATORY", python=platform.python_version(),
                numpy=np.__version__, scipy=scipy.__version__, platform=sys.platform,
                machine=platform.machine())


def source(case):
    data = unpack((PRIOR/f"{case[-1]}.npz").read_bytes())
    for k, expected in partition(*case).items():
        require(np.array_equal(data[k], expected), "P1 split "+k)
    return data


def pack(result):
    data = json.dumps(result, allow_nan=False, sort_keys=True, separators=(",", ":")).encode()
    return gzip.compress(data, compresslevel=4, mtime=0)


def execute(mode, commit, folder):
    header = lock(commit)
    hashes = {}
    if mode == "run":
        folder.mkdir(parents=True, exist_ok=False)

    def receipt(name, blob):
        if mode == "run":
            with (folder/name).open("xb") as handle:
                handle.write(blob)
        else:
            require((folder/name).read_bytes() == blob, "mismatch "+name)
        hashes[name] = digest(blob)

    receipt("lock.json", encode(header))

    def one(case):
        seed = case[-1]
        data = source(case)
        name = f"{seed}.json.gz"
        blob = (folder/name).read_bytes() if mode == "check" else pack(panel(data, seed))
        receipt(name, blob)
        if case == FIXTURE and mode == "run":
            require((folder/name).read_bytes() == pack(panel(data, seed)), "fixture replay")
        raw = json.loads(gzip.decompress(blob))
        return assess(case, data, raw)

    fixture = one(FIXTURE)
    require(all(s["table"] for s in fixture[0]["scores"].values()), "clean smoke fixture")
    rows = [row for case in CASES for row in one(case)]
    report = summary(rows)
    receipt("report.json", encode(report))
    lines = "".join(f"{h}  {name}\n" for name, h in sorted(hashes.items()))
    receipt("receipts.sha256", lines.encode())
    return dict(commit=commit, mode=mode, decisions=report["decisions"], files=len(hashes),
                readings=len(rows)*len(ARMS), receipts_sha256=hashes["receipts.sha256"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("run", "check", "replay"))
    parser.add_argument("commit")
    parser.add_argument("--name", default="sweep", choices=("sweep", "retry"))
    args = parser.parse_args()
    require(os.environ.get("PYTHONHASHSEED") == "0" and all(os.environ.get(k) == "1" for k in
            ("VECLIB_MAXIMUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS")),
            "set hash seed and math environment")
    if args.mode != "check":
        require(not git("status", "--porcelain", "--untracked-files=all"), "dirty checkout")
    if args.mode == "run":
        require(args.commit == git("rev-parse", "HEAD").decode().strip(), "wrong HEAD")
    start = time.perf_counter()
    log = execute(args.mode, args.commit, RESULTS/args.name)
    log.update(seconds=time.perf_counter()-start, optimized=sys.flags.optimize,
               platform=sys.platform, maxrss_native=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
    timing = RESULTS/(args.name+"-"+args.mode+".json")
    if args.mode != "check" and not timing.exists():
        with timing.open("xb") as f:
            f.write(encode(log))
    print(encode(log).decode(), end="")


if __name__ == "__main__":
    main()
