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

from ..square.panels import ARCHIVE, CASES as OLD, FIXTURE as OLD_FIXTURE
from ..square.panels import PRIMES, ROOT, base, fingerprint, permute
from ..square.reader import require
from .study import CASES, FIXTURE, PRIOR, invariant, report, rescore, trial


HERE = Path(__file__).resolve().parent.relative_to(ROOT)
RESULTS = ROOT / PRIMES / "second"
SOURCES = [HERE / f for f in ("search.py", "study.py", "run.py", "test_second.py",
                               "PROTOCOL.md", "REVIEW.md")]
REUSED = [HERE.parent/"square"/f for f in ("reader.py", "panels.py", "PROTOCOL.md")]
REUSED.extend(ARCHIVE.values())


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
    bundle = dict(cases=CASES, fixture=FIXTURE, files=hashes, prior=PRIOR)
    return dict(**bundle, commit=commit, pre_run_bundle_sha256=sha256(encode(bundle)).hexdigest(),
                python=platform.python_version(), numpy=np.__version__, platform=sys.platform,
                machine=platform.machine(), tier="PRELIMINARY / EXPLORATORY")


def serialize(case):
    return gzip.compress(encode(trial(case), True), compresslevel=5, mtime=0)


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
    seen = {fingerprint(base(name)[1]) for name in [*ARCHIVE, "symmetric", "tree"]}
    seeds = [517998, 417998]
    for seed in seeds:
        seen.add(fingerprint(permute(('tree', seed))['visible']))
    for case in [OLD_FIXTURE, *OLD]:
        seen.add(fingerprint(permute(case)["visible"]))
        seeds.append(case[1])
    seeds.extend(seed for _, seed in [FIXTURE, *CASES])
    require(len(set(seeds)) == len(seeds), "seed reuse")
    reference, panels = {}, []
    for case in [FIXTURE, *CASES]:
        name, seed = case
        file = f"{seed}.json.gz"
        blob = ((folder/file).read_bytes() if mode == "check" else serialize(case))
        receipt(file, blob)
        raw = json.loads(gzip.decompress(blob))
        token = fingerprint(raw["visible"])
        require(token not in seen, "repeat labeled view")
        seen.add(token)
        scores = rescore(case, raw)
        if case == FIXTURE:
            require(len(raw["visible"]) == 11, "fixture")
            if mode == "run":
                require(serialize(case) == blob, "fixture replay")
        else:
            require(len(raw["visible"]) == (25 if name == "symmetric" else 21), "panel")
            signature = invariant(raw)
            require(reference.setdefault(name, signature) == signature, "relabeling changed result")
            panels.append((scores, raw["search"]["optimum"]))
    summary = report(panels)
    receipt("report.json", encode(summary))
    manifest = "".join(f"{h}  {f}\n" for f, h in sorted(digests.items()))
    receipt("receipts.sha256", manifest.encode())
    return dict(commit=commit, mode=mode, files=len(digests), views=len(panels),
                decisions=summary["all"]["decisions"], zero_wrong=summary["all"]["zero_wrong"],
                receipts_sha256=digests["receipts.sha256"])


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
