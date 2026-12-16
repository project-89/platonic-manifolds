"""R-G1 support, then R-H2 history. Run from clean Git archive or rescore saved rows."""
import argparse
import json
from pathlib import Path
import platform
import resource
import subprocess
import sys
import time

import numpy as np
import scipy

from ..living.run import digest, encode, read
from ..living.study import require
from . import weak, memory

ROOT = Path(__file__).resolve().parents[3]
TRACK = Path("experiments/geometry_of_number")
SOURCES = [TRACK/"trace", TRACK/"living"]
STAGES = {"weak":weak, "memory":memory}


def lock(repo, pin):
    def git(*args):
        return subprocess.check_output(["git", "-C", str(repo), *args])
    require(git("rev-parse", pin+"^{commit}").decode().strip() == pin, "Commit")
    names = git("ls-tree", "-r", "--name-only", pin, "--", *map(str, SOURCES)).decode().splitlines()
    files = sorted(str(p.relative_to(ROOT)) for src in SOURCES for p in (ROOT/src).rglob("*") if p.is_file())
    require(sorted(names) == files, "Clean source inventory required")
    hashes = {}
    for name in files:
        data = (ROOT/name).read_bytes()
        require(git("show", pin+":"+name) == data, "Changed "+name)
        hashes[name] = digest(data)
    return dict(pin=pin, files=hashes, pre_run_bundle_sha256=digest(encode(hashes).encode()),
                python=platform.python_version(), machine=platform.machine(), platform=sys.platform,
                numpy=np.__version__, scipy=scipy.__version__,
                assessment={k:v.CASES for k,v in STAGES.items()})


def summarize(path, stage):
    module = STAGES[stage]
    trials = [read(path, f"{stage}_{n}") for n, seed in module.CASES]
    for (n, seed), r in zip(module.CASES,trials):
        require(int(r["seed"]) == seed and int(r["period" if stage=="weak" else "width"]) == n,
                "Wrong assessment case")
        if stage=="weak":
            require(not bool(r["dev"]), "Development")
        else:
            require(r["pulses"].shape[1] == 64, "Incomplete stream set")
    summaries = [module.summarize(v) for v in trials]
    if stage=="weak":
        combined = weak.pooled(trials)
        return dict(cases=summaries, pooled=combined, decision=combined["decision"])
    return dict(tier="PRELIMINARY / EXPLORATORY", cases=summaries,
                decision={k:all(c["decisions"][k] for c in summaries) for k in summaries[0]["decisions"]})


def manifest(path):
    return "".join(f"{digest(f.read_bytes())}  {f.name}\n" for f in sorted(path.iterdir())
                   if f.suffix in (".json", ".npz"))


def run(path, repo, pin):
    header = lock(repo, pin)
    path.mkdir(parents=True,exist_ok=False)
    (path/"lock.json").write_text(encode(header))
    start = time.perf_counter()
    for stage, module in STAGES.items():
        for n, seed in module.CASES:
            raw = module.simulate(n, seed)
            with (path/f"{stage}_{n}.npz").open("xb") as f:
                np.savez_compressed(f, **raw)
            print(f"{stage} {n} saved", file=sys.stderr, flush=True)
        report = summarize(path,stage)
        (path/f"{stage}.json").write_text(encode(report))
        print(json.dumps(dict(stage=stage, cumulative_seconds=time.perf_counter()-start,
                              maxrss_native=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
                              decision=report["decision"])), flush=True)
    (path/"receipts.sha256").write_text(manifest(path))


def check(path):
    require(manifest(path) == (path/"receipts.sha256").read_text(), "Checksums")
    for stage in STAGES:
        require(encode(summarize(path,stage)) == (path/f"{stage}.json").read_text(), stage)
    print("PASS raw checksums and summary replay")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("folder",type=Path)
    ap.add_argument("--check",action="store_true")
    ap.add_argument("--repo",type=Path)
    ap.add_argument("--pin")
    args = ap.parse_args()
    if args.check:
        check(args.folder)
    else:
        require(args.repo and args.pin,"Need --repo and --pin")
        run(args.folder,args.repo,args.pin)
