"""One independent panel per invocation. Archive invocation is in REPLAY.md."""
import argparse
from pathlib import Path
import platform
import resource
import subprocess
import sys
import time

import numpy as np
import scipy

from ..living.run import digest, encode, read, manifest
from ..living.study import require
from .probe import CASES, simulate, summary

ROOT = Path(__file__).resolve().parents[3]
TRACK = Path("experiments/geometry_of_number")
SCOPES = [TRACK/"living",TRACK/"universes"]


def lock(repo,pin):
    def git(*args):
        return subprocess.check_output(["git","-C",str(repo),*args])
    require(git("rev-parse",pin+"^{commit}").decode().strip()==pin,"pin")
    files = sorted(str(p.relative_to(ROOT)) for folder in SCOPES
                   for p in (ROOT/folder).rglob("*") if p.is_file())
    source = sorted(git("ls-tree","--name-only","-r",pin,"--",*map(str,SCOPES)).decode().splitlines())
    require(files==source,"archive content")
    hashes = {}
    for name in files:
        payload = (ROOT/name).read_bytes()
        require(payload==git("show",pin+":"+name),name)
        hashes[name] = digest(payload)
    return dict(pin=pin,files=hashes,pre_run_bundle_sha256=digest(encode(hashes).encode()),
                python=platform.python_version(),platform=sys.platform,machine=platform.machine(),
                numpy=np.__version__,scipy=scipy.__version__,cases=CASES)


def report(folder,kind):
    cases = []
    for n,seed in CASES:
        raw = read(folder,f"{kind}_{n}")
        require(int(raw["n"])==n and int(raw["seed"])==seed,"case")
        cases.append(summary(raw,kind))
    return encode(cases)


def run(folder,kind,repo,pin):
    start = time.perf_counter()
    header = lock(repo,pin)
    folder.mkdir(parents=True,exist_ok=False)
    (folder/"lock.json").write_text(encode(header))
    for n,seed in CASES:
        raw = simulate(n,seed,kind)
        with (folder/f"{kind}_{n}.npz").open("xb") as out:
            np.savez_compressed(out,**raw)
    (folder/"report.json").write_text(report(folder,kind))
    (folder/"receipts.sha256").write_text(manifest(folder))
    print(encode(dict(stage=kind,seconds=time.perf_counter()-start,
                      maxrss_native=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)),end="")


if __name__=="__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("stage",choices=("joint","memory"))
    ap.add_argument("folder",type=Path)
    ap.add_argument("--check",action="store_true")
    ap.add_argument("--repo",type=Path)
    ap.add_argument("--pin")
    args=ap.parse_args()
    if args.check:
        require(manifest(args.folder)==(args.folder/"receipts.sha256").read_text(),"checksum")
        require(report(args.folder,args.stage)==(args.folder/"report.json").read_text(),"recomputed")
        print("PASS",args.stage)
    else:
        require(args.repo and args.pin,"--repo --pin required")
        run(args.folder,args.stage,args.repo,args.pin)
