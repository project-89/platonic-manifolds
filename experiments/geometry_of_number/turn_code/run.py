"""Execute a sealed archive or check the recorded deterministic outputs."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import platform
import resource
import subprocess
import time

import numpy as np
import scipy

from ..living.run import digest, encode, manifest, read, trial
from ..living.study import require
from .study import MODES, PREV, INPUTS, configurations, design, prefix, finish
from .score import summary

ROOT = Path(__file__).resolve().parents[3]
SCOPE = [Path("experiments/geometry_of_number")/p for p in
         ("turn_code", "directional", "dimensions", "universes", "living")] + [PREV/p for p in INPUTS]


def lock(repo, pin):
    def git(*args):
        return subprocess.check_output(["git", "-C", repo, *args])
    require(git("rev-parse",pin+"^{commit}").decode().strip() == pin, "commit pin")
    names = git("ls-tree","--name-only","-r",pin,"--",*SCOPE).decode().splitlines()
    files = [str(p.relative_to(ROOT)) for scope in SCOPE
             for p in (ROOT/scope).rglob("*") if p.is_file()] + [str(PREV/p) for p in INPUTS]
    require(sorted(names) == sorted(files), "use an unmodified archive")
    hashes = {}
    for key in names:
        content = (ROOT/key).read_bytes()
        require(content == git("show",pin+":"+key), "archive mismatch "+key)
        hashes[key] = digest(content)
    return dict(pin=pin,files=hashes,pre_run_bundle_sha256=digest(encode(hashes).encode()),
                python=platform.python_version(), system=platform.system(), machine=platform.machine(),
                numpy=np.__version__,scipy=scipy.__version__)


def report(folder):
    return encode(summary(folder))


def arm(folder,mode,wait,background,data,incoming):
    start = time.perf_counter()
    trial(folder, f"{mode}_{background}_{wait}", finish, data, mode, incoming, background, wait)
    return dict(mode=mode, wait=wait, background=background, seconds=time.perf_counter()-start,
                worker_peak_rss_native=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)


def run(folder, repo, pin):
    start = time.perf_counter()
    header = lock(repo,pin)
    folder.mkdir(parents=True,exist_ok=False)
    (folder/"lock.json").write_text(encode(header))
    trial(folder, "design", design)
    data = read(folder,"design")
    with ProcessPoolExecutor(max_workers=3) as pool:
        jobs = []
        for mode in ("fine","live","frozen","double"):
            trial(folder,"prefix_"+mode,prefix,data,mode)
            saved = read(folder,"prefix_"+mode)
            for wait,background in configurations(mode):
                jobs.append(pool.submit(arm,folder,mode,wait,background,data,saved[f"wait_{wait}"]))
        clocks = [job.result() for job in jobs]
    (folder/"report.json").write_text(report(folder))
    (folder/"receipts.sha256").write_text(manifest(folder))
    print(encode(dict(arms=clocks,seconds=time.perf_counter()-start,
                      parent_peak_rss_native=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)),end="")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("folder",type=Path)
    ap.add_argument("--check",action="store_true")
    ap.add_argument("--repo",type=Path)
    ap.add_argument("--pin")
    args = ap.parse_args()
    if args.check:
        require(manifest(args.folder)==(args.folder/"receipts.sha256").read_text(),"checksum")
        require(report(args.folder)==(args.folder/"report.json").read_text(),"recomputed")
        print("PASS turn code")
    else:
        require(args.repo and args.pin, "provide --repo and --pin")
        run(args.folder, args.repo, args.pin)
