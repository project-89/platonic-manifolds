"""Run one prelocked tie intervention, keeping the old mask separate."""
import argparse
from pathlib import Path
import subprocess
import time
import numpy as np

from ..living.run import digest, encode, manifest, read, trial
from ..living.study import require
from ..role_blind import probe, run as prior
from ..compatibility import reader, run as x, world
from . import study as s

PARENT = "6f3d431c4ffd02e194375d9af7d6eaa0ae50ab08"


def lock(repo, pin):
    header = x.lock(repo, pin)
    files = header["files"]
    ref = subprocess.check_output(["git", "-C", str(repo), "diff", "--name-only", PARENT, pin,
                                   "--", *sorted(files)])
    require(not ref.strip(), "original code changed")
    scope = Path("experiments/geometry_of_number/compatibility_tie")
    paths = subprocess.check_output(["git", "-C", str(repo), "ls-tree", "--name-only",
                                     "-r", pin, "--", str(scope)]).decode().splitlines()
    root = prior.ROOT
    require(sorted(str(p.relative_to(root)) for p in (root/scope).rglob("*") if p.is_file())
            == paths and str(scope/"PROTOCOL.md") in paths, "intervention inventory")
    for name in paths:
        data = (root/name).read_bytes()
        require(data == subprocess.check_output(["git", "-C", str(repo), "show",
                                                pin+":"+name]), name)
        files[name] = digest(data)
    header["pre_run_bundle_sha256"] = digest(encode(files).encode())
    return header


def short_list(folder):
    scan = read(folder, "screen")["scan"]
    return [s.OLD]+scan[scan[:, -1] == 1, 0].tolist()


def summarize(folder):
    _, report = prior.sensors(folder)
    screen = read(folder, "screen")
    x.same(s.scan(), screen)
    rows = []
    for seed in short_list(folder):
        key = read(folder, f"key_{seed}")
        x.same(world.make(seed), key)
        a, b, alt = (read(folder, f"{case}_{seed}") for case in ("A","B","swap"))
        for case, job in [("A",a),("B",b)]:
            x.same(reader.predict(job["lookup"]), job)
            require(job["checks"].max() < 1e-10, "explicit superposition")
            x.score.summary(key, case, job)
        if seed != s.OLD:
            selected = screen["scan"][seed-98300]
            require(np.array_equal(selected[1:-1], np.r_[s.top(a["degree"]), s.top(b["degree"])]),
                    "rank selection")
        rows.append(dict(seed=seed, **s.compare(key, a, alt, b)))
    return dict(tier="PRELIMINARY / EXPLORATORY", **report, screened=len(screen["scan"]),
                old=rows[0], fresh=rows[1:], primary=s.aggregate(rows[1:]))


def run(folder, repo, pin):
    start = time.monotonic()
    header = lock(repo, pin)
    folder.mkdir(parents=True, exist_ok=False)
    (folder/"lock.json").write_text(encode(header))
    trial(folder, "screen", s.scan)
    for name, (eta, steps) in prior.MODES.items():
        trial(folder, name, probe.simulate, eta, steps)
    instruments, _ = prior.sensors(folder)
    for seed in short_list(folder):
        trial(folder, f"key_{seed}", world.make, seed)
        key = read(folder, f"key_{seed}")
        for case in ("A","B"):
            visible, _ = world.split(key, case)
            trial(folder, f"{case}_{seed}", x.observe, len(key["ids"]), visible, instruments)
        trial(folder, f"swap_{seed}", s.alternate, read(folder, f"A_{seed}")["lookup"])
    report = summarize(folder)
    (folder/"report.json").write_text(encode(report))
    (folder/"receipts.sha256").write_text(manifest(folder))
    print(encode(dict(seconds=time.monotonic()-start, primary=report["primary"])), end="")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("folder", type=Path)
    ap.add_argument("--check", action="store_true")
    ap.add_argument("--repo", type=Path)
    ap.add_argument("--pin")
    args = ap.parse_args()
    if args.check:
        require(manifest(args.folder) == (args.folder/"receipts.sha256").read_text(), "manifest")
        require(encode(summarize(args.folder)) == (args.folder/"report.json").read_text(), "rescore")
        print("PASS raw rows and manifest")
    else:
        require(args.pin and args.repo, "source lock required")
        run(args.folder, args.repo, args.pin)
