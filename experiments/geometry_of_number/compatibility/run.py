"""R-X2 locked reader experiment. Separate fresh source archive per run."""
import argparse
from pathlib import Path
import subprocess
import time

import numpy as np

from ..living.run import digest, encode, manifest, read, trial
from ..living.study import require
from ..role_blind import probe, run as prior
from . import reader, score, world


def lock(repo, pin):
    header = prior.lock(repo, pin)
    scope = Path("experiments/geometry_of_number/compatibility")
    paths = subprocess.check_output(["git", "-C", str(repo), "ls-tree", "--name-only",
                                     "-r", pin, "--", str(scope)]).decode().splitlines()
    files = header["files"]
    root = prior.ROOT
    require(sorted(str(p.relative_to(root)) for p in (root/scope).rglob("*") if p.is_file())
            == paths, "observer inventory")
    require(str(scope/"PROTOCOL.md") in paths, "protocol")
    for name in paths:
        data = (root/name).read_bytes()
        require(data == subprocess.check_output(["git", "-C", str(repo), "show",
                                                pin+":"+name]), name)
        files[name] = digest(data)
    header["pre_run_bundle_sha256"] = digest(encode(files).encode())
    return header


def sensor(n, events, forces, gains):
    pulse, mixed, errors = probe.measure(n, events, forces, gains)
    return probe.recover(mixed), errors


def observe(n, visible, instruments):
    # Identical incidence implies identical scores. Check each physical path explicitly.
    records = [sensor(n, visible, *instruments[k]) for k in prior.MODES]
    link = records[0][0]
    require(all(np.array_equal(link, rec[0]) for rec in records), "instrument agreement")
    return dict(lookup=link, checks=np.stack([rec[1] for rec in records]), **reader.predict(link))


def same(expected, archived):
    for k, v in expected.items():
        require(np.array_equal(archived[k], v), k)


def summarize(folder):
    _, report = prior.sensors(folder)
    rows = []
    for seed in world.SEEDS:
        key = read(folder, f"key_{seed}")
        same(world.make(seed), key)
        jobs = {}
        by_case = {}
        for case in world.CASES:
            job = read(folder, f"{case}_{seed}")
            same(reader.predict(job["lookup"]), job)
            require(job["checks"].max() < 1e-10, "explicit superposition")
            jobs[case] = job
            by_case[case] = score.summary(key, case, job)
        rows.append(dict(seed=seed, cases=by_case, change=score.switched(key, jobs)))
    aggregate = {}
    for group, names in [("cases", world.CASES), ("change", ["A","B"])]:
        aggregate[group] = {}
        for name in names:
            values = [t[group][name] for t in rows]
            pooled = {k: sum(v[k] for v in values) for k, a in values[0].items()
                      if isinstance(a, int) and k != "visible"}
            if group == "cases":
                pooled["controls"] = {k:sum(v["controls"][k] for v in values)
                                      for k in values[0]["controls"]}
            aggregate[group][name] = pooled
    main = all(score.pass_main(t["cases"]["ordinary3"]) for t in rows)
    change = all(score.pass_change(t["change"]) for t in rows)
    return dict(tier="PRELIMINARY / EXPLORATORY", rows=rows, **report, pooled=aggregate,
                passed=dict(ordinary=main, paired=change))


def run(folder, repo, pin):
    start = time.monotonic()
    header = lock(repo, pin)
    folder.mkdir(parents=True, exist_ok=False)
    (folder/"lock.json").write_text(encode(header))
    for name, (eta, steps) in prior.MODES.items():
        trial(folder, name, probe.simulate, eta, steps)
    instruments, _ = prior.sensors(folder)
    for seed in world.SEEDS:
        trial(folder, f"key_{seed}", world.make, seed)
        key = read(folder, f"key_{seed}")
        for case in world.CASES:
            visible, _ = world.split(key, case)
            trial(folder, f"{case}_{seed}", observe, len(key["ids"]), visible, instruments)
    report = summarize(folder)
    (folder/"report.json").write_text(encode(report))
    (folder/"receipts.sha256").write_text(manifest(folder))
    print(encode(dict(seconds=time.monotonic()-start, passed=report["passed"])), end="")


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
