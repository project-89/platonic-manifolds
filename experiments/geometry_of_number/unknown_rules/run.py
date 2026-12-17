"""Execute from a locked source archive, or rescore saved measurements."""
import argparse
from pathlib import Path
import resource
import subprocess
import time
import numpy as np

from ..living.run import digest, encode, manifest, read, trial
from ..living.study import require
from ..role_blind import probe, run as prior, study as groups
from ..compatibility import run as x
from ..ask_once import world as old
from ..ask_closure import study as close
from ..discover.run import lock as earlier
from . import blind, chain, fixed, private


def lock(repo, pin):
    header = earlier(repo, pin)
    files = header["files"]
    scope = Path("experiments/geometry_of_number/unknown_rules")
    paths = subprocess.check_output(["git", "-C", str(repo), "ls-tree", "--name-only",
                                     "-r", pin, "--", str(scope)]).decode().splitlines()
    root = prior.ROOT
    require(sorted(str(p.relative_to(root)) for p in (root/scope).rglob("*") if p.is_file())
            == paths and str(scope/"PROTOCOL.md") in paths, "study inventory")
    for name in paths:
        data = (root/name).read_bytes()
        require(data == subprocess.check_output(["git", "-C", str(repo), "show",
                                                pin+":"+name]), name)
        files[name] = digest(data)
    header["pre_run_bundle_sha256"] = digest(encode(files).encode())
    return header


def process(folder, create):
    def record(name, fn, *args):
        if create:
            trial(folder, name, fn, *args)
        saved = read(folder, name)
        if not create and fn not in (chain.simulate, x.observe):
            x.same(fn(*args), saved)
        return saved

    sensors, info = prior.sensors(folder)
    readings, traces = {}, {}
    for n in (2, 6):
        signals = {m: record(f"chain_{n}_{m}", chain.simulate, n, *args)
                   for m, args in chain.MODES.items()}
        readings[n], traces[str(n)] = chain.readings(signals)

    rows = []
    for seed in private.SEEDS:
        data = record(f"{seed}_world", private.ordinary, seed)
        view = record(f"{seed}_view", x.observe, 255, data["visible"], sensors)
        require(np.array_equal(groups.incidence(255, data["visible"]), view["lookup"])
                and view["checks"].max() < 1e-10, "sensor")
        x.same(x.reader.predict(view["lookup"]), view)
        passes = record(f"{seed}_closure", close.closure, view)
        recovered = close.apply(view, passes)
        plan = record(f"{seed}_menu", fixed.reconstruct, recovered, passes["conflict"])
        result = dict(seed=seed, ready=False, passed=False,
                      missing=(passes["history"] < 0).sum(axis=(1, 2)).tolist())
        if plan["ready"]:
            tree = record(f"{seed}_tree", fixed.design, plan, readings[2])
            # Only now verify the anonymous mapping and open one reply at a time.
            if old.recovered(data, recovered):
                key = record(f"{seed}_key", private.oracle, data, plan)
                log = record(f"{seed}_paths", fixed.paths, tree, key["replies"])
                result.update(ready=True, **fixed.score(tree, log, key["truth"]))
        rows.append(result)

    sample = record("samples", private.panels)
    observations = record("blind", blind.observe, sample["examples"], readings[6])
    outcomes = record("challenge", blind.branches, sample, observations)
    b = blind.verdict(sample, observations, outcomes)
    return dict(tier="PRELIMINARY / EXPLORATORY", **info, chains=traces,
                fixed=rows, blind=b, passed=dict(fixed=all(r["passed"] for r in rows),
                                               blind=b["passed"], permission_exact=b["permission_exact"]))


def run(folder, repo, pin):
    start = time.monotonic()
    header = lock(repo, pin)
    folder.mkdir(parents=True, exist_ok=False)
    (folder/"lock.json").write_text(encode(header))
    for name, (eta, steps) in prior.MODES.items():
        trial(folder, name, probe.simulate, eta, steps)
    report = process(folder, True)
    (folder/"report.json").write_text(encode(report))
    (folder/"receipts.sha256").write_text(manifest(folder))
    print(encode(dict(seconds=time.monotonic()-start, peak_rss_native=resource.getrusage(
        resource.RUSAGE_SELF).ru_maxrss, passed=report["passed"])), end="")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("folder", type=Path)
    ap.add_argument("--check", action="store_true")
    ap.add_argument("--repo", type=Path)
    ap.add_argument("--pin")
    args = ap.parse_args()
    if args.check:
        require(manifest(args.folder) == (args.folder/"receipts.sha256").read_text(), "manifest")
        require(encode(process(args.folder, False)) == (args.folder/"report.json").read_text(),
                "rescore")
        print("PASS raw rows and manifest")
    else:
        require(args.pin and args.repo, "source lock required")
        run(args.folder, args.repo, args.pin)
