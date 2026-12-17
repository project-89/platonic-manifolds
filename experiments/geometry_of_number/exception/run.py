"""Execute from a locked source archive, or rescore saved measurements."""
import argparse
from pathlib import Path
import resource
import subprocess
import time
import numpy as np

from ..living.run import digest, encode, manifest, read, trial
from ..living.study import require
from ..role_blind import run as prior
from ..compatibility import run as x
from ..unknown_rules.run import lock as earlier
from ..unknown_rules import chain
from . import memory, reader, score, world


def lock(repo, pin):
    header = earlier(repo, pin)
    files = header["files"]
    scope = Path("experiments/geometry_of_number/exception")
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
        if not create and fn not in (chain.simulate, memory.simulate):
            x.same(fn(*args), saved)
        return saved

    signals = {m: record("chain_"+m, chain.simulate, 6, *args)
               for m, args in chain.MODES.items()}
    readings, checks = chain.readings(signals)
    report = {}
    for arm, label in enumerate(("uniform", "walk")):
        key = record(label+"_world", world.histories, arm)
        view = record(label+"_view", reader.infer, key["examples"], readings)
        runs = {m: record(label+"_"+m, memory.simulate, view["q"], *args)
                for m, args in memory.MODES.items()}
        budgets = {m: record(label+"_"+m+"_balance", memory.balance, view["q"], runs[m], *args)
                   for m, args in memory.MODES.items()}
        health = memory.check(runs, budgets)
        plans = record(label+"_plans", reader.plan, view, runs)
        options = record(label+"_options", score.open_world, key, view)
        logs = {m: record(label+"_ask_"+m, score.ask, view["unseen"], order, options)
                for m, order in plans.items()}
        report[label] = dict(physics=health, **score.verdict(arm, options, plans, logs))
    return dict(tier="PRELIMINARY / EXPLORATORY", chains=checks, **report,
                passed=dict(sham=not report["uniform"]["search"],
                            search=report["walk"]["search"], added=report["walk"]["added"]))


def run(folder, repo, pin):
    start = time.monotonic()
    header = lock(repo, pin)
    folder.mkdir(parents=True, exist_ok=False)
    (folder/"lock.json").write_text(encode(header))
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
