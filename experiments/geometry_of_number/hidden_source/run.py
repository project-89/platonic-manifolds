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
from ..exception.run import lock as earlier
from ..unknown_rules import chain
from ..exception import memory, score as old
from . import reader, reference, score, world


def lock(repo, pin):
    header = earlier(repo, pin)
    files = header["files"]
    scope = Path("experiments/geometry_of_number/hidden_source")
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


def process(folder, create, weak=False):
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
    n, start, base = (240, 110101, 1.5) if weak else (360, 109101, 4.)
    key = record("world", world.histories, n, start, base)
    summary = experiment(key["examples"], readings, record, base)
    plans, labels, view, benchmark, health = summary
    # Only the scorer can supply the true source to the privileged comparator.
    worlds = record("answers", world.open_key, key, view, benchmark, base)
    return evaluate(worlds, plans, labels, view, benchmark, health, checks, record)


def experiment(examples, readings, record, base=4.):
    keys = record("keys", reader.keys, len(examples))
    ordered = record("ordered", reader.infer, examples, readings)
    permuted = np.take_along_axis(examples, keys["shuffle"][:, :, None], axis=1)
    shuffled = record("shuffled_view", reader.infer, permuted, readings)
    require(np.array_equal(ordered["unseen"], shuffled["unseen"]), "same examples")

    def bank(label, inputs):
        traces, budgets = {}, {}
        for name, data in inputs.items():
            args = memory.MODES[name if name in ("fine", "frozen") else "live"]
            traces[name] = record(label+"_"+name, memory.simulate, data, *args)
            budgets[name] = record(label+"_"+name+"_energy", memory.balance,
                                   data, traces[name], *args)
        return traces, memory.check(traces, budgets)

    channels = {m: ordered["signals"] for m in ("live", "frozen", "fine")}
    channels["shuffled"] = shuffled["signals"]
    sensors, first = bank("preference", channels)
    profile = record("profiles", reader.profiles, ordered, sensors)
    labels = record("directions", reader.classify, ordered, profile)
    drive = record("shares", reader.drives, ordered, shuffled, profile)
    inputs = {m: drive[m] for m in ("live", "frozen", "fine", "shuffled", "transfer")}
    inputs["count_bank"] = drive["count"]
    banks, second = bank("candidate", inputs)
    plans = record("requests", reader.plan, banks, drive, keys)
    benchmark = record("exact", reference.exact, ordered, keys["tie"], base)
    return (plans, labels, ordered, benchmark, dict(preference=first, candidate=second))


def evaluate(worlds, saved_plans, labels, view, benchmark, health, checks, record):
    plans = dict(saved_plans, **{m: benchmark[m] for m in ("mixture", "near", "far")})
    plans["privileged"] = np.lexsort((reader.keys(len(worlds["source"]))["tie"], -worlds["posterior"]), axis=1)
    costs = {}
    for m, order in plans.items():
        log = record("ask_"+m, old.ask, view["unseen"], order, worlds)
        costs[m] = record("cost_"+m, score.measure, log, worlds, benchmark)
    price = record("information", reference.information, benchmark)
    return dict(tier="PRELIMINARY / EXPLORATORY", chains=checks, physics=health,
                information={k: float(v.mean()) for k, v in price.items()},
                **score.summarize(worlds, benchmark, plans, labels, costs))


def run(folder, repo, pin, weak):
    start = time.monotonic()
    header = lock(repo, pin)
    if weak:
        header["variant"] = "weak"
    folder.mkdir(parents=True, exist_ok=False)
    (folder/"lock.json").write_text(encode(header))
    report = process(folder, True, weak)
    (folder/"report.json").write_text(encode(report))
    (folder/"receipts.sha256").write_text(manifest(folder))
    print(encode(dict(seconds=time.monotonic()-start, peak_rss_native=resource.getrusage(
        resource.RUSAGE_SELF).ru_maxrss, passed=report["passed"])), end="")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("folder", type=Path)
    ap.add_argument("--weak", action="store_true")
    ap.add_argument("--check", action="store_true")
    ap.add_argument("--repo", type=Path)
    ap.add_argument("--pin")
    args = ap.parse_args()
    if args.check:
        require(manifest(args.folder) == (args.folder/"receipts.sha256").read_text(), "manifest")
        require(encode(process(args.folder, False, args.weak)) == (args.folder/"report.json").read_text(),
                "rescore")
        print("PASS raw rows and manifest")
    else:
        require(args.pin and args.repo, "source lock required")
        run(args.folder, args.repo, args.pin, args.weak)
