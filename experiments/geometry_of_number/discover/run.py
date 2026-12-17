"""Clean-source R-X4 execution or rescore from compressed trace archives."""
import argparse
from pathlib import Path
import subprocess
import time
import numpy as np

from ..living.run import digest, encode, manifest, read, trial
from ..living.study import require
from ..role_blind import probe, run as prior, study as groups
from ..compatibility import run as x
from ..ask_once import world as old
from ..ask_closure import study as close
from . import observer, pulse, score, world

MODES = {"live": (1, 1), "frozen": (0, 1), "fine": (1, 2)}
SCOPES = ("ask_once", "ask_closure", "discover")


def lock(repo, pin):
    header = x.lock(repo, pin)
    files = header["files"]
    for directory in SCOPES:
        scope = Path("experiments/geometry_of_number") / directory
        names = subprocess.check_output(["git", "-C", str(repo), "ls-tree", "--name-only",
                                         "-r", pin, "--", str(scope)]).decode().splitlines()
        root = prior.ROOT
        require(sorted(str(p.relative_to(root)) for p in (root/scope).rglob("*") if p.is_file())
                == names and str(scope/"PROTOCOL.md") in names, "study inventory")
        for name in names:
            data = (root/name).read_bytes()
            require(data == subprocess.check_output(["git", "-C", str(repo), "show",
                                                    pin+":"+name]), name)
            files[name] = digest(data)
    header["pre_run_bundle_sha256"] = digest(encode(files).encode())
    return header


def prepare(view, passes, data):
    return observer.prepare(close.apply(view, passes), passes["conflict"],
                            data["goals"], data["clues"], data["labels"])


def process(folder, create):
    def record(name, fn, *args):
        if create:
            trial(folder, name, fn, *args)
        saved = read(folder, name)
        if not create and fn not in (pulse.simulate, x.observe):
            x.same(fn(*args), saved)
        return saved

    sensors, info = prior.sensors(folder)
    inputs, plans, rows = {}, {}, []
    for seed in world.SEEDS:
        data = record(f"{seed}_world", world.key, seed)
        view = record(f"{seed}_view", x.observe, 255, data["visible"], sensors)
        require(np.array_equal(groups.incidence(255, data["visible"]), view["lookup"])
                and view["checks"].max() < 1e-10, "sensor")
        x.same(x.reader.predict(view["lookup"]), view)
        passes = record(f"{seed}_closure", close.closure, view)
        plans[seed] = record(f"{seed}_plan", prepare, view, passes, data)
        inputs[seed] = (data, view, passes)
    indices, groups_by_size = observer.probes(plans)
    traces = {}
    for n, batch in groups_by_size.items():
        graph = record(f"graph_{n}", lambda: batch)
        traces[n] = {m: record(f"pulse_{n}_{m}", pulse.simulate, graph["laws"],
                               graph["targets"], *options) for m, options in MODES.items()}
    refinement = score.numerical(traces)
    decisions = {}
    for seed, address in indices.items():
        index = record(f"{seed}_index", lambda: {"address": address})
        decisions[seed] = record(f"{seed}_choices", observer.decide, plans[seed],
                                 index["address"], traces)
    # No hypothetical membership reply is opened until all decisions are recorded.
    for seed in world.SEEDS:
        data, view, passes = inputs[seed]
        ready = bool(plans[seed]["ready"] and old.recovered(data, close.apply(view, passes)))
        row = dict(seed=seed, ready=ready, conflict=bool(passes["conflict"]),
                   missing=(passes["history"] < 0).sum(axis=(1, 2)).tolist())
        if ready:
            answers = record(f"{seed}_oracle", world.oracle, data, plans[seed])
            row["results"] = score.evaluate(plans[seed], decisions[seed], answers)
        rows.append(row)
    return dict(tier="PRELIMINARY / EXPLORATORY", **info, pulse_refinement=refinement,
                graph_counts={str(n): len(v["targets"]) for n, v in groups_by_size.items()},
                rows=rows, summary=score.combine(rows, len(world.SEEDS)))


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
    print(encode(dict(seconds=time.monotonic()-start, complete=report["summary"]["complete"],
                      passed={k: v["passed"] for k, v in report["summary"]["families"].items()})))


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
