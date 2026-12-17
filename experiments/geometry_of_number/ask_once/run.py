"""Run the original pulses, commit the policy choices, then ask one-bit questions."""
import argparse
from pathlib import Path
import subprocess
import time
import numpy as np

from ..living.run import digest, encode, manifest, read, trial
from ..living.study import require
from ..role_blind import probe, run as prior, study
from ..compatibility import run as x, world as source
from . import world, observer, pulse, score

MODES = {"live":(1,1), "frozen":(0,1), "fine":(1,2)}


def lock(repo, pin):
    header = x.lock(repo, pin)
    files = header["files"]
    scope = Path("experiments/geometry_of_number/ask_once")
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


def prepare(view, data):
    return observer.prepare(view, data["laws"], data["goals"], data["clues"])


def decide(plan, *traces):
    return dict(**observer.preferences(plan,*traces), **observer.decode(plan))


def summarize(folder):
    _, info = prior.sensors(folder)
    rows = []
    for seed in world.SEEDS:
        def load(k):
            return read(folder, f"{seed}_{k}")
        data,view,plan = map(load,("world","view","menu"))
        x.same(world.key(seed),data)
        require(np.array_equal(study.incidence(len(data["ids"]),data["visible"]),view["lookup"])
                and view["checks"].max() < 1e-10, "sensor")
        x.same(x.reader.predict(view["lookup"]),view)
        x.same(prepare(view,data),plan)
        row = dict(seed=seed,ready=bool(plan["ready"]) and world.recovered(data,view))
        if row["ready"]:
            traces = list(map(load,MODES))
            choices, replies = map(load,("choices","oracle"))
            x.same(decide(plan,*traces), choices)
            x.same(world.oracle(data,plan),replies)
            row["refine"] = score.numerical(plan,*traces)
            row.update(score.evaluate(data,plan,choices,replies,*traces[:2]))
        rows.append(row)
    return dict(tier="PRELIMINARY / EXPLORATORY", **info, rows=rows, pooled=score.report(rows))


def run(folder, repo, pin):
    start = time.monotonic()
    header = lock(repo, pin)
    folder.mkdir(parents=True, exist_ok=False)
    (folder/"lock.json").write_text(encode(header))
    for name, (eta, steps) in prior.MODES.items():
        trial(folder, name, probe.simulate, eta, steps)
    instruments, _ = prior.sensors(folder)
    for seed in world.SEEDS:
        def save(k, fn, *args):
            name = f"{seed}_{k}"
            trial(folder, name, fn, *args)
            return read(folder, name)
        data = save("world",world.key, seed)
        view = save("view",x.observe, len(data["ids"]),data["visible"], instruments)
        plan = save("menu",prepare,view,data)
        if not plan["ready"]:
            continue
        traces = [save(k,pulse.simulate,plan["graph"],plan["target"],*args)
                  for k,args in MODES.items()]
        save("choices",decide,plan,*traces)
        if world.recovered(data,view):
            save("oracle",world.oracle,data,plan)
    report = summarize(folder)
    (folder/"report.json").write_text(encode(report))
    (folder/"receipts.sha256").write_text(manifest(folder))
    print(encode(dict(seconds=time.monotonic()-start,passed={k:v["passed"]
                 for k,v in report["pooled"].items()})), end="")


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
