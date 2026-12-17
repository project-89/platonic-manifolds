"""R-X3b protocol. Keep the two old diagnostic cases separate from all new masks."""
import argparse
from pathlib import Path
import subprocess
import time
import numpy as np

from ..living.run import digest, encode, manifest, read, trial
from ..living.study import require
from ..role_blind import probe, run as prior, study as groups
from ..compatibility import run as x, world as source
from ..ask_once import world, pulse, score, run as old
from . import study

PARENT = "5158a9f19761e30d711984e3324f69cce812cc3f"
OLD = (103104,103107)
FRESH = tuple(range(104101,104109))


def lock(repo, pin):
    header = old.lock(repo,pin)
    files = header["files"]
    changes = subprocess.check_output(["git","-C",str(repo),"diff","--name-only",PARENT,pin,
                                       "--",*sorted(files)])
    require(not changes.strip(),"prior changed")
    scope = Path("experiments/geometry_of_number/ask_closure")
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


def key(seed):
    data = world.key(seed)
    if seed in FRESH:
        data["visible"], _ = source.split(source.make(seed),"ordinary2")
    return data


def plan(view, passes, data):
    if passes["conflict"]:
        return dict(ready=np.array(0))
    return old.prepare(study.apply(view,passes),data)


def summarize(folder):
    _, info = prior.sensors(folder)
    rows = []
    for seed in OLD+FRESH:
        def load(k):
            return read(folder, f"{seed}_{k}")
        data,view,passes,menu = map(load,("world","view","closure","menu"))
        x.same(key(seed),data)
        require(np.array_equal(groups.incidence(len(data["ids"]),data["visible"]),view["lookup"])
                and view["checks"].max() < 1e-10, "sensor")
        x.same(x.reader.predict(view["lookup"]),view)
        x.same(study.closure(view),passes)
        x.same(plan(view,passes,data),menu)
        row = dict(seed=seed,ready=bool(menu["ready"]) and world.recovered(data,study.apply(view,passes)),
                   paths=bool(old.prepare(view,data)["ready"]) and world.recovered(data,view),
                   missing=(passes["history"]<0).sum(axis=(1,2)).tolist(), conflict=bool(passes["conflict"]))
        if row["ready"]:
            traces = list(map(load,old.MODES))
            choices, replies = map(load,("choices","oracle"))
            x.same(study.decisions(menu,*traces),choices)
            x.same(world.oracle(data,menu),replies)
            row["refine"] = score.numerical(menu,*traces)
            row.update(score.evaluate(data,menu,choices,replies,*traces[:2]))
            if seed in FRESH:
                opposite = load("reverse")
                x.same(study.reverse(menu),opposite)
                flipped = [load("reverse_"+k) for k in old.MODES]
                changed = load("changed")
                x.same(study.decisions(opposite,*flipped),changed)
                row["flip_refine"] = score.numerical(opposite,*flipped)
                row["wording"] = study.wording(menu,choices,opposite,changed,replies)
        rows.append(row)
    fresh = rows[len(OLD):]
    return dict(tier="PRELIMINARY / EXPLORATORY", **info, old=rows[:len(OLD)], fresh=fresh,
                primary=study.results(fresh))


def run(folder, repo, pin):
    start = time.monotonic()
    header = lock(repo, pin)
    folder.mkdir(parents=True, exist_ok=False)
    (folder/"lock.json").write_text(encode(header))
    for name, (eta, steps) in prior.MODES.items():
        trial(folder, name, probe.simulate, eta, steps)
    instruments, _ = prior.sensors(folder)
    for seed in OLD+FRESH:
        def save(k, fn, *args):
            name = f"{seed}_{k}"
            trial(folder, name, fn, *args)
            return read(folder, name)
        def simulate(prefix, given):
            return [save(prefix+k,pulse.simulate,given["graph"],given["target"],*args)
                    for k,args in old.MODES.items()]
        data = save("world",key,seed)
        view = save("view",x.observe,len(data["ids"]),data["visible"],instruments)
        passes = save("closure",study.closure,view)
        menu = save("menu",plan,view,passes,data)
        if not menu["ready"]:
            continue
        save("choices",study.decisions,menu,*simulate("",menu))
        if seed in FRESH:
            other = save("reverse",study.reverse,menu)
            save("changed",study.decisions,other,*simulate("reverse_",other))
        if world.recovered(data,study.apply(view,passes)):
            save("oracle",world.oracle,data,menu)
    report = summarize(folder)
    (folder/"report.json").write_text(encode(report))
    (folder/"receipts.sha256").write_text(manifest(folder))
    print(encode(dict(seconds=time.monotonic()-start,passed=report["primary"]["passed"])), end="")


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
