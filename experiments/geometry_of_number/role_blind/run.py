"""Locked role-erasure test and raw-row rescore. Run only from the archived design."""
from pathlib import Path
import argparse
import platform
import subprocess
import time

import numpy as np
import scipy

from ..living.run import encode, digest, manifest, trial, read
from ..living.study import require
from . import probe, study as s

ROOT = Path(__file__).resolve().parents[3]
HERE = Path("experiments/geometry_of_number/role_blind")
ARMS = ("live", "fine", "frozen", "direct", "pair")
MODES = {"live": (1, 64), "fine": (1, 128), "frozen": (0, 64)}


def lock(repo, pin):
    def git(*args):
        return subprocess.check_output(["git", "-C", str(repo), *args])
    require(git("rev-parse", pin+"^{commit}").decode().strip() == pin, "source commit")
    scopes = (HERE, HERE.parent/"living")
    files = git("ls-tree", "--name-only", "-r", pin, "--", *scopes).decode().splitlines()
    local = [str(p.relative_to(ROOT)) for scope in scopes for p in (ROOT/scope).rglob("*") if p.is_file()]
    require(sorted(files) == sorted(local), "source inventory")
    hashes = {}
    for name in files:
        b = (ROOT/name).read_bytes()
        require(git("show", pin+":"+name) == b, "source mismatch "+name)
        hashes[name] = digest(b)
    return dict(source=pin, files=hashes, pre_run_bundle_sha256=digest(encode(hashes).encode()),
                python=platform.python_version(), system=platform.system(), machine=platform.machine(),
                numpy=np.__version__, scipy=scipy.__version__)


def sensors(folder):
    raw = {k: read(folder,k) for k in MODES}
    gains = {k: probe.signal(v,k != "frozen") for k,v in raw.items()}
    diff = float(np.max(np.abs(raw["fine"]["states"][-1]-raw["live"]["states"][-1])))
    diff = max(diff, float(np.max(np.abs(raw["fine"]["force"]-raw["live"]["force"]))),
               abs(gains["fine"]["mixed"]-gains["live"]["mixed"]))
    require(diff < 1e-7, "refinement")
    return {k:(raw[k]["force"],gains[k]) for k in MODES}, dict(sensors=gains, refinement=diff)


def score(pred, key, use):
    indexes = np.triu(use, 1)
    a, t = pred[indexes], key[indexes]
    return dict(total=len(t), correct=int(((a == t) & (a >= 0)).sum()),
                wrong=int(((a != t) & (a >= 0)).sum()), abstain=int((a < 0).sum()))


def row(data, job, budget):
    n = len(data["ids"])
    visible = s.incidence(n, job["events"])
    truth = s.incidence(n, data["events"])
    held = data["events"][len(data["events"])*3//4:] if budget else job["old"]
    test = s.incidence(n, held)
    require(np.all(visible[test >= 0] == -1) and np.all(test[test >= 0] == truth[test >= 0]),
            "test pair leakage")
    require(np.array_equal(visible, job["lookup"]), "training fidelity")
    if budget:
        require(np.array_equal(s.canonical(data["events"][:len(data["events"])*budget//4]),
                               job["events"]), "mask")
    groups = {"held": test >= 0, "invalid": truth < 0,
              "other": (truth >= 0) & (test < 0) & (visible < 0)}
    result = dict(visible=len(job["events"]), votes=int(np.triu(job["votes"]*(test >= 0),1).sum()),
                  superposition=max(float(job[k+"_checks"].max()) for k in MODES))
    for group, subset in groups.items():
        result[group] = {k:score(job[k], truth, subset) for k in ARMS}
    if not budget:
        alternate = s.incidence(n, np.vstack((job["events"], job["new"])))
        require(np.array_equal(alternate >= 0, truth >= 0) and (alternate != truth).sum() == 24,
                "different hidden completion")
        result["alternate"] = {k:score(job[k], alternate, test >= 0) for k in ARMS}
    return result


def summarize(folder):
    _, report = sensors(folder)
    rows, trades = [], []
    for dim in s.DIMS:
        for seed in s.SEEDS:
            name = f"d{dim}_{seed}"
            data = read(folder, name)
            require(all(np.array_equal(data[k], v) for k,v in s.world(dim,seed).items()), "design")
            require(np.array_equal(s.new_root(data["ids"], data["roles"]), data["outputs"]), "roots")
            for budget in s.BUDGETS:
                rows.append(dict(dim=dim, seed=seed, budget=budget,
                                 **row(data, read(folder, name+f"_{budget}"), budget)))
            if seed == s.SEEDS[0]:
                trades.append(dict(dim=dim, seed=seed, **row(data, read(folder, name+"_trade"), 0)))
    totals = {}
    for dim in s.DIMS:
        for budget in s.BUDGETS:
            group = [r for r in rows if r["dim"] == dim and r["budget"] == budget]
            totals[f"{dim}_{budget}"] = {
                sub: {arm: {k: sum(r[sub][arm][k] for r in group)
                            for k in ("total", "correct", "wrong", "abstain")} for arm in ARMS}
                for sub in ("held", "invalid", "other")}
    primary = [r["held"] for r in rows if r["dim"] == 7 and r["budget"] == 3]
    require(len(primary) == len(s.SEEDS), "primary masks")
    ok = all(10*t["live"]["correct"] >= 9*t["live"]["total"] and not t["live"]["wrong"] and
             5*(t["live"]["correct"]-t["pair"]["correct"]) >= t["live"]["total"] for t in primary)
    living = all(t["live"]["correct"] > max(t[k]["correct"] for k in ("direct","frozen")) for t in primary)
    general = all(not r["invalid"]["live"]["wrong"] for r in rows)
    return dict(tier="PRELIMINARY / EXPLORATORY", **report, rows=rows, trades=trades, totals=totals,
                passed=dict(conditional_completion=ok, adaptive_gain=living, general_validity=general))


def run(folder, repo, pin):
    start = time.perf_counter()
    header = lock(repo, pin)
    folder.mkdir(parents=True, exist_ok=False)
    (folder/"lock.json").write_text(encode(header))
    for mode, (eta, steps) in MODES.items():
        trial(folder, mode, probe.simulate, eta, steps)
    instruments, _ = sensors(folder)
    for dim in s.DIMS:
        for seed in s.SEEDS:
            name = f"d{dim}_{seed}"
            data = s.world(dim, seed)
            data["outputs"] = s.new_root(data["ids"],data["roles"])
            trial(folder,name,lambda: data)
            for budget in s.BUDGETS:
                trial(folder,name+f"_{budget}",s.mask,data,budget,instruments)
            if seed == s.SEEDS[0]:
                trial(folder,name+"_trade",s.mask,data,0,instruments)
    result = summarize(folder)
    (folder/"report.json").write_text(encode(result))
    (folder/"receipts.sha256").write_text(manifest(folder))
    print(encode(dict(seconds=time.perf_counter()-start, passed=result["passed"])))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("folder", type=Path)
    ap.add_argument("--pin")
    ap.add_argument("--repo", type=Path)
    ap.add_argument("--check", action="store_true")
    args = ap.parse_args()
    if args.check:
        require(manifest(args.folder) == (args.folder/"receipts.sha256").read_text(), "digests")
        require(encode(summarize(args.folder)) == (args.folder/"report.json").read_text(), "summary")
        print("PASS raw rows and manifest")
    else:
        require(args.pin and args.repo, "specify repository and lock")
        run(args.folder, args.repo, args.pin)
