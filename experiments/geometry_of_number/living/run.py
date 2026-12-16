"""Execute a committed source archive or verify its saved trial data."""
import argparse
import hashlib
import json
from pathlib import Path
import platform
import resource
import subprocess
import sys
import time

import numpy as np
import scipy

from . import evaluate, free, study
from .study import require
from .worlds import make_world

HERE = Path(__file__).resolve().parent
SCOPE = Path("experiments/geometry_of_number/living")


def encode(obj):
    return json.dumps(obj, indent=2, sort_keys=True, allow_nan=False) + "\n"


def digest(data):
    return hashlib.sha256(data).hexdigest()


def lock(repo, commit):
    """Require an exact archive of the code at the pre-run revision."""
    def git(*args):
        return subprocess.check_output(["git", "-C", str(repo), *args])
    require(git("rev-parse", commit+"^{commit}").decode().strip() == commit, "Use full source ID")
    names = git("ls-tree", "--name-only", "-r", commit, str(SCOPE)).decode().splitlines()
    archived = [str(SCOPE/path.relative_to(HERE)) for path in HERE.rglob("*") if path.is_file()]
    require(sorted(archived) == sorted(names), "Execute a clean git archive of the study directory")
    hashes = {}
    for name in names:
        data = git("show", commit+":"+name)
        require(data == (HERE/Path(name).relative_to(SCOPE)).read_bytes(), name)
        hashes[name] = digest(data)
    require(str(SCOPE/"PROTOCOL.md") in hashes, "Protocol missing")
    return dict(commit=commit, files=hashes, pre_run_bundle_sha256=digest(encode(hashes).encode()),
                python=platform.python_version(), numpy=np.__version__, scipy=scipy.__version__,
                platform=sys.platform, machine=platform.machine(), cases=study.CASES,
                free=free.FREE_CASES, symmetry=study.SYMMETRY, eps=study.EPS)


def panel_name(seed, m):
    return f"probe_{seed}_{m}"


def trial(folder, name, fn, *args):
    with (folder/(name+".npz")).open("xb") as handle:
        np.savez_compressed(handle, **fn(*args))


def read(folder, name):
    with np.load(folder/(name+".npz"), allow_pickle=False) as data:
        result = dict(data)
    require(all(np.isfinite(arr).all() for arr in result.values()), "Nonfinite trial")
    return result


def calibration(folder):
    paired = {str(p): evaluate.sym_summary(read(folder, f"sym_{p}")) for p, _ in study.SYMMETRY}
    probes = {k: evaluate.probe_summary(read(folder, k), True) for k in study.CALIBRATIONS}
    return dict(symmetry=paired, fixtures=probes,
                passed=all(v["pass"] for v in [*paired.values(), *probes.values()]))


def summary(folder):
    cal = calibration(folder)
    panels, groups = [], {}
    for caps, seed, m, h in study.CASES:
        name = panel_name(seed, m)
        raw = read(folder, name)
        expected = make_world(caps, seed, m, h)
        for key, arr in expected.items():
            require(np.array_equal(raw[key], arr), f"split {name} {key}")
        a, b, c = np.vstack([raw["train"], raw["test"]]).T
        key = raw["key"]
        require(np.array_equal(key[a]+key[b], key[c]), "Wrong products")
        item = dict(id=name, seed=seed, n=len(key), m=m, h=h,
                    split_sha256=digest(raw["train"].tobytes()+raw["test"].tobytes()),
                    readout=evaluate.probe_summary(raw))
        panels.append(item)
        groups.setdefault(f"{len(key)}_{m}", []).append(item)
    free_cases = {str(p): free.free_summary(read(folder, f"free_{p}")) for p, _ in free.FREE_CASES}
    means = {name: evaluate.aggregate(group) for name, group in sorted(groups.items())}
    dense = [rec for rec in panels if rec["m"] == 2*rec["n"]]
    primary = evaluate.aggregate(dense)
    instrument = cal["passed"] and all(group["passed"] for group in means.values())
    free_ok = all(arm["min_capital_step"] >= -1e-9 for trial in free_cases.values()
                  for arm in trial["arms"].values())
    def clears(group):
        end = group["times"][-1]
        live = end["live"]["accuracy"]
        return live >= .8 and live >= max(
            group["roles"]["accuracy"], end["shuffled"]["accuracy"], end["cosine"]["accuracy"]) + .2
    primary_names = {f"{rec['n']}_{rec['m']}" for rec in dense}
    require(len(primary_names) == len(study.BOXES), "Missing dense condition")
    transfer = all(clears(means[name]) for name in sorted(primary_names))
    return dict(tier="PRELIMINARY / EXPLORATORY", calibration=cal, panels=panels,
                groups=means, dense_primary=primary, free=free_cases,
                decision=dict(instrument=instrument, free_checkpoint_balance=free_ok,
                              dense_transfer=transfer if instrument else None))


def manifest(folder):
    return "".join(f"{digest(p.read_bytes())}  {p.name}\n"
                   for p in sorted(folder.iterdir()) if p.suffix in (".npz", ".json"))


def run(folder, repo, commit):
    start = time.perf_counter()
    header = lock(repo, commit)
    folder.mkdir(parents=True, exist_ok=False)
    (folder/"lock.json").write_text(encode(header))
    for p, seed in study.SYMMETRY:
        trial(folder, f"sym_{p}", study.symmetry, p, seed)
    for kind in study.CALIBRATIONS:
        trial(folder, kind, study.calibrate, kind)
    cal = calibration(folder)
    (folder/"calibration.json").write_text(encode(cal))
    require(cal["passed"], "Stop after calibration. Preserve checkpoint arrays.")
    for caps, seed, m, h in study.CASES:
        trial(folder, panel_name(seed, m), study.panel, caps, seed, m, h)
    for p, seed in free.FREE_CASES:
        trial(folder, f"free_{p}", free.free_run, p, seed)
    result = summary(folder)
    (folder/"report.json").write_text(encode(result))
    (folder/"receipts.sha256").write_text(manifest(folder))
    print(encode(dict(seconds=time.perf_counter()-start,
                      maxrss_native=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
                      platform=sys.platform, decision=result["decision"])), end="")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("folder", type=Path)
    ap.add_argument("--check", action="store_true")
    ap.add_argument("--repo", type=Path)
    ap.add_argument("--commit")
    opts = ap.parse_args()
    folder = opts.folder
    if opts.check:
        require((folder/"receipts.sha256").read_text() == manifest(folder), "Checksum mismatch")
        require((folder/"calibration.json").read_text() == encode(calibration(folder)), "Calibration")
        require((folder/"report.json").read_text() == encode(summary(folder)), "Report")
        print("PASS trial recomputation and receipts")
    else:
        require(opts.repo and opts.commit, "Specify --repo and --commit")
        run(folder, opts.repo, opts.commit)
