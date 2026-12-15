"""M3D-05. Record once, score from archived rows, or replay with arm order reversed."""

import argparse
import gzip
from hashlib import sha256
import json
import os
import platform
import resource
import subprocess
import time

import numpy as np
import scipy

from .adapter import HERE, ROOT, RESULTS, digest, require
from .native_atlas import FAMILIES, SEED
from .native_run import TIER, check, encode
from .transition_atlas import holdout
from .transition_states import paths_and_states
from .transition_summary import READOUTS, TARGETS, summarize

PLAN = "0ab062aec47d2971965da1974c5a99b5463fbb3c"
SOURCES = ("TRANSITION_PROTOCOL.md", "lean/Transition.lean", "transition_inputs.sha256",
           "transition_states.py", "transition_atlas.py", "transition_summary.py",
           "transition_run.py", "test_transition.py")
FOLDER = RESULTS / "transition01"


def lock():
    def git(*args):
        return subprocess.check_output(["git", *args], cwd=ROOT, text=True).strip()

    for key in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "MKL_NUM_THREADS"):
        require(os.environ.get(key) == "1", f"Set {key}=1")
    inputs = {}
    for line in (HERE / "transition_inputs.sha256").read_text().splitlines():
        expected, path = line.split()
        require(digest(ROOT / path) == expected, f"Input drift {path}")
        inputs[path] = expected
    names = [str((HERE / name).relative_to(ROOT)) for name in SOURCES]
    git("ls-files", "--error-unmatch", "--", *names, *inputs)
    require(not git("status", "--porcelain", "--", *names, *inputs), "Uncommitted study changes")
    git("diff", "--exit-code", PLAN, "HEAD", "--", *names[:3], *inputs)
    rev = git("log", "-1", "--format=%H", "--", *names)
    git("diff", "--exit-code", rev, "--", *names, *inputs)
    return dict(tier=TIER, plan=PLAN, commit=rev, tree=git("rev-parse", rev + "^{tree}"),
                inputs=inputs, sources={p: digest(ROOT / p) for p in names},
                seeds=[SEED + i for i in range(len(FAMILIES))], shuffle_seed=SEED,
                python=platform.python_version(), numpy=np.__version__, scipy=scipy.__version__,
                system=platform.system(), machine=platform.machine())


def reconstruct():
    raw = json.loads(gzip.decompress((FOLDER / "raw.json.gz").read_bytes()))
    require(raw["pre_run_bundle_sha256"] == digest(FOLDER / "lock.json"), "Different bundle")
    summary = summarize(raw)
    # Negative control for changes to the entire prediction pipeline.
    prior = json.loads(gzip.decompress((RESULTS / "readout01/raw.json.gz").read_bytes()))
    errors = []
    for fold, old in zip(raw["folds"], prior["folds"], strict=True):
        require(all(fold[k] == old[k] for k in ("family", "seed", "train", "test")), "Split drift")
        for name in READOUTS:
            key = "previous/" + name
            for rid in fold["test"]:
                y = np.array(fold["predictions"][key][rid])[..., TARGETS.index("energy")]
                errors.append(float(np.max(np.abs(y - old["predictions"][key][rid]))))
    require(max(errors) < 1e-12, "Previous-c energy replay mismatch")
    summary["previous_energy_max_abs"] = max(errors)
    return summary


def run(record):
    start = time.perf_counter()
    sealed = lock()
    if record:
        FOLDER.mkdir(exist_ok=False)
    else:
        check(FOLDER)
    files = {}

    def emit(name, obj):
        data = encode(obj)
        if name.endswith(".gz"):
            data = gzip.compress(data, compresslevel=6, mtime=0)
        if record:
            with (FOLDER / name).open("xb") as output:
                output.write(data)
        else:
            require(data == (FOLDER / name).read_bytes(), f"Replay mismatch {name}")
        files[name] = sha256(data).hexdigest()

    emit("lock.json", sealed)
    print("Locked", files["lock.json"], flush=True)
    paths, features = paths_and_states()
    header = dict(tier=TIER, pre_run_bundle_sha256=files["lock.json"])
    states = {rid: {arm: a.tolist() for arm, a in arms.items()} for rid, arms in features.items()}
    folds = []
    for family in FAMILIES:
        folds.append(holdout(paths, features, family, reverse=not record))
        print("Held out", family, flush=True)
    require(all(np.array_equal(a, states[rid][arm]) for rid, arms in features.items()
                for arm, a in arms.items()), "Scoring mutated a molecular state")
    emit("raw.json.gz", dict(**header, paths=paths, states=states, folds=folds))
    summary = reconstruct()
    require(sealed == lock(), "Study inputs changed during run")
    emit("summary.json", summary)
    if record:
        rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        emit("resources.json", dict(**header, wall_seconds=time.perf_counter() - start,
                                    peak_rss_bytes=rss if platform.system() == "Darwin" else rss * 1024,
                                    workers=1, blas_threads=1, accelerator=False,
                                    fits=sum(len(f["diagnostics"]) for f in folds),
                                    queries=sum(len(v["motion"]) for f in folds
                                                for v in f["diagnostics"].values()),
                                    predictions_per_target=sum(len(v["capped"]) for f in folds
                                                               for v in f["votes"].values()),
                                    abstentions=0))
        with (FOLDER / "receipts.sha256").open("x") as output:
            for name, checksum in files.items():
                output.write(f"{checksum}  {name}\n")
    check(FOLDER)
    print("recorded" if record else "verified", files["summary.json"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("record", "verify", "summarize"))
    action = parser.parse_args().action
    if action == "summarize":
        check(FOLDER)
        data = encode(reconstruct())
        require(data == (FOLDER / "summary.json").read_bytes(), "Summary mismatch")
        print("summary verified", sha256(data).hexdigest())
    else:
        run(action == "record")
