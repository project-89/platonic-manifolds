"""Record M3D-16 once or replay its locked results byte-for-byte on local CPU."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import gzip
from hashlib import sha256
import json
import os
import platform
import resource
import subprocess
import time

import numpy as np
import rdkit
import scipy

from .adapter import HERE, RESULTS, ROOT, digest, require
from .geometry_transfer import inputs
from .living3d_physics import extract
from .living3d_summary import summarize
from .living3d_transfer import trial
from .run import TIER, encode

PLAN = "11da5bc29da71fc05bcfe15ab62ff4ba1a6f7cee"
SOURCES = (
    "LIVING3D_PROTOCOL.md",
    "living3d_inputs.sha256",
    "lean/LivingMolecule.lean",
    "living3d_physics.py",
    "living3d_transfer.py",
    "living3d_summary.py",
    "living3d_run.py",
    "living3d_view.py",
    "test_living3d.py",
)
TASKS = [(f, d) for f in range(5) for d in range(3)]
WORKERS = 2


def lock():
    def git(*args):
        return subprocess.check_output(["git", *args], cwd=ROOT, text=True).strip()

    for key in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "MKL_NUM_THREADS"):
        require(os.environ.get(key) == "1", f"Set {key}=1")
    sources = [str((HERE / s).relative_to(ROOT)) for s in SOURCES]
    paths = []
    for manifest in ("inputs.sha256", "geometry_inputs.sha256", "living3d_inputs.sha256"):
        for line in (HERE / manifest).read_text().splitlines():
            expected, name = line.split()
            require(digest(ROOT / name) == expected, f"Input mismatch {name}")
            if name not in paths:
                paths.append(name)
    git("ls-files", "--error-unmatch", "--", *sources, *paths)
    require(not git("status", "--porcelain", "--", *sources, *paths), "Dirty study inputs")
    git("diff", "--exit-code", PLAN, "HEAD", "--", *sources[:2], *paths)
    revision = git("log", "-1", "--format=%H", "--", *sources)
    git("diff", "--exit-code", revision, "--", *sources, *paths)
    return dict(
        tier=TIER,
        plan=PLAN,
        commit=revision,
        tree=git("rev-parse", revision + "^{tree}"),
        sources={name: digest(ROOT / name) for name in sources},
        python=platform.python_version(),
        numpy=np.__version__,
        scipy=scipy.__version__,
        rdkit=rdkit.__version__,
        machine=platform.machine(),
        system=platform.system(),
    )


def read(folder, name):
    data = (folder / name).read_bytes()
    return json.loads(gzip.decompress(data) if name.endswith(".gz") else data)


def reconstruct(folder):
    bundle = digest(folder / "lock.json")
    rows = [read(folder, f"f{f}d{d}.json.gz") for f, d in TASKS]
    features = read(folder, "features.json.gz")
    require(all(r["pre_run_bundle_sha256"] == bundle for r in [*rows, features]), "Mixed bundles")
    result = summarize(read(folder, "cohort.json"), rows)
    info = features["diagnostics"]
    result.update(
        pre_run_bundle_sha256=bundle,
        scale1=info["scale1"],
        pilot_all_monotone=info["pilot_all_monotone"],
        pilot_max_dK_48v96=info["pilot_max_dK_48v96"],
        pilot_max_dG_48v96=info["pilot_max_dG_48v96"],
        min_ranks={k: min(r["ranks"][k] for r in rows) for k in rows[0]["ranks"]},
    )
    return result


def check_files(folder):
    for line in (folder / "receipts.sha256").read_text().splitlines():
        expected, name = line.split()
        require(digest(folder / name) == expected, f"Corrupt receipt {name}")


def run(folder, record, reverse=False):
    start = time.perf_counter()
    sealed = lock()
    if record:
        folder.mkdir(exist_ok=False)
    else:
        check_files(folder)
    files = {}

    def emit(name, obj):
        data = encode(obj)
        if name.endswith(".gz"):
            data = gzip.compress(data, compresslevel=6, mtime=0)
        if record:
            with (folder / name).open("xb") as f:
                f.write(data)
        else:
            require(data == (folder / name).read_bytes(), f"Replay mismatch {name}")
        files[name] = sha256(data).hexdigest()

    emit("lock.json", sealed)
    header = dict(tier=TIER, pre_run_bundle_sha256=files["lock.json"])
    print("Bundle", files["lock.json"], flush=True)
    features, nuisance, diagnostics = extract()
    emit("features.json.gz", dict(
        **header,
        diagnostics=diagnostics,
        nuisance=nuisance.tolist(),
        features={k: v.tolist() for k, v in features.items()},
    ))
    print(f"Scale-1 extracted {diagnostics['n_matched']} molecules in {time.perf_counter()-start:.1f}s, "
          f"pilot_monotone={diagnostics['pilot_all_monotone']}, "
          f"dK_48v96={diagnostics['pilot_max_dK_48v96']:.2e}", flush=True)
    data = (*inputs(), features, nuisance)
    emit("cohort.json", {**data[0], **header})

    def fit(task):
        return dict(**header, **trial(data, *task))

    def save(task, row):
        f, d = task
        emit(f"f{f}d{d}.json.gz", row)
        print(f"f{f}d{d} parity OK, {time.perf_counter()-start:.1f}s", flush=True)

    ordered = list(reversed(TASKS)) if reverse else list(TASKS)
    save(ordered[0], fit(ordered[0]))
    with ThreadPoolExecutor(max_workers=WORKERS) as pool:
        for task, row in zip(ordered[1:], pool.map(fit, ordered[1:])):
            save(task, row)

    result = reconstruct(folder)
    require(sealed == lock(), "Study changed during execution")
    emit("summary.json", result)
    if record:
        rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        emit("resources.json", dict(
            **header,
            wall_seconds=time.perf_counter() - start,
            peak_rss_bytes=rss if platform.system() == "Darwin" else rss * 1024,
            workers=WORKERS,
            blas_threads=1,
            accelerator=False,
        ))
        with (folder / "receipts.sha256").open("x") as f:
            for name in sorted(files):
                f.write(f"{files[name]}  {name}\n")
    check_files(folder)
    verdicts = {k: v["verdict"] for k, v in result["decisions"].items()}
    print("recorded" if record else "verified", verdicts, files["summary.json"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--record", metavar="NAME")
    mode.add_argument("--verify", metavar="NAME")
    mode.add_argument("--summarize", metavar="NAME")
    parser.add_argument("--reverse", action="store_true")
    args = parser.parse_args()
    name = args.record or args.verify or args.summarize
    require(name.isidentifier(), "Use a simple directory name")
    if args.summarize:
        check_files(RESULTS / name)
        summary = encode(reconstruct(RESULTS / name))
        require(summary == (RESULTS / name / "summary.json").read_bytes(), "Summary mismatch")
        print("verified", sha256(summary).hexdigest())
    else:
        run(RESULTS / name, record=args.record is not None, reverse=args.reverse)
