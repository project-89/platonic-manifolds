"""Record M3D-18 once or replay its locked results byte-for-byte on local CPU."""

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
from .reciprocal_summary import summarize
from .reciprocal_transfer import load_archived_3d_blocks, trial
from .run import TIER, encode

PLAN = "e29f828a37bc0da7dad2191c1f0338d1628280d8"
SOURCES = (
    "RECIPROCAL_PROTOCOL.md",
    "reciprocal_inputs.sha256",
    "lean/ReciprocalLattice.lean",
    "reciprocal_physics.py",
    "reciprocal_transfer.py",
    "reciprocal_summary.py",
    "reciprocal_run.py",
    "reciprocal_view.py",
    "test_reciprocal.py",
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
    for manifest in ("inputs.sha256", "geometry_inputs.sha256",
                     "living3d_inputs.sha256", "schur3d_inputs.sha256",
                     "reciprocal_inputs.sha256"):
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


def check_m3d17_parity(result):
    """Verify exact aggregate parity of live_2d, fixed_2d, and schur_live_2d_{3d,graph} vs M3D-17."""
    m17 = json.loads((RESULTS / "schur3d01/summary.json").read_bytes())
    pairs = (
        ("live_2d", "live_2d"),
        ("fixed_2d", "fixed_2d"),
        ("schur_live_2d_3d", "schur_safe_3d"),
        ("schur_live_2d_graph", "schur_safe_graph"),
    )
    for new_k, old_k in pairs:
        for pool in ("available", "fixed_labels"):
            require(abs(result["classes"][new_k][pool] - m17["classes"][old_k][pool]) < 1e-12,
                    f"M3D-17 class parity mismatch ({new_k}/{pool})")
        for tgt in ("qwen", "zeronn"):
            for metric in ("top1", "top10", "cosine", "swaps", "strict_top10"):
                v_new = result["scores"][new_k][tgt][metric]
                v_old = m17["scores"][old_k][tgt][metric]
                require(abs(v_new - v_old) < 1e-12,
                        f"M3D-17 score parity mismatch ({new_k}/{tgt}/{metric})")


def reconstruct(folder):
    bundle = digest(folder / "lock.json")
    rows = [read(folder, f"f{f}d{d}.json.gz") for f, d in TASKS]
    require(all(r["pre_run_bundle_sha256"] == bundle for r in rows), "Mixed bundles")
    result = summarize(read(folder, "cohort.json"), rows)
    check_m3d17_parity(result)
    result.update(
        pre_run_bundle_sha256=bundle,
        m3d17_parity=True,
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
    t_load0 = time.perf_counter()
    feats3d, nuisance = load_archived_3d_blocks()
    data = (*inputs(), feats3d, nuisance)
    load_seconds = time.perf_counter() - t_load0
    emit("cohort.json", {**data[0], **header})

    def fit(task):
        return dict(**header, **trial(data, *task))

    def save(task, row):
        f, d = task
        emit(f"f{f}d{d}.json.gz", row)
        eq = row["diagnostics"]["env"]["q"]["recip_live"]
        ep = row["diagnostics"]["env"]["p"]["recip_live"]
        print(f"f{f}d{d} parity OK (Q: dF={eq['dF_total']:+.1f} cert={eq['certified']} | "
              f"P: dF={ep['dF_total']:+.1f} cert={ep['certified']}), "
              f"{time.perf_counter()-start:.1f}s", flush=True)

    t_sp0 = time.perf_counter()
    ordered = list(reversed(TASKS)) if reverse else list(TASKS)
    save(ordered[0], fit(ordered[0]))
    with ThreadPoolExecutor(max_workers=WORKERS) as pool:
        for task, row in zip(ordered[1:], pool.map(fit, ordered[1:])):
            save(task, row)
    splits_seconds = time.perf_counter() - t_sp0

    result = reconstruct(folder)
    require(sealed == lock(), "Study changed during execution")
    emit("summary.json", result)
    if record:
        rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        emit("resources.json", dict(
            **header,
            load_seconds=load_seconds,
            splits_seconds=splits_seconds,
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
