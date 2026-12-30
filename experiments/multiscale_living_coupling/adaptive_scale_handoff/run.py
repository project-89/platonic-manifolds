"""Deterministic runner, archive writer, and bit-exact replay verifier for Experiment MS-1 (adaptive_scale_handoff)."""
from __future__ import annotations

import os

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("NUMEXPR_NUM_THREADS", "1")

import argparse
from concurrent.futures import ProcessPoolExecutor
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import time
from typing import Dict, List, Tuple

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[3]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from experiments.multiscale_living_coupling.adaptive_scale_handoff.physics import (
    run_gate1_ode_trajectory,
    run_gate1_spot_checks,
    run_gate2_world,
    run_gate3_world,
    run_gate4_world,
)
from experiments.multiscale_living_coupling.adaptive_scale_handoff.score import score_experiment
from experiments.multiscale_living_coupling.adaptive_scale_handoff.worlds import (
    get_split_specs,
    verify_split_disjointness,
)

RESULTS_DIR = REPO_ROOT / "results" / "multiscale_living_coupling" / "adaptive_scale_handoff"

BUNDLE_FILES: Tuple[str, ...] = (
    "experiments/multiscale_living_coupling/adaptive_scale_handoff/PROTOCOL.md",
    "experiments/multiscale_living_coupling/adaptive_scale_handoff/REPLAY.md",
    "experiments/multiscale_living_coupling/adaptive_scale_handoff/__init__.py",
    "experiments/multiscale_living_coupling/adaptive_scale_handoff/physics.py",
    "experiments/multiscale_living_coupling/adaptive_scale_handoff/run.py",
    "experiments/multiscale_living_coupling/adaptive_scale_handoff/score.py",
    "experiments/multiscale_living_coupling/adaptive_scale_handoff/test_adaptive_scale_handoff.py",
    "experiments/multiscale_living_coupling/adaptive_scale_handoff/worlds.py",
    "experiments/multiscale_living_coupling/adaptive_scale_handoff_proof/AdaptiveScaleHandoff.lean",
    "experiments/multiscale_living_coupling/adaptive_scale_handoff_proof/README.md",
    "experiments/multiscale_living_coupling/adaptive_scale_handoff_proof/check.py",
    "experiments/multiscale_living_coupling/adaptive_scale_handoff_proof/receipt.json",
)


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_file(path: Path) -> str:
    return sha256_bytes(path.read_bytes())


def compute_bundle_digest() -> Tuple[str, Dict[str, str]]:
    per_file: Dict[str, str] = {}
    h = hashlib.sha256()
    for rel in sorted(BUNDLE_FILES):
        p = REPO_ROOT / rel
        digest = sha256_file(p)
        per_file[rel] = digest
        h.update(f"{digest}  {rel}\n".encode("utf-8"))
    return h.hexdigest(), per_file


def _check_clean_git_for_confirm() -> None:
    res = subprocess.run(
        ["git", "-C", str(REPO_ROOT), "status", "--porcelain"],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        check=True,
    )
    if res.stdout.strip():
        raise RuntimeError(
            "Refusing --confirm on dirty git working tree; commit PIN cleanly first:\n" + res.stdout
        )


def _worker_dispatch(task: Tuple[str, object]) -> Tuple[Dict[str, object], Dict[str, np.ndarray]]:
    kind, spec = task
    if kind == "gate2":
        return run_gate2_world(spec)  # type: ignore[arg-type]
    if kind == "gate3":
        return run_gate3_world(spec)  # type: ignore[arg-type]
    if kind == "gate4":
        return run_gate4_world(spec)  # type: ignore[arg-type]
    raise ValueError(f"Unknown task kind: {kind!r}")


def execute_split(split: str, workers: int) -> Tuple[Dict[str, object], List[Dict[str, object]], Dict[str, np.ndarray]]:
    verify_split_disjointness()
    specs = get_split_specs(split)
    spot = run_gate1_spot_checks()
    ode_scales = [run_gate1_ode_trajectory(s) for s in specs["g1_ode"]]  # type: ignore[iterable]

    tasks: List[Tuple[str, object]] = []
    for s in specs["g2_worlds"]:  # type: ignore[iterable]
        tasks.append(("gate2", s))
    for s in specs["g3_worlds"]:  # type: ignore[iterable]
        tasks.append(("gate3", s))
    for s in specs["g4_worlds"]:  # type: ignore[iterable]
        tasks.append(("gate4", s))

    if workers > 1:
        with ProcessPoolExecutor(max_workers=workers) as ex:
            results = list(ex.map(_worker_dispatch, tasks))
    else:
        results = [_worker_dispatch(t) for t in tasks]

    rows: List[Dict[str, object]] = []
    raw_arrays: Dict[str, np.ndarray] = {}
    for row, arrs in results:
        rows.append(row)
        raw_arrays.update(arrs)

    summary = score_experiment(split, spot, ode_scales, rows)
    bundle_sha, bundle_map = compute_bundle_digest()
    summary["pre_run_bundle_sha256"] = bundle_sha
    summary["bundle_files_sha256"] = bundle_map
    summary["evidence_tier"] = (
        "PRELIMINARY / EXPLORATORY (pre-audit confirmatory archive)"
        if split == "SEALED_CONFIRM"
        else "PRELIMINARY / EXPLORATORY (DEV_SMOKE)"
    )
    return summary, rows, raw_arrays


def write_deterministic_archive(
    out_dir: Path,
    summary: Dict[str, object],
    rows: List[Dict[str, object]],
    raw_arrays: Dict[str, np.ndarray],
) -> Dict[str, str]:
    out_dir.mkdir(parents=True, exist_ok=True)
    summary_path = out_dir / "summary.json"
    jsonl_path = out_dir / "per_world.jsonl"
    npz_path = out_dir / "raw_arrays.npz"
    sha_path = out_dir / "receipts.sha256"

    summary_path.write_text(
        json.dumps(summary, indent=2, sort_keys=True, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    with jsonl_path.open("w", encoding="utf-8") as fh:
        for row in rows:
            fh.write(json.dumps(row, sort_keys=True, allow_nan=False) + "\n")

    # Deterministic sorted uncompressed .npz with fixed ZIP timestamp via zipfile
    import io
    import zipfile

    with zipfile.ZipFile(npz_path, mode="w", compression=zipfile.ZIP_STORED) as zf:
        for key in sorted(raw_arrays.keys()):
            arr = np.ascontiguousarray(raw_arrays[key], dtype=np.float64)
            if not np.all(np.isfinite(arr)):
                raise ValueError(f"Non-finite value in array {key}")
            buf = io.BytesIO()
            np.save(buf, arr, allow_pickle=False)
            zi = zipfile.ZipInfo(filename=f"{key}.npy", date_time=(1980, 1, 1, 0, 0, 0))
            zi.compress_type = zipfile.ZIP_STORED
            zf.writestr(zi, buf.getvalue())

    digests = {
        "per_world.jsonl": sha256_file(jsonl_path),
        "raw_arrays.npz": sha256_file(npz_path),
        "summary.json": sha256_file(summary_path),
    }
    sha_lines = [f"{digests[name]}  {name}\n" for name in sorted(digests.keys())]
    sha_path.write_text("".join(sha_lines), encoding="utf-8")
    digests["receipts.sha256"] = sha256_file(sha_path)
    return digests


def main() -> None:
    p = argparse.ArgumentParser(description="Experiment MS-1: Bidirectional Living Adaptive Scale-Coupling")
    mode = p.add_mutually_exclusive_group(required=True)
    mode.add_argument("--print-bundle-sha", action="store_true")
    mode.add_argument("--smoke", action="store_true")
    mode.add_argument("--confirm", action="store_true")
    mode.add_argument("--replay-check", action="store_true")
    p.add_argument("--workers", type=int, default=8)
    args = p.parse_args()

    if args.print_bundle_sha:
        digest, _ = compute_bundle_digest()
        print(digest)
        return

    t0 = time.perf_counter()
    if args.smoke:
        summary, rows, raw_arrays = execute_split("DEV_SMOKE", args.workers)
        elapsed = time.perf_counter() - t0
        print(
            f"DEV_SMOKE verdict={summary['verdict']} gates={summary['gates_passed']}/{summary['gates_total']} "
            f"checks={summary['checks_passed']}/{summary['checks_total']} elapsed={elapsed:.2f}s"
        )
        for gname, gval in summary["gates"].items():  # type: ignore[union-attr]
            failed = [k for k, v in gval["checks"].items() if not v]
            print(f"  {gname}: pass={gval['pass']} failed={failed}")
        print(json.dumps(summary, indent=2, sort_keys=True))
        return

    if args.confirm:
        _check_clean_git_for_confirm()
        summary, rows, raw_arrays = execute_split("SEALED_CONFIRM", args.workers)
        digests = write_deterministic_archive(RESULTS_DIR, summary, rows, raw_arrays)
        elapsed = time.perf_counter() - t0
        print(
            f"SEALED_CONFIRM verdict={summary['verdict']} gates={summary['gates_passed']}/{summary['gates_total']} "
            f"checks={summary['checks_passed']}/{summary['checks_total']} elapsed={elapsed:.2f}s"
        )
        for name, dg in sorted(digests.items()):
            print(f"  {name}: {dg}")
        return

    if args.replay_check:
        _check_clean_git_for_confirm()
        required = ("summary.json", "per_world.jsonl", "raw_arrays.npz", "receipts.sha256")
        missing = [name for name in required if not (RESULTS_DIR / name).is_file()]
        if missing:
            raise RuntimeError(f"Refusing --replay-check: missing archived receipts in {RESULTS_DIR}: {missing}")
        summary, rows, raw_arrays = execute_split("SEALED_CONFIRM", args.workers)
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            rep_digests = write_deterministic_archive(tmp_dir, summary, rows, raw_arrays)
        elapsed = time.perf_counter() - t0
        mismatches = []
        for name, rep_dg in sorted(rep_digests.items()):
            arch_dg = sha256_file(RESULTS_DIR / name)
            if rep_dg != arch_dg:
                mismatches.append((name, arch_dg, rep_dg))
        if mismatches:
            raise RuntimeError(f"REPLAY MISMATCH: {mismatches}")
        print(f"BIT-EXACT REPLAY VERIFIED (4/4 files match SHA-256) in {elapsed:.2f}s")


if __name__ == "__main__":
    main()
