"""CLI driver, pre-run bundle seal, sealed archiver & bit-exact replay verifier for Experiment R-J19."""
from __future__ import annotations

import os

os.environ.setdefault("VECLIB_MAXIMUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")

import argparse
from concurrent.futures import ProcessPoolExecutor
import hashlib
import io
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import time
import zipfile
from typing import Any, Dict, List, Tuple

import numpy as np

HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parents[2]
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

from physics import evaluate_task, run_ode_gate1, verify_spot_checks_gate1
from score import evaluate_all_gates
from worlds import (
    ODE_CONFIRM_SEEDS,
    ODE_DEV_SEEDS,
    SPOT_CONFIRM_SEED,
    SPOT_DEV_SEED,
    assert_disjoint_splits,
    get_tasks,
)

ARCHIVE_DIR = REPO_ROOT / "results/geometry_of_number/living_shortcut_uncloaking_bridge"

BUNDLE_FILES: Tuple[str, ...] = (
    "experiments/geometry_of_number/living_shortcut_uncloaking_bridge/PROTOCOL.md",
    "experiments/geometry_of_number/living_shortcut_uncloaking_bridge/REPLAY.md",
    "experiments/geometry_of_number/living_shortcut_uncloaking_bridge/__init__.py",
    "experiments/geometry_of_number/living_shortcut_uncloaking_bridge/physics.py",
    "experiments/geometry_of_number/living_shortcut_uncloaking_bridge/run.py",
    "experiments/geometry_of_number/living_shortcut_uncloaking_bridge/score.py",
    "experiments/geometry_of_number/living_shortcut_uncloaking_bridge/test_living_shortcut_uncloaking_bridge.py",
    "experiments/geometry_of_number/living_shortcut_uncloaking_bridge/worlds.py",
    "experiments/geometry_of_number/living_shortcut_uncloaking_bridge_proof/LivingShortcutUncloakingBridge.lean",
    "experiments/geometry_of_number/living_shortcut_uncloaking_bridge_proof/README.md",
    "experiments/geometry_of_number/living_shortcut_uncloaking_bridge_proof/check.py",
    "experiments/geometry_of_number/living_shortcut_uncloaking_bridge_proof/receipt.json",
)


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_file(path: Path) -> str:
    return sha256_bytes(path.read_bytes())


def compute_bundle_sha() -> Tuple[str, Dict[str, str]]:
    per_file: Dict[str, str] = {}
    h = hashlib.sha256()
    for rel in sorted(BUNDLE_FILES):
        p = REPO_ROOT / rel
        if not p.exists():
            raise FileNotFoundError(f"Missing bundle file: {rel}")
        d = sha256_file(p)
        per_file[rel] = d
        h.update(f"{d}  {rel}\n".encode("utf-8"))
    return h.hexdigest(), per_file


def require_clean_git_head() -> str:
    tracked_dirty = subprocess.check_output(
        ["git", "-C", str(REPO_ROOT), "status", "--porcelain", "--untracked-files=no"]
    ).decode().strip()
    if tracked_dirty:
        raise RuntimeError(f"Refusing sealed confirmatory run on dirty tracked git tree:\n{tracked_dirty}")
    rj19_dirty = subprocess.check_output(
        [
            "git", "-C", str(REPO_ROOT), "status", "--porcelain", "--",
            "experiments/geometry_of_number/living_shortcut_uncloaking_bridge",
            "experiments/geometry_of_number/living_shortcut_uncloaking_bridge_proof",
            "results/geometry_of_number/living_shortcut_uncloaking_bridge",
        ]
    ).decode().strip()
    if rj19_dirty:
        raise RuntimeError(f"Refusing sealed confirmatory run on dirty/untracked R-J19 files:\n{rj19_dirty}")
    return subprocess.check_output(["git", "-C", str(REPO_ROOT), "rev-parse", "HEAD"]).decode().strip()


def write_deterministic_npz(path: Path, arrays: Dict[str, np.ndarray]) -> None:
    with zipfile.ZipFile(path, "w", compression=zipfile.ZIP_STORED) as zf:
        for key in sorted(arrays.keys()):
            buf = io.BytesIO()
            np.save(buf, np.asarray(arrays[key]), allow_pickle=False)
            zi = zipfile.ZipInfo(filename=f"{key}.npy", date_time=(1980, 1, 1, 0, 0, 0))
            zi.compress_type = zipfile.ZIP_STORED
            zf.writestr(zi, buf.getvalue())


def execute_experiment(smoke: bool, workers: int) -> Tuple[Dict[str, Any], List[Dict[str, Any]], Dict[str, np.ndarray]]:
    assert_disjoint_splits()
    spot_seed = SPOT_DEV_SEED if smoke else SPOT_CONFIRM_SEED
    spot_checks = verify_spot_checks_gate1(spot_seed)
    ode_seeds = ODE_DEV_SEEDS if smoke else ODE_CONFIRM_SEEDS
    ode_rows = [run_ode_gate1(kind, sz, sd) for kind, sz, sd in ode_seeds]

    tasks = get_tasks(smoke=smoke)
    if workers > 1:
        with ProcessPoolExecutor(max_workers=workers) as ex:
            results = list(ex.map(evaluate_task, tasks))
    else:
        results = [evaluate_task(t) for t in tasks]

    world_rows: List[Dict[str, Any]] = []
    all_arrays: Dict[str, np.ndarray] = {}
    for row, arrs in results:
        world_rows.append(row)
        all_arrays.update(arrs)

    summary = evaluate_all_gates(spot_checks, ode_rows, world_rows, smoke=smoke)
    bundle_sha, bundle_files = compute_bundle_sha()
    summary["pre_run_bundle_sha256"] = bundle_sha
    summary["bundle_files_sha256"] = bundle_files
    return summary, world_rows, all_arrays


def write_archive(
    out_dir: Path, summary: Dict[str, Any], rows: List[Dict[str, Any]], arrays: Dict[str, np.ndarray]
) -> Dict[str, str]:
    out_dir.mkdir(parents=True, exist_ok=True)
    summary_p = out_dir / "summary.json"
    jsonl_p = out_dir / "per_world.jsonl"
    npz_p = out_dir / "raw_arrays.npz"
    sidecar_p = out_dir / "receipts.sha256"

    summary_p.write_text(json.dumps(summary, indent=2, sort_keys=True, allow_nan=False) + "\n", encoding="utf-8")
    jsonl_p.write_text(
        "".join(json.dumps(r, sort_keys=True, separators=(",", ":"), allow_nan=False) + "\n" for r in rows),
        encoding="utf-8",
    )
    write_deterministic_npz(npz_p, arrays)

    digests = {
        "summary.json": sha256_file(summary_p),
        "per_world.jsonl": sha256_file(jsonl_p),
        "raw_arrays.npz": sha256_file(npz_p),
    }
    sidecar_p.write_text(
        "".join(f"{digests[name]}  {name}\n" for name in sorted(digests.keys())),
        encoding="utf-8",
    )
    digests["receipts.sha256"] = sha256_file(sidecar_p)
    return digests


def replay_verify(workers: int) -> None:
    sidecar_p = ARCHIVE_DIR / "receipts.sha256"
    if not sidecar_p.exists():
        raise FileNotFoundError(f"Missing archived sidecar: {sidecar_p}")
    archived_summary = json.loads((ARCHIVE_DIR / "summary.json").read_text(encoding="utf-8"))
    bundle_sha, _ = compute_bundle_sha()
    if archived_summary.get("pre_run_bundle_sha256") != bundle_sha:
        raise RuntimeError(
            f"Bundle SHA mismatch: live={bundle_sha} vs archived={archived_summary.get('pre_run_bundle_sha256')}"
        )
    for line in sidecar_p.read_text(encoding="utf-8").strip().splitlines():
        expected, fname = line.split("  ")
        actual = sha256_file(ARCHIVE_DIR / fname)
        if actual != expected:
            raise RuntimeError(f"Archived sidecar mismatch for {fname}: {actual} != {expected}")

    t0 = time.time()
    summary, rows, arrays = execute_experiment(smoke=False, workers=workers)
    summary["git_head_pin"] = archived_summary["git_head_pin"]
    with tempfile.TemporaryDirectory() as tmp:
        tmp_dir = Path(tmp)
        replay_digests = write_archive(tmp_dir, summary, rows, arrays)
        for fname, r_sha in replay_digests.items():
            a_sha = sha256_file(ARCHIVE_DIR / fname)
            if r_sha != a_sha:
                raise RuntimeError(f"Bit-exact replay mismatch on {fname}: replay={r_sha} != archive={a_sha}")
    print(f"BIT-EXACT REPLAY VERIFIED (4/4 files match SHA-256) in {time.time() - t0:.2f}s.")


def main() -> None:
    p = argparse.ArgumentParser(description="Experiment R-J19 driver")
    p.add_argument("--smoke", action="store_true", help="Run DEV smoke split only (writes nothing to archive)")
    p.add_argument("--confirm", action="store_true", help="Run sealed CONFIRMATORY split (requires clean git HEAD)")
    p.add_argument("--replay-verify", action="store_true", help="Bit-exact deterministic replay verification")
    p.add_argument("--print-bundle-sha", action="store_true", help="Print locked 12-file pre-run bundle SHA-256")
    p.add_argument("--workers", type=int, default=8, help="Parallel worker processes")
    args = p.parse_args()

    if args.print_bundle_sha:
        sha, files = compute_bundle_sha()
        print(f"pre_run_bundle_sha256: {sha}")
        for k, v in files.items():
            print(f"  {v}  {k}")
        return

    if args.replay_verify:
        replay_verify(workers=args.workers)
        return

    if args.smoke == args.confirm:
        raise SystemExit("Specify exactly one of --smoke, --confirm, --replay-verify, or --print-bundle-sha.")

    t0 = time.time()
    if args.confirm:
        if ARCHIVE_DIR.exists() and any(ARCHIVE_DIR.iterdir()):
            raise RuntimeError(f"Refusing to overwrite existing sealed archive directory: {ARCHIVE_DIR}")
        head_pin = require_clean_git_head()
        summary, rows, arrays = execute_experiment(smoke=False, workers=args.workers)
        summary["git_head_pin"] = head_pin
        digests = write_archive(ARCHIVE_DIR, summary, rows, arrays)
        print(
            f"SEALED CONFIRMATORY ARCHIVED ({ARCHIVE_DIR}): verdict={summary['overall_verdict']} "
            f"({summary['gates_passed']}/4 gates, {summary['checks_passed']}/{summary['checks_total']} checks, "
            f"{summary['invariants_passed']}/{summary['invariants_total']} invariants) "
            f"in {time.time() - t0:.2f}s"
        )
        for name, d in sorted(digests.items()):
            print(f"  {d}  {name}")
    else:
        summary, rows, _ = execute_experiment(smoke=True, workers=args.workers)
        print(
            f"DEV SMOKE COMPLETE: verdict={summary['overall_verdict']} "
            f"({summary['gates_passed']}/4 gates, {summary['checks_passed']}/{summary['checks_total']} checks, "
            f"{summary['invariants_passed']}/{summary['invariants_total']} invariants, "
            f"{len(rows)} worlds) in {time.time() - t0:.2f}s"
        )
        for gname, gdata in summary["gates"].items():
            failed = [k for k, v in gdata["checks"].items() if not v]
            print(f"  {gname}: {gdata['passed']}/{gdata['total']} {'PASS' if gdata['pass'] else 'FAIL'} {failed}")
        failed_inv = [k for k, v in summary["structural_invariants"].items() if not v]
        if failed_inv:
            print(f"  FAILED INVARIANTS: {failed_inv}")


if __name__ == "__main__":
    main()
