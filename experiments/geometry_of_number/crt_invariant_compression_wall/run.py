"""CLI driver, pre-run bundle seal, sealed archiver & bit-exact replay verifier for Experiment R-J16."""
from __future__ import annotations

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

from physics import evaluate_ring_clock, run_jm_metriplectic_ode, verify_spot_checks_gate1
from score import evaluate_all_gates
from worlds import ODE_CONFIRM_SEEDS, ODE_DEV_SEEDS, assert_disjoint_splits, get_ring_tasks

ARCHIVE_DIR = REPO_ROOT / "results/geometry_of_number/crt_invariant_compression_wall"

BUNDLE_FILES: Tuple[str, ...] = (
    "experiments/geometry_of_number/crt_invariant_compression_wall/PROTOCOL.md",
    "experiments/geometry_of_number/crt_invariant_compression_wall/REPLAY.md",
    "experiments/geometry_of_number/crt_invariant_compression_wall/__init__.py",
    "experiments/geometry_of_number/crt_invariant_compression_wall/physics.py",
    "experiments/geometry_of_number/crt_invariant_compression_wall/run.py",
    "experiments/geometry_of_number/crt_invariant_compression_wall/score.py",
    "experiments/geometry_of_number/crt_invariant_compression_wall/test_crt_invariant_compression_wall.py",
    "experiments/geometry_of_number/crt_invariant_compression_wall/worlds.py",
    "experiments/geometry_of_number/crt_invariant_compression_wall_proof/CrtInvariantCompressionWall.lean",
    "experiments/geometry_of_number/crt_invariant_compression_wall_proof/README.md",
    "experiments/geometry_of_number/crt_invariant_compression_wall_proof/check.py",
    "experiments/geometry_of_number/crt_invariant_compression_wall_proof/receipt.json",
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
    status = subprocess.check_output(["git", "-C", str(REPO_ROOT), "status", "--porcelain"]).decode().strip()
    if status:
        raise RuntimeError(f"Refusing sealed confirmatory run on dirty git tree:\n{status}")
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
    spot_checks = verify_spot_checks_gate1()
    ode_seeds = ODE_DEV_SEEDS if smoke else ODE_CONFIRM_SEEDS
    ode_rows = [run_jm_metriplectic_ode(rn, sd) for rn, sd in ode_seeds]

    tasks = get_ring_tasks(smoke=smoke)
    if workers > 1:
        with ProcessPoolExecutor(max_workers=workers) as ex:
            results = list(ex.map(evaluate_ring_clock, tasks))
    else:
        results = [evaluate_ring_clock(t) for t in tasks]

    ring_rows: List[Dict[str, Any]] = []
    all_arrays: Dict[str, np.ndarray] = {}
    for row, arrs in results:
        ring_rows.append(row)
        all_arrays.update(arrs)

    summary = evaluate_all_gates(spot_checks, ode_rows, ring_rows, smoke=smoke)
    bundle_sha, bundle_files = compute_bundle_sha()
    summary["pre_run_bundle_sha256"] = bundle_sha
    summary["bundle_files_sha256"] = bundle_files
    return summary, ring_rows, all_arrays


def write_archive(out_dir: Path, summary: Dict[str, Any], rows: List[Dict[str, Any]], arrays: Dict[str, np.ndarray]) -> Dict[str, str]:
    out_dir.mkdir(parents=True, exist_ok=True)
    summary_p = out_dir / "summary.json"
    jsonl_p = out_dir / "per_world.jsonl"
    npz_p = out_dir / "raw_arrays.npz"
    sidecar_p = out_dir / "receipts.sha256"

    summary_p.write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    jsonl_p.write_text(
        "".join(json.dumps(r, sort_keys=True, separators=(",", ":")) + "\n" for r in rows),
        encoding="utf-8",
    )
    write_deterministic_npz(npz_p, arrays)

    digests = {
        "per_world.jsonl": sha256_file(jsonl_p),
        "raw_arrays.npz": sha256_file(npz_p),
        "summary.json": sha256_file(summary_p),
    }
    sidecar_lines = [f"{digests[name]}  {name}\n" for name in sorted(digests.keys())]
    sidecar_p.write_text("".join(sidecar_lines), encoding="utf-8")
    digests["receipts.sha256"] = sha256_file(sidecar_p)
    return digests


def preflight_archive_for_replay() -> Dict[str, str]:
    required = ("per_world.jsonl", "raw_arrays.npz", "summary.json", "receipts.sha256")
    for name in required:
        if not (ARCHIVE_DIR / name).exists():
            raise FileNotFoundError(f"Missing archived receipt file: {ARCHIVE_DIR / name}")
    stored_sidecar: Dict[str, str] = {}
    for line in (ARCHIVE_DIR / "receipts.sha256").read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        digest, fname = line.split()
        stored_sidecar[fname] = digest
        actual = sha256_file(ARCHIVE_DIR / fname)
        if actual != digest:
            raise RuntimeError(f"Archive sidecar mismatch on {fname}: {actual} != {digest}")
    if set(stored_sidecar.keys()) != {"per_world.jsonl", "raw_arrays.npz", "summary.json"}:
        raise RuntimeError(f"Unexpected receipts.sha256 entries: {sorted(stored_sidecar.keys())}")
    archived_summary = json.loads((ARCHIVE_DIR / "summary.json").read_text(encoding="utf-8"))
    live_bundle_sha, _ = compute_bundle_sha()
    if archived_summary.get("pre_run_bundle_sha256") != live_bundle_sha:
        raise RuntimeError(
            f"Bundle SHA mismatch: archived {archived_summary.get('pre_run_bundle_sha256')} != live {live_bundle_sha}"
        )
    stored_sidecar["receipts.sha256"] = sha256_file(ARCHIVE_DIR / "receipts.sha256")
    return stored_sidecar


def main() -> None:
    p = argparse.ArgumentParser(description="Experiment R-J16 runner")
    p.add_argument("--print-bundle-sha", action="store_true")
    p.add_argument("--smoke", action="store_true")
    p.add_argument("--confirm", action="store_true")
    p.add_argument("--verify-replay", action="store_true")
    p.add_argument("--workers", type=int, default=8)
    args = p.parse_args()

    if args.print_bundle_sha:
        bsha, files = compute_bundle_sha()
        print(json.dumps({"pre_run_bundle_sha256": bsha, "files": files}, indent=2, sort_keys=True))
        return

    if args.smoke:
        t0 = time.time()
        summary, _, _ = execute_experiment(smoke=True, workers=args.workers)
        elapsed = time.time() - t0
        failed = [
            f"{gname}.{cname}"
            for gname, g in summary["gates"].items()
            for cname, ok in g["checks"].items()
            if not ok
        ]
        compact = {
            "split": summary["split"],
            "verdict": summary["verdict"],
            "gates_passed": f"{summary['gates_passed']}/{summary['gates_total']}",
            "checks_passed": f"{summary['checks_passed']}/{summary['checks_total']}",
            "failed_checks": failed,
            "elapsed_s": round(elapsed, 2),
            "gate2_metrics": summary["gates"]["gate2_crt_invariant_splitting_and_scaling"]["metrics"],
            "gate3_by_amp": summary["gates"]["gate3_archimedean_crack_healing"]["by_amp"],
            "gate3_living_105": summary["gates"]["gate3_archimedean_crack_healing"]["living_105_band1"],
            "gate4_modes": summary["gates"]["gate4_classical_compression_wall"]["modes"],
            "gate4_metrics": summary["gates"]["gate4_classical_compression_wall"]["metrics"],
            "gate4_sweep": summary["gates"]["gate4_classical_compression_wall"]["resolution_sweep_band1"],
        }
        print(json.dumps(compact, indent=2, sort_keys=True))
        return

    if args.confirm:
        pin_head = require_clean_git_head()
        t0 = time.time()
        summary, rows, arrays = execute_experiment(smoke=False, workers=args.workers)
        elapsed = time.time() - t0
        digests = write_archive(ARCHIVE_DIR, summary, rows, arrays)
        print(
            json.dumps(
                {
                    "verdict": summary["verdict"],
                    "gates_passed": f"{summary['gates_passed']}/{summary['gates_total']}",
                    "checks_passed": f"{summary['checks_passed']}/{summary['checks_total']}",
                    "pin_head": pin_head,
                    "pre_run_bundle_sha256": summary["pre_run_bundle_sha256"],
                    "digests": digests,
                    "elapsed_s": round(elapsed, 2),
                },
                indent=2,
                sort_keys=True,
            )
        )
        return

    if args.verify_replay:
        archived_digests = preflight_archive_for_replay()
        t0 = time.time()
        summary, rows, arrays = execute_experiment(smoke=False, workers=args.workers)
        elapsed = time.time() - t0
        with tempfile.TemporaryDirectory() as tmp:
            replayed_digests = write_archive(Path(tmp), summary, rows, arrays)
        mismatches = [
            f"{k}: archived={archived_digests[k]} vs replay={replayed_digests[k]}"
            for k in sorted(archived_digests.keys())
            if archived_digests[k] != replayed_digests[k]
        ]
        if mismatches:
            raise RuntimeError("Replay mismatch:\n" + "\n".join(mismatches))
        print(f"BIT-EXACT REPLAY VERIFIED (4/4 files match SHA-256).\nElapsed: {elapsed:.2f}s")
        return

    p.print_help()


if __name__ == "__main__":
    main()
