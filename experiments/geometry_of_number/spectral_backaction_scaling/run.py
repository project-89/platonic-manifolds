"""Master driver, provenance bundler, and bit-exact replay verifier for Experiment R-J15."""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
import hashlib
import io
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time
from typing import Any, Dict, List, Tuple
import zipfile

import numpy as np

HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parents[2]
RESULTS_DIR = REPO_ROOT / "results" / "geometry_of_number" / "spectral_backaction_scaling"

if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

from physics import (  # noqa: E402
    evaluate_gate2_scaling_clock,
    evaluate_gate3_homeostasis_clock,
    evaluate_gate4_spontaneous_ssb_clock,
    run_jm_metriplectic_ode,
    verify_spot_checks_gate1,
)
from score import evaluate_all_gates  # noqa: E402
from worlds import (  # noqa: E402
    CONFIRM_GATE1_ODE_SEEDS,
    DEV_GATE1_ODE_SEEDS,
    GATE1_ODE_PRIMES,
    PrimeClockTask,
    assert_disjoint_splits,
    get_prime_clock_tasks,
)

BUNDLE_FILES: Tuple[str, ...] = (
    "experiments/geometry_of_number/spectral_backaction_scaling/PROTOCOL.md",
    "experiments/geometry_of_number/spectral_backaction_scaling/REPLAY.md",
    "experiments/geometry_of_number/spectral_backaction_scaling/__init__.py",
    "experiments/geometry_of_number/spectral_backaction_scaling/physics.py",
    "experiments/geometry_of_number/spectral_backaction_scaling/worlds.py",
    "experiments/geometry_of_number/spectral_backaction_scaling/score.py",
    "experiments/geometry_of_number/spectral_backaction_scaling/run.py",
    "experiments/geometry_of_number/spectral_backaction_scaling/test_spectral_backaction_scaling.py",
    "experiments/geometry_of_number/spectral_backaction_scaling_proof/SpectralBackactionScaling.lean",
    "experiments/geometry_of_number/spectral_backaction_scaling_proof/check.py",
    "experiments/geometry_of_number/spectral_backaction_scaling_proof/README.md",
    "experiments/geometry_of_number/spectral_backaction_scaling_proof/receipt.json",
)


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def compute_bundle_digests() -> Dict[str, Any]:
    files = {}
    h = hashlib.sha256()
    for rel in sorted(BUNDLE_FILES):
        p = REPO_ROOT / rel
        d = sha256_file(p)
        files[rel] = d
        h.update(f"{rel}:{d}\n".encode("utf-8"))
    return {"files": files, "pre_run_bundle_sha256": h.hexdigest()}


def ensure_clean_git_for_confirm() -> str:
    status = subprocess.check_output(
        ["git", "-C", str(REPO_ROOT), "status", "--porcelain"], text=True
    ).strip()
    if status:
        raise RuntimeError(
            f"Refusing sealed confirmatory run on dirty git tree:\n{status}"
        )
    return subprocess.check_output(
        ["git", "-C", str(REPO_ROOT), "rev-parse", "HEAD"], text=True
    ).strip()


def write_deterministic_npz(path: Path, arrays: Dict[str, np.ndarray]) -> None:
    with zipfile.ZipFile(path, mode="w", compression=zipfile.ZIP_STORED) as zf:
        for key in sorted(arrays.keys()):
            arr = np.asarray(arrays[key])
            buf = io.BytesIO()
            np.save(buf, arr, allow_pickle=False)
            zi = zipfile.ZipInfo(filename=f"{key}.npy", date_time=(2026, 1, 1, 0, 0, 0))
            zi.compress_type = zipfile.ZIP_STORED
            zf.writestr(zi, buf.getvalue())


def _worker_g2(task: PrimeClockTask) -> Tuple[Dict[str, Any], Dict[str, np.ndarray]]:
    return evaluate_gate2_scaling_clock(task)


def _worker_g3(task: PrimeClockTask) -> Tuple[Dict[str, Any], Dict[str, np.ndarray]]:
    return evaluate_gate3_homeostasis_clock(task)


def _worker_g4(task: PrimeClockTask) -> Tuple[Dict[str, Any], Dict[str, np.ndarray]]:
    return evaluate_gate4_spontaneous_ssb_clock(task)


def _run_pool(fn, items: List[Any], workers: int) -> List[Any]:
    if workers <= 1:
        return [fn(x) for x in items]
    with ProcessPoolExecutor(max_workers=workers) as ex:
        return list(ex.map(fn, items))


def execute_experiment(smoke: bool, workers: int) -> Tuple[Dict[str, Any], List[Dict[str, Any]], Dict[str, np.ndarray]]:
    assert_disjoint_splits()
    spot_checks = verify_spot_checks_gate1()
    ode_seeds = DEV_GATE1_ODE_SEEDS if smoke else CONFIRM_GATE1_ODE_SEEDS
    ode_rows = [
        run_jm_metriplectic_ode(q, s)
        for q, s in zip(GATE1_ODE_PRIMES, ode_seeds)
    ]

    tasks = list(get_prime_clock_tasks(smoke=smoke))
    g2_res = _run_pool(_worker_g2, tasks, workers)
    g3_res = _run_pool(_worker_g3, tasks, workers)
    g4_res = _run_pool(_worker_g4, tasks, workers)

    g2_rows, g3_rows, g4_rows = [], [], []
    all_arrays: Dict[str, np.ndarray] = {}
    for row, arrs in g2_res:
        g2_rows.append(row)
        all_arrays.update(arrs)
    for row, arrs in g3_res:
        g3_rows.append(row)
        all_arrays.update(arrs)
    for row, arrs in g4_res:
        g4_rows.append(row)
        all_arrays.update(arrs)

    summary = evaluate_all_gates(
        spot_checks=spot_checks,
        ode_rows=ode_rows,
        gate2_rows=g2_rows,
        gate3_rows=g3_rows,
        gate4_rows=g4_rows,
        smoke=smoke,
    )
    bundle = compute_bundle_digests()
    summary["pre_run_bundle_sha256"] = bundle["pre_run_bundle_sha256"]
    summary["bundle_files_sha256"] = bundle["files"]
    per_world_rows = g2_rows + g3_rows + g4_rows
    return summary, per_world_rows, all_arrays


def write_archive(out_dir: Path, summary: Dict[str, Any], rows: List[Dict[str, Any]], arrays: Dict[str, np.ndarray]) -> Dict[str, str]:
    out_dir.mkdir(parents=True, exist_ok=True)
    summary_p = out_dir / "summary.json"
    jsonl_p = out_dir / "per_world.jsonl"
    npz_p = out_dir / "raw_arrays.npz"
    receipts_p = out_dir / "receipts.sha256"

    summary_p.write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    with jsonl_p.open("w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, sort_keys=True) + "\n")
    write_deterministic_npz(npz_p, arrays)

    digests = {
        "per_world.jsonl": sha256_file(jsonl_p),
        "raw_arrays.npz": sha256_file(npz_p),
        "summary.json": sha256_file(summary_p),
    }
    receipts_lines = [f"{digests[name]}  {name}\n" for name in sorted(digests.keys())]
    receipts_p.write_text("".join(receipts_lines), encoding="utf-8")
    digests["receipts.sha256"] = sha256_file(receipts_p)
    return digests


def main() -> None:
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
    os.environ.setdefault("MKL_NUM_THREADS", "1")
    os.environ.setdefault("VECLIB_MAXIMUM_THREADS", "1")

    ap = argparse.ArgumentParser(description="Experiment R-J15 driver")
    ap.add_argument("--smoke", action="store_true", help="Run DEV smoke split only (q <= 173)")
    ap.add_argument("--confirm", action="store_true", help="Run sealed confirmatory split (requires clean Git HEAD)")
    ap.add_argument("--verify-replay", action="store_true", help="Bit-exact replay against archived receipts")
    ap.add_argument("--print-bundle-sha", action="store_true", help="Print 12-file pre-run bundle SHA-256")
    ap.add_argument("--workers", type=int, default=4)
    args = ap.parse_args()

    if args.print_bundle_sha:
        print(json.dumps(compute_bundle_digests(), indent=2, sort_keys=True))
        return

    if args.verify_replay:
        # Preflight archive & bundle provenance check BEFORE executing sealed replay
        required = ("summary.json", "per_world.jsonl", "raw_arrays.npz", "receipts.sha256")
        missing = [f for f in required if not (RESULTS_DIR / f).exists()]
        if missing:
            raise RuntimeError(f"Refusing replay — missing archived files in {RESULTS_DIR}: {missing}")
        receipt_lines = (RESULTS_DIR / "receipts.sha256").read_text(encoding="utf-8").splitlines()
        for line in receipt_lines:
            parts = line.strip().split()
            if len(parts) == 2:
                expected_h, fname = parts
                actual_h = sha256_file(RESULTS_DIR / fname)
                if actual_h != expected_h:
                    raise RuntimeError(f"Archived sidecar mismatch before replay: {fname}")
        archived_summary = json.loads((RESULTS_DIR / "summary.json").read_text(encoding="utf-8"))
        current_bundle = compute_bundle_digests()["pre_run_bundle_sha256"]
        if archived_summary.get("pre_run_bundle_sha256") != current_bundle:
            raise RuntimeError(
                f"Pre-run bundle SHA mismatch before replay: "
                f"archived={archived_summary.get('pre_run_bundle_sha256')} != current={current_bundle}"
            )
        t0 = time.time()
        summary, rows, arrays = execute_experiment(smoke=False, workers=args.workers)
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            new_digests = write_archive(tmp_dir, summary, rows, arrays)
            mismatches = []
            for fname, new_h in sorted(new_digests.items()):
                arch_p = RESULTS_DIR / fname
                if not arch_p.exists():
                    mismatches.append(f"Missing archived {fname}")
                else:
                    old_h = sha256_file(arch_p)
                    if old_h != new_h:
                        mismatches.append(f"{fname}: archived={old_h} != replayed={new_h}")
            if mismatches:
                raise RuntimeError("REPLAY MISMATCH:\n" + "\n".join(mismatches))
        print(f"BIT-EXACT REPLAY VERIFIED (4/4 files match SHA-256).\nElapsed: {time.time() - t0:.2f}s")
        return

    if args.confirm:
        pin_head = ensure_clean_git_for_confirm()
        t0 = time.time()
        summary, rows, arrays = execute_experiment(smoke=False, workers=args.workers)
        digests = write_archive(RESULTS_DIR, summary, rows, arrays)
        out = {
            "pin_head": pin_head,
            "pre_run_bundle_sha256": summary["pre_run_bundle_sha256"],
            "verdict": summary["verdict"],
            "gates_passed": f"{summary['gates_passed']}/{summary['gates_total']}",
            "checks_passed": f"{summary['checks_passed']}/{summary['checks_total']}",
            "elapsed_s": round(time.time() - t0, 2),
            "digests": digests,
        }
        print(json.dumps(out, indent=2, sort_keys=True))
        return

    if args.smoke:
        t0 = time.time()
        summary, _, _ = execute_experiment(smoke=True, workers=args.workers)
        failed = [
            f"{gk}.{ck}"
            for gk, gv in summary["gates"].items()
            for ck, cv in gv["checks"].items()
            if not cv
        ]
        out = {
            "split": summary["split"],
            "verdict": summary["verdict"],
            "gates_passed": f"{summary['gates_passed']}/{summary['gates_total']}",
            "checks_passed": f"{summary['checks_passed']}/{summary['checks_total']}",
            "failed_checks": failed,
            "elapsed_s": round(time.time() - t0, 2),
            "gate2_canon_rmse": {
                "res": summary["gates"]["gate2_universal_pandey_mehta_collapse"]["canonical"]["rmse_rescaled_half"],
                "bare": summary["gates"]["gate2_universal_pandey_mehta_collapse"]["canonical"]["rmse_bare_zero"],
                "lin": summary["gates"]["gate2_universal_pandey_mehta_collapse"]["canonical"]["rmse_linear_one"],
                "alpha_micro": summary["gates"]["gate2_universal_pandey_mehta_collapse"]["canonical"]["alpha_micro"],
                "alpha_macro": summary["gates"]["gate2_universal_pandey_mehta_collapse"]["canonical"]["exponent_fit"]["alpha_hat"],
            },
            "gate2_ortho_rmse": {
                "res": summary["gates"]["gate2_universal_pandey_mehta_collapse"]["ortho_smooth"]["rmse_rescaled_half"],
                "bare": summary["gates"]["gate2_universal_pandey_mehta_collapse"]["ortho_smooth"]["rmse_bare_zero"],
                "lin": summary["gates"]["gate2_universal_pandey_mehta_collapse"]["ortho_smooth"]["rmse_linear_one"],
                "alpha_micro": summary["gates"]["gate2_universal_pandey_mehta_collapse"]["ortho_smooth"]["alpha_micro"],
                "alpha_macro": summary["gates"]["gate2_universal_pandey_mehta_collapse"]["ortho_smooth"]["exponent_fit"]["alpha_hat"],
            },
            "gate3_metrics": summary["gates"]["gate3_closed_loop_heisenberg_homeostasis"]["metrics"],
            "gate4_metrics": summary["gates"]["gate4_spontaneous_trs_breaking_and_rmt"]["metrics"],
        }
        print(json.dumps(out, indent=2, sort_keys=True))
        return

    ap.print_help()


if __name__ == "__main__":
    main()
