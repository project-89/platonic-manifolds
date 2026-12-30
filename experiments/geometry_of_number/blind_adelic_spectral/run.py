"""Master driver, provenance bundler, and bit-exact replay verifier for Experiment R-J14."""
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
RESULTS_DIR = REPO_ROOT / "results" / "geometry_of_number" / "blind_adelic_spectral"

if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

from physics import (  # noqa: E402
    evaluate_gate2_blind_world,
    evaluate_gate3_blind_multi_world,
    evaluate_gate4_spectral_clock,
    run_jm_metriplectic_ode,
    verify_spot_checks_gate1,
)
from score import evaluate_all_gates  # noqa: E402
from worlds import (  # noqa: E402
    CONFIRM_GATE1_ODE_SEEDS,
    CONFIRM_GATE2_SEEDS,
    CONFIRM_GATE3_SEEDS,
    CONFIRM_GATE4_PRIMES,
    DEV_GATE1_ODE_SEEDS,
    DEV_GATE2_SEEDS,
    DEV_GATE3_SEEDS,
    DEV_GATE4_PRIMES,
    generate_gate2_blind_world,
    generate_gate3_blind_world,
    generate_gate4_clock,
)

BUNDLE_FILES: Tuple[str, ...] = (
    "experiments/geometry_of_number/blind_adelic_spectral/PROTOCOL.md",
    "experiments/geometry_of_number/blind_adelic_spectral/REPLAY.md",
    "experiments/geometry_of_number/blind_adelic_spectral/__init__.py",
    "experiments/geometry_of_number/blind_adelic_spectral/physics.py",
    "experiments/geometry_of_number/blind_adelic_spectral/worlds.py",
    "experiments/geometry_of_number/blind_adelic_spectral/score.py",
    "experiments/geometry_of_number/blind_adelic_spectral/run.py",
    "experiments/geometry_of_number/blind_adelic_spectral/test_blind_adelic_spectral.py",
    "experiments/geometry_of_number/blind_adelic_spectral_proof/BlindAdelicSpectralUniversality.lean",
    "experiments/geometry_of_number/blind_adelic_spectral_proof/check.py",
    "experiments/geometry_of_number/blind_adelic_spectral_proof/README.md",
    "experiments/geometry_of_number/blind_adelic_spectral_proof/receipt.json",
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


def get_git_state() -> Tuple[str, bool]:
    head = subprocess.check_output(["git", "-C", str(REPO_ROOT), "rev-parse", "HEAD"]).decode().strip()
    porcelain = subprocess.check_output(["git", "-C", str(REPO_ROOT), "status", "--porcelain"]).decode().strip()
    return head, (len(porcelain) == 0)


def run_gate1(ode_seeds: Tuple[int, ...]) -> Dict[str, Any]:
    sc = verify_spot_checks_gate1()
    scales = (11, 23, 31)
    ode_scales = []
    for q_scale, s in zip(scales, ode_seeds):
        r_prod = run_jm_metriplectic_ode(q_scale, s, dt=0.04, n_steps=80)
        r_half = run_jm_metriplectic_ode(q_scale, s, dt=0.02, n_steps=160)
        r_quar = run_jm_metriplectic_ode(q_scale, s, dt=0.01, n_steps=320)
        r_eigh = run_jm_metriplectic_ode(q_scale, s, dt=0.005, n_steps=640)
        err_half_k = float(np.max(np.abs(r_half["k_final"] - r_eigh["k_final"])))
        err_quar_k = float(np.max(np.abs(r_quar["k_final"] - r_eigh["k_final"])))
        refine_ratio_k = err_quar_k / max(err_half_k, 1e-15)
        err_half_psi = float(np.linalg.norm(r_half["psi_final"] - r_eigh["psi_final"]))
        err_quar_psi = float(np.linalg.norm(r_quar["psi_final"] - r_eigh["psi_final"]))
        refine_ratio_psi = err_quar_psi / max(err_half_psi, 1e-15)
        ode_scales.append(
            {
                "seed": int(s),
                "prime_q": int(q_scale),
                "work_auto": r_prod["work_auto"],
                "norm_drift": max(r_prod["norm_drift"], r_quar["norm_drift"]),
                "k_min": min(r_prod["k_min"], r_quar["k_min"]),
                "min_df_m": min(r_prod["min_df_m"], r_quar["min_df_m"]),
                "bal_prod": r_prod["bal_err"],
                "bal_quarter": r_quar["bal_err"],
                "refine_ratio_k": float(refine_ratio_k),
                "refine_ratio_psi": float(refine_ratio_psi),
                "restore_diff": r_prod["restore_diff"],
            }
        )
    return {"spot_checks": sc, "ode_scales": ode_scales}


def _worker_gate2(seed: int) -> Tuple[Dict[str, Any], Dict[str, np.ndarray]]:
    return evaluate_gate2_blind_world(generate_gate2_blind_world(seed))


def _worker_gate3(seed: int) -> Tuple[Dict[str, Any], Dict[str, np.ndarray]]:
    return evaluate_gate3_blind_multi_world(generate_gate3_blind_world(seed))


def _worker_gate4(args: Tuple[int, bool]) -> Tuple[Dict[str, Any], Dict[str, np.ndarray]]:
    idx, smoke = args
    return evaluate_gate4_spectral_clock(generate_gate4_clock(idx, smoke=smoke))


def _run_pool(fn, items: List[Any], workers: int) -> List[Any]:
    if workers <= 1:
        return [fn(x) for x in items]
    with ProcessPoolExecutor(max_workers=workers) as ex:
        return list(ex.map(fn, items))


def execute_experiment(smoke: bool, workers: int) -> Tuple[Dict[str, Any], List[Dict[str, Any]], Dict[str, np.ndarray]]:
    if smoke:
        s1, s2, s3 = DEV_GATE1_ODE_SEEDS, DEV_GATE2_SEEDS, DEV_GATE3_SEEDS
        n4 = len(DEV_GATE4_PRIMES)
        split = "DEV_SMOKE"
    else:
        s1, s2, s3 = CONFIRM_GATE1_ODE_SEEDS, CONFIRM_GATE2_SEEDS, CONFIRM_GATE3_SEEDS
        n4 = len(CONFIRM_GATE4_PRIMES)
        split = "SEALED_CONFIRM"

    g1 = run_gate1(s1)
    g2_res = _run_pool(_worker_gate2, list(s2), workers)
    g3_res = _run_pool(_worker_gate3, list(s3), workers)
    g4_res = _run_pool(_worker_gate4, [(idx, smoke) for idx in range(n4)], workers)

    g2_rows = [r for r, _ in g2_res]
    g3_rows = [r for r, _ in g3_res]
    g4_rows = [r for r, _ in g4_res]

    arrays: Dict[str, np.ndarray] = {}
    for _, arrs in g2_res + g3_res + g4_res:
        for k, v in arrs.items():
            arrays[k] = np.asarray(v, dtype=np.float64)

    verdict = evaluate_all_gates(g1, g2_rows, g3_rows, g4_rows, smoke=smoke)
    bundle = compute_bundle_digests()

    per_world: List[Dict[str, Any]] = []
    for row in g2_rows:
        per_world.append({"gate": "gate2", **row})
    for row in g3_rows:
        per_world.append({"gate": "gate3", **row})
    for row in g4_rows:
        per_world.append({"gate": "gate4", **row})

    summary = {
        "experiment": "R-J14",
        "slug": "blind_adelic_spectral",
        "split": split,
        "evidence_tier": (
            "PRELIMINARY / EXPLORATORY"
            if smoke
            else "PRELIMINARY / EXPLORATORY (pre-audit confirmatory archive)"
        ),
        "pre_run_bundle_sha256": bundle["pre_run_bundle_sha256"],
        "bundle_files_sha256": bundle["files"],
        "evaluation_accounting": {
            "gate1_spot_panel": 1,
            "gate1_seeded_ode_trajectories": len(s1),
            "gate2_randomized_worlds": len(s2),
            "gate3_randomized_worlds": len(s3),
            "gate4_deterministic_prime_clocks": n4,
            "total": 1 + len(s1) + len(s2) + len(s3) + n4,
        },
        "verdict": verdict["verdict"],
        "gates_passed": verdict["gates_passed"],
        "gates_total": verdict["gates_total"],
        "checks_passed": verdict["checks_passed"],
        "checks_total": verdict["checks_total"],
        "alpha_holm": verdict["alpha_holm"],
        "gates": verdict["gates"],
    }
    return summary, per_world, arrays


def write_deterministic_artifacts(
    out_dir: Path,
    summary: Dict[str, Any],
    per_world: List[Dict[str, Any]],
    arrays: Dict[str, np.ndarray],
) -> Dict[str, str]:
    out_dir.mkdir(parents=True, exist_ok=True)
    summary_path = out_dir / "summary.json"
    jsonl_path = out_dir / "per_world.jsonl"
    npz_path = out_dir / "raw_arrays.npz"
    receipts_path = out_dir / "receipts.sha256"

    summary_path.write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    with jsonl_path.open("w", encoding="utf-8") as fh:
        for row in per_world:
            fh.write(json.dumps(row, sort_keys=True) + "\n")

    with zipfile.ZipFile(npz_path, "w", compression=zipfile.ZIP_STORED) as zf:
        for key in sorted(arrays.keys()):
            zi = zipfile.ZipInfo(f"{key}.npy", date_time=(1980, 1, 1, 0, 0, 0))
            buf = io.BytesIO()
            np.save(buf, arrays[key], allow_pickle=False)
            zf.writestr(zi, buf.getvalue())

    digests = {
        "per_world.jsonl": sha256_file(jsonl_path),
        "raw_arrays.npz": sha256_file(npz_path),
        "summary.json": sha256_file(summary_path),
    }
    receipts_path.write_text("".join(f"{digests[name]}  {name}\n" for name in sorted(digests.keys())), encoding="utf-8")
    digests["receipts.sha256"] = sha256_file(receipts_path)
    return digests


def verify_replay(workers: int) -> None:
    if not (RESULTS_DIR / "receipts.sha256").exists():
        raise RuntimeError(f"Missing archived receipts at {RESULTS_DIR / 'receipts.sha256'}")
    summary, per_world, arrays = execute_experiment(smoke=False, workers=workers)
    with tempfile.TemporaryDirectory() as tmp:
        tmp_dir = Path(tmp)
        new_digests = write_deterministic_artifacts(tmp_dir, summary, per_world, arrays)
        archived_names = ("per_world.jsonl", "raw_arrays.npz", "receipts.sha256", "summary.json")
        mismatches = []
        for name in archived_names:
            arch_sha = sha256_file(RESULTS_DIR / name)
            if arch_sha != new_digests[name]:
                mismatches.append((name, arch_sha, new_digests[name]))
        if mismatches:
            raise RuntimeError(f"Bit-exact replay mismatch: {mismatches}")
    print("BIT-EXACT REPLAY VERIFIED (4/4 files match SHA-256).")


def main() -> None:
    ap = argparse.ArgumentParser(description="Experiment R-J14 driver")
    mode = ap.add_mutually_exclusive_group(required=True)
    mode.add_argument("--smoke", action="store_true", help="Run DEV smoke split (< 2,100,000)")
    mode.add_argument("--confirm", action="store_true", help="Run sealed confirmatory split (clean git tree required)")
    mode.add_argument("--verify-replay", action="store_true", help="Verify bit-exact SHA-256 replay against archive")
    mode.add_argument("--print-bundle-sha", action="store_true", help="Print 12-file pre-run bundle SHA-256")
    ap.add_argument("--workers", type=int, default=min(8, os.cpu_count() or 1))
    args = ap.parse_args()

    if args.print_bundle_sha:
        print(json.dumps(compute_bundle_digests(), indent=2, sort_keys=True))
        return

    if args.verify_replay:
        t0 = time.perf_counter()
        verify_replay(workers=args.workers)
        print(f"Elapsed: {time.perf_counter() - t0:.2f}s")
        return

    if args.confirm:
        head, is_clean = get_git_state()
        if not is_clean:
            raise RuntimeError("Refusing --confirm on dirty git tree. Commit PIN first.")
        t0 = time.perf_counter()
        summary, per_world, arrays = execute_experiment(smoke=False, workers=args.workers)
        digests = write_deterministic_artifacts(RESULTS_DIR, summary, per_world, arrays)
        elapsed = time.perf_counter() - t0
        print(
            json.dumps(
                {
                    "pin_head": head,
                    "pre_run_bundle_sha256": summary["pre_run_bundle_sha256"],
                    "verdict": summary["verdict"],
                    "gates_passed": f"{summary['gates_passed']}/{summary['gates_total']}",
                    "checks_passed": f"{summary['checks_passed']}/{summary['checks_total']}",
                    "digests": digests,
                    "elapsed_s": round(elapsed, 2),
                },
                indent=2,
                sort_keys=True,
            )
        )
        return

    t0 = time.perf_counter()
    summary, _, _ = execute_experiment(smoke=True, workers=args.workers)
    elapsed = time.perf_counter() - t0
    compact = {
        "split": summary["split"],
        "verdict": summary["verdict"],
        "gates_passed": f"{summary['gates_passed']}/{summary['gates_total']}",
        "checks_passed": f"{summary['checks_passed']}/{summary['checks_total']}",
        "elapsed_s": round(elapsed, 2),
        "failed_checks": [
            f"{gk}:{ck}"
            for gk, gv in summary["gates"].items()
            for ck, ok in gv["checks"].items()
            if not ok
        ],
        "gate2_metrics": summary["gates"]["gate2_blind_window_amgm_single_target"]["metrics"],
        "gate3_metrics": summary["gates"]["gate3_blind_window_multi_target"]["metrics"],
        "gate4_metrics": summary["gates"]["gate4_multi_diagnostic_spectral_bank"]["metrics"],
    }
    print(json.dumps(compact, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
