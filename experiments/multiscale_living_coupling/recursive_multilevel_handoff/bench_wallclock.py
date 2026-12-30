"""Standalone live interleaved A-B-C / C-B-A single-threaded wall-clock speedup benchmark for Experiment MS-3.

Measures real end-to-end wall-clock execution time (INCLUDING all 3-level adaptive splits, merges,
2:1 balance enforcement, and sparse edge rebuilds) against the gold-standard direct contiguous 2D
vectorized fine ground-truth solver across lattice sizes L in {64, 128, 256} (both uniform and
heterogeneous slab media). Kept strictly separate from the bit-exact deterministic SHA-256 physics
archive because wall-clock timings depend on host CPU clock and load.
"""
from __future__ import annotations

import os

# Enforce single-threaded BLAS/OMP strictly BEFORE importing NumPy/SciPy
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["VECLIB_MAXIMUM_THREADS"] = "1"
os.environ["NUMEXPR_NUM_THREADS"] = "1"

import argparse
import json
from pathlib import Path
import platform
import sys
import time
from typing import Any, Dict, List, Tuple
import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[3]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from experiments.multiscale_living_coupling.recursive_multilevel_handoff import physics, worlds


def _make_case(side_l: int, heterogeneous: bool, seed: int) -> Dict[str, Any]:
    r_fast = 22.0 if heterogeneous else 14.5
    r_slow = 7.5 if heterogeneous else 14.5
    if_x = (side_l // 2 + 2) if heterogeneous else -1
    med = physics.LivingMedium(side_l, "slab" if heterogeneous else "uniform", r_fast, r_slow, interface_x=if_x)
    rng = worlds.rng_stream(seed, worlds.DOMAIN_SIM_INIT)
    x0 = 0.35 * side_l if heterogeneous else 0.28 * side_l
    y0 = 0.50 * side_l
    th0, v0 = physics.init_wave_packet_unidirectional(
        side_l, x0, y0, 1.30, 4.6, 5.8, 0.38, 0.06, med.j_eq_fast, 1.0
    )
    kx0, ky0 = physics.init_living_bonds_fine(rng, th0, med, 0.04)
    return {
        "side_l": side_l,
        "kind": "het_slab" if heterogeneous else "uniform",
        "medium": med,
        "th0": th0,
        "v0": v0,
        "kx0": kx0,
        "ky0": ky0,
        "dt": 0.040 if heterogeneous else 0.050,
        "n_steps": 160,
        "gamma": 0.015,
        "eta_k": 0.30,
    }


def _time_one(case: Dict[str, Any], solver: str) -> Tuple[float, Dict[str, Any]]:
    t0 = time.perf_counter()
    if solver == "fine_gt":
        out = physics.run_fine_gt_2d(
            case["th0"], case["v0"], case["kx0"], case["ky0"], case["medium"],
            1.0, case["gamma"], case["eta_k"], case["dt"], case["n_steps"],
        )
    else:
        out = physics.run_sparse_3level_living(
            case["th0"], case["v0"], case["kx0"], case["ky0"], case["medium"],
            1.0, case["gamma"], case["eta_k"], case["dt"], case["n_steps"], solver,
        )
    return time.perf_counter() - t0, out


def run_wallclock_benchmark(reps: int = 3) -> Dict[str, Any]:
    """Run warm-up + interleaved A-B-C / C-B-A wall-clock trials across L in {64, 128, 256}."""
    specs = [
        (64, False, 5100701),
        (128, False, 5100702),
        (128, True, 5100703),
        (256, False, 5100704),
        (256, True, 5100705),
    ]
    rows: List[Dict[str, Any]] = []
    for side_l, het, seed in specs:
        case = _make_case(side_l, het, seed)
        # Warm-up (discarded)
        _time_one(case, "fine_gt")
        _time_one(case, "kirchhoff_3lvl_kn")
        _time_one(case, "kirchhoff_2lvl_kn")

        times: Dict[str, List[float]] = {"fine_gt": [], "kirchhoff_3lvl_kn": [], "kirchhoff_2lvl_kn": []}
        last_out: Dict[str, Dict[str, Any]] = {}
        for rep in range(reps):
            order = ("fine_gt", "kirchhoff_3lvl_kn", "kirchhoff_2lvl_kn") if (rep % 2 == 0) else (
                "kirchhoff_2lvl_kn", "kirchhoff_3lvl_kn", "fine_gt"
            )
            for s in order:
                dt_s, out = _time_one(case, s)
                times[s].append(float(dt_s))
                last_out[s] = out

        med_fine = float(np.median(times["fine_gt"]))
        med_3lvl = float(np.median(times["kirchhoff_3lvl_kn"]))
        med_2lvl = float(np.median(times["kirchhoff_2lvl_kn"]))
        row = {
            "side_l": side_l,
            "n_fine_sites": side_l * side_l,
            "kind": case["kind"],
            "n_steps": case["n_steps"],
            "reps": reps,
            "median_fine_ms": 1000.0 * med_fine,
            "median_3lvl_ms": 1000.0 * med_3lvl,
            "median_2lvl_ms": 1000.0 * med_2lvl,
            "speedup_3lvl_vs_fine": med_fine / max(med_3lvl, 1e-9),
            "speedup_2lvl_vs_fine": med_fine / max(med_2lvl, 1e-9),
            "speedup_3lvl_vs_2lvl": med_2lvl / max(med_3lvl, 1e-9),
            "mean_active_dof_3lvl": float(last_out["kirchhoff_3lvl_kn"]["mean_active_dof"]),
            "mean_active_dof_2lvl": float(last_out["kirchhoff_2lvl_kn"]["mean_active_dof"]),
            "memory_ratio_3lvl": float(last_out["fine_gt"]["state_bytes"]) / max(float(last_out["kirchhoff_3lvl_kn"]["mean_state_bytes"]), 1.0),
            "work_ratio_3lvl": float(last_out["fine_gt"]["bond_evals"]) / max(float(last_out["kirchhoff_3lvl_kn"]["bond_evals"]), 1.0),
        }
        rows.append(row)
        print(
            f"[BENCH L={side_l:3d} {case['kind']:8s}] fine={row['median_fine_ms']:7.1f}ms  "
            f"3lvl={row['median_3lvl_ms']:6.1f}ms ({row['speedup_3lvl_vs_fine']:5.2f}x)  "
            f"2lvl={row['median_2lvl_ms']:6.1f}ms ({row['speedup_2lvl_vs_fine']:4.2f}x)  "
            f"3v2={row['speedup_3lvl_vs_2lvl']:4.2f}x  mem={row['memory_ratio_3lvl']:5.2f}x"
        )

    # Pre-registered live hardware speedup sanity thresholds (both uniform and heterogeneous media!)
    r128_u = next(r for r in rows if r["side_l"] == 128 and r["kind"] == "uniform")
    r128_h = next(r for r in rows if r["side_l"] == 128 and r["kind"] == "het_slab")
    r256_u = next(r for r in rows if r["side_l"] == 256 and r["kind"] == "uniform")
    r256_h = next(r for r in rows if r["side_l"] == 256 and r["kind"] == "het_slab")
    passed = bool(
        r128_u["speedup_3lvl_vs_fine"] >= 2.5
        and r128_h["speedup_3lvl_vs_fine"] >= 2.5
        and r256_u["speedup_3lvl_vs_fine"] >= 5.0
        and r256_h["speedup_3lvl_vs_fine"] >= 5.0
        and r256_u["speedup_3lvl_vs_2lvl"] >= 2.5
        and r256_h["speedup_3lvl_vs_2lvl"] >= 2.5
    )
    return {
        "benchmark": "MS-3 live interleaved A-B-C / C-B-A single-threaded wall-clock scaling",
        "hardware_dependent": True,
        "thread_env": {
            "OMP_NUM_THREADS": os.environ.get("OMP_NUM_THREADS"),
            "OPENBLAS_NUM_THREADS": os.environ.get("OPENBLAS_NUM_THREADS"),
            "MKL_NUM_THREADS": os.environ.get("MKL_NUM_THREADS"),
            "VECLIB_MAXIMUM_THREADS": os.environ.get("VECLIB_MAXIMUM_THREADS"),
            "NUMEXPR_NUM_THREADS": os.environ.get("NUMEXPR_NUM_THREADS"),
        },
        "platform": platform.platform(),
        "python": platform.python_version(),
        "numpy": np.__version__,
        "passed": passed,
        "rows": rows,
    }


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--reps", type=int, default=3)
    p.add_argument("--out", type=Path, default=None)
    args = p.parse_args()
    res = run_wallclock_benchmark(reps=args.reps)
    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(res, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        print(f"WROTE {args.out}")
    if not res["passed"]:
        raise RuntimeError("Wall-clock benchmark failed pre-registered speedup thresholds!")
    print("WALL-CLOCK BENCHMARK PASSED")


if __name__ == "__main__":
    main()
