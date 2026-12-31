"""Standalone live interleaved A-B-C / C-B-A single-threaded 3D wall-clock benchmark for Experiment MS-4.

Measures real end-to-end wall-clock execution time (INCLUDING all 3-level 3D adaptive octree splits,
merges, one-level face grading [|lvl_p - lvl_q| <= 1, width ratio 4:1], and sparse edge rebuilds) against the gold-standard direct
contiguous 3D vectorized fine ground-truth solver across lattice sizes:
    32^3  (    32,768 living oscillators)
    64^3  (   262,144 living oscillators — uniform & heterogeneous 3D slab)
    128^3 ( 2,097,152 living oscillators — uniform & heterogeneous 3D slab!)
Kept strictly separate from the bit-exact deterministic SHA-256 physics archive because wall-clock
timings depend on host CPU clock and load.
"""
from __future__ import annotations

import os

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

from experiments.multiscale_living_coupling.multiscale_3d_living_waves import physics, worlds


def _make_case(side_l: int, heterogeneous: bool, seed: int) -> Dict[str, Any]:
    r_fast = 22.0 if heterogeneous else 14.5
    r_slow = 7.5 if heterogeneous else 14.5
    if_x = (side_l // 2 + 2) if heterogeneous else -1
    med = physics.LivingMedium3D(side_l, "slab" if heterogeneous else "uniform", r_fast, r_slow, interface_x=if_x)
    rng = worlds.rng_stream(seed, worlds.DOMAIN_SIM_INIT)
    x0 = (0.40 * side_l) if heterogeneous else (0.32 * side_l)
    y0 = 0.50 * side_l
    z0 = 0.50 * side_l
    th0, v0 = physics.init_wave_packet_3d(
        side_l, x0, y0, z0, 1.30, 3.6, 4.4, 0.30 if heterogeneous else 0.36,
        0.22 if heterogeneous else 0.12, -0.08, med.j_eq_fast,
    )
    kx0, ky0, kz0 = physics.init_living_bonds_3d(rng, th0, med, 0.02)
    return {
        "side_l": side_l,
        "kind": "het_slab_3d" if heterogeneous else "uniform_3d",
        "medium": med,
        "th0": th0, "v0": v0, "kx0": kx0, "ky0": ky0, "kz0": kz0,
        "dt": 0.050,
        "n_steps": 60,
        "gamma": 0.015,
        "eta_k": 0.30,
    }


def _time_one(case: Dict[str, Any], solver: str) -> Tuple[float, Dict[str, Any]]:
    t0 = time.perf_counter()
    if solver == "fine_gt":
        out = physics.run_fine_gt_3d(
            case["th0"], case["v0"], case["kx0"], case["ky0"], case["kz0"],
            case["medium"], case["gamma"], case["eta_k"], case["dt"], case["n_steps"],
        )
    else:
        out = physics.run_sparse_3level_living_3d(
            case["th0"], case["v0"], case["kx0"], case["ky0"], case["kz0"],
            case["medium"], case["gamma"], case["eta_k"], case["dt"], case["n_steps"], solver,
        )
    return time.perf_counter() - t0, out


def run_wallclock_benchmark(reps: int = 3) -> Dict[str, Any]:
    specs = [
        (32, False, 6100701),
        (64, False, 6100702),
        (64, True, 6100703),
        (128, False, 6100704),
        (128, True, 6100705),
    ]
    rows: List[Dict[str, Any]] = []
    for side_l, het, seed in specs:
        case = _make_case(side_l, het, seed)
        # Warm-up (1 rep on 128^3 fine is expensive so warm-up sparse + 1 fine rep)
        _time_one(case, "kirchhoff_3lvl_kn")
        _time_one(case, "kirchhoff_2lvl_kn")
        if side_l < 128:
            _time_one(case, "fine_gt")

        n_rep = reps if side_l < 128 else min(reps, 2)
        times: Dict[str, List[float]] = {"fine_gt": [], "kirchhoff_3lvl_kn": [], "kirchhoff_2lvl_kn": []}
        last_out: Dict[str, Dict[str, Any]] = {}
        for rep in range(n_rep):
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
        ev3 = physics.eval_3d_vs_gt(last_out["kirchhoff_3lvl_kn"], last_out["fine_gt"], case["medium"])
        row = {
            "side_l": side_l,
            "n_fine_sites": side_l ** 3,
            "kind": case["kind"],
            "n_steps": case["n_steps"],
            "reps": n_rep,
            "median_fine_ms": 1000.0 * med_fine,
            "median_3lvl_ms": 1000.0 * med_3lvl,
            "median_2lvl_ms": 1000.0 * med_2lvl,
            "speedup_3lvl_vs_fine": med_fine / max(med_3lvl, 1e-9),
            "speedup_2lvl_vs_fine": med_fine / max(med_2lvl, 1e-9),
            "speedup_3lvl_vs_2lvl": med_2lvl / max(med_3lvl, 1e-9),
            "mean_active_dof_3lvl": ev3["mean_active_dof"],
            "mean_active_dof_2lvl": float(last_out["kirchhoff_2lvl_kn"]["mean_active_dof"]),
            "memory_ratio_3lvl": ev3["memory_compression_ratio"],
            "work_ratio_3lvl": ev3["work_compression_ratio"],
            "th_rms_3lvl": ev3["th_rms"],
        }
        rows.append(row)
        print(
            f"[3D BENCH L={side_l:3d}^3 ({side_l**3:9,d}) {case['kind']:11s}] "
            f"fine={row['median_fine_ms']:8.1f}ms  3lvl={row['median_3lvl_ms']:6.1f}ms ({row['speedup_3lvl_vs_fine']:6.2f}x)  "
            f"2lvl={row['median_2lvl_ms']:7.1f}ms ({row['speedup_2lvl_vs_fine']:5.2f}x)  "
            f"3v2={row['speedup_3lvl_vs_2lvl']:4.2f}x  mem={row['memory_ratio_3lvl']:6.1f}x  dof={row['mean_active_dof_3lvl']*100:.3f}%",
            flush=True,
        )

    r64_u = next(r for r in rows if r["side_l"] == 64 and r["kind"] == "uniform_3d")
    r64_h = next(r for r in rows if r["side_l"] == 64 and r["kind"] == "het_slab_3d")
    r128_u = next(r for r in rows if r["side_l"] == 128 and r["kind"] == "uniform_3d")
    r128_h = next(r for r in rows if r["side_l"] == 128 and r["kind"] == "het_slab_3d")
    passed = bool(
        r64_u["speedup_3lvl_vs_fine"] >= 8.0
        and r64_h["speedup_3lvl_vs_fine"] >= 6.0
        and r128_u["speedup_3lvl_vs_fine"] >= 40.0
        and r128_h["speedup_3lvl_vs_fine"] >= 30.0
        and r128_u["speedup_3lvl_vs_2lvl"] >= 3.5
        and r128_h["speedup_3lvl_vs_2lvl"] >= 3.0
        and r128_u["memory_ratio_3lvl"] >= 50.0
        and r128_h["memory_ratio_3lvl"] >= 40.0
    )
    return {
        "benchmark": "MS-4 live interleaved A-B-C / C-B-A single-threaded 3D wall-clock scaling",
        "hardware_dependent": True,
        "thread_env": {k: os.environ.get(k) for k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS")},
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
        raise RuntimeError("3D wall-clock benchmark failed pre-registered speedup thresholds!")
    print("3D WALL-CLOCK BENCHMARK PASSED")


if __name__ == "__main__":
    main()
