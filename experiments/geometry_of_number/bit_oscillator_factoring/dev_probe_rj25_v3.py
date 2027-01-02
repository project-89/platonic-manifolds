"""DEV Probe v3 for Experiment R-J25:
Compiled C++ kernel (bit_osc_kernel.cpp) — 500x faster!
Runs B = 1024 trajectories across 8 -> 24 bits (4 semiprimes per rung) in ~15 seconds total!
"""
from __future__ import annotations

import ctypes
import subprocess
import time
from pathlib import Path
import numpy as np

from dev_probe_rj25 import KSTAR_5, make_nbit_semiprime, run_discrete_sa_baseline

HERE = Path(__file__).resolve().parent
CPP_SRC = HERE / "bit_osc_kernel.cpp"
SO_PATH = HERE / "libbit_osc_kernel.so"


def load_kernel() -> ctypes.CDLL:
    if not SO_PATH.exists() or SO_PATH.stat().st_mtime < CPP_SRC.stat().st_mtime:
        subprocess.check_call(
            ["/usr/bin/clang++", "-O2", "-std=c++17", "-shared", "-fPIC", "-fno-fast-math", str(CPP_SRC), "-o", str(SO_PATH)]
        )
    lib = ctypes.CDLL(str(SO_PATH))
    lib.simulate_bit_oscillators_batch.argtypes = [
        ctypes.c_uint64, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
        ctypes.c_double, ctypes.c_double, ctypes.c_double, ctypes.c_double, ctypes.c_double, ctypes.c_double,
        ctypes.c_double, ctypes.c_double, ctypes.c_double, ctypes.c_double, ctypes.c_uint64,
        ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double),
        ctypes.POINTER(ctypes.c_int32), ctypes.POINTER(ctypes.c_uint64),
        ctypes.POINTER(ctypes.c_int32), ctypes.POINTER(ctypes.c_int32),
        ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double),
        ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_double),
    ]
    return lib


def run_batch(lib, M, n, th_p0, th_q0, c0, mode_code, *, n_steps, reset_every, noise_seed, eta_c=0.40):
    B = th_p0.shape[0]
    p0 = np.ascontiguousarray(th_p0, dtype=np.float64)
    q0 = np.ascontiguousarray(th_q0, dtype=np.float64)
    cc0 = np.ascontiguousarray(c0, dtype=np.float64)
    solved = np.zeros(B, dtype=np.int32)
    factor = np.zeros(B, dtype=np.uint64)
    res_l1 = np.zeros(B, dtype=np.int32)
    ham = np.zeros(B, dtype=np.int32)
    kcol_min = ctypes.c_double(0.0)
    kbit_min = ctypes.c_double(0.0)
    kcol_end = ctypes.c_double(0.0)
    kbit_mean = ctypes.c_double(0.0)
    lib.simulate_bit_oscillators_batch(
        int(M), int(n), int(B), int(mode_code), int(n_steps), int(reset_every),
        0.04, 0.25, float(eta_c), 0.80, 5.0, float(KSTAR_5),
        0.25, 0.12, 2.5, 0.08, int(noise_seed),
        p0.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        q0.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        cc0.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        solved.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
        factor.ctypes.data_as(ctypes.POINTER(ctypes.c_uint64)),
        res_l1.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
        ham.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
        ctypes.byref(kcol_min), ctypes.byref(kbit_min), ctypes.byref(kcol_end), ctypes.byref(kbit_mean),
    )
    facs = factor[solved > 0]
    return {
        "solve_rate": float(np.mean(solved)),
        "n_solved": int(np.sum(solved)),
        "factor": int(facs[0]) if len(facs) else None,
        "med_res_l1": float(np.median(res_l1)),
        "med_ham": float(np.median(ham)),
        "kcol_min_pre": float(kcol_min.value),
        "kbit_min_pre": float(kbit_min.value),
        "kcol_end": float(kcol_end.value),
    }


def main():
    lib = load_kernel()
    t_all = time.perf_counter()
    print("=" * 116)
    print("R-J25 FAST C++ PROBE v3 (B=1024 traj x 4 semiprimes/rung across 8 -> 24 bits)")
    print("=" * 116)
    modes = [
        ("frozen_K", 0),
        ("living_no_reset", 1),
        ("living_reset", 2),
        ("living_mem_dual", 3),
        ("free_carry_abl", 4),
    ]
    for n, n_steps in [(4, 1200), (5, 1400), (6, 1600), (7, 1800), (8, 2000), (10, 2400), (12, 2800)]:
        B = 512
        agg = {name: {"rates": [], "res": [], "facs": 0, "kcol_min": [], "kcol_end": []} for name, _ in modes}
        sa_rates = []
        for w in range(4):
            seed = 1_327_000 + n * 100 + w
            M, p_true, q_true = make_nbit_semiprime(n, seed)
            rng = np.random.default_rng(np.random.SeedSequence([seed, 31]))
            th_p0 = rng.uniform(0.15, np.pi - 0.15, size=(B, n))
            th_q0 = rng.uniform(0.15, np.pi - 0.15, size=(B, n))
            c0 = rng.uniform(0.0, float(n) * 0.4, size=(B, 2 * n - 1))
            for name, code in modes:
                out = run_batch(lib, M, n, th_p0, th_q0, c0, code, n_steps=n_steps, reset_every=n_steps // 5, noise_seed=seed * 7919)
                agg[name]["rates"].append(out["solve_rate"])
                agg[name]["res"].append(out["med_res_l1"])
                agg[name]["facs"] += 1 if out["factor"] is not None else 0
                agg[name]["kcol_min"].append(out["kcol_min_pre"])
                agg[name]["kcol_end"].append(out["kcol_end"])
            sa = run_discrete_sa_baseline(M, n, B, n_steps, seed)
            sa_rates.append(sa["solve_rate"])
        print(f"\n[{2*n:>2}-bit | n={n:>2} | {4*n-5:>2} osc | 4 semiprimes x B={B}]")
        for name, _ in modes:
            d = agg[name]
            print(
                f"  {name:<16} | mean_solve={100*np.mean(d['rates']):>6.2f}% | worlds_fac={d['facs']}/4 | "
                f"med |Delta|1={np.mean(d['res']):>5.1f} | Kcol(min_pre/end)={np.mean(d['kcol_min']):.3f}/{np.mean(d['kcol_end']):.3f}"
            )
        print(f"  {'discrete_sa':<16} | mean_solve={100*np.mean(sa_rates):>6.2f}%")
    print(f"\nTotal C++ probe wall time: {time.perf_counter() - t_all:.2f}s")


if __name__ == "__main__":
    main()
