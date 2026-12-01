#!/usr/bin/env python3
"""
Overnight Pillar 3 (v2 — Fable 5.2 P0-2 / P1-1 / P2-12 / P2-13 / P2-14 Closed)
Strictly Causal O(T D^2) Sherman–Morrison Resolvent / Burg Log-Det Lohe
===============================================================================
Single deterministic driver (pinned single-threaded BLAS) generating the entire
`results_causal_sherman_morrison_burg.json` in one run:

  1. Exact algebraic & causality invariants (FP64 AND FP32):
     - Sherman-Morrison ||S_t P_t - I||_F and ||P_t z_t - u/(1+q)||
     - Matrix Determinant Lemma |log det(S_T) - D log(eps_0) - sum log(1+q_t)|
     - Spherical tangent equivalence ||proj_T(+eps_0 (G+eps_0 I)^{-1} z) + proj_T(G(G+eps_0 I)^{-1} z)||
     - Gate 0 strict causality (0.0e+00 future leakage across S=16 dynamic steps in FP64 & FP32)
       for BOTH `mode="burg"` AND `mode="huber"`.
  2. Deep recurrent anti-collapse stability (S = 0..64, T = 128, D = 32).
  3. Fair head-to-head MQAR comparison across m ∈ {16, 32, 48} (D ∈ {32, 64, 128}):
     - `attractive_only` (gamma=0)
     - `causal_nem_running` (FAIR O(T D^2) running-sum nematic from `zero_nn/causal_nematic.py`!)
     - `causal_nem_cumsum_legacy` (materialized (T, D, D) cumsum baseline, clearly labeled)
     - `causal_burg_small_ridge` (eps_0 = 0.5 — documents the genuine low-rank MQAR failure mode!)
     - `huber_sm` (exact O(T D^2) Sherman-Morrison Huber-Resolvent across clean fixed-gamma=8.0
       ridge grid eps_0 ∈ {20, 40, 80, 120, 240}!)

Outputs: `experiments/zero_nn_e7_frontier/results_causal_sherman_morrison_burg.json`
"""
from __future__ import annotations

import os

os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["VECLIB_MAXIMUM_THREADS"] = "1"

import json
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np

E7_ROOT = Path(__file__).resolve().parent
PM_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(E7_ROOT))
sys.path.insert(0, str(PM_ROOT))

from bench_causal_prefix_nematic import causal_lohe_rollout, make_causal_attention_coupling
from zero_nn import (
    causal_prefix_nematic_force,
    causal_sherman_morrison_resolvent_force,
    causal_sherman_morrison_rollout,
)


def row_l2(X: np.ndarray, eps: float = 1e-12) -> np.ndarray:
    n = np.linalg.norm(X, axis=-1, keepdims=True)
    return X / np.maximum(n, eps)


def pr_of(Z: np.ndarray) -> float:
    Z64 = Z.astype(np.float64)
    Zc = Z64 - Z64.mean(axis=0, keepdims=True)
    sv = np.linalg.svd(Zc, compute_uv=False)
    p = (sv ** 2) / max(float(np.sum(sv ** 2)), 1e-12)
    return float(1.0 / np.sum(p ** 2))


def causal_nem_running_step(Z: np.ndarray, A: np.ndarray, gamma_nem: float, dt: float = 0.25) -> np.ndarray:
    """Fair O(T D^2) running-sum causal nematic step using zero_nn.causal_prefix_nematic_force."""
    att = A @ Z
    rep = causal_prefix_nematic_force(Z, gamma_nem=gamma_nem, ema_decay=None)
    G = att + rep
    V = G - np.sum(G * Z, axis=1, keepdims=True) * Z
    return row_l2(Z + dt * V)


def test_all_invariants() -> Dict[str, Any]:
    print("=== [1] EXACT SHERMAN-MORRISON, DET LEMMA, SPHERICAL EQUIV & GATE-0 CAUSALITY ===", flush=True)
    rng = np.random.default_rng(20261129)
    T, D = 64, 32
    eps_0 = 0.5
    Z64 = row_l2(rng.standard_normal((T, D)))

    # 1. FP64 exact Sherman-Morrison & Matrix Determinant Lemma
    P = np.eye(D) / eps_0
    S = np.eye(D) * eps_0
    max_inv_fp64, max_pz_fp64, min_denom, sum_gains = 0.0, 0.0, 1e9, 0.0
    for t in range(T):
        zt = Z64[t]
        u = P @ zt
        q = float(zt @ u)
        min_denom = min(min_denom, 1.0 + q)
        sum_gains += float(np.log1p(q))
        S = S + np.outer(zt, zt)
        P_new = P - np.outer(u, u) / (1.0 + q)
        max_inv_fp64 = max(max_inv_fp64, float(np.linalg.norm(S @ P_new - np.eye(D), ord="fro")))
        max_pz_fp64 = max(max_pz_fp64, float(np.linalg.norm(P_new @ zt - u / (1.0 + q))))
        P = P_new
    _, ld_S = np.linalg.slogdet(S)
    det_lemma_err = abs((ld_S - D * float(np.log(eps_0))) - sum_gains)
    assert min_denom >= 1.0 - 1e-15
    assert max_inv_fp64 < 1e-12
    assert max_pz_fp64 < 1e-12
    assert det_lemma_err < 1e-12

    # 2. FP32 Sherman-Morrison precision drift audit (P2-12)
    fp32_drift = {}
    for T_fp32 in (64, 128, 512):
        Z32 = row_l2(rng.standard_normal((T_fp32, D)).astype(np.float32), eps=1e-7).astype(np.float32)
        P32 = np.eye(D, dtype=np.float32) / np.float32(eps_0)
        S32 = np.eye(D, dtype=np.float32) * np.float32(eps_0)
        for t in range(T_fp32):
            zt = Z32[t]
            u = P32 @ zt
            q = np.float32(np.dot(zt, u))
            S32 = S32 + np.outer(zt, zt)
            P32 = P32 - np.outer(u, u) / (np.float32(1.0) + q)
        fp32_drift[f"T={T_fp32}"] = float(np.linalg.norm(S32 @ P32 - np.eye(D, dtype=np.float32), ord="fro"))

    # 3. Spherical tangent Resolvent <-> Huber-Nematic equivalence (FP64)
    G_test = Z64[:20].T @ Z64[:20]
    z_t = Z64[20]
    eps_t = 15.0
    M_inv = np.linalg.inv(G_test + eps_t * np.eye(D))
    v1 = eps_t * (M_inv @ z_t); v1 -= np.dot(v1, z_t) * z_t
    v2 = (G_test @ M_inv) @ z_t; v2 -= np.dot(v2, z_t) * z_t
    sph_err = float(np.linalg.norm(v1 + v2))
    assert sph_err < 1e-14

    # 4. Gate 0 strict causality across S=16 dynamic steps in FP64 & FP32 for BOTH modes (P1-1, P1-3)
    causality: Dict[str, Dict[str, float]] = {}
    for dt_name, dtype in [("fp64", np.float64), ("fp32", np.float32)]:
        causality[dt_name] = {}
        Z0 = row_l2(rng.standard_normal((T, D)).astype(dtype), eps=1e-7).astype(dtype)
        for mode, g_eff, e0 in [("burg", 1.5, 0.5), ("huber", 6.0, 60.0)]:
            def run_dyn(Z_in: np.ndarray) -> np.ndarray:
                Z = Z_in.copy()
                for _ in range(16):
                    A = make_causal_attention_coupling(Z, beta=2.5)
                    Z, _ = causal_sherman_morrison_rollout(Z, A, gamma_eff=g_eff, eps_0=e0, steps=1, dt=0.25, mode=mode)
                return Z

            Z_clean = run_dyn(Z0)
            worst = 0.0
            for t_cut in (0, 7, 15, 31, 48, 62):
                Z_pert = Z0.copy()
                Z_pert[t_cut + 1 :] = row_l2(rng.standard_normal((T - t_cut - 1, D)).astype(dtype), eps=1e-7).astype(dtype)
                Z_out = run_dyn(Z_pert)
                worst = max(worst, float(np.max(np.abs(Z_clean[: t_cut + 1] - Z_out[: t_cut + 1]))))
            assert worst == 0.0, f"CAUSALITY VIOLATION ({dt_name}, {mode}): {worst}"
            causality[dt_name][mode] = worst
        print(f"  Gate 0 ({dt_name}, S=16): burg={causality[dt_name]['burg']:.1e}, huber={causality[dt_name]['huber']:.1e} -> PASS", flush=True)

    print(
        f"  FP64: ||S_t P_t - I||_F={max_inv_fp64:.2e} | ||P_t z_t - u/(1+q)||={max_pz_fp64:.2e} | det_lemma={det_lemma_err:.2e} | sph_equiv={sph_err:.2e}",
        flush=True,
    )
    print(f"  FP32 inv drift: {fp32_drift}", flush=True)
    return {
        "fp64_max_sherman_morrison_inv_err_fro": max_inv_fp64,
        "fp64_max_pz_identity_err": max_pz_fp64,
        "fp64_matrix_det_lemma_telescoping_err": det_lemma_err,
        "fp64_spherical_resolvent_huber_equiv_err": sph_err,
        "min_sherman_morrison_denom": round(min_denom, 6),
        "total_kalman_info_gain_nats": round(sum_gains, 4),
        "fp32_sherman_morrison_inv_drift_fro": {k: round(v, 7) for k, v in fp32_drift.items()},
        "gate0_causality_max_abs_diff": causality,
    }


def bench_deep_anticollapse_S64() -> Dict[str, Any]:
    print("\n=== [2] DEEP RECURRENT ANTI-COLLAPSE (S = 0..64, T = 128, D = 32) ===", flush=True)
    rng = np.random.default_rng(42)
    T, D = 128, 32
    topics = row_l2(rng.standard_normal((8, D)))
    seq_topics = rng.integers(0, 8, size=T)
    Z0 = row_l2(0.75 * topics[seq_topics] + 0.65 * row_l2(rng.standard_normal((T, D))))

    configs = [
        ("attractive_only", "run", 0.0, 0.0),
        ("causal_nem_run_g=2.0", "run", 2.0, 0.0),
        ("causal_nem_run_g=4.0", "run", 4.0, 0.0),
        ("causal_nem_run_g=8.0", "run", 8.0, 0.0),
        ("causal_burg_a=0.5", "burg", 0.5, 0.5),
        ("causal_burg_a=1.0", "burg", 1.0, 0.5),
        ("causal_burg_a=2.0", "burg", 2.0, 0.5),
        ("huber_sm_g=8.0_eps=80", "huber", 8.0, 80.0),
    ]
    res = {}
    for name, kind, p1, p2 in configs:
        Z = Z0.copy()
        prs = {}
        for s in range(0, 65):
            if s in (0, 8, 16, 32, 64):
                prs[f"S={s}"] = round(pr_of(Z), 2)
            if s < 64:
                A = make_causal_attention_coupling(Z, beta=2.5)
                if kind == "run":
                    Z = causal_nem_running_step(Z, A, gamma_nem=p1, dt=0.25)
                else:
                    Z, _ = causal_sherman_morrison_rollout(Z, A, gamma_eff=p1, eps_0=p2, steps=1, dt=0.25, mode=kind)
        res[name] = {"PR_by_depth": prs, "retention_S64_over_S0": round(prs["S=64"] / prs["S=0"], 3)}
        print(f"  {name:24s} | PR: S0={prs['S=0']:5.2f} -> S16={prs['S=16']:5.2f} -> S32={prs['S=32']:5.2f} -> S64={prs['S=64']:5.2f}", flush=True)
    return res


def run_mqar_suite(m_pairs: int, D: int, max_S: int = 32, n_trials: int = 25) -> Dict[str, Any]:
    print(f"\n=== [3] FAIR ZERO-NN CAUSAL MQAR (m={m_pairs}, T={3*m_pairs}, D={D}, S=1..{max_S}, 1-thread) ===", flush=True)
    rng_master = np.random.default_rng(20261129 + 100 * m_pairs + D)
    trials = []
    for _ in range(n_trials):
        common_cone = row_l2(rng_master.standard_normal((1, D)))
        keys = row_l2(0.55 * common_cone + 0.835 * row_l2(rng_master.standard_normal((m_pairs, D))))
        vals = row_l2(0.55 * common_cone + 0.835 * row_l2(rng_master.standard_normal((m_pairs, D))))
        T = 3 * m_pairs
        Z0 = np.zeros((T, D), dtype=np.float64)
        for i in range(m_pairs):
            Z0[2 * i] = keys[i]
            Z0[2 * i + 1] = row_l2(0.65 * vals[i] + 0.35 * keys[i])
        perm = rng_master.permutation(m_pairs)
        for qi, ti in enumerate(perm):
            Z0[2 * m_pairs + qi] = row_l2(keys[ti] + 0.15 * rng_master.standard_normal(D))
        trials.append((Z0, vals, perm))

    configs = [
        ("attractive_only", "run", 0.0, 0.0),
        ("causal_nem_run_g=4.0", "run", 4.0, 0.0),
        ("causal_nem_run_g=8.0", "run", 8.0, 0.0),
        ("causal_nem_cumsum_g=8.0", "cumsum", 8.0, 0.0),
        ("causal_burg_a=1.0_e0.5", "burg", 1.0, 0.5),
        # Clean fixed-gamma=8.0 ridge grid (P2-13!)
        ("huber_sm_g=8.0_e=20", "huber", 8.0, 20.0),
        ("huber_sm_g=8.0_e=40", "huber", 8.0, 40.0),
        ("huber_sm_g=8.0_e=80", "huber", 8.0, 80.0),
        ("huber_sm_g=8.0_e=120", "huber", 8.0, 120.0),
        ("huber_sm_g=8.0_e=240", "huber", 8.0, 240.0),
    ]
    out = {}
    checkpoints = [4, 16, max_S]
    for name, kind, p1, p2 in configs:
        accs = {s: [] for s in checkpoints}
        margins_end, prs_end = [], []
        t0 = time.perf_counter()
        for Z0, vals, perm in trials:
            Z = Z0.copy()
            T = len(Z)
            for s in range(1, max_S + 1):
                S_ind = np.full((T, T), -1e9, dtype=np.float64)
                for t in range(1, T):
                    S_ind[t, 1 : t + 1] = 6.0 * (Z[t] @ Z[:t].T)
                    S_ind[t, t] = max(S_ind[t, t], 1.0)
                S_ind[0, 0] = 1.0
                S_ind -= S_ind.max(axis=1, keepdims=True)
                E = np.exp(S_ind)
                E[np.triu(np.ones((T, T), dtype=bool), k=1)] = 0.0
                A = E / np.maximum(E.sum(axis=1, keepdims=True), 1e-12)
                if kind == "run":
                    Z = causal_nem_running_step(Z, A, gamma_nem=p1, dt=0.25)
                elif kind == "cumsum":
                    Z, _ = causal_lohe_rollout(Z, A, gamma_nem=p1, steps=1, dt=0.25, decay=1.0)
                else:
                    Z, _ = causal_sherman_morrison_rollout(Z, A, gamma_eff=p1, eps_0=p2, steps=1, dt=0.25, mode=kind)
                if s in accs:
                    sim_v = Z[2 * m_pairs :] @ vals.T
                    preds = np.argmax(sim_v, axis=1)
                    accs[s].append(float(np.mean(preds == perm)))
                    if s == max_S:
                        ms = [float(sim_v[qi, ti] - np.max(np.delete(sim_v[qi], ti))) for qi, ti in enumerate(perm)]
                        margins_end.append(float(np.mean(ms)))
                        prs_end.append(pr_of(Z))
        elapsed = time.perf_counter() - t0
        rec = {
            **{f"acc_S{s}": round(float(np.mean(accs[s])), 4) for s in checkpoints},
            f"margin_S{max_S}": round(float(np.mean(margins_end)), 4),
            f"PR_S{max_S}": round(float(np.mean(prs_end)), 2),
            "sec": round(elapsed, 2),
        }
        out[name] = rec
        print(
            f"  {name:24s} | @S4={rec['acc_S4']*100:5.1f}% | @S16={rec['acc_S16']*100:5.1f}% | @S32={rec['acc_S32']*100:5.1f}% | PR32={rec['PR_S32']:5.1f} | {elapsed:4.1f}s",
            flush=True,
        )
    return out


def main() -> None:
    t0 = time.perf_counter()
    res = {
        "version": "causal_sherman_morrison_burg_2.0.0",
        "single_thread_pinned": True,
        "invariants": test_all_invariants(),
        "deep_anticollapse_S64": bench_deep_anticollapse_S64(),
        "mqar_m16_D32_S32": run_mqar_suite(m_pairs=16, D=32, max_S=32, n_trials=25),
        "mqar_m32_D64_S32": run_mqar_suite(m_pairs=32, D=64, max_S=32, n_trials=25),
        "mqar_m48_D128_S32": run_mqar_suite(m_pairs=48, D=128, max_S=32, n_trials=15),
        "elapsed_s": round(time.perf_counter() - t0, 2),
    }
    out_p = E7_ROOT / "results_causal_sherman_morrison_burg.json"
    out_p.write_text(json.dumps(res, indent=2) + "\n")
    print(f"\nSaved -> {out_p} ({res['elapsed_s']}s)", flush=True)


if __name__ == "__main__":
    main()
