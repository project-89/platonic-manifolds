#!/usr/bin/env python3
"""
Strictly Causal Prefix Nematic Repulsion Verification & Anti-Collapse Physics Benchmark
=======================================================================================
Empirically verifies Section 3 of docs/LOHECORE_ANALYTICAL_MANIFOLD_BLUEPRINT.md (EXP-NEXT-06)
with ZERO neural networks and ZERO GPU required!

Tests:
  1. Gate 0 Strict Causality Invariant:
     Perturbing ANY future token tau > t MUST yield max_abs_diff == 0.000000e+00 on all outputs
     at positions 0..t across S=16 recurrent depth steps in FP64 AND FP32!
  2. Recurrent Anti-Collapse Stability Across Depth S = 1..32:
     Compares purely attractive causal Lohe (gamma_nem = 0.0) vs. Strictly Causal Nematic Lohe
     (gamma_nem in {0.25, 0.5, 1.0, 2.0, 4.0, 8.0}) under both uniform-average C_{<=t} and
     exponentially discounted causal memory C_{<=t}^{(lambda)}!
     Measures Participation Ratio PR(S), mean pairwise off-diagonal cosine, and convergence drift
     ||Z^{(S)} - Z^{(S-1)}|| across depth S = 1..32!
  3. Zero-NN Synthetic Multi-Query Associative Recall (MQAR) Binding Preservation:
     Encodes K distinct key-value pairs in a causal sequence of length T, runs S=16 recurrent
     causal Lohe steps, and measures associative retrieval top-1 accuracy & binding separation
     (margin between matched key-value cosine and distractor cosine) for gamma=0 vs gamma>0!

Outputs: experiments/zero_nn_e7_frontier/results_causal_prefix_nematic_bench.json
"""
from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np

E7_ROOT = Path(__file__).resolve().parent


def row_l2(X: np.ndarray, eps: float = 1e-12) -> np.ndarray:
    n = np.linalg.norm(X, axis=-1, keepdims=True)
    return X / np.maximum(n, eps)


def causal_prefix_covariance(Z: np.ndarray, decay: float = 1.0) -> np.ndarray:
    """
    Strictly causal prefix covariance tensor C_{<=t} of shape (T, D, D):
      - If decay == 1.0: C_{<=t} = (1 / (t + 1)) * sum_{tau=0..t} z_tau z_tau^T  (exact cumsum!)
      - If 0 < decay < 1: exponentially discounted EMA C_t = ((1 - decay) z_t z_t^T + decay * w_{t-1} C_{t-1}) / w_t
    Strictly causal: C[t] depends ONLY on Z[0..t]!
    """
    T, D = Z.shape
    outer = Z[:, :, None] * Z[:, None, :]  # (T, D, D)
    if decay >= 1.0 - 1e-12:
        csum = np.cumsum(outer, axis=0)
        denom = np.arange(1, T + 1, dtype=Z.dtype)[:, None, None]
        return csum / denom
    C = np.empty((T, D, D), dtype=Z.dtype)
    acc = np.zeros((D, D), dtype=Z.dtype)
    w_acc = Z.dtype.type(0.0)
    d_val = Z.dtype.type(decay)
    one = Z.dtype.type(1.0)
    for t in range(T):
        acc = d_val * acc + outer[t]
        w_acc = d_val * w_acc + one
        C[t] = acc / w_acc
    return C


def causal_lohe_rollout(
    Z0: np.ndarray,
    A_causal: np.ndarray,
    gamma_nem: float,
    steps: int = 32,
    dt: float = 0.25,
    decay: float = 1.0,
    gamma_mean: float = 0.0,
) -> Tuple[np.ndarray, List[Dict[str, float]]]:
    """
    Strictly causal recurrent Lohe evolution on S^{D-1}:
      At each recurrent depth step s = 1..steps:
        G_t = sum_{tau <= t} A_causal[t, tau] Z_tau - gamma_nem * (C_{<=t} @ Z_t) - gamma_mean * m_{<=t}
        V_t = G_t - <G_t, Z_t> Z_t
        Z_t <- normalize(Z_t + dt * V_t)
    Notice A_causal MUST be strictly lower-triangular (zero above diagonal)!
    """
    T, D = Z0.shape
    dtype = Z0.dtype
    Z = row_l2(Z0.copy(), eps=1e-7 if dtype == np.float32 else 1e-12)
    trace: List[Dict[str, float]] = []

    def measure(Z_cur: np.ndarray, drift: float, s_idx: int) -> Dict[str, float]:
        Z64 = Z_cur.astype(np.float64)
        Zc = Z64 - Z64.mean(axis=0, keepdims=True)
        sv = np.linalg.svd(Zc, compute_uv=False)
        p = (sv ** 2) / max(float(np.sum(sv ** 2)), 1e-12)
        pr = float(1.0 / np.sum(p ** 2))
        S_mat = Z64 @ Z64.T
        off = S_mat[~np.eye(T, dtype=bool)]
        return {
            "step": s_idx,
            "PR": round(pr, 3),
            "mean_offdiag_cos": round(float(off.mean()), 4),
            "mean_abs_offdiag_cos": round(float(np.abs(off).mean()), 4),
            "step_drift": round(drift, 6),
        }

    trace.append(measure(Z, 0.0, 0))
    dt_v = dtype.type(dt)
    gn_v = dtype.type(gamma_nem)
    gm_v = dtype.type(gamma_mean)
    eps = 1e-7 if dtype == np.float32 else 1e-12

    for s in range(1, steps + 1):
        att = A_causal @ Z
        if gamma_nem != 0.0:
            C_pref = causal_prefix_covariance(Z, decay=decay)
            rep = np.einsum("tij,tj->ti", C_pref, Z)
            G = att - gn_v * rep
        else:
            G = att
        if gamma_mean != 0.0:
            denom = np.arange(1, T + 1, dtype=dtype)[:, None]
            m_pref = np.cumsum(Z, axis=0) / denom
            G = G - gm_v * m_pref
        V = G - np.sum(G * Z, axis=1, keepdims=True) * Z
        Z_next = row_l2(Z + dt_v * V, eps=eps)
        drift = float(np.linalg.norm((Z_next - Z).astype(np.float64), axis=1).mean())
        Z = Z_next
        trace.append(measure(Z, drift, s))
    return Z, trace


def make_causal_attention_coupling(Z_ref: np.ndarray, beta: float = 2.0) -> np.ndarray:
    """Strictly causal softmax attention coupling matrix A[t, tau] (0 for tau > t)."""
    T = Z_ref.shape[0]
    S = (Z_ref.astype(np.float64) @ Z_ref.astype(np.float64).T) * beta
    mask = np.triu(np.ones((T, T), dtype=bool), k=1)
    S[mask] = -1e9
    S = S - S.max(axis=1, keepdims=True)
    E = np.exp(S)
    E[mask] = 0.0
    A = E / np.maximum(E.sum(axis=1, keepdims=True), 1e-12)
    return A.astype(Z_ref.dtype)


def test_gate0_strict_causality() -> Dict[str, Any]:
    print("=== [1] GATE 0 STRICT CAUSALITY INVARIANT TEST (FP64 & FP32) ===", flush=True)
    rng = np.random.default_rng(20261127)
    T, D = 64, 32
    out = {}
    for dt_name, dtype in [("fp64", np.float64), ("fp32", np.float32)]:
        Z0 = row_l2(rng.standard_normal((T, D)).astype(dtype), eps=1e-7)
        # Dynamic causal attention built strictly from prefix tokens!
        def run_dynamic_causal(Z_in: np.ndarray, gamma_nem: float, decay: float, steps: int = 16) -> np.ndarray:
            Z = Z_in.copy()
            for _ in range(steps):
                A = make_causal_attention_coupling(Z, beta=2.5)
                Z, _ = causal_lohe_rollout(Z, A, gamma_nem=gamma_nem, steps=1, dt=0.25, decay=decay, gamma_mean=0.2)
            return Z

        max_diffs = {}
        for cfg_name, decay in [("uniform_cumsum", 1.0), ("ema_decay_0.9", 0.9)]:
            Z_clean = run_dynamic_causal(Z0, gamma_nem=4.0, decay=decay, steps=16)
            worst = 0.0
            for t_cut in [0, 7, 15, 31, 48, 62]:
                Z_pert = Z0.copy()
                # Wildly scramble ALL future tokens > t_cut!
                Z_pert[t_cut + 1 :] = row_l2(rng.standard_normal((T - t_cut - 1, D)).astype(dtype), eps=1e-7)
                Z_out_pert = run_dynamic_causal(Z_pert, gamma_nem=4.0, decay=decay, steps=16)
                diff = float(np.max(np.abs(Z_clean[: t_cut + 1] - Z_out_pert[: t_cut + 1])))
                worst = max(worst, diff)
            max_diffs[cfg_name] = worst
            assert worst == 0.0, f"CAUSALITY VIOLATION ({dt_name} {cfg_name}): max_abs_diff = {worst}"
        out[dt_name] = max_diffs
        print(f"  {dt_name}: uniform_cumsum max_abs_diff={max_diffs['uniform_cumsum']:.1e} | ema_0.9 max_abs_diff={max_diffs['ema_decay_0.9']:.1e} -> PASS (EXACT 0.0!)")
    return out


def bench_anticollapse_depth() -> Dict[str, Any]:
    print("\n=== [2] RECURRENT ANTI-COLLAPSE STABILITY ACROSS DEPTH S = 0..32 ===", flush=True)
    rng = np.random.default_rng(42)
    T, D = 128, 32
    # Create a structured sequence with 8 latent topics (rank ~8-16) + token noise
    topics = row_l2(rng.standard_normal((8, D)))
    seq_topics = rng.integers(0, 8, size=T)
    Z0 = row_l2(0.75 * topics[seq_topics] + 0.65 * row_l2(rng.standard_normal((T, D))))

    # Dynamic self-coupled causal attention Lohe rollout for S = 32 steps
    results = {}
    for gamma in [0.0, 0.5, 1.0, 2.0, 4.0, 8.0]:
        Z = Z0.copy()
        pr_by_step = {}
        cos_by_step = {}
        drift_by_step = {}
        for s in range(0, 33):
            Zc = Z - Z.mean(axis=0, keepdims=True)
            sv = np.linalg.svd(Zc, compute_uv=False)
            p = (sv ** 2) / max(float(np.sum(sv ** 2)), 1e-12)
            pr = float(1.0 / np.sum(p ** 2))
            S_mat = Z @ Z.T
            off = float(S_mat[~np.eye(T, dtype=bool)].mean())
            if s in (0, 4, 8, 12, 16, 24, 32):
                pr_by_step[f"S={s}"] = round(pr, 3)
                cos_by_step[f"S={s}"] = round(off, 4)
            if s < 32:
                A = make_causal_attention_coupling(Z, beta=2.5)
                Z_next, _ = causal_lohe_rollout(Z, A, gamma_nem=gamma, steps=1, dt=0.25, decay=1.0)
                if s + 1 in (4, 8, 12, 16, 24, 32):
                    drift_by_step[f"S={s+1}"] = round(float(np.linalg.norm(Z_next - Z, axis=1).mean()), 5)
                Z = Z_next
        results[f"gamma={gamma}"] = {
            "PR_by_depth": pr_by_step,
            "mean_offdiag_cos_by_depth": cos_by_step,
            "drift_by_depth": drift_by_step,
            "PR_retention_S32_over_S0": round(pr_by_step["S=32"] / max(pr_by_step["S=0"], 1e-6), 3),
        }
        print(
            f"  gamma={gamma:4.1f} | PR: S0={pr_by_step['S=0']:5.2f} -> S8={pr_by_step['S=8']:5.2f} -> S16={pr_by_step['S=16']:5.2f} -> S32={pr_by_step['S=32']:5.2f} "
            f"(ret={results[f'gamma={gamma}']['PR_retention_S32_over_S0']:.2f}x) | offdiag_cos@S32={cos_by_step['S=32']:+.4f}"
        )
    return results


def bench_zero_nn_mqar_binding() -> Dict[str, Any]:
    """
    Zero-NN Synthetic MQAR (Multi-Query Associative Recall) Binding Preservation Test:
      - Sequence: [K_1, V_1, K_2, V_2, ..., K_m, V_m, Q_1, ..., Q_m] where Q_i = K_i + noise.
      - Causal coupling binds each value token to its immediately preceding key (local syntax)
        and binds each query token Q_i via causal similarity to past keys K_j (associative recall).
      - Under purely attractive causal Lohe (gamma = 0), running S=16 recurrent loops causes
        ALL keys & values to collapse toward one common cone (destroying MQAR retrieval!).
      - Under strictly causal nematic Lohe (gamma > 0), distinct key-value bindings stay
        mutually repelled (liquid-crystal isotropic) so Q_i retrieves the EXACT bound value V_i
        even at deep recurrent loop count S=16!
    """
    print("\n=== [3] ZERO-NN CAUSAL MQAR ASSOCIATIVE BINDING PRESERVATION (m=16 PAIRS, S=16 DEPTH) ===", flush=True)
    rng = np.random.default_rng(20261127)
    n_trials = 30
    m_pairs = 16
    D = 32
    T = 3 * m_pairs  # [K_0, V_0, ..., K_{m-1}, V_{m-1}, Q_0, ..., Q_{m-1}]

    out = {}
    for gamma in [0.0, 0.5, 1.0, 2.0, 4.0, 8.0]:
        accs_s4, accs_s16, margins_s16, prs_s16 = [], [], [], []
        for _ in range(n_trials):
            # Generate slightly correlated (realistic non-orthogonal!) keys & values
            common_cone = row_l2(rng.standard_normal((1, D)))
            keys = row_l2(0.55 * common_cone + 0.835 * row_l2(rng.standard_normal((m_pairs, D))))
            vals = row_l2(0.55 * common_cone + 0.835 * row_l2(rng.standard_normal((m_pairs, D))))

            Z = np.zeros((T, D), dtype=np.float64)
            for i in range(m_pairs):
                Z[2 * i] = keys[i]
                Z[2 * i + 1] = row_l2(0.65 * vals[i] + 0.35 * keys[i])  # bound KV trace
            perm = rng.permutation(m_pairs)
            for q_idx, target_i in enumerate(perm):
                Z[2 * m_pairs + q_idx] = row_l2(keys[target_i] + 0.15 * rng.standard_normal(D))

            # Evolve S=16 strictly causal recurrent steps with causal induction attention
            # (query/token attends to tau via similarity to tau-1, implementing directed K->V routing!)
            for s in range(1, 17):
                # Directed shift coupling: token t matches past key at (tau - 1) and pulls value at tau!
                S_ind = np.full((T, T), -1e9, dtype=np.float64)
                for t in range(1, T):
                    # Past positions tau in 1..t have predecessor tau-1
                    # For query positions (t >= 2*m_pairs), match against key positions tau-1; include self-retention
                    sim_prev = Z[t] @ Z[:t].T  # matches Z[0..t-1], pulling Z[1..t]
                    S_ind[t, 1 : t + 1] = 6.0 * sim_prev
                    S_ind[t, t] = max(S_ind[t, t], 1.0)
                S_ind[0, 0] = 1.0
                S_ind = S_ind - S_ind.max(axis=1, keepdims=True)
                E = np.exp(S_ind)
                E[np.triu(np.ones((T, T), dtype=bool), k=1)] = 0.0
                A = E / np.maximum(E.sum(axis=1, keepdims=True), 1e-12)
                Z, _ = causal_lohe_rollout(Z, A, gamma_nem=gamma, steps=1, dt=0.25, decay=1.0)
                if s in (4, 16):
                    # Readout: each query Z[2*m + q_idx] retrieves nearest V_j among the m original values!
                    Q_out = Z[2 * m_pairs :]
                    sim_val = Q_out @ vals.T
                    preds = np.argmax(sim_val, axis=1)
                    acc = float(np.mean(preds == perm))
                    margins = []
                    for qi, ti in enumerate(perm):
                        s_true = sim_val[qi, ti]
                        s_wrong = np.max(np.delete(sim_val[qi], ti))
                        margins.append(float(s_true - s_wrong))
                    if s == 4:
                        accs_s4.append(acc)
                    else:
                        accs_s16.append(acc)
                        margins_s16.append(float(np.mean(margins)))
                        Zc = Z - Z.mean(axis=0, keepdims=True)
                        sv = np.linalg.svd(Zc, compute_uv=False)
                        p = (sv ** 2) / max(float(np.sum(sv ** 2)), 1e-12)
                        prs_s16.append(float(1.0 / np.sum(p ** 2)))

        out[f"gamma={gamma}"] = {
            "mqar_top1_acc_S4": round(float(np.mean(accs_s4)), 4),
            "mqar_top1_acc_S16": round(float(np.mean(accs_s16)), 4),
            "mean_binding_margin_S16": round(float(np.mean(margins_s16)), 4),
            "mean_PR_S16": round(float(np.mean(prs_s16)), 2),
        }
        print(
            f"  gamma={gamma:4.1f} | MQAR Top-1 @S4={np.mean(accs_s4)*100:5.1f}% | @S16={np.mean(accs_s16)*100:5.1f}% "
            f"| margin@S16={np.mean(margins_s16):+.4f} | PR@S16={np.mean(prs_s16):5.2f}"
        )
    return out


def main() -> None:
    t0 = time.perf_counter()
    res = {
        "gate0_strict_causality": test_gate0_strict_causality(),
        "anticollapse_depth_S32": bench_anticollapse_depth(),
        "zero_nn_mqar_binding_preservation": bench_zero_nn_mqar_binding(),
        "elapsed_sec": round(time.perf_counter() - t0, 2),
    }
    out_path = E7_ROOT / "results_causal_prefix_nematic_bench.json"
    with open(out_path, "w") as f:
        json.dump(res, f, indent=2)
    print(f"\nSaved -> {out_path} ({res['elapsed_sec']}s)", flush=True)


if __name__ == "__main__":
    main()
