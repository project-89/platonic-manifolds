"""Deterministic CLI Runner for Experiment NA-1 (`nonabelian_symmetry_composition`).

Usage:
    python3 -B -O -m experiments.nonabelian_symmetry_composition.nonabelian_symmetry_composition.run \
        --split dev --out /tmp/na1_dev --workers 8

    python3 -B -O -m experiments.nonabelian_symmetry_composition.nonabelian_symmetry_composition.run \
        --verify /tmp/na1_dev
"""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path
import subprocess
from typing import Any, Dict, List, Tuple

import numpy as np

from .physics import (
    LatticeConfig,
    clr_cost_exact,
    clr_drift,
    clr_equilibrium,
    cross_factor_geometry_diagnostics,
    exact_ascent_rate,
    free_gauge_capital,
    gen_corr_matrices,
    mean_commutator_norm,
    predict_words,
    predict_words_lookup,
    predict_words_lookup_commuting,
    solve_direct_lookup,
    solve_gauge_lattice,
    solve_static_spectral_procrustes,
    step_continuous_ascent,
)
from .score import evaluate_suite, sha256_file, verify_archive
from .worlds import WorldInstance, build_suite_worlds


def _sample_orthogonal_pair(rng: np.random.Generator, r: int) -> Tuple[np.ndarray, np.ndarray]:
    """Explicitly construct both a proper rotation Q_pos (det=+1) and improper reflection Q_neg (det=-1)."""
    Q, _ = np.linalg.qr(rng.standard_normal((r, r)))
    if float(np.linalg.det(Q)) < 0.0:
        Q[:, 0] *= -1.0
    Q_pos = Q.copy()
    Q_neg = Q.copy()
    Q_neg[:, 0] *= -1.0
    if not (float(np.linalg.det(Q_pos)) > 0.999999 and float(np.linalg.det(Q_neg)) < -0.999999):
        raise RuntimeError("Failed to construct orthogonal matrices of both determinant signs")
    return Q_pos, Q_neg


# ---------------------------------------------------------------------------
# 8-Theorem Numerical Spot-Witness Suite (matching NonAbelianSymmetryComposition.lean)
# ---------------------------------------------------------------------------

def run_theorem_witnesses() -> Dict[str, Any]:
    """Verify exact numerical witnesses for all 8 theorems in NonAbelianSymmetryComposition.lean."""
    rng = np.random.default_rng(20270101)
    checks: Dict[str, Any] = {}

    # Theorem 1: Abelian commutator collapse (any commuting rotors yield [R1, R2] = 0)
    t1_angles = [0.7, 1.9, 2.5, 4.1]
    R_ab1 = np.array([
        [np.cos(t1_angles[0]), -np.sin(t1_angles[0]), 0.0, 0.0],
        [np.sin(t1_angles[0]),  np.cos(t1_angles[0]), 0.0, 0.0],
        [0.0, 0.0, np.cos(t1_angles[1]), -np.sin(t1_angles[1])],
        [0.0, 0.0, np.sin(t1_angles[1]),  np.cos(t1_angles[1])],
    ], dtype=np.float64)
    R_ab2 = np.array([
        [np.cos(t1_angles[2]), -np.sin(t1_angles[2]), 0.0, 0.0],
        [np.sin(t1_angles[2]),  np.cos(t1_angles[2]), 0.0, 0.0],
        [0.0, 0.0, np.cos(t1_angles[3]), -np.sin(t1_angles[3])],
        [0.0, 0.0, np.sin(t1_angles[3]),  np.cos(t1_angles[3])],
    ], dtype=np.float64)
    ab_comm_err = float(np.linalg.norm(R_ab1 @ R_ab2 - R_ab2 @ R_ab1, ord="fro"))
    checks["T1_abelian_commutator_collapse"] = {
        "max_err": ab_comm_err,
        "pass": bool(ab_comm_err <= 1e-12),
    }

    # Theorem 2: Non-Abelian SO(3) separation & exact 6-hop parallel-transport foldr closure
    rotX90 = np.array([[1.0, 0.0, 0.0], [0.0, 0.0, -1.0], [0.0, 1.0, 0.0]], dtype=np.float64)
    rotY90 = np.array([[0.0, 0.0, 1.0], [0.0, 1.0, 0.0], [-1.0, 0.0, 0.0]], dtype=np.float64)
    v0 = np.array([1.0, 2.0, 3.0], dtype=np.float64)
    v0 /= np.linalg.norm(v0)
    sep_norm = float(np.linalg.norm((rotX90 @ rotY90) @ v0 - (rotY90 @ rotX90) @ v0))
    word = [rotX90, rotY90, rotX90, rotX90, rotY90, rotX90]
    v_seq = v0.copy()
    M_prod = np.eye(3, dtype=np.float64)
    for gmat in reversed(word):
        v_seq = gmat @ v_seq
        M_prod = gmat @ M_prod
    foldr_err = float(np.linalg.norm(v_seq - M_prod @ v0))
    checks["T2_nonabelian_foldr_and_separation"] = {
        "sep_norm": sep_norm,
        "foldr_err": foldr_err,
        "pass": bool(sep_norm > 0.5 and foldr_err <= 1e-12),
    }

    # Theorem 3: Global O(r) gauge invariance for BOTH det = +1 (rotation) AND det = -1 (reflection)
    N, M, r = 12, 3, 4
    V = rng.standard_normal((N, r))
    V /= np.linalg.norm(V, axis=1, keepdims=True)
    R = np.stack([np.linalg.qr(rng.standard_normal((r, r)))[0] for _ in range(M)], axis=0)
    src = rng.integers(0, N, size=36)
    gen = rng.integers(0, M, size=36)
    dst = rng.integers(0, N, size=36)
    K = rng.uniform(0.2, 2.5, size=36)
    Q_pos, Q_neg = _sample_orthogonal_pair(rng, r)
    F0 = free_gauge_capital(V, R, K, src, gen, dst, 5.2, 0.9, 0.5, 10.0)
    F_pos = free_gauge_capital(
        V @ Q_pos.T, np.einsum("ij,gjk,lk->gil", Q_pos, R, Q_pos), K, src, gen, dst, 5.2, 0.9, 0.5, 10.0
    )
    F_neg = free_gauge_capital(
        V @ Q_neg.T, np.einsum("ij,gjk,lk->gil", Q_neg, R, Q_neg), K, src, gen, dst, 5.2, 0.9, 0.5, 10.0
    )
    err_pos = abs(F0 - F_pos)
    err_neg = abs(F0 - F_neg)
    checks["T3_global_orthogonal_gauge_invariance"] = {
        "det_pos": float(np.linalg.det(Q_pos)),
        "det_neg": float(np.linalg.det(Q_neg)),
        "err_pos": float(err_pos),
        "err_neg": float(err_neg),
        "pass": bool(
            float(np.linalg.det(Q_pos)) > 0.999999
            and float(np.linalg.det(Q_neg)) < -0.999999
            and err_pos <= 1e-12
            and err_neg <= 1e-12
        ),
    }

    # Theorem 4: Exact polar Procrustes trace optimality over O(r)
    corr = gen_corr_matrices(V, K, src, gen, dst, M)
    U, svals, Vt = np.linalg.svd(corr[0])
    P_opt = U @ Vt
    opt_val = float(np.trace(P_opt.T @ corr[0]))
    svd_sum = float(np.sum(svals))
    tr_err = abs(opt_val - svd_sum)
    max_comp = max(
        float(np.trace(np.linalg.qr(rng.standard_normal((r, r)))[0].T @ corr[0]))
        for _ in range(25)
    )
    checks["T4_polar_procrustes_optimality"] = {
        "svd_trace_err": float(tr_err),
        "opt_minus_best_random": float(opt_val - max_comp),
        "pass": bool(tr_err <= 1e-12 and opt_val >= max_comp - 1e-12),
    }

    # Theorem 5: Exact instantaneous joint ascent rate dF/dt >= 0 & monotonic 40-step continuous ascent
    eta_K, r_clr, lpr, lsep, bsep = 0.25, 5.2, 0.8, 0.4, 4.0
    rate_exact, _vr, _rr, _kr = exact_ascent_rate(
        V, R, K, src, gen, dst, M, eta_K, r_clr, lpr, lsep, bsep
    )
    eps = 1e-6
    Vp, Rp, Kp = step_continuous_ascent(V, R, K, src, gen, dst, M, eta_K, r_clr, lpr, lsep, bsep, +eps)
    Vm, Rm, Km = step_continuous_ascent(V, R, K, src, gen, dst, M, eta_K, r_clr, lpr, lsep, bsep, -eps)
    Fp = free_gauge_capital(Vp, Rp, Kp, src, gen, dst, r_clr, lpr, lsep, bsep)
    Fm = free_gauge_capital(Vm, Rm, Km, src, gen, dst, r_clr, lpr, lsep, bsep)
    rate_fd = (Fp - Fm) / (2.0 * eps)
    rel_rate_err = abs(rate_exact - rate_fd) / max(1.0, abs(rate_exact))

    Vc, Rc, Kc = V.copy(), R.copy(), K.copy()
    F_prev = free_gauge_capital(Vc, Rc, Kc, src, gen, dst, r_clr, lpr, lsep, bsep)
    min_step_dF = float("inf")
    for _ in range(40):
        Vc, Rc, Kc = step_continuous_ascent(Vc, Rc, Kc, src, gen, dst, M, eta_K, r_clr, lpr, lsep, bsep, 2e-3)
        F_now = free_gauge_capital(Vc, Rc, Kc, src, gen, dst, r_clr, lpr, lsep, bsep)
        min_step_dF = min(min_step_dF, F_now - F_prev)
        F_prev = F_now
    checks["T5_joint_nonabelian_ascent_law"] = {
        "exact_rate": float(rate_exact),
        "fd_rate": float(rate_fd),
        "rel_rate_err": float(rel_rate_err),
        "min_step_dF_40steps": float(min_step_dF),
        "pass": bool(rate_exact > 0.0 and rel_rate_err <= 1e-6 and min_step_dF >= -1e-12),
    }

    # Theorem 6: CliffordCLR corrupted expulsion (c <= 4/r) & Free Capital gain vs clean equilibrium (c > 4/r)
    k_star = clr_equilibrium(1.0, 5.2)
    drift_at_star = abs(clr_drift(k_star, 1.0, 1.0, 5.2))
    drift_corrupt_pos = clr_drift(1.0, 0.3, 1.0, 5.2)
    drift_corrupt_neg = clr_drift(1.0, -0.4, 1.0, 5.2)
    fc_k0 = 0.3 * 0.05 - clr_cost_exact(0.05, 5.2)
    fc_k1 = 0.3 * 1.50 - clr_cost_exact(1.50, 5.2)
    checks["T6_clr_expulsion_vs_survival"] = {
        "K_star_c1_r5p2": float(k_star),
        "drift_at_star": float(drift_at_star),
        "drift_c0p3": float(drift_corrupt_pos),
        "drift_cm0p4": float(drift_corrupt_neg),
        "fc_gain_melting_corrupt": float(fc_k0 - fc_k1),
        "pass": bool(
            k_star > 1.0
            and drift_at_star <= 1e-12
            and drift_corrupt_pos < 0.0
            and drift_corrupt_neg < 0.0
            and fc_k0 > fc_k1
        ),
    }

    # Theorem 7: Welch lower bound & Boltzmann separation barrier
    gram_sq = float(np.sum((V @ V.T) ** 2))
    welch_lb = float(N * N) / float(r)
    sep_val = float(np.exp(10.0 * (0.2 - 1.0)))
    bound_val = float(np.exp(-10.0 * 0.8))
    checks["T7_welch_and_boltzmann_barriers"] = {
        "gram_sq": gram_sq,
        "welch_lb": welch_lb,
        "sep_minus_bound": abs(sep_val - bound_val),
        "pass": bool(gram_sq >= welch_lb - 1e-12 and sep_val <= bound_val + 1e-15 and bound_val < 1.0),
    }

    # Theorem 8: Sufficient G2 direct-sum construction & unit-norm preservation
    A = np.linalg.qr(rng.standard_normal((3, 3)))[0]
    B = np.linalg.qr(rng.standard_normal((3, 3)))[0]
    u = rng.standard_normal(3); u /= np.linalg.norm(u)
    w = rng.standard_normal(3); w /= np.linalg.norm(w)
    BD = np.block([[A, np.zeros((3, 3))], [np.zeros((3, 3)), B]])
    comp = np.concatenate([u, w]) / np.sqrt(2.0)
    expected_comp = np.concatenate([A @ u, B @ w]) / np.sqrt(2.0)
    transport_err = float(np.linalg.norm(BD @ comp - expected_comp))
    norm_err = abs(float(np.dot(comp, comp)) - 1.0)
    checks["T8_g2_factored_transport_and_norm"] = {
        "transport_err": transport_err,
        "norm_err": norm_err,
        "pass": bool(transport_err <= 1e-12 and norm_err <= 1e-12),
    }

    return {
        "n_passed": sum(1 for v in checks.values() if v["pass"]),
        "n_total": len(checks),
        "checks": checks,
    }


# ---------------------------------------------------------------------------
# Single-World Evaluation Helpers
# ---------------------------------------------------------------------------

def _accuracy(preds: np.ndarray, queries: List[Tuple[int, Tuple[int, ...], int]]) -> float:
    if not queries:
        return 0.0
    truth = np.array([q[2] for q in queries], dtype=np.int64)
    return float(np.mean(preds == truth))


def _score_geometric_solution(
    sol: Dict[str, np.ndarray | float],
    world: WorldInstance,
) -> Dict[str, Any]:
    V = np.asarray(sol["V"], dtype=np.float64)
    R = np.asarray(sol["R"], dtype=np.float64)
    K = np.asarray(sol["K"], dtype=np.float64)
    c = np.asarray(sol["c"], dtype=np.float64)

    held_acc = _accuracy(predict_words(V, R, world.held_atomic_queries), world.held_atomic_queries)
    nc2_acc = _accuracy(predict_words(V, R, world.noncomm_2hop_queries), world.noncomm_2hop_queries)
    h4_acc = _accuracy(predict_words(V, R, world.unseen_4hop_queries), world.unseen_4hop_queries)
    comm_norm = mean_commutator_norm(R, world.noncomm_gen_pairs)

    out: Dict[str, Any] = {
        "held_atomic_acc": held_acc,
        "noncomm_2hop_acc": nc2_acc,
        "unseen_4hop_acc": h4_acc,
        "noncomm_2hop_all_acc": _accuracy(
            predict_words(V, R, world.extra_queries["noncomm_2hop_all"]),
            world.extra_queries["noncomm_2hop_all"],
        ),
        "unseen_4hop_mixed_acc": _accuracy(
            predict_words(V, R, world.extra_queries["unseen_4hop_mixed"]),
            world.extra_queries["unseen_4hop_mixed"],
        ),
        "mean_commutator_norm": comm_norm,
        "F_obs": float(sol["F_obs"]),
        "K_mean": float(np.mean(K)) if len(K) else 0.0,
        "c_mean": float(np.mean(c)) if len(c) else 0.0,
    }

    if "g2_cross_factor" in world.extra_queries:
        qlist = world.extra_queries["g2_cross_factor"]
        out["g2_cross_factor_acc"] = _accuracy(predict_words(V, R, qlist), qlist)
        qmix = world.extra_queries["g2_cross_factor_mixed"]
        out["g2_cross_factor_mixed_acc"] = _accuracy(predict_words(V, R, qmix), qmix)
    if world.cross_gen_pairs:
        c_comm, c_def = cross_factor_geometry_diagnostics(R, world.cross_gen_pairs)
        out["cross_factor_commutator_norm"] = c_comm
        out["cross_block_defect_norm"] = c_def

    clean_mask = ~world.is_corrupt
    corrupt_mask = world.is_corrupt
    if np.any(clean_mask):
        out["K_clean_mean"] = float(np.mean(K[clean_mask]))
        out["c_clean_mean"] = float(np.mean(c[clean_mask]))
    if np.any(corrupt_mask):
        k_cl = float(np.mean(K[clean_mask])) if np.any(clean_mask) else 1.0
        out["K_corrupt_mean"] = float(np.mean(K[corrupt_mask]))
        out["c_corrupt_mean"] = float(np.mean(c[corrupt_mask]))
        out["corrupt_melt_frac"] = float(np.mean(K[corrupt_mask] < 0.25 * max(k_cl, 1e-12)))

    return out


def _score_lookup(world: WorldInstance) -> Dict[str, Any]:
    table = solve_direct_lookup(world.N, world.M, world.src, world.gen, world.dst)
    out = {
        "held_atomic_acc": _accuracy(predict_words_lookup(table, world.held_atomic_queries), world.held_atomic_queries),
        "noncomm_2hop_acc": _accuracy(predict_words_lookup(table, world.noncomm_2hop_queries), world.noncomm_2hop_queries),
        "unseen_4hop_acc": _accuracy(predict_words_lookup(table, world.unseen_4hop_queries), world.unseen_4hop_queries),
        "noncomm_2hop_all_acc": _accuracy(
            predict_words_lookup(table, world.extra_queries["noncomm_2hop_all"]),
            world.extra_queries["noncomm_2hop_all"],
        ),
        "unseen_4hop_mixed_acc": _accuracy(
            predict_words_lookup(table, world.extra_queries["unseen_4hop_mixed"]),
            world.extra_queries["unseen_4hop_mixed"],
        ),
    }
    if "g2_cross_factor" in world.extra_queries:
        qlist = world.extra_queries["g2_cross_factor"]
        out["g2_cross_factor_acc"] = _accuracy(predict_words_lookup(table, qlist), qlist)
        out["g2_cross_factor_commuting_acc"] = _accuracy(predict_words_lookup_commuting(table, qlist), qlist)
        qmix = world.extra_queries["g2_cross_factor_mixed"]
        out["g2_cross_factor_mixed_acc"] = _accuracy(predict_words_lookup(table, qmix), qmix)
        out["g2_cross_factor_mixed_commuting_acc"] = _accuracy(predict_words_lookup_commuting(table, qmix), qmix)
    return out


def _check_continuous_step_perm_equivariance(world: WorldInstance, cfg: LatticeConfig) -> float:
    """Verify exact state & generator relabeling equivariance on the Theorem-5 continuous-step ODE."""
    rng = np.random.default_rng(world.seed * 73 + 11)
    N, M, r = world.N, world.M, world.r_embed
    p_state = rng.permutation(N)
    p_gen = rng.permutation(M)

    src2 = p_state[world.src]
    gen2 = p_gen[world.gen]
    dst2 = p_state[world.dst]

    V1 = rng.standard_normal((N, r))
    V1 /= np.linalg.norm(V1, axis=1, keepdims=True)
    V2 = np.empty_like(V1)
    V2[p_state] = V1

    deg_x = np.maximum(
        (np.bincount(world.src, minlength=N) + np.bincount(world.dst, minlength=N)).astype(np.float64),
        1.0,
    )
    mean_deg = float(np.mean(deg_x))
    lpr, lsep = cfg.lam_pr * mean_deg, cfg.lam_sep * mean_deg
    K1 = np.full(len(world.src), cfg.K_init, dtype=np.float64)
    K2 = K1.copy()

    R1 = np.stack([np.linalg.qr(rng.standard_normal((r, r)))[0] for _ in range(M)], axis=0)
    R2 = np.empty_like(R1)
    R2[p_gen] = R1

    for _ in range(25):
        V1, R1, K1 = step_continuous_ascent(
            V1, R1, K1, world.src, world.gen, world.dst, M, cfg.eta_K, cfg.r_clr, lpr, lsep, cfg.beta_sep, 0.01
        )
        V2, R2, K2 = step_continuous_ascent(
            V2, R2, K2, src2, gen2, dst2, M, cfg.eta_K, cfg.r_clr, lpr, lsep, cfg.beta_sep, 0.01
        )

    F1 = free_gauge_capital(V1, R1, K1, world.src, world.gen, world.dst, cfg.r_clr, lpr, lsep, cfg.beta_sep)
    F2 = free_gauge_capital(V2, R2, K2, src2, gen2, dst2, cfg.r_clr, lpr, lsep, cfg.beta_sep)
    err_V = float(np.max(np.abs(V2[p_state] - V1)))
    err_R = float(np.max(np.abs(R2[p_gen] - R1)))
    err_K = float(np.max(np.abs(K2 - K1)))
    return max(abs(F1 - F2), err_V, err_R, err_K)


def _check_production_perm_equivariance(
    world: WorldInstance,
    sol_orig: Dict[str, np.ndarray | float],
    solver_seed: int,
    cfg: LatticeConfig,
) -> float:
    """Verify exact relabeling equivariance of the FULL production solver (`solve_gauge_lattice`).

    Applies a fresh state & generator bijection `(p_state, p_gen)` to the graph and matched
    initial conditions + Langevin noise stream, then checks all gauge-invariant observables:
    Free Coherence Capital `F_obs`, Gram matrix `V @ V^T`, edge alignments `c`, couplings `K`,
    and zero-shot held-out predictions.
    """
    rng = np.random.default_rng(world.seed * 131 + 29)
    p_state = rng.permutation(world.N)
    p_gen = rng.permutation(world.M)

    src2 = p_state[world.src]
    gen2 = p_gen[world.gen]
    dst2 = p_state[world.dst]

    sol_perm = solve_gauge_lattice(
        world.N, world.M, world.r_embed, src2, gen2, dst2,
        solver_seed, cfg,
        abelian=False, living_K=True,
        init_state_perm=p_state, init_gen_perm=p_gen,
    )

    V1 = np.asarray(sol_orig["V"], dtype=np.float64)
    V2 = np.asarray(sol_perm["V"], dtype=np.float64)[p_state]
    G1 = V1 @ V1.T
    G2 = V2 @ V2.T

    err_F = abs(float(sol_orig["F_obs"]) - float(sol_perm["F_obs"]))
    err_G = float(np.max(np.abs(G1 - G2)))
    err_c = float(np.max(np.abs(np.asarray(sol_orig["c"]) - np.asarray(sol_perm["c"]))))
    err_K = float(np.max(np.abs(np.asarray(sol_orig["K"]) - np.asarray(sol_perm["K"]))))

    # Check exact prediction invariance on held-out queries
    preds1 = predict_words(V1, np.asarray(sol_orig["R"]), world.held_atomic_queries)
    q_perm = [
        (int(p_state[x]), tuple(int(p_gen[g]) for g in w), int(p_state[y]))
        for (x, w, y) in world.held_atomic_queries
    ]
    preds2_raw = predict_words(np.asarray(sol_perm["V"]), np.asarray(sol_perm["R"]), q_perm)
    pred_mismatch = float(np.any(p_state[preds1] != preds2_raw))

    return max(err_F, err_G, err_c, err_K, pred_mismatch)


def _evaluate_world(args: Tuple[WorldInstance, LatticeConfig]) -> Tuple[Dict[str, Any], Dict[str, np.ndarray]]:
    world, cfg = args
    methods: Dict[str, Any] = {}
    arrays: Dict[str, np.ndarray] = {}
    extra_fields: Dict[str, Any] = {}

    if world.gate == "gate1_q8_obstruction":
        # Q_8 in O(3) (formally non-embeddable by Theorem 8b) vs O(4) (faithfully crystallizable)
        sol_o3 = solve_gauge_lattice(
            world.N, world.M, 3, world.src, world.gen, world.dst,
            world.base_world_seed + 11, cfg, abelian=False, living_K=True,
        )
        o4_seed = world.base_world_seed + 23
        sol_o4 = solve_gauge_lattice(
            world.N, world.M, 4, world.src, world.gen, world.dst,
            o4_seed, cfg, abelian=False, living_K=True,
        )
        methods["living_nonabelian_o3"] = _score_geometric_solution(sol_o3, world)
        methods["living_nonabelian_o4"] = _score_geometric_solution(sol_o4, world)

        # Global O(4) gauge invariance check for BOTH det = +1 and det = -1
        rng_q = np.random.default_rng(world.seed * 19 + 5)
        Q_pos, Q_neg = _sample_orthogonal_pair(rng_q, 4)
        V4 = np.asarray(sol_o4["V"])
        R4 = np.asarray(sol_o4["R"])
        K4 = np.asarray(sol_o4["K"])
        lpr = float(sol_o4["lam_pr_eff"])
        lsep = float(sol_o4["lam_sep_eff"])
        F_orig = free_gauge_capital(V4, R4, K4, world.src, world.gen, world.dst, cfg.r_clr, lpr, lsep, cfg.beta_sep)
        F_pos = free_gauge_capital(
            V4 @ Q_pos.T, np.einsum("ij,gjk,lk->gil", Q_pos, R4, Q_pos), K4,
            world.src, world.gen, world.dst, cfg.r_clr, lpr, lsep, cfg.beta_sep,
        )
        F_neg = free_gauge_capital(
            V4 @ Q_neg.T, np.einsum("ij,gjk,lk->gil", Q_neg, R4, Q_neg), K4,
            world.src, world.gen, world.dst, cfg.r_clr, lpr, lsep, cfg.beta_sep,
        )
        extra_fields["gauge_det_pos"] = float(np.linalg.det(Q_pos))
        extra_fields["gauge_det_neg"] = float(np.linalg.det(Q_neg))
        extra_fields["gauge_invariance_pos_err"] = float(abs(F_orig - F_pos))
        extra_fields["gauge_invariance_neg_err"] = float(abs(F_orig - F_neg))
        extra_fields["continuous_step_perm_equivariance_err"] = float(
            _check_continuous_step_perm_equivariance(world, cfg)
        )
        extra_fields["production_perm_equivariance_err"] = float(
            _check_production_perm_equivariance(world, sol_o4, o4_seed, cfg)
        )
        arrays[f"{world.world_id}_V_o4"] = V4
        arrays[f"{world.world_id}_R_o4"] = R4

    elif world.gate in ("gate2_clean_composition", "gate4a_g2_quadrant"):
        sol_liv = solve_gauge_lattice(
            world.N, world.M, world.r_embed, world.src, world.gen, world.dst,
            world.base_world_seed + 31, cfg, abelian=False, living_K=True,
        )
        sol_ab = solve_gauge_lattice(
            world.N, world.M, world.r_embed, world.src, world.gen, world.dst,
            world.base_world_seed + 31, cfg, abelian=True, living_K=True,
        )
        sol_spec = solve_static_spectral_procrustes(
            world.N, world.M, world.r_embed, world.src, world.gen, world.dst, cfg,
        )
        methods["living_nonabelian"] = _score_geometric_solution(sol_liv, world)
        methods["living_abelian_u1"] = _score_geometric_solution(sol_ab, world)
        methods["static_spectral_procrustes"] = _score_geometric_solution(sol_spec, world)
        methods["direct_lookup"] = _score_lookup(world)
        arrays[f"{world.world_id}_K_living"] = np.asarray(sol_liv["K"])
        arrays[f"{world.world_id}_c_living"] = np.asarray(sol_liv["c"])

    elif world.gate == "gate3_corrupted_living":
        sol_liv = solve_gauge_lattice(
            world.N, world.M, world.r_embed, world.src, world.gen, world.dst,
            world.base_world_seed + 41, cfg, abelian=False, living_K=True,
        )
        mean_K_liv = float(np.mean(np.asarray(sol_liv["K"])))
        sol_frz = solve_gauge_lattice(
            world.N, world.M, world.r_embed, world.src, world.gen, world.dst,
            world.base_world_seed + 41, cfg, abelian=False, living_K=False,
        )
        sol_mk = solve_gauge_lattice(
            world.N, world.M, world.r_embed, world.src, world.gen, world.dst,
            world.base_world_seed + 41, cfg, abelian=False, living_K=False, k_override=mean_K_liv,
        )
        sol_ab = solve_gauge_lattice(
            world.N, world.M, world.r_embed, world.src, world.gen, world.dst,
            world.base_world_seed + 41, cfg, abelian=True, living_K=True,
        )
        sol_spec = solve_static_spectral_procrustes(
            world.N, world.M, world.r_embed, world.src, world.gen, world.dst, cfg,
        )
        methods["living_nonabelian"] = _score_geometric_solution(sol_liv, world)
        methods["frozen_nonabelian"] = _score_geometric_solution(sol_frz, world)
        methods["frozen_matched_mean_k"] = _score_geometric_solution(sol_mk, world)
        methods["living_abelian_u1"] = _score_geometric_solution(sol_ab, world)
        methods["static_spectral_procrustes"] = _score_geometric_solution(sol_spec, world)
        arrays[f"{world.world_id}_K_living"] = np.asarray(sol_liv["K"])
        arrays[f"{world.world_id}_is_corrupt"] = world.is_corrupt.astype(np.int8)

    elif world.gate == "gate4b_phase_boundary":
        # Shared `base_world_seed + 51` ensures all 4 nested levels of replicate idx share identical init!
        sol_liv = solve_gauge_lattice(
            world.N, world.M, world.r_embed, world.src, world.gen, world.dst,
            world.base_world_seed + 51, cfg, abelian=False, living_K=True,
        )
        sol_frz = solve_gauge_lattice(
            world.N, world.M, world.r_embed, world.src, world.gen, world.dst,
            world.base_world_seed + 51, cfg, abelian=False, living_K=False,
        )
        methods["living_nonabelian"] = _score_geometric_solution(sol_liv, world)
        methods["frozen_nonabelian"] = _score_geometric_solution(sol_frz, world)

    else:
        raise ValueError(f"Unknown gate: {world.gate}")

    row: Dict[str, Any] = {
        "world_id": world.world_id,
        "gate": world.gate,
        "split": world.split,
        "seed": world.seed,
        "base_world_seed": world.base_world_seed,
        "group_name": world.group_name,
        "N": world.N,
        "M": world.M,
        "r_embed": world.r_embed,
        "metadata": world.metadata,
        "methods": methods,
        **extra_fields,
    }
    return row, arrays


def _git_head_and_dirty(cwd: Path) -> Tuple[str, bool]:
    try:
        sha = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=cwd, text=True).strip()
        dirty = bool(subprocess.check_output(["git", "status", "--porcelain"], cwd=cwd, text=True).strip())
        return sha, dirty
    except Exception:
        return "unknown", True


def run_suite(split: str, out_dir: Path, workers: int) -> Dict[str, Any]:
    repo_root = Path(__file__).resolve().parents[3]
    git_head, git_dirty = _git_head_and_dirty(repo_root)
    if split == "sealed" and git_dirty:
        raise RuntimeError(
            "Refusing to run SEALED confirmatory suite on a dirty Git worktree. "
            "Commit your clean PIN first."
        )

    cfg = LatticeConfig()
    worlds = build_suite_worlds(split)
    theorem_witnesses = run_theorem_witnesses()

    tasks = [(w, cfg) for w in worlds]
    rows: List[Dict[str, Any]] = []
    all_arrays: Dict[str, np.ndarray] = {}

    if workers <= 1:
        for t in tasks:
            r, arrs = _evaluate_world(t)
            rows.append(r)
            all_arrays.update(arrs)
    else:
        with ProcessPoolExecutor(max_workers=workers) as ex:
            for r, arrs in ex.map(_evaluate_world, tasks):
                rows.append(r)
                all_arrays.update(arrs)

    rows.sort(key=lambda r: (r["gate"], r["world_id"]))
    summary = evaluate_suite(rows, theorem_witnesses, split)
    summary["git_head"] = git_head
    summary["git_dirty"] = git_dirty
    summary["config"] = {
        "r_clr": cfg.r_clr,
        "eta_K": cfg.eta_K,
        "K_init": cfg.K_init,
        "lam_pr": cfg.lam_pr,
        "lam_sep": cfg.lam_sep,
        "beta_sep": cfg.beta_sep,
        "steps": cfg.steps,
        "warmup_steps": cfg.warmup_steps,
        "anneal_steps": cfg.anneal_steps,
        "T_anneal": cfg.T_anneal,
        "rotor_blend": cfg.rotor_blend,
        "dt_v": cfg.dt_v,
        "gamma_v": cfg.gamma_v,
        "n_restarts": cfg.n_restarts,
    }

    out_dir.mkdir(parents=True, exist_ok=True)
    rows_path = out_dir / "per_world.jsonl"
    arrays_path = out_dir / "raw_arrays.npz"
    summary_path = out_dir / "summary.json"
    receipts_path = out_dir / "receipts.sha256"

    with rows_path.open("w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, sort_keys=True) + "\n")

    np.savez_compressed(arrays_path, **dict(sorted(all_arrays.items())))
    summary_path.write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8")

    receipt_lines = [
        f"{sha256_file(out_dir / fname)}  {fname}"
        for fname in ("per_world.jsonl", "raw_arrays.npz", "summary.json")
    ]
    receipts_path.write_text("\n".join(receipt_lines) + "\n", encoding="utf-8")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Experiment NA-1: Non-Abelian Symmetry Discovery & Composition")
    parser.add_argument("--split", choices=["dev", "sealed"], default="dev")
    parser.add_argument("--out", type=Path, help="Output directory for results archive")
    parser.add_argument("--workers", type=int, default=4, help="Parallel worker processes")
    parser.add_argument("--verify", type=Path, help="Verify an existing archive directory instead of running")
    args = parser.parse_args()

    if args.verify is not None:
        res = verify_archive(args.verify)
        print(json.dumps(res, indent=2, sort_keys=True))
        return

    if args.out is None:
        parser.error("--out is required unless --verify is provided")

    summary = run_suite(args.split, args.out, args.workers)
    print(
        f"NA-1 ({summary['split']}): overall_pass={summary['overall_pass']} "
        f"gates={summary['gates_passed']}/{summary['gates_total']} "
        f"checks={summary['checks_passed']}/{summary['checks_total']} "
        f"holm={summary['holm_passed']}/{summary['holm_total']}"
    )
    for gname, gdata in summary["gates"].items():
        print(f"  - {gname}: pass={gdata['pass']} metrics={json.dumps(gdata['metrics'], sort_keys=True)}")


if __name__ == "__main__":
    main()
