#!/usr/bin/env python3
"""
1-Command CPU Reproducibility Verifier for Paper 5 (v1.0.0):
  "Black-Box Geometric Extraction, Unified Space ⊕ Gauge Coherence Capital,
   and Zero-Extra-Draw Algebraic Self-Verification"

Runs in < 2 seconds on any laptop CPU (pure NumPy + SciPy, zero GPU, zero NNs).
Verifies four live analytical invariant suites via `zero_nn v0.9.0` AND audits
pinned 12-hex SHA-256 prefixes and exact headline numerical assertions across
all 3 frozen audited JSON receipts archived in `../../results/`
(`CONV-018` / `EXP-NEXT-12`, `CONV-019` / `EXP-NEXT-13`, `CONV-020` / `EXP-NEXT-14`;
pass `--allow-missing-artifacts` only when running standalone outside a full repo checkout).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
import time
from pathlib import Path
from typing import Any, Callable, Dict, List, Tuple

import numpy as np

# Resolve `zero_nn` via relative repository layout (zero hardcoded machine paths)
HERE = Path(__file__).resolve().parent
CANDIDATES = [
    HERE.parents[1],  # platonic-manifolds root
    HERE.parents[2] if len(HERE.parents) > 2 else HERE,
]
for cand in CANDIDATES:
    if (cand / "zero_nn").is_dir():
        sys.path.insert(0, str(cand))
        break

import zero_nn
from zero_nn import (
    anti_self_dual_su2_4,
    apply_subspace_factored_gauge_fold,
    chirality_index_so4,
    competing_basin_contrastive_relax,
    discover_gauge_operators_from_stream,
    discover_unsupervised_transition_fiber,
    estimate_algebraic_equivariance_precision,
    filter_transitions_by_equivariance,
    fit_abelian_step_bank,
    fit_procrustes_orthogonal,
    fit_sector_step_procrustes_bank,
    gauge_spherical_grad,
    normalized_gauge_capital,
    o_d_invariant_gram_distance,
    polar_procrustes_denoising_margin,
    riemannian_hessian_su2_crystal,
    rollout_associative_step_chain,
    row_l2_normalize,
    select_precision_weighted_fisher_subset,
    self_dual_su2_4,
    solve_unified_metriplectic_ascent,
    unified_space_gauge_observables,
    unified_spherical_grads,
)
from zero_nn.trace_manifold_transfer import _polar_orth_canonical


def _sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _s3_apply(state: Tuple[int, int, int], op: str) -> Tuple[int, int, int]:
    a, b, c = state
    if op == "swap_01":
        return (b, a, c)
    if op == "swap_12":
        return (a, c, b)
    if op == "swap_02":
        return (c, b, a)
    if op == "rotate_fwd":
        return (c, a, b)
    return state


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Verify Paper 5 (v1.0.0) analytical invariants and 3 frozen audited JSON receipts."
    )
    parser.add_argument(
        "--allow-missing-artifacts",
        action="store_true",
        help="Skip Step [5] JSON assertions when running outside a full repository checkout.",
    )
    args = parser.parse_args()

    t0 = time.perf_counter()
    print("=" * 82)
    print(f"PAPER 5 (v1.0.0) — GEOMETRIC EXTRACTION & GAUGE CAPITAL VERIFIER (zero_nn v{zero_nn.__version__})")
    print("=" * 82)

    rng = np.random.default_rng(14005)

    # ------------------------------------------------------------------
    # [1] Module 25/26 Unified Space ⊕ Gauge Invariants:
    #     Exact su(2)_L/R Crystal, Finite-Diff Unified Grads, Jacobi-Noether,
    #     Coupled Metriplectic Ascent, and Exact 15x15 Rational Riemannian Hessian
    # ------------------------------------------------------------------
    S_L = self_dual_su2_4()
    S_R = anti_self_dual_su2_4()
    cap_L = normalized_gauge_capital(S_L, p=1.0)
    cap_R = normalized_gauge_capital(S_R, p=1.0)
    chi_L = chirality_index_so4(S_L)
    chi_R = chirality_index_so4(S_R)
    grad_L = float(np.linalg.norm(gauge_spherical_grad(S_L, p=1.0)))
    grad_R = float(np.linalg.norm(gauge_spherical_grad(S_R, p=1.0)))

    assert abs(cap_L["F_hat"] - 4.0 / 3.0) < 1e-14 and abs(cap_R["F_hat"] - 4.0 / 3.0) < 1e-14
    assert abs(cap_L["PR_G"] - 3.0) < 1e-14 and abs(cap_R["PR_G"] - 3.0) < 1e-14
    assert abs(cap_L["C_G"] - 4.0) < 1e-14 and abs(cap_R["C_G"] - 4.0) < 1e-14
    assert abs(chi_L - 1.0) < 1e-14 and abs(chi_R - (-1.0)) < 1e-14
    assert grad_L < 1e-14 and grad_R < 1e-14

    # Finite-difference verification of unified_spherical_grads on (S^3)^6 x (S^5_r)^3
    N_sp, M_gg, D_ug = 6, 3, 4
    K_raw = rng.standard_normal((N_sp, N_sp))
    K_sym = 0.5 * (K_raw + K_raw.T) + 2.5 * np.eye(N_sp)
    z0 = row_l2_normalize(rng.standard_normal((N_sp, D_ug)))
    Om_raw = rng.standard_normal((M_gg, D_ug, D_ug))
    Om0 = 0.5 * (Om_raw - np.swapaxes(Om_raw, 1, 2))
    for a in range(M_gg):
        Om0[a] *= 2.0 / float(np.linalg.norm(Om0[a], ord="fro"))

    lam_fd, p_fd = 0.5, 1.0
    gS_an, gG_an = unified_spherical_grads(K_sym, z0, Om0, lam=lam_fd, p=p_fd)
    eps_fd = 1e-6
    max_fd_err = 0.0
    for _ in range(12):
        # Tangent perturbation on z and Om
        vS = rng.standard_normal((N_sp, D_ug))
        for i in range(N_sp):
            vS[i] -= float(np.dot(vS[i], z0[i])) * z0[i]
        vG_r = rng.standard_normal((M_gg, D_ug, D_ug))
        vG = 0.5 * (vG_r - np.swapaxes(vG_r, 1, 2))
        for a in range(M_gg):
            vG[a] -= (float(np.sum(vG[a] * Om0[a])) / float(np.sum(Om0[a] * Om0[a]))) * Om0[a]

        zp = row_l2_normalize(z0 + eps_fd * vS)
        zm = row_l2_normalize(z0 - eps_fd * vS)
        Omp = Om0 + eps_fd * vG
        Omm = Om0 - eps_fd * vG
        for a in range(M_gg):
            Omp[a] *= 2.0 / float(np.linalg.norm(Omp[a], ord="fro"))
            Omm[a] *= 2.0 / float(np.linalg.norm(Omm[a], ord="fro"))
        fp = math.log(unified_space_gauge_observables(K_sym, zp, Omp, lam=lam_fd, p=p_fd)["C_uni"])
        fm = math.log(unified_space_gauge_observables(K_sym, zm, Omm, lam=lam_fd, p=p_fd)["C_uni"])
        num_dir = (fp - fm) / (2.0 * eps_fd)
        ana_dir = float(np.sum(gS_an * vS) + np.sum(gG_an * vG))
        max_fd_err = max(max_fd_err, abs(num_dir - ana_dir))
    assert max_fd_err < 1e-7, f"Unified gradient FD mismatch: {max_fd_err}"

    # Jacobi-Noether conservation (eta = 0, A != 0) & coupled ascent (eta = 1, lam = 0.5, A != 0)
    A_r = rng.standard_normal((D_ug, D_ug))
    A_skew = 0.6 * (A_r - A_r.T)
    res_jn = solve_unified_metriplectic_ascent(
        K_sym, z0, Om0, lam=0.5, p=1.0, eta=0.0, A_transport=A_skew, dt=0.04, n_steps=60
    )
    jn_err = abs(res_jn["obs_final"]["C_uni"] - res_jn["obs_init"]["C_uni"])
    disp_jn = float(np.linalg.norm(res_jn["z_final"] - z0) + np.linalg.norm(res_jn["Om_final"] - Om0))
    assert jn_err < 1e-7 and disp_jn > 0.5

    # Coupled ascent from clustered space + near-Abelian gauge lifts unified & both sectors
    z_cl = row_l2_normalize(np.tile(z0[0], (N_sp, 1)) + 0.12 * rng.standard_normal((N_sp, D_ug)))
    # Near-Abelian Cartan torus perturbation in so(4)
    J1 = np.array([[0, -1, 0, 0], [1, 0, 0, 0], [0, 0, 0, 0], [0, 0, 0, 0]], dtype=np.float64)
    J2 = np.array([[0, 0, 0, 0], [0, 0, 0, 0], [0, 0, 0, -1], [0, 0, 1, 0]], dtype=np.float64)
    Om_ab = np.stack([J1, J2, (J1 + J2) / math.sqrt(2.0)], axis=0) + 0.08 * Om0
    Om_ab = 0.5 * (Om_ab - np.swapaxes(Om_ab, 1, 2))
    for a in range(M_gg):
        Om_ab[a] *= 2.0 / float(np.linalg.norm(Om_ab[a], ord="fro"))
    res_asc = solve_unified_metriplectic_ascent(
        K_sym, z_cl, Om_ab, lam=0.5, p=1.0, eta=1.0, A_transport=A_skew, dt=0.04, n_steps=80
    )
    assert res_asc["monotone_legal"]
    assert res_asc["obs_final"]["C_uni"] > res_asc["obs_init"]["C_uni"]
    assert res_asc["obs_final"]["C_G"] > res_asc["obs_init"]["C_G"]

    # Exact 15x15 rational Riemannian Hessian at su(2)_L across p in {0.5, 1.0, 2.0}
    max_hess_err = 0.0
    for p_h in (0.5, 1.0, 2.0):
        h_res = riemannian_hessian_su2_crystal(p=p_h, eps=1e-5)
        assert h_res["n_positive"] == 0 and h_res["n_zero"] == 3 and h_res["n_negative"] == 12
        max_hess_err = max(max_hess_err, h_res["max_abs_err"])
    assert max_hess_err < 1e-7

    print("\n[1] Module 25/26 Unified Space ⊕ Gauge Invariants & 4D Chiral Crystal:")
    print(
        f"    su(2)_L/R exact crystal: F_hat={cap_L['F_hat']:.6f} (4/3), PR_G={cap_L['PR_G']:.6f}, "
        f"chi=({chi_L:+.6f}, {chi_R:+.6f}), ||grad||={max(grad_L, grad_R):.2e}"
    )
    print(
        f"    Unified FD grad err={max_fd_err:.2e} (<1e-7) | Jacobi-Noether err={jn_err:.2e} "
        f"(disp={disp_jn:.2f}) | Coupled ascent={res_asc['obs_init']['C_uni']:.3f}->{res_asc['obs_final']['C_uni']:.3f} "
        f"(legal={res_asc['monotone_legal']})"
    )
    print(f"    15x15 Rational Riemannian Hessian (p in {{0.5,1,2}}): 0 pos / 3 zero / 12 neg | max_err={max_hess_err:.2e} (<1e-7)")

    # ------------------------------------------------------------------
    # [2] Module 25 Thms 3 & 4a/4b: Canonical Polar Nullspace Cleanliness,
    #     All-Filler Zero-FP Guard & 90%-Filler S_3 Operator Discovery
    # ------------------------------------------------------------------
    # Rank-deficient symmetric projector M = Q_r Q_r^T must map cleanly to I_D
    Q_rand = fit_procrustes_orthogonal(rng.standard_normal((16, 16)))
    M_rank6 = Q_rand[:, :6] @ Q_rand[:, :6].T
    R_null_clean = _polar_orth_canonical(M_rank6)
    null_id_err = float(np.linalg.norm(R_null_clean - np.eye(16), ord="fro"))
    assert null_id_err < 1e-13

    # Build 6 states of S_3, 4 non-Abelian ops, 12 filler tokens
    s3_states = [(0, 1, 2), (0, 2, 1), (1, 0, 2), (1, 2, 0), (2, 0, 1), (2, 1, 0)]
    s3_ops = ["swap_01", "swap_12", "swap_02", "rotate_fwd"]
    fillers = [f"fill_{i}" for i in range(12)]
    all_toks = s3_ops + fillers

    # All-filler stream (3% jitter) -> zero false-positive operators
    all_filler_stream: List[Tuple[str, Tuple[int, int, int], Tuple[int, int, int]]] = []
    cur = s3_states[0]
    for _ in range(900):
        ft = fillers[int(rng.integers(0, len(fillers)))]
        nxt = s3_states[int(rng.integers(0, len(s3_states)))] if rng.random() < 0.03 else cur
        all_filler_stream.append((ft, cur, nxt))
        cur = nxt
    res_all_fill = discover_gauge_operators_from_stream(
        all_filler_stream, state_vocab=s3_states, token_vocab=fillers, dim=16, cc_steps=40, seed=14011
    )
    assert len(res_all_fill["discovered_operators"]) == 0

    # 90%-filler (3%-jittered) S_3 stream -> exact F1 = 1.0 & 0.0 base drift
    mixed_stream: List[Tuple[str, Tuple[int, int, int], Tuple[int, int, int]]] = []
    cur = s3_states[0]
    for _ in range(1600):
        if rng.random() < 0.10:
            op = s3_ops[int(rng.integers(0, len(s3_ops)))]
            nxt = _s3_apply(cur, op)
            mixed_stream.append((op, cur, nxt))
        else:
            ft = fillers[int(rng.integers(0, len(fillers)))]
            nxt = s3_states[int(rng.integers(0, len(s3_states)))] if rng.random() < 0.03 else cur
            mixed_stream.append((ft, cur, nxt))
        cur = nxt

    res_disc = discover_gauge_operators_from_stream(
        mixed_stream, state_vocab=s3_states, token_vocab=all_toks, dim=16, cc_steps=60, seed=14012
    )
    disc_set = set(res_disc["discovered_operators"])
    tp = len(disc_set & set(s3_ops))
    fp = len(disc_set - set(s3_ops))
    fn = len(set(s3_ops) - disc_set)
    f1_s3 = (2.0 * tp) / max(2.0 * tp + fp + fn, 1.0)
    assert f1_s3 == 1.0 and res_disc["max_orth_err"] < 1e-13

    # Deep 512-step subspace-factored fold (I_base ⊕ Q_fiber)
    tok_to_idx = res_disc["token_to_idx"]
    Z_fib = res_disc["fiber"]["Z_fiber"]
    st_to_idx = res_disc["fiber"]["state_to_idx"]
    seq_tids: List[int] = []
    st_true = s3_states[0]
    for _ in range(512):
        if rng.random() < 0.03:
            op = s3_ops[int(rng.integers(0, len(s3_ops)))]
            st_true = _s3_apply(st_true, op)
            seq_tids.append(tok_to_idx[op])
        else:
            seq_tids.append(tok_to_idx[fillers[int(rng.integers(0, len(fillers)))]])
    b0 = row_l2_normalize(rng.standard_normal((1, 8)))[0]
    fold_out = apply_subspace_factored_gauge_fold(b0, Z_fib[st_to_idx[s3_states[0]]], seq_tids, res_disc["R_gated"])
    pred_idx = int(np.argmax(Z_fib @ fold_out["fiber_final"]))
    assert pred_idx == st_to_idx[st_true]
    assert fold_out["base_drift"] == 0.0 and fold_out["associativity_err"] < 1e-13

    print("\n[2] Canonical Polar Nullspace Cleanliness, All-Filler Guard & 90%-Filler S_3 Discovery:")
    print(
        f"    Nullspace ||polar(P_6) - I||_F={null_id_err:.2e} | All-filler FP={len(res_all_fill['discovered_operators'])} | "
        f"90%-filler S_3 F1={f1_s3:.4f} (comm={res_disc['mean_group_commutator_frob']:.3f})"
    )
    print(
        f"    512-step factored fold: exact_state=True | base_drift={fold_out['base_drift']:.1e} | "
        f"assoc_err={fold_out['associativity_err']:.2e} | orth_err={res_disc['max_orth_err']:.2e}"
    )

    # ------------------------------------------------------------------
    # [3] Zero-Extra-Draw Algebraic Equivariance Precision & Filtering
    # ------------------------------------------------------------------
    # Sector 0: deterministic bijective S_3; Sector 1: state-dependent inconsistent noise
    eq_trans: List[Tuple[int, int, Any, Any]] = []
    eq_is_err: List[bool] = []
    for _ in range(90):
        st = s3_states[int(rng.integers(0, len(s3_states)))]
        mid = int(rng.integers(0, 4))
        dst_ok = _s3_apply(st, s3_ops[mid])
        eq_trans.append((0, mid, st, dst_ok))
        eq_is_err.append(False)
    for _ in range(90):
        st = s3_states[int(rng.integers(0, len(s3_states)))]
        mid = int(rng.integers(0, 4))
        dst_ok = _s3_apply(st, s3_ops[mid])
        if rng.random() < 0.65:
            wrong_pool = [x for x in s3_states if x != dst_ok]
            dst = wrong_pool[int(rng.integers(0, len(wrong_pool)))]
            eq_trans.append((1, mid, st, dst))
            eq_is_err.append(True)
        else:
            eq_trans.append((1, mid, st, dst_ok))
            eq_is_err.append(False)

    prec_out = estimate_algebraic_equivariance_precision(
        eq_trans, n_sectors=2, prior_strength=2.0, power=4.0, baseline_floor=0.0, min_tau=0.01
    )
    assert prec_out["sector_alg_scores_raw"][0] == 1.0
    assert prec_out["sector_alg_scores_raw"][1] < 0.55
    assert prec_out["sector_taus"][0] > 5.0 * prec_out["sector_taus"][1]

    # Single-draw transition consistency filtering on a clean sector with 12% injected corruptions
    filt_trans: List[Tuple[int, int, Any, Any]] = []
    filt_err: List[bool] = []
    for st in s3_states:
        for mid in range(4):
            dst_ok = _s3_apply(st, s3_ops[mid])
            wrong = [x for x in s3_states if x != dst_ok][0]
            for rep in range(5):
                is_bad = rep == 0 and (st[0] % 2 == 0)
                filt_trans.append((0, mid, st, wrong if is_bad else dst_ok))
                filt_err.append(is_bad)
    part = filter_transitions_by_equivariance(filt_trans, min_pair_support=2, majority_thresh=0.5)
    err_incons = float(np.mean([filt_err[i] for i in part["inconsistent_indices"]]))
    err_cons = float(np.mean([filt_err[i] for i in part["consistent_indices"]]))
    assert err_incons == 1.0 and err_cons == 0.0

    print("\n[3] Zero-Extra-Draw Algebraic Equivariance Precision & Partitioning:")
    print(
        f"    Sector raw alg=({prec_out['sector_alg_scores_raw'][0]:.3f} vs {prec_out['sector_alg_scores_raw'][1]:.3f}) | "
        f"taus=({prec_out['sector_taus'][0]:.3f} vs {prec_out['sector_taus'][1]:.3f}) | "
        f"Filter err: incons={err_incons:.3f} vs cons={err_cons:.3f}"
    )

    # ------------------------------------------------------------------
    # [4] Wave 16-C & Wave 17-B Analytical Invariants:
    #     Exact Sherman-Morrison MDL Telescoping (< 1e-12), O(d) Orthogonality (< 1e-13),
    #     Associative Rollout (< 1e-13), O(d) Gram Lower Bound & eta=1/2 Cliff
    # ------------------------------------------------------------------
    X_pr = row_l2_normalize(rng.standard_normal((80, 16)))
    taus_pr = np.concatenate([np.full(40, 0.85), np.full(40, 0.08)])
    fish = select_precision_weighted_fisher_subset(
        X_pr, taus_pr, budget_k=32, eps_reg=0.5, fixed_prefix_indices=list(range(8))
    )
    assert fish["mdl_telescoping_err"] < 1e-12

    # O(d) Gram invariance & Wave 16-C Thm 5a lower bound
    Za = row_l2_normalize(rng.standard_normal((24, 16)))
    Zb = row_l2_normalize(Za + 0.25 * rng.standard_normal((24, 16)))
    Q_rot = fit_procrustes_orthogonal(rng.standard_normal((16, 16)))
    g1 = o_d_invariant_gram_distance(Za, Zb)
    g2 = o_d_invariant_gram_distance(Za @ Q_rot, Zb)
    gram_inv_err = abs(g1["gram_dist_per_node"] - g2["gram_dist_per_node"])
    assert gram_inv_err < 1e-13 and g1["thm5a_bound_holds"] and g2["thm5a_bound_holds"]

    # Unsupervised Z_CC fiber + sector O(d) bank + associative rollout + Abelian comm=0
    s3_pairs = [(s, _s3_apply(s, op)) for s in s3_states for op in s3_ops]
    fib_s3 = discover_unsupervised_transition_fiber(s3_pairs, s3_states, dim=16, p=1.0, n_steps=50, seed=14021)
    assert fib_s3["monotone_legal"]
    Zp = np.stack([fib_s3["Z_fiber"][fib_s3["state_to_idx"][s]] for s in s3_states for _ in s3_ops], axis=0)
    Zn = np.stack([fib_s3["Z_fiber"][fib_s3["state_to_idx"][_s3_apply(s, op)]] for s in s3_states for op in s3_ops], axis=0)
    mids_arr = np.array([m for _ in s3_states for m in range(4)], dtype=np.int64)
    bank_o = fit_sector_step_procrustes_bank(Zp, Zn, mids_arr, n_moves=4, n_sectors=1, shrink_lambda=0.0, seed=14022)
    bank_ab = fit_abelian_step_bank(Zp, Zn, mids_arr, n_moves=4, n_sectors=1, seed=14022)
    ro = rollout_associative_step_chain(Zp[0], [0, 3, 1, 2, 3, 0], bank_o)
    assert bank_o["max_orth_err"] < 1e-13
    assert bank_ab["max_commutator_frob"] < 1e-13
    assert ro["associativity_err"] < 1e-13

    # Wave 17-B Thm 4b2 sharp eta = 1/2 polar-Procrustes phase cliff against single rival operator
    R_star = fit_procrustes_orthogonal(rng.standard_normal((8, 8)))
    R_rival = -R_star  # exact orthogonal rival (tr(R_rival^T R_star) = -8)
    m_below = polar_procrustes_denoising_margin(R_star, (1.0 - 0.35) * R_star + 0.35 * R_rival)
    m_above = polar_procrustes_denoising_margin(R_star, (1.0 - 0.65) * R_star + 0.65 * R_rival)
    assert m_below["operator_frob_err"] < 1e-13 and abs(m_below["operator_normalized_trace_align"] - 1.0) < 1e-13
    assert abs(m_above["operator_normalized_trace_align"] - (-1.0)) < 1e-13

    # Wave 16-C Thm 4 shifted-Goldilocks competing-basin escape
    zp_g = row_l2_normalize(np.array([[1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]]))[0]
    ze_g = row_l2_normalize(np.array([[0.3, math.sqrt(1.0 - 0.09), 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]]))[0]
    z_mid = row_l2_normalize((zp_g + ze_g)[None, :])[0]
    rel_trapped = competing_basin_contrastive_relax(z_mid, zp_g, ze_g, w_err=1.5, alpha_ctrl=0.0)
    rel_escaped = competing_basin_contrastive_relax(z_mid, zp_g, ze_g, w_err=1.5, alpha_ctrl=2.0)
    cos_trap = float(np.dot(rel_trapped["z_final"], zp_g))
    cos_esc = float(np.dot(rel_escaped["z_final"], zp_g))
    assert cos_trap < 0.7 and cos_esc > 0.99

    print("\n[4] Wave 16-C & Wave 17-B Analytical Invariants:")
    print(
        f"    Sherman-Morrison MDL err={fish['mdl_telescoping_err']:.2e} (<1e-12) | "
        f"O(d) Gram inv err={gram_inv_err:.2e} | Thm5a={g1['thm5a_bound_holds']}"
    )
    print(
        f"    O(16) orth_err={bank_o['max_orth_err']:.2e} | assoc_err={ro['associativity_err']:.2e} | "
        f"Abelian comm={bank_ab['max_commutator_frob']:.2e}"
    )
    print(
        f"    Wave 17-B eta=1/2 cliff: align(eta=0.35)={m_below['operator_normalized_trace_align']:+.6f}, "
        f"align(eta=0.65)={m_above['operator_normalized_trace_align']:+.6f} | "
        f"Goldilocks escape: cos(alpha=0)={cos_trap:.3f} -> cos(alpha=2)={cos_esc:.4f}"
    )

    # ------------------------------------------------------------------
    # [5] Pinned 12-Hex SHA-256 & Exact Headline Audit of All 3 Frozen Audited JSONs
    # ------------------------------------------------------------------
    res_dir = HERE.parents[1] / "results"
    artifact_checks: Dict[str, Tuple[str, str, Callable[[Dict[str, Any]], bool]]] = {
        "exp_next_12_trace_transfer_results.json": (
            "b05fe162e0e9",
            "CONV-018 (10/13 Holm): Zero-NN 59.5% vs Teacher 42.5% (D2 100%), H4a 27.5->96.5%, H4b +0.1614, H6b -5.7pp noise trap",
            lambda d: d["summary_13_hypotheses"]["n_confirmed"] == 10
            and d["summary_13_hypotheses"]["n_total"] == 13
            and d["verification_audits"]["all_audits_pass"] is True
            and abs(d["collector_teacher_accuracy"]["qwen3_4b"]["test"]["final_acc"] - 0.425) < 1e-9
            and abs(d["part2_transfer_evaluations"]["qwen3_4b_O32_sector"]["test_acc"] - 0.595) < 1e-9
            and abs(d["part2_transfer_evaluations"]["qwen3_4b_O32_sector"]["test_d2_acc"] - 1.0) < 1e-9
            and abs(d["part2_transfer_evaluations"]["qwen3_4b_abelian_SO2x16"]["test_acc"] - 0.23) < 1e-9
            and abs(d["part2_transfer_evaluations"]["identity_fiber_R_eq_I"]["test_acc"] - 0.165) < 1e-9
            and abs(d["h4a_competing_basin_details"]["primary_qwen4b_competing"]["test_pos_only_acc"] - 0.275) < 1e-9
            and abs(d["h4a_competing_basin_details"]["primary_qwen4b_competing"]["test_goldilocks_acc"] - 0.965) < 1e-9
            and abs(d["h4a_competing_basin_details"]["primary_qwen4b_competing"]["test_direct_pos_acc"] - 0.98) < 1e-9
            and abs(d["h4b_context_anchored_negation_details"]["ctx_anchored_dcos"] - 0.1614020178688593) < 1e-9
            and abs(d["family4_d_optimal_querying"]["family4_holm2"]["H6b_dopt_50pct_vs_rand20"]["mean_diff"] - (-0.05675)) < 1e-5,
        ),
        "exp_next_13_unsupervised_fisher_results.json": (
            "debf6958aa65",
            "CONV-019 (6/12 Holm): Z_CC 40.56% vs Abelian 12.22% (20/0/0), H2b +30.7pp (20/0/0), H2c 26.7->39.4%, H4a K3 38.9 vs K1 26.7%",
            lambda d: d["summary_12_hypotheses"]["n_confirmed"] == 6
            and d["summary_12_hypotheses"]["n_total"] == 12
            and d["verification_audits"]["all_audits_pass"] is True
            and abs(d["family1_unsupervised_fiber"]["models"]["Z_CC_O24_sector"]["acc"] - (73.0 / 180.0)) < 1e-9
            and abs(d["family1_unsupervised_fiber"]["models"]["Z_CC_abelian_SO2x12"]["acc"] - (22.0 / 180.0)) < 1e-9
            and abs(d["family1_unsupervised_fiber"]["models"]["hand_built_diag_O24_sector"]["acc"] - (77.0 / 180.0)) < 1e-9
            and abs(d["family2_self_consistency"]["holm3"]["H2b_sc_disagree_err_gt_agree_err"]["mean_diff"] - 0.307238095217647) < 1e-9
            and abs(d["family2_self_consistency"]["h2c_competing_w1.5"]["test_gold_acc"] - (71.0 / 180.0)) < 1e-9
            and abs(d["family3_precision_weighted_fisher"]["details"]["50pct"]["prec_test_acc"] - 0.35) < 1e-9
            and abs(d["family3_precision_weighted_fisher"]["details"]["50pct"]["unw_noprefix_test_acc"] - (46.0 / 180.0)) < 1e-9
            and abs(d["family4_3domain_and_d4"]["holm3"]["H4a_3domain_K3_vs_K1_sc_agree"]["mean_diff"] - (22.0 / 180.0)) < 1e-9
            and d["family4_3domain_and_d4"]["holm3"]["H4c_3domain_gram_qwen4b_vs_qwen06b"]["wins"] == 19,
        ),
        "exp_next_14_gauge_capital_results.json": (
            "10b2964f2a17",
            "CONV-020 (12/12 Holm): C_uni 2.280->4.503, 20/20 chiral crystal (14L/6R), 90%-filler F1=1.0 & 100% acc, 135-call Alg-Fisher 45.56% (D2 93.33%), H4a +56.7pp",
            lambda d: d["summary_12_hypotheses"]["n_confirmed"] == 12
            and d["summary_12_hypotheses"]["n_total"] == 12
            and d["verification_audits"]["all_audits_pass"] is True
            and abs(d["family1_unified_space_gauge"]["holm3"]["H1a_unified_metriplectic_ascent_vs_pure_transport"]["mean_x"] - 4.502777956579169) < 1e-9
            and d["family1_unified_space_gauge"]["chiral_crystal_summary"]["n_left_su2L"] == 14
            and d["family1_unified_space_gauge"]["chiral_crystal_summary"]["n_right_su2R"] == 6
            and d["family1_unified_space_gauge"]["hessian_audit"]["max_abs_err"] < 1e-10
            and abs(d["family2_filler_operator_discovery"]["min_operator_f1"] - 1.0) < 1e-12
            and abs(d["family2_filler_operator_discovery"]["all_m5_20_acc"]["gated_zero_nn"] - 1.0) < 1e-12
            and abs(d["family2_filler_operator_discovery"]["all_m5_20_acc"]["ungated_zero_nn"] - 0.26) < 1e-9
            and d["family2_filler_operator_discovery"]["max_base_radar_drift"] == 0.0
            and abs(d["family3_zero_extra_draw_alg_fisher"]["alg_fisher_135"]["acc"] - (82.0 / 180.0)) < 1e-9
            and abs(d["family3_zero_extra_draw_alg_fisher"]["alg_fisher_135"]["s_best_acc"] - (56.0 / 60.0)) < 1e-9
            and abs(d["family3_zero_extra_draw_alg_fisher"]["holm3"]["H3a_zero_extra_draw_equiv_separates_clean_vs_noisy"]["mean_diff"] - 0.5927407704665695) < 1e-9
            and abs(d["family4_equivariance_and_replication"]["holm3"]["H4a_zero_extra_draw_inconsistent_err_gt_consistent"]["mean_diff"] - 0.566685223308563) < 1e-9
            and abs(d["family4_equivariance_and_replication"]["models"]["Z_CC_O24_sector"]["acc"] - (79.0 / 180.0)) < 1e-9,
        ),
    }

    print("\n[5] Pinned 12-Hex SHA-256 & Exact Headline Audit of All 3 Frozen Audited JSONs:")
    verified = 0
    for fname, (sha_prefix, desc, check_fn) in artifact_checks.items():
        p = res_dir / fname
        if not p.exists():
            if args.allow_missing_artifacts:
                print(f"    [SKIP] {fname} (not present; --allow-missing-artifacts)")
                continue
            raise FileNotFoundError(f"Required frozen artifact missing: {p}")
        digest = _sha256_file(p)
        assert digest.startswith(sha_prefix), f"SHA-256 mismatch for {fname}: expected {sha_prefix}.., got {digest[:12]}.."
        data = json.loads(p.read_text(encoding="utf-8"))
        assert check_fn(data), f"Headline assertion failed for {fname}: {desc}"
        verified += 1
        print(f"    [PASS] {fname} (sha256:{digest[:12]}..) — {desc}")
    if not args.allow_missing_artifacts:
        assert verified == len(artifact_checks)

    elapsed = time.perf_counter() - t0
    print("\n" + "=" * 82)
    print(f"ALL 4 ANALYTICAL INVARIANT SUITES + {verified}/{len(artifact_checks)} FROZEN JSON AUDITS PASSED IN {elapsed:.2f}s!")
    print("=" * 82)


if __name__ == "__main__":
    main()
