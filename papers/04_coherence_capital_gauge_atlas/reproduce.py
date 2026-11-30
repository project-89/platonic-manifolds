#!/usr/bin/env python3
"""
1-Command CPU Reproducibility Verifier for Paper 4 (v1.0.1):
  "Coherence Capital and Non-Abelian Procrustes Gauge Transport on a
   50,257-Token English Atlas: Scale-Invariant Analytical Geometry,
   Fiber-Bundle Hybrid Language Modeling, and Compositional Boundaries"

Runs in < 1 second on any laptop CPU (pure NumPy + SciPy, zero GPU, zero NNs).
Verifies six core analytical invariants live via `zero_nn v0.5.0` AND audits
pinned 12-hex SHA-256 prefixes and exact headline numerical values across all 7
frozen audited JSON receipts archived in `../../results/` (`CONV-011`–`CONV-014`;
pass `--allow-missing-artifacts` only when running outside a full repo checkout).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path
from typing import Any, Callable, Dict, Tuple

import numpy as np
import scipy.sparse as sp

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
    build_sym_knn_coupling,
    coherence_capital_log_gradient,
    fit_abelian_torus_u1,
    fit_commuting_signed_orthogonal,
    fit_procrustes_orthogonal,
    fit_ridge_linear_operator,
    fold_sequence_with_r_super,
    insert_online_sparse_directed_coherence_capital,
    max_orthogonality_error,
    max_pairwise_commutator,
    real_schur_torus_basis,
    relax_spherical_nematic_batch_diagnostics,
    row_l2_normalize,
    solve_coherence_capital_lohe,
    solve_sparse_directed_coherence_capital,
)
from zero_nn.fiber_bundle_lm import (
    build_centered_semantic_atlas,
    build_exact_mkn_prob_batch,
    fit_mkn3_eval_tables,
    fit_mkn4_eval_tables,
    rollout_causal_semantic_base,
    score_gibbs_fiber_bundle_cpu64,
)


def _sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _make_sparse_dir_graph(n: int = 72, seed: int = 19) -> sp.csr_matrix:
    """Synthetic 4-stage cyclic directed sparse graph with 3 isolated trailing nodes."""
    rng = np.random.default_rng(seed)
    labels = np.arange(n) % 4
    rows, cols, vals = [], [], []
    for i in range(n - 3):
        nxt = (labels[i] + 1) % 4
        for j in range(n - 3):
            if i == j:
                continue
            if labels[j] == nxt and rng.random() < 0.50:
                rows.append(i)
                cols.append(j)
                vals.append(float(rng.uniform(1.0, 4.0)))
            elif labels[j] == labels[i] and rng.random() < 0.05:
                rows.append(i)
                cols.append(j)
                vals.append(float(rng.uniform(0.2, 0.6)))
    return sp.csr_matrix((vals, (rows, cols)), shape=(n, n), dtype=np.float64)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Verify Paper 4 (v1.0.1) analytical invariants and 7 frozen audited JSON receipts."
    )
    parser.add_argument(
        "--allow-missing-artifacts",
        action="store_true",
        help="Skip Step [7] JSON assertions when running outside a full repository checkout.",
    )
    args = parser.parse_args()

    t0 = time.perf_counter()
    print("=" * 80)
    print(f"PAPER 4 (v1.0.1) — COHERENCE CAPITAL & GAUGE ATLAS VERIFIER (zero_nn v{zero_nn.__version__})")
    print("=" * 80)

    rng = np.random.default_rng(42)

    # ------------------------------------------------------------------
    # [1] Literal Coherence Capital C_p = I_phi * PR^p:
    #     10^6x Scale Invariance, Virial Identity & Exact p=1/2 Nystrom Fixed Point
    # ------------------------------------------------------------------
    n_tr, dim_cc = 48, 16
    centers = row_l2_normalize(rng.standard_normal((4, dim_cc)))
    lbls = np.arange(n_tr) % 4
    X_pts = row_l2_normalize(centers[lbls] + 0.35 * rng.standard_normal((n_tr, dim_cc)))
    K_raw = np.exp(-np.sum((X_pts[:, None, :] - X_pts[None, :, :]) ** 2, axis=2) / 0.5)
    Kt_tt, _ = build_sym_knn_coupling(K_raw, n_train=n_tr, knn_k=10)

    Z_ref_05, b_ref_05 = solve_coherence_capital_lohe(Kt_tt, dim=dim_cc, p=0.5, steps=120, seed=42, tol=1e-7)
    Z_lo_05, b_lo_05 = solve_coherence_capital_lohe(1e-3 * Kt_tt, dim=dim_cc, p=0.5, steps=120, seed=42, tol=1e-7)
    Z_hi_05, b_hi_05 = solve_coherence_capital_lohe(1e3 * Kt_tt, dim=dim_cc, p=0.5, steps=120, seed=42, tol=1e-7)

    max_dz_1e6 = max(
        float(np.max(np.abs(Z_lo_05 - Z_ref_05))),
        float(np.max(np.abs(Z_hi_05 - Z_ref_05))),
    )
    rel_dg_1e6 = max(
        abs(b_lo_05.gamma_self / 1e-3 - b_ref_05.gamma_self) / b_ref_05.gamma_self,
        abs(b_hi_05.gamma_self / 1e3 - b_ref_05.gamma_self) / b_ref_05.gamma_self,
    )

    max_virial_err = 0.0
    for p_chk in (0.5, 1.0):
        Z_v, b_v = solve_coherence_capital_lohe(Kt_tt, dim=dim_cc, p=p_chk, steps=40, seed=42, tol=1e-7)
        assert b_v.monotone_legal and b_v.capital_history[-1] > b_v.capital_history[0]
        KZ = Kt_tt @ Z_v
        ZC = Z_v @ (Z_v.T @ Z_v)
        E_loc_sum = float(np.sum(-np.sum(KZ * Z_v, axis=1) + (b_v.gamma_self / (2.0 * n_tr)) * np.sum(Z_v * ZC, axis=1)))
        max_virial_err = max(max_virial_err, abs(E_loc_sum - (p_chk - 1.0) * b_v.I_phi))
        G_api = coherence_capital_log_gradient(Kt_tt, Z_v, p=p_chk)
        G_ref = (2.0 / b_v.I_phi) * (KZ - (b_v.gamma_self / float(n_tr)) * ZC)
        assert float(np.max(np.abs(G_api - G_ref))) < 1e-13

    # Exact spectrahedron p=1/2 Cauchy-Schwarz maximality & Nystrom fixed-point check
    evals, evecs = np.linalg.eigh(Kt_tt)
    pos_eigs = np.maximum(evals, 0.0)
    tr_k_plus = float(np.sum(pos_eigs))
    frob_k_plus = float(np.linalg.norm(pos_eigs))
    K_plus = (evecs * pos_eigs[None, :]) @ evecs.T
    G_star = (float(n_tr) / tr_k_plus) * K_plus
    I_phi_star = float(np.sum(Kt_tt * G_star))
    frob_G_star = float(np.linalg.norm(G_star, ord="fro"))
    C_half_star = float(n_tr) * I_phi_star / frob_G_star
    gamma_auto_star = 2.0 * 0.5 * float(n_tr) * I_phi_star / (frob_G_star ** 2)
    cs_bound_err = abs(C_half_star - float(n_tr) * frob_k_plus)
    gamma_fp_err = abs(gamma_auto_star - tr_k_plus)
    # Non-vacuous maximality check: 64 random feasible spectrahedron PSD matrices (Tr=N) strictly <= C_1/2(G*)
    max_rand_c_half = -np.inf
    for _ in range(64):
        A_r = rng.standard_normal((n_tr, dim_cc))
        G_r = A_r @ A_r.T
        G_r *= float(n_tr) / float(np.trace(G_r))
        c_r = float(n_tr) * float(np.sum(Kt_tt * G_r)) / float(np.linalg.norm(G_r, ord="fro"))
        max_rand_c_half = max(max_rand_c_half, c_r)
    assert max_rand_c_half < C_half_star

    print("\n[1] Coherence Capital C_p = I_phi * PR^p (10^6x Scale Invariance & p=1/2 Nystrom Fixed Point):")
    print(
        f"    10^6x max|dZ|={max_dz_1e6:.2e} | rel|d(gamma/c)|={rel_dg_1e6:.2e} | "
        f"Virial err={max_virial_err:.2e}"
    )
    print(
        f"    Spectrahedron p=1/2 fixed point: |C_1/2(G*) - N||K_+||_F|={cs_bound_err:.2e} (max64_rand={max_rand_c_half:.2f} < {C_half_star:.2f}) | "
        f"|gamma_auto(G*) - Tr(K_+)|={gamma_fp_err:.2e} (Tr(K_+)={tr_k_plus:.4f}, sphere gamma_self={b_ref_05.gamma_self:.4f})"
    )
    assert b_ref_05.monotone_legal and b_lo_05.monotone_legal and b_hi_05.monotone_legal
    assert max_dz_1e6 < 1e-11 and rel_dg_1e6 < 1e-11
    assert max_virial_err < 1e-12
    assert cs_bound_err < 1e-12 and gamma_fp_err < 1e-12

    # ------------------------------------------------------------------
    # [2] Sparse Directed Jordan-Wielandt Coherence Capital + Zero-Drift Online Insertion
    # ------------------------------------------------------------------
    M_full = _make_sparse_dir_graph(n=72, seed=19)
    M_tr = M_full[:60, :60].tocsr()
    M_out_q = M_full[60:, :60].tocsr()
    M_in_q = M_full[:60, 60:].T.tocsr()

    Z_jw, b_jw = solve_sparse_directed_coherence_capital(M_tr, dim=16, p=0.5, steps=30, inner_steps=2, seed=42, dtype=np.float64)
    Z_jw_hi, b_jw_hi = solve_sparse_directed_coherence_capital(M_tr * 1e3, dim=16, p=0.5, steps=30, inner_steps=2, seed=42, dtype=np.float64)
    Z_jw_lo, b_jw_lo = solve_sparse_directed_coherence_capital(M_tr * 1e-3, dim=16, p=0.5, steps=30, inner_steps=2, seed=42, dtype=np.float64)

    jw_scale_err = max(float(np.max(np.abs(Z_jw - Z_jw_hi))), float(np.max(np.abs(Z_jw - Z_jw_lo))))
    jw_gamma_rel = max(
        abs(b_jw_hi.gamma_self / 1e3 - b_jw.gamma_self) / b_jw.gamma_self,
        abs(b_jw_lo.gamma_self / 1e-3 - b_jw.gamma_self) / b_jw.gamma_self,
    )

    coo = M_tr.tocoo()
    strong = coo.data >= 1.0
    fwd_scores = np.sum(b_jw.U_out[coo.row[strong]] * b_jw.W_in[coo.col[strong]], axis=1)
    rev_scores = np.sum(b_jw.U_out[coo.col[strong]] * b_jw.W_in[coo.row[strong]], axis=1)
    fwd_gt_rev = float(np.mean(fwd_scores > rev_scores))

    U_snap = b_jw.U_out.copy()
    W_snap = b_jw.W_in.copy()
    Z_q_batch, U_q_batch, W_q_batch = insert_online_sparse_directed_coherence_capital(
        M_out_q, M_in_q, b_jw, query_steps=20
    )
    anc_drift = max(float(np.max(np.abs(b_jw.U_out - U_snap))), float(np.max(np.abs(b_jw.W_in - W_snap))))
    iq_drift = 0.0
    for idx in range(M_out_q.shape[0]):
        Z_q1, U_q1, W_q1 = insert_online_sparse_directed_coherence_capital(
            M_out_q[idx : idx + 1], M_in_q[idx : idx + 1], b_jw, query_steps=20
        )
        iq_drift = max(
            iq_drift,
            float(np.max(np.abs(Z_q1[0] - Z_q_batch[idx]))),
            float(np.max(np.abs(U_q1[0] - U_q_batch[idx]))),
            float(np.max(np.abs(W_q1[0] - W_q_batch[idx]))),
        )
    zero_row = sp.csr_matrix((1, 60), dtype=np.float64)
    Z_iso, _, _ = insert_online_sparse_directed_coherence_capital(zero_row, zero_row, b_jw)

    print("\n[2] Sparse Directed Jordan-Wielandt Coherence Capital & Zero-Drift Online Insertion:")
    print(
        f"    Monotone={b_jw.monotone_legal} (logC {b_jw.log_capital_history[0]:.3f} -> {b_jw.log_capital_history[-1]:.3f}) | "
        f"10^6x max|dZ|={jw_scale_err:.2e} | fwd>rev={fwd_gt_rev:.3f}"
    )
    print(f"    Online insertion: anchor_drift={anc_drift:.1e} | inter_query_drift={iq_drift:.1e} | isolated_zero={bool(np.all(Z_iso == 0.0))}")
    assert b_jw.monotone_legal and b_jw.log_capital_history[-1] > b_jw.log_capital_history[0]
    assert jw_scale_err < 1e-11 and jw_gamma_rel < 1e-11
    assert fwd_gt_rev > 0.90
    assert anc_drift == 0.0 and iq_drift == 0.0 and bool(np.all(Z_iso == 0.0))

    # ------------------------------------------------------------------
    # [3] Orthogonal Procrustes O(d) Polar Optimality vs Abelian SO(2)^{d/2} & Ridge
    # ------------------------------------------------------------------
    d_g = 16
    U_g = row_l2_normalize(rng.standard_normal((160, d_g)))
    R_true = fit_procrustes_orthogonal(rng.standard_normal((d_g, d_g)))
    V_g = row_l2_normalize(U_g @ R_true + 0.15 * rng.standard_normal((160, d_g)))
    G_uu = U_g.T @ U_g
    M_uv = U_g.T @ V_g

    R_proc = fit_procrustes_orthogonal(M_uv)
    Q_ab = real_schur_torus_basis(fit_procrustes_orthogonal(rng.standard_normal((d_g, d_g))))
    R_abel = fit_abelian_torus_u1(M_uv, Q_basis=Q_ab)
    A_ridge = fit_ridge_linear_operator(G_uu, M_uv, reg_lam=5.0, shrink_to_identity=True)

    tr_proc = float(np.trace(R_proc.T @ M_uv))
    tr_abel = float(np.trace(R_abel.T @ M_uv))
    tr_rand_max = max(float(np.trace(fit_procrustes_orthogonal(rng.standard_normal((d_g, d_g))).T @ M_uv)) for _ in range(30))

    M_neg = Q_ab.T @ np.diag([1.0] * (d_g - 1) + [-5.0]) @ Q_ab
    ops_signed = np.stack(
        [
            fit_commuting_signed_orthogonal(M_neg, Q_basis=Q_ab, n_sign_axes=4),
            fit_commuting_signed_orthogonal(M_uv, Q_basis=Q_ab, n_sign_axes=4),
            fit_commuting_signed_orthogonal(rng.standard_normal((d_g, d_g)), Q_basis=Q_ab, n_sign_axes=4),
        ]
    )
    det_signed_neg = float(np.linalg.det(ops_signed[0]))
    comm_signed = max_pairwise_commutator(ops_signed, max_pairs_n=3)
    ridge_res = float(np.linalg.norm((G_uu + 5.0 * np.eye(d_g)) @ A_ridge - (M_uv + 5.0 * np.eye(d_g)), ord="fro"))
    sv_proc = np.linalg.svd(R_proc, compute_uv=False)
    sv_ridge = np.linalg.svd(A_ridge, compute_uv=False)

    print("\n[3] Orthogonal Procrustes O(d) Polar Optimality vs Abelian SO(2)^{d/2} & Ridge:")
    print(
        f"    tr(R^T M): Procrustes={tr_proc:.3f} > Abelian={tr_abel:.3f} > max30_rand={tr_rand_max:.3f} | "
        f"orth_err={max_orthogonality_error(R_proc):.2e}"
    )
    print(
        f"    Signed commuting: det(R_neg)={det_signed_neg:+.1f}, ||[R_a,R_b]||_F={comm_signed:.2e} | "
        f"Ridge normal_res={ridge_res:.2e}, sv_range=[{sv_ridge[-1]:.3f}, {sv_ridge[0]:.3f}] vs O(d)=[{sv_proc[-1]:.3f}, {sv_proc[0]:.3f}]"
    )
    assert max_orthogonality_error(R_proc) < 1e-13
    assert max_orthogonality_error(R_abel) < 1e-13
    assert tr_proc > tr_abel and tr_proc > tr_rand_max
    assert abs(det_signed_neg - (-1.0)) < 1e-12 and comm_signed < 1e-13
    assert ridge_res < 1e-12 and (sv_ridge[0] - sv_ridge[-1]) > 0.02

    # ------------------------------------------------------------------
    # [4] Wave 12 Theorem 5a: Exact Associative R_super NPD Folding Identity (< 1e-14)
    # ------------------------------------------------------------------
    L_seq, D_seq = 14, 24
    X_seq = row_l2_normalize(rng.standard_normal((L_seq, D_seq)))
    R_seq = np.stack([fit_procrustes_orthogonal(rng.standard_normal((D_seq, D_seq))) for _ in range(L_seq)])
    spans = [(1, 4), (6, 8), (10, 12)]

    h_flat = np.zeros(D_seq, dtype=np.float64)
    for t in range(L_seq):
        h_flat = (h_flat + X_seq[t]) @ R_seq[t]

    fold_exact = fold_sequence_with_r_super(X_seq, R_seq, spans, apply_r_super=True, inject_super_state=True)
    fold_norsup = fold_sequence_with_r_super(X_seq, R_seq, spans, apply_r_super=False, inject_super_state=True)
    assoc_err = float(np.linalg.norm(fold_exact.outer_state - h_flat))
    norsup_diff = float(np.linalg.norm(fold_norsup.outer_state - h_flat))
    z_sup_same = max(
        float(np.linalg.norm(a - b)) for a, b in zip(fold_exact.super_states, fold_norsup.super_states)
    )

    print("\n[4] Wave 12 Thm 5a Associative R_super NPD Folding Identity:")
    print(
        f"    ||h_folded - h_flat||_2={assoc_err:.2e} (< 1e-14) | max R_super orth_err={fold_exact.max_r_super_orth_err:.2e} | "
        f"span_del diff={norsup_diff:.3f} (z_super match={z_sup_same:.1e})"
    )
    assert assoc_err < 1e-14
    assert fold_exact.max_r_super_orth_err < 1e-13
    assert norsup_diff > 0.5 and z_sup_same == 0.0

    # ------------------------------------------------------------------
    # [5] Backtracking Spherical Nematic Relaxation Monotonic Energy Decrease
    # ------------------------------------------------------------------
    N_rel, D_rel = 128, 32
    H_rel = row_l2_normalize(rng.standard_normal((N_rel, D_rel)))
    U_bath = row_l2_normalize(rng.standard_normal((256, D_rel)))
    C_bath = (U_bath.T @ U_bath) / float(U_bath.shape[0])
    diag_rel = relax_spherical_nematic_batch_diagnostics(H_rel, C_bath, gamma_nem=16.0, steps=8, eta_init=0.25)

    print("\n[5] Backtracking Spherical Nematic Relaxation:")
    print(
        f"    n_energy_increases={diag_rel['n_energy_increases']} | mean_dE={diag_rel['mean_energy_drop']:.6f} | "
        f"grad_norm: {diag_rel['mean_grad_norm_init']:.4f} -> {diag_rel['mean_grad_norm_final']:.6f} | "
        f"moved={diag_rel['frac_rows_moved']:.4f} | unit_err={diag_rel['max_unit_norm_err']:.2e}"
    )
    assert diag_rel["n_energy_increases"] == 0
    assert diag_rel["mean_energy_drop"] < -1e-4
    assert diag_rel["mean_grad_norm_final"] < 0.05 * diag_rel["mean_grad_norm_init"]
    assert diag_rel["frac_rows_moved"] == 1.0
    assert diag_rel["max_unit_norm_err"] < 1e-13

    # ------------------------------------------------------------------
    # [6] Fiber-Bundle LM (`zero_nn.fiber_bundle_lm`):
    #     0.0e+00 Causality & Article Reset, < 1e-14 MKN-3/MKN-4 & Gibbs Normalization
    # ------------------------------------------------------------------
    V_fb, d_fb = 48, 16
    EOS_fb = V_fb - 1
    U_fb = rng.standard_normal((V_fb, d_fb)).astype(np.float32)
    U_fb /= np.linalg.norm(U_fb, axis=1, keepdims=True)
    cone_fb = np.zeros(d_fb, dtype=np.float32)
    cone_fb[0] = 2.5
    U_fb = U_fb + cone_fb[None, :]
    U_fb /= np.linalg.norm(U_fb, axis=1, keepdims=True)
    U_fb[EOS_fb] = 0.0
    cnt_fb = rng.integers(5, 300, size=V_fb)
    cnt_fb[EOS_fb] = 0
    U_sem, sif_w, _ = build_centered_semantic_atlas(U_fb, cnt_fb, eos_id=EOS_fb, sif_a=0.0, center=True)

    art1 = [np.array([1, 2, 3, 4, 5, 6, 7], dtype=np.int32), np.array([8, 9, 10, 11, 12], dtype=np.int32)]
    art1_mut = [np.array([1, 2, 3, 4, 5, 41, 42], dtype=np.int32), np.array([25, 26, 27, 28, 29], dtype=np.int32)]
    art2 = [np.array([15, 16, 17, 18, 19, 20], dtype=np.int32)]
    _, _, _, _, B_orig = rollout_causal_semantic_base([art1, art2], U_sem, sif_w, decay_lambda=0.995)
    _, _, _, _, B_mut = rollout_causal_semantic_base([art1_mut, art2], U_sem, sif_w, decay_lambda=0.995)
    n_art1_rows = (len(art1[0]) - 2) + (len(art1[1]) - 2)
    future_leak = float(np.max(np.abs(B_orig[:4] - B_mut[:4])))
    art_reset_leak = float(np.max(np.abs(B_orig[n_art1_rows:] - B_mut[n_art1_rows:])))

    # Exact float64 MKN-3 & non-standard 4-gram -> MKN-3 probability sums + Gibbs reduction
    tr_chunks = []
    probs_zipf = np.exp(-0.12 * np.arange(V_fb - 1))
    probs_zipf /= np.sum(probs_zipf)
    for _ in range(25):
        tr_chunks.append(rng.choice(np.arange(V_fb - 1), size=120, p=probs_zipf).astype(np.int32))
        tr_chunks.append(np.array([EOS_fb], dtype=np.int32))
    train_fb = np.concatenate(tr_chunks)
    ev_p2 = np.array([-1, 0, 1, 2, 42, 43, 0, 1], dtype=np.int32)
    ev_p1 = np.array([0, 1, 2, 3, 43, 44, 0, 2], dtype=np.int32)
    ev_cur = np.array([1, 2, 3, 4, 44, 45, 1, 3], dtype=np.int32)
    ev_tgt = np.array([2, 3, 4, 5, 0, 1, 2, 4], dtype=np.int32)
    mkn3_t = fit_mkn3_eval_tables(train_fb, ev_p1, ev_cur, vocab_size=V_fb, eos_id=EOS_fb)
    mkn4_t = fit_mkn4_eval_tables(train_fb, ev_p2, ev_p1, ev_cur, vocab_size=V_fb, eos_id=EOS_fb)
    P3, _ = build_exact_mkn_prob_batch(mkn3_t, ev_cur, mkn3_t.ctx2_idx, dtype=np.float64)
    P4, g4 = build_exact_mkn_prob_batch(mkn3_t, ev_cur, mkn3_t.ctx2_idx, mkn4=mkn4_t, ctx3_batch=mkn4_t.ctx3_idx, dtype=np.float64)
    mkn3_sum_err = float(np.max(np.abs(np.sum(P3, axis=1) - 1.0)))
    mkn4_sum_err = float(np.max(np.abs(np.sum(P4, axis=1) - 1.0)))
    t1_reduce_err = float(np.max(np.abs(P4[0] - P3[0])))

    W_fb = row_l2_normalize(rng.standard_normal((V_fb, d_fb)))
    B_ev = row_l2_normalize(rng.standard_normal((len(ev_tgt), d_fb)))
    F_ev = row_l2_normalize(rng.standard_normal((len(ev_tgt), d_fb)))
    sc_zero = score_gibbs_fiber_bundle_cpu64(P3, ev_tgt, W_fb, beta_base=0.0, beta_fib=0.0)
    gibbs_red_err = float(np.max(np.abs(sc_zero["nll"] - (-np.log(P3[np.arange(len(ev_tgt)), ev_tgt])))))
    sc_full = score_gibbs_fiber_bundle_cpu64(P4, ev_tgt, W_fb, B_sem=B_ev, F_fib=F_ev, gate_fib=g4, tau_base=1.0, beta_base=4.0, beta_fib=2.0)

    print("\n[6] Fiber-Bundle LM (`zero_nn.fiber_bundle_lm`) Causality, Exact MKN & Gibbs:")
    print(
        f"    future_leak={future_leak:.1e} | article_reset_leak={art_reset_leak:.1e} | "
        f"MKN3/4 sum_err={mkn3_sum_err:.2e}/{mkn4_sum_err:.2e} | t1_reduce={t1_reduce_err:.1e}"
    )
    print(
        f"    Gibbs(beta=0) reduction err={gibbs_red_err:.2e} | "
        f"Gibbs(bb=4,bf=2) norm err={sc_full['max_gibbs_norm_err']:.2e}"
    )
    assert future_leak == 0.0 and art_reset_leak == 0.0
    assert mkn3_sum_err < 1e-14 and mkn4_sum_err < 1e-14 and t1_reduce_err == 0.0
    assert gibbs_red_err < 1e-12 and sc_full["max_gibbs_norm_err"] < 1e-14

    # ------------------------------------------------------------------
    # [7] Pinned 12-Hex SHA-256 & Exact Headline Audit of All 7 Frozen Audited JSONs
    # ------------------------------------------------------------------
    res_dir = HERE.parents[1] / "results"
    artifact_checks: Dict[str, Tuple[str, str, Callable[[Dict[str, Any]], bool]]] = {
        "results_coherence_capital_lohe_5llm.json": (
            "e59d2079a799",
            "CONV-011: p=0.5 68.87% (gamma_self=44.86 vs 45.39), 10^6x 0.00 pp drift vs fixed-g 4.74%, Cohort B p=1.0 41.32%",
            lambda d: abs(d["part1_5llm"]["solvers"]["coherence_capital_p=0.5"]["test_388"]["top10"] - 0.6887) < 1e-9
            and abs(d["part1_5llm"]["solvers"]["coherence_capital_p=0.5"]["gamma_self"] - 44.8557) < 1e-4
            and abs(d["water_filling_world_graph_5llm"]["gamma_nys"] - 45.38872368916495) < 1e-9
            and abs(d["part2_scale_and_size_stress"]["scale_invariance_1e6x"]["coherence_capital_p=0.5"]["c=1000"]["test_top10"] - 0.6887) < 1e-9
            and abs(d["part2_scale_and_size_stress"]["scale_invariance_1e6x"]["nematic_lohe_fixed_g=45.4"]["c=1000"]["test_top10"] - 0.0474) < 1e-9
            and abs(d["part3_cross_domain_r3d_cohort_b"]["arms"]["coherence_capital_p=1.0"]["bal_acc_mean"] - 0.41319) < 1e-6,
        ),
        "results_coherence_capital_50k_wikitext.json": (
            "3be9eb9a7b90",
            "CONV-012: 50,257-word CC_dirJW_p1.0 72.20%/95.40% GPT-2 wte, 500-word 0.0-drift insert 81.60%/99.40%, 3-LLM sent 91.92%",
            lambda d: d["vocab_size"] == 50257
            and abs(d["part1_word_arms"]["CC_dirJW_p1.0"]["gpt2_wte_heldout"]["top1"] - 0.722) < 1e-9
            and abs(d["part1_word_arms"]["CC_dirJW_p1.0"]["gpt2_wte_heldout"]["top10"] - 0.954) < 1e-9
            and abs(d["part1_word_arms"]["fixed_gamma10_lohe"]["gpt2_wte_heldout"]["top10"] - 0.0665) < 1e-9
            and d["part1b_inductive_unseen_words"]["anchor_drift"] == 0.0
            and d["part1b_inductive_unseen_words"]["inter_query_drift"] == 0.0
            and abs(d["part1b_inductive_unseen_words"]["inductive_500way_gpt2"]["top10"] - 0.994) < 1e-9
            and abs(d["part2_sentence_benchmark"]["arms"]["cc_jw05__mean"]["mean_3llm_top10"] - 0.919167) < 1e-5,
        ),
        "val_calibration_organ4_procrustes_50k.json": (
            "fd9cd6c9878d",
            "CONV-013 val lock: rho=0.0, alpha_proc=0.45, beta_proc=9.0, gamma_nem=32.0, 6 steps",
            lambda d: d["locked_hyperparameters"]["rho_state_proc"] == 0.0
            and abs(d["locked_hyperparameters"]["alpha_lm_proc"] - 0.45) < 1e-9
            and abs(d["locked_hyperparameters"]["per_arm_beta"]["procrustes_O128_gauge"] - 9.0) < 1e-9
            and abs(d["locked_hyperparameters"]["gamma_nem"] - 32.0) < 1e-9
            and d["locked_hyperparameters"]["relax_steps"] == 6,
        ),
        "results_organ4_procrustes_50k.json": (
            "1efab4d786f0",
            "CONV-013: P1 R_super 99.65%/99.90%/75.92%, P2 597.04/614.41 PPL (20/20), P3 80.50%/82.00% SR order",
            lambda d: abs(d["pillar1_r_super_npd_folding"]["summary"]["combined"]["npd_r_super_applied"]["outer_polarity_acc"]["mean"] - 0.9965) < 1e-6
            and abs(d["pillar1_r_super_npd_folding"]["summary"]["combined"]["npd_r_super_applied"]["inner_role_acc"]["mean"] - 0.998979) < 1e-5
            and abs(d["pillar1_r_super_npd_folding"]["summary"]["combined"]["npd_r_super_applied"]["joint_all_exact_acc"]["mean"] - 0.75925) < 1e-5
            and abs(d["pillar2_wikitext103_50k_lm"]["arms"]["procrustes_O128_plus_relax"]["ppl_overall"] - 597.04) < 1e-6
            and abs(d["pillar2_wikitext103_50k_lm"]["arms"]["procrustes_O128_gauge"]["ppl_overall"] - 614.41) < 1e-6
            and abs(d["pillar2_wikitext103_50k_lm"]["arms"]["symbolic_kn_bigram"]["ppl_overall"] - 185.94) < 1e-6
            and abs(d["pillar2_wikitext103_50k_lm"]["arms"]["symbolic_trigram_kn2_backoff"]["ppl_overall"] - 107.86) < 1e-6
            and all(c["wins_a_better"] == 20 for c in d["pillar2_wikitext103_50k_lm"]["paired_contrasts_20chunks"].values())
            and abs(d["pillar3_sentence_alignment_33articles"]["arms"]["cc_procrustes_gauge"]["order_rev_shift_removed_2x2_gpt2_L12"] - 0.805) < 1e-9
            and abs(d["pillar3_sentence_alignment_33articles"]["arms"]["cc_procrustes_gauge"]["order_rev_shift_removed_2x2_qwen_L14"] - 0.820) < 1e-9,
        ),
        "val_calibration_fiber_bundle_50k.json": (
            "3164dc720492",
            "CONV-014A val lock: decay=0.995, MKN3 bb=4/bf=2, MKN4 bb=4/bf=1, relax gamma=16, tau=1.0",
            lambda d: abs(d["locked_hyperparameters"]["decay_lambda"] - 0.995) < 1e-9
            and abs(d["locked_hyperparameters"]["hybrid_mkn3_full_fb_beta_base"] - 4.0) < 1e-9
            and abs(d["locked_hyperparameters"]["hybrid_mkn3_full_fb_beta_fib"] - 2.0) < 1e-9
            and abs(d["locked_hyperparameters"]["hybrid_mkn4_full_fb_beta_fib"] - 1.0) < 1e-9
            and abs(d["locked_hyperparameters"]["sa_fb_relax_gamma_nem"] - 16.0) < 1e-9
            and abs(d["locked_hyperparameters"]["diag_mkn3_tempered_tau"] - 1.0) < 1e-9,
        ),
        "results_fiber_bundle_50k_lm.json": (
            "b634ba08b756",
            "CONV-014A: 12/12 Holm-12 PASS, Tier-1 518.43/504.24 PPL, MKN-3 99.47->85.82, Order-4 85.65->76.51",
            lambda d: abs(d["arms"]["sa_fiber_bundle"]["ppl_overall"] - 518.43) < 1e-6
            and abs(d["arms"]["sa_fiber_bundle_plus_relax"]["ppl_overall"] - 504.24) < 1e-6
            and abs(d["arms"]["symbolic_mkn_trigram"]["ppl_overall"] - 99.47) < 1e-6
            and abs(d["arms"]["hybrid_mkn3_sem_base_only"]["ppl_overall"] - 86.08) < 1e-6
            and abs(d["arms"]["hybrid_mkn3_full_fiber_bundle"]["ppl_overall"] - 85.82) < 1e-6
            and abs(d["arms"]["symbolic_mkn_4gram"]["ppl_overall"] - 85.65) < 1e-6
            and abs(d["arms"]["hybrid_mkn4_full_fiber_bundle"]["ppl_overall"] - 76.51) < 1e-6
            and len(d["preregistered_contrasts_12"]) == 12
            and all(c["p_holm12"] < 0.05 for c in d["preregistered_contrasts_12"].values()),
        ),
        "results_track_b_compositional_algebra.json": (
            "4bc46958d1c8",
            "CONV-014B: B1 6/6 (100% vs 50% Adam), B2-(ii) D2 30.0% vs 10.0-12.5%, B3 4.33e-16 invol & polar sel p=0.0015",
            lambda d: abs(d["part_b1_non_commutativity_closure"]["summary"]["nonab_block_O4x4_dof24"]["b1a_2step_order_2x2"]["mean"] - 1.0) < 1e-9
            and abs(d["part_b1_non_commutativity_closure"]["summary"]["nonab_block_O4x4_dof24"]["b1b_interaction_2x2"]["mean"] - 0.998687) < 1e-5
            and abs(d["part_b1_non_commutativity_closure"]["summary"]["comm_oracle_grad_O56_dof32"]["b1a_2step_order_2x2"]["mean"] - 0.5) < 1e-9
            and abs(d["part_b1_non_commutativity_closure"]["summary"]["comm_oracle_grad_O56_dof32"]["b1b_interaction_2x2"]["mean"] - 0.5) < 1e-9
            and all(c["wins"] == 20 and abs(c["p_holm6"] - 1.144e-5) < 1e-7 for c in d["part_b1_non_commutativity_closure"]["paired_contrasts_holm6"].values())
            and abs(d["part_b2_ii_intrinsic_zero_llm_role_binding"]["tier2_real_english_50k_gauge"]["test_d2_zero_shot_doubly_nested"]["real_en_npd_folded_O64"]["joint_mat_emb_subj_in_sent"] - 0.30) < 1e-6
            and abs(d["part_b2_ii_intrinsic_zero_llm_role_binding"]["tier2_real_english_50k_gauge"]["test_d2_zero_shot_doubly_nested"]["real_en_flat_procrustes_O64"]["joint_mat_emb_subj_in_sent"] - 0.10) < 1e-6
            and abs(d["part_b3_signed_reflection_polarity_inversion"]["sentence_level_test40"]["cc_procrustes_gauge_plus_R_not_hero"]["double_neg_sent_max_l2_err_40"] - 4.326e-16) < 1e-18
            and abs(d["part_b3_signed_reflection_polarity_inversion"]["paired_contrasts_holm8"]["word_neutral_vs_polar_selectivity_vs_rand"]["p_holm8"] - 0.0015) < 1e-6,
        ),
    }

    print("\n[7] Pinned 12-Hex SHA-256 & Exact Headline Audit of All 7 Frozen Audited JSONs:")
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
    print("\n" + "=" * 80)
    print(f"ALL 6 ANALYTICAL INVARIANTS + {verified}/{len(artifact_checks)} FROZEN JSON AUDITS PASSED IN {elapsed:.2f}s!")
    print("=" * 80)


if __name__ == "__main__":
    main()
