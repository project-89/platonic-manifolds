"""Unit tests for analytical Procrustes gauge transport, associative R_super NPD folding,
and backtracking spherical nematic relaxation (`zero_nn/procrustes_gauge.py`)."""

from __future__ import annotations

import numpy as np
import pytest

from zero_nn import (
    fit_abelian_torus_u1,
    fit_commuting_signed_orthogonal,
    fit_procrustes_orthogonal,
    fit_ridge_linear_operator,
    fit_trigram_gauge_operators,
    fold_sequence_with_r_super,
    max_orthogonality_error,
    max_pairwise_commutator,
    real_schur_torus_basis,
    relax_spherical_nematic_batch,
    relax_spherical_nematic_batch_diagnostics,
    row_l2_normalize,
    transport_sentence_bidirectional_gauge,
)


def test_procrustes_orthogonal_maximality_and_orthogonality() -> None:
    rng = np.random.default_rng(101)
    d = 16
    M = rng.standard_normal((d, d))
    R_star = fit_procrustes_orthogonal(M)
    assert max_orthogonality_error(R_star) < 1e-12

    val_star = float(np.trace(R_star.T @ M))
    for _ in range(30):
        Q = fit_procrustes_orthogonal(rng.standard_normal((d, d)))
        assert float(np.trace(Q.T @ M)) <= val_star + 1e-10


def test_abelian_torus_exact_commutation_and_orthogonality() -> None:
    rng = np.random.default_rng(202)
    d = 16
    R_gen = fit_procrustes_orthogonal(rng.standard_normal((d, d)))
    Q_ab = real_schur_torus_basis(R_gen)
    assert max_orthogonality_error(Q_ab) < 1e-12

    ops = np.stack([fit_abelian_torus_u1(rng.standard_normal((d, d)), Q_basis=Q_ab) for _ in range(8)])
    assert max_orthogonality_error(ops) < 1e-12
    assert max_pairwise_commutator(ops, max_pairs_n=8) < 1e-12


def test_ridge_linear_matches_normal_equations() -> None:
    rng = np.random.default_rng(303)
    n, d = 120, 12
    U = rng.standard_normal((n, d))
    V = rng.standard_normal((n, d))
    lam = 7.5
    A = fit_ridge_linear_operator(U.T @ U, U.T @ V, reg_lam=lam, shrink_to_identity=True)
    # Optimality condition: (U^T U + lam I) A = U^T V + lam I
    res = (U.T @ U + lam * np.eye(d)) @ A - (U.T @ V + lam * np.eye(d))
    assert float(np.linalg.norm(res, ord="fro")) < 1e-11


def test_trigram_gauge_operator_bank_synthetic_recovery_and_boundary_masking() -> None:
    rng = np.random.default_rng(404)
    V, d = 24, 8
    X = row_l2_normalize(rng.standard_normal((V, d)))
    R_true_0 = fit_procrustes_orthogonal(rng.standard_normal((d, d)))
    R_true_1 = fit_procrustes_orthogonal(rng.standard_normal((d, d)))
    # Synthetic right vectors so (a, mid=0, b) obeys Y[b] = X[a] @ R_true_0,
    # and boundary token 23 is skipped completely.
    EOS = 23
    seq: list[int] = []
    # Build two clean families of trigrams on disjoint target embeddings
    Y = row_l2_normalize(rng.standard_normal((V, d)))
    # Construct exact pairs: for a in 2..9 -> b = a + 8 using mid=0 -> R_true_0
    for a in range(2, 10):
        Y[a + 8] = X[a] @ R_true_0
    # Generate dense clean trigrams separated by EOS so NO cross-EOS contamination occurs
    for _ in range(40):
        for a in range(2, 10):
            seq.extend([a, 0, a + 8, EOS])
    # Also include mid=1 with random pairs so n_ops_fitted >= 2
    for _ in range(40):
        for a in range(2, 10):
            b = int(rng.integers(2, 18))
            seq.extend([a, 1, b, EOS])

    bank = fit_trigram_gauge_operators(
        np.asarray(seq, dtype=np.int64),
        X,
        Y,
        top_k_tok_ids=[0, 1],
        reg_lam_proc=1e-4,
        reg_lam_ridge=1e-4,
        min_count=20,
        perm_seed=77,
        boundary_token_id=EOS,
        reverse=False,
    )
    assert bank.n_ops_fitted == 2
    assert bank.max_orth_err_procrustes < 1e-12
    assert bank.max_orth_err_abelian < 1e-12
    assert bank.max_commutator_abelian_top32 < 1e-12
    # Operator 0 must accurately map X[2..9] -> Y[10..17]
    pred_cos = np.sum((X[2:10] @ bank.R_procrustes[0].astype(np.float64)) * Y[10:18], axis=1)
    assert float(np.mean(pred_cos)) > 0.999
    # Permuted null must have exact same Frobenius norms as Procrustes and differ on slot 0
    assert not np.allclose(bank.R_permuted[0], bank.R_procrustes[0])
    # Reverse flag check: reverse bank maps Y[w_{t+1}] -> X[w_{t-1}], i.e. R_true_0^T on mid=0
    bank_rev = fit_trigram_gauge_operators(
        np.asarray(seq, dtype=np.int64),
        Y,
        X,
        top_k_tok_ids=[0, 1],
        reg_lam_proc=1e-4,
        reg_lam_ridge=1e-4,
        min_count=20,
        perm_seed=77,
        boundary_token_id=EOS,
        reverse=True,
    )
    pred_rev_cos = np.sum((Y[10:18] @ bank_rev.R_procrustes[0].astype(np.float64)) * X[2:10], axis=1)
    assert float(np.mean(pred_rev_cos)) > 0.999


def test_bidirectional_gauge_transport_norm_and_order_sensitivity() -> None:
    rng = np.random.default_rng(505)
    V, d, K = 16, 12, 6
    U = row_l2_normalize(rng.standard_normal((V, d)))
    W = row_l2_normalize(rng.standard_normal((V, d)))
    tok_to_slot = np.full(V, K, dtype=np.int32)
    tok_to_slot[:K] = np.arange(K, dtype=np.int32)
    R_fwd = np.stack([fit_procrustes_orthogonal(rng.standard_normal((d, d))) for _ in range(K + 1)])
    R_bwd = np.stack([fit_procrustes_orthogonal(rng.standard_normal((d, d))) for _ in range(K + 1)])

    s_ab = [0, 1, 2, 3, 4]
    s_ba = [4, 1, 2, 3, 0]
    v_ab = transport_sentence_bidirectional_gauge(s_ab, U, W, tok_to_slot, R_fwd, R_bwd, alpha_gauge=0.45)
    v_ab_nr = transport_sentence_bidirectional_gauge(s_ab, U, W, tok_to_slot, R_fwd, R_bwd, alpha_gauge=0.45, normalize_rot=True)
    v_ba = transport_sentence_bidirectional_gauge(s_ba, U, W, tok_to_slot, R_fwd, R_bwd, alpha_gauge=0.45)
    v_id = transport_sentence_bidirectional_gauge(s_ab, U, W, None, None, None, alpha_gauge=0.45, identity_mode=True)

    assert v_ab.shape == (2 * d,)
    assert abs(float(np.linalg.norm(v_ab)) - 1.0) < 1e-12
    assert abs(float(np.linalg.norm(v_id)) - 1.0) < 1e-12
    # normalize_rot is an exact no-op for orthogonal O(d) operators!
    assert float(np.linalg.norm(v_ab - v_ab_nr)) < 1e-12
    # Role swap must produce strictly distinct embeddings under non-abelian transport
    assert float(np.dot(v_ab, v_ba)) < 0.95


def test_fold_sequence_with_r_super_exact_associativity_and_modifier_application() -> None:
    rng = np.random.default_rng(606)
    L, D = 11, 16
    X = rng.standard_normal((L, D))
    R = np.stack([fit_procrustes_orthogonal(rng.standard_normal((D, D))) for _ in range(L)])

    # Flat sequential execution
    h_flat = np.zeros(D, dtype=np.float64)
    for t in range(L):
        h_flat = (h_flat + X[t]) @ R[t]

    # Wave 12 Theorem 5a: exact associative folding with inject_super_state=True
    res_assoc = fold_sequence_with_r_super(
        X, R, spans=[(2, 5), (7, 8)], r_locked_override=None, apply_r_super=True, inject_super_state=True
    )
    assert res_assoc.n_folds == 2
    assert res_assoc.max_r_super_orth_err < 1e-12
    assert float(np.linalg.norm(res_assoc.outer_state - h_flat)) < 1e-11
    assert len(res_assoc.super_states) == 2

    # Non-identity modifier transport (inject_super_state=False) vs span-deletion (apply_r_super=False)
    R_mod = fit_procrustes_orthogonal(rng.standard_normal((D, D)))
    res_mod = fold_sequence_with_r_super(
        X, R, spans=[(2, 5)], r_locked_override=[R_mod], apply_r_super=True, inject_super_state=False
    )
    res_del = fold_sequence_with_r_super(
        X, R, spans=[(2, 5)], r_locked_override=[R_mod], apply_r_super=False, inject_super_state=False
    )
    assert float(np.linalg.norm(res_mod.outer_state - res_del.outer_state)) > 1e-3

    # Overlapping spans must raise ValueError
    with pytest.raises(ValueError, match="Overlapping spans"):
        fold_sequence_with_r_super(X, R, spans=[(2, 5), (5, 7)])


def test_commuting_signed_orthogonal_allows_reflections_and_commutes() -> None:
    rng = np.random.default_rng(203)
    d = 16
    Q_basis = fit_procrustes_orthogonal(rng.standard_normal((d, d)))
    # Build a target reflection with det = -1 along axis d-1 in Q_basis
    D_refl = np.eye(d, dtype=np.float64)
    D_refl[-1, -1] = -1.0
    M_refl = Q_basis.T @ D_refl @ Q_basis
    R_refl = fit_commuting_signed_orthogonal(M_refl, Q_basis=Q_basis, n_sign_axes=4)
    assert max_orthogonality_error(R_refl) < 1e-12
    assert float(np.linalg.det(R_refl)) < -0.99
    assert float(np.linalg.norm(R_refl - M_refl, ord="fro")) < 1e-12

    ops = np.stack(
        [R_refl] + [fit_commuting_signed_orthogonal(rng.standard_normal((d, d)), Q_basis=Q_basis, n_sign_axes=4) for _ in range(7)]
    )
    assert max_orthogonality_error(ops) < 1e-12
    assert max_pairwise_commutator(ops, max_pairs_n=8) < 1e-12


def test_relax_spherical_nematic_batch_diagnostics_progress() -> None:
    rng = np.random.default_rng(707)
    N, d = 64, 16
    H = rng.standard_normal((N, d))
    W_raw = rng.standard_normal((128, d))
    W_raw[:, :4] *= 3.0
    W = row_l2_normalize(W_raw)
    C_cov = (W.T @ W) / float(W.shape[0])

    diag = relax_spherical_nematic_batch_diagnostics(H, C_cov, gamma_nem=1.2, steps=8, eta_init=0.25)
    assert diag["n_energy_increases"] == 0
    assert diag["frac_rows_moved"] > 0.95
    assert diag["mean_energy_drop"] < -1e-4
    assert diag["mean_grad_norm_final"] < diag["mean_grad_norm_init"]
    assert diag["max_unit_norm_err"] < 1e-12

    Z_rel, n_inc, mean_drop = relax_spherical_nematic_batch(H, C_cov, gamma_nem=1.2, steps=8, eta_init=0.25)
    assert n_inc == 0
    assert abs(mean_drop - diag["mean_energy_drop"]) < 1e-12
    assert float(np.max(np.abs(Z_rel - diag["Z"]))) < 1e-12
