"""Fast CPU invariant tests for sparse full-vocabulary & sentence Coherence Capital solvers."""

import math
import numpy as np
import pytest
import scipy.sparse as sp

from zero_nn.nematic_lohe import row_l2_normalize
from zero_nn.sparse_coherence_capital import (
    build_sif_weights,
    embed_sentence_coherence_capital,
    insert_online_sparse_directed_coherence_capital,
    solve_sparse_coherence_capital,
    solve_sparse_directed_coherence_capital,
)


def _make_sparse_sym_graph(n: int = 80, seed: int = 7) -> sp.csr_matrix:
    rng = np.random.default_rng(seed)
    # 4 latent clusters + sparse positive couplings + 3 isolated zero nodes
    labels = np.arange(n) % 4
    rows, cols, vals = [], [], []
    for i in range(n - 3):
        for j in range(i + 1, n - 3):
            prob = 0.45 if labels[i] == labels[j] else 0.04
            if rng.random() < prob:
                w = float(rng.uniform(0.5, 3.0))
                rows.extend([i, j])
                cols.extend([j, i])
                vals.extend([w, w])
    return sp.csr_matrix((vals, (rows, cols)), shape=(n, n), dtype=np.float64)


def _make_sparse_dir_graph(n: int = 80, seed: int = 11) -> sp.csr_matrix:
    rng = np.random.default_rng(seed)
    # Directed 4-stage cyclic grammar: cluster c -> cluster (c + 1) % 4
    labels = np.arange(n) % 4
    rows, cols, vals = [], [], []
    for i in range(n - 3):
        for j in range(n - 3):
            if i == j:
                continue
            nxt = (labels[i] + 1) % 4
            if labels[j] == nxt and rng.random() < 0.50:
                rows.append(i)
                cols.append(j)
                vals.append(float(rng.uniform(1.0, 4.0)))
            elif labels[j] == labels[i] and rng.random() < 0.05:
                rows.append(i)
                cols.append(j)
                vals.append(float(rng.uniform(0.2, 0.6)))
    return sp.csr_matrix((vals, (rows, cols)), shape=(n, n), dtype=np.float64)


def test_sparse_sym_monotone_legal_and_exact_scale_invariance():
    M = _make_sparse_sym_graph(n=72, seed=7)
    Z1, b1 = solve_sparse_coherence_capital(M, dim=16, p=0.5, steps=30, seed=42, dtype=np.float64)
    Z_lo, b_lo = solve_sparse_coherence_capital(M * 1e-4, dim=16, p=0.5, steps=30, seed=42, dtype=np.float64)
    Z_hi, b_hi = solve_sparse_coherence_capital(M * 1e4, dim=16, p=0.5, steps=30, seed=42, dtype=np.float64)

    assert b1.monotone_legal and b_lo.monotone_legal and b_hi.monotone_legal
    assert b1.log_capital_history[-1] > b1.log_capital_history[0]
    assert np.allclose(np.linalg.norm(Z1, axis=1), 1.0, atol=1e-12)
    assert np.max(np.abs(Z1 - Z_lo)) < 1e-12
    assert np.max(np.abs(Z1 - Z_hi)) < 1e-12
    assert abs(b_lo.gamma_self / 1e-4 - b1.gamma_self) / b1.gamma_self < 1e-12
    assert abs(b_hi.gamma_self / 1e4 - b1.gamma_self) / b1.gamma_self < 1e-12
    assert b1.n_active == 69


def test_sparse_directed_jw_monotone_scale_invariance_and_causal_asymmetry():
    M_dir = _make_sparse_dir_graph(n=72, seed=11)
    Z1, b1 = solve_sparse_directed_coherence_capital(
        M_dir, dim=16, p=0.5, steps=30, inner_steps=2, seed=42, dtype=np.float64
    )
    Z_hi, b_hi = solve_sparse_directed_coherence_capital(
        M_dir * 1e4, dim=16, p=0.5, steps=30, inner_steps=2, seed=42, dtype=np.float64
    )
    Z_lo, b_lo = solve_sparse_directed_coherence_capital(
        M_dir * 1e-4, dim=16, p=0.5, steps=30, inner_steps=2, seed=42, dtype=np.float64
    )

    assert b1.monotone_legal and b_hi.monotone_legal and b_lo.monotone_legal
    assert b1.log_capital_history[-1] > b1.log_capital_history[0]
    assert np.allclose(np.linalg.norm(Z1, axis=1), 1.0, atol=1e-12)
    assert np.max(np.abs(Z1 - Z_hi)) < 1e-12
    assert np.max(np.abs(Z1 - Z_lo)) < 1e-12
    assert abs(b_hi.gamma_self / 1e4 - b1.gamma_self) / b1.gamma_self < 1e-12
    assert abs(b_lo.gamma_self / 1e-4 - b1.gamma_self) / b1.gamma_self < 1e-12

    # Verify genuine directed arrow of time: forward edges score strictly above reversed edges!
    coo = M_dir.tocoo()
    strong = coo.data >= 1.0
    u_idx, v_idx = coo.row[strong], coo.col[strong]
    s_fwd = np.sum(b1.U_out[u_idx] * b1.W_in[v_idx], axis=1)
    s_rev = np.sum(b1.U_out[v_idx] * b1.W_in[u_idx], axis=1)
    assert float(np.mean(s_fwd > s_rev)) > 0.90


def test_sparse_directed_online_insertion_zero_drift_and_isolation():
    M_full = _make_sparse_dir_graph(n=72, seed=19)
    M_tr = M_full[:60, :60].tocsr()
    M_out_q = M_full[60:, :60].tocsr()
    M_in_q = M_full[:60, 60:].T.tocsr()

    _, bath = solve_sparse_directed_coherence_capital(
        M_tr, dim=16, p=0.5, steps=25, seed=42, dtype=np.float64
    )
    U_snap = bath.U_out.copy()
    W_snap = bath.W_in.copy()

    Z_q_all, U_q_all, W_q_all = insert_online_sparse_directed_coherence_capital(
        M_out_q, M_in_q, bath, query_steps=20
    )
    # Zero anchor drift
    assert np.array_equal(bath.U_out, U_snap)
    assert np.array_equal(bath.W_in, W_snap)

    # Zero inter-query drift across EVERY query row (batch vs single-row insertion bit-identical)
    for row_idx in range(M_out_q.shape[0]):
        Z_q_one, U_q_one, W_q_one = insert_online_sparse_directed_coherence_capital(
            M_out_q[row_idx : row_idx + 1], M_in_q[row_idx : row_idx + 1], bath, query_steps=20
        )
        assert np.max(np.abs(Z_q_one[0] - Z_q_all[row_idx])) == 0.0
        assert np.max(np.abs(U_q_one[0] - U_q_all[row_idx])) == 0.0
        assert np.max(np.abs(W_q_one[0] - W_q_all[row_idx])) == 0.0

    # Isolated zero-pull query returns clean zero vector (no NaN)
    zero_row = sp.csr_matrix((1, 60), dtype=np.float64)
    Z_iso, U_iso, W_iso = insert_online_sparse_directed_coherence_capital(zero_row, zero_row, bath)
    assert np.all(Z_iso == 0.0) and np.all(U_iso == 0.0) and np.all(W_iso == 0.0)


def test_sentence_embedding_tier1_vs_tier2_order_sensitivity_and_zero_drift():
    M_dir = _make_sparse_dir_graph(n=72, seed=23)
    Z, bath = solve_sparse_directed_coherence_capital(
        M_dir, dim=16, p=0.5, steps=25, seed=42, dtype=np.float64
    )
    Z_snap = Z.copy()
    counts = np.linspace(10.0, 500.0, 72)
    sif_w = build_sif_weights(counts, a=1e-2)
    C_full = (Z.T @ Z).astype(np.float64)

    sent_fwd = [0, 5, 10, 15, 20, 25]
    sent_rev = list(reversed(sent_fwd))

    # Tier 1 is strictly order-invariant and unit norm
    e_sif_1 = embed_sentence_coherence_capital(sent_fwd, Z, tok_weights=sif_w, mode="sif_consensus")
    e_sif_2 = embed_sentence_coherence_capital(sent_rev, Z, tok_weights=sif_w, mode="sif_consensus")
    assert math.isclose(float(np.linalg.norm(e_sif_1)), 1.0, abs_tol=1e-12)
    assert float(np.dot(e_sif_1, e_sif_2)) > 1.0 - 1e-12

    e_bath_1 = embed_sentence_coherence_capital(
        sent_fwd, Z, tok_weights=sif_w, mode="frozen_bath",
        bath_cov=C_full, bath_rep_scale=0.5 / len(Z), query_steps=15,
    )
    e_bath_2 = embed_sentence_coherence_capital(
        sent_rev, Z, tok_weights=sif_w, mode="frozen_bath",
        bath_cov=C_full, bath_rep_scale=0.5 / len(Z), query_steps=15,
    )
    assert math.isclose(float(np.linalg.norm(e_bath_1)), 1.0, abs_tol=1e-12)
    assert float(np.dot(e_bath_1, e_bath_2)) > 1.0 - 1e-12

    # Tier 2 strictly breaks bag-of-words symmetry while staying unit-norm!
    e_uv_1 = embed_sentence_coherence_capital(
        sent_fwd, Z, tok_weights=sif_w, mode="ordered_uv_phase",
        bath_cov=C_full, bath_rep_scale=0.5 / len(Z),
    )
    e_uv_2 = embed_sentence_coherence_capital(
        sent_rev, Z, tok_weights=sif_w, mode="ordered_uv_phase",
        bath_cov=C_full, bath_rep_scale=0.5 / len(Z),
    )
    assert math.isclose(float(np.linalg.norm(e_uv_1)), 1.0, abs_tol=1e-12)
    assert float(np.dot(e_uv_1, e_uv_2)) < 0.99

    e_cau_1 = embed_sentence_coherence_capital(
        sent_fwd, Z, tok_weights=sif_w, mode="ordered_causal",
        bath_cov=C_full, bath_rep_scale=0.5 / len(Z),
        U_out=bath.U_out, W_in=bath.W_in,
    )
    e_cau_2 = embed_sentence_coherence_capital(
        sent_rev, Z, tok_weights=sif_w, mode="ordered_causal",
        bath_cov=C_full, bath_rep_scale=0.5 / len(Z),
        U_out=bath.U_out, W_in=bath.W_in,
    )
    assert math.isclose(float(np.linalg.norm(e_cau_1)), 1.0, abs_tol=1e-12)
    assert float(np.dot(e_cau_1, e_cau_2)) < 0.99

    # Zero vocabulary drift
    assert np.array_equal(Z, Z_snap)


def test_sparse_gradients_independent_logC_float32_and_edge_guards():
    # 1. Numerical finite-difference gradient check for symmetric & Jordan-Wielandt log C_p
    M_sym = _make_sparse_sym_graph(n=24, seed=31)
    M_dir = _make_sparse_dir_graph(n=24, seed=37)
    rng = np.random.default_rng(101)
    p = 0.75
    eps = 1e-6

    # Symmetric log C_p(Z)
    Z = row_l2_normalize(rng.standard_normal((24, 6)))
    I0 = float(np.sum(Z * (M_sym @ Z)))
    if I0 <= 0.0:
        Z = row_l2_normalize(M_sym @ Z + 1e-3 * Z)
        I0 = float(np.sum(Z * (M_sym @ Z)))
    C0 = Z.T @ Z
    f2_0 = float(np.sum(C0 * C0))
    # d/dZ log C_p = (2 / I0) * (M Z - (2 p I0 / f2_0) Z C)
    g_analytic = (2.0 / I0) * ((M_sym @ Z) - (2.0 * p * I0 / f2_0) * (Z @ C0))

    def _logC_sym(X: np.ndarray) -> float:
        Ix = float(np.sum(X * (M_sym @ X)))
        Cx = X.T @ X
        return math.log(Ix) + p * math.log((24.0 * 24.0) / float(np.sum(Cx * Cx)))

    for i in (0, 3, 7):
        for j in (0, 2, 5):
            Zp, Zm = Z.copy(), Z.copy()
            Zp[i, j] += eps
            Zm[i, j] -= eps
            g_fd = (_logC_sym(Zp) - _logC_sym(Zm)) / (2.0 * eps)
            assert abs(g_fd - g_analytic[i, j]) < 1e-7

    # Directed Jordan-Wielandt log C_p(U, W)
    U = row_l2_normalize(rng.standard_normal((24, 4)))
    W = row_l2_normalize(rng.standard_normal((24, 4)))
    I_jw = 2.0 * float(np.sum(U * (M_dir @ W)))
    if I_jw <= 0.0:
        U = row_l2_normalize(M_dir @ W + 1e-3 * U)
        I_jw = 2.0 * float(np.sum(U * (M_dir @ W)))
    C_jw = U.T @ U + W.T @ W
    f2_jw = float(np.sum(C_jw * C_jw))
    gU_an = (2.0 / I_jw) * ((M_dir @ W) - (2.0 * p * I_jw / f2_jw) * (U @ C_jw))
    gW_an = (2.0 / I_jw) * ((M_dir.T @ U) - (2.0 * p * I_jw / f2_jw) * (W @ C_jw))

    def _logC_jw(Ua: np.ndarray, Wa: np.ndarray) -> float:
        Ix = 2.0 * float(np.sum(Ua * (M_dir @ Wa)))
        Cx = Ua.T @ Ua + Wa.T @ Wa
        return math.log(Ix) + p * math.log((48.0 * 48.0) / float(np.sum(Cx * Cx)))

    for i in (0, 5):
        for j in (0, 3):
            Up, Um = U.copy(), U.copy()
            Up[i, j] += eps
            Um[i, j] -= eps
            assert abs((_logC_jw(Up, W) - _logC_jw(Um, W)) / (2.0 * eps) - gU_an[i, j]) < 1e-7
            Wp, Wm = W.copy(), W.copy()
            Wp[i, j] += eps
            Wm[i, j] -= eps
            assert abs((_logC_jw(U, Wp) - _logC_jw(U, Wm)) / (2.0 * eps) - gW_an[i, j]) < 1e-7

    # 2. Production float32 path + independent float64 logC & gamma_self verification
    Z32, b32 = solve_sparse_directed_coherence_capital(
        M_dir.astype(np.float32), dim=16, p=0.5, steps=20, inner_steps=2, seed=42, dtype=np.float32
    )
    Z32_2x, b32_2x = solve_sparse_directed_coherence_capital(
        (M_dir * 8.0).astype(np.float32), dim=16, p=0.5, steps=20, inner_steps=2, seed=42, dtype=np.float32
    )
    assert Z32.dtype == np.float32 and b32.monotone_legal
    assert np.max(np.abs(Z32 - Z32_2x)) == 0.0  # bit-exact for power-of-two scale in float32
    U64 = b32.U_out.astype(np.float64)
    W64 = b32.W_in.astype(np.float64)
    I_ind = 2.0 * float(np.sum(U64 * (M_dir.astype(np.float64) @ W64)))
    C_ind = U64.T @ U64 + W64.T @ W64
    f2_ind = float(np.sum(C_ind * C_ind))
    logC_ind = math.log(I_ind) + 0.5 * math.log((float(b32.n_eff) ** 2) / f2_ind)
    gamma_ind = (2.0 * 0.5 * float(b32.n_eff) * I_ind) / f2_ind
    assert abs(logC_ind - b32.log_capital) < 1e-4
    assert abs(gamma_ind - b32.gamma_self) / b32.gamma_self < 1e-4

    # 3. Single-fiber tokens (source-only node 0, sink-only node 1) + non-mutation of caller CSR
    M_sf = sp.csr_matrix(
        ([1.0, 2.0, 0.0, 1.5], ([0, 2, 2, 3], [2, 1, 3, 2])), shape=(4, 4), dtype=np.float64
    )
    nnz_before = M_sf.nnz
    Z_sf, b_sf = solve_sparse_directed_coherence_capital(M_sf, dim=8, p=0.5, steps=10, seed=5, dtype=np.float64)
    assert M_sf.nnz == nnz_before  # caller CSR was NOT mutated by eliminate_zeros()
    assert b_sf.has_out[0] and not b_sf.has_in[0]
    assert b_sf.has_in[1] and not b_sf.has_out[1]
    assert np.all(b_sf.W_in[0] == 0.0) and np.all(b_sf.U_out[1] == 0.0)
    assert np.allclose(np.linalg.norm(Z_sf, axis=1), 1.0, atol=1e-12)

    # 4. Working tol early-exit in symmetric solver
    _, b_early = solve_sparse_coherence_capital(
        M_sym, dim=8, p=0.5, steps=100, tol=1e9, seed=7, dtype=np.float64
    )
    assert len(b_early.log_capital_history) <= 8

    # 5. Edge-case validation guards
    with pytest.raises(ValueError):
        solve_sparse_directed_coherence_capital(M_dir, dim=15)  # odd dim
    _, b_dn = solve_sparse_directed_coherence_capital(
        M_dir, dim=8, p=0.5, steps=5, degree_norm=True, seed=7, dtype=np.float64
    )
    with pytest.raises(ValueError):
        insert_online_sparse_directed_coherence_capital(M_dir[:1], M_dir[:1], b_dn)
    with pytest.raises(ValueError):
        embed_sentence_coherence_capital([0, 1], Z32, mode="frozen_bath", bath_cov=None)
