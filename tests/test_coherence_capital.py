"""Fast CPU invariant tests for zero_nn.coherence_capital."""

from __future__ import annotations

import math

import numpy as np
import pytest

from zero_nn.coherence_capital import (
    CoherenceCapitalBath,
    CoherenceCapitalBurgBath,
    coherence_capital_log_gradient,
    coherence_capital_value,
    insert_online_coherence_capital,
    insert_online_coherence_capital_burg,
    solve_coherence_capital_burg,
    solve_coherence_capital_lohe,
)
from zero_nn.nematic_lohe import build_sym_knn_coupling, row_l2_normalize


def _synthetic_cluster_kernel(n_tr: int = 60, n_te: int = 16, k_cls: int = 4, seed: int = 7) -> np.ndarray:
    rng = np.random.default_rng(seed)
    centers = row_l2_normalize(rng.standard_normal((k_cls, 12)))
    labels = np.arange(n_tr + n_te) % k_cls
    X = row_l2_normalize(centers[labels] + 0.35 * rng.standard_normal((n_tr + n_te, 12)))
    D2 = np.sum((X[:, None, :] - X[:n_tr][None, :, :]) ** 2, axis=2)
    return np.exp(-D2 / 0.5)


def test_monotone_capital_legal_ascent_and_bath_consistency():
    K_at = _synthetic_cluster_kernel(n_tr=60, n_te=16, seed=7)
    Kt_tt, _ = build_sym_knn_coupling(K_at, n_train=60, knn_k=12)

    for p in (0.5, 1.0):
        Z, bath = solve_coherence_capital_lohe(Kt_tt, dim=24, p=p, steps=200, seed=42, tol=1e-6)
        assert isinstance(bath, CoherenceCapitalBath)
        assert bath.monotone_legal is True
        hist = bath.capital_history
        assert len(hist) >= 2
        for k in range(len(hist) - 1):
            assert hist[k + 1] >= hist[k], f"CapitalLegal violated at step {k}: {hist[k]} -> {hist[k + 1]}"
        assert hist[-1] > hist[0]
        assert bath.n_accepted_steps == len(hist) - 1
        assert np.max(np.abs(np.linalg.norm(Z, axis=1) - 1.0)) < 1e-13
        assert np.max(np.abs(bath.C_cov - (Z.T @ Z))) < 1e-13

        C_chk, I_chk, pr_chk, g_chk = coherence_capital_value(Kt_tt, Z, p=p)
        assert abs(C_chk - bath.capital_value) < 1e-12
        assert abs(I_chk - bath.I_phi) < 1e-12
        assert abs(pr_chk - bath.pr) < 1e-12
        assert abs(g_chk - bath.gamma_self) < 1e-12

        # Independent external monotonicity check across increasing step budgets
        ext_caps = []
        for s_budget in (0, 1, 5, 20, 80):
            Z_k, _ = solve_coherence_capital_lohe(Kt_tt, dim=24, p=p, steps=s_budget, seed=42, tol=1e-12)
            c_ext, _, _, _ = coherence_capital_value(Kt_tt, Z_k, p=p)
            ext_caps.append(c_ext)
        for j in range(len(ext_caps) - 1):
            assert ext_caps[j + 1] >= ext_caps[j] - 1e-12
        assert ext_caps[-1] > ext_caps[0]


def test_exact_scale_invariance_across_eight_orders_of_magnitude():
    K_at = _synthetic_cluster_kernel(n_tr=50, n_te=12, seed=11)
    Kt_tt, Kt_at = build_sym_knn_coupling(K_at, n_train=50, knn_k=10)
    K_te = Kt_at[50:]

    for p in (0.5, 1.0):
        Z_ref, bath_ref = solve_coherence_capital_lohe(Kt_tt, dim=20, p=p, steps=150, seed=42, tol=1e-7)
        Q_ref = insert_online_coherence_capital(K_te, bath_ref, query_steps=40, tol=1e-7)

        for scale in (1e-4, 1.0, 1e4):
            Z_s, bath_s = solve_coherence_capital_lohe(
                scale * Kt_tt, dim=20, p=p, steps=150, seed=42, tol=1e-7
            )
            Q_s = insert_online_coherence_capital(scale * K_te, bath_s, query_steps=40, tol=1e-7)

            assert bath_s.monotone_legal is True
            assert float(np.max(np.abs(Z_s - Z_ref))) < 1e-11
            assert abs(bath_s.gamma_self / scale - bath_ref.gamma_self) < 1e-11
            assert abs(bath_s.pr - bath_ref.pr) < 1e-11
            assert abs(bath_s.capital_value / scale - bath_ref.capital_value) < 1e-10
            assert float(np.max(np.abs(Q_s - Q_ref))) < 1e-11


def test_sitewise_numerical_finite_difference_gradient():
    rng = np.random.default_rng(123)
    N, D = 10, 6
    A = rng.standard_normal((N, N))
    K = 0.5 * (A + A.T) + 2.0 * np.eye(N)
    Z = row_l2_normalize(rng.standard_normal((N, D)))
    eps = 1e-6

    for p in (0.5, 1.0, 1.5):
        C0, I0, _, gamma0 = coherence_capital_value(K, Z, p=p)
        C_cov = Z.T @ Z
        grad_formula = (2.0 / I0) * ((K @ Z) - (gamma0 / float(N)) * (Z @ C_cov))
        grad_api = coherence_capital_log_gradient(K, Z, p=p)
        assert float(np.max(np.abs(grad_formula - grad_api))) < 1e-14

        # Full ambient sitewise Euclidean finite-difference check
        grad_fd = np.zeros_like(Z)
        for i in range(N):
            for d in range(D):
                Zp = Z.copy()
                Zm = Z.copy()
                Zp[i, d] += eps
                Zm[i, d] -= eps
                Cp, _, _, _ = coherence_capital_value(K, Zp, p=p)
                Cm, _, _, _ = coherence_capital_value(K, Zm, p=p)
                grad_fd[i, d] = (math.log(Cp) - math.log(Cm)) / (2.0 * eps)

        max_err = float(np.max(np.abs(grad_formula - grad_fd)))
        assert max_err < 1e-8, f"Euclidean FD gradient mismatch at p={p}: {max_err}"

        # Spherical geodesic tangent directional derivative check
        V_raw = rng.standard_normal((N, D))
        V_tan = V_raw - np.sum(V_raw * Z, axis=1, keepdims=True) * Z
        Cp_s, _, _, _ = coherence_capital_value(K, row_l2_normalize(Z + eps * V_tan), p=p)
        Cm_s, _, _, _ = coherence_capital_value(K, row_l2_normalize(Z - eps * V_tan), p=p)
        d_fd = (math.log(Cp_s) - math.log(Cm_s)) / (2.0 * eps)
        grad_tan = grad_formula - np.sum(grad_formula * Z, axis=1, keepdims=True) * Z
        d_exact = float(np.sum(grad_tan * V_tan))
        assert abs(d_exact - d_fd) < 1e-8, f"Spherical tangent FD mismatch at p={p}: {abs(d_exact - d_fd)}"


def test_online_insertion_zero_anchor_drift_zero_inter_query_drift_and_isolated_rows():
    K_at = _synthetic_cluster_kernel(n_tr=60, n_te=16, seed=19)
    Kt_tt, Kt_at = build_sym_knn_coupling(K_at, n_train=60, knn_k=12)

    for center_K in (False, True):
        Z_anc, bath = solve_coherence_capital_lohe(
            Kt_tt, dim=20, p=1.0, steps=150, seed=42, center_K=center_K
        )
        anc_before = bath.Z_anchors.copy()
        cov_before = bath.C_cov.copy()

        K_q = Kt_at[60:].copy()
        K_q_pert = K_q.copy()
        K_q_pert[0] = np.roll(K_q_pert[0], 5) * 0.5

        Z_q_ref = insert_online_coherence_capital(K_q, bath, query_steps=40)
        Z_q_pert = insert_online_coherence_capital(K_q_pert, bath, query_steps=40)

        # Bit-for-bit 0.0 anchor drift and bit-for-bit 0.0 inter-query drift
        assert float(np.max(np.abs(bath.Z_anchors - anc_before))) == 0.0
        assert float(np.max(np.abs(bath.C_cov - cov_before))) == 0.0
        assert float(np.max(np.abs(Z_q_ref[1:] - Z_q_pert[1:]))) == 0.0
        assert float(np.max(np.abs(Z_q_ref[0] - Z_q_pert[0]))) > 1e-3

        # 1D single-row query matches 2D batch query
        z_single = insert_online_coherence_capital(K_q[3], bath, query_steps=40)
        assert z_single.shape == (20,)
        assert float(np.max(np.abs(z_single - Z_q_ref[3]))) < 1e-13

        # Local energy descent certificate (Growth.lean spawn-is-descent)
        if not center_K:
            pull = K_q @ bath.Z_anchors
            Z0 = row_l2_normalize(pull)
            coef = bath.gamma_self / float(len(bath.Z_anchors))
            E0 = -np.sum(pull * Z0, axis=1) + 0.5 * coef * np.sum(Z0 * (Z0 @ bath.C_cov), axis=1)
            E1 = -np.sum(pull * Z_q_ref, axis=1) + 0.5 * coef * np.sum(
                Z_q_ref * (Z_q_ref @ bath.C_cov), axis=1
            )
            assert np.all(E1 <= E0 + 1e-14)

    # Isolated zero-row safety (both center_K=False and center_K=True)
    for center_K in (False, True):
        _, bath = solve_coherence_capital_lohe(Kt_tt, dim=20, p=1.0, steps=120, seed=42, center_K=center_K)
        K_iso = np.vstack([Kt_at[60:62], np.zeros((2, 60)), Kt_at[62:64]])
        Z_iso = insert_online_coherence_capital(K_iso, bath, query_steps=40)
        assert np.all(np.isfinite(Z_iso))
        assert np.all(Z_iso[2:4] == 0.0)
        assert np.allclose(np.linalg.norm(Z_iso[[0, 1, 4, 5]], axis=1), 1.0, atol=1e-13)


def test_fiedler_collapse_escape_on_K2_and_C4():
    # K_2 = [[0, 1], [1, 0]], eigenvalues [1, -1], Fiedler gap mu_F = 2.
    # For <z_0, z_1> = c in (0, 1], C_p(c) = 2 c * (2 / (1 + c^2))^p.
    # At p = 1.0, K_2 sits right on the exact Fiedler threshold gamma_self = mu_F = 2.0;
    # for p > 1 (e.g. p = 1.5), c* = 1 / sqrt(2p - 1) = 1 / sqrt(2) and PR* = 4/3 > 1!
    K2 = np.array([[0.0, 1.0], [1.0, 0.0]])
    Z0_k2 = row_l2_normalize(np.array([[1.0, 0.05, 0.0], [1.0, -0.05, 0.0]]))
    _, bath_k2_crit = solve_coherence_capital_lohe(K2, dim=3, p=1.0, steps=200, Z_init=Z0_k2, tol=1e-9)
    assert bath_k2_crit.monotone_legal is True
    assert abs(bath_k2_crit.gamma_self - 2.0) < 1e-4

    C0_k2_15, _, pr0_k2_15, _ = coherence_capital_value(K2, Z0_k2, p=1.5)
    _, bath_k2_15 = solve_coherence_capital_lohe(K2, dim=3, p=1.5, steps=300, Z_init=Z0_k2, tol=1e-9)
    assert bath_k2_15.monotone_legal is True
    assert bath_k2_15.capital_value > C0_k2_15 + 0.1
    assert abs(bath_k2_15.pr - (4.0 / 3.0)) < 1e-3
    assert bath_k2_15.pr > pr0_k2_15 + 0.3

    # Alternating C_4(2, 1) with eigenvalues [3, 1, -1, -3] (2 positive modes):
    # Starting near rank-1 collapse (PR ~ 1.002), literal p = 1.0 spontaneously escapes!
    C4 = np.array(
        [
            [0.0, 2.0, 0.0, 1.0],
            [2.0, 0.0, 1.0, 0.0],
            [0.0, 1.0, 0.0, 2.0],
            [1.0, 0.0, 2.0, 0.0],
        ]
    )
    Z0_c4 = row_l2_normalize(
        np.array(
            [
                [1.0, 0.05, 0.02, 0.0],
                [1.0, 0.04, -0.02, 0.0],
                [1.0, -0.04, -0.02, 0.0],
                [1.0, -0.05, 0.02, 0.0],
            ]
        )
    )
    C0_c4, _, pr0_c4, _ = coherence_capital_value(C4, Z0_c4, p=1.0)
    assert pr0_c4 < 1.02
    _, bath_c4 = solve_coherence_capital_lohe(C4, dim=4, p=1.0, steps=300, Z_init=Z0_c4, tol=1e-9)
    assert bath_c4.monotone_legal is True
    assert bath_c4.capital_value > C0_c4 + 1.0
    assert bath_c4.pr > 1.8, f"Expected spontaneous escape from rank-1 collapse on C_4, got PR={bath_c4.pr}"
    assert bath_c4.pr > pr0_c4 + 0.75

    # Shifted PSD K_2 + 2 I (eigenvalues [3, 1]): literal p = 1.0 escapes rank-1 collapse to PR* = 2 / (1 + (sqrt(5)-2)^2)!
    K2_psd = K2 + 2.0 * np.eye(2)
    C0_k2p, _, pr0_k2p, _ = coherence_capital_value(K2_psd, Z0_k2, p=1.0)
    _, bath_k2p = solve_coherence_capital_lohe(K2_psd, dim=3, p=1.0, steps=300, Z_init=Z0_k2, tol=1e-9)
    c_star = math.sqrt(5.0) - 2.0
    pr_star = 2.0 / (1.0 + c_star * c_star)
    assert bath_k2p.monotone_legal is True
    assert bath_k2p.capital_value > C0_k2p + 0.5
    assert abs(bath_k2p.pr - pr_star) < 1e-3
    assert bath_k2p.pr > pr0_k2p + 0.8


def test_burg_coherence_capital_monotone_ascent_positive_spectrum_and_zero_drift():
    K_at = _synthetic_cluster_kernel(n_tr=50, n_te=12, seed=29)
    Kt_tt, Kt_at = build_sym_knn_coupling(K_at, n_train=50, knn_k=10)

    Z_b, bath_b = solve_coherence_capital_burg(Kt_tt, dim=20, beta=1.0, alpha=1.0, steps=150, seed=42)
    assert isinstance(bath_b, CoherenceCapitalBurgBath)
    assert bath_b.monotone_legal is True
    hist = bath_b.log_capital_history
    assert len(hist) >= 2
    for k in range(len(hist) - 1):
        assert hist[k + 1] >= hist[k]
    assert hist[-1] > hist[0]

    # Strictly positive spectrum of Z^T Z + eps I and exact inverse consistency
    M = bath_b.C_cov + bath_b.eps * np.eye(20)
    eigs = np.linalg.eigvalsh(M)
    assert float(np.min(eigs)) >= bath_b.eps - 1e-12
    assert float(np.max(np.abs(M @ bath_b.M_inv - np.eye(20)))) < 1e-11
    assert bath_b.pr > 2.5

    # Higher log-det weight alpha strictly increases PR while preserving monotone legality
    _, bath_b_hi = solve_coherence_capital_burg(Kt_tt, dim=20, beta=1.0, alpha=5.0, steps=150, seed=42)
    assert bath_b_hi.monotone_legal is True
    assert bath_b_hi.pr > bath_b.pr + 3.0

    # Zero anchor drift and zero inter-query drift on Burg online insertion
    anc_before = bath_b.Z_anchors.copy()
    K_q = Kt_at[50:].copy()
    K_q_pert = K_q.copy()
    K_q_pert[0] = np.roll(K_q_pert[0], 3) * 0.5
    Q_ref = insert_online_coherence_capital_burg(K_q, bath_b, query_steps=40)
    Q_pert = insert_online_coherence_capital_burg(K_q_pert, bath_b, query_steps=40)
    assert float(np.max(np.abs(bath_b.Z_anchors - anc_before))) == 0.0
    assert float(np.max(np.abs(Q_ref[1:] - Q_pert[1:]))) == 0.0
    assert float(np.max(np.abs(Q_ref[0] - Q_pert[0]))) > 1e-3


def test_guards_and_negative_init_warm_in():
    # I_phi <= 0 raises in coherence_capital_value
    K_neg = -np.eye(6)
    Z = row_l2_normalize(np.random.default_rng(1).standard_normal((6, 4)))
    with pytest.raises(ValueError, match="I_phi > 0"):
        coherence_capital_value(K_neg, Z, p=1.0)

    # Negative-definite K raises in solve_coherence_capital_lohe
    with pytest.raises(ValueError, match="positive phase-alignment"):
        solve_coherence_capital_lohe(K_neg, dim=4, p=1.0, steps=50, seed=1)

    # Zero-diagonal K initialized in I_phi < 0 half-space cleanly warms into positive basin
    K2 = np.array([[0.0, 1.0], [1.0, 0.0]])
    Z_anti = np.array([[1.0, 0.0, 0.0], [-0.95, 0.3122498999, 0.0]])
    Z_anti = row_l2_normalize(Z_anti)
    assert float(np.sum(Z_anti * (K2 @ Z_anti))) < 0.0
    Z_sol, bath_sol = solve_coherence_capital_lohe(K2, dim=3, p=0.5, steps=100, Z_init=Z_anti)
    assert bath_sol.n_warmup_steps >= 1
    assert bath_sol.I_phi > 0.0
    assert bath_sol.monotone_legal is True

    # Indefinite diagonal K = diag(1, -10) has lambda_max > 0 but I_phi == -9 < 0 for every unit-norm Z
    K_no_basin = np.diag([1.0, -10.0])
    with pytest.raises(ValueError, match="positive phase-alignment"):
        solve_coherence_capital_lohe(K_no_basin, dim=3, p=1.0, steps=50, seed=42)

    # Extreme scales (1e-170, 1e160) handled without Frobenius underflow/overflow
    K_pos = np.array([[2.0, 0.6, 0.1], [0.6, 2.0, 0.4], [0.1, 0.4, 2.0]])
    Z_base, bath_base = solve_coherence_capital_lohe(K_pos, dim=3, p=1.0, steps=80, seed=42)
    for extreme_scale in (1e-170, 1e160):
        Z_ex, bath_ex = solve_coherence_capital_lohe(extreme_scale * K_pos, dim=3, p=1.0, steps=80, seed=42)
        assert bath_ex.monotone_legal is True
        assert float(np.max(np.abs(Z_ex - Z_base))) < 1e-11

    # Overflowing exponent p raises clean ValueError (not raw OverflowError)
    with pytest.raises(ValueError, match="overflows float64"):
        coherence_capital_value(K_pos, Z_base, p=1000.0)

    # Invalid tol in online insertion helpers raises ValueError
    K_q = np.array([[0.5, 0.2, 0.1]])
    for bad_tol in (-1e-3, float("nan"), float("inf")):
        with pytest.raises(ValueError, match="tol"):
            insert_online_coherence_capital(K_q, bath_base, query_steps=10, tol=bad_tol)
    _, bath_burg = solve_coherence_capital_burg(K_pos, dim=3, beta=1.0, alpha=1.0, steps=20, seed=42)
    for bad_tol in (-1e-3, float("nan"), float("inf")):
        with pytest.raises(ValueError, match="tol"):
            insert_online_coherence_capital_burg(K_q, bath_burg, query_steps=10, tol=bad_tol)


def test_p_half_spectrahedron_cauchy_schwarz_bound_and_maximizer():
    rng = np.random.default_rng(2026)
    N = 12
    A = rng.standard_normal((N, N))
    K = 0.5 * (A + A.T)
    evals, evecs = np.linalg.eigh(K)
    pos = np.maximum(evals, 0.0)
    assert np.sum(pos > 0.0) >= 3 and np.sum(evals < 0.0) >= 3
    K_plus = (evecs * pos[None, :]) @ evecs.T
    tr_kplus = float(np.sum(pos))
    frob_kplus = float(np.linalg.norm(K_plus, ord="fro"))

    # Exact relaxation maximizer G* = (N / Tr(K_+)) K_+
    G_star = (float(N) / tr_kplus) * K_plus
    assert abs(float(np.trace(G_star)) - float(N)) < 1e-12
    I_star = float(np.sum(K * G_star))
    frob_sq_star = float(np.sum(G_star * G_star))
    C_half_star = I_star * math.sqrt((float(N) ** 2) / frob_sq_star)
    gamma_star = (2.0 * 0.5 * float(N) * I_star) / frob_sq_star

    assert abs(C_half_star - float(N) * frob_kplus) < 1e-12
    assert abs(gamma_star - tr_kplus) < 1e-12

    # 2,000 random feasible PSD trace-N matrices all stay <= N * ||K_+||_F
    for _ in range(2000):
        B = rng.standard_normal((N, N))
        G = B @ B.T
        G *= float(N) / float(np.trace(G))
        I_g = float(np.sum(K * G))
        if I_g > 0.0:
            C_half_g = I_g * math.sqrt((float(N) ** 2) / float(np.sum(G * G)))
            assert C_half_g <= float(N) * frob_kplus + 1e-11


def test_virial_identity_across_exponents():
    rng = np.random.default_rng(314)
    N, D = 16, 8
    A = rng.standard_normal((N, N))
    K = 0.5 * (A + A.T) + 2.0 * np.eye(N)
    Z = row_l2_normalize(rng.standard_normal((N, D)))
    KZ = K @ Z
    C_cov = Z.T @ Z
    ZC = Z @ C_cov

    for p in (0.25, 0.5, 1.0, 1.5, 2.0):
        _, I_phi, _, gamma_auto = coherence_capital_value(K, Z, p=p)
        E_loc = -np.sum(Z * KZ, axis=1) + 0.5 * (gamma_auto / float(N)) * np.sum(Z * ZC, axis=1)
        virial_sum = float(np.sum(E_loc))
        assert abs(virial_sum - (p - 1.0) * I_phi) < 1e-11
        if p == 1.0:
            assert abs(virial_sum) < 1e-12


def test_spectrahedron_tau_star_kkt_equation():
    rng = np.random.default_rng(2718)
    N = 12
    A = rng.standard_normal((N, N))
    K = 0.5 * (A + A.T)
    lam = np.linalg.eigvalsh(K)[::-1]
    assert lam[0] > 0.0 and lam[-1] < 0.0

    def _rhs(tau: float) -> float:
        pos = np.maximum(lam - tau, 0.0)
        return tau * float(np.sum(pos)) / float(np.sum(pos * pos))

    for p in (0.25, 0.5, 0.75, 1.0, 1.5):
        target = 1.0 / (2.0 * p) - 1.0
        if p == 0.5:
            tau_star = 0.0
        else:
            # _rhs(tau) is strictly increasing on (-inf, lam[0]) with _rhs(0) = 0
            lo, hi = (0.0, float(lam[0]) - 1e-9) if target > 0.0 else (-1e4, 0.0)
            for _ in range(120):
                mid = 0.5 * (lo + hi)
                if _rhs(mid) < target:
                    lo = mid
                else:
                    hi = mid
            tau_star = 0.5 * (lo + hi)

        if p < 0.5:
            assert tau_star > 0.0
        elif p == 0.5:
            assert tau_star == 0.0
        else:
            assert tau_star < 0.0

        # Verify exact KKT residual for G* = (N / sum(lam - tau*)_+) (K - tau* I)_+
        w = np.maximum(lam - tau_star, 0.0)
        g_eigs = (float(N) / float(np.sum(w))) * w
        I_phi = float(np.sum(lam * g_eigs))
        frob_sq = float(np.sum(g_eigs * g_eigs))
        gamma_star = (2.0 * p * float(N) * I_phi) / frob_sq
        active = w > 0.0
        kkt_active_res = np.max(np.abs(lam[active] - (gamma_star / float(N)) * g_eigs[active] - tau_star))
        assert float(kkt_active_res) < 1e-11
        if np.any(~active):
            assert float(np.max(lam[~active] - tau_star)) <= 1e-12


def test_burg_log_capital_numerical_finite_difference_gradient():
    rng = np.random.default_rng(777)
    N, D = 10, 6
    A = rng.standard_normal((N, N))
    K = 0.5 * (A + A.T)
    Z = row_l2_normalize(rng.standard_normal((N, D)))
    beta, alpha, eps_ridge = 1.3, 0.8, 0.35
    fd_eps = 1e-6

    def _log_c_burg(Z_mat: np.ndarray) -> float:
        I_val = float(np.sum(Z_mat * (K @ Z_mat)))
        _, ld = np.linalg.slogdet(Z_mat.T @ Z_mat + eps_ridge * np.eye(D))
        return beta * I_val + alpha * float(ld)

    M_inv = np.linalg.inv(Z.T @ Z + eps_ridge * np.eye(D))
    grad_exact = 2.0 * beta * (K @ Z) + 2.0 * alpha * (Z @ M_inv)

    grad_fd = np.zeros_like(Z)
    for i in range(N):
        for d in range(D):
            Zp = Z.copy()
            Zm = Z.copy()
            Zp[i, d] += fd_eps
            Zm[i, d] -= fd_eps
            grad_fd[i, d] = (_log_c_burg(Zp) - _log_c_burg(Zm)) / (2.0 * fd_eps)

    assert float(np.max(np.abs(grad_exact - grad_fd))) < 1e-8

    # Spherical geodesic directional derivative check
    V_raw = rng.standard_normal((N, D))
    V_tan = V_raw - np.sum(V_raw * Z, axis=1, keepdims=True) * Z
    d_fd = (_log_c_burg(row_l2_normalize(Z + fd_eps * V_tan)) - _log_c_burg(row_l2_normalize(Z - fd_eps * V_tan))) / (
        2.0 * fd_eps
    )
    grad_tan = grad_exact - np.sum(grad_exact * Z, axis=1, keepdims=True) * Z
    assert abs(float(np.sum(grad_tan * V_tan)) - d_fd) < 1e-8
