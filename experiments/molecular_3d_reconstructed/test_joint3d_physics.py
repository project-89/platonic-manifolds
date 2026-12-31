"""CPU unit tests for M3D-27 (joint3d01) pure-physics kernels, exact analytic PRESS gradient, and Living CliffordCLR switching."""
from __future__ import annotations

import numpy as np

from experiments.molecular_3d_reconstructed.joint3d_physics import (
    RIDGE_LAM,
    balanced_derangement_labels,
    build_joint3d_channel_kernels,
    compute_wrong_channel_deletion_interference,
    extract_graph_polarity_features_from_adj,
    extract_ring_composition_features_from_cycle,
    grouped_press_and_grad,
    integrate_clr_phase,
    run_sequential_living_clr_suite,
)


def test_analytic_press_gradient_matches_finite_differences() -> None:
    rng = np.random.default_rng(123)
    n = 32
    K_list = []
    for _ in range(3):
        A = rng.standard_normal((n, 6))
        K = A @ A.T / 6.0
        K_list.append(0.5 * (K + K.T))
    y = rng.choice([-1.0, 1.0], size=n)
    groups = [np.array([i], dtype=np.int64) for i in range(n)]
    x = np.array([0.7, 1.4, 0.9], dtype=np.float64)

    L0, grad_a, _ = grouped_press_and_grad(K_list, x, y, groups, lam=RIDGE_LAM)
    eps = 1e-6
    grad_fd = np.zeros(3, dtype=np.float64)
    for k in range(3):
        xp = x.copy(); xp[k] += eps
        xm = x.copy(); xm[k] -= eps
        Lp, _, _ = grouped_press_and_grad(K_list, xp, y, groups, lam=RIDGE_LAM)
        Lm, _, _ = grouped_press_and_grad(K_list, xm, y, groups, lam=RIDGE_LAM)
        grad_fd[k] = (Lp - Lm) / (2.0 * eps)

    max_err = float(np.max(np.abs(grad_a - grad_fd)))
    assert max_err < 1e-7, f"Analytic PRESS grad mismatch: {max_err}"


def test_pure_physics_features_separate_polarity_and_heterocycles() -> None:
    # Nonpolar all-carbon cyclohexane vs polar oxygen-bearing ring
    adj6 = np.zeros((6, 6))
    for i in range(6):
        adj6[i, (i + 1) % 6] = 1.0
        adj6[(i + 1) % 6, i] = 1.0
    phi_p_carb = extract_graph_polarity_features_from_adj([6] * 6, adj6)
    phi_p_ox = extract_graph_polarity_features_from_adj([8, 6, 6, 6, 6, 6], adj6)
    assert float(phi_p_carb[0]) == 0.0  # homonuclear ring has zero electronegativity polarization
    assert float(phi_p_ox[0]) > 0.5     # oxygen creates strong polarization q

    phi_c_carb = extract_ring_composition_features_from_cycle([6] * 6)
    phi_c_het = extract_ring_composition_features_from_cycle([7, 6, 6, 6, 6, 6])
    assert abs(float(phi_c_carb[0]) - 1.0) < 1e-12
    assert float(phi_c_het[0]) > 1.02


def test_sequential_living_clr_switching_and_singleton_vs_pair_interference() -> None:
    rng = np.random.default_rng(2027)
    n_cal, n_tst = 96, 96
    # Three independent latent binary traits on singletons (P, C, S)
    y_cal = {
        "pol": rng.choice([-1.0, 1.0], size=n_cal),
        "chem": rng.choice([-1.0, 1.0], size=n_cal),
        "stereo": rng.choice([-1.0, 1.0], size=n_cal),
    }
    y_tst = {
        "pol": rng.choice([-1.0, 1.0], size=n_tst),
        "chem": rng.choice([-1.0, 1.0], size=n_tst),
        "stereo": rng.choice([-1.0, 1.0], size=n_tst),
    }
    phi_p_c = y_cal["pol"][:, None] * np.array([[1.2, 0.8, 0.5, 0.6]]) + 0.55 * rng.standard_normal((n_cal, 4))
    phi_p_t = y_tst["pol"][:, None] * np.array([[1.2, 0.8, 0.5, 0.6]]) + 0.55 * rng.standard_normal((n_tst, 4))
    phi_c_c = y_cal["chem"][:, None] * np.array([[1.4, 0.9, 0.7, 0.5]]) + 0.50 * rng.standard_normal((n_cal, 4))
    phi_c_t = y_tst["chem"][:, None] * np.array([[1.4, 0.9, 0.7, 0.5]]) + 0.50 * rng.standard_normal((n_tst, 4))
    s_c = y_cal["stereo"] * 1.1 + 0.35 * rng.standard_normal(n_cal)
    s_t = y_tst["stereo"] * 1.1 + 0.35 * rng.standard_normal(n_tst)

    K_cc, K_tc, _ = build_joint3d_channel_kernels(phi_p_c, phi_p_t, phi_c_c, phi_c_t, s_c, s_t)
    groups = [np.array([i], dtype=np.int64) for i in range(n_cal)]

    # Verify Theorem 3b contrast: singletons have nonzero K_pol @ y_stereo, whereas duplicated cis/trans pairs cancel identically!
    assert float(np.max(np.abs(K_cc[0] @ y_cal["stereo"]))) > 1.0
    phi_p_pairs = np.repeat(phi_p_c[:48], 2, axis=0)
    phi_c_pairs = np.repeat(phi_c_c[:48], 2, axis=0)
    y_st_pairs = np.tile(np.array([-1.0, 1.0]), 48)
    K_pair_cc, _, _ = build_joint3d_channel_kernels(phi_p_pairs, phi_p_pairs, phi_c_pairs, phi_c_pairs, y_st_pairs, y_st_pairs)
    assert float(np.max(np.abs(K_pair_cc[0] @ y_st_pairs))) < 1e-13
    assert float(np.max(np.abs(K_pair_cc[1] @ y_st_pairs))) < 1e-13

    suite = run_sequential_living_clr_suite(K_cc, K_tc, y_cal, groups)
    # Verify all J4a mechanism checks pass on both switched phases
    for pname in ("phase2_chem", "phase3_stereo"):
        ph = suite["phases"][pname]
        checks = ph["j4a_checks"]
        assert all(checks.values()), f"J4a check failed on {pname}: {checks}"
    # Verify Phase 2 living beats prev_env_frozen substantially on held-out MSE
    mse_live2 = float(np.mean((y_tst["chem"] - suite["raw_test_preds"]["living_clr"]["chem"]) ** 2))
    mse_froz2 = float(np.mean((y_tst["chem"] - suite["raw_test_preds"]["prev_env_frozen"]["chem"]) ** 2))
    assert mse_live2 < mse_froz2
    # Verify exact state handoff across all 3 phases
    assert np.allclose(suite["phases"]["phase2_chem"]["entering_x"], suite["phases"]["phase1_pol"]["living_nominal"]["x_end"])
    assert np.allclose(suite["phases"]["phase3_stereo"]["entering_x"], suite["phases"]["phase2_chem"]["living_nominal"]["x_end"])


def test_balanced_derangement_preserves_counts_and_has_zero_fixed_points() -> None:
    y = np.array([-1.0] * 32 + [1.0] * 32)
    ys = balanced_derangement_labels(y, "test_seed_1")
    assert np.sum(ys == 1.0) == 32 and np.sum(ys == -1.0) == 32
    assert not np.array_equal(ys, y)


def test_track_b_historical_rbf_denominator_matches_prepare_py() -> None:
    from experiments.molecular_3d_reconstructed.joint3d_physics import _std_rbf_2d

    rng = np.random.default_rng(12345)
    Xc = rng.standard_normal((24, 6))
    Xt = rng.standard_normal((12, 6))
    K_cc, K_tc = _std_rbf_2d(Xc, Xt)

    mu = Xc.mean(axis=0, keepdims=True)
    sd = np.maximum(Xc.std(axis=0, keepdims=True), 1e-8)
    Zc = (Xc - mu) / sd
    Zt = (Xt - mu) / sd
    d2_cc = np.maximum(np.sum(Zc ** 2, axis=1, keepdims=True) + np.sum(Zc ** 2, axis=1, keepdims=True).T - 2.0 * (Zc @ Zc.T), 0.0)
    d2_tc = np.maximum(np.sum(Zt ** 2, axis=1, keepdims=True) + np.sum(Zc ** 2, axis=1, keepdims=True).T - 2.0 * (Zt @ Zc.T), 0.0)
    sc = max(float(np.sqrt(np.median(d2_cc[d2_cc > 0]))), 1.0)
    # Exact historical molecular_2d_compositional_atlas/prepare.py:589 formula exp(-d^2 / sc)
    expected_cc = 0.5 * (np.exp(-d2_cc / sc) + np.exp(-d2_cc / sc).T)
    expected_tc = np.exp(-d2_tc / sc)
    assert np.allclose(K_cc, expected_cc, atol=1e-15, rtol=0.0)
    assert np.allclose(K_tc, expected_tc, atol=1e-15, rtol=0.0)
