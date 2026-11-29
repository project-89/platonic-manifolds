"""Fast CPU CI invariant suite for zero_nn + repo hygiene checks."""

from __future__ import annotations

import pathlib
import numpy as np
from scipy.spatial.transform import Rotation

from zero_nn import (
    FrozenBurgBath,
    FrozenLoheBath,
    build_sym_knn_coupling,
    causal_nematic_lohe_rollout,
    causal_prefix_nematic_force,
    cluster_paired_test,
    fit_rigid_procrustes,
    grassmann_principal_cosines,
    holm_adjust,
    insert_online_burg_lohe,
    insert_online_frozen_bath,
    insert_online_nystrom,
    linear_cka,
    participation_ratio,
    row_l2_normalize,
    solve_burg_logdet_lohe,
    solve_directed_bipartite_product_sphere,
    solve_nematic_lohe,
    solve_nystrom,
    solve_tikhonov_heat_kernel,
    solve_tikhonov_resolvent,
    verify_infonce_nematic_identity,
    water_filling_diagnostics,
)


def _synthetic_cluster_kernel(n_tr: int = 80, n_te: int = 20, k_cls: int = 4, seed: int = 7) -> np.ndarray:
    rng = np.random.default_rng(seed)
    centers = row_l2_normalize(rng.standard_normal((k_cls, 16)))
    labels = np.arange(n_tr + n_te) % k_cls
    X = row_l2_normalize(centers[labels] + 0.35 * rng.standard_normal((n_tr + n_te, 16)))
    D2 = np.sum((X[:, None, :] - X[:n_tr][None, :, :]) ** 2, axis=2)
    return np.exp(-D2 / 0.5)


def test_infonce_nematic_algebraic_identity_machine_precision():
    rng = np.random.default_rng(42)
    Z = row_l2_normalize(rng.standard_normal((120, 32)))
    for beta in (0.5, 1.0, 2.0, 5.0):
        res = verify_infonce_nematic_identity(Z, beta=beta)
        assert res["abs_identity_error"] < 1e-14, f"Identity failed at beta={beta}: {res}"
    # At beta=1 on S^31, 2nd-order cumulant tracks exact exponential within 1%
    res1 = verify_infonce_nematic_identity(Z, beta=1.0)
    assert res1["truncation_rel_error"] < 0.02


def test_nematic_lohe_and_nystrom_online_insertion_zero_anchor_drift():
    K_at = _synthetic_cluster_kernel(n_tr=80, n_te=20)
    Kt_tt, Kt_at = build_sym_knn_coupling(K_at, n_train=80, knn_k=15)

    # Nyström closed-form + online insertion
    Z_nyst, bath_n = solve_nystrom(Kt_tt, Kt_at, dim=16, diffusion_t=0.5)
    anc_before = bath_n.Z_anc.copy()
    z_new = insert_online_nystrom(Kt_at[80:], bath_n)
    assert np.max(np.abs(bath_n.Z_anc - anc_before)) == 0.0
    assert np.max(np.abs(z_new - Z_nyst[80:])) < 1e-14

    # Nematic Lohe + frozen-bath online insertion basin uniqueness
    Z_anc, info = solve_nematic_lohe(Kt_tt, None, dim=16, gamma_nem=8.0, steps=150, seed=42)
    assert info["train_pr"] > 3.5
    bath_l = FrozenLoheBath(
        Z_anc=Z_anc.copy(),
        C_anc=(Z_anc.T @ Z_anc) / len(Z_anc),
        m_anc=Z_anc.mean(axis=0, keepdims=True),
        gamma_nem=8.0,
        gamma_mean=1.0,
    )
    anc_l_before = bath_l.Z_anc.copy()
    z_warm = insert_online_frozen_bath(Kt_at[80:], bath_l, steps=60, warm_start=True)
    z_rand = insert_online_frozen_bath(Kt_at[80:], bath_l, steps=60, warm_start=False, seed=99)
    assert np.max(np.abs(bath_l.Z_anc - anc_l_before)) == 0.0
    mean_cos = float(np.mean(np.sum(z_warm * z_rand, axis=1)))
    assert mean_cos > 0.99, f"Basin uniqueness too low: {mean_cos}"


def test_causal_prefix_nematic_exact_zero_future_leakage_and_anti_collapse():
    rng = np.random.default_rng(123)
    for dtype in (np.float64, np.float32):
        Z1 = row_l2_normalize(rng.standard_normal((32, 16))).astype(dtype)
        Z2 = Z1.copy()
        Z2[16:] = row_l2_normalize(rng.standard_normal((16, 16))).astype(dtype)
        for ema in (None, 0.9):
            f1 = causal_prefix_nematic_force(Z1, gamma_nem=4.0, ema_decay=ema)
            f2 = causal_prefix_nematic_force(Z2, gamma_nem=4.0, ema_decay=ema)
            leak = float(np.max(np.abs(f1[:16] - f2[:16])))
            assert leak == 0.0, f"Future leakage detected ({dtype}, ema={ema}): {leak}"

    # Verify anti-collapse: gamma=4 preserves higher PR than purely attractive gamma=0
    T, D = 32, 16
    Z0 = row_l2_normalize(rng.standard_normal((T, D)))
    A = np.tril(np.ones((T, T)))
    A = A / A.sum(axis=1, keepdims=True)
    Z_attr = causal_nematic_lohe_rollout(Z0, A, gamma_nem=0.0, steps=20)
    Z_nem = causal_nematic_lohe_rollout(Z0, A, gamma_nem=4.0, steps=20)
    assert participation_ratio(Z_nem) > 2.0 * participation_ratio(Z_attr)


def test_rigid_procrustes_exact_rotation_recovery_and_stats():
    rng = np.random.default_rng(77)
    Z = row_l2_normalize(rng.standard_normal((100, 12)))
    # Random orthogonal matrix R_true in O(12)
    Q, _ = np.linalg.qr(rng.standard_normal((12, 12)))
    H = Z @ Q

    chart = fit_rigid_procrustes(Z[:60], H[:60], d_proj=12)
    assert np.max(np.abs(chart.R.T @ chart.R - np.eye(12))) < 1e-12
    Z_te_rot = chart.transform_source(Z[60:])
    H_te_p = chart.project_target(H[60:])
    mean_cos = float(np.mean(np.sum(Z_te_rot * H_te_p, axis=1)))
    assert mean_cos > 0.999999
    assert linear_cka(Z, H) > 0.999999
    assert float(np.min(grassmann_principal_cosines(Z, H, r=8))) > 0.999999

    # Holm & cluster bootstrap sanity
    adj = holm_adjust([0.01, 0.04, 0.20])
    assert adj == [0.03, 0.08, 0.20]
    a = np.ones(40)
    b = np.zeros(40)
    cl = np.arange(40) // 2
    res = cluster_paired_test(a, b, cl, n_boot=500, seed=1)
    assert res["delta"] == 1.0 and res["p_one_sided"] < 0.01


def test_spectral_waterfilling_and_fiedler_phase_transition():
    # Exact K_2 witness from Lean 4 `witness_K2_waterfilling_phase_transition`:
    # Adjacency K = [[0, 1], [1, 0]], eigenvalues [1, -1], Fiedler gap mu_F = 2.
    K2 = np.array([[0.0, 1.0], [1.0, 0.0]])
    wf_below = water_filling_diagnostics(K2, gamma=1.5)
    wf_crit = water_filling_diagnostics(K2, gamma=2.0)
    wf_above = water_filling_diagnostics(K2, gamma=4.0)
    assert abs(wf_below["fiedler_gap"] - 2.0) < 1e-12
    assert wf_below["wf_rank"] == 1 and wf_below["wf_pr"] == 1.0
    assert wf_crit["wf_rank"] == 1 and wf_crit["wf_pr"] == 1.0
    assert wf_above["wf_rank"] == 2 and wf_above["wf_pr"] > 1.0

    # Alternating 4-cycle C_4(2, 1) witness (`witness_C4_alternating_higher_modes`):
    # Eigenvalues [3, 1, -1, -3], mu_F = 2, gamma_crit(2) = 6, at gamma = 4 active rank = 2, PR = 8/5.
    C4 = np.array(
        [[0.0, 2.0, 0.0, 1.0], [2.0, 0.0, 1.0, 0.0], [0.0, 1.0, 0.0, 2.0], [1.0, 0.0, 2.0, 0.0]]
    )
    wf_c4 = water_filling_diagnostics(C4, gamma=4.0)
    assert abs(wf_c4["fiedler_gap"] - 2.0) < 1e-12
    assert wf_c4["wf_rank"] == 2
    assert abs(wf_c4["wf_pr"] - 1.6) < 1e-12


def test_burg_logdet_lohe_and_tikhonov_resolvent_full_rank_zero_drift():
    K_at = _synthetic_cluster_kernel(n_tr=80, n_te=20)
    Kt_tt, Kt_at = build_sym_knn_coupling(K_at, n_train=80, knn_k=15)

    Z_burg, bath_b, info_b = solve_burg_logdet_lohe(Kt_tt, Kt_at, dim=24, alpha=3.0, seed=42)
    assert isinstance(bath_b, FrozenBurgBath)
    assert info_b["energy_delta"] < 0.0, f"Burg Lohe energy did not decrease: {info_b}"
    assert info_b["train_pr"] > 15.0, f"Burg Lohe failed to preserve high PR: {info_b}"

    # Bit-for-bit zero anchor drift AND bit-for-bit zero inter-query drift!
    anc_before = bath_b.Z_anc.copy()
    Kt_te_pert = Kt_at[80:].copy()
    Kt_te_pert[0] = np.roll(Kt_te_pert[0], 5) * 0.5
    Z_q_ref = insert_online_burg_lohe(Kt_at[80:], bath_b)
    Z_q_pert = insert_online_burg_lohe(Kt_te_pert, bath_b)
    assert np.max(np.abs(bath_b.Z_anc - anc_before)) == 0.0
    assert np.max(np.abs(Z_q_ref - Z_burg[80:])) == 0.0
    assert np.max(np.abs(Z_q_ref[1:] - Z_q_pert[1:])) == 0.0
    assert np.max(np.abs(Z_q_ref[0] - Z_q_pert[0])) > 1e-3

    # Closed-form Tikhonov Resolvent & Heat Kernel zero anchor drift
    for fn in (solve_tikhonov_resolvent, solve_tikhonov_heat_kernel):
        Z_s, bath_s = fn(Kt_tt, Kt_at, dim=24)
        anc_s = bath_s.Z_anc.copy()
        z_online = insert_online_nystrom(Kt_at[80:], bath_s)
        assert np.max(np.abs(bath_s.Z_anc - anc_s)) == 0.0
        assert np.max(np.abs(z_online - Z_s[80:])) < 1e-14


def test_directed_bipartite_product_sphere_unit_norm_and_harmonic_pr_bound():
    rng = np.random.default_rng(2026)
    M = rng.standard_normal((40, 40)) + 2.0 * np.roll(np.eye(40), 1, axis=1)
    E, info = solve_directed_bipartite_product_sphere(M, dim=24, power=0.5)
    assert E.shape == (40, 24)
    norms = np.linalg.norm(E, axis=1)
    assert np.max(np.abs(norms - 1.0)) < 1e-14
    # Exact Lean 4 harmonic-mean PR lower bound: 2 / (1/PR_L + 1/PR_R) <= PR(E)
    assert info["pr_product_sphere"] >= info["pr_harmonic_lower_bound"] - 1e-12
    assert info["pr_asymmetry_gain"] > 0.0


def test_public_repo_zero_local_path_leaks():
    repo = pathlib.Path(__file__).resolve().parents[1]
    needle = "/" + "Users/"
    bad = []
    for p in repo.rglob("*"):
        if p.is_file() and ".git" not in p.parts and p.suffix in {".py", ".md", ".toml", ".cff", ".yaml", ".yml", ".json"}:
            txt = p.read_text(errors="ignore")
            if needle in txt:
                bad.append(str(p.relative_to(repo)))
    assert not bad, f"Local machine path leaked in public repo files: {bad}"
