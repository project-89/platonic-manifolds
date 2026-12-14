"""Fast CPU CI invariant suite for zero_nn + repo hygiene checks."""

from __future__ import annotations

import pathlib
import re

import numpy as np
from scipy.spatial.transform import Rotation

from zero_nn import (
    FrozenBurgBath,
    FrozenLoheBath,
    adiabatic_burg_step,
    build_sym_knn_coupling,
    causal_nematic_lohe_rollout,
    causal_prefix_nematic_force,
    causal_sherman_morrison_resolvent_force,
    causal_sherman_morrison_rollout,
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


def test_sherman_morrison_causal_det_lemma_and_zero_future_leakage():
    rng = np.random.default_rng(20261129)
    T, D = 32, 16
    eps_0 = 2.5
    Z64 = row_l2_normalize(rng.standard_normal((T, D)))
    _, gains = causal_sherman_morrison_resolvent_force(Z64, gamma_eff=6.0, eps_0=eps_0, mode="huber")

    # Exact Matrix Determinant Lemma telescoping law: sum log(1 + q_t) == logdet(S_T) - D log(eps_0)
    S_T = eps_0 * np.eye(D) + Z64.T @ Z64
    _, ld_S = np.linalg.slogdet(S_T)
    assert abs((ld_S - D * np.log(eps_0)) - float(np.sum(gains))) < 1e-12
    assert float(np.min(gains)) >= 0.0

    # FP32 Sherman-Morrison numerical accuracy check (P2-12)
    Z32 = Z64.astype(np.float32)
    P32 = np.eye(D, dtype=np.float32) / np.float32(eps_0)
    S32 = np.eye(D, dtype=np.float32) * np.float32(eps_0)
    for t in range(T):
        zt = Z32[t]
        u = P32 @ zt
        q = np.float32(np.dot(zt, u))
        S32 = S32 + np.outer(zt, zt)
        P32 = P32 - np.outer(u, u) / (np.float32(1.0) + q)
    assert float(np.linalg.norm(S32 @ P32 - np.eye(D, dtype=np.float32), ord="fro")) < 1e-3

    # Exact spherical tangent equivalence: proj_T(+eps_0 (G+eps_0 I)^{-1} z) == -proj_T(G (G+eps_0 I)^{-1} z)
    G = Z64[:16].T @ Z64[:16]
    z = Z64[16]
    M_inv = np.linalg.inv(G + eps_0 * np.eye(D))
    v_res = eps_0 * (M_inv @ z)
    v_res -= np.dot(v_res, z) * z
    v_hub = (G @ M_inv) @ z
    v_hub -= np.dot(v_hub, z) * z
    assert float(np.linalg.norm(v_res + v_hub)) < 1e-14

    # Bitwise Gate 0 strict causality across FP64 and FP32 for both huber & burg modes
    A = np.tril(np.ones((T, T)))
    A = A / A.sum(axis=1, keepdims=True)
    for dtype in (np.float64, np.float32):
        Z1 = row_l2_normalize(rng.standard_normal((T, D))).astype(dtype)
        Z2 = Z1.copy()
        Z2[16:] = row_l2_normalize(rng.standard_normal((T - 16, D))).astype(dtype)
        for mode in ("huber", "burg"):
            out1, _ = causal_sherman_morrison_rollout(Z1, A, gamma_eff=4.0, eps_0=10.0, steps=8, mode=mode)
            out2, _ = causal_sherman_morrison_rollout(Z2, A, gamma_eff=4.0, eps_0=10.0, steps=8, mode=mode)
            assert float(np.max(np.abs(out1[:16] - out2[:16]))) == 0.0


def test_adiabatic_burg_step_gauge_continuity_and_zero_inter_query_drift():
    K_at0 = _synthetic_cluster_kernel(n_tr=80, n_te=20, seed=7)
    K_at1 = 0.85 * K_at0 + 0.15 * _synthetic_cluster_kernel(n_tr=80, n_te=20, seed=19)
    Kt_tt0, Kt_at0 = build_sym_knn_coupling(K_at0, n_train=80, knn_k=15)
    Kt_tt1, Kt_at1 = build_sym_knn_coupling(K_at1, n_train=80, knn_k=15)

    _, bath0, _ = solve_burg_logdet_lohe(Kt_tt0, Kt_at0, dim=24, alpha=1.5, seed=42)
    Z1, bath1, info1 = adiabatic_burg_step(bath0, Kt_tt1, Kt_at1, steps=20, query_steps=40)
    assert info1["frame_cos"] > 0.90, f"Adiabatic frame continuity too low: {info1}"
    assert info1["train_pr"] > 12.0

    # Compare intrinsic CKA against fresh closed-form Resolvent on K_1
    Z1_res, _ = solve_tikhonov_resolvent(Kt_tt1, Kt_at1, dim=24, delta=0.5, eta=0.05)
    assert linear_cka(bath1.Z_anc, Z1_res[:80]) > 0.88

    # Bit-for-bit zero inter-query drift on updated bath
    Kt_pert = Kt_at1[80:].copy()
    Kt_pert[0] = np.roll(Kt_pert[0], 5) * 0.5
    zq_ref = insert_online_burg_lohe(Kt_at1[80:], bath1, steps=40)
    zq_pert = insert_online_burg_lohe(Kt_pert, bath1, steps=40)
    assert float(np.max(np.abs(zq_ref - Z1[80:]))) == 0.0
    assert float(np.max(np.abs(zq_ref[1:] - zq_pert[1:]))) == 0.0


# Audit transcripts and the Muse test quote the bare scan prefixes. Require
# a home-directory component, and check both macOS and Linux workstations.
HOME_PATH = re.compile(r"""/(?:Users|home)/[^\s/`"'|]""")


def test_home_path_pattern():
    for prefix in ("/" + "Users/", "/" + "home/"):
        assert HOME_PATH.search(prefix + "someone/work")
        assert HOME_PATH.search(prefix + ".local/data")
        assert not HOME_PATH.search(f'`{prefix}` "{prefix}" {prefix}|')


def test_public_repo_zero_local_path_leaks():
    repo = pathlib.Path(__file__).resolve().parents[1]
    skip_dirs = {".git", ".venv", "__pycache__", ".pytest_cache", "cache", "build", "dist"}
    manifest = repo / "experiments/zero_nn_e7_frontier/E7c.sha256"
    frozen = {repo / line.split("  ", 1)[1] for line in manifest.read_text().splitlines()}
    bad = []
    for p in repo.rglob("*"):
        parts = p.relative_to(repo).parts
        if p in frozen and p.suffix == ".npz":
            continue
        if p in frozen or (
            p.is_file() and not (skip_dirs & set(parts))
            and not any(part.endswith(".egg-info") for part in parts)
            and p.suffix in {".py", ".md", ".toml", ".cff", ".yaml", ".yml", ".json"}
        ):
            txt = p.read_text(errors="ignore")
            if HOME_PATH.search(txt):
                bad.append(str(p.relative_to(repo)))
    assert not bad, f"Local machine path leaked in public repo files: {bad}"
