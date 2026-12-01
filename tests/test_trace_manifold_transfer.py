"""Fast CPU unit tests for zero_nn.trace_manifold_transfer (Wave 16-C / EXP-NEXT-12, v0.7.0)."""

from __future__ import annotations

import numpy as np

from zero_nn.trace_manifold_transfer import (
    build_trace_coherence_capital_manifold,
    competing_basin_contrastive_relax,
    eval_context_anchored_negation_reflection,
    fit_abelian_step_bank,
    fit_ridge_step_bank,
    fit_sector_step_procrustes_bank,
    o_d_invariant_gram_distance,
    rollout_associative_step_chain,
    select_d_optimal_prompt_subset,
)


def test_wave16c_thm5a_dual_teacher_manifold_and_o_d_invariance() -> None:
    rng = np.random.default_rng(1601)
    # Two distinct Markov chains over identical 32-token vocab
    seqs_a = [[int((i + s) % 32) for s in range(24)] for i in range(60)]
    seqs_b = [[int((3 * s + i) % 32) for s in range(24)] for i in range(60)]
    ma = build_trace_coherence_capital_manifold(seqs_a, dim=16, window=3, n_steps=40, seed=12001, min_count=1)
    mb = build_trace_coherence_capital_manifold(seqs_b, dim=16, window=3, n_steps=40, seed=12001, min_count=1)
    assert ma["n_active_vocab"] == 32 and mb["n_active_vocab"] == 32
    assert ma["directed_asymmetry"] > 0.0 and ma["d_eff_U"] > 1.0

    # Align on shared token order
    map_a = {int(t): i for i, t in enumerate(ma["active_token_ids"])}
    map_b = {int(t): i for i, t in enumerate(mb["active_token_ids"])}
    shared = sorted(set(map_a) & set(map_b))
    Za = ma["Z"][[map_a[t] for t in shared]]
    Zb = mb["Z"][[map_b[t] for t in shared]]

    # Exact O(d) invariance of Gram distance
    Q_rand, _ = np.linalg.qr(rng.standard_normal((Za.shape[1], Za.shape[1])))
    d_orig = o_d_invariant_gram_distance(Za, Zb)
    d_rot = o_d_invariant_gram_distance(Za @ Q_rand, Zb)
    assert abs(d_orig["gram_frob"] - d_rot["gram_frob"]) < 1e-12
    assert d_orig["thm5a_bound_holds"]
    assert d_orig["gram_frob"] > 1e-2


def test_wave16c_thm3_and_thm5b_sector_procrustes_vs_global_and_abelian() -> None:
    rng = np.random.default_rng(1602)
    D = 8
    # Base coordinate (dims 0..3: +b vs -b) selects opposite-sense non-Abelian O(4) moves
    # acting on the SAME shared fiber coordinates (dims 4..7) — exact Wave 16-C Thm 3 geometry!
    Q0_a, _ = np.linalg.qr(rng.standard_normal((4, 4)))
    Q0_b, _ = np.linalg.qr(rng.standard_normal((4, 4)))
    R_s0_m0 = np.block([[np.eye(4), np.zeros((4, 4))], [np.zeros((4, 4)), Q0_a]])
    R_s0_m1 = np.block([[np.eye(4), np.zeros((4, 4))], [np.zeros((4, 4)), Q0_b]])
    R_s1_m0 = np.block([[np.eye(4), np.zeros((4, 4))], [np.zeros((4, 4)), Q0_a.T]])
    R_s1_m1 = np.block([[np.eye(4), np.zeros((4, 4))], [np.zeros((4, 4)), Q0_b.T]])

    b_base = np.array([1.0, 0.0, 0.0, 0.0])
    Xp_list, Xn_list, m_list = [], [], []
    for _ in range(80):
        f0 = rng.standard_normal(4)
        f0 /= np.linalg.norm(f0)
        v0 = np.concatenate([0.8 * b_base, 0.6 * f0])
        m = int(rng.integers(0, 2))
        R = R_s0_m0 if m == 0 else R_s0_m1
        Xp_list.append(v0)
        Xn_list.append(v0 @ R)
        m_list.append(m)

        f1 = rng.standard_normal(4)
        f1 /= np.linalg.norm(f1)
        v1 = np.concatenate([-0.8 * b_base, 0.6 * f1])
        R2 = R_s1_m0 if m == 0 else R_s1_m1
        Xp_list.append(v1)
        Xn_list.append(v1 @ R2)
        m_list.append(m)

    Xp = np.stack(Xp_list)
    Xn = np.stack(Xn_list)
    mids = np.array(m_list, dtype=np.int64)

    bank_sec = fit_sector_step_procrustes_bank(Xp, Xn, mids, n_moves=2, n_sectors=2, shrink_lambda=0.0, seed=12002)
    bank_glob = fit_sector_step_procrustes_bank(Xp, Xn, mids, n_moves=2, n_sectors=1, shrink_lambda=0.0, seed=12002)
    bank_ab = fit_abelian_step_bank(Xp, Xn, mids, n_moves=2, n_sectors=2, seed=12002)
    bank_rg = fit_ridge_step_bank(Xp, Xn, mids, n_moves=2, n_sectors=2, seed=12002)

    assert bank_sec["max_orth_err"] < 1e-13
    assert bank_ab["max_commutator_frob"] < 1e-12
    assert bank_sec["train_sector_alignment"] > bank_sec["train_global_alignment"] + 0.05
    assert bank_rg["R_sectors"].shape == (2, 2, D, D)

    # Check exact associativity and non-Abelian 4-step rollout accuracy vs Abelian & Global
    ft = rng.standard_normal(4)
    ft /= np.linalg.norm(ft)
    v_test = np.concatenate([0.8 * b_base, 0.6 * ft])
    seq = [0, 1, 0, 1]
    z_true = v_test @ R_s0_m0 @ R_s0_m1 @ R_s0_m0 @ R_s0_m1
    r_sec = rollout_associative_step_chain(v_test, seq, bank_sec)
    r_glob = rollout_associative_step_chain(v_test, seq, bank_glob)
    r_ab = rollout_associative_step_chain(v_test, seq, bank_ab)
    assert r_sec["associativity_err"] < 1e-13
    assert np.dot(r_sec["z_final"], z_true) > 0.999999
    assert np.dot(r_sec["z_final"], z_true) > np.dot(r_glob["z_final"], z_true)
    assert np.dot(r_sec["z_final"], z_true) > np.dot(r_ab["z_final"], z_true)


def test_wave16c_thm4_competing_basin_shifted_goldilocks_escape() -> None:
    # Wave 16-C Theorem 4 exact witness: c = 0.6, w_err = 2.0 > c^2 = 0.36
    # Positive-only (alpha_ctrl = 0) MUST stay trapped near z_err;
    # Shifted-Goldilocks (alpha_ctrl = 3.0 in (2.36, 4.777)) MUST escape to z_pos!
    zp = np.array([1.0, 0.0, 0.0, 0.0])
    ze = np.array([0.6, 0.8, 0.0, 0.0])
    z_init = np.array([0.58, 0.80, 0.15, 0.0])
    z_init /= np.linalg.norm(z_init)

    res_pos_only = competing_basin_contrastive_relax(z_init, zp, ze, w_err=2.0, alpha_ctrl=0.0, step_size=0.16, n_steps=60)
    res_gold = competing_basin_contrastive_relax(z_init, zp, ze, w_err=2.0, alpha_ctrl=3.0, step_size=0.16, n_steps=60)
    assert res_pos_only["cos_err"] > res_pos_only["cos_pos"]  # Provably trapped in rival basin!
    assert res_gold["cos_pos"] > res_gold["cos_err"] + 0.1    # Shifted-Goldilocks escapes to target!


def test_wave16c_thm2_anchor_radius_and_random_floor() -> None:
    rng = np.random.default_rng(1604)
    D = 16
    N = 40
    # True rank-1 polarity axis e0; pairs differ along e0 with diverse midpoints
    e0 = np.zeros(D)
    e0[0] = 1.0
    P = np.outer(e0, e0)
    M_true = rng.standard_normal((N, D)) * 0.6
    d_mag = rng.uniform(0.3, 0.6, size=(N, 1))
    A = M_true + d_mag * e0[None, :]
    B = M_true - d_mag * e0[None, :]
    m_bar = np.mean(M_true, axis=0)
    # Noisy local context anchor strictly inside radius ||P(m - m_hat)|| < ||P d||
    M_ctx = M_true + rng.standard_normal((N, D)) * 0.08

    res = eval_context_anchored_negation_reflection(A, B, M_ctx, P, m_bar, n_rand_draws=100, seed=12009)
    assert res["thm2_identity_max_err"] < 1e-13
    assert res["involution_max_err"] < 1e-13
    assert res["ctx_anchored_dcos"] > res["static_mean_dcos"]
    assert res["ctx_anchored_dcos"] > res["rand_P_ctx_dcos_floor"]
    assert res["own_midpoint_dcos"] > res["rand_P_own_dcos_floor"] > 0.0


def test_wave16c_thm5c_d_optimal_beats_uniform_logdet() -> None:
    rng = np.random.default_rng(1605)
    # 5 redundant clusters + 5 rare orthogonal directions -> D-optimal must dominate uniform logdet
    X = np.vstack([
        np.tile(np.eye(10)[0], (40, 1)) + 0.02 * rng.standard_normal((40, 10)),
        np.eye(10)[1:10] + 0.01 * rng.standard_normal((9, 10)),
    ])
    d_opt = select_d_optimal_prompt_subset(X, budget_k=10, eps_reg=0.1)
    unif_vols = []
    for sd in range(20):
        r = np.random.default_rng(2000 + sd)
        idx = r.choice(len(X), size=10, replace=False)
        Xs = X[idx] / np.linalg.norm(X[idx], axis=1, keepdims=True)
        _, ld = np.linalg.slogdet(np.eye(10) + (Xs.T @ Xs) / 0.1)
        unif_vols.append(float(ld))
    assert d_opt["logdet_volume"] > float(np.mean(unif_vols)) + 1.0


def test_wave16c_pre_audit_regressions_odd_vocab_causal_anchor_and_nullspace_commutator() -> None:
    # 1. Odd n_v < dim must stay at fixed even dim (no odd-dim crash or shape mismatch)
    seqs_odd = [[int((i + s) % 9) for s in range(12)] for i in range(20)]
    m_odd = build_trace_coherence_capital_manifold(seqs_odd, dim=16, window=2, n_steps=20, seed=12001, min_count=1)
    assert m_odd["n_active_vocab"] == 9
    assert m_odd["Z"].shape == (9, 16)

    # 2. Zero-knowledge anchor M_hat = A must yield exact 0.0 causal ctx_anchored_dcos (no backward peek!)
    rng = np.random.default_rng(1699)
    A = rng.standard_normal((20, 12))
    B = rng.standard_normal((20, 12))
    Q, _ = np.linalg.qr(rng.standard_normal((12, 2)))
    P = Q @ Q.T
    res_zero = eval_context_anchored_negation_reflection(A, B, A.copy(), P, np.mean(0.5 * (A + B), axis=0), n_rand_draws=10)
    assert abs(res_zero["ctx_anchored_dcos"]) < 1e-14
    assert res_zero["thm2_identity_max_err"] < 1e-13

    # 3. Rank-deficient commuting operators embedded in R^16 must have < 1e-12 commutator
    theta1, theta2 = 0.7, 1.3
    R1 = np.eye(16)
    R2 = np.eye(16)
    R1[:2, :2] = [[np.cos(theta1), -np.sin(theta1)], [np.sin(theta1), np.cos(theta1)]]
    R2[:2, :2] = [[np.cos(theta2), -np.sin(theta2)], [np.sin(theta2), np.cos(theta2)]]
    Xp = np.zeros((40, 16))
    ang = np.linspace(0, 2 * np.pi, 40, endpoint=False)
    Xp[:, 0] = np.cos(ang)
    Xp[:, 1] = np.sin(ang)
    Xn = np.vstack([Xp @ R1, Xp @ R2])
    bank = fit_sector_step_procrustes_bank(
        np.vstack([Xp, Xp]), Xn, np.array([0] * 40 + [1] * 40, dtype=np.int64), n_moves=2, n_sectors=1
    )
    assert bank["max_orth_err"] < 1e-13
    assert bank["max_commutator_frob"] < 1e-12
