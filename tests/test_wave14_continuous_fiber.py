"""
Fast CPU unit & mathematical invariant tests for `zero_nn/wave14_continuous_fiber.py` (`v0.6.0`).

Directly verifies all 5 Wave 14-D Lean 4 theorems + Wave 14-A symmetric Mahalanobis
and single-stage shrinkage + exact textbook 4-level recursive Chen-Goodman MKN-4:
  1. Thm 1: 1 <= d_eff <= d_total <= n, equality iff flat, exact two-tier truncation loss eps.
  2. Thm 2: Exact 0.0e+00 causality & article reset on EMA base, deflection, SM innovation,
     unigram cache; zero-deflection constant-concept arc vs sharp orthogonal pivot jump;
     exact < 1e-14 float64 unit normalization of true recursive MKN-4 across all edge contexts.
  3. Thm 3 + Wave 14-A: Exact zero outer-slot attenuation across arbitrary depth under
     `I_outer (+) Q_in`; exact symmetric Mahalanobis global maximum 1.0 vs asymmetric G^-1 collapse.
  4. Thm 4: Exact Householder identity ||R_q a - b||^2 - ||a - b||^2 = 4((m.q)^2 - (d.q)^2),
     exact < 1e-14 affine involution T(T(x)) = x, midpoint fixation, bilateral swap, and
     exact neutral preservation.
  5. Thm 5: Exact contrastive Goldilocks window c^2 < alpha < 1/c^2, midpoint hallucination
     at alpha = -1, target-bias slope -alpha c sqrt(1 - c^2), and S^3 ~= SU(2) BridgeLohe flow.
"""

from __future__ import annotations

import numpy as np

from zero_nn.wave14_continuous_fiber import (
    apply_affine_reflection,
    asymmetric_whitened_cosine,
    block_diag_orthogonal,
    build_true_recursive_mkn4_prob_batch,
    contrastive_basin_energy,
    contrastive_spherical_gradient_force,
    contrastive_spherical_relaxation,
    fit_affine_domain_reflections,
    fit_base_sector_operators_single_stage,
    fit_symmetric_mahalanobis_whitener,
    fit_true_recursive_mkn4_eval_tables,
    householder_origin_reflection,
    rollout_article_unigram_cache_logprobs,
    rollout_continuous_curve_with_pivots,
    route_and_apply_affine_reflection,
    spectral_fiber_dimensions,
    symmetric_mahalanobis_cosine,
    truncate_atlas_subspace,
)


def test_wave14_thm1_spectral_fiber_overhead_and_truncation():
    # Uniform spectrum: exact equality d_eff == d_total == n, multiplier == 1.0
    u_spec = spectral_fiber_dimensions(np.ones(8) / 8.0, is_spectrum=True)
    assert abs(u_spec["d_eff"] - 8.0) < 1e-13
    assert abs(u_spec["d_total"] - 8.0) < 1e-13
    assert abs(u_spec["fiber_multiplier"] - 1.0) < 1e-13

    # Wave 14 Lean NonVacuity witness: k=2 core mass 4/5, m=8 tail mass 1/5
    two_tier = np.array([0.4, 0.4] + [0.025] * 8, dtype=np.float64)
    tt = spectral_fiber_dimensions(two_tier, is_spectrum=True)
    assert abs(tt["d_eff"] - 40.0 / 13.0) < 1e-13
    assert tt["d_eff"] < tt["d_total"] <= 10.0
    assert tt["fiber_multiplier"] > 1.0

    # Exact truncation energy loss eps = 0.2 when truncating matrix to k=2 core modes
    X = np.diag(np.sqrt(two_tier))
    trunc = truncate_atlas_subspace(X, X, X, rank=2)
    assert abs(trunc["lost_energy_frac"] - 0.2) < 1e-14
    assert abs(trunc["kept_energy_frac"] - 0.8) < 1e-14


def test_wave14_thm2_continuous_curve_causality_pivots_and_true_mkn4():
    rng = np.random.default_rng(14002)
    V, d = 16, 12
    eos = 15
    U = rng.standard_normal((V, d))
    U /= np.linalg.norm(U, axis=1, keepdims=True)
    # Construct orthogonal vectors for exact pivot test
    e0 = np.zeros(d); e0[0] = 1.0
    e1 = np.zeros(d); e1[1] = 1.0
    U[1] = e0
    U[2] = e1
    U[eos] = 0.0
    V_sm = np.eye(d, 6)

    # Constant-concept arc [1, 1, 1, 1] followed by orthogonal pivot [2]
    seq = np.array([1, 1, 1, 1, 2, 3, eos, 4, 5, 6], dtype=np.int64)
    r1 = rollout_continuous_curve_with_pivots(seq, U, decay_lambda=0.5, eos_id=eos, V_sm=V_sm, eps_sm=1.0)
    assert np.all(r1["deflection_norm"][1:4] < 1e-14), "Zero deflection along constant-concept arc!"
    # Exact orthogonal pivot: raw deflection = 1 - lam = 0.5, norm deflection = 1 / sqrt(2)
    assert abs(r1["deflection_raw"][4] - 0.5) < 1e-14
    assert abs(r1["deflection_norm"][4] - (1.0 / np.sqrt(2.0))) < 1e-14
    # Exact Sherman-Morrison innovation jump: u1 seen 4x -> log(1 + 1/5) vs orthogonal u2 -> log(2)
    assert abs(r1["sm_innovation"][3] - np.log(1.0 + 1.0 / 4.0)) < 1e-13
    assert abs(r1["sm_innovation"][4] - np.log(2.0)) < 1e-13
    assert r1["sm_innovation"][4] > r1["sm_innovation"][3]

    # Exact 0.0e+00 causality check: mutate suffix from index 5 onward & verify 0..4 bit-exact
    seq_mut = seq.copy()
    seq_mut[5:] = np.array([7, eos, 8, 9, 10], dtype=np.int64)
    r2 = rollout_continuous_curve_with_pivots(
        seq_mut, U, decay_lambda=0.5, eos_id=eos, V_sm=V_sm, eps_sm=1.0,
        adaptive_lambda_lo=0.2, pivot_deflection_thresh=0.3,
    )
    r1_ad = rollout_continuous_curve_with_pivots(
        seq, U, decay_lambda=0.5, eos_id=eos, V_sm=V_sm, eps_sm=1.0,
        adaptive_lambda_lo=0.2, pivot_deflection_thresh=0.3,
    )
    assert np.max(np.abs(r1_ad["B_curve"][:5] - r2["B_curve"][:5])) == 0.0
    assert np.max(np.abs(r1_ad["deflection_norm"][:5] - r2["deflection_norm"][:5])) == 0.0
    assert np.max(np.abs(r1_ad["sm_innovation"][:5] - r2["sm_innovation"][:5])) == 0.0

    # Article-reset exact isolation: mutate article 0 and verify article 1 (indices 7..9) bit-exact
    seq_a0 = seq.copy()
    seq_a0[:6] = np.array([9, 8, 7, 6, 5, 4], dtype=np.int64)
    r_a0 = rollout_continuous_curve_with_pivots(seq_a0, U, decay_lambda=0.5, eos_id=eos, V_sm=V_sm, eps_sm=1.0)
    assert np.max(np.abs(r1["B_curve"][7:] - r_a0["B_curve"][7:])) == 0.0
    assert np.max(np.abs(r1["sm_innovation"][7:] - r_a0["sm_innovation"][7:])) == 0.0

    # Causal article unigram cache exact 0.0 future leakage & article reset
    tgts = np.array([1, 1, 1, 2, 3, eos, 4, 5, 6, 1], dtype=np.int64)
    pc1, z1 = rollout_article_unigram_cache_logprobs(seq, tgts, vocab_size=V, decay=0.95, eos_id=eos)
    pc2, z2 = rollout_article_unigram_cache_logprobs(seq_mut, tgts, vocab_size=V, decay=0.95, eos_id=eos)
    assert np.max(np.abs(pc1[:5] - pc2[:5])) == 0.0
    assert np.max(np.abs(z1[:5] - z2[:5])) == 0.0
    pc_a0, _ = rollout_article_unigram_cache_logprobs(seq_a0, tgts, vocab_size=V, decay=0.95, eos_id=eos)
    assert np.max(np.abs(pc1[7:] - pc_a0[7:])) == 0.0

    # Exact textbook 4-level recursive Chen-Goodman MKN-4 unit probability sums (< 1e-14)
    tr_toks = rng.integers(0, V - 1, size=4000, dtype=np.int64)
    tr_toks[::200] = eos
    ev_p2 = np.array([-1, -1, 0, tr_toks[0], eos, 14], dtype=np.int64)
    ev_p1 = np.array([-1, 0, 1, tr_toks[1], 2, 14], dtype=np.int64)
    ev_cur = np.array([0, 1, 2, tr_toks[2], 3, 14], dtype=np.int64)
    mkn4 = fit_true_recursive_mkn4_eval_tables(tr_toks, ev_p2, ev_p1, ev_cur, vocab_size=V, eos_id=eos)
    P, gate = build_true_recursive_mkn4_prob_batch(mkn4, ev_cur, mkn4.ctx2_idx, mkn4.ctx3_idx)
    assert np.all(P > 0.0)
    assert float(np.max(np.abs(np.sum(P, axis=1) - 1.0))) < 1e-14
    assert np.all((gate >= 0.0) & (gate <= 1.0 + 1e-14))

    # Single-stage sector operator orthogonality
    sec = fit_base_sector_operators_single_stage(
        rng.standard_normal((200, d)), rng.standard_normal((200, d)), rng.standard_normal((200, d)),
        n_sectors=4, shrink_lambda=100.0,
    )
    for k in range(4):
        R = sec["R_sectors"][k]
        assert float(np.linalg.norm(R.T @ R - np.eye(d))) < 1e-12


def test_wave14_thm3_subspace_factored_depth_invariance_and_mahalanobis():
    rng = np.random.default_rng(14003)
    do, di = 6, 6
    h0 = rng.standard_normal(do + di)
    h = h0.copy()
    I_o = np.eye(do)
    # Apply 25 random inner-slot orthogonal operators: outer slot must stay BIT-EXACTLY invariant!
    for _ in range(25):
        A = rng.standard_normal((di, di))
        Q_in, _ = np.linalg.qr(A)
        M = block_diag_orthogonal(I_o, Q_in)
        assert float(np.linalg.norm(M.T @ M - np.eye(do + di))) < 1e-13
        h = M @ h
    assert float(np.linalg.norm(h[:do] - h0[:do])) == 0.0
    assert abs(float(np.linalg.norm(h[do:]) - np.linalg.norm(h0[do:]))) < 1e-13

    # Wave 14-A: Symmetric Mahalanobis achieves strict global max 1.0 while asymmetric G^-1 collapses
    # Dominant direction e0 (kappa=1000) vs sub-dominant e1
    d_m = 4
    bath = np.zeros((1000, d_m))
    bath[:, 0] = np.sqrt(1000.0)
    wh = fit_symmetric_mahalanobis_whitener(bath, eps=1.0)
    q = np.array([[0.9, np.sqrt(1.0 - 0.81), 0.0, 0.0]])  # mostly dominant, small sub-dominant
    z_dom = np.array([[1.0, 0.0, 0.0, 0.0]])
    z_sub = np.array([[0.0, 1.0, 0.0, 0.0]])
    anchors = np.vstack([q, z_dom, z_sub])
    sym_scores = symmetric_mahalanobis_cosine(q, anchors, wh["W_inv_sqrt"])[0]
    asym_scores = asymmetric_whitened_cosine(q, anchors, wh["G_inv"])[0]
    assert abs(sym_scores[0] - 1.0) < 1e-14
    assert sym_scores[0] > sym_scores[1] + 0.5
    # Wave 14-A rank inversion in BOTH directions:
    # (1) unwhitened query q scores frozen distractor z_dom (0.90) higher than asymmetrically inserted u_asym (~0.438);
    # (2) asymmetrically whitened query u_asym scores orthogonal sub-dominant distractor z_sub (~1.0) higher than true target q (~0.438)!
    assert asym_scores[0] < float(q[0] @ z_dom[0])
    assert asym_scores[0] < asym_scores[2]


def test_wave14_thm4_origin_obstruction_and_affine_fiber_involution():
    # Exact Wave 14 Thm 4 Lean identity: ||R_q a - b||^2 - ||a - b||^2 == 4 ((m.q)^2 - (d.q)^2)
    rng = np.random.default_rng(14004)
    a = rng.standard_normal(8)
    b = rng.standard_normal(8)
    m = 0.5 * (a + b)
    d = 0.5 * (a - b)
    q = rng.standard_normal(8); q /= np.linalg.norm(q)
    R_q = householder_origin_reflection(q)
    assert abs(float(np.linalg.det(R_q)) + 1.0) < 1e-13
    assert float(np.linalg.norm(R_q @ R_q - np.eye(8))) < 1e-13
    lhs = float(np.sum((R_q @ a - b) ** 2) - np.sum((a - b) ** 2))
    rhs = 4.0 * (float(np.dot(m, q)) ** 2 - float(np.dot(d, q)) ** 2)
    assert abs(lhs - rhs) < 1e-12

    # Wave 14 Lean NonVacuity witness: 2 orthogonal polarity domains sharing m = [1, 0, 0]
    m_shared = np.array([1.0, 0.0, 0.0])
    A_cal = np.array([[1.0, 0.5, 0.0], [1.0, 0.0, 0.5]])
    B_cal = np.array([[1.0, -0.5, 0.0], [1.0, 0.0, -0.5]])
    mdl = fit_affine_domain_reflections(A_cal, B_cal, n_domains=1, rank=2)
    P = mdl["projectors"][0]
    # Exact involution, exact midpoint fixation, exact bilateral swap, exact neutral preservation!
    x_rand = rng.standard_normal(3)
    T_once = apply_affine_reflection(x_rand, m_shared, P)
    T_twice = apply_affine_reflection(T_once, m_shared, P)
    assert float(np.linalg.norm(T_twice - x_rand)) < 1e-14
    assert float(np.linalg.norm(apply_affine_reflection(m_shared, m_shared, P) - m_shared)) < 1e-15
    assert float(np.linalg.norm(apply_affine_reflection(A_cal, m_shared, P) - B_cal)) < 1e-14
    neutral = m_shared + 7.0 * np.array([1.0, 0.0, 0.0])
    assert float(np.linalg.norm(apply_affine_reflection(neutral, m_shared, P) - neutral)) < 1e-14
    routed, idx = route_and_apply_affine_reflection(A_cal, mdl, renormalize_sphere=False)
    assert np.all(idx == 0) and float(np.linalg.norm(routed - B_cal)) < 1e-14


def test_wave14_thm5_contrastive_goldilocks_and_su2_lohe():
    # Exact Wave 14 Thm 5 Lean NonVacuity witness on S^3 ~= SU(2):
    # q_pos = [1, 0, 0, 0], q_err = [3/5, 4/5, 0, 0], c = 3/5, alpha = 1 in (9/25, 25/9)
    q_pos = np.array([1.0, 0.0, 0.0, 0.0])
    q_err = np.array([0.6, 0.8, 0.0, 0.0])
    c = 0.6
    m_unit = (q_pos + q_err) / np.linalg.norm(q_pos + q_err)

    # Uncurated alpha = -1 creates strict midpoint hallucination: E(m_unit) - E(q_pos) == -c(1-c)/2
    e_pos_unc = float(contrastive_basin_energy(q_pos, q_pos, q_err, alpha=-1.0))
    e_mid_unc = float(contrastive_basin_energy(m_unit, q_pos, q_err, alpha=-1.0))
    assert abs((e_mid_unc - e_pos_unc) - (-0.5 * c * (1.0 - c))) < 1e-14
    assert e_mid_unc < e_pos_unc

    # Goldilocks alpha = 1: E(q_pos) = -8/25 < 0 < +8/25 = E(q_err), gap = 16/25
    e_pos_g = float(contrastive_basin_energy(q_pos, q_pos, q_err, alpha=1.0))
    e_err_g = float(contrastive_basin_energy(q_err, q_pos, q_err, alpha=1.0))
    assert abs(e_pos_g - (-8.0 / 25.0)) < 1e-14
    assert abs(e_err_g - (8.0 / 25.0)) < 1e-14
    assert e_pos_g < 0.0 < e_err_g

    # Target-bias force at q_pos equals -alpha * c * sqrt(1 - c^2) along unit tangent from q_err to q_pos
    F_at_pos = contrastive_spherical_gradient_force(q_pos, q_pos, q_err, alpha=1.0)
    u_tan = np.array([0.0, -1.0, 0.0, 0.0])  # tangent at q_pos moving AWAY from q_err
    # Note: gradient descent pushes away from q_err -> dot(F_at_pos, u_tan) = +alpha * c * sqrt(1 - c^2)
    assert abs(float(np.dot(F_at_pos, u_tan)) - (1.0 * c * np.sqrt(1.0 - c * c))) < 1e-14

    # Relaxation from transverse perturbation near q_err escapes cleanly toward q_pos at alpha = 1
    z0 = q_err + 0.05 * np.array([0.0, 0.0, 1.0, 0.0]) + 0.05 * q_pos
    rel = contrastive_spherical_relaxation(z0, q_pos, q_err, alpha=1.0, step_size=0.2, n_steps=60)
    assert float(rel["cos_pos_final"]) > 0.90
    assert float(rel["E_final"]) < float(rel["E_init"])

    # P2-9 regression: 2D batch Armijo matches 1D mode with step halving to < 1e-13
    z0_b = np.vstack([z0, q_err + 0.03 * np.array([0.0, 0.0, 0.0, 1.0]) + 0.04 * q_pos])
    zp_b = np.vstack([q_pos, q_pos])
    ze_b = np.vstack([q_err, q_err])
    rel_b = contrastive_spherical_relaxation(z0_b, zp_b, ze_b, alpha=1.0, step_size=2.0, n_steps=40)
    for row_i in range(2):
        rel_1 = contrastive_spherical_relaxation(z0_b[row_i], zp_b[row_i], ze_b[row_i], alpha=1.0, step_size=2.0, n_steps=40)
        assert float(np.linalg.norm(rel_b["z_final"][row_i] - rel_1["z_final"])) < 1e-13
        assert float(rel_b["E_final"][row_i]) <= float(rel_b["E_init"][row_i]) + 1e-15


def test_wave14_p01_ema_parity_and_p28_sparse_cache_overflow_safety():
    from zero_nn.fiber_bundle_lm import rollout_causal_semantic_base
    from zero_nn.wave14_continuous_fiber import build_sparse_article_cache_rows

    # P0-1 regression: non-adaptive rollout_continuous_curve_with_pivots must match
    # v0.5.0 rollout_causal_semantic_base (unit weights) to float32 precision (< 1e-6)
    # and float64 manual equal-weight EMA to < 1e-14 (zero 200x first-token bias!).
    rng = np.random.default_rng(14099)
    V, d, eos = 80, 16, 79
    U = rng.standard_normal((V, d))
    U /= np.linalg.norm(U, axis=1, keepdims=True)
    U[eos] = 0.0
    blk1 = rng.integers(0, V - 1, size=25).tolist()
    blk2 = rng.integers(0, V - 1, size=20).tolist()
    articles = [[blk1, blk2]]
    sif_ones = np.ones(V, dtype=np.float32)
    _, _, _, _, B_v05 = rollout_causal_semantic_base(articles, U.astype(np.float32), sif_ones, decay_lambda=0.995)

    stream = np.array(blk1 + blk2 + [eos], dtype=np.int64)
    eval_pos = np.concatenate([np.arange(1, len(blk1) - 1), len(blk1) + np.arange(1, len(blk2) - 1)])
    cur = rollout_continuous_curve_with_pivots(stream, U, decay_lambda=0.995, eos_id=eos)
    max_diff_v05 = float(np.max(np.abs(cur["B_curve"][eval_pos].astype(np.float32) - B_v05)))
    assert max_diff_v05 < 1e-6, f"Expected parity with v0.5.0 rollout_causal_semantic_base, got {max_diff_v05}"

    # Verify exact float64 equal-weight EMA (token 0 weight == lam^k, NOT 200*lam^k!)
    s_ref = np.zeros(d, dtype=np.float64)
    for t_i, wid in enumerate(blk1):
        s_ref = 0.995 * s_ref + U[wid]
        b_ref = s_ref / np.linalg.norm(s_ref)
        assert float(np.linalg.norm(cur["B_curve"][t_i] - b_ref)) < 1e-14

    # P2-8 regression: 10,000-token article at aggressive decay=0.98 never overflows float32!
    long_stream = rng.integers(0, 50, size=10000, dtype=np.int64)
    ev_pos_long = np.array([10, 500, 4999, 9998], dtype=np.int64)
    rk, rv = build_sparse_article_cache_rows(long_stream, ev_pos_long, decay=0.98, eos_id=eos, dtype=np.float32)
    p_tgt, _ = rollout_article_unigram_cache_logprobs(
        long_stream, np.roll(long_stream, -1), vocab_size=V, decay=0.98, eos_id=eos
    )
    for idx_e, pos_e in enumerate(ev_pos_long):
        assert rk[idx_e] is not None and rv[idx_e] is not None
        assert np.all(np.isfinite(rv[idx_e]))
        assert abs(float(np.sum(rv[idx_e])) - 1.0) < 1e-5
        tgt_id = int(long_stream[pos_e + 1])
        hit = rk[idx_e] == tgt_id
        p_sparse = float(rv[idx_e][hit][0]) if np.any(hit) else 0.0
        assert abs(p_sparse - float(p_tgt[pos_e])) < 1e-6
