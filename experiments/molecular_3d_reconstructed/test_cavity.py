"""M3D-21 Unit Tests. Strictly outcome-blind mathematical, numerical, statistical, and cohort-seal verification."""

from fractions import Fraction
import numpy as np
from scipy.linalg import cho_factor, cho_solve

from .adapter import require
from .cavity_cohort import (build_m3d01_20_exclusion_universe,
                            derive_d1_hydration_balance,
                            derive_d2_properties, derive_d3_differences,
                            verify_cavity_inputs)
from .cavity_physics import (AMP_INIT, BUDGET, N_CHANNELS, N_CHEM,
                             REFINE_E_TOL, REFINE_X_TOL, SWITCH_CHECKPOINTS,
                             WEIGHTS, _gamma_only_rhs, _gamma_only_state,
                             build_split_10_channels, eval_projected_cavity,
                             eval_single_kernel_cavity, evolve_cavity_clr,
                             fit_kridge_loocv, fit_kta_static,
                             normalize_target_field, predict_cavity_readout,
                             predict_single_kernel_readout,
                             run_sham_trajectories)
from .cavity_summary import (ALPHA, TRAP_WEIGHTS, _d1_arm_losses,
                             _d2_brier_and_balacc, _evaluate_iut_gate,
                             _holm_adjust, _invalid_contrast, _seed_from_tag,
                             paired_group_diff_stats)
from .cavity_transfer import _align_and_score_coords, _gamma_matched_state
from .fullfield_transfer import fit_dual_target_chart


def _make_synthetic_channels(n=24, n_te=12, seed=42):
    rng = np.random.default_rng(seed)
    z_shared_tr = rng.standard_normal((n, 4))
    z_shared_te = rng.standard_normal((n_te, 4))
    b_tt = np.empty((N_CHEM, n, n), dtype=np.float64)
    b_qt = np.empty((N_CHEM, n_te, n), dtype=np.float64)
    for l in range(N_CHEM):
        d_extra = 4 + (l % 4)
        z_tr = np.hstack([z_shared_tr, 1.0 * rng.standard_normal((n, d_extra))])
        z_te = np.hstack([z_shared_te, 1.0 * rng.standard_normal((n_te, d_extra))])
        d = z_tr.shape[1]
        scale = 0.28 + 0.05 * l
        d2_tt = np.sum((z_tr[:, None, :] - z_tr[None, :, :]) ** 2, axis=2)
        d2_qt = np.sum((z_te[:, None, :] - z_tr[None, :, :]) ** 2, axis=2)
        k_tt = np.exp(-d2_tt / (2.0 * d * scale))
        k_tt = 0.5 * (k_tt + k_tt.T)
        np.fill_diagonal(k_tt, 1.0)
        k_qt = np.exp(-d2_qt / (2.0 * d * scale))
        b_tt[l] = k_tt
        b_qt[l] = k_qt
    return b_tt, b_qt


def test_projected_precision_and_explicit_loo():
    """Verify P = Q - (Q1)(Q1)^T / (1^T Q 1) matches explicit deleted-row refitted-intercept LOO to <= 1e-13."""
    b_tt, b_qt = _make_synthetic_channels(n=20, n_te=8, seed=101)
    rng = np.random.default_rng(102)
    x = np.array([0.65, 1.8, 0.7, 1.2, 0.9, 1.5, 0.8, 2.1, 0.5, 1.9, 2.1], dtype=np.float64)
    # Adjust x[0] so sum(WEIGHTS * x) == BUDGET
    x[0] = BUDGET - float(np.dot(WEIGHTS[1:], x[1:]))
    require(x[0] > 0.1, "Invalid synthetic x[0]")

    for d_out in (1, 5):
        y = rng.standard_normal((20, d_out)) + 7.5
        y_tilde, _ = normalize_target_field(y)
        st = eval_projected_cavity(x, b_tt, y_tilde, need_grad=True)
        require(st["ok"], "eval_projected_cavity failed")
        p_mat = st["P"]
        k_tt = st["K"]
        n = 20

        # Check P * 1 = 0, P M P = P, P_ii > 0
        m_mat = k_tt + x[0] * np.eye(n)
        require(float(np.max(np.abs(p_mat @ np.ones(n)))) < 1e-13, "P 1 != 0")
        require(float(np.max(np.abs(p_mat @ m_mat @ p_mat - p_mat))) < 1e-12, "P M P != P")
        require(st["d_min"] > 0.0, "Nonpositive P_ii")

        # Explicit deleted-row refitted-intercept LOO residual for every i = 0..n-1
        loo_sq = []
        for i in range(n):
            keep = [j for j in range(n) if j != i]
            k_sub = k_tt[np.ix_(keep, keep)]
            k_i = k_tt[i : i + 1, keep]
            y_sub = y_tilde[keep]
            pred_i, _, _ = predict_single_kernel_readout(k_sub, k_i, x[0], y_sub)
            res_explicit = y_tilde[i] - pred_i[0]
            res_cavity = (p_mat @ y_tilde)[i] / p_mat[i, i]
            err = float(np.max(np.abs(res_explicit - res_cavity)))
            require(err < 1e-12, f"Explicit LOO residual mismatch at i={i}: {err}")
            loo_sq.append(float(np.sum(res_explicit ** 2)))
        e_explicit = -0.5 * float(np.mean(loo_sq))
        require(abs(e_explicit - st["E"]) < 1e-13, f"E_cav vs explicit LOO MSE mismatch: {abs(e_explicit - st['E'])}")

        # Exact parity between y_tilde path and G_Y path
        g_y = y_tilde @ y_tilde.T
        st_g = eval_projected_cavity(x, b_tt, y_tilde, g_y=g_y, need_grad=True)
        require(abs(st_g["E"] - st["E"]) < 1e-14, "G_Y path E mismatch")
        require(float(np.max(np.abs(st_g["c"] - st["c"]))) < 1e-13, "G_Y path gradient mismatch")

        # Exact readout parity: shift invariance of P*Y and exact intercept reconstruction
        pred_1, _, _ = predict_cavity_readout(x, b_tt, b_qt, y)
        pred_2, _, _ = predict_cavity_readout(x, b_tt, b_qt, y + 123.45)
        require(float(np.max(np.abs((pred_2 - 123.45) - pred_1))) < 1e-11, "Intercept shift equivariance failed")


def test_gradient_euler_symmetries_and_nonconcavity():
    """Verify 11-channel gradient vs central FD, Euler identity, scale & O(D) invariance, and 3x3 non-concavity."""
    b_tt, _ = _make_synthetic_channels(n=18, n_te=6, seed=201)
    rng = np.random.default_rng(202)
    y = rng.standard_normal((18, 4))
    y_tilde, _ = normalize_target_field(y)
    x = np.array([0.85, 1.3, 0.9, 1.1, 1.4, 0.7, 1.2, 0.8, 1.6, 1.0, 1.5], dtype=np.float64)
    x[0] = BUDGET - float(np.dot(WEIGHTS[1:], x[1:]))

    st = eval_projected_cavity(x, b_tt, y_tilde, need_grad=True)
    require(st["ok"], "eval failed")

    # 1. Exact weighted Euler identity sum a_l x_l c_l == 0
    require(abs(st["euler_res"]) < 1e-13, f"Euler residual too large: {st['euler_res']}")

    # 2. Central finite difference on all 11 channels
    eps = 1e-6
    for l in range(N_CHANNELS):
        xp = x.copy()
        xm = x.copy()
        xp[l] += eps
        xm[l] -= eps
        ep = eval_projected_cavity(xp, b_tt, y_tilde, need_grad=False)["E"]
        em = eval_projected_cavity(xm, b_tt, y_tilde, need_grad=False)["E"]
        fd = (ep - em) / (2.0 * eps * WEIGHTS[l])
        err = abs(fd - st["c"][l])
        require(err < 1e-8, f"Gradient FD mismatch on channel {l}: analytic={st['c'][l]}, fd={fd}, err={err}")

    # 3. Exact scale invariance E(s M, Y) == E(M, Y) and O(D) invariance E(M, Y O) == E(M, Y)
    st_s = eval_projected_cavity(3.7 * x, b_tt, y_tilde, need_grad=False)
    require(abs(st_s["E"] - st["E"]) < 1e-13, "Scale invariance violated")
    q_orth, _ = np.linalg.qr(rng.standard_normal((4, 4)))
    y_rot, _ = normalize_target_field(y @ q_orth)
    st_o = eval_projected_cavity(x, b_tt, y_rot, need_grad=False)
    require(abs(st_o["E"] - st["E"]) < 1e-13, "O(D) invariance violated")

    # 4. Exact 3x3 non-concavity counterexample matching Lean Theorem 9
    b3 = np.array([[1.0, 0.5, 0.0], [0.5, 1.0, 0.5], [0.0, 0.5, 1.0]], dtype=np.float64)
    y3 = np.array([[1.0], [0.0], [-1.0]], dtype=np.float64)
    y3_t, _ = normalize_target_field(y3)

    def ecav_path(t):
        # M(t) = t B + (2 - t) I = t * (B + ((2 - t)/t) I) -> same E_cav as single kernel B at lam = (2 - t)/t
        _, e = eval_single_kernel_cavity(b3, (2.0 - t) / t, y3_t)
        return e

    e_lo, e_mid, e_hi = ecav_path(0.5), ecav_path(1.0), ecav_path(1.5)
    # Exact closed form for normalized Y = sqrt(3/2)*(1,0,-1): -2 * ((3 - t)/(4 - t))^2
    for t_val, e_val in ((0.5, e_lo), (1.0, e_mid), (1.5, e_hi)):
        exact = -2.0 * ((3.0 - t_val) / (4.0 - t_val)) ** 2
        require(abs(e_val - exact) < 1e-13, f"3x3 closed form mismatch at t={t_val}: {e_val} vs {exact}")
    require(e_mid < 0.5 * (e_lo + e_hi) - 1e-3, "3x3 non-concavity violation failed")


def test_gamma_only_and_certified_flows():
    """Verify cav_gamma_only restricted derivative, certified ODE flows, shadow, sham, KTA, and LOO-CV ridge."""
    b_tt, b_qt = _make_synthetic_channels(n=28, n_te=10, seed=301)
    rng = np.random.default_rng(302)
    # Construct realistic noisy structured target (interior optimal regularization & interior shadow at T=256)
    ev, vec = np.linalg.eigh(b_tt[2])
    y_tr = 0.5 * (vec[:, -3:] @ np.array([1.0, -0.5, 0.3])) + 1.5 * rng.standard_normal(28)
    y_tilde, _ = normalize_target_field(y_tr)

    # Check cav_gamma_only derivative against numerical derivative d/du E(x(u)) for BOTH uniform & non-uniform p
    for p_fix in (
        np.full(N_CHEM, 1.0 / N_CHEM, dtype=np.float64),
        np.array([0.30, 0.05, 0.25, 0.05, 0.05, 0.05, 0.05, 0.10, 0.05, 0.05], dtype=np.float64),
    ):
        u0 = 0.72
        x0 = _gamma_only_state(u0, p_fix)
        st = eval_projected_cavity(x0, b_tt, y_tilde, need_grad=True)
        du_analytic = _gamma_only_rhs(u0, st["c"], p_fix)
        eps = 1e-6
        ep = eval_projected_cavity(_gamma_only_state(u0 + eps, p_fix), b_tt, y_tilde, need_grad=False)["E"]
        em = eval_projected_cavity(_gamma_only_state(u0 - eps, p_fix), b_tt, y_tilde, need_grad=False)["E"]
        dE_du_num = (ep - em) / (2.0 * eps)
        dE_du_exact = float(st["c"][0] - np.dot(p_fix, st["c"][1:]))
        require(abs(dE_du_num - dE_du_exact) < 1e-7, f"gamma_only dE/du mismatch: {dE_du_num} vs {dE_du_exact}")
        # Ascent sign matches dE/du
        require(du_analytic * dE_du_exact >= 0.0, "gamma_only ascent sign mismatch")

    # Run all certified modes with refinement
    for mode in ("live", "gamma_only", "mix_only", "shadow"):
        traj = evolve_cavity_clr(b_tt, y_tr, mode=mode, refine=True, checkpoints=SWITCH_CHECKPOINTS)
        require(traj["certified"], f"Mode {mode} failed certification: {traj.get('fail_reason')}")
        require(traj["max_budget_err"] <= 1e-11, f"Mode {mode} budget drift: {traj['max_budget_err']}")
        require(traj["min_amp"] > 1e-10, f"Mode {mode} non-interior amp: {traj['min_amp']}")
        require(traj["min_pot_step"] >= -1e-12, f"Mode {mode} monotone violation: {traj['min_pot_step']}")
        require(set(traj["checkpoints"].keys()) == set(SWITCH_CHECKPOINTS), f"Missing checkpoints in {mode}")
        if mode == "live":
            live_traj = traj

    # Verify extreme-drive shadow vertex collapse honestly returns certified=False AND refine_checked=False
    y_extreme = (vec[:, -1] * 3.0) + 0.05 * rng.standard_normal(28)
    sh_extreme = evolve_cavity_clr(b_tt, y_extreme, mode="shadow", refine=True)
    require((not sh_extreme["certified"]) and (not sh_extreme["refine_checked"]),
            "Expected extreme-drive shadow collapse to fail interior certification honestly without refinement")

    # Verify gamma_matched exact terminal lambda parity
    x_gm = _gamma_matched_state(live_traj["x_end"])
    lam_gm = x_gm[0] / (BUDGET - x_gm[0])
    require(abs(lam_gm - live_traj["lambda_end"]) < 1e-14, "gamma_matched lambda mismatch")

    # Verify sham trajectories run full 512-step refinement certification (P1 regression check)
    shams = run_sham_trajectories(b_tt, y_tr, seed=303, n_shams=4, refine=True)
    for k, s in enumerate(shams):
        require(
            s["certified"]
            and s["refine_checked"]
            and s["refine_dx_inf"] is not None
            and s["refine_dx_inf"] <= REFINE_X_TOL
            and s["refine_dE"] is not None
            and s["refine_dE"] <= REFINE_E_TOL,
            f"Sham {k} failed refinement certification check: {s}",
        )

    # Verify fit_kridge_loocv beats dense 1,001-pt grid on uniform kernel AND handles rank-deficient PSD kernels cleanly
    k_unif = np.mean(b_tt, axis=0)
    kr = fit_kridge_loocv(k_unif, y_tr)
    dense_logs = np.linspace(-6.0, 6.0, 1001)
    dense_min = min(eval_single_kernel_cavity(k_unif, 10.0 ** lg, y_tilde)[0] for lg in dense_logs)
    require(kr["press"] <= dense_min + 1e-10, f"fit_kridge_loocv missed dense min: {kr['press']} > {dense_min}")

    # Rank-deficient kernel regression test (P2 #5): rank-1 PSD kernel + zero kernel
    v_r1 = rng.standard_normal((28, 1))
    k_rank1 = v_r1 @ v_r1.T
    kr_r1 = fit_kridge_loocv(k_rank1, y_tr)
    require(np.isfinite(kr_r1["lam"]) and np.isfinite(kr_r1["press"]), "fit_kridge_loocv failed on rank-1 PSD kernel")
    kr_zero = fit_kridge_loocv(np.zeros((28, 28), dtype=np.float64), y_tr)
    require(abs(kr_zero["log10_lam"]) < 1e-12, f"Zero kernel should tie-break to lam=1, got {kr_zero['log10_lam']}")

    # Verify fit_kta_static returns valid simplex weights and finite lambda
    kta = fit_kta_static(b_tt, b_qt, y_tr)
    require(abs(float(np.sum(kta["p"])) - 1.0) < 1e-12 and np.all(kta["p"] >= 0.0), "Invalid KTA simplex")


def test_statistical_exactness_and_sham_non_ensembling():
    """Verify exact rational sign-flip parity, trapezoidal integration, Brier clipping, and non-ensembled sham loss."""
    # 1. Exact rational Fraction check on paired_group_diff_stats (with exact tie cases)
    diffs = np.array([1.25, -0.5, 0.75, 0.0, 1.5, -0.25, 0.5, 0.75], dtype=np.float64)
    weights = np.array([2.0, 1.0, 3.0, 1.0, 2.0, 1.0, 2.0, 4.0], dtype=np.float64)
    tag = "unit_exact_check"
    flips = 2000
    st = paired_group_diff_stats(diffs, weights=weights, tag=tag, flips=flips, boot=500)

    rng_f = np.random.default_rng(_seed_from_tag(f"m3d21:flip:{tag}"))
    bits = rng_f.integers(0, 2, size=(flips, len(diffs)), dtype=np.int8)
    w_q = [Fraction(int(v), int(np.sum(weights))) for v in weights]
    d_q = [Fraction(str(v)) for v in diffs]
    wd_q = [wi * di for wi, di in zip(w_q, d_q)]
    obs_q = sum(wd_q)
    exceed_q = 0
    for row in bits:
        val_q = sum((1 if int(b) == 1 else -1) * wdi for b, wdi in zip(row, wd_q))
        if val_q >= obs_q:
            exceed_q += 1
    p_exact = (1 + exceed_q) / (flips + 1)
    require(abs(st["p_one_sided"] - p_exact) < 1e-15 and st["n_exceed"] == exceed_q,
            f"Sign-flip exact rational mismatch: {st['p_one_sided']} vs {p_exact}")

    # 2. Trapezoidal weights integrate linear function identically over {0, 64, 128, 192, 256}
    ts = np.array(SWITCH_CHECKPOINTS, dtype=np.float64)
    f_lin = 3.5 + 0.02 * ts
    trap_val = float(np.dot(TRAP_WEIGHTS, f_lin))
    exact_avg = float(3.5 + 0.02 * 128.0)
    require(abs(trap_val - exact_avg) < 1e-14, "Trapezoidal weights exact linear check failed")

    # 3. Verify cav_sham averages per-trajectory loss rather than ensembling predictions!
    y = np.array([0.0, 1.0], dtype=np.float64)
    # Two sham trajectories with opposing errors: +2 and -2 around y -> ensemble mean has 0 error, mean loss is 2.0!
    shams = [y + 2.0, y - 2.0]
    losses_d1 = _d1_arm_losses(dict(preds=dict(cav_live=y.tolist()), pred_shams=[s.tolist() for s in shams]), y)
    require(np.allclose(losses_d1["cav_sham"], [2.0, 2.0]), f"D1 sham illegally ensembled predictions: {losses_d1['cav_sham']}")

    # D2 Brier clipping check: prediction 1.5 on y=1 clips to 1.0 (Brier 0.0), -0.5 on y=0 clips to 0.0 (Brier 0.0)
    d2_sc, d2_br = _d2_brier_and_balacc(dict(
        y_te=[1.0, 0.0],
        te_groups=[0, 1],
        preds={a: [1.5, -0.5] for a in ("cav_live", "frozen_unif", "cav_gamma_only", "cav_gamma_matched",
                                        "cav_shadow", "kta_static", "kridge_loocv", "cav_mix_only")},
        pred_shams=[[1.0, 1.0], [0.0, 0.0]],
    ))
    require(d2_sc["cav_live"]["comp_brier"] == 0.0 and d2_sc["cav_live"]["unclipped_mse"] == 0.25,
            "D2 Brier clipping / unclipped MSE check failed")
    require(abs(d2_sc["cav_sham"]["comp_brier"] - 0.5) < 1e-14,
            f"D2 sham illegally ensembled predictions: {d2_sc['cav_sham']['comp_brier']}")

    # 4. Holm-5 adjustment sanity, inclusive exact-boundary convention (<= ALPHA), & invalid comparator invalidation
    hp = _holm_adjust([0.005, 0.015, 0.04, 0.20, 0.50])
    require(np.allclose(hp, [0.025, 0.06, 0.12, 0.40, 0.50]), f"Holm-5 mismatch: {hp}")
    hp_edge = _holm_adjust([0.01000, 0.50, 0.60, 0.70, 0.80])
    require(abs(hp_edge[0] - ALPHA) < 1e-15 and (hp_edge[0] <= ALPHA),
            f"Inclusive Holm-5 exact boundary check failed: {hp_edge[0]}")
    g_edge = _evaluate_iut_gate("test_edge", {"c1": dict(invalid=False, delta=0.1, p_one_sided=ALPHA)})
    require(g_edge["n_raw_sig"] == 1, "Inclusive raw significance boundary check failed")
    g_inv = _evaluate_iut_gate("test_inv", {"ok": dict(invalid=False, delta=1.0, p_one_sided=0.001),
                                            "bad": _invalid_contrast("bad")})
    require(g_inv["invalid"] and g_inv["max_p_raw"] == 1.0 and g_inv["min_delta"] is None,
            "Invalid comparator failed to invalidate IUT gate")

    # 5. Rank-deficient source coordinate graceful invalidation check (_align_and_score_coords)
    rng_rk = np.random.default_rng(777)
    y_tr_rk = rng_rk.standard_normal((24, 16))
    y_te_rk = rng_rk.standard_normal((10, 16))
    chart_rk = fit_dual_target_chart(y_tr_rk, y_te_rk, dim=8, post_proj_unit=False)
    low_tr = rng_rk.standard_normal((24, 4)) @ rng_rk.standard_normal((4, 12))
    low_te = rng_rk.standard_normal((10, 4)) @ rng_rk.standard_normal((4, 12))
    full_tr = rng_rk.standard_normal((24, 12))
    full_te = rng_rk.standard_normal((10, 12))
    sc_rk, _, _, _, rks = _align_and_score_coords(
        {"full_arm": (full_tr, full_te), "low_rank_arm": (low_tr, low_te)}, [], {}, chart_rk, width=8
    )
    require(sc_rk["full_arm"] is not None and sc_rk["low_rank_arm"] is None and rks["low_rank_arm"] == 4,
            f"Rank-deficient graceful invalidation failed: rks={rks}")


def test_cohort_seals_and_outcome_blind_geometry():
    """Verify all 25 input digests, 3,751 exclusion universe, all 19 Astra Stage-1 seals, PSD channels, and chart ranks."""
    verify_cavity_inputs()
    excl, _ = build_m3d01_20_exclusion_universe()
    d1 = derive_d1_hydration_balance(excl)
    d2 = derive_d2_properties(excl, d1["ik14_all"])
    d3 = derive_d3_differences(excl, d1["ik14_all"], d2["ik14_all"])

    # Verify PSD 10-channel construction on all 3 primary splits (strictly outcome-blind!)
    b1_tt, _, _ = build_split_10_channels(d1["raw_10"], d1["tr"], d1["te"])
    b2_tt, _, _ = build_split_10_channels(d2["raw_10"], d2["tr"], d2["te"])
    b3_tt, _, _ = build_split_10_channels(d3["raw_10"], d3["tr"], d3["te"])
    require(b1_tt.shape == (10, 110, 110) and b2_tt.shape == (10, 91, 91) and b3_tt.shape == (10, 499, 499),
            "Unexpected 10-channel split shapes")

    # Verify reference-only target chart ranks satisfy widths (32 on D2 lang, 256 on D3 primary) WITHOUT scoring!
    cq2 = fit_dual_target_chart(d2["qwen"][d2["tr"]], d2["qwen"][d2["te"]], dim=32, post_proj_unit=False)
    cz2 = fit_dual_target_chart(d2["zeronn"][d2["tr"]], d2["zeronn"][d2["te"]], dim=32, post_proj_unit=True)
    require(cq2["rank"] >= 32 and cz2["rank"] >= 32, f"Insufficient D2 lang chart rank: q={cq2['rank']}, z={cz2['rank']}")

    cq3 = fit_dual_target_chart(d3["qwen"][d3["tr"]], d3["qwen"][d3["te"]], dim=256, post_proj_unit=False)
    cz3 = fit_dual_target_chart(d3["zeronn"][d3["tr"]], d3["zeronn"][d3["te"]], dim=256, post_proj_unit=True)
    require(cq3["rank"] >= 256 and cz3["rank"] >= 256, f"Insufficient D3 target chart rank: q={cq3['rank']}, z={cz3['rank']}")


def run_all_tests():
    tests = [
        ("projected_precision_and_explicit_loo", test_projected_precision_and_explicit_loo),
        ("gradient_euler_symmetries_and_nonconcavity", test_gradient_euler_symmetries_and_nonconcavity),
        ("gamma_only_and_certified_flows", test_gamma_only_and_certified_flows),
        ("statistical_exactness_and_sham_non_ensembling", test_statistical_exactness_and_sham_non_ensembling),
        ("cohort_seals_and_outcome_blind_geometry", test_cohort_seals_and_outcome_blind_geometry),
    ]
    for name, fn in tests:
        fn()
        print(f"[PASS] {name}", flush=True)
    print(f"ALL {len(tests)}/{len(tests)} M3D-21 UNIT TESTS PASSED", flush=True)


if __name__ == "__main__":
    run_all_tests()
