"""Fast unit, mathematical-identity, and regression tests for Experiment R-X13."""
import math
import numpy as np
import pytest

from experiments.geometry_of_number.prime_tower_equilibrium.physics import (
    ALPHA_EQ,
    AdelicEqParams,
    CompactEqParams,
    ConformalAnnealParams,
    SpawnProductParams,
    bessel_r0,
    clr_cost_exact,
    clr_cost_slope,
    degree_scaled_gd,
    eval_compact_observables,
    init_conformal_state,
    k_star_exact,
    random_so_batch,
    run_adelic_crystal,
    run_compact_so,
    run_conformal_sl2,
    run_spawn_product_to_full,
)
from experiments.geometry_of_number.prime_tower_equilibrium.run import (
    _eval_compact_preds,
    _roundtrip_npz,
    _unique_argmax,
    _unique_argmin,
)
from experiments.geometry_of_number.prime_tower_equilibrium.score import (
    apply_holm,
    evaluate_all_gates,
    paired_inference,
)
from experiments.geometry_of_number.prime_tower_equilibrium.worlds import (
    ALL_PRODUCTION_SEEDS,
    DEV_SEEDS,
    PRIOR_EXPERIMENT_SEEDS,
    assert_disjoint_splits,
    make_adelic_world,
    make_highdeg_z30_world,
    make_highdeg_z42_world,
    make_open_window_world,
    make_primorial30_world,
    make_spawn_z6_to_z30_world,
)


def test_disjoint_seed_custody():
    assert_disjoint_splits()
    assert len(ALL_PRODUCTION_SEEDS) == 137
    assert len(set(ALL_PRODUCTION_SEEDS)) == 137
    assert set(DEV_SEEDS).isdisjoint(ALL_PRODUCTION_SEEDS)
    assert set(PRIOR_EXPERIMENT_SEEDS).isdisjoint(ALL_PRODUCTION_SEEDS)


def test_bessel_clr_and_degree_scaled_law():
    r = 5.0
    ks = k_star_exact(r)
    lhs = float(bessel_r0(np.array([ks]))[0])
    rhs = 2.0 * ks / r
    assert abs(lhs - rhs) < 1e-13
    assert ks > 1.4 and ks < 1.55

    # Numerical derivative of exact CLR cost equals clr_cost_slope
    for k_val in (1e-5, 0.25, 1.0, ks, 3.0):
        eps = 1e-6
        d_num = (float(clr_cost_exact(np.array([k_val + eps]), r)[0]) -
                 float(clr_cost_exact(np.array([k_val - eps]), r)[0])) / (2.0 * eps)
        d_ana = float(clr_cost_slope(np.array([k_val]), r)[0])
        assert abs(d_num - d_ana) < 1e-9

    # Exact N-invariance at fixed average degree d_bar = 2E/N
    gd30 = degree_scaled_gd(30, 150, r, ALPHA_EQ)
    gd42 = degree_scaled_gd(42, 210, r, ALPHA_EQ)
    assert abs(gd30 - gd42) < 1e-14


def test_z42_so10_minimax_witness_matches_lean():
    th3 = 2.0 * math.pi / 3.0
    th7 = 2.0 * math.pi / 7.0
    s2 = math.sqrt(21.0 / 85.0)
    s3 = math.sqrt(28.0 / 85.0)
    s7 = math.sqrt(12.0 / 85.0)

    Q = np.zeros((42, 10), dtype=np.float64)
    for x in range(42):
        Q[x] = [
            s2 * ((-1.0) ** x),
            s3 * math.cos(x * th3), s3 * math.sin(x * th3),
            s7 * math.cos(x * th7), s7 * math.sin(x * th7),
            s7 * math.cos(2 * x * th7), s7 * math.sin(2 * x * th7),
            s7 * math.cos(3 * x * th7), s7 * math.sin(3 * x * th7),
            0.0,
        ]
    assert np.max(np.abs(np.linalg.norm(Q, axis=1) - 1.0)) < 1e-14
    G = Q @ Q.T
    np.fill_diagonal(G, -2.0)
    assert abs(float(np.max(G)) - 43.0 / 85.0) < 1e-14
    assert float(np.max(G)) < 4.0 / 5.0


def test_world_generators_and_unique_tie_breaking():
    w30 = make_highdeg_z30_world(DEV_SEEDS[0], frac_lie=0.25)
    w42 = make_highdeg_z42_world(DEV_SEEDS[0], frac_lie=0.25)
    assert w30.N == 30 and w30.M_op == 5 and w30.D_ambient == 8
    assert w42.N == 42 and w42.M_op == 5 and w42.D_ambient == 10
    assert w42.comp_ops == (3, 4)

    # Collapsed constant configuration must get 0.00% accuracy under strict unique argmax/argmin
    Q_col = np.zeros((30, 8), dtype=np.float64)
    Q_col[:, 0] = 1.0
    R_id = np.broadcast_to(np.eye(8)[None], (5, 8, 8)).copy()
    h, c, mc, hc = _eval_compact_preds(Q_col, R_id, w30.held_edges, w30.comp_edges, w30.comp_ops)
    assert h == 0.0 and c == 0.0 and abs(mc - 1.0) < 1e-14 and abs(hc - 1.0) < 1e-14
    assert _unique_argmax(np.array([1.0, 1.0, 0.5])) == -1
    assert _unique_argmin(np.array([0.0, 0.0, 1.0])) == -1


def test_autonomous_compact_first_law_and_npz_restore():
    w = make_primorial30_world(DEV_SEEDS[0], frac_lie=0.20)
    params = CompactEqParams(steps=120, R_batch=2, dt=0.02)
    res = run_compact_so(w.N, w.M_op, w.D_ambient, w.obs_edges, params, mode="live_eq", seed=123, record_audit=True)
    au = res["audit"]
    assert au["work_total"] == 0.0
    assert au["min_dF_all"] >= -1e-6
    assert au["K_min"] > 0.0
    assert au["ortho_err"] <= 1e-11
    assert au["det_err"] <= 1e-11
    assert au["norm_err"] <= 1e-12
    assert au["balance_err"] <= 1e-2

    snap = _roundtrip_npz({"Q": res["Q_all"], "R": res["R_all"], "K": res["K_all"]})
    rest = run_compact_so(
        w.N, w.M_op, w.D_ambient, w.obs_edges, CompactEqParams(steps=0, R_batch=2),
        mode="live_eq", init_Q=snap["Q"], init_R=snap["R"], init_K=snap["K"], renormalize_init=False,
    )
    assert np.array_equal(rest["Q_all"], res["Q_all"])
    assert np.array_equal(rest["R_all"], res["R_all"])
    assert np.array_equal(rest["K_all"], res["K_all"])
    assert np.array_equal(rest["F_all"], res["F_all"])


def test_adelic_coupled_first_law_factor_of_two_balance():
    w = make_adelic_world(DEV_SEEDS[0], frac_lie=0.25)
    # Short run spanning cooling + active CLR + post-cooling autonomous ascent
    params = AdelicEqParams(steps=300, dt=0.005, R_batch=2, T_cool=0.8, T_k_start=0.2, T_k_span=0.4)
    res = run_adelic_crystal(w.W, w.sh_edges, w.ar_edges, w.fi_edges, params, mode="live_adelic_eq", seed=77, record_audit=True)
    au = res["audit"]
    assert au["min_dF_post_cool"] >= -1e-6
    assert au["K_min"] > 0.0
    assert au["ortho_err"] <= 1e-11
    assert au["det_err"] <= 1e-11
    assert au["norm_err"] <= 1e-12
    assert au["sl2_det_err"] <= 1e-12
    assert au["balance_err"] <= 5e-3


def test_spawn_infonce_log5_law_and_pr_invariance():
    w = make_spawn_z6_to_z30_world(DEV_SEEDS[0])
    res6 = run_compact_so(6, 2, 4, w.edges6, CompactEqParams(steps=300, R_batch=2), mode="live_eq", seed=42)
    gd6 = degree_scaled_gd(6, len(w.edges6), 5.0, ALPHA_EQ)
    pr6, _, ex6 = eval_compact_observables(res6["Q"], beta=12.0, gd=gd6)
    Q_lift = res6["Q"][w.q_map]
    pr_l, _, ex_l = eval_compact_observables(Q_lift, beta=12.0, gd=gd6)
    assert abs(pr_l - pr6) <= 1e-12
    assert abs((ex_l - ex6) - (gd6 / 12.0) * math.log(5.0)) <= 1e-12


def test_paired_inference_degenerate_and_holm():
    # All ties
    r_tie = paired_inference([1.0] * 10, [1.0] * 10, "ties")
    assert r_tie["p_sign"] == 1.0 and r_tie["p_wilcoxon"] == 1.0 and r_tie["n_tie"] == 10
    # All wins
    r_win = paired_inference([2.0] * 10, [1.0] * 10, "wins")
    assert abs(r_win["p_sign"] - 0.5 ** 10) < 1e-12
    assert abs(r_win["p_wilcoxon"] - 0.5 ** 10) < 1e-12
    # Stratified bootstrap & Holm monotonicity
    r_s = paired_inference([1.0, 2.0, 1.5, 3.0], [0.0, 1.0, 1.0, 2.0], "strat", strata=[0, 0, 1, 1])
    assert r_s["ci95_lo"] > 0.0
    h = apply_holm([r_win, r_tie])
    assert h[0]["p_holm"] <= h[1]["p_holm"]
    with pytest.raises(ValueError):
        evaluate_all_gates({"gate1_compact": []})


def test_gate5_fork_frozen_controls_hold_k_exact():
    """Regression test: preserved_k_held and scrambled_k_held must hold K bit-identical while live_fork evolves K."""
    w = make_open_window_world(DEV_SEEDS[0], frac_lie=0.25)
    params = ConformalAnnealParams(steps=60, dt=0.01, R_batch=2, T_cool=0.2, T_k_start=0.05, T_k_span=0.1)
    rng = np.random.default_rng(777)
    st0 = init_conformal_state(rng, 2, w.W, w.M_op)
    K_init = rng.uniform(0.2, 1.2, size=(len(w.obs_edges),))
    K_scram = K_init[rng.permutation(len(K_init))]

    res_pres = run_conformal_sl2(w.W, w.M_op, w.obs_edges, params, mode="preserved_k_held", init_state=st0, init_K=K_init)
    res_scram = run_conformal_sl2(w.W, w.M_op, w.obs_edges, params, mode="scrambled_k_held", init_state=st0, init_K=K_scram)
    res_live = run_conformal_sl2(w.W, w.M_op, w.obs_edges, params, mode="live_fork", init_state=st0, init_K=K_init)

    assert np.array_equal(res_pres["K"], K_init)
    assert np.array_equal(res_scram["K"], K_scram)
    assert float(np.max(np.abs(res_live["K"] - K_init))) > 0.01
    assert not np.array_equal(res_pres["x"], res_live["x"])

