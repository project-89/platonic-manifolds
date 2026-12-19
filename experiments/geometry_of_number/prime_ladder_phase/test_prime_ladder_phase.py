"""Unit and physics-invariant regression tests for Experiment R-X14."""
import math
import numpy as np
import pytest

from experiments.geometry_of_number.prime_ladder_phase.physics import (
    ALPHA_EQ,
    AdelicEqParams,
    CompactEqParams,
    bessel_r0,
    clr_cost_exact,
    clr_cost_slope,
    degree_scaled_gd,
    k_star_exact,
    run_adelic_crystal,
    run_compact_so,
)
from experiments.geometry_of_number.prime_ladder_phase.score import (
    COLLAPSE_MAX_COS_THRESHOLD,
    apply_holm,
    is_collapsed,
    paired_inference,
)
from experiments.geometry_of_number.prime_ladder_phase.worlds import (
    ALL_PRODUCTION_SEEDS,
    DEV_SEEDS,
    assert_disjoint_splits,
    make_adelic_world,
    make_highdeg_z30_world,
    make_highdeg_z42_world,
    make_highdeg_z66_world,
    make_highdeg_z70_world,
)


def test_disjoint_seed_custody_and_counts():
    assert_disjoint_splits()
    assert len(ALL_PRODUCTION_SEEDS) == 193
    assert len(DEV_SEEDS) == 10


def test_world_dimensions_and_exact_edge_counts():
    w30 = make_highdeg_z30_world(790001)
    w42 = make_highdeg_z42_world(790001)
    w66 = make_highdeg_z66_world(790001)
    w70 = make_highdeg_z70_world(790001)
    wa = make_adelic_world(790001)

    assert (w30.N, w30.D_ambient, len(w30.obs_edges), int(np.sum(w30.is_lie)), len(w30.held_edges)) == (30, 8, 156, 31, 25)
    assert (w42.N, w42.D_ambient, len(w42.obs_edges), int(np.sum(w42.is_lie)), len(w42.held_edges)) == (42, 10, 225, 45, 30)
    assert (w66.N, w66.D_ambient, len(w66.obs_edges), int(np.sum(w66.is_lie)), len(w66.held_edges)) == (66, 14, 369, 74, 35)
    assert (w70.N, w70.D_ambient, len(w70.obs_edges), int(np.sum(w70.is_lie)), len(w70.held_edges)) == (70, 12, 394, 79, 35)
    assert (len(wa.sh_edges), int(np.sum(wa.sh_is_lie))) == (90, 18)
    assert (len(wa.ar_edges), int(np.sum(wa.ar_is_lie))) == (32, 6)
    assert (len(wa.fi_edges), int(np.sum(wa.fi_is_lie))) == (65, 13)


def test_exact_clr_resting_bond_and_degree_scaled_law():
    k_star = k_star_exact(5.0)
    assert abs(float(bessel_r0(np.array([k_star]))[0]) - 2.0 * k_star / 5.0) < 1e-12
    assert abs(float(clr_cost_slope(np.array([k_star]), 5.0)[0]) - 1.0) < 1e-12
    # Derivative of clr_cost_exact matches clr_cost_slope
    eps = 1e-6
    dc = (clr_cost_exact(np.array([k_star + eps]), 5.0)[0] - clr_cost_exact(np.array([k_star - eps]), 5.0)[0]) / (2 * eps)
    assert abs(dc - 1.0) < 1e-9
    # Exact N-invariance at matched d_bar (Z_42 vs Z_70 both have d_bar = 750/70 = 450/42)
    assert abs(degree_scaled_gd(42, 225, 5.0, ALPHA_EQ) - degree_scaled_gd(70, 375, 5.0, ALPHA_EQ)) < 1e-12


def test_compact_z66_and_z70_autonomous_first_law_and_invariants():
    for fn in (make_highdeg_z66_world, make_highdeg_z70_world):
        w = fn(790001)
        res = run_compact_so(
            w.N, w.M_op, w.D_ambient, w.obs_edges,
            CompactEqParams(steps=60, R_batch=2), mode="live_eq", seed=123, record_audit=True,
        )
        aud = res["audit"]
        assert aud["work_total"] == 0.0
        assert aud["min_dF_all"] >= -1e-6
        assert aud["K_min"] > 0.0
        assert aud["ortho_err"] <= 1e-11
        assert aud["det_err"] <= 1e-11
        assert aud["norm_err"] <= 1e-12
        assert aud["balance_err"] <= 1e-2


def test_adelic_coupled_first_law_short():
    w = make_adelic_world(790001)
    p = AdelicEqParams(steps=150, R_batch=2, T_cool=0.8, T_k_start=0.5, T_k_span=0.5)
    res = run_adelic_crystal(w.W, w.sh_edges, w.ar_edges, w.fi_edges, p, mode="live_adelic_eq", seed=456, record_audit=True)
    aud = res["audit"]
    assert aud["min_dF_post_cool"] >= -1e-6
    assert aud["K_min"] > 0.0
    assert aud["ortho_err"] <= 1e-11
    assert aud["det_err"] <= 1e-11
    assert aud["sl2_det_err"] <= 1e-12
    assert aud["balance_err"] <= 1e-2


def test_degenerate_safe_paired_inference_and_collapse_indicator():
    assert is_collapsed(0.95) == 1.0
    assert is_collapsed(0.9499) == 0.0
    assert COLLAPSE_MAX_COS_THRESHOLD == 0.95
    # All ties -> p_sign == 1.0
    t_tie = paired_inference([1.0, 1.0, 1.0], [1.0, 1.0, 1.0], "all_ties")
    assert t_tie["p_sign"] == 1.0 and t_tie["n_tie"] == 3
    # Binary McNemar collapse test (0/10 vs 10/10)
    t_col = paired_inference([0.0] * 10, [1.0] * 10, "col_mcnemar", higher_is_better=False)
    assert abs(t_col["p_sign"] - 0.5 ** 10) < 1e-15
    assert t_col["mean_diff"] == 1.0
    # Stratified bootstrap preserves exact mean and Holm is monotone
    h = apply_holm([t_tie, t_col])
    assert h[1]["p_holm"] <= h[0]["p_holm"]
    assert abs(h[1]["p_holm"] - 2.0 * (0.5 ** 10)) < 1e-15
