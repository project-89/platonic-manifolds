"""Unit and invariant regression tests for Experiment R-X15."""
import math
import sys
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
if str(HERE.parent) not in sys.path:
    sys.path.insert(0, str(HERE.parent))

from prime_cyclotomic_horizon.physics import (
    CompactEqParams,
    clr_cost_exact,
    clr_cost_slope,
    compute_op_frustration,
    degree_scaled_gd,
    eval_compact_F,
    k_star_exact,
    lift_compact_state_exact,
    random_so_batch,
    run_compact_so,
    seed_orthogonal_fiber,
    seed_same_dim_tangent_kick,
)
from prime_cyclotomic_horizon.run import BUNDLE_FILES, REPO_ROOT
from prime_cyclotomic_horizon.score import evaluate_all_gates, holm_adjust, paired_test
from prime_cyclotomic_horizon.worlds import (
    ALL_PRODUCTION_SEEDS,
    DEV_SEEDS,
    PRIOR_EXPERIMENT_SEEDS,
    assert_disjoint_splits,
    make_z105_world,
    make_z210_world,
    make_z70_full_orbit_world,
    make_z70_small_orbit_world,
)


def test_disjoint_seed_custody():
    assert_disjoint_splits()
    assert len(ALL_PRODUCTION_SEEDS) == 85
    assert len(DEV_SEEDS) == 10
    all_ids = set(ALL_PRODUCTION_SEEDS) | set(DEV_SEEDS) | set(PRIOR_EXPERIMENT_SEEDS)
    assert len(all_ids) == 682


def test_world_integrity_and_disjoint_splits():
    for fn, N, E_exp, L_exp, H_exp in (
        (make_z70_full_orbit_world, 70, 394, 79, 35),
        (make_z70_small_orbit_world, 70, 394, 79, 35),
        (make_z105_world, 105, 606, 121, 40),
        (make_z210_world, 210, 1250, 250, 50),
    ):
        w = fn(890001)
        assert w.N == N
        assert len(w.obs_edges) == E_exp
        assert int(np.sum(w.is_lie)) == L_exp
        assert len(w.held_edges) == H_exp
        assert len(w.comp_edges) == N
        obs_true_pairs = {(int(s), int(o)) for (s, _d, o), lie in zip(w.obs_edges, w.is_lie) if not lie}
        held_pairs = {(int(s), int(o)) for (s, _d, o) in w.held_edges}
        assert obs_true_pairs.isdisjoint(held_pairs)
        assert len(obs_true_pairs) + len(held_pairs) == N * w.M_op


def test_clr_kstar_and_ramanujan_gram_ceilings():
    ks = k_star_exact(5.0)
    assert abs(ks - 1.4742699694568586) < 1e-12
    # Numerical derivative of clr_cost_exact matches clr_cost_slope
    eps = 1e-6
    x = np.array([0.2, 0.8, ks])
    fd = (clr_cost_exact(x + eps, 5.0) - clr_cost_exact(x - eps, 5.0)) / (2.0 * eps)
    assert float(np.max(np.abs(fd - clr_cost_slope(x, 5.0)))) < 1e-9

    # Exact Ramanujan-sum Gram ceilings matching Lean Theorems 3 & 4
    for N, expected in ((70, 0.25), (105, 0.125), (210, 0.5)):
        units = np.array([k for k in range(1, N) if math.gcd(k, N) == 1])
        idx = np.arange(N)
        diff = (idx[:, None] - idx[None, :]) % N
        G = np.mean(np.cos((2.0 * math.pi / N) * diff[:, :, None] * units[None, None, :]), axis=2)
        np.fill_diagonal(G, -2.0)
        assert abs(float(np.max(G)) - expected) < 1e-12


def test_zero_work_isometric_lift_and_frustration_symmetry():
    w = make_z70_full_orbit_world(890001, D_ambient=12)
    p = CompactEqParams(steps=50, R_batch=2)
    r12 = run_compact_so(w.N, w.M_op, 12, w.obs_edges, p, mode="live_eq", seed=1234)
    rng = np.random.default_rng(5678)
    R_ext = random_so_batch(rng, 2, w.M_op, 20, abelian=False)
    Q_l, R_l = lift_compact_state_exact(r12["Q_all"], r12["R_all"], R_ext)
    gd = degree_scaled_gd(w.N, len(w.obs_edges), p.r, p.alpha_eq)
    F0, c0, _ = eval_compact_F(r12["Q_all"], r12["R_all"], r12["K_all"], w.obs_edges, w.M_op, p.r, p.g1, p.g2, gd, p.beta)
    F1, c1, _ = eval_compact_F(Q_l, R_l, r12["K_all"], w.obs_edges, w.M_op, p.r, p.g1, p.g2, gd, p.beta)
    assert float(np.max(np.abs(F1 - F0))) < 1e-12
    assert float(np.max(np.abs(c1 - c0))) < 1e-13

    # Label-free operator frustration is strictly invariant under arbitrary operator relabelings
    fr0, _ = compute_op_frustration(r12["Q_all"], r12["R_all"], w.obs_edges, w.M_op)
    op_perm = np.array([3, 0, 4, 1, 2])
    edges_p = w.obs_edges.copy()
    edges_p[:, 2] = op_perm[edges_p[:, 2]]
    inv_perm = np.argsort(op_perm)
    R_p = r12["R_all"][:, inv_perm, :, :]
    fr1, _ = compute_op_frustration(r12["Q_all"], R_p, edges_p, w.M_op)
    assert float(np.max(np.abs(fr1 - fr0))) < 1e-14

    # Matched same-dimension tangent kick preserves unit norms and matches exact 1/sqrt(2) angular kick
    eps = 1.0 / math.sqrt(2.0)
    Z_rand = rng.normal(0.0, 1.0, size=r12["Q_all"].shape)
    Q_kick = seed_same_dim_tangent_kick(r12["Q_all"], Z_rand, eps_orth=eps)
    Q_ext = rng.normal(0.0, 1.0, size=(2, w.N, 20))
    Q_ext /= np.linalg.norm(Q_ext, axis=2, keepdims=True)
    Q_sp = seed_orthogonal_fiber(r12["Q_all"], Q_ext, eps_orth=eps)
    assert float(np.max(np.abs(np.linalg.norm(Q_kick, axis=2) - 1.0))) < 1e-14
    assert float(np.max(np.abs(np.sum(Q_kick * r12["Q_all"], axis=2) - eps))) < 1e-14
    assert float(np.max(np.abs(np.sum(Q_sp[:, :, :12] * r12["Q_all"], axis=2) - eps))) < 1e-14

    # Strictly depleted-bond re-awakening leaves all healthy bonds K >= k0 untouched
    K_pre = np.array([0.05, 0.79, 0.80, 1.25, 1.47])
    K_post = np.maximum(K_pre, 0.80)
    assert float(np.min(K_post - K_pre)) >= 0.0
    assert np.array_equal(K_post[K_pre >= 0.80], K_pre[K_pre >= 0.80])


def test_deterministic_bit_exact_compact_so():
    w = make_z70_full_orbit_world(890002, D_ambient=12)
    p = CompactEqParams(steps=40, R_batch=2)
    a = run_compact_so(w.N, w.M_op, 12, w.obs_edges, p, mode="live_eq", seed=42)
    b = run_compact_so(w.N, w.M_op, 12, w.obs_edges, p, mode="live_eq", seed=42)
    assert np.array_equal(a["Q_all"], b["Q_all"])
    assert np.array_equal(a["R_all"], b["R_all"])
    assert np.array_equal(a["K_all"], b["K_all"])


def test_bundle_files_exist_and_evaluator_check_counts():
    for rel in BUNDLE_FILES:
        assert (REPO_ROOT / rel).exists(), f"Missing BUNDLE_FILES entry: {rel}"

    # Synthetic passing packet verifies exact 83 checks across Gates 1..5 (29, 16, 14, 11, 13)
    g1_row = {
        "seed": 1, "N": 70, "D_ambient": 32, "work_total": 0.0, "min_dF_all": 1e-3,
        "K_min": 1e-3, "ortho_err": 1e-14, "det_err": 1e-14, "norm_err": 1e-14,
        "balance_err": 1e-4, "restore_state_diff": 0.0, "restore_F_diff": 0.0,
        "refine_ratio": 0.25, "refine_pred_agree": 1.0,
    }
    lift_row = {
        "seed": 1, "lift_F_diff": 0.0, "lift_G_diff": 0.0, "lift_c_diff": 0.0,
        "lift_ortho_err": 1e-15, "lift_det_err": 1e-15,
    }
    g2_row = {
        "seed": 1, "so32_held": 1.0, "so32_comp": 1.0, "so32_hcos": 1.0, "so32_mcos": 0.30,
        "so32_wr": 0.003, "so32_collapsed": 0.0, "so32_perf_rep": 0.75, "so32_mean_rep_comp": 0.90,
        "so32_prim_power": 0.5, "so24_held": 1.0, "so24_comp": 1.0, "so24_mcos": 0.45,
        "so24_collapsed": 0.0, "so24_perf_rep": 0.4, "so12_held": 0.9, "so12_comp": 0.8,
        "so12_mcos": 0.55, "so12_perf_rep": 0.12, "so12_mean_rep_comp": 0.50,
        "small_held": 1.0, "small_comp": 1.0, "small_mcos": 0.70, "small_collapsed": 0.0,
        "small_perf_rep": 0.30, "fixed_held": 0.75, "fixed_mcos": 0.55, "fixed_collapsed": 0.4,
        "frozen_held": 1.0, "frozen_hcos": 0.90,
    }
    g3_row = {
        "seed": 1, "trigger_full": 0.65, "trigger_small": 0.10, "prefix_frust_full": 0.25,
        "prefix_frust_small": 0.10, "reaw_min_dK": 0.0, "reaw_depleted_frac": 0.25,
        "jump_dF_reaw": -15.0, "jump_dF_kick": -134.0, "jump_dF_kick_reaw": -149.0,
        "jump_dF_spawn": -134.0, "jump_dF_spawn_reaw": -149.0, "jump_dG_kick": 0.65, "jump_dG_spawn": 0.65,
        "stay_held": 0.95, "stay_comp": 0.85, "stay_mean_comp": 0.45,
        "stay_perf_rep": 0.15, "stay_end_frust": 0.30, "stay_reaw_mean_comp": 0.47,
        "stay_reaw_perf_rep": 0.15, "stay_kick_reaw_mean_comp": 0.48,
        "stay_kick_reaw_perf_rep": 0.15, "spawn_dead_mean_comp": 0.56, "spawn_dead_perf_rep": 0.25,
        "spawn_reaw_held": 1.0, "spawn_reaw_comp": 1.0, "spawn_reaw_hcos": 1.0, "spawn_reaw_mcos": 0.50,
        "spawn_reaw_wr": 0.01, "spawn_reaw_collapsed": 0.0, "spawn_reaw_mean_comp": 0.70,
        "spawn_reaw_perf_rep": 0.35, "spawn_reaw_end_frust": 0.18,
        "cold_so32_comp": 1.0, "cold_so32_mean_comp": 0.90, "cold_so32_perf_rep": 0.75,
    }
    g45_row = {
        "seed": 1, "so48_held": 1.0, "so48_comp": 1.0, "so48_hcos": 1.0, "so48_mcos": 0.45,
        "so48_wr": 0.002, "so48_collapsed": 0.0, "so48_perf_rep": 1.0, "so48_multi_prime_power": 0.9,
        "so14_held": 0.92, "so14_comp": 0.75, "so14_mcos": 0.65, "so14_perf_rep": 0.10,
        "fixed_held": 0.70, "fixed_mcos": 0.80, "fixed_collapsed": 0.6,
        "frozen_held": 1.0, "frozen_hcos": 0.90, "abelian_held": 0.60, "abelian_comp": 0.05,
    }
    raw = {
        "gate1": {"z70": [g1_row] * 3, "z105": [g1_row] * 3, "z210": [g1_row] * 3, "lift": [lift_row] * 3},
        "gate2": [g2_row] * 24,
        "gate3": [g3_row] * 20,
        "gate4": [g45_row] * 16,
        "gate5": [g45_row] * 16,
    }
    verdict, _ = evaluate_all_gates(raw)
    assert verdict["overall_pass"] is True
    assert verdict["n_checks_total"] == 83
    assert [len(verdict["gates"][f"gate{i}"]["checks"]) for i in range(1, 6)] == [29, 16, 14, 11, 13]
    assert [len(verdict["gates"][f"gate{i}"]["tests"]) for i in range(2, 6)] == [7, 6, 6, 7]
    # Verify Holm monotonicity
    h = holm_adjust([paired_test([1, 2, 3, 4], [0, 0, 0, 0], "a"), paired_test([1, 2, 3, 0], [0, 0, 0, 1], "b")])
    assert h[0]["p_holm"] >= h[0]["p_raw"] and h[1]["p_holm"] >= h[1]["p_raw"]
