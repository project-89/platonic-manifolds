"""Unit, small-K zero-floor, open-system work-balance, parity-lift, inference, and determinism tests for R-X12."""
from concurrent.futures import ProcessPoolExecutor
import math
import sys
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
if str(HERE.parent) not in sys.path:
    sys.path.insert(0, str(HERE.parent))

from prime_tower_anneal.physics import (
    AdelicAnnealParams,
    CompactAnnealParams,
    ConformalAnnealParams,
    SpawnProductParams,
    _cosine_cool,
    bessel_r0,
    clr_cost_exact,
    clr_cost_slope,
    run_adelic_crystal,
    run_compact_so,
    run_conformal_sl2,
    run_spawn_product_to_full,
    random_so_batch,
)
from prime_tower_anneal.run import _fit_quotient_ops, _sub_seed, _worker_gate2_clean
from prime_tower_anneal.score import apply_holm, paired_inference
from prime_tower_anneal.worlds import (
    ALL_PRODUCTION_SEEDS,
    assert_disjoint_splits,
    make_adelic_world,
    make_open_window_world,
    make_primorial30_world,
    make_spawn_z6_to_z30_world,
)


def test_disjoint_splits():
    assert_disjoint_splits()
    assert len(ALL_PRODUCTION_SEEDS) == 111
    # Verify purpose-specific SHA-256 sub-seeds never collide across distinct gates
    s_all = {_sub_seed(s, g, "solver") for s in ALL_PRODUCTION_SEEDS[:10] for g in ("g2_clean", "g4_clean", "g6_adelic")}
    assert len(s_all) == 30
    print("PASS test_disjoint_splits (111 disjoint R-X12 seeds + independent SHA-256 sub-seeds)")


def test_small_k_zero_floor_bessel_and_slope():
    ks = np.array([1e-200, 1e-50, 1e-16, 1e-12, 1e-8, 1e-5, 9.999e-5, 1.0001e-4, 0.5, 2.0])
    r0 = bessel_r0(ks)
    sl = clr_cost_slope(ks, r=5.0)
    co = clr_cost_exact(ks, r=5.0)
    assert np.all(np.isfinite(r0)) and np.all(r0 > 0.0)
    assert abs(r0[0] - 0.5e-200) <= 1e-215, f"Underflow/floor detected at 1e-200: {r0[0]}"
    assert abs(sl[0] - 4.0 / 5.0) < 1e-15
    # Continuity across the 1e-4 switchover
    assert abs(r0[6] - r0[7]) < 2e-8
    assert abs(sl[6] - sl[7]) < 1e-11
    assert np.all(np.isfinite(co)) and np.all(co >= 0.0)
    print("PASS test_small_k_zero_floor_bessel_and_slope (smooth & exact down to K=1e-200)")


def test_cosine_cool_derivative():
    T = 12.5
    eps = 1e-6
    for t in (0.5, 3.1, 6.25, 10.0, 12.0, 13.0):
        w, dw = _cosine_cool(t, T)
        wp, _ = _cosine_cool(t + eps, T)
        wm, _ = _cosine_cool(t - eps, T)
        num = (wp - wm) / (2 * eps)
        assert abs(dw - num) < 1e-8, f"dw mismatch at t={t}: {dw} vs {num}"
    print("PASS test_cosine_cool_derivative")


def test_compact_anneal_work_balance_and_post_cool():
    w = make_primorial30_world(seed=590001, frac_lie=0.20)
    p = CompactAnnealParams(steps=400, R_batch=2, dt=0.02, T_cool=4.0)
    res = run_compact_so(30, 3, 8, w.obs_edges, p, mode="live_anneal", seed=123, record_audit=True)
    aud = res["audit"]
    assert aud["balance_err"] < 5e-3, aud
    assert aud["min_dF_post_cool"] >= -1e-7, aud
    assert aud["ortho_err"] < 1e-12 and aud["det_err"] < 1e-12 and aud["K_min"] > 0.0, aud
    print(f"PASS test_compact_anneal_work_balance (bal={aud['balance_err']:.2e}, post_dF={aud['min_dF_post_cool']:.2e})")


def test_spawn_product_norm_handoff_and_balance():
    w = make_spawn_z6_to_z30_world(seed=590002)
    res6 = run_compact_so(6, 2, 4, w.edges6, CompactAnnealParams(steps=400, R_batch=2, anneal=False, k0=0.80), mode="rx11_unannealed", seed=11)
    Q6 = res6["Q"]
    Q30_lift = Q6[w.q_map]
    R_quot = _fit_quotient_ops(Q6, w.q_map, w.obs30, 3)
    rng = np.random.default_rng(77)
    Q_new = rng.normal(0.0, 1.0, size=(2, 30, 5))
    Q_new /= np.linalg.norm(Q_new, axis=2, keepdims=True)
    Q9 = np.zeros((2, 30, 9))
    Q9[:, :, :4] = math.sqrt(0.5) * Q30_lift[None]
    Q9[:, :, 4:] = math.sqrt(0.5) * Q_new
    R9 = np.zeros((2, 3, 9, 9))
    U5 = random_so_batch(rng, 2, 3, 5)
    for b in range(2):
        for a in range(3):
            R9[b, a, :4, :4] = R_quot[a]
            R9[b, a, 4:, 4:] = U5[b, a]
    p = SpawnProductParams(steps=400, R_batch=2, dt=0.02, T_rel=4.0)
    res = run_spawn_product_to_full(30, 3, 4, 5, w.obs30, p, Q9, R9, use_product_bundle=True, record_audit=True)
    aud = res["audit"]
    assert aud["max_fiber_norm_err"] < 1e-12, aud
    assert aud["handoff_jump"] < 1e-12, aud
    assert aud["norm_err"] < 1e-12, aud
    assert aud["balance_err"] < 5e-3, aud
    assert aud["min_dF_post_rel"] >= -1e-7, aud
    assert aud["ortho_err"] < 1e-12 and aud["det_err"] < 1e-12 and aud["K_min"] > 0.0, aud
    print(f"PASS test_spawn_product_norm_handoff (fiber_err={aud['max_fiber_norm_err']:.1e}, jump={aud['handoff_jump']:.1e}, bal={aud['balance_err']:.2e})")


def test_conformal_cooling_work_balance_and_post_cool():
    w = make_open_window_world(seed=590003, frac_lie=0.25)
    p = ConformalAnnealParams(steps=500, R_batch=2, dt=0.010, T_cool=2.5, T_k_start=1.5, T_k_span=1.5)
    res = run_conformal_sl2(w.W, w.M_op, w.obs_edges, p, mode="live_conf_anneal", seed=99, record_audit=True)
    aud = res["audit"]
    assert aud["balance_err"] < 5e-3, aud
    assert aud["min_dF_post_cool"] >= -1e-7, aud
    assert aud["sl2_det_err"] < 1e-12 and aud["K_min"] > 0.0, aud
    print(f"PASS test_conformal_cooling_work_balance (bal={aud['balance_err']:.2e}, post_dF={aud['min_dF_post_cool']:.2e})")


def test_adelic_unclamped_positivity():
    w = make_adelic_world(seed=590001, frac_lie=0.25)
    p = AdelicAnnealParams(steps=1500, R_batch=2, T_cool=6.0, T_k_start=5.0, T_k_span=2.5)
    res = run_adelic_crystal(w.W, w.sh_edges, w.ar_edges, w.fi_edges, p, mode="live_adelic_anneal", seed=42)
    min_k = min(float(np.min(res["K_sh"])), float(np.min(res["K_ar"])), float(np.min(res["K_fi"])))
    assert min_k > 0.0 and math.isfinite(min_k), f"Adelic min_K invalid: {min_k}"
    print(f"PASS test_adelic_unclamped_positivity (min_K={min_k:.3e}, zero clamping)")


def test_parity_lift_determinant_identity():
    rng = np.random.default_rng(42)
    for _ in range(10):
        U, _ = np.linalg.qr(rng.normal(0.0, 1.0, size=(4, 4)))
        L = np.eye(5)
        L[:4, :4] = U
        L[4, 4] = np.linalg.det(U)
        assert abs(np.linalg.det(L) - 1.0) < 1e-12
        assert np.max(np.abs(L.T @ L - np.eye(5))) < 1e-12
    print("PASS test_parity_lift_determinant_identity")


def test_paired_inference_degenerate_safe_and_stratified():
    t1 = paired_inference([1.0] * 16, [0.5] * 16, "const_win")
    assert t1["p_sign"] < 1e-4 and t1["ci95_lo"] == 0.5
    t2 = paired_inference([1.0] * 16, [1.0] * 16, "all_tie")
    assert t2["p_sign"] == 1.0 and t2["n_tie"] == 16
    t3 = paired_inference([1.0] * 8 + [0.8] * 8, [0.9] * 8 + [0.4] * 8, "strat", strata=[0] * 8 + [1] * 8)
    assert abs(t3["mean_diff"] - 0.25) < 1e-12 and abs(t3["ci95_lo"] - 0.25) < 1e-12
    adj = apply_holm([t1, t2])
    assert adj[0]["p_holm"] <= adj[1]["p_holm"]
    print("PASS test_paired_inference_degenerate_safe_and_stratified")


def test_multiprocessing_bit_exact():
    seeds = [590001, 590002]
    seq = [_worker_gate2_clean(s) for s in seeds]
    with ProcessPoolExecutor(max_workers=2) as ex:
        par = list(ex.map(_worker_gate2_clean, seeds))
    assert seq == par, f"Multiprocessing mismatch: {seq} != {par}"
    print("PASS test_multiprocessing_bit_exact")


if __name__ == "__main__":
    test_disjoint_splits()
    test_small_k_zero_floor_bessel_and_slope()
    test_cosine_cool_derivative()
    test_compact_anneal_work_balance_and_post_cool()
    test_spawn_product_norm_handoff_and_balance()
    test_conformal_cooling_work_balance_and_post_cool()
    test_adelic_unclamped_positivity()
    test_parity_lift_determinant_identity()
    test_paired_inference_degenerate_safe_and_stratified()
    test_multiprocessing_bit_exact()
    print("ALL 10/10 R-X12 UNIT & INVARIANT TESTS PASSED")
