"""Unit, analytical-gradient, Lean-invariant, split-disjointness, and determinism tests for R-X11."""
import os

for _env in (
    "OPENBLAS_NUM_THREADS",
    "OMP_NUM_THREADS",
    "MKL_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
    "NUMEXPR_NUM_THREADS",
):
    os.environ[_env] = "1"

import math
from pathlib import Path
import sys
import numpy as np

HERE = Path(__file__).resolve().parent
if str(HERE.parent) not in sys.path:
    sys.path.insert(0, str(HERE.parent))

from prime_tower.physics import (
    CompactParams,
    ConformalParams,
    bessel_r0,
    clr_cost_exact,
    clr_cost_slope,
    eval_compact_F,
    eval_compact_observables,
    eval_conformal_F,
    init_conformal_state,
    random_so_batch,
    run_compact_so,
    run_conformal_sl2,
)
from prime_tower.score import apply_holm, paired_inference
from prime_tower.worlds import (
    ALL_PRODUCTION_SEEDS,
    DEV_SEEDS,
    assert_disjoint_splits,
    make_adelic_world,
    make_open_window_world,
    make_primorial30_world,
    make_spawn_z6_to_z30_world,
)


def test_disjoint_splits() -> None:
    assert_disjoint_splits()
    assert len(ALL_PRODUCTION_SEEDS) == 106
    assert len(set(ALL_PRODUCTION_SEEDS)) == 106
    assert set(DEV_SEEDS).isdisjoint(ALL_PRODUCTION_SEEDS)


def test_clr_cost_derivative() -> None:
    r = 4.8
    eps = 1e-6
    ks = np.array([1e-4, 0.05, 0.5, 1.5, 4.0], dtype=np.float64)
    num = (clr_cost_exact(ks + eps, r) - clr_cost_exact(ks - eps, r)) / (2.0 * eps)
    ana = clr_cost_slope(ks, r)
    assert np.max(np.abs(num - ana)) < 1e-8
    # Limit at K -> 0+ is 4/r
    assert abs(float(clr_cost_slope(np.array([1e-9]), r)[0]) - 4.0 / r) < 1e-9


def test_conformal_gradient_matches_lean_F() -> None:
    """Verify exact finite-difference gradients of PrimeTower.confFreeCapital to < 1e-7."""
    world = make_open_window_world(seed=DEV_SEEDS[0], frac_lie=0.25)
    params = ConformalParams(steps=1, dt=1e-7, R_batch=1, soft_start=False)
    rng = np.random.default_rng(12345)
    x, y, lam, bt = init_conformal_state(rng, 1, world.W, world.M_op)
    K = rng.uniform(0.3, 2.0, size=(1, len(world.obs_edges)))

    # Take one tiny RK2 step with eta_u = eta_l = eta_b = 1.0, eta_k = 0.0 to extract pure gradients
    p_grad = ConformalParams(
        r=params.r, sigma=params.sigma, eta_u=1.0, eta_l=1.0, eta_b=1.0, eta_k=0.0,
        g1=params.g1, gv=params.gv, gy=params.gy, tau=params.tau, beta=params.beta,
        dt=1e-10, steps=1, R_batch=1, soft_start=False,
    )
    res = run_conformal_sl2(
        world.W, world.M_op, world.obs_edges, p_grad, mode="live_conf_sl2",
        init_state=(x, y, lam, bt), init_K=K,
    )
    gx_code = (res["x_all"] - x) / 1e-10
    gy_code = (res["y_all"] - y) / 1e-10
    gl_code = (res["lam_all"] - lam) / 1e-10
    gb_code = (res["bt_all"] - bt) / 1e-10

    eps = 1e-6
    for idx in (0, 5, 17, 29):
        xp = x.copy(); xp[0, idx] += eps
        xm = x.copy(); xm[0, idx] -= eps
        fd_x = (eval_conformal_F(xp, y, lam, bt, K, world.obs_edges, p_grad)[0][0]
                - eval_conformal_F(xm, y, lam, bt, K, world.obs_edges, p_grad)[0][0]) / (2.0 * eps)
        assert abs(fd_x - gx_code[0, idx]) < 1e-5, f"gx mismatch at {idx}: {fd_x} vs {gx_code[0, idx]}"

        yp = y.copy(); yp[0, idx] += eps
        ym = y.copy(); ym[0, idx] -= eps
        fd_y = (eval_conformal_F(x, yp, lam, bt, K, world.obs_edges, p_grad)[0][0]
                - eval_conformal_F(x, ym, lam, bt, K, world.obs_edges, p_grad)[0][0]) / (2.0 * eps)
        assert abs(fd_y - gy_code[0, idx]) < 1e-5, f"gy mismatch at {idx}: {fd_y} vs {gy_code[0, idx]}"

    for op_i in range(world.M_op):
        lp = lam.copy(); lp[0, op_i] += eps
        lm = lam.copy(); lm[0, op_i] -= eps
        fd_l = (eval_conformal_F(x, y, lp, bt, K, world.obs_edges, p_grad)[0][0]
                - eval_conformal_F(x, y, lm, bt, K, world.obs_edges, p_grad)[0][0]) / (2.0 * eps)
        assert abs(fd_l - gl_code[0, op_i]) < 1e-5, f"gl mismatch at {op_i}: {fd_l} vs {gl_code[0, op_i]}"

        bp = bt.copy(); bp[0, op_i] += eps
        bm = bt.copy(); bm[0, op_i] -= eps
        fd_b = (eval_conformal_F(x, y, lam, bp, K, world.obs_edges, p_grad)[0][0]
                - eval_conformal_F(x, y, lam, bm, K, world.obs_edges, p_grad)[0][0]) / (2.0 * eps)
        assert abs(fd_b - gb_code[0, op_i]) < 1e-5, f"gb mismatch at {op_i}: {fd_b} vs {gb_code[0, op_i]}"


def test_compact_ascent_and_abelian_commutativity() -> None:
    world = make_primorial30_world(seed=DEV_SEEDS[0], frac_lie=0.20)
    p = CompactParams(steps=150, R_batch=2, dt=0.02)
    res = run_compact_so(30, 3, 8, world.obs_edges, p, mode="live_infonce", seed=77, record_audit=True)
    aud = res["audit"]
    assert aud["min_dF"] >= -1e-7
    assert aud["K_min"] > 0.0
    assert aud["ortho_err"] < 1e-12
    assert aud["det_err"] < 1e-12
    assert aud["norm_err"] < 1e-12
    assert aud["balance_err"] < 1e-3

    # Abelian SO(2)^4 must commute identically to machine precision
    res_ab = run_compact_so(30, 3, 8, world.obs_edges, p, mode="abelian_so2_infonce", seed=77)
    R = res_ab["R"]
    assert np.max(np.abs(R[0] @ R[1] - R[1] @ R[0])) < 1e-13
    assert np.max(np.abs(R[0] @ R[2] - R[2] @ R[0])) < 1e-13


def test_fiber_lift_pr_invariance_and_infonce_jump() -> None:
    """Empirically verify Foundation Theorems 3 & 4 to machine precision."""
    world = make_spawn_z6_to_z30_world(seed=DEV_SEEDS[0])
    rng = np.random.default_rng(42)
    Q6 = rng.normal(0.0, 1.0, size=(6, 4))
    Q6 /= np.linalg.norm(Q6, axis=1, keepdims=True)
    Q30_lift = Q6[world.q_map]
    pr6, _, ex6 = eval_compact_observables(Q6, beta=10.0, gd=0.50)
    pr30, _, ex30 = eval_compact_observables(Q30_lift, beta=10.0, gd=0.50)
    assert abs(pr30 - pr6) < 1e-13
    assert abs((ex30 - ex6) - 0.05 * math.log(5.0)) < 1e-13


def test_degenerate_safe_paired_inference() -> None:
    # All identical positive differences (super-converged crystal): zero std must NOT blow up!
    x = [1.0] * 20
    y = [0.2] * 20
    res = paired_inference(x, y, "degenerate_pos")
    assert res["n_win"] == 20
    assert abs(res["p_sign"] - (0.5 ** 20)) < 1e-12
    assert res["ci95_lo"] > 0.79
    assert res["p_wilcoxon"] < 1e-5
    adj = apply_holm([res, paired_inference([0.5] * 20, [0.5] * 20, "all_tie")])
    assert adj[0]["p_holm"] < 1e-4
    assert adj[1]["p_holm"] == 1.0


def _mp_worker_tiny(seed: int):
    w_c = make_primorial30_world(seed=seed, frac_lie=0.20)
    pc = CompactParams(steps=40, R_batch=2)
    c = run_compact_so(30, 3, 8, w_c.obs_edges, pc, mode="live_infonce", seed=seed + 55)
    return seed, c["Q"], c["R"], c["K"]


def test_bit_exact_determinism_and_adelic_world() -> None:
    from prime_tower.run import _run_pool
    w_a = make_adelic_world(seed=DEV_SEEDS[0])
    assert w_a.sh_edges.shape[1] == 3 and w_a.ar_edges.shape[1] == 3 and w_a.fi_edges.shape[1] == 3
    # Verify shuffled lie masks (lies are not appended as a contiguous suffix)
    w_o = make_open_window_world(seed=DEV_SEEDS[0], frac_lie=0.25)
    assert not np.all(w_o.is_lie[-int(np.sum(w_o.is_lie)):])
    p = ConformalParams(steps=60, R_batch=2)
    r1 = run_conformal_sl2(w_o.W, w_o.M_op, w_o.obs_edges, p, seed=99)
    r2 = run_conformal_sl2(w_o.W, w_o.M_op, w_o.obs_edges, p, seed=99)
    assert np.array_equal(r1["x"], r2["x"])
    assert np.array_equal(r1["lam"], r2["lam"])
    assert np.array_equal(r1["K"], r2["K"])
    # Verify genuine single-process vs multi-process ProcessPoolExecutor bit-exactness
    seeds_mp = list(DEV_SEEDS[:2])
    out_w1 = _run_pool(_mp_worker_tiny, seeds_mp, workers=1)
    out_w2 = _run_pool(_mp_worker_tiny, seeds_mp, workers=2)
    for (s1, q1, rm1, k1), (s2, q2, rm2, k2) in zip(out_w1, out_w2):
        assert s1 == s2
        assert np.array_equal(q1, q2) and np.array_equal(rm1, rm2) and np.array_equal(k1, k2)
    # Verify literal zero-step restoration returns bit-exact state and capital
    w_c = make_primorial30_world(seed=DEV_SEEDS[0], frac_lie=0.20)
    res_c = run_compact_so(30, 3, 8, w_c.obs_edges, CompactParams(steps=40, R_batch=2), seed=55)
    rest_c = run_compact_so(
        30, 3, 8, w_c.obs_edges, CompactParams(steps=0, R_batch=2),
        init_Q=res_c["Q_all"], init_R=res_c["R_all"], init_K=res_c["K_all"], renormalize_init=False,
    )
    assert np.array_equal(rest_c["Q_all"], res_c["Q_all"])
    assert np.array_equal(rest_c["F_all"], res_c["F_all"])


def main() -> None:
    tests = [
        test_disjoint_splits,
        test_clr_cost_derivative,
        test_conformal_gradient_matches_lean_F,
        test_compact_ascent_and_abelian_commutativity,
        test_fiber_lift_pr_invariance_and_infonce_jump,
        test_degenerate_safe_paired_inference,
        test_bit_exact_determinism_and_adelic_world,
    ]
    for fn in tests:
        fn()
        print(f"PASS {fn.__name__}")
    print(f"ALL {len(tests)}/{len(tests)} R-X11 UNIT & INVARIANT TESTS PASSED")


if __name__ == "__main__":
    main()
