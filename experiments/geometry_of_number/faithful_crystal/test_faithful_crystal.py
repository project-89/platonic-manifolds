"""Dual-mode (-B and -B -O) unit, physics, conservation, statistical, and causality tests for R-X10."""
import math
import numpy as np

from . import baselines, physics, score, world


def _check(cond, msg):
    if not cond:
        raise AssertionError(msg)


def test_1_group_and_split_disjointness():
    t0_a4, t1_a4 = world.build_a4_tables()
    t0_s4, t1_s4 = world.build_s4_tables()
    _check(len(t0_a4) == 12 and len(t0_s4) == 24, "Group orders mismatch")
    # Verify A4 relations: t0^3 = id, t1^2 = id, (t0 o t1)^3 = id, t0 o t1 != t1 o t0
    id12 = np.arange(12)
    _check(np.array_equal(t0_a4[t0_a4[t0_a4]], id12), "A4 t0^3 != id")
    _check(np.array_equal(t1_a4[t1_a4], id12), "A4 t1^2 != id")
    ab = t0_a4[t1_a4]
    _check(np.array_equal(ab[ab[ab]], id12), "A4 (ab)^3 != id")
    _check(not np.array_equal(ab, t1_a4[t0_a4]), "A4 must be non-Abelian")

    # Verify S4 relations: t0^4 = id, t1^4 = id, (t0 o t1)^3 = id, non-Abelian
    id24 = np.arange(24)
    _check(np.array_equal(t0_s4[t0_s4[t0_s4[t0_s4]]], id24), "S4 t0^4 != id")
    _check(np.array_equal(t1_s4[t1_s4[t1_s4[t1_s4]]], id24), "S4 t1^4 != id")
    s12 = t0_s4[t1_s4]
    _check(np.array_equal(s12[s12[s12]], id24), "S4 (g1 g2)^3 != id")
    _check(not np.array_equal(s12, t1_s4[t0_s4]), "S4 must be non-Abelian")

    # Verify global split disjointness and production-seed runtime guard
    splits = world.generate_all_splits()
    seen = set()
    for name, (pub, _) in splits.items():
        ids = [int(x) for x in pub["world_ids"]]
        _check(not seen.intersection(ids), f"Seed overlap in {name}")
        seen.update(ids)
    _check(len(seen) == 184, f"Expected 184 unique production seeds, got {len(seen)}")

    raised = False
    try:
        world.generate_ring_batch(13, 3, 0.85, 0.25, [300001])
    except RuntimeError:
        raised = True
    _check(raised, "Production-seed guard failed to block seed 300001")


def test_2_infonce_grad_and_ortho_invariance():
    rng = np.random.default_rng(111)
    Q = rng.normal(size=(1, 12, 6))
    Q /= np.linalg.norm(Q, axis=-1, keepdims=True)
    O = physics._rand_so_single(rng, 6)
    Q_rot = Q @ O.T
    v1 = physics.infonce_potential(Q, 2.0, 8.0)[0]
    v2 = physics.infonce_potential(Q_rot, 2.0, 8.0)[0]
    _check(abs(v1 - v2) < 1e-13, f"InfoNCE O(D) invariance failed: {abs(v1 - v2)}")

    # Finite-difference check of exact InfoNCE gradient formula
    G = Q[0] @ Q[0].T
    ex = np.exp(8.0 * (G - np.max(G, axis=-1, keepdims=True)))
    P = ex / np.sum(ex, axis=-1, keepdims=True)
    grad_an = 2.0 * (P + P.T) @ Q[0]
    eps = 1e-6
    grad_fd = np.zeros_like(Q[0])
    for i in range(12):
        for d in range(6):
            Qp = Q.copy(); Qp[0, i, d] += eps
            Qm = Q.copy(); Qm[0, i, d] -= eps
            grad_fd[i, d] = (physics.infonce_potential(Qp, 2.0, 8.0)[0] - physics.infonce_potential(Qm, 2.0, 8.0)[0]) / (2 * eps)
    _check(float(np.max(np.abs(grad_an - grad_fd))) < 1e-8, "InfoNCE gradient FD mismatch")


def test_3_bessel_maintenance_and_cayley():
    ks = np.array([1e-6, 0.05, 0.5, 2.0, 5.5, 10.0, 18.0])
    r_clr = 4.6
    eps = 1e-6
    du = (physics.maintenance_u(ks + eps, r_clr) - physics.maintenance_u(ks - eps, r_clr)) / (2 * eps)
    exact = 2.0 * ks / (r_clr * physics.response_r0(ks))
    _check(float(np.max(np.abs(du - exact))) < 1e-7, "maintenance_u derivative mismatch")

    rng = np.random.default_rng(222)
    Z = rng.normal(size=(4, 6, 6))
    Om = 0.5 * (Z - np.swapaxes(Z, -1, -2))
    C = physics.cayley_batch(Om, 0.15)
    eye = np.eye(6)
    _check(float(np.max(np.abs(np.einsum("bji,bjk->bik", C, C) - eye))) < 1e-13, "Cayley not orthogonal")
    _check(float(np.max(np.abs(np.linalg.det(C) - 1.0))) < 1e-13, "Cayley det != +1")


def test_4_living_ascent_and_conservation():
    pub, _ = world.generate_group_batch("a4", 0.84, 0.25, [98001, 98002])
    res = physics.simulate_batch(
        pub, D=3, mode="live", steps=300, gamma2=1.5, gamma_d=2.0,
        r_clr=4.6, n_restarts=2, init_seed_tag=55, check_capital=True,
    )
    _check(float(res["min_dF_all"]) >= -1e-7, f"Capital decreased: {res['min_dF_all']}")
    _check(float(res["balance_err"]) < 1e-11, f"Capital balance error: {res['balance_err']}")
    _check(float(res["ortho_err"]) < 1e-12, f"Ortho error: {res['ortho_err']}")
    _check(float(res["det_err"]) < 1e-12, f"Det error: {res['det_err']}")
    _check(float(res["norm_err"]) < 1e-12, f"Norm error: {res['norm_err']}")


def test_5_fork_and_restoration_identities():
    pub, _ = world.generate_group_batch("a4", 0.84, 0.25, [98011, 98012])
    kw = dict(D=3, steps=200, gamma2=1.5, gamma_d=2.0, r_clr=4.6, n_restarts=2, init_seed_tag=66, intervention_step=100)
    r_live = physics.simulate_batch(pub, mode="live", **{k: v for k, v in kw.items() if k != "intervention_step"})
    r_rest = physics.simulate_batch(pub, mode="restored_k", select_at_intervention=False, **kw)
    for arr in ("Q", "R", "K", "W"):
        _check(np.array_equal(r_live[arr], r_rest[arr]), f"restored_k != live on {arr}")

    r_lf = physics.simulate_batch(pub, mode="live_fork", select_at_intervention=True, **kw)
    r_pk = physics.simulate_batch(pub, mode="preserved_k_held", select_at_intervention=True, **kw)
    r_sk = physics.simulate_batch(pub, mode="scrambled_k_held", select_at_intervention=True, **kw)
    for arr in ("Q_at_int", "R_at_int", "K_at_int", "F_at_int"):
        _check(np.array_equal(r_lf[arr], r_pk[arr]) and np.array_equal(r_lf[arr], r_sk[arr]), f"Pre-int mismatch on {arr}")
    _check(np.array_equal(np.sort(r_pk["K"], axis=-1), np.sort(r_sk["K"], axis=-1)), "Sorted K mismatch")
    _check(not np.array_equal(r_pk["K"], r_sk["K"]), "Scramble did not move K")


def test_6_snapshot_shock_and_restoration():
    pub, ans = world.generate_ring_batch(13, 3, 0.85, 0.0, [98021, 98022])
    se, bmask = world.build_betrayal_shock_edges(pub, ans, n_betray_per_op=1, seed_offset=90000)
    _check(int(bmask.sum()) == 4, f"Expected 4 betrayed edges across 2 worlds, got {bmask.sum()}")
    pre = physics.simulate_batch(pub, D=6, mode="live", steps=200, gamma2=1.5, gamma_d=1.5, r_clr=4.6, n_restarts=2, init_seed_tag=77)
    s1 = physics.simulate_from_snapshot(se, pre["Q"], pre["R"], pre["K"], mode="live", steps=200, check_capital=True)
    s2 = physics.simulate_from_snapshot(se, pre["Q"], pre["R"], pre["K"], mode="live", steps=200, restore_verify=True)
    _check(float(s1["min_dF_all"]) >= -1e-7, f"Post-shock capital decreased: {s1['min_dF_all']}")
    for arr in ("Q", "R", "K", "W"):
        _check(np.array_equal(s1[arr], s2[arr]), f"restored_post_shock mismatch on {arr}")


def test_7_statistics_and_edge_cases():
    # Zero-variance positive bounded difference uses exact two-sided bounded-mean e-value (consistent mean estimand)
    res_zv = score.paired_studentized_bootstrap(np.ones(20), np.zeros(20), seed=1, bound=1.0)
    _check(
        res_zv["method"] == "exact_two_sided_bounded_mean_evalue_zero_var"
        and res_zv["t_stat"] is None
        and res_zv["p_raw"] < 1e-5,
        f"Unexpected bounded zero-var fallback: {res_zv}",
    )
    # Zero-variance unbounded difference stays conservative (never switches to a sign-test estimand)
    res_unb = score.paired_studentized_bootstrap(np.ones(20), np.zeros(20), seed=1, bound=None)
    _check(
        res_unb["method"] == "zero_var_unbounded_inconclusive"
        and res_unb["t_stat"] is None
        and res_unb["p_raw"] == 1.0,
        f"Unexpected unbounded zero-var fallback: {res_unb}",
    )
    # Complete zero tie gives p_raw = 1.0 and t_stat = None
    res_tie = score.paired_studentized_bootstrap(np.ones(20), np.ones(20), seed=2, bound=1.0)
    _check(res_tie["t_stat"] is None and res_tie["p_raw"] == 1.0, f"Unexpected tie fallback: {res_tie}")
    # Exact McNemar
    mc = score.exact_two_sided_mcnemar(np.ones(16), np.zeros(16))
    _check(abs(mc["p_raw"] - (2.0 / (2 ** 16))) < 1e-12, f"McNemar mismatch: {mc}")
    # Holm monotonicity
    hb = score.holm_bonferroni(dict(a=dict(p_raw=0.001), b=dict(p_raw=0.02), c=dict(p_raw=0.004)))
    _check(abs(hb["a"]["p_holm"] - 0.003) < 1e-12 and abs(hb["c"]["p_holm"] - 0.008) < 1e-12 and abs(hb["b"]["p_holm"] - 0.02) < 1e-12,
           f"Holm mismatch: {hb}")
    # Exact zshot constituent overlap sanity on both rings and non-Abelian groups
    p_r, a_r = world.generate_ring_batch(13, 3, 0.85, 0.25, [98041, 98042])
    fr_r, nb_r, nt_r = score._zshot_overlap_frac(p_r["obs_edges"], a_r["is_true"], a_r["zshot_mr"], a_r["zshot_rm"])
    _check(0.40 < fr_r < 0.95 and nt_r == 2 * 2 * 13 and nb_r > 0, f"Unexpected ring overlap: {fr_r}, {nb_r}/{nt_r}")
    p_g, a_g = world.generate_group_batch("a4", 0.84, 0.25, [98043, 98044])
    fr_g, nb_g, nt_g = score._zshot_overlap_frac(p_g["obs_edges"], a_g["is_true"], a_g["zshot_21"], a_g["zshot_12"])
    _check(0.40 < fr_g < 0.95 and nt_g == 2 * 2 * 12 and nb_g > 0, f"Unexpected group overlap: {fr_g}, {nb_g}/{nt_g}")
    # Discrete skewed zero-mean null smoke (exercises degenerate zero-SE resamples with zero RuntimeWarnings)
    rng_cal = np.random.default_rng(777)
    d_disc = np.where(rng_cal.random(32) < 0.8, 0.2, -0.8)
    st_disc = np.array([0] * 16 + [1] * 16)
    res_disc = score.paired_studentized_bootstrap(d_disc, None, strata=st_disc, n_boot=2000, seed=42, bound=1.0)
    _check(
        res_disc["method"] == "approx_stratified_studentized_bootstrap"
        and res_disc["p_exact_mean_diag"] is not None
        and 0.0 < res_disc["p_raw"] <= 1.0,
        f"Unexpected discrete skewed bootstrap result: {res_disc}",
    )


def test_8_quotient_shadow_detection_on_corrupted_worlds():
    """Regression test (R1 P1-2): exact A_4 -> Z_3 cyclic quotient and S_4 -> Z_2 sign quotient
    actions on corrupted worlds MUST trigger primary `is_shadow == 1` via `true_obs_align` even when
    rejected planted lies pull all-edge `obs_align` below 0.98.
    """
    # 1. Exact A_4 -> Z_3 cyclic quotient (order-3 rotation on op0, identity on op1)
    t0_a4, t1_a4 = world.build_a4_tables()
    # Compute cosets of normal subgroup V_4 = {x : t1 acts trivially on coset}; bfs with t1 edges = 0, t0 = +1 mod 3
    coset = [-1] * 12
    coset[0] = 0
    q_bfs = [0]
    while q_bfs:
        u = q_bfs.pop(0)
        for v, delta in ((int(t0_a4[u]), 1), (int(t1_a4[u]), 0)):
            if coset[v] == -1:
                coset[v] = (coset[u] + delta) % 3
                q_bfs.append(v)
    pub_a4, ans_a4 = world.generate_group_batch("a4", 0.84, 0.25, [98051])
    perm = ans_a4["perms"][0]
    Q_a4 = np.zeros((1, 12, 3), dtype=np.float64)
    for x in range(12):
        ang = 2.0 * math.pi * coset[x] / 3.0
        Q_a4[0, perm[x]] = [math.cos(ang), math.sin(ang), 0.0]
    c120, s120 = math.cos(2.0 * math.pi / 3.0), math.sin(2.0 * math.pi / 3.0)
    R0_a4 = np.array([[c120, -s120, 0.0], [s120, c120, 0.0], [0.0, 0.0, 1.0]])
    R1_a4 = np.eye(3)
    res_a4 = dict(Q=Q_a4, R=np.array([[R0_a4, R1_a4]]), W=np.ones((1, 2, pub_a4["obs_edges"].shape[2])))
    m_a4 = score.score_group_batch(res_a4, pub_a4, ans_a4)
    _check(m_a4["true_obs_align"][0] > 0.999999 and m_a4["max_offdiag_cos"][0] > 0.999999, f"Bad A4 quotient: {m_a4}")
    _check(m_a4["obs_align"][0] < 0.98, f"Expected lies to lower all-edge obs_align: {m_a4['obs_align'][0]}")
    _check(m_a4["is_shadow"][0] == 1.0 and m_a4["is_shadow_all_obs"][0] == 0.0,
           f"A4 quotient shadow detection failed: is_shadow={m_a4['is_shadow'][0]}, all_obs={m_a4['is_shadow_all_obs'][0]}")

    # 2. Exact S_4 -> Z_2 sign quotient (both 90-deg rotations are odd permutations -> flip sign in Z_2)
    t0_s4, t1_s4 = world.build_s4_tables()
    sgn = [-1] * 24
    sgn[0] = 0
    q_bfs = [0]
    while q_bfs:
        u = q_bfs.pop(0)
        for v in (int(t0_s4[u]), int(t1_s4[u])):
            if sgn[v] == -1:
                sgn[v] = 1 - sgn[u]
                q_bfs.append(v)
    pub_s4, ans_s4 = world.generate_group_batch("s4", 0.80, 0.25, [98052])
    perm_s4 = ans_s4["perms"][0]
    Q_s4 = np.zeros((1, 24, 6), dtype=np.float64)
    for x in range(24):
        Q_s4[0, perm_s4[x], 0] = 1.0 if sgn[x] == 0 else -1.0
    R_flip = np.diag([-1.0, -1.0, 1.0, 1.0, 1.0, 1.0])  # det = +1, flips axis 0
    res_s4 = dict(Q=Q_s4, R=np.array([[R_flip, R_flip]]), W=np.ones((1, 2, pub_s4["obs_edges"].shape[2])))
    m_s4 = score.score_group_batch(res_s4, pub_s4, ans_s4)
    _check(m_s4["true_obs_align"][0] > 0.999999 and m_s4["max_offdiag_cos"][0] > 0.999999, f"Bad S4 quotient: {m_s4}")
    _check(m_s4["obs_align"][0] < 0.98, f"Expected lies to lower S4 all-edge obs_align: {m_s4['obs_align'][0]}")
    _check(m_s4["is_shadow"][0] == 1.0 and m_s4["is_shadow_all_obs"][0] == 0.0,
           f"S4 quotient shadow detection failed: is_shadow={m_s4['is_shadow'][0]}, all_obs={m_s4['is_shadow_all_obs'][0]}")


def test_9_consistent_monotone_irls_procrustes():
    """Regression test (R1 P1-4): repaired IRLS Procrustes maximizes ONE consistent objective
    monotonically across iterations and returns operators that are locally optimal for the final Q.
    """
    pub, ans = world.generate_group_batch("s4", 0.80, 0.25, [98031])
    for mode, delta in (("huber", 0.8), ("tukey", 1.1)):
        res = baselines.run_alt_procrustes(
            pub, D=6, weight_mode=mode, delta=delta, n_iters=40, n_restarts=3, seed_tag=731, return_trace=True
        )
        # Every restart trace must be monotonically non-decreasing
        for tr in res["traces"][0]:
            diffs = np.diff(tr)
            _check(float(np.min(diffs)) >= -1e-11, f"{mode} IRLS objective decreased: min_dJ={float(np.min(diffs))}")
        # Verify returned operators + weights match objective and cannot be materially improved by refitting R
        Q0 = res["Q"][0]
        Rs0 = [res["R"][0, 0], res["R"][0, 1]]
        obj0, Ws0 = baselines._irls_objective_and_weights(Q0, Rs0, pub["obs_edges"][0], mode, delta, 0.2, 1.5)
        _check(abs(obj0 - float(res["obj"][0])) < 1e-12, f"{mode} IRLS returned obj mismatch")
        _check(float(np.max(np.abs(np.stack(Ws0, axis=0) - res["W"][0]))) < 1e-12, f"{mode} IRLS weight mismatch")
        R_refit = [
            baselines._procrustes_so((Ws0[op][:, None] * Q0[pub["obs_edges"][0, op, :, 1]]).T @ Q0[pub["obs_edges"][0, op, :, 0]])
            for op in range(2)
        ]
        obj_refit, _ = baselines._irls_objective_and_weights(Q0, R_refit, pub["obs_edges"][0], mode, delta, 0.2, 1.5)
        _check(obj_refit - obj0 <= 1e-6, f"{mode} IRLS final operator refit still improved objective by {obj_refit - obj0}")
        m = score.score_group_batch(res, pub, ans)
        _check(np.isfinite(m["group_acc"]).all() and np.isfinite(m["rel_err"]).all(), f"{mode} Procrustes nonfinite")

    tt = baselines.run_transition_table(pub)
    mt = score.score_group_transition_table(tt, pub, ans)
    _check(np.isfinite(mt["group_acc"]).all(), "Transition table nonfinite")


def main():
    tests = [
        test_1_group_and_split_disjointness,
        test_2_infonce_grad_and_ortho_invariance,
        test_3_bessel_maintenance_and_cayley,
        test_4_living_ascent_and_conservation,
        test_5_fork_and_restoration_identities,
        test_6_snapshot_shock_and_restoration,
        test_7_statistics_and_edge_cases,
        test_8_quotient_shadow_detection_on_corrupted_worlds,
        test_9_consistent_monotone_irls_procrustes,
    ]
    for fn in tests:
        fn()
        print(f"PASS {fn.__name__}")
    print(f"ALL {len(tests)}/{len(tests)} R-X10 UNIT TESTS PASSED")


if __name__ == "__main__":
    main()
