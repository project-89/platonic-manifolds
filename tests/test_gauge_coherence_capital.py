"""Unit tests for zero_nn.gauge_coherence_capital (Module 25/26 + Zero-Backprop Filler & Equivariance)."""

import math
import numpy as np

from zero_nn.gauge_coherence_capital import (
    anti_self_dual_su2_4,
    apply_subspace_factored_gauge_fold,
    chirality_index_so4,
    discover_gauge_operators_from_stream,
    estimate_algebraic_equivariance_precision,
    filter_transitions_by_equivariance,
    gauge_spherical_grad,
    normalized_gauge_capital,
    riemannian_hessian_su2_crystal,
    self_dual_su2_4,
    solve_unified_metriplectic_ascent,
    unified_space_gauge_observables,
    unified_spherical_grads,
)


def test_module25_abelian_vs_nonabelian_gauge_capital_and_crystal_stationarity():
    # Commuting Cartan torus in so(4): identically zero Gauge Coherence Capital
    C1 = np.array([[0, -1, 0, 0], [1, 0, 0, 0], [0, 0, 0, 0], [0, 0, 0, 0]], dtype=np.float64)
    C2 = np.array([[0, 0, 0, 0], [0, 0, 0, 0], [0, 0, 0, -1], [0, 0, 1, 0]], dtype=np.float64)
    res_ab = normalized_gauge_capital(np.stack([C1, C2]), p=1.0)
    assert res_ab["F"] == 0.0 and res_ab["C_G"] == 0.0

    # Exact integer self-dual su(2)_L crystal: F_hat = 4/3, PR = 3, chi = +1, grad = 0
    S = self_dual_su2_4()
    R = anti_self_dual_su2_4()
    res_s = normalized_gauge_capital(S, p=1.0)
    assert abs(res_s["F_hat"] - 4.0 / 3.0) < 1e-14
    assert abs(res_s["PR_G"] - 3.0) < 1e-14
    assert abs(res_s["C_G"] - 4.0) < 1e-14
    assert abs(chirality_index_so4(S) - 1.0) < 1e-14
    assert abs(chirality_index_so4(R) + 1.0) < 1e-14
    assert np.max(np.abs(gauge_spherical_grad(S, p=1.0))) < 1e-14


def test_module26_unified_grads_finite_diff_and_jacobi_noether():
    rng = np.random.default_rng(1401)
    N, M, D = 5, 3, 4
    X = rng.standard_normal((N, D))
    z = X / np.linalg.norm(X, axis=1, keepdims=True)
    K = 0.5 * (z @ z.T) + 0.5 * np.eye(N)
    Om = np.zeros((M, D, D), dtype=np.float64)
    for a in range(M):
        A = rng.standard_normal((D, D))
        S = 0.5 * (A - A.T)
        Om[a] = S * (2.0 / math.sqrt(float(np.sum(S * S))))

    gS, gG = unified_spherical_grads(K, z, Om, lam=0.5, p=1.0)
    eps = 1e-6
    # Verify directional finite differences along tangent directions
    for i in range(N):
        v = rng.standard_normal(D)
        v = v - np.dot(v, z[i]) * z[i]
        v /= np.linalg.norm(v)
        zp, zm = z.copy(), z.copy()
        zp[i] = (z[i] + eps * v) / np.linalg.norm(z[i] + eps * v)
        zm[i] = (z[i] - eps * v) / np.linalg.norm(z[i] - eps * v)
        fd = (math.log(unified_space_gauge_observables(K, zp, Om, 0.5, 1.0)["C_uni"]) -
              math.log(unified_space_gauge_observables(K, zm, Om, 0.5, 1.0)["C_uni"])) / (2.0 * eps)
        assert abs(fd - float(np.dot(gS[i], v))) < 1e-7

    for a in range(M):
        B = rng.standard_normal((D, D))
        V = 0.5 * (B - B.T)
        V = V - (float(np.sum(V * Om[a])) / float(np.sum(Om[a] * Om[a]))) * Om[a]
        V /= math.sqrt(float(np.sum(V * V)))
        Op, Omm = Om.copy(), Om.copy()
        Op[a] = (Om[a] + eps * V) * (2.0 / math.sqrt(float(np.sum((Om[a] + eps * V) ** 2))))
        Omm[a] = (Om[a] - eps * V) * (2.0 / math.sqrt(float(np.sum((Om[a] - eps * V) ** 2))))
        fd = (math.log(unified_space_gauge_observables(K, z, Op, 0.5, 1.0)["C_uni"]) -
              math.log(unified_space_gauge_observables(K, z, Omm, 0.5, 1.0)["C_uni"])) / (2.0 * eps)
        assert abs(fd - float(np.sum(gG[a] * V))) < 1e-7

    # Pure skew transport (eta = 0, A != 0) conserves C_uni via Jacobi-Noether!
    A_tr = np.zeros((4, 4), dtype=np.float64)
    A_tr[0, 2], A_tr[2, 0] = 1.2, -1.2
    A_tr[1, 3], A_tr[3, 1] = -0.7, 0.7
    res_cons = solve_unified_metriplectic_ascent(K, z, Om, lam=0.5, p=1.0, eta=0.0, A_transport=A_tr, dt=0.02, n_steps=40)
    assert abs(res_cons["obs_final"]["C_uni"] - res_cons["obs_init"]["C_uni"]) < 1e-7
    assert np.linalg.norm(res_cons["z_final"] - z) > 0.5  # genuinely moved!

    # Active metriplectic ascent (eta = 1, A != 0) strictly grows C_uni and stays monotone-legal!
    res_asc = solve_unified_metriplectic_ascent(K, z, Om, lam=0.5, p=1.0, eta=1.0, A_transport=A_tr, dt=0.05, n_steps=60)
    assert res_asc["monotone_legal"]
    assert res_asc["obs_final"]["C_uni"] > res_asc["obs_init"]["C_uni"] + 0.1


def test_exact_rational_hessian_spectrum_at_su2_crystal():
    for p in (0.5, 1.0, 2.0):
        h = riemannian_hessian_su2_crystal(p=p)
        assert h["n_positive"] == 0
        assert h["n_zero"] == 3
        assert h["n_negative"] == 12
        assert h["max_abs_err"] < 1e-7


def test_zero_backprop_filler_vs_nonabelian_operator_discovery_and_subspace_fold():
    rng = np.random.default_rng(1402)
    perms = [(0, 1, 2), (0, 2, 1), (1, 0, 2), (1, 2, 0), (2, 0, 1), (2, 1, 0)]
    ops = {
        "swap_01": lambda s: (s[1], s[0], s[2]),
        "swap_12": lambda s: (s[0], s[2], s[1]),
        "swap_02": lambda s: (s[2], s[1], s[0]),
        "rot_fwd": lambda s: (s[2], s[0], s[1]),
    }
    fillers = [f"bg_{i}" for i in range(12)]
    all_toks = list(ops.keys()) + fillers

    # Build raw interleaved stream (85% transparent fillers with 5% observation jitter, 15% non-Abelian S3 ops)
    transitions = []
    cur = perms[0]
    for _ in range(1200):
        if rng.random() < 0.85:
            tok = fillers[int(rng.integers(0, len(fillers)))]
            nxt = perms[int(rng.integers(0, 6))] if rng.random() < 0.04 else cur
        else:
            tok = list(ops.keys())[int(rng.integers(0, 4))]
            nxt = ops[tok](cur)
        transitions.append((tok, cur, nxt))
        cur = nxt

    disc = discover_gauge_operators_from_stream(transitions, perms, all_toks, dim=12, cc_steps=60, seed=1402)
    assert set(disc["discovered_operators"]) == set(ops.keys())
    assert set(disc["discovered_fillers"]) == set(fillers)
    assert disc["mean_group_commutator_frob"] > 0.5
    assert disc["max_orth_err"] < 1e-13
    # Nullspace-clean canonical polar factor must keep filler displacements tiny (< 0.10) even when dim > |state_vocab|
    filler_idx = [disc["token_to_idx"][t] for t in fillers]
    assert float(np.max(disc["disp_scores"][filler_idx])) < 0.10

    # All-filler stream guard: 0 operators falsely discovered when all tokens are jittered fillers!
    tr_all_fillers = []
    cur_af = perms[0]
    for _ in range(1200):
        tok = fillers[int(rng.integers(0, len(fillers)))]
        nxt = perms[int(rng.integers(0, 6))] if rng.random() < 0.03 else cur_af
        tr_all_fillers.append((tok, cur_af, nxt))
        cur_af = nxt
    disc_af = discover_gauge_operators_from_stream(
        tr_all_fillers, perms, fillers, dim=16, cc_steps=40, seed=1409, min_disp_floor=0.12
    )
    assert len(disc_af["discovered_operators"]) == 0
    assert float(np.max(disc_af["disp_scores"])) < 0.10

    # Verify exact 20-step deep rollout with 90% interleaved fillers via subspace-factored fold!
    Z_f = disc["fiber"]["Z_fiber"]
    s2i = disc["fiber"]["state_to_idx"]
    t2i = disc["token_to_idx"]
    b_radar = rng.standard_normal(8)
    b_radar /= np.linalg.norm(b_radar)
    hits = 0
    for _ in range(50):
        st = perms[int(rng.integers(0, 6))]
        seq_tids = []
        gt = st
        for _step in range(80):
            if rng.random() < 0.85:
                tok = fillers[int(rng.integers(0, len(fillers)))]
            else:
                tok = list(ops.keys())[int(rng.integers(0, 4))]
                gt = ops[tok](gt)
            seq_tids.append(t2i[tok])
        ro = apply_subspace_factored_gauge_fold(b_radar, Z_f[s2i[st]], seq_tids, disc["R_gated"])
        assert ro["base_drift"] == 0.0
        assert ro["associativity_err"] < 1e-13
        pred_i = int(np.argmax(Z_f @ ro["fiber_final"]))
        if pred_i == s2i[gt]:
            hits += 1
    assert hits == 50


def test_zero_extra_draw_algebraic_equivariance_precision_and_filtering():
    rng = np.random.default_rng(1403)
    # Sector 0: clean deterministic bijection (shift mod 6); Sector 1: noisy non-equivariant teacher (60% errors)
    transitions = []
    truth = []
    for _ in range(120):
        x = int(rng.integers(0, 6))
        m = int(rng.integers(0, 2))
        y_true = (x + m + 1) % 6
        transitions.append((0, m, f"s0:{x}", f"s0:{y_true}"))
        truth.append(True)
    for _ in range(120):
        x = int(rng.integers(0, 6))
        m = int(rng.integers(0, 2))
        y_true = (x + m + 1) % 6
        if rng.random() < 0.60:
            y_obs = (y_true + int(rng.integers(1, 6))) % 6
            truth.append(False)
        else:
            y_obs = y_true
            truth.append(True)
        transitions.append((1, m, f"s1:{x}", f"s1:{y_obs}"))

    prec = estimate_algebraic_equivariance_precision(transitions, n_sectors=2, prior_strength=2.0, power=4.0)
    assert prec["sector_alg_scores_raw"][0] == 1.0
    assert prec["sector_alg_scores_raw"][1] < 0.45
    assert prec["sector_taus"][0] > 5.0 * prec["sector_taus"][1]

    filt = filter_transitions_by_equivariance(transitions, min_pair_support=2)
    cons_err = np.mean([0.0 if truth[i] else 1.0 for i in filt["consistent_indices"]])
    incs_err = np.mean([0.0 if truth[i] else 1.0 for i in filt["inconsistent_indices"]])
    assert incs_err > cons_err + 0.40


def test_all_filler_stream_zero_false_positives_and_nullspace_cleanliness():
    """Verify P0-1 canonical polar guard: all-filler stream with 3% jitter discovers ZERO operators."""
    rng = np.random.default_rng(1404)
    perms = [(0, 1, 2), (0, 2, 1), (1, 0, 2), (1, 2, 0), (2, 0, 1), (2, 1, 0)]
    fillers = [f"bg_{i:02d}" for i in range(20)]
    transitions = []
    cur = perms[0]
    for _ in range(2400):
        tok = fillers[int(rng.integers(0, len(fillers)))]
        nxt = perms[int(rng.integers(0, len(perms)))] if rng.random() < 0.03 else cur
        transitions.append((tok, cur, nxt))
        cur = nxt

    disc = discover_gauge_operators_from_stream(
        transitions, perms, fillers, dim=16, cc_steps=60, shrink_lambda=0.0, seed=1404, min_disp_floor=0.12
    )
    assert len(disc["discovered_operators"]) == 0
    assert set(disc["discovered_fillers"]) == set(fillers)
    assert float(np.max(disc["disp_scores"])) < 0.10
    assert disc["max_orth_err"] < 1e-13
