"""Unit & invariant tests for `zero_nn.reflexive_self_monitoring` (`v0.13.0`)."""
from __future__ import annotations

import ast
import inspect

import numpy as np
import pytest

import zero_nn
from zero_nn import (
    build_so_self_basis,
    build_so_self_rotation,
    calibrate_c3_prime_intrinsic_ruler,
    canonical_gibbs_50k_surprisal_batch,
    center_group_orbit_fiber,
    compute_auroc_exact,
    fit_affine_organ4_mouth,
    fit_autoregressive_abelian_mouth,
    fit_autoregressive_o256_mouth,
    global_homothety_norm,
    init_so_self_state,
    intrinsic_boltzmann_coherence,
    polar_hemisphere_lift,
    read_so_confidence_signal,
    read_so_metacognitive_angle,
    run_c3_prime_intrinsic_curvature,
    speak_autoregressive_o256_mouth,
    step_so_self_gauge,
)


def test_version_0130() -> None:
    parts = tuple(int(x) for x in zero_nn.__version__.split(".")[:3])
    assert parts >= (0, 13, 0)


def test_center_group_orbit_fiber_zero_mean_and_unit_norm() -> None:
    rng = np.random.default_rng(1801)
    Q, _ = np.linalg.qr(rng.standard_normal((16, 8)))
    bias = np.ones((1, 16)) * 0.5
    Z_raw = Q.T + bias
    Z_raw /= np.linalg.norm(Z_raw, axis=1, keepdims=True)
    Z_c = center_group_orbit_fiber(Z_raw, n_iters=10)
    assert float(np.linalg.norm(np.mean(Z_c, axis=0))) < 1e-6
    assert float(np.max(np.abs(np.linalg.norm(Z_c, axis=1) - 1.0))) < 1e-13
    # Polar hemisphere lift maps exact antipodal vectors (-z, +z) to dot == 0.0 and identical to 1.0
    kp = polar_hemisphere_lift(Z_c[0], ambient_dim=64)
    km = polar_hemisphere_lift(-Z_c[0], ambient_dim=64)
    assert abs(float(np.dot(kp, kp)) - 1.0) < 1e-13
    assert abs(float(np.dot(kp, km)) - 0.0) < 1e-13


def test_intrinsic_boltzmann_coherence_zero_argmax_ast_and_monotonicity() -> None:
    forbidden = {"argmax", "argmin", "argsort", "argpartition", "partition", "sorted"}
    for fn in (
        intrinsic_boltzmann_coherence,
        polar_hemisphere_lift,
        build_so_self_rotation,
        read_so_metacognitive_angle,
        read_so_confidence_signal,
        step_so_self_gauge,
    ):
        tree = ast.parse(inspect.getsource(fn))
        for node in ast.walk(tree):
            if isinstance(node, ast.Attribute) and node.attr in forbidden:
                raise AssertionError(f"Forbidden call .{node.attr} in {fn.__name__}")
            if isinstance(node, ast.Name) and node.id in forbidden:
                raise AssertionError(f"Forbidden name {node.id} in {fn.__name__}")

    rng = np.random.default_rng(1802)
    P, _ = np.linalg.qr(rng.standard_normal((32, 8)))
    protos = P.T  # 8 orthonormal prototypes in R^32
    c_clean = intrinsic_boltzmann_coherence(protos[0], protos, beta_coh=12.0)
    v_orth = rng.standard_normal(32)
    v_orth -= np.sum((protos @ v_orth)[:, None] * protos, axis=0)
    v_orth /= np.linalg.norm(v_orth)
    z_noisy = np.cos(np.deg2rad(45.0)) * protos[0] + np.sin(np.deg2rad(45.0)) * v_orth
    c_noisy = intrinsic_boltzmann_coherence(z_noisy, protos, beta_coh=12.0)
    assert c_clean > 0.99
    assert c_noisy < c_clean - 0.20


def test_so_self_gauge_exact_orthogonality_det_and_zero_hidden_state() -> None:
    # Test BOTH SO(12) (exact EXP-NEXT-18 SELF sector dimension) and SO(32)
    for self_dim in (12, 32):
        basis = build_so_self_basis(self_dim, seed=1803 + self_dim)
        Q = basis["Q_self"]
        I_d = np.eye(self_dim)
        assert basis["n_bg_planes"] == (self_dim - 2) // 2
        assert float(np.linalg.norm(Q.T @ Q - I_d, ord="fro")) < 1e-13
        assert abs(float(np.linalg.det(Q)) - 1.0) < 1e-13

        z = init_so_self_state(basis, phi_init=0.0, w_coh=0.62, seed=1804 + self_dim)
        assert abs(float(np.linalg.norm(z)) - 1.0) < 1e-13
        assert abs(read_so_metacognitive_angle(z, basis)) < 1e-12

        # Step under strain -> phi moves smoothly toward pi/2, R_self in SO(d) exact
        step1 = step_so_self_gauge(z, coh_now=0.55, basis=basis, alpha_ema=0.75)
        R1 = step1["R_self"]
        assert float(np.linalg.norm(R1.T @ R1 - I_d, ord="fro")) < 1e-13
        assert abs(float(np.linalg.det(R1)) - 1.0) < 1e-13
        assert abs(float(np.linalg.norm(step1["z_self"])) - 1.0) < 1e-13
        assert step1["phi_after"] > 0.8
        assert read_so_confidence_signal(step1["z_self"], basis) < read_so_confidence_signal(z, basis)

        # Frozen coherence plane holds phi constant while still advancing SO(2)^m clock
        step_f = step_so_self_gauge(z, coh_now=0.55, basis=basis, frozen_coherence_plane=True)
        assert abs(step_f["delta_phi"]) < 1e-15
        assert abs(step_f["phi_after"]) < 1e-12
        assert float(np.linalg.norm(step_f["z_self"] - z)) > 0.05


def test_affine_gibbs_mouth_amplitude_sensitivity() -> None:
    rng = np.random.default_rng(1805)
    V, D_lang, D_w = 500, 64, 16
    Z_cc = rng.standard_normal((V, D_lang))
    Z_cc /= np.linalg.norm(Z_cc, axis=1, keepdims=True)
    Q, _ = np.linalg.qr(rng.standard_normal((D_w, 4)))
    protos = center_group_orbit_fiber(Q.T)
    tids = np.array([10, 20, 30, 40], dtype=np.int64)
    X_tr = np.repeat(protos, 10, axis=0)
    Y_tr = np.repeat(Z_cc[tids], 10, axis=0)
    P, b = fit_affine_organ4_mouth(X_tr, Y_tr, ridge_lambda=1e-2)
    out_clean = canonical_gibbs_50k_surprisal_batch(protos, P, b, Z_cc, tids, beta=12.0)
    v_orth = rng.standard_normal((4, D_w))
    v_orth -= (v_orth @ protos.T) @ protos
    v_orth /= np.linalg.norm(v_orth, axis=1, keepdims=True)
    p_noisy = np.cos(np.deg2rad(50.0)) * protos + np.sin(np.deg2rad(50.0)) * v_orth
    out_noisy = canonical_gibbs_50k_surprisal_batch(p_noisy, P, b, Z_cc, tids, beta=12.0)
    assert out_clean["scored_vocab_size"] == V
    assert np.all(out_clean["pred_token_ids"] == tids)
    assert float(np.mean(out_noisy["surprisals"])) > float(np.mean(out_clean["surprisals"])) + 0.15


def test_autoregressive_o256_and_matched_shrunk_abelian_mouth() -> None:
    rng = np.random.default_rng(1806)
    V, D_lang, D_amb = 400, 64, 16
    Z_cc = rng.standard_normal((V, D_lang))
    Z_cc /= np.linalg.norm(Z_cc, axis=1, keepdims=True)
    eos_id = 5
    Q, _ = np.linalg.qr(rng.standard_normal((D_amb, 4)))
    thoughts = Q.T
    seqs = [
        [10, 20, 30, eos_id],
        [10, 21, 31, eos_id],
        [11, 22, 30, eos_id],
        [11, 23, 31, eos_id],
    ]
    X_tr = np.repeat(thoughts, 8, axis=0)
    S_tr = [s for s in seqs for _ in range(8)]
    m_na = fit_autoregressive_o256_mouth(X_tr, S_tr, Z_cc, shrink_lambda=0.15, seed=1807)
    m_ab = fit_autoregressive_abelian_mouth(X_tr, S_tr, Z_cc, shrink_lambda=0.15, seed=1807)
    m_ab_0 = fit_autoregressive_abelian_mouth(X_tr, S_tr, Z_cc, shrink_lambda=0.0, seed=1807)
    assert m_na["shrink_lambda"] == 0.15
    assert m_ab["shrink_lambda"] == 0.15
    assert m_na["max_orth_err"] < 1e-12
    assert m_ab["max_orth_err"] < 1e-12
    assert m_ab["max_comm_err"] < 1e-12
    # Confirm nonzero shrinkage actually modifies the Abelian operators cleanly
    diffs = [float(np.linalg.norm(m_ab["R_tok"][w] - m_ab_0["R_tok"][w])) for w in m_ab["R_tok"]]
    assert max(diffs) > 1e-4

    hits_na = 0
    for z, gt in zip(thoughts, seqs):
        sp = speak_autoregressive_o256_mouth(z, m_na, Z_cc, eos_id=eos_id, max_len=6)
        assert sp["scored_vocab_size"] == V
        assert sp["max_noether_step_err"] < 1e-12
        hits_na += int(sp["spoken_token_ids"] == gt)
    assert hits_na == 4


def test_c3_prime_intrinsic_homothety_ruler_and_hyperbolic_saddle_sign() -> None:
    res = calibrate_c3_prime_intrinsic_ruler(dim=64, n_pts=360, noise=0.01, k_nn=18, max_tri=1500, seed=42018)
    assert res["ruler_passed"] is True
    assert res["status"] == "RULER_PASSED"
    assert res["sphere_S2"]["K_hat"] >= 0.65
    assert res["sphere_S2"]["spearman"] >= 0.55
    assert abs(res["plane_R2"]["K_hat"]) < 0.35 and res["plane_R2"]["spearman"] < 0.40
    assert abs(res["cylinder"]["K_hat"]) < 0.35 and res["cylinder"]["spearman"] < 0.40
    assert abs(res["clifford_T2"]["K_hat"]) < 0.35 and res["clifford_T2"]["spearman"] < 0.40

    # Homothety check on a flat plane returns near-zero curvature
    rng = np.random.default_rng(1808)
    plane = np.c_[rng.uniform(-1, 1, (200, 2)), np.zeros((200, 6))]
    H = global_homothety_norm(plane)
    assert abs(float(np.sqrt(np.mean(np.sum(H * H, axis=1)))) - 1.0) < 1e-12
    curv_flat = run_c3_prime_intrinsic_curvature(plane, k_nn=12, max_tri=400, seed=1809)
    assert abs(curv_flat["K_hat"]) < 0.15

    # Hyperbolic saddle z = (x^2 - y^2) / 2 has strictly negative Gaussian curvature (K < 0)
    xy = rng.uniform(-1.0, 1.0, (400, 2))
    z_sad = 0.5 * (xy[:, 0] ** 2 - xy[:, 1] ** 2)
    saddle = np.c_[xy, z_sad]
    curv_sad = run_c3_prime_intrinsic_curvature(saddle, k_nn=14, max_tri=1000, seed=1810)
    assert curv_sad["K_hat"] < -0.05
    assert curv_sad["spearman"] < -0.20


def test_compute_auroc_exact_matches_known_values_and_ulp_ties() -> None:
    y = np.array([0, 0, 1, 1])
    assert abs(compute_auroc_exact(y, np.array([0.1, 0.2, 0.8, 0.9])) - 1.0) < 1e-12
    assert abs(compute_auroc_exact(y, np.array([0.9, 0.8, 0.2, 0.1])) - 0.0) < 1e-12
    assert abs(compute_auroc_exact(y, np.array([0.5, 0.5, 0.5, 0.5])) - 0.5) < 1e-12
    # Regression guard for P0-1: constant score + monotone 1e-15 float64 ULP drift MUST return exact 0.50!
    y_long = np.array([0] * 120 + [1] * 120, dtype=np.int64)
    s_ulp = np.full(240, 0.62, dtype=np.float64) + np.linspace(-2e-15, 2e-15, 240)
    assert compute_auroc_exact(y_long, s_ulp) == 0.5
    assert compute_auroc_exact(y_long, -s_ulp) == 0.5


def test_exp18_v11_seed_disjointness_and_zero_argmax_ast() -> None:
    import importlib.util
    from pathlib import Path

    foundation_root = Path(__file__).resolve().parents[2] / "foundation"
    if not (foundation_root / ".git").exists():
        pytest.skip("Sibling foundation/ git checkout not present in this standalone clone")

    bench_path = (
        Path(__file__).resolve().parents[1]
        / "experiments"
        / "exp_next_18_reflexive_c5_and_multitoken_mouth"
        / "bench_exp_next_18_reflexive_c5_and_mouth.py"
    )
    spec = importlib.util.spec_from_file_location("bench_exp18_mod", bench_path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    disj = mod.verify_seed_disjointness()
    assert disj["all_disjoint"] is True
    assert disj["overlap_dry_vs_conf"] == 0
    assert disj["overlap_vs_exp17"] == 0
    assert disj["n_exp17_checked"] > 8000
    assert disj["n_conf_enumerated"] > 10000
    ast_res = mod.audit_zero_argmax_ast()
    assert ast_res["pass"] is True
    assert ast_res["violations"] == []
