"""
Comprehensive unit, mathematical invariant, AST purity, R1–R9 adversarial regression,
and dual-mode (`python3` & `python3 -O`) test suite for `zero_nn.living_perturbation_sensor`
and its pre-registered experiment driver (v10).

Uses explicit `_expect(...)` checks (zero bare `assert`) so every single check executes
identically under both `python3` and `python3 -O`.
"""

from __future__ import annotations

import ast
import copy
import decimal
import math
from pathlib import Path
import subprocess
import sys

import numpy as np
import pytest

from zero_nn.living_perturbation_sensor import (
    LivingSensorConfig,
    LivingZeroNNPerturbationSensor,
    bessel_ratio_u1_vec,
    build_householder_reflection,
    compute_motion_lean_reference_bound,
    decode_covariant_two_view_motion,
    invert_sphere_exp_map_motion,
    solve_burg_anchors_pure_np,
    sphere_exp_map,
    sphere_log_map,
)
from experiments.living_zeronn_perturbation import exp_living_zeronn_perturbation_sensor as exp_mod

ROOT = Path(__file__).resolve().parents[1]
MODULE_PATH = ROOT / "zero_nn" / "living_perturbation_sensor.py"
DRIVER_PATH = ROOT / "experiments" / "living_zeronn_perturbation" / "exp_living_zeronn_perturbation_sensor.py"
BANNED_IMPORTS = {"scipy", "torch", "mlx", "transformers", "sklearn", "tensorflow", "jax", "keras", "pickle"}
BANNED_SELECTORS = {"argmax", "argmin", "argsort", "argpartition", "partition", "sorted", "sort"}


def _expect(cond: bool, msg: str = "assertion failed") -> None:
    if not bool(cond):
        raise AssertionError(msg)


def _make_sensor(
    seed: int = 7, N: int = 20, D: int = 10, **cfg_kw
) -> tuple[LivingZeroNNPerturbationSensor, np.random.Generator]:
    rng = np.random.default_rng(seed)
    X = rng.standard_normal((N, D))
    X /= np.linalg.norm(X, axis=1, keepdims=True)
    cfg = LivingSensorConfig(**cfg_kw)
    sensor = LivingZeroNNPerturbationSensor.from_anchor_embeddings(
        X, dormant_scale=0.02, config=cfg, birth_steps=1000, birth_tol=1e-6, require_converged=True
    )
    return sensor, rng


def _independent_bessel_ratio_100digit(x_float: float) -> decimal.Decimal:
    """
    Independent 100-digit stdlib `decimal` modified-Bessel power series `I_1(x) / I_0(x)`
    (completely independent of the sensor's Float64 continued fraction & Hankel asymptotic branches).
    """
    with decimal.localcontext() as ctx:
        ctx.prec = 100
        x = decimal.Decimal(x_float)
        if x == 0:
            return decimal.Decimal(0)
        half_x = x / decimal.Decimal(2)
        hx2 = half_x * half_x
        term0 = decimal.Decimal(1)
        s0 = term0
        s1 = term0
        k = 0
        while True:
            k += 1
            term0 = term0 * hx2 / decimal.Decimal(k * k)
            term1 = term0 / decimal.Decimal(k + 1)
            s0 += term0
            s1 += term1
            if term0 < s0 * decimal.Decimal("1e-90"):
                break
        return (half_x * s1) / s0


def test_ast_purity_sensor_and_driver():
    src = MODULE_PATH.read_text(encoding="utf-8")
    tree = ast.parse(src, filename=str(MODULE_PATH))
    asserts = [node.lineno for node in ast.walk(tree) if isinstance(node, ast.Assert)]
    _expect(not asserts, f"Sensor bare assert statements at lines {asserts}")

    found_imports: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                found_imports.add(alias.name.split(".")[0])
        elif isinstance(node, ast.ImportFrom) and node.module:
            found_imports.add(node.module.split(".")[0])
    bad_imp = found_imports & BANNED_IMPORTS
    _expect(not bad_imp, f"Sensor banned imports: {bad_imp}")

    bad_sel: list[tuple[int, str]] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Name) and node.id in BANNED_SELECTORS:
            bad_sel.append((node.lineno, node.id))
        elif isinstance(node, ast.Attribute) and node.attr in BANNED_SELECTORS:
            bad_sel.append((node.lineno, node.attr))
        elif isinstance(node, ast.Call):
            fn = node.func
            if isinstance(fn, ast.Name) and fn.id in ("max", "min"):
                for kw in node.keywords:
                    if kw.arg == "key":
                        bad_sel.append((node.lineno, f"{fn.id}(key=...)"))
    _expect(not bad_sel, f"Sensor banned selector/sort AST nodes: {bad_sel}")

    dsrc = DRIVER_PATH.read_text(encoding="utf-8")
    dtree = ast.parse(dsrc, filename=str(DRIVER_PATH))
    d_asserts = [node.lineno for node in ast.walk(dtree) if isinstance(node, ast.Assert)]
    _expect(not d_asserts, f"Driver bare assert statements at lines {d_asserts}")
    d_imp: set[str] = set()
    for node in ast.walk(dtree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                d_imp.add(alias.name.split(".")[0])
        elif isinstance(node, ast.ImportFrom) and node.module:
            d_imp.add(node.module.split(".")[0])
    _expect(not (d_imp & BANNED_IMPORTS), f"Driver banned imports: {d_imp & BANNED_IMPORTS}")


def test_bessel_u1_100digit_accuracy_subnormal_and_extensive_nogo():
    r4_counterexample = float.fromhex("0x1.19c348ad7d7dep+7")  # 140.88141386181718
    ks = np.array(
        [0.0, 1e-8, 1e-4, 0.25, 0.5, 1.0, 2.0, 4.0, 10.0, 32.5, 59.999, 60.0, 60.001, 100.000001, 129.631, r4_counterexample, 150.0, 250.0, 1000.0],
        dtype=np.float64,
    )
    vals = bessel_ratio_u1_vec(ks)
    _expect(vals[0] == 0.0, "R_U1(0) must be 0")
    _expect(bool(np.all(vals[1:] > 0.0)) and bool(np.all(vals < 1.0)), "R_U1 in (0, 1)")
    _expect(bool(np.all(np.diff(vals) > 0.0)), "R_U1 strictly increasing across tested grid")
    _expect(abs((vals[2] / ks[2]) - 0.5) < 1e-7, "R_U1'(0) == 1/2")

    with np.errstate(over="raise"):
        sub_v = float(bessel_ratio_u1_vec(np.array([1e-310]))[0])
    _expect(abs(sub_v - 0.5e-310) <= 1e-320, f"Subnormal Bessel failed: {sub_v}")

    for x_chk in (1e-8, 0.1, 1.0, 5.0, 32.5, 59.999, 60.0, 60.001, 100.000001, 129.631, r4_counterexample, 150.0, 250.0, 1000.0):
        got = float(bessel_ratio_u1_vec(np.array([x_chk]))[0])
        ref = _independent_bessel_ratio_100digit(x_chk)
        err = float(abs(decimal.Decimal(got) - ref))
        _expect(err <= 1e-15, f"Independent 100-digit Bessel error at K={x_chk}: {err:.3e}")

    for k in (0.1, 0.5, 1.5, 4.0):
        rk = float(bessel_ratio_u1_vec(np.array([k]))[0])
        for m in (2, 4, 8):
            _expect(float(bessel_ratio_u1_vec(np.array([m * k]))[0]) < m * rk - 1e-6, "Extensive No-Go")


def test_geodesic_edge_cases_overflow_every_boundary_and_capped_exclusion():
    Z_bad = np.array([[1.0, 0.0, 0.0], [0.0, 0.0, 0.0]], dtype=np.float64)
    with pytest.raises(ValueError):
        sphere_exp_map(Z_bad, np.zeros_like(Z_bad), 0.1)
    with pytest.raises(ValueError):
        sphere_log_map(Z_bad, np.ones_like(Z_bad))

    Z_eye = np.eye(3, dtype=np.float64)
    big_mat = np.full((3, 3), 1e200, dtype=np.float64)
    big_vec = np.full(10, 1e200, dtype=np.float64)
    with pytest.raises(ValueError):
        sphere_exp_map(big_mat, np.zeros_like(big_mat), 0.1)
    with pytest.raises(ValueError):
        sphere_exp_map(Z_eye, big_mat, 0.1)
    with pytest.raises(ValueError):
        decode_covariant_two_view_motion(Z_eye, big_mat)
    with pytest.raises(ValueError):
        compute_motion_lean_reference_bound(Z_eye, big_mat, np.array([1.0, 0.0, 0.0]))
    with pytest.raises(ValueError):
        compute_motion_lean_reference_bound(Z_eye, np.zeros((3, 3)), np.full(3, 1e200))
    sensor_ov, _ = _make_sensor(seed=3, N=12, D=10)
    with pytest.raises(ValueError):
        sensor_ov.burg_familiarity_and_surprise(big_vec)

    dec_z0 = decode_covariant_two_view_motion(Z_eye, np.zeros_like(Z_eye), abs_norm_floor=0.0, rel_norm_floor=0.0)
    _expect(not dec_z0.valid and dec_z0.n_active_sites == 0, "Zero residuals must stay inactive at zero floors")

    z0 = np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]], dtype=np.float64)
    z_anti = np.array([[-math.cos(5e-9), math.sin(5e-9), 0.0], [0.0, 1.0, 0.0]], dtype=np.float64)
    with pytest.raises(ValueError):
        sphere_log_map(z0, z_anti, return_antipodal_mask=False)
    lv, amask = sphere_log_map(z0, z_anti, return_antipodal_mask=True)
    _expect(bool(amask[0]) and not bool(amask[1]) and float(np.linalg.norm(lv[0])) == 0.0, "Near-antipode handling")

    rng = np.random.default_rng(77)
    Z = rng.standard_normal((10, 6)); Z /= np.linalg.norm(Z, axis=1, keepdims=True)
    V = rng.standard_normal((10, 6)); V -= np.sum(V * Z, axis=1, keepdims=True) * Z
    V /= np.linalg.norm(V, axis=1, keepdims=True)
    V[:3] *= 20.0; V[3:] *= 0.5
    Z_next, n_caps, cap_mask = sphere_exp_map(Z, V, dt=0.1, max_angle=1.45)
    _expect(n_caps == 3 and bool(np.all(cap_mask[:3])) and not bool(np.any(cap_mask[3:])), "Expected 3 capped sites")
    inv = invert_sphere_exp_map_motion(Z, Z_next, np.zeros_like(Z), dt=0.1, max_step_angle=1.45, capped_mask=cap_mask)
    _expect(inv["n_saturated"] == 3 and not bool(np.any(inv["eligible_mask"][:3])), "Capped sites must NOT be eligible")


def test_motion_lean_fitted_vs_reference_bound_and_mean_collision():
    rng = np.random.default_rng(123)
    Z = rng.standard_normal((16, 8)); Z /= np.linalg.norm(Z, axis=1, keepdims=True)
    F_end = rng.standard_normal((16, 8)) * 0.15; F_end -= np.sum(F_end * Z, axis=1, keepdims=True) * Z
    x_true = rng.standard_normal(8); x_true /= np.linalg.norm(x_true)
    dots = np.maximum(Z @ x_true, 0.0)
    F_ext = 0.8 * (dots * dots)[:, None] * (x_true[None, :] - (Z @ x_true)[:, None] * Z)
    Z_next, caps, cap_mask = sphere_exp_map(Z, F_end + F_ext, 0.1)
    _expect(caps == 0, "No caps expected")

    inv = invert_sphere_exp_map_motion(Z, Z_next, F_end, dt=0.1, capped_mask=cap_mask)
    dec = decode_covariant_two_view_motion(
        Z, inv["residuals"], eligible_mask=inv["eligible_mask"], saturated_mask=inv["saturated_mask"],
        near_zero_mask=inv["near_zero_mask"], below_dose_floor_mask=inv["below_dose_floor_mask"], require_third_site_cv=True,
    )
    _expect(dec.valid and dec.cross_validated_multiview and float(np.dot(dec.u_recovered, x_true)) > 1.0 - 1e-12, "Clean multiview CV")
    _expect(dec.max_fitted_plane_ratio_residual is not None and dec.max_fitted_plane_ratio_residual < 1e-10, "Fitted residual")
    ref_clean = compute_motion_lean_reference_bound(Z, inv["residuals"], x_true, eligible_mask=inv["eligible_mask"])
    _expect(ref_clean["all_pairs_satisfy_lean_bound"] and ref_clean["max_lean_reference_bound"] < 1e-10, "Clean Lean ref bound")

    Z_orth = np.eye(3, dtype=np.float64)
    x_orig = np.array([1.0, 1.0, 1.0]) / math.sqrt(3.0)
    x_disp = np.array([1.1, 0.95, 1.0]); x_disp /= np.linalg.norm(x_disp)
    r_disp = x_disp[None, :] - (Z_orth @ x_disp)[:, None] * Z_orth
    dec_disp = decode_covariant_two_view_motion(Z_orth, r_disp, require_third_site_cv=True)
    ref_disp = compute_motion_lean_reference_bound(Z_orth, r_disp, x_orig)
    _expect(dec_disp.valid and dec_disp.max_fitted_plane_ratio_residual < 1e-14, "Coherent displacement ~0 fitted residual")
    _expect(ref_disp["all_pairs_satisfy_lean_bound"] and ref_disp["max_actual_coeff_err"] > 0.05, "Ref bound catches real error")

    dec_fail = decode_covariant_two_view_motion(Z, np.zeros_like(Z))
    _expect(not dec_fail.valid and dec_fail.max_fitted_plane_ratio_residual is None, "Failed decode returns None residual")

    z_twins = np.array([[7.0, 5.0, 0.0], [7.0, -5.0, 0.0]], dtype=np.float64)
    z_twins /= np.linalg.norm(z_twins, axis=1, keepdims=True)
    x_plus = np.array([10.0, 2.0, 11.0]) / 15.0
    x_minus = np.array([10.0, -2.0, 11.0]) / 15.0
    _pr = lambda xv: (2.0 * (z_twins @ xv) ** 2)[:, None] * (xv[None, :] - (z_twins @ xv)[:, None] * z_twins)
    d_p = decode_covariant_two_view_motion(z_twins, _pr(x_plus), require_third_site_cv=False)
    d_m = decode_covariant_two_view_motion(z_twins, _pr(x_minus), require_third_site_cv=False)
    _expect(d_p.valid and d_m.valid and d_p.heldout_third_site_max_err is None, "2-site preserves None heldout err")
    _expect(float(np.linalg.norm(d_p.u_recovered - x_plus)) < 1e-14 and float(np.linalg.norm(d_m.u_recovered - x_minus)) < 1e-14, "Exact twins")


def test_exact_clone_2res_od_covariance_indep_birth_pure_meta_and_frozen_probe():
    sensor, rng = _make_sensor(seed=41, N=20, D=10)
    _expect(sensor.clone().state_digest() == sensor.state_digest(), "Bit-exact clone digest")
    _expect(sensor.endogenous_equilibrium_residual() < 2e-6, "Birth equilibrium streaming residual")

    s_sym, _ = _make_sensor(seed=41, N=20, D=10, living_k=True, living_a=False)
    v_in = rng.standard_normal(10); v_in /= np.linalg.norm(v_in)
    s_sym.stream_step(v_in, dt=0.1)
    _expect(float(np.linalg.norm(s_sym.f_site)) > 0.0 and float(np.linalg.norm(s_sym.s_site)) > 0.0 and float(np.linalg.norm(s_sym.A)) == 0.0, "Independent traces")

    s_m1 = LivingZeroNNPerturbationSensor(sensor.Z, np.zeros_like(sensor.K), config=LivingSensorConfig(use_meta_alignment=True))
    s_m0 = LivingZeroNNPerturbationSensor(sensor.Z, np.zeros_like(sensor.K), config=LivingSensorConfig(use_meta_alignment=False))
    s_m1.stream_step(v_in, dt=0.1); s_m0.stream_step(v_in, dt=0.1)
    _expect(float(np.linalg.norm(s_m1.K - s_m0.K, "fro")) < 1e-15, "Pure meta toggle at K=0")

    seq = [rng.standard_normal(10) for _ in range(6)]; seq = [v / np.linalg.norm(v) for v in seq]
    q_probe = rng.standard_normal(10); q_probe /= np.linalg.norm(q_probe)
    s_base = sensor.clone(); s_base.stream_sequence(seq, steps_per_item=4, dt=0.1)
    s_fp = exp_mod._clone_frozen_probe_from_living(s_base)
    k_before, a_before = s_fp.K.copy(), s_fp.A.copy()
    s_fp.stream_step(q_probe, dt=0.1, update_p_hist=False, update_couplings=True)
    _expect(np.array_equal(s_fp.K, k_before) and np.array_equal(s_fp.A, a_before), "Frozen-probe must keep K and A bit-frozen!")
    _expect(float(np.linalg.norm(s_fp._effective_a(), "fro")) > 0.0 or float(np.linalg.norm(a_before, "fro")) == 0.0, "Frozen-probe must still conduct learned A!")

    Q_ref = build_householder_reflection(10, seed=909)
    Q_rot, _ = np.linalg.qr(np.random.default_rng(910).standard_normal((10, 10)))
    if float(np.linalg.det(Q_rot)) < 0.0:
        Q_rot[:, 0] *= -1.0
    for dt_c, n_sub, n_stp in ((0.1, 4, 40), (0.05, 8, 80)):
        s_orig = sensor.clone()
        s_orig.stream_sequence(seq, steps_per_item=n_sub, dt=dt_c)
        d_pre = s_orig.state_digest()
        paired_orig = s_orig.probe_perturbation_paired_readouts(q_probe, dt=dt_c, n_steps=n_stp)
        ref_audit = s_orig.verify_onset_lean_reference_bound(q_probe, dt=dt_c)
        _expect(s_orig.state_digest() == d_pre and ref_audit["all_pairs_satisfy_lean_bound"], f"Zero mutation & Lean ref at dt={dt_c}")
        _expect(abs(float(np.sum(paired_orig.frontier.site_weights)) - float(np.sum(paired_orig.flat_gain_matched.site_weights))) <= 1e-13, "L1 match")
        for Q in (Q_ref, Q_rot):
            s_q = sensor.clone(); s_q.apply_orthogonal_frame(Q)
            s_q.stream_sequence([Q @ v for v in seq], steps_per_item=n_sub, dt=dt_c)
            pq = s_q.probe_perturbation_paired_readouts(Q @ q_probe, dt=dt_c, n_steps=n_stp)
            _expect(
                float(np.linalg.norm(pq.frontier.bivector_integral - Q @ paired_orig.frontier.bivector_integral @ Q.T, ord="fro")) < 1e-12,
                f"Conditional O(D) bivector covariance failed at dt={dt_c}",
            )

    Z0, K0, X_init, _, _ = exp_mod._make_birth_world(1001, N=16, D=10)
    cfg = LivingSensorConfig()
    for Q in (Q_ref, Q_rot):
        Z_ind, binfo = solve_burg_anchors_pure_np(
            K0, dim=10, alpha_burg=cfg.alpha_burg, eps_anc_scale=cfg.eps_anc_scale,
            gamma_mean=cfg.gamma_mean, d0_norm=cfg.d0_norm, coupling_norm_mode=cfg.coupling_norm_mode,
            steps=1000, dt=0.25, tol=1e-6, Z_init=X_init @ Q.T,
        )
        _expect(bool(binfo["converged"]), "Independent transformed-input birth solve must converge")
        m_ind = LivingZeroNNPerturbationSensor(Z_ind, K0, config=cfg)
        _expect(m_ind.endogenous_equilibrium_residual() < 2e-6, "Independent birth residual < 2e-6")
        gram_err = float(np.linalg.norm(Z_ind @ Z_ind.T - Z0 @ Z0.T, ord="fro"))
        proc_err = exp_mod._procrustes_aligned_err(Z_ind, Z0 @ Q.T)
        _expect(math.isfinite(gram_err) and gram_err < 1e-2 and math.isfinite(proc_err) and proc_err < 1e-2, "Independent birth diagnostics bounded")


def test_both_gates_cauchy_bounds_cold_unseen_and_birth_isometric_lbfgs():
    rng = np.random.default_rng(88)
    X = rng.standard_normal((24, 12)); X /= np.linalg.norm(X, axis=1, keepdims=True)
    K0 = np.maximum(X @ X.T, 0.0) * 0.02; np.fill_diagonal(K0, 0.0)
    Z0, binfo = solve_burg_anchors_pure_np(K0, dim=12, Z_init=X, tol=1e-6)
    _expect(bool(binfo["converged"]) and binfo["max_endogenous_tangent"] < 1e-6, "Birth solver convergence")

    sensor = LivingZeroNNPerturbationSensor(Z0, K0, config=LivingSensorConfig())
    _expect(sensor.endogenous_equilibrium_residual() < 2e-6, "Post-construction streaming residual")
    Q_orth, _ = np.linalg.qr(rng.standard_normal((12, 4)))
    mu_a, mu_b, mu_c, mu_unseen = Q_orth[:, 0], Q_orth[:, 1], Q_orth[:, 2], Q_orth[:, 3]
    q_seen = (mu_a + mu_b + mu_c) / math.sqrt(3.0)

    cold = sensor.probe_perturbation(q_seen, dt=0.1, n_steps=80)
    _expect(cold.burg_familiarity < 1e-14 and cold.transient_mass < 1e-14 and not cold.matrix_gate_open and not cold.cue_response_gate_open, "Cold")
    sensor.stream_sequence([mu_a] * 4 + [mu_b] * 4 + [mu_c] * 4, steps_per_item=6, dt=0.1)
    _expect(sensor.verify_sherman_morrison_telescoping() < 1e-12, "SM telescoping")
    unseen = sensor.probe_perturbation(mu_unseen, dt=0.1, n_steps=80)
    _expect(unseen.burg_familiarity < 1e-14 and unseen.transient_mass < 1e-14 and not unseen.matrix_gate_open and not unseen.cue_response_gate_open, "Unseen")
    short = sensor.probe_perturbation(q_seen, dt=0.1, n_steps=40)
    _expect(short.power_noise_ratio <= 4.0 + 1e-12 and short.cue_power_noise_ratio <= 4.0 + 1e-12 and not short.matrix_gate_open and not short.cue_response_gate_open, "Cauchy bound")
    seen = sensor.probe_perturbation(q_seen, dt=0.1, n_steps=80)
    _expect(seen.matrix_gate_open and seen.cue_response_gate_open, "Seen T=8.0 opens both gates")


def test_r3_donor_displacement_invariance_invalid_zero_accounting_and_rms():
    rng = np.random.default_rng(19)
    Q, _ = np.linalg.qr(rng.standard_normal((4, 4)))
    R1 = [Q[:, i] for i in range(4)]
    sR = sum(R1)
    base_sep = None
    for t in (0.0, 1.0, 10.0, 100.0):
        R2 = [R1[i] + t * sR for i in range(4)]
        sc = exp_mod._score_4way_donor_unified(
            R1, R2, rel_noise_std=0.0, abs_noise_frob=0.0,
            rng_rel=np.random.default_rng(1), rng_abs=np.random.default_rng(2), is_skew_matrix=False,
        )
        if base_sep is None:
            base_sep = sc["centered_net_donor_separation"]
        _expect(abs(sc["centered_net_donor_separation"] - base_sep) < 1e-11, f"Not displacement invariant at t={t}")

    sc_const = exp_mod._score_4way_donor_unified(
        [np.array([1.0, 1.0])] * 4, [np.array([-1.0, -1.0])] * 4, rel_noise_std=0.0, abs_noise_frob=0.0,
        rng_rel=np.random.default_rng(1), rng_abs=np.random.default_rng(2), is_skew_matrix=False,
    )
    _expect(sc_const["clean_acc"] == 0.0 and abs(sc_const["centered_net_donor_separation"]) < 1e-14, "Constant shift must give 0")

    v = np.array([1.0, 1.0])
    sc_zv = exp_mod._score_4way_donor_unified(
        [np.zeros(2), v, v, v], [np.zeros(2), v, v, v], rel_noise_std=0.0, abs_noise_frob=0.0,
        rng_rel=np.random.default_rng(1), rng_abs=np.random.default_rng(2), is_skew_matrix=False,
    )
    _expect(
        sc_zv["clean_acc"] == 0.0 and sc_zv["n_prototype_failures"] == 1 and sc_zv["n_abstentions"] == 1
        and not sc_zv["complete_coverage"] and sc_zv["centered_net_donor_separation"] == 0.0 and sc_zv["cosine_margin"] == 0.0,
        f"[0,v,v,v] exploit must yield 0 separation & 0 margin: {sc_zv}",
    )

    sc_inv_all = exp_mod._score_4way_donor_unified(
        R1, R1, rel_noise_std=0.0, abs_noise_frob=0.0,
        rng_rel=np.random.default_rng(1), rng_abs=np.random.default_rng(2), is_skew_matrix=False,
        valid_1=[False, False, False, False], valid_2=[True, True, True, True],
    )
    _expect(
        sc_inv_all["n_prototype_failures"] == 4 and sc_inv_all["centered_net_donor_separation"] == 0.0 and sc_inv_all["cosine_margin"] == 0.0,
        "Invalid prototypes must yield 0 separation & 0 margin",
    )

    r1_un = [np.array([1.0, 0.0]), np.array([0.0, 1.0]), np.array([-1.0, 0.0]), np.array([0.0, -5.0])]
    sc_un = exp_mod._score_4way_donor_unified(
        r1_un, r1_un, rel_noise_std=0.10, abs_noise_frob=0.01,
        rng_rel=np.random.default_rng(1), rng_abs=np.random.default_rng(2), is_skew_matrix=False,
    )
    _expect(abs(sc_un["rms_rep_norm"] - math.sqrt(7.0)) < 1e-14, "RMS norm sqrt(7)")
    _expect(not exp_mod._wilcoxon_favorable_pass({"favorable_direction": True, "mean_diff": 1.0, "median_diff": 1.0, "w_plus": 10.0, "w_max": 10.0, "p_two_sided": -0.01, "p_holm": -0.01, "n": 24}, expected_n=24), "Negative p must fail")
    _expect(not exp_mod._wilcoxon_favorable_pass({"favorable_direction": True, "mean_diff": 1.0, "median_diff": 1.0, "w_plus": 1.0, "w_max": 1.0, "p_two_sided": 1e-5, "p_holm": 1e-5, "n": 1}, expected_n=24), "Wrong n must fail")


def test_r4_transplants_6pair_prose_disjointness_and_shared_order_permutation(monkeypatch):
    Z0, K0, _, rng, _ = exp_mod._make_birth_world(1000, N=16, D=8)
    Q_orth, _ = np.linalg.qr(rng.standard_normal((8, 4)))
    ma, mb, mc = Q_orth[:, 0], Q_orth[:, 1], Q_orth[:, 2]
    q = (ma + mb + mc) / math.sqrt(3.0)
    s_ab = LivingZeroNNPerturbationSensor(Z0, K0, config=LivingSensorConfig())
    s_ba = LivingZeroNNPerturbationSensor(Z0, K0, config=LivingSensorConfig())
    s_ab.stream_sequence([ma, ma, mb, mb, mc], steps_per_item=4, dt=0.1)
    s_ba.stream_sequence([mb, mb, ma, ma, mc], steps_per_item=4, dt=0.1)
    P_can = 0.5 * (s_ab.P_hist + s_ba.P_hist)

    for mode in ("KA_only", "K_only", "A_only", "trace_only", "matched_null"):
        ta, zga, pga = exp_mod._make_isolated_transplant(s_ab, Z_ref=Z0, K_ref=K0, P_hist_canon=P_can, mode=mode)
        tb, zgb, pgb = exp_mod._make_isolated_transplant(s_ba, Z_ref=Z0, K_ref=K0, P_hist_canon=P_can, mode=mode)
        _expect(zga == 0.0 and zgb == 0.0 and pga < 1e-11 and pgb < 1e-11, f"Transplant {mode}")
        if mode == "matched_null":
            ra = ta.probe_perturbation(q, dt=0.1, n_steps=40).bivector_integral
            rb = tb.probe_perturbation(q, dt=0.1, n_steps=40).bivector_integral
            _expect(float(np.linalg.norm(ra - rb, "fro")) < 1e-14, "matched_null 0 diff")

    word_vecs, _, meta = exp_mod.build_train_only_prose_manifold(dim=12)
    for k in (
        "train_dry_sentence_overlap", "train_hist_sentence_overlap", "train_conf_sentence_overlap",
        "dry_hist_sentence_overlap", "dry_conf_sentence_overlap", "historical_dev_conf_sentence_overlap",
        "all_6_split_pairs_retained_token_overlap", "unseen_law_vocab_leaks_all_4_splits",
    ):
        _expect(meta[k] == 0, f"Expected {k} == 0")
    _expect(
        meta["historical_v2_18sent_sha256"] == "9f149bd7572f5ce7701c348222c1fa297c1e8bc61b6d741dcad418e663528a9c",
        "Archived v2 18-sentence digest mismatch",
    )
    _expect(meta["conf_unique_order_narratives"] == 16 and meta["conf_unique_unordered_donor_pairs"] == 16, "16/16 unique narratives")

    with monkeypatch.context() as mp:
        mp.setattr(exp_mod, "HISTORICAL_DEV_PROSE_SENTENCES", exp_mod.HISTORICAL_DEV_PROSE_SENTENCES + (exp_mod.TRAIN_PROSE_DOCS["astronomy"][0],))
        with pytest.raises(RuntimeError):
            exp_mod.build_train_only_prose_manifold(dim=12)
    with monkeypatch.context() as mp:
        mp.setattr(exp_mod, "HISTORICAL_DEV_PROSE_SENTENCES", exp_mod.HISTORICAL_DEV_PROSE_SENTENCES + (exp_mod.DRY_HELD_OUT_PROSE_PASSAGES["astronomy"][0],))
        with pytest.raises(RuntimeError):
            exp_mod.build_train_only_prose_manifold(dim=12)
    with monkeypatch.context() as mp:
        mp.setattr(exp_mod, "HISTORICAL_DEV_PROSE_SENTENCES", exp_mod.HISTORICAL_DEV_PROSE_SENTENCES + ("A unique historical sentence mentioning certiorari clearly.",))
        with pytest.raises(RuntimeError):
            exp_mod.build_train_only_prose_manifold(dim=12)

    _expect(exp_mod._shared_order_permutation_indices(5, [0, 1, 2, 3, 4]) == [0, 1, 2, 3, 4], "Identity equal length")
    _expect(exp_mod._shared_order_permutation_indices(7, [0, 1, 2, 3, 4]) == [0, 1, 2, 3, 4, 5, 6], "Identity longer")
    _expect(exp_mod._shared_order_permutation_indices(3, [0, 1, 2, 3, 4]) == [0, 1, 2], "Identity shorter")
    _expect(exp_mod._shared_order_permutation_indices(4, [2, 0, 3, 1]) == [2, 0, 3, 1], "Non-self-inverse 4-cycle")
    longer = exp_mod._shared_order_permutation_indices(6, [2, 0, 3, 1])
    _expect(longer == [3, 4, 0, 1, 5, 2] and sorted(longer) == list(range(6)), f"Unequal longer failed: {longer}")
    shorter = exp_mod._shared_order_permutation_indices(3, [2, 0, 3, 1])
    _expect(sorted(shorter) == [0, 1, 2], f"Unequal shorter bijection failed: {shorter}")
    prng = np.random.default_rng(2026)
    for da, db, i1, i2, _, _, _ in exp_mod.DRY_PROSE_ORDER_SCENARIOS:
        b1 = [w for w in exp_mod._tokenize_content(exp_mod.DRY_HELD_OUT_PROSE_PASSAGES[da][i1]) + exp_mod._tokenize_content(exp_mod.DRY_HELD_OUT_PROSE_PASSAGES[db][i1]) if w in word_vecs]
        b2 = [w for w in exp_mod._tokenize_content(exp_mod.DRY_HELD_OUT_PROSE_PASSAGES[da][i2]) + exp_mod._tokenize_content(exp_mod.DRY_HELD_OUT_PROSE_PASSAGES[db][i2]) if w in word_vecs]
        ref_p = exp_mod._sattolo_derangement(list(range(len(b1))), prng)
        out_idx = exp_mod._shared_order_permutation_indices(len(b2), ref_p)
        _expect(sorted(out_idx) == list(range(len(b2))), "Dry scenario shared-order bijection")
        if len(b1) == len(b2):
            _expect(out_idx == ref_p, "Equal-length dry scenario must apply exact ref_p")
        _expect(sorted(b2[i] for i in out_idx) == sorted(b2), "Complete token preservation")


def test_gram_closed_verdict_engine_blocks_all_r2_through_r6_attacks():
    """
    Construct a 100% physically realizable 24/24/16 confirmatory bundle where EVERY gated order arm
    derives BOTH its gate determinants AND its order scores from the EXACT SAME 2-half piecewise
    skew-symmetric trajectory, EVERY static readout uses exact production formulas, and EVERY donor
    arm uses real 8-vector/skew-matrix constructions + exact derangements. Verify it passes 8/8,
    then inject EVERY Astra R2–R6 adversarial attack and confirm 100% fail-closed rejection!
    """
    skew_basis = []
    for k in range(6):
        B = np.zeros((12, 12), dtype=np.float64)
        B[2 * k, 2 * k + 1] = 1.0 / math.sqrt(2.0)
        B[2 * k + 1, 2 * k] = -1.0 / math.sqrt(2.0)
        skew_basis.append(B)

    # Unit probe vector q_hat aligned with planes B0, B1, B2 -> ||B_k @ q_hat||^2 == 1/6 <= 0.5!
    q_hat = np.zeros(12, dtype=np.float64)
    q_hat[0] = 1.0 / math.sqrt(3.0)
    q_hat[2] = 1.0 / math.sqrt(3.0)
    q_hat[4] = 1.0 / math.sqrt(3.0)

    def _static_pull_prod(Z: np.ndarray, q: np.ndarray) -> np.ndarray:
        dots = np.maximum(Z @ q, 0.0)
        v = dots @ Z
        n = float(np.linalg.norm(v))
        return v / n if n > 1e-12 else np.zeros_like(v)

    def _gate_from_trajectory(
        T_int: np.ndarray, *, osc_orth: float, cue_exposure: float
    ) -> dict[str, object]:
        """
        Exact 2-half piecewise-constant trajectory over T=8.0:
          t in [0, 4]: T_k = T_int/8 + (osc_orth/8)*B_osc
          t in [4, 8]: T_k = T_int/8 - (osc_orth/8)*B_osc
        where B_osc = skew_basis[5] is orthogonal to span(B0..B4) and to q_hat!
        Produces exact T_int integral, exact Minkowski/Cauchy-Schwarz/skew-contraction bounds,
        and exact gate Booleans matching LivingSensorConfig!
        """
        B_osc = skew_basis[5]
        # Add cue-orthogonal oscillation along B_osc (plus optional small cue osc along B3)
        T1 = (T_int / 8.0) + (osc_orth / 8.0) * B_osc
        T2 = (T_int / 8.0) - (osc_orth / 8.0) * B_osc
        if osc_orth > 0.0:
            # Also oscillate along cue direction so cue power ratio is simultaneously <= 4 when osc_orth >= ||T_int||!
            T1 = T1 + (osc_orth / 8.0) * (skew_basis[0] if float(np.linalg.norm(T_int @ q_hat)) > 0 else 0.0)
            T2 = T2 - (osc_orth / 8.0) * (skew_basis[0] if float(np.linalg.norm(T_int @ q_hat)) > 0 else 0.0)
        # Re-check integral: 4*T1 + 4*T2 == T_int IDENTICALLY!
        cur_pow = float(np.sum(T_int * T_int))
        n1_sq = float(np.sum(T1 * T1))
        n2_sq = float(np.sum(T2 * T2))
        noise_pow = 4.0 * n1_sq + 4.0 * n2_sq
        mass = 4.0 * math.sqrt(n1_sq) + 4.0 * math.sqrt(n2_sq)
        ratio = cur_pow / max(noise_pow, 1e-30) if noise_pow > 1e-30 else 0.0

        v_int = T_int @ q_hat
        v1 = T1 @ q_hat
        v2 = T2 @ q_hat
        cue_cur_pow = float(np.dot(v_int, v_int))
        v1_sq = float(np.dot(v1, v1))
        v2_sq = float(np.dot(v2, v2))
        cue_noise_pow = 4.0 * v1_sq + 4.0 * v2_sq
        cue_mass = 4.0 * math.sqrt(v1_sq) + 4.0 * math.sqrt(v2_sq)
        cue_ratio = cue_cur_pow / max(cue_noise_pow, 1e-30) if cue_noise_pow > 1e-30 else 0.0

        mat_open = bool((mass >= 0.15) and (cur_pow > 4.0 * noise_pow))
        cpow_open = bool((cue_mass >= 0.05) and (cue_cur_pow > 4.0 * cue_noise_pow))
        cresp_open = bool((cue_exposure >= 1.0) and cpow_open)
        return {
            "onset_valid": True,
            "current_power": cur_pow,
            "noise_power": noise_pow,
            "power_noise_ratio": ratio,
            "transient_mass": mass,
            "cue_current_power": cue_cur_pow,
            "cue_noise_power": cue_noise_pow,
            "cue_power_noise_ratio": cue_ratio,
            "cue_transient_mass": cue_mass,
            "cue_exposure_mass": float(cue_exposure),
            "matrix_gate_open": mat_open,
            "cue_power_gate_open": cpow_open,
            "cue_response_gate_open": cresp_open,
        }

    def _mk_onset(cos_vals=(1.0, 1.0, 1.0, 1.0), with_lean=False):
        o = {
            "n_total": 4, "n_valid": 4, "n_multiview_cv": 4,
            "probe_onset_valid": [True, True, True, True],
            "raw_cos_values": list(cos_vals), "median_raw_cos": float(np.median(cos_vals)),
            "max_fitted_plane_ratio_residual": 1e-11, "max_heldout_third_site_err": 1e-11,
            "total_step_caps": 0, "abstain_reasons": {"OK_MULTIVIEW_CV": 4},
        }
        if with_lean:
            o.update({"max_lean_reference_bound": 1e-11, "max_actual_coeff_err": 1e-11, "all_pairs_satisfy_lean_bound": True})
        return o

    def _mk_traj_order_arm(
        amp: float, common: float, noise_orth: float, *,
        is_open: bool, is_f3: bool, same_rep: bool = False, zero_sep: bool = False,
        onset_dict: dict[str, object],
    ) -> tuple[dict[str, object], tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]]:
        B0, B1, B2 = skew_basis[0], skew_basis[1], skew_basis[2]
        if same_rep:
            r1a = common * B1; r1b = common * B1; r2a = common * B1; r2b = common * B1
        elif zero_sep:
            r1a = common * B1 + 0.5 * amp * B0; r1b = common * B1 - 0.5 * amp * B0
            r2a = common * B1 + noise_orth * B2; r2b = common * B1 - noise_orth * B2
        else:
            r1a = common * B1 + 0.5 * amp * B0; r1b = common * B1 - 0.5 * amp * B0
            r2a = common * B1 + 0.45 * amp * B0 + noise_orth * B2
            r2b = common * B1 - 0.45 * amp * B0 - noise_orth * B2

        sc = exp_mod._score_order_pair(r1a, r1b, r2a, r2b)
        osc = 0.0 if is_open else (2.5 * max(float(np.linalg.norm(r1a)), float(np.linalg.norm(r1b)), 0.1))
        exp_c = 3.0 if is_open else 0.2
        g_ab = _gate_from_trajectory(r1a, osc_orth=osc, cue_exposure=exp_c)
        g_ba = _gate_from_trajectory(r1b, osc_orth=osc, cue_exposure=exp_c)
        rec = {
            **sc,
            "gate_ab": g_ab, "gate_ba": g_ba,
            "matrix_gate_ab": g_ab["matrix_gate_open"], "matrix_gate_ba": g_ba["matrix_gate_open"],
            "cue_response_gate_ab": g_ab["cue_response_gate_open"], "cue_response_gate_ba": g_ba["cue_response_gate_open"],
            "cue_power_gate_ab": g_ab["cue_power_gate_open"], "cue_power_gate_ba": g_ba["cue_power_gate_open"],
            "onset": onset_dict,
        }
        if not is_f3:
            rec.update({
                "mass_ab": g_ab["transient_mass"], "mass_ba": g_ba["transient_mass"],
                "ratio_ab": g_ab["power_noise_ratio"], "cue_ratio_ab": g_ab["cue_power_noise_ratio"],
                "cue_exposure_ab": g_ab["cue_exposure_mass"],
            })
        return rec, (r1a, r1b, r2a, r2b)

    def _mk_unit_Z(rng: np.random.Generator) -> np.ndarray:
        Z = rng.standard_normal((24, 12))
        return Z / np.linalg.norm(Z, axis=1, keepdims=True)

    def _mk_f1_row(seed: int, cos_vals=(1.0, 1.0, 1.0, 1.0), *, include_train_cos: bool = True):
        rng = np.random.default_rng(int(seed) * 13 + 7)
        Z_base = _mk_unit_Z(rng)
        dZ = rng.standard_normal((24, 12)) * 0.08
        Z_ab1 = Z_base + dZ; Z_ab1 /= np.linalg.norm(Z_ab1, axis=1, keepdims=True)
        Z_ba1 = Z_base - dZ; Z_ba1 /= np.linalg.norm(Z_ba1, axis=1, keepdims=True)
        Z_ab2 = Z_base + 0.05 * dZ + rng.standard_normal((24, 12)) * 0.12; Z_ab2 /= np.linalg.norm(Z_ab2, axis=1, keepdims=True)
        Z_ba2 = Z_base - 0.05 * dZ + rng.standard_normal((24, 12)) * 0.12; Z_ba2 /= np.linalg.norm(Z_ba2, axis=1, keepdims=True)
        z_gap = float(np.linalg.norm(Z_ab1 - Z_ba1, "fro") / math.sqrt(24.0))

        shared_onset_flat = _mk_onset(cos_vals=cos_vals, with_lean=False)
        shared_onset_live = _mk_onset(cos_vals=cos_vals, with_lean=True)

        arms = {
            "static_full_Z": exp_mod._score_order_pair(Z_ab1, Z_ba1, Z_ab2, Z_ba2),
            "static_gram_ZZt": exp_mod._score_order_pair(Z_ab1 @ Z_ab1.T, Z_ba1 @ Z_ba1.T, Z_ab2 @ Z_ab2.T, Z_ba2 @ Z_ba2.T),
            "static_pull_q": exp_mod._score_order_pair(
                _static_pull_prod(Z_ab1, q_hat), _static_pull_prod(Z_ba1, q_hat),
                _static_pull_prod(Z_ab2, q_hat), _static_pull_prod(Z_ba2, q_hat),
            ),
        }

        live_rec, live_ts = _mk_traj_order_arm(0.65, 0.25, 0.10, is_open=True, is_f3=False, onset_dict=shared_onset_live)
        g_zero = _gate_from_trajectory(np.zeros((12, 12)), osc_orth=0.0, cue_exposure=0.0)
        live_rec.update({
            "cold_gate_obs": copy.deepcopy(g_zero), "unseen_gate_obs": copy.deepcopy(g_zero), "ood_gate_obs": copy.deepcopy(g_zero),
            "cold_matrix_gate": False, "cold_cue_response_gate": False, "cold_mass": 0.0,
            "unseen_matrix_gate": False, "unseen_cue_response_gate": False, "unseen_mass": 0.0,
            "ood_matrix_gate": False, "ood_cue_response_gate": False, "ood_mass": 0.0,
            "z_gap": z_gap,
        })
        arms["living_frontier_ro"] = live_rec
        arms["living_cue_vec"] = exp_mod._score_order_pair(*(t @ q_hat for t in live_ts))
        arms["living_flat_matched_ro"], _ = _mk_traj_order_arm(0.32, 0.25, 0.10, is_open=True, is_f3=False, onset_dict=copy.deepcopy(shared_onset_flat))

        perm_rec, perm_ts = _mk_traj_order_arm(0.08, 0.40, 0.15, is_open=False, is_f3=False, zero_sep=True, onset_dict=_mk_onset())
        arms["permuted_chance_null"] = perm_rec
        # Shared rep1 training history with permuted_chance_null (differing ONLY in rep2 — R7-P1-5!)
        p_r1a, p_r1b, _, _ = perm_ts
        ps_r2a = 0.40 * skew_basis[1] + 0.03 * skew_basis[0] + 0.05 * skew_basis[2]
        ps_r2b = 0.40 * skew_basis[1] - 0.03 * skew_basis[0] - 0.05 * skew_basis[2]
        ps_rec = dict(perm_rec)
        ps_rec.update(exp_mod._score_order_pair(p_r1a, p_r1b, ps_r2a, ps_r2b))
        ps_rec["onset"] = copy.deepcopy(perm_rec["onset"])
        arms["permuted_shared_order"] = ps_rec

        for arm in exp_mod.EXPECTED_F1_ARMS:
            if arm in arms:
                continue
            if arm == "trans_matched_null":
                arms[arm], _ = _mk_traj_order_arm(0.0, 0.10, 0.0, is_open=False, is_f3=False, same_rep=True, onset_dict=_mk_onset())
            elif arm == "trans_KA_only":
                arms[arm], _ = _mk_traj_order_arm(0.30, 0.25, 0.08, is_open=True, is_f3=False, onset_dict=_mk_onset())
            else:
                arms[arm], _ = _mk_traj_order_arm(0.03, 0.30, 0.05, is_open=False, is_f3=False, onset_dict=_mk_onset())

        row = {
            "seed": int(seed),
            "birth_endogenous_tangent": 1e-7,
            "max_transplant_z_gap": 0.0,
            "max_p_hist_ab_ba_comm_gap": 1e-14,
            "conditional_cov": {"reflection_max_err": 1e-14, "proper_rot_max_err": 1e-14, "trajectories_checked_per_transform": 4},
            "arms": arms,
        }
        if include_train_cos:
            row["train_contrast_inner_dt01_vs_dt005"] = float(live_rec["order_diff_gram_4x4"][1][1])
            row["train_contrast_cos_dt01_vs_dt005"] = 1.0
        return row

    def _mk_real_donor_skew(signal: float, common: float, rep_drift: float) -> tuple[list[np.ndarray], list[np.ndarray]]:
        B_c, B_d = skew_basis[4], skew_basis[5]
        r1 = [common * B_c + signal * skew_basis[i] for i in range(4)]
        r2 = [common * B_c + signal * skew_basis[i] + rep_drift * (0.25 * (i + 1)) * B_d for i in range(4)]
        return r1, r2

    def _score_real_donor(r1s, r2s, seed_local: int, *, is_skew: bool = True) -> dict[str, object]:
        return exp_mod._score_4way_donor_unified(
            r1s, r2s, rel_noise_std=0.10, abs_noise_frob=0.01,
            rng_rel=np.random.default_rng(seed_local * 2 + 1),
            rng_abs=np.random.default_rng(seed_local * 2 + 2),
            is_skew_matrix=is_skew,
        )

    def _mk_f2_row(seed: int):
        rng = np.random.default_rng(int(seed) * 17 + 3)
        Z0 = _mk_unit_Z(rng)
        Z_p1, Z_p2 = [], []
        for _ in range(4):
            d_i = rng.standard_normal((24, 12)) * 0.04
            z1 = Z0 + d_i; z1 /= np.linalg.norm(z1, axis=1, keepdims=True)
            z2 = Z0 + 0.5 * d_i + rng.standard_normal((24, 12)) * 0.06; z2 /= np.linalg.norm(z2, axis=1, keepdims=True)
            Z_p1.append(z1); Z_p2.append(z2)

        r1_live, r2_live = _mk_real_donor_skew(0.45, 0.30, 0.02)
        r1_flat, r2_flat = _mk_real_donor_skew(0.22, 0.30, 0.02)
        r1_ka, r2_ka = _mk_real_donor_skew(0.32, 0.30, 0.02)
        r1_sym, r2_sym = _mk_real_donor_skew(0.18, 0.35, 0.02)
        r1_weak, r2_weak = _mk_real_donor_skew(0.0004, 0.30, 0.0002)
        r1_null = [0.2 * skew_basis[4]] * 4
        r2_reassigned = [r2_live[1], r2_live[2], r2_live[3], r2_live[0]]

        arms = {
            "living_frontier_ro": _score_real_donor(r1_live, r2_live, int(seed) * 20 + 1),
            "living_flat_matched_ro": _score_real_donor(r1_flat, r2_flat, int(seed) * 20 + 2),
            "donor_reassigned_null": _score_real_donor(r1_live, r2_reassigned, int(seed) * 20 + 3),
            "static_full_Z": _score_real_donor(Z_p1, Z_p2, int(seed) * 20 + 4, is_skew=False),
            "static_gram_ZZt": _score_real_donor([z @ z.T for z in Z_p1], [z @ z.T for z in Z_p2], int(seed) * 20 + 5, is_skew=False),
            "static_pull_q": _score_real_donor([_static_pull_prod(z, q_hat) for z in Z_p1], [_static_pull_prod(z, q_hat) for z in Z_p2], int(seed) * 20 + 6, is_skew=False),
            "trans_KA_only": _score_real_donor(r1_ka, r2_ka, int(seed) * 20 + 7),
            "trans_K_only": _score_real_donor(r1_sym, r2_sym, int(seed) * 20 + 8),
            "trans_A_only": _score_real_donor(r1_weak, r2_weak, int(seed) * 20 + 9),
            "trans_trace_only": _score_real_donor(r1_weak, r2_weak, int(seed) * 20 + 10),
            "trans_matched_null": _score_real_donor(r1_null, r1_null, int(seed) * 20 + 11),
            "dyn_sym_clr_only": _score_real_donor(r1_sym, r2_sym, int(seed) * 20 + 12),
            "frozen_dormant_K": _score_real_donor(r1_weak, r2_weak, int(seed) * 20 + 13),
            "frozen_norm_matched_K": _score_real_donor(r1_weak, r2_weak, int(seed) * 20 + 14),
            "frozen_sym_chiral": _score_real_donor(r1_weak, r2_weak, int(seed) * 20 + 15),
            "permuted_donor_chance_null": _score_real_donor(r1_weak, [r2_weak[1], r2_weak[2], r2_weak[3], r2_weak[0]], int(seed) * 20 + 16),
        }
        return {
            "seed": int(seed),
            "birth_endogenous_tangent": 1e-7,
            "max_transplant_z_gap": 0.0,
            "max_p_hist_donor_gap": 1e-14,
            "arms": arms,
        }

    live_wvecs, _, live_prose_meta = exp_mod.build_train_only_prose_manifold()
    exp_ord_toks, exp_don_toks = exp_mod._expected_conf_prose_tokens(live_wvecs)

    def _mk_f3_rows():
        ord_rows, don_rows = [], []
        g_zero = _gate_from_trajectory(np.zeros((12, 12)), osc_orth=0.0, cue_exposure=0.0)
        for idx, seed in enumerate(exp_mod.CONF_F3_SEEDS):
            da, db, i1, i2, b1, b2, pw = exp_mod.CONF_PROSE_ORDER_SCENARIOS[idx]
            unseen_w = exp_mod.UNSEEN_LAW_WORDS[idx % len(exp_mod.UNSEEN_LAW_WORDS)]
            rng = np.random.default_rng(int(seed) * 19 + 5)
            Z0 = _mk_unit_Z(rng)
            dZ = rng.standard_normal((24, 12)) * 0.05
            Z_a1 = Z0 + dZ; Z_a1 /= np.linalg.norm(Z_a1, axis=1, keepdims=True)
            Z_b1 = Z0 - dZ; Z_b1 /= np.linalg.norm(Z_b1, axis=1, keepdims=True)
            Z_a2 = Z0 + 0.1 * dZ + rng.standard_normal((24, 12)) * 0.08; Z_a2 /= np.linalg.norm(Z_a2, axis=1, keepdims=True)
            Z_b2 = Z0 - 0.1 * dZ + rng.standard_normal((24, 12)) * 0.08; Z_b2 /= np.linalg.norm(Z_b2, axis=1, keepdims=True)

            o_arms = {
                "static_full_Z": exp_mod._score_order_pair(Z_a1, Z_b1, Z_a2, Z_b2),
                "static_gram_ZZt": exp_mod._score_order_pair(Z_a1 @ Z_a1.T, Z_b1 @ Z_b1.T, Z_a2 @ Z_a2.T, Z_b2 @ Z_b2.T),
                "static_pull_q": exp_mod._score_order_pair(
                    _static_pull_prod(Z_a1, q_hat), _static_pull_prod(Z_b1, q_hat),
                    _static_pull_prod(Z_a2, q_hat), _static_pull_prod(Z_b2, q_hat),
                ),
            }
            live_o, _ = _mk_traj_order_arm(0.45, 0.25, 0.08, is_open=True, is_f3=True, onset_dict=_mk_onset(with_lean=True))
            live_o.update({
                "cold_gate_obs": copy.deepcopy(g_zero), "unseen_gate_obs": copy.deepcopy(g_zero),
                "cold_matrix_gate": False, "cold_cue_response_gate": False,
                "unseen_matrix_gate": False, "unseen_cue_response_gate": False, "unseen_phi_burg": 0.0,
            })
            o_arms["living_frontier_ro"] = live_o
            o_arms["living_flat_matched_ro"], _ = _mk_traj_order_arm(0.25, 0.25, 0.08, is_open=True, is_f3=True, onset_dict=_mk_onset(with_lean=False))
            perm_o, perm_o_ts = _mk_traj_order_arm(0.08, 0.40, 0.15, is_open=False, is_f3=True, zero_sep=True, onset_dict=_mk_onset())
            o_arms["permuted_chance_null"] = perm_o
            po_r1a, po_r1b, _, _ = perm_o_ts
            pso_r2a = 0.40 * skew_basis[1] + 0.03 * skew_basis[0] + 0.05 * skew_basis[2]
            pso_r2b = 0.40 * skew_basis[1] - 0.03 * skew_basis[0] - 0.05 * skew_basis[2]
            pso_rec = dict(perm_o)
            pso_rec.update(exp_mod._score_order_pair(po_r1a, po_r1b, pso_r2a, pso_r2b))
            pso_rec["onset"] = copy.deepcopy(perm_o["onset"])
            o_arms["permuted_shared_order"] = pso_rec
            for arm in exp_mod.EXPECTED_F3_ORDER_ARMS:
                if arm in o_arms:
                    continue
                if arm == "trans_matched_null":
                    o_arms[arm], _ = _mk_traj_order_arm(0.0, 0.10, 0.0, is_open=False, is_f3=True, same_rep=True, onset_dict=_mk_onset())
                else:
                    o_arms[arm], _ = _mk_traj_order_arm(0.04, 0.25, 0.05, is_open=False, is_f3=True, onset_dict=_mk_onset())
            ord_rows.append({
                "seed": int(seed), "split": "confirmatory",
                "birth_endogenous_tangent": 1e-7, "max_transplant_z_gap": 0.0, "max_p_hist_order_gap": 1e-14,
                "pair": f"{da}_vs_{db}",
                "sentence_indices": {"rep1": int(i1), "rep2": int(i2), "bridge1": int(b1), "bridge2": int(b2)},
                "probe_word": pw, "unseen_oov_word": unseen_w,
                "per_stream_tokens": copy.deepcopy(exp_ord_toks[idx]),
                "arms": o_arms,
            })

            r1t, r2t, db1, db2, dpw = exp_mod.CONF_PROSE_DONOR_SCENARIOS[idx]
            Z_d1, Z_d2 = [], []
            for _ in range(4):
                di_n = rng.standard_normal((24, 12)) * 0.04
                z1 = Z0 + di_n; z1 /= np.linalg.norm(z1, axis=1, keepdims=True)
                z2 = Z0 + 0.4 * di_n + rng.standard_normal((24, 12)) * 0.07; z2 /= np.linalg.norm(z2, axis=1, keepdims=True)
                Z_d1.append(z1); Z_d2.append(z2)
            r1_l, r2_l = _mk_real_donor_skew(0.40, 0.30, 0.02)
            r1_fl, r2_fl = _mk_real_donor_skew(0.20, 0.30, 0.02)
            r1_w, r2_w = _mk_real_donor_skew(0.02, 0.35, 0.01)
            r1_n = [0.2 * skew_basis[4]] * 4
            d_arms = {
                "living_frontier_ro": _score_real_donor(r1_l, r2_l, int(seed) * 30 + 1),
                "living_flat_matched_ro": _score_real_donor(r1_fl, r2_fl, int(seed) * 30 + 2),
                "static_full_Z": _score_real_donor(Z_d1, Z_d2, int(seed) * 30 + 3, is_skew=False),
                "static_gram_ZZt": _score_real_donor([z @ z.T for z in Z_d1], [z @ z.T for z in Z_d2], int(seed) * 30 + 4, is_skew=False),
                "static_pull_q": _score_real_donor([_static_pull_prod(z, q_hat) for z in Z_d1], [_static_pull_prod(z, q_hat) for z in Z_d2], int(seed) * 30 + 5, is_skew=False),
                "trans_KA_only": _score_real_donor(r1_fl, r2_fl, int(seed) * 30 + 6),
                "trans_K_only": _score_real_donor(r1_w, r2_w, int(seed) * 30 + 7),
                "trans_A_only": _score_real_donor(r1_w, r2_w, int(seed) * 30 + 8),
                "trans_trace_only": _score_real_donor(r1_w, r2_w, int(seed) * 30 + 9),
                "trans_matched_null": _score_real_donor(r1_n, r1_n, int(seed) * 30 + 10),
                "frozen_dormant_K": _score_real_donor(r1_w, r2_w, int(seed) * 30 + 11),
                "frozen_norm_matched_K": _score_real_donor(r1_w, r2_w, int(seed) * 30 + 12),
                "permuted_donor_chance_null": _score_real_donor(r1_w, [r2_w[1], r2_w[2], r2_w[3], r2_w[0]], int(seed) * 30 + 13),
                "dyn_sym_clr_only": _score_real_donor(r1_w, r2_w, int(seed) * 30 + 14),
            }
            don_rows.append({
                "seed": int(seed), "split": "confirmatory",
                "birth_endogenous_tangent": 1e-7, "max_transplant_z_gap": 0.0, "max_p_hist_donor_gap": 1e-14,
                "narrative_indices": {"rep1": list(r1t), "rep2": list(r2t), "bridge1": int(db1), "bridge2": int(db2)},
                "probe_word": dpw,
                "per_stream_tokens": copy.deepcopy(exp_don_toks[idx]),
                "arms": d_arms,
            })
        return ord_rows, don_rows

    def _build_consistent_bundle(r1_01, r1_005, r2, r3o, r3d):
        f1 = {
            "n_worlds": 24,
            "birth_max_endogenous_tangent": float(max(r["birth_endogenous_tangent"] for r in (r1_01 + r1_005))),
            "max_transplant_z_gap": float(max(r["max_transplant_z_gap"] for r in (r1_01 + r1_005))),
            "max_p_hist_ab_ba_comm_gap": float(max(r["max_p_hist_ab_ba_comm_gap"] for r in (r1_01 + r1_005))),
            "max_matched_null_diff_norm": float(max(r["arms"]["trans_matched_null"]["diff_norm"] for r in (r1_01 + r1_005))),
            "summary_dt01": exp_mod._aggregate_f1_summary(r1_01),
            "summary_dt005": exp_mod._aggregate_f1_summary(r1_005),
            "blocks": exp_mod._compute_f1_blocks(r1_01, r1_005),
            "resolution_heldout_decision_flips_dt01_vs_dt005": exp_mod._compute_f1_heldout_flips(r1_01, r1_005),
            "resolution_train_contrast_reversals_dt01_vs_dt005": sum(1 for r in r1_01 if r["train_contrast_cos_dt01_vs_dt005"] <= 0.0),
            "paired_contrasts_holm": exp_mod._compute_f1_contrasts(r1_01),
            "conditional_post_birth_cov": {
                "dt01": {
                    "reflection_max_err": float(max(r["conditional_cov"]["reflection_max_err"] for r in r1_01)),
                    "proper_rot_max_err": float(max(r["conditional_cov"]["proper_rot_max_err"] for r in r1_01)),
                    "trajectories_checked_per_transform": sum(r["conditional_cov"]["trajectories_checked_per_transform"] for r in r1_01),
                },
                "dt005": {
                    "reflection_max_err": float(max(r["conditional_cov"]["reflection_max_err"] for r in r1_005)),
                    "proper_rot_max_err": float(max(r["conditional_cov"]["proper_rot_max_err"] for r in r1_005)),
                    "trajectories_checked_per_transform": sum(r["conditional_cov"]["trajectories_checked_per_transform"] for r in r1_005),
                },
            },
            "per_world_dt01": r1_01, "per_world_dt005": r1_005,
        }
        f2 = {
            "n_worlds": 24,
            "birth_max_endogenous_tangent": float(max(r["birth_endogenous_tangent"] for r in r2)),
            "max_transplant_z_gap": float(max(r["max_transplant_z_gap"] for r in r2)),
            "max_p_hist_donor_gap": float(max(r["max_p_hist_donor_gap"] for r in r2)),
            "summary": exp_mod._aggregate_f2_summary(r2),
            "paired_contrasts_holm": exp_mod._compute_f2_contrasts(r2),
            "per_world": r2,
        }
        f3 = {
            "split": "confirmatory", "n_scenarios": 16,
            "birth_max_endogenous_tangent": float(max(r["birth_endogenous_tangent"] for r in (r3o + r3d))),
            "max_p_hist_order_gap": float(max(r["max_p_hist_order_gap"] for r in r3o)),
            "max_p_hist_donor_gap": float(max(r["max_p_hist_donor_gap"] for r in r3d)),
            "max_transplant_z_gap": float(max(r["max_transplant_z_gap"] for r in (r3o + r3d))),
            "max_matched_null_diff_norm": float(max(r["arms"]["trans_matched_null"]["diff_norm"] for r in r3o)),
            "prose_manifold_meta": copy.deepcopy(live_prose_meta),
            "order_summary": exp_mod._aggregate_f3_order_summary(r3o),
            "donor_summary": exp_mod._aggregate_f3_donor_summary(r3d),
            "paired_contrasts_holm": exp_mod._compute_f3_contrasts(r3o, r3d),
            "per_scenario_order": r3o, "per_scenario_donor": r3d,
        }
        return f1, f2, f3

    r1_01 = [_mk_f1_row(s, include_train_cos=True) for s in exp_mod.CONF_F1_SEEDS]
    r1_005 = [_mk_f1_row(s, include_train_cos=False) for s in exp_mod.CONF_F1_SEEDS]
    r2 = [_mk_f2_row(s) for s in exp_mod.CONF_F2_SEEDS]
    r3o, r3d = _mk_f3_rows()
    f1_ok, f2_ok, f3_ok = _build_consistent_bundle(r1_01, r1_005, r2, r3o, r3d)
    v_ok = exp_mod.evaluate_preregistered_verdicts(f1_ok, f2_ok, f3_ok, is_confirmatory=True)
    _expect(v_ok["universal_integrity_ok"] and v_ok["all_passed"] and v_ok["passed_count"] == 8, f"Trajectory-closed bundle must pass 8/8: {v_ok}")

    def _expect_fail(desc: str, mut_fn, *, regen: bool = False, expect_integrity_fail: bool = True) -> None:
        a, b, c = copy.deepcopy(f1_ok), copy.deepcopy(f2_ok), copy.deepcopy(f3_ok)
        mut_fn(a, b, c)
        if regen:
            a, b, c = _build_consistent_bundle(
                a["per_world_dt01"], a["per_world_dt005"], b["per_world"], c["per_scenario_order"], c["per_scenario_donor"]
            )
        v = exp_mod.evaluate_preregistered_verdicts(a, b, c, is_confirmatory=True)
        _expect(not v["all_passed"], f"Verdict accepted attack '{desc}': {v}")
        if expect_integrity_fail:
            _expect((not v["universal_integrity_ok"]) and v["passed_count"] == 0, f"Attack '{desc}' must fail integrity (0/8): {v}")

    # R3–R5 core regressions
    _expect_fail("R3: fine frozen cue opening", lambda a, b, c: a["per_world_dt005"][0]["arms"]["frozen_norm_matched_K"].update({"cue_response_gate_ab": True}))
    _expect_fail("R4: fractional seed", lambda a, b, c: a["per_world_dt01"][0].update({"seed": float(exp_mod.CONF_F1_SEEDS[0]) + 0.4}))
    _expect_fail("R4: mutated F3 order indices", lambda a, b, c: c["per_scenario_order"][0]["sentence_indices"].update({"rep1": 5}))
    _expect_fail("R4: empty decision vec", lambda a, b, c: a["per_world_dt01"][0]["arms"]["living_frontier_ro"].update({"heldout_decision_vec": []}))
    _expect_fail("R5: 10**400 huge integer overflow", lambda a, b, c: a["per_world_dt01"][0]["arms"]["living_frontier_ro"].update({"mass_ab": 10**400}))
    _expect_fail("R5: float gate count 48.000000001", lambda a, b, c: a["summary_dt01"]["living_frontier_ro"].update({"matrix_gate_individual_count": 48.000000001}))
    _expect_fail("R5: fine birth_endogenous_tangent == 2e-6", lambda a, b, c: (a.update({"birth_max_endogenous_tangent": 2e-6}), a["per_world_dt01"][0].update({"birth_endogenous_tangent": math.nextafter(2e-6, 0.0)}), a["per_world_dt005"][0].update({"birth_endogenous_tangent": 2e-6})))

    # ALL Astra R6-P0-1 impossible gate power / mass / skew-contraction attacks!
    def _zero_noise_tiny_power(a, b, c):
        for r in a["per_world_dt01"] + a["per_world_dt005"]:
            lf = r["arms"]["living_frontier_ro"]
            for gk in ("gate_ab", "gate_ba"):
                lf[gk].update({"noise_power": 0.0, "power_noise_ratio": 0.0, "current_power": 1e-16, "cue_noise_power": 0.0, "cue_power_noise_ratio": 0.0, "cue_current_power": 2.5e-17})
            lf.update({"ratio_ab": 0.0, "cue_ratio_ab": 0.0})
    _expect_fail("R6-P0-1a: zero noise_power with 1e-16 current_power", _zero_noise_tiny_power, regen=True)
    _expect_fail("R6-P0-1b: transient_mass=100 violating M^2 <= 8*P_noise", lambda a, b, c: (a["per_world_dt01"][0]["arms"]["living_frontier_ro"].update({"mass_ab": 100.0}), a["per_world_dt01"][0]["arms"]["living_frontier_ro"]["gate_ab"].update({"transient_mass": 100.0})), regen=True)
    _expect_fail("R6-P0-1c: cue_current_power=1 violating 0.5*current_power skew contraction", lambda a, b, c: a["per_world_dt01"][0]["arms"]["living_frontier_ro"]["gate_ab"].update({"cue_current_power": 1.0, "cue_noise_power": 0.125, "cue_transient_mass": 1.0, "cue_power_noise_ratio": 8.0}), regen=True)

    # ALL Astra R6-P0-2 sub-tolerance accuracy & cosine-margin statistical manufacture attacks!
    _expect_fail("R6-P0-2a: frozen fixed_noisy_acc = 1.0 - 1e-13", lambda a, b, c: [r["arms"]["frozen_sym_chiral"].update({"fixed_noisy_acc": 1.0 - 1e-13}) for r in b["per_world"]], regen=True)
    _expect_fail("R6-P0-2b: negative fixed_noisy_acc = -1e-14", lambda a, b, c: b["per_world"][0]["arms"]["frozen_sym_chiral"].update({"fixed_noisy_acc": -1e-14}), regen=True)
    def _margin_subtol_manufacture(a, b, c):
        for r in b["per_world"]:
            r["arms"]["dyn_sym_clr_only"] = copy.deepcopy(r["arms"]["frozen_norm_matched_K"])
            r["arms"]["dyn_sym_clr_only"]["cosine_margin"] += 9e-11
    _expect_fail("R6-P0-2c: 9e-11 cosine_margin tie-break manufacture", _margin_subtol_manufacture, regen=True)
    def _margin_tiny_1e13_manufacture(a, b, c):
        for r in b["per_world"]:
            r["arms"]["dyn_sym_clr_only"] = copy.deepcopy(r["arms"]["frozen_norm_matched_K"])
            r["arms"]["dyn_sym_clr_only"]["cosine_margin"] += 1e-13
    _expect_fail("R6-P0-2d: 1e-13 sub-tolerance cosine_margin manufacture", _margin_tiny_1e13_manufacture, regen=True)

    # Astra R6-P0-3 fabricated centered donor separation 1e6!
    _expect_fail("R6-P0-3: fabricated centered_net_donor_separation = 1e6", lambda a, b, c: [r["arms"]["living_frontier_ro"].update({"centered_within_sep_norm": 0.0, "centered_between_sep_norm": 1e6, "centered_net_donor_separation": 1e6, "fisher_snr": 1e18}) for r in b["per_world"]], regen=True)

    # ALL Astra R6-P1-1 scale-aware Schur counterexamples!
    def _schur_5e10_attack(a, b, c):
        J = np.ones((4, 4)); I = np.eye(4)
        G_p = 5e-10 * I + (1.0 - 5e-10) * J
        C = 0.9 * J + 2e-5 * I
        G8 = np.block([[G_p, C.T], [C, np.eye(4)]])
        b["per_world"][0]["arms"]["frozen_dormant_K"].update({
            "donor_gram_8x8": G8.tolist(),
            "proto_gram_cos": G_p.tolist(), "clean_cos_matrix": C.tolist(),
            "proto_norms": [1.0] * 4, "eval_norms": [1.0] * 4, "rms_rep_norm": 1.0,
            "within_cos": 0.90002, "between_cos": 0.9, "cosine_margin": 0.00002, "clean_acc": 1.0,
        })
    _expect_fail("R6-P1-1a: lam=5e-10 Schur quad=1.41 > 1", _schur_5e10_attack, regen=True)

    def _singular_gram_attack(a, b, c):
        J = np.ones((4, 4)); I = np.eye(4)
        C = 0.5 * J + 1e-7 * I
        G8 = np.block([[J, C.T], [C, np.eye(4)]])
        b["per_world"][0]["arms"]["frozen_dormant_K"].update({
            "donor_gram_8x8": G8.tolist(),
            "proto_gram_cos": J.tolist(), "clean_cos_matrix": C.tolist(),
            "proto_norms": [1.0] * 4, "eval_norms": [1.0] * 4, "rms_rep_norm": 1.0,
            "within_cos": 0.5 + 1e-7, "between_cos": 0.5, "cosine_margin": 1e-7, "clean_acc": 1.0,
        })
    _expect_fail("R6-P1-1b: singular G=J with C=0.5J+1e-7I", _singular_gram_attack, regen=True)

    def _subcutoff_schur_1e13_attack(a, b, c):
        # Attempting to forge clean_cos_matrix / donor_gram_8x8 without a matching Euclidean witness MUST reject!
        J = np.ones((4, 4)); I = np.eye(4)
        G_p = 1e-13 * I + (1.0 - 1e-13) * J
        C = 0.9 * J + 3e-7 * I
        G8 = np.block([[G_p, C.T], [C, np.eye(4)]])
        b["per_world"][0]["arms"]["frozen_dormant_K"].update({
            "donor_gram_8x8": G8.tolist(),
            "proto_gram_cos": G_p.tolist(), "clean_cos_matrix": C.tolist(),
            "proto_norms": [1.0] * 4, "eval_norms": [1.0] * 4, "rms_rep_norm": 1.0,
            "within_cos": 0.9 + 3e-7, "between_cos": 0.9, "cosine_margin": 3e-7, "clean_acc": 1.0,
        })
    _expect_fail("Self-audit Schur: lam=1e-13 with C=0.9J+3e-7I (quad=3.51 > 1)", _subcutoff_schur_1e13_attack, regen=True)

    def _singular_tiny_5e14_attack(a, b, c):
        J = np.ones((4, 4)); I = np.eye(4)
        C = 0.5 * J + 5e-14 * I
        G8 = np.block([[J, C.T], [C, np.eye(4)]])
        b["per_world"][0]["arms"]["frozen_dormant_K"].update({
            "donor_gram_8x8": G8.tolist(),
            "proto_gram_cos": J.tolist(), "clean_cos_matrix": C.tolist(),
            "proto_norms": [1.0] * 4, "eval_norms": [1.0] * 4, "rms_rep_norm": 1.0,
            "within_cos": 0.5 + 5e-14, "between_cos": 0.5, "cosine_margin": 5e-14, "clean_acc": 1.0,
        })
    _expect_fail("Self-audit singular G=J with C=0.5J+5e-14I", _singular_tiny_5e14_attack, regen=True)

    # ALL Astra R6-P1-3 cross-arm donor consistency attacks + static_pull_q & living_cue_vec links!
    def _const_reassigned_attack(a, b, c):
        lf = b["per_world"][0]["arms"]["living_frontier_ro"]
        r1_c = [lf["rms_rep_norm"] * skew_basis[4]] * 4
        b["per_world"][0]["arms"]["donor_reassigned_null"] = _score_real_donor(r1_c, r1_c, 9999)
    _expect_fail("R6-P1-3a: non-derangement constant donor_reassigned_null", _const_reassigned_attack, regen=True)

    def _bad_static_full_z_norms(a, b, c):
        # Individual norms [1, 1, 1, sqrt(93)] keep RMS = sqrt(24) while violating ||Z|| = sqrt(24) per donor!
        scales = [1.0, 1.0, 1.0, math.sqrt(93.0)]
        vecs = [s * skew_basis[i] for i, s in enumerate(scales)]
        b["per_world"][0]["arms"]["static_full_Z"] = _score_real_donor(vecs, vecs, 8888)
    _expect_fail("R6-P1-3b: static_full_Z norms [1,1,1,sqrt(93)]", _bad_static_full_z_norms, regen=True)

    def _bad_static_pull_q_norm(a, b, c):
        vecs = [2.0 * np.eye(12)[i] for i in range(4)]
        b["per_world"][0]["arms"]["static_pull_q"] = _score_real_donor(vecs, vecs, 7777, is_skew=False)
    _expect_fail("Self-audit: static_pull_q non-unit norm ||v||=2", _bad_static_pull_q_norm, regen=True)

    def _bad_living_cue_vec_link(a, b, c):
        cv = a["per_world_dt01"][0]["arms"]["living_cue_vec"]
        a["per_world_dt01"][0]["arms"]["living_cue_vec"] = exp_mod._score_order_pair(
            2.0 * np.eye(12)[0], 2.0 * np.eye(12)[1], 2.0 * np.eye(12)[0], 2.0 * np.eye(12)[1]
        )
    _expect_fail("Self-audit: living_cue_vec disagrees with living_frontier_ro cue_current_power", _bad_living_cue_vec_link, regen=True)

    # ALL Astra R6-P1-4 locked CV & shared-onset & shared cue_exposure_mass attacks!
    _expect_fail("R6-P1-4a: OK_TWO_SITE_ONLY on flat arm under locked CV", lambda a, b, c: a["per_world_dt01"][0]["arms"]["living_flat_matched_ro"]["onset"].update({"n_multiview_cv": 0, "abstain_reasons": {"OK_TWO_SITE_ONLY": 4}, "max_heldout_third_site_err": None}), regen=True)
    _expect_fail("R6-P1-4b: flat onset cosines -1.0 disagreeing with paired frontier 1.0", lambda a, b, c: a["per_world_dt01"][0]["arms"]["living_flat_matched_ro"]["onset"].update({"raw_cos_values": [-1.0, -1.0, -1.0, -1.0], "median_raw_cos": -1.0}), regen=True)
    _expect_fail("Self-audit: flat cue_exposure_mass disagrees with paired frontier", lambda a, b, c: a["per_world_dt01"][0]["arms"]["living_flat_matched_ro"]["gate_ab"].update({"cue_exposure_mass": 9.0}), regen=True)

    # ---- ALL 10 Astra R7 Adversarial Attacks (4 P0, 5 P1, 1 P2) ----
    # R7-P0-1a: 1-ULP falsely closed frozen matrix gate!
    def _r7_p0_1_frozen_closed_ulp(a, b, c):
        arm = a["per_world_dt01"][0]["arms"]["frozen_norm_matched_K"]
        p_can = float(arm["order_diff_gram_4x4"][0][0])
        npw = math.nextafter(p_can / 4.0, 0.0)
        cp_bad = math.nextafter(p_can, 0.0)
        m_val = math.sqrt(8.0 * npw)
        arm["gate_ab"].update({
            "current_power": cp_bad, "noise_power": npw, "power_noise_ratio": cp_bad / npw,
            "transient_mass": m_val, "matrix_gate_open": False,
        })
        arm.update({"mass_ab": m_val, "ratio_ab": cp_bad / npw, "matrix_gate_ab": False})
    _expect_fail("R7-P0-1a: 1-ULP falsely closed frozen matrix gate", _r7_p0_1_frozen_closed_ulp, regen=True)

    # R7-P0-1b: 1-ULP falsely open living cue gate vs living_cue_vec!
    def _r7_p0_1_living_cue_ulp(a, b, c):
        lf = a["per_world_dt01"][0]["arms"]["living_frontier_ro"]
        cv_p = float(a["per_world_dt01"][0]["arms"]["living_cue_vec"]["order_diff_gram_4x4"][0][0])
        cnp = cv_p / 4.0
        ccp_bad = math.nextafter(cv_p, math.inf)
        cm = math.sqrt(8.0 * cnp)
        lf["gate_ab"].update({
            "cue_current_power": ccp_bad, "cue_noise_power": cnp, "cue_power_noise_ratio": ccp_bad / cnp,
            "cue_transient_mass": cm, "cue_power_gate_open": True, "cue_response_gate_open": True,
        })
        lf.update({"cue_ratio_ab": ccp_bad / cnp, "cue_power_gate_ab": True, "cue_response_gate_ab": True})
    _expect_fail("R7-P0-1b: 1-ULP falsely open living cue gate", _r7_p0_1_living_cue_ulp, regen=True)

    # R7-P0-2: 0.9999999999 centered-separation shrinkage with identical witness!
    def _r7_p0_2_gcd_shrink(a, b, c):
        fac = 0.9999999999
        sfac = math.sqrt(fac)
        for r in b["per_world"]:
            r["arms"]["living_flat_matched_ro"] = copy.deepcopy(r["arms"]["living_frontier_ro"])
            fl = r["arms"]["living_flat_matched_ro"]
            fl["centered_within_sep_norm"] *= sfac
            fl["centered_between_sep_norm"] *= sfac
            fl["centered_net_donor_separation"] *= sfac
    _expect_fail("R7-P0-2: 0.9999999999 centered-sep shrinkage with identical witness", _r7_p0_2_gcd_shrink, regen=True)

    # R7-P0-3: Rescaled singular Gram (s = 0.125, delta = 5e-14) forged without matching witness!
    def _r7_p0_3_rescaled_singular(a, b, c):
        s = 0.125
        J = np.ones((4, 4)); I = np.eye(4)
        for r in b["per_world"]:
            C = 0.5 * J + 5e-14 * I
            G8 = (s * s) * np.block([[J, C.T], [C, I]])
            r["arms"]["dyn_sym_clr_only"].update({
                "donor_gram_8x8": G8.tolist(),
                "proto_gram_cos": J.tolist(), "clean_cos_matrix": C.tolist(),
                "rel_noisy_cos_matrix": (0.5 * J).tolist(), "fixed_noisy_cos_matrix": (0.5 * J).tolist(),
                "proto_norms": [s] * 4, "eval_norms": [s] * 4, "rms_rep_norm": s,
                "within_cos": 0.5 + 5e-14, "between_cos": 0.5, "cosine_margin": 5e-14,
                "clean_acc": 1.0, "rel_noisy_acc": 0.0, "fixed_noisy_acc": 0.0,
            })
    _expect_fail("R7-P0-3: s=0.125 rescaled singular Gram delta=5e-14", _r7_p0_3_rescaled_singular, regen=True)

    # R7-P0-4a & 4b: Impossible noisy accuracy on duplicate prototypes ([B0,B0,B2,B3] and trans_matched_null)!
    def _r7_p0_4_dup_proto_noisy(a, b, c):
        dups = [skew_basis[0], skew_basis[0], skew_basis[2], skew_basis[3]]
        rec = _score_real_donor(dups, dups, 54321)
        _expect(rec["clean_acc"] == 0.5 and rec["fixed_noisy_acc"] <= 0.5, "Genuine dup proto must have <= 0.5 acc")
        rec["fixed_noisy_acc"] = 1.0
        b["per_world"][0]["arms"]["living_frontier_ro"] = rec
    _expect_fail("R7-P0-4a: impossible fixed_noisy_acc=1.0 on duplicate [B0,B0,B2,B3]", _r7_p0_4_dup_proto_noisy, regen=True)
    _expect_fail("R7-P0-4b: impossible fixed_noisy_acc=1.0 on trans_matched_null", lambda a, b, c: b["per_world"][0]["arms"]["trans_matched_null"].update({"fixed_noisy_acc": 1.0}), regen=True)

    # R7-P1-1: Joint matrix/cue trajectory variance (matrix ratio 8 vs cue ratio 6)!
    def _r7_p1_1_joint_var(a, b, c):
        lf = a["per_world_dt01"][0]["arms"]["living_frontier_ro"]
        g = lf["gate_ab"]
        # Matrix is already constant (ratio == 8); drop cue ratio to 6 by increasing cue_noise_power!
        new_cnp = g["cue_current_power"] / 6.0
        new_cm = math.sqrt(g["cue_current_power"])
        g.update({"cue_noise_power": new_cnp, "cue_power_noise_ratio": 6.0, "cue_transient_mass": new_cm})
        lf["cue_ratio_ab"] = 6.0
    _expect_fail("R7-P1-1: matrix ratio 8 with cue ratio 6 violates joint trajectory variance", _r7_p1_1_joint_var, regen=True)

    # R7-P1-2: 1e-5 scaled identity reassignment copied into donor_reassigned_null!
    def _r7_p1_2_scaled_identity_reassign(a, b, c):
        r1_s, r2_s = _mk_real_donor_skew(0.45e-5, 0.30e-5, 0.02e-5)
        rec_s = _score_real_donor(r1_s, r2_s, 67890)
        b["per_world"][0]["arms"]["living_frontier_ro"] = copy.deepcopy(rec_s)
        b["per_world"][0]["arms"]["donor_reassigned_null"] = copy.deepcopy(rec_s)
    _expect_fail("R7-P1-2: 1e-5 scaled identity reassignment in donor_reassigned_null", _r7_p1_2_scaled_identity_reassign, regen=True)

    # R7-P1-3: Zero static_gram_ZZt matrix!
    _expect_fail("R7-P1-3a: zero static_gram_ZZt in F1", lambda a, b, c: a["per_world_dt01"][0]["arms"].update({"static_gram_ZZt": exp_mod._score_order_pair(np.zeros((24, 24)), np.zeros((24, 24)), np.zeros((24, 24)), np.zeros((24, 24)))}), regen=True)
    _expect_fail("R7-P1-3b: zero static_gram_ZZt in F2", lambda a, b, c: b["per_world"][0]["arms"].update({"static_gram_ZZt": _score_real_donor([np.zeros((24, 24))] * 4, [np.zeros((24, 24))] * 4, 13579, is_skew=False)}), regen=True)

    # R7-P1-4: Impossible 1e6 CV residual and 1e6 cue_exposure_mass!
    def _r7_p1_4_cv_1e6(a, b, c):
        c["per_scenario_order"][0]["arms"]["living_frontier_ro"]["onset"]["max_heldout_third_site_err"] = 1e6
        c["per_scenario_order"][0]["arms"]["living_flat_matched_ro"]["onset"]["max_heldout_third_site_err"] = 1e6
    _expect_fail("R7-P1-4a: impossible 1e6 max_heldout_third_site_err on valid multiview probes", _r7_p1_4_cv_1e6, regen=True)
    def _r7_p1_4_cexp_1e6(a, b, c):
        c["per_scenario_order"][0]["arms"]["living_frontier_ro"]["gate_ab"]["cue_exposure_mass"] = 1e6
        c["per_scenario_order"][0]["arms"]["living_flat_matched_ro"]["gate_ab"]["cue_exposure_mass"] = 1e6
    _expect_fail("R7-P1-4b: impossible 1e6 cue_exposure_mass > 96", _r7_p1_4_cexp_1e6, regen=True)

    # R7-P1-5: Mismatched rep1 training history between permuted_chance_null & permuted_shared_order!
    _expect_fail("R7-P1-5: mismatched rep1 training history on permuted_shared_order", lambda a, b, c: a["per_world_dt01"][0]["arms"].update({"permuted_shared_order": _mk_traj_order_arm(0.03, 0.30, 0.05, is_open=False, is_f3=False, onset_dict=_mk_onset())[0]}), regen=True)

    # R7-P2-1: Direct unit assertions exercising Euclidean donor witness validation directly!
    w_sample = _score_real_donor([skew_basis[i] for i in range(4)], [skew_basis[i] for i in range(4)], 91919)
    _expect(exp_mod._validate_donor_arm_row("direct_valid", w_sample)[0] is None, "Valid donor witness must pass")
    w_nonunit = copy.deepcopy(w_sample); w_nonunit["fixed_noisy_unit_witness_4x5"][0][0] += 1e-6
    _expect(exp_mod._validate_donor_arm_row("direct_nonunit_w", w_nonunit)[0] is not None, "Non-unit noisy witness MUST reject")
    w_negorth = copy.deepcopy(w_sample); w_negorth["fixed_noisy_unit_witness_4x5"][0][4] = -abs(w_negorth["fixed_noisy_unit_witness_4x5"][0][4]) - 1e-6
    _expect(exp_mod._validate_donor_arm_row("direct_negorth_w", w_negorth)[0] is not None, "Negative orth norm witness MUST reject")
    w_none_ctrl = copy.deepcopy(w_sample); w_none_ctrl["fixed_noisy_unit_witness_4x5"][0] = None
    _expect(exp_mod._validate_donor_arm_row("direct_none_valid_w", w_none_ctrl)[0] is not None, "None noisy witness on valid eval MUST reject")
    w_bad_rows = copy.deepcopy(w_sample); w_bad_rows["donor_coord_witness_8x8"][5][0] = 1e-9
    _expect(exp_mod._validate_donor_arm_row("direct_bad_proto_rows", w_bad_rows)[0] is not None, "Nonzero R_clean[4:,:4] MUST reject")

    # ---- ALL 12 Astra R8 Adversarial Attacks (6 P0, 6 P1) ----
    # R8-P0-1a: Threshold-crossing mass < 0.15 when sqrt(canonical current_power) >= 0.15!
    def _r8_p0_1a_mass_cross(a, b, c):
        common_v = math.sqrt((0.15 + 2e-12) ** 2 - 0.015 ** 2)
        arm, _ = _mk_traj_order_arm(0.03, common_v, 0.05, is_open=True, is_f3=False, onset_dict=_mk_onset())
        arm["gate_ab"].update({"transient_mass": 0.15 - 2e-12, "matrix_gate_open": False})
        arm.update({"mass_ab": 0.15 - 2e-12, "matrix_gate_ab": False})
        a["per_world_dt01"][0]["arms"]["frozen_norm_matched_K"] = arm
    _expect_fail("R8-P0-1a: mass=0.15-2e-12 contradicts sqrt(P_cur)=0.15+2e-12", _r8_p0_1a_mass_cross, regen=True)

    # R8-P0-1b: Invalid onset with nonzero current_power/mass!
    def _r8_p0_1b_invalid_onset_nonzero(a, b, c):
        arm = a["per_world_dt01"][0]["arms"]["frozen_norm_matched_K"]
        arm["gate_ab"].update({"onset_valid": False, "matrix_gate_open": False, "cue_power_gate_open": False, "cue_response_gate_open": False})
        arm["onset"].update({
            "n_valid": 3, "n_multiview_cv": 3, "probe_onset_valid": [False, True, True, True],
            "raw_cos_values": [1.0, 1.0, 1.0], "abstain_reasons": {"OK_MULTIVIEW_CV": 3, "BELOW_DOSE_FLOOR": 1},
        })
        arm.update({"blind_sep": False, "heldout_decision_vec": [-2, -2], "matrix_gate_ab": False, "cue_power_gate_ab": False, "cue_response_gate_ab": False})
    _expect_fail("R8-P0-1b: invalid onset with nonzero power/mass", _r8_p0_1b_invalid_onset_nonzero, regen=True)

    # R8-P0-2a & 2b: Tiny shared cue_exposure_mass (5e-12) and shared onset cosine (5e-10) discrepancies!
    def _r8_p0_2a_shared_cexp(a, b, c):
        a["per_world_dt01"][0]["arms"]["living_flat_matched_ro"]["gate_ab"]["cue_exposure_mass"] -= 5e-12
    _expect_fail("R8-P0-2a: 5e-12 shared cue_exposure_mass discrepancy", _r8_p0_2a_shared_cexp, regen=True)
    def _r8_p0_2b_shared_cos(a, b, c):
        a["per_world_dt01"][0]["arms"]["living_frontier_ro"]["onset"]["raw_cos_values"] = [0.99999 + 3e-10] * 4
        a["per_world_dt01"][0]["arms"]["living_frontier_ro"]["onset"]["median_raw_cos"] = 0.99999 + 3e-10
        a["per_world_dt01"][0]["arms"]["living_flat_matched_ro"]["onset"]["raw_cos_values"] = [0.99999 - 2e-10] * 4
        a["per_world_dt01"][0]["arms"]["living_flat_matched_ro"]["onset"]["median_raw_cos"] = 0.99999 - 2e-10
    _expect_fail("R8-P0-2b: 5e-10 shared raw_cos_values discrepancy", _r8_p0_2b_shared_cos, regen=True)

    # R8-P0-3: Infeasible noisy Schur (delta = 2e-9, quad - 1 = 2.47e-9)!
    def _r8_p0_3_infeasible_noisy_schur(a, b, c):
        V = np.eye(4) + np.roll(np.eye(4), 1, axis=1)
        for r in b["per_world"]:
            lf = r["arms"]["living_frontier_ro"]
            Gp = np.asarray(lf["proto_gram_cos"], dtype=np.float64)
            C = V @ Gp / np.sqrt(np.diag(V @ Gp @ V.T))[:, None]
            C = C + 2e-9 * np.eye(4)
            lf["fixed_noisy_cos_matrix"] = C.tolist()
            lf["fixed_noisy_acc"] = 1.0
    _expect_fail("R8-P0-3: infeasible fixed_noisy_cos_matrix delta=2e-9 (quad-1=2.47e-9)", _r8_p0_3_infeasible_noisy_schur, regen=True)

    # R8-P0-4: Static endpoint arm with forged invalid mask [False, True, True, True]!
    def _r8_p0_4_forged_static_mask(a, b, c):
        sfz = b["per_world"][0]["arms"]["static_full_Z"]
        sfz["proto_valid_mask"] = [False, True, True, True]
        sfz["n_valid_prototypes"] = 3
        sfz["n_prototype_failures"] = 1
        sfz["complete_coverage"] = False
    _expect_fail("R8-P0-4: forged invalid mask on nonzero static_full_Z", _r8_p0_4_forged_static_mask, regen=True)

    # R8-P0-5: Mixed-scale identity reassignment (P unit, E = 2e-12 * P)!
    def _r8_p0_5_mixed_scale_reassign(a, b, c):
        P = [skew_basis[i] for i in range(4)]
        E = [2e-12 * skew_basis[i] for i in range(4)]
        V = E[1:] + E[:1]
        rec_pv = _score_real_donor(P, V, 112233)
        b["per_world"][0]["arms"]["living_frontier_ro"] = copy.deepcopy(rec_pv)
        b["per_world"][0]["arms"]["donor_reassigned_null"] = copy.deepcopy(rec_pv)
    _expect_fail("R8-P0-5: mixed-scale identity reassignment (E=2e-12*P)", _r8_p0_5_mixed_scale_reassign, regen=True)

    # R8-P0-6: Reverse G8 diagonal perturbation (+6e-14 on flat G8 eval diags) AND smaller +1e-14 uncertainty test!
    def _r8_p0_6_reverse_g8(a, b, c):
        r1_big, r2_big = _mk_real_donor_skew(1.8, 1.2, 0.08)
        for wi, r in enumerate(b["per_world"]):
            base = _score_real_donor(r1_big, r2_big, 445500 + wi)
            r["arms"]["living_frontier_ro"] = copy.deepcopy(base)
            fl = copy.deepcopy(base)
            for i in range(4):
                fl["donor_gram_8x8"][4 + i][4 + i] += 6e-14
            r["arms"]["living_flat_matched_ro"] = fl
    _expect_fail("R8-P0-6: reverse +6e-14 G8 diagonal perturbation", _r8_p0_6_reverse_g8, regen=True)

    # R8-P1-1: Producer/validator exact canonical parity (zero -5.55e-17 vs 0.0 mismatch on matched-null)!
    mn_reps = [0.2 * skew_basis[4] + 1e-17 * skew_basis[0]] * 4
    mn_rec = _score_real_donor(mn_reps, mn_reps, 778899)
    err_mn, canon_mn = exp_mod._validate_donor_arm_row("parity_chk", mn_rec)
    _expect(err_mn is None and canon_mn is not None and mn_rec["cosine_margin"] == canon_mn["cosine_margin"], f"Producer/validator canonical parity failed: {err_mn}")

    # R8-P1-2: Negative PSD static_gram_ZZt inner product!
    def _r8_p1_2_neg_static_gram(a, b, c):
        pos_g = [np.eye(24) * math.sqrt(2.0) for _ in range(4)]
        neg_g = [-g for g in pos_g]
        b["per_world"][0]["arms"]["static_gram_ZZt"] = _score_real_donor(pos_g, neg_g, 991122, is_skew=False)
    _expect_fail("R8-P1-2: negative Frobenius inner product on static_gram_ZZt", _r8_p1_2_neg_static_gram, regen=True)

    # R8-P1-3: Held-out 100x living_cue_vec amplification violating 0.5*G4_lf - G4_cv >= 0!
    def _r8_p1_3_heldout_cue_amp(a, b, c):
        lf_ts_r1a = 0.25 * skew_basis[1] + 0.325 * skew_basis[0]
        lf_ts_r1b = 0.25 * skew_basis[1] - 0.325 * skew_basis[0]
        a["per_world_dt01"][0]["arms"]["living_cue_vec"] = exp_mod._score_order_pair(
            lf_ts_r1a @ q_hat, lf_ts_r1b @ q_hat, 100.0 * (lf_ts_r1a @ q_hat), 100.0 * (lf_ts_r1b @ q_hat)
        )
    _expect_fail("R8-P1-3: 100x held-out living_cue_vec violates 4x4 skew contraction", _r8_p1_3_heldout_cue_amp, regen=True)

    # R8-P1-4a & 4b: Matched-null differing on rep2 order OR distinct donor prototypes!
    def _r8_p1_4a_order_mn_rep2(a, b, c):
        mn = a["per_world_dt01"][0]["arms"]["trans_matched_null"]
        r1 = 0.10 * skew_basis[1]
        mn.update(exp_mod._score_order_pair(r1, r1, r1 + 0.5 * skew_basis[0], r1 - 0.5 * skew_basis[0]))
    _expect_fail("R8-P1-4a: trans_matched_null order arm differing on rep2", _r8_p1_4a_order_mn_rep2, regen=True)
    def _r8_p1_4b_donor_mn_distinct(a, b, c):
        b["per_world"][0]["arms"]["trans_matched_null"] = _score_real_donor(
            [skew_basis[i] for i in range(4)], [0.2 * skew_basis[4]] * 4, 334455
        )
    _expect_fail("R8-P1-4b: trans_matched_null donor arm with distinct prototypes", _r8_p1_4b_donor_mn_distinct, regen=True)

    # R8-P1-5a & 5b: unseen_phi_burg=0.01 with exposure=95.0 AND total_step_caps=1_000_000_000!
    def _r8_p1_5a_unseen_phi_exp(a, b, c):
        lf = c["per_scenario_order"][0]["arms"]["living_frontier_ro"]
        lf["unseen_phi_burg"] = 0.01
        lf["unseen_gate_obs"]["cue_exposure_mass"] = 95.0
    _expect_fail("R8-P1-5a: unseen_exposure=95 > 96*0.01^2", _r8_p1_5a_unseen_phi_exp, regen=True)
    def _r8_p1_5b_caps_billion(a, b, c):
        a["per_world_dt01"][0]["arms"]["living_frontier_ro"]["onset"]["total_step_caps"] = 1_000_000_000
        a["per_world_dt01"][0]["arms"]["living_flat_matched_ro"]["onset"]["total_step_caps"] = 1_000_000_000
    _expect_fail("R8-P1-5b: total_step_caps=1e9 exceeds physical cap bound", _r8_p1_5b_caps_billion, regen=True)

    # R8-P1-6a & 6b: prose_manifold_meta leakage & negative retained token counts!
    _expect_fail("R8-P1-6a: prose_manifold_meta train_conf_sentence_overlap=1", lambda a, b, c: c["prose_manifold_meta"].update({"train_conf_sentence_overlap": 1}), regen=False)
    _expect_fail("R8-P1-6b: negative per_stream_tokens retained count", lambda a, b, c: c["per_scenario_order"][0]["per_stream_tokens"]["bridge1"].update({"retained": -1}), regen=False)

    # ---- ALL 11 Astra R9 Adversarial & Reliability Regressions (6 P0, 5 P1) ----
    # R9-P0-1: Impossible joint matrix/cue mass violating M^2 >= P_cur - 2*P_cue + 2*M_cue^2!
    def _r9_p0_1_joint_mass(a, b, c):
        arm = a["per_world_dt01"][0]["arms"]["frozen_norm_matched_K"]
        r1a = math.sqrt(0.0196) * skew_basis[1]
        arm.update(exp_mod._score_order_pair(r1a, r1a, r1a, r1a))
        arm["gate_ab"].update({
            "onset_valid": True, "current_power": 0.0196, "noise_power": 0.0032333333333333324,
            "power_noise_ratio": 0.0196 / 0.0032333333333333324, "transient_mass": 0.145,
            "cue_current_power": 0.0032666666666666673, "cue_noise_power": 0.0008,
            "cue_power_noise_ratio": 0.0032666666666666673 / 0.0008, "cue_transient_mass": 0.08,
            "cue_exposure_mass": 0.2, "matrix_gate_open": False, "cue_power_gate_open": True, "cue_response_gate_open": False,
        })
        arm.update({"mass_ab": 0.145, "ratio_ab": 0.0196 / 0.0032333333333333324, "cue_ratio_ab": 0.0032666666666666673 / 0.0008, "cue_exposure_ab": 0.2, "matrix_gate_ab": False, "cue_power_gate_ab": True, "cue_response_gate_ab": False})
    _expect_fail("R9-P0-1: joint Minkowski mass bound M=0.145 < 0.16083", _r9_p0_1_joint_mass, regen=True)

    # R9-P0-2: Contradictory static_full_Z (W=-Z) vs cyclically permuted static_gram_ZZt!
    def _r9_p0_2_hadamard_static_contra(a, b, c):
        H4 = np.array([[1, 1, 1, 1], [1, -1, 1, -1], [1, 1, -1, -1], [1, -1, -1, 1]], dtype=np.float64)
        e1 = np.zeros(12, dtype=np.float64); e1[0] = 1.0
        Zs = [np.outer(np.tile(H4[i], 6), e1) for i in range(4)]
        Ws = [-z for z in Zs]
        Gs = [z @ z.T for z in Zs]
        Gs_cyc = [Gs[1], Gs[2], Gs[3], Gs[0]]
        b["per_world"][0]["arms"]["static_full_Z"] = _score_real_donor(Zs, Ws, 55110, is_skew=False)
        b["per_world"][0]["arms"]["static_gram_ZZt"] = _score_real_donor(Gs, Gs_cyc, 55111, is_skew=False)
    _expect_fail("R9-P0-2: W=-Z static_full_Z contradicts cyclically permuted static_gram_ZZt", _r9_p0_2_hadamard_static_contra, regen=True)

    # R9-P0-3: Non-unit 1e-5 static_pull_q held-out vectors!
    def _r9_p0_3_nonunit_pull(a, b, c):
        e_orth = np.zeros(12, dtype=np.float64); e_orth[1] = 1.0
        u = 0.1 * q_hat + math.sqrt(0.99) * e_orth
        v = 0.1 * q_hat - math.sqrt(0.99) * e_orth
        a["per_world_dt01"][0]["arms"]["static_pull_q"] = exp_mod._score_order_pair(u, v, 1e-5 * u, 1e-5 * v)
    _expect_fail("R9-P0-3: non-unit 1e-5 held-out static_pull_q", _r9_p0_3_nonunit_pull, regen=True)

    # R9-P0-4: Zero training contrasts claiming train_contrast_cos_dt01_vs_dt005 = 1.0!
    def _r9_p0_4_zero_train_cos(a, b, c):
        for rows_t in (a["per_world_dt01"], a["per_world_dt005"]):
            lf = rows_t[0]["arms"]["living_frontier_ro"]
            z_rec, z_ts = _mk_traj_order_arm(0.0, 0.25, 0.0, is_open=True, is_f3=False, same_rep=True, onset_dict=_mk_onset(with_lean=True))
            for ck in ("cold_gate_obs", "unseen_gate_obs", "ood_gate_obs", "cold_matrix_gate", "cold_cue_response_gate", "cold_mass", "unseen_matrix_gate", "unseen_cue_response_gate", "unseen_mass", "ood_matrix_gate", "ood_cue_response_gate", "ood_mass", "z_gap"):
                z_rec[ck] = lf[ck]
            rows_t[0]["arms"]["living_frontier_ro"] = z_rec
            rows_t[0]["arms"]["living_cue_vec"] = exp_mod._score_order_pair(*(t @ q_hat for t in z_ts))
            rows_t[0]["arms"]["living_flat_matched_ro"]["onset"] = copy.deepcopy(_mk_onset(with_lean=False))
        a["per_world_dt01"][0]["train_contrast_inner_dt01_vs_dt005"] = 0.0
        a["per_world_dt01"][0]["train_contrast_cos_dt01_vs_dt005"] = 1.0
    _expect_fail("R9-P0-4: zero training contrast claiming cos=1.0", _r9_p0_4_zero_train_cos, regen=True)

    # R9-P0-5: Small-eigenmode (lam=5.33e-6) forged noisy cosine beyond Euclidean witness MUST reject!
    P_ill = [skew_basis[i] - sum(skew_basis[:4]) / 4.0 + 0.001 * skew_basis[4] for i in range(4)]
    rec_ill = _score_real_donor(P_ill, P_ill, 771122)
    _expect(exp_mod._validate_donor_arm_row("ill_valid", rec_ill)[0] is None, "Genuine ill-conditioned donor witness must pass")
    rec_ill_bad = copy.deepcopy(rec_ill)
    rec_ill_bad["fixed_noisy_cos_matrix"][0][0] = float(rec_ill_bad["fixed_noisy_cos_matrix"][0][0]) + 1e-6
    _expect(exp_mod._validate_donor_arm_row("ill_forged_1e6", rec_ill_bad)[0] is not None, "R9-P0-5 forged +1e-6 noisy cosine MUST reject")

    # R9-P0-6: Sub-cutoff 13 perturbed ties (1-2e-15) with 11 wins MUST yield filtered median_diff == 0 -> favorable_direction == False!
    a_p06 = [1.0] * 11 + [0.5] * 13
    b_p06 = [0.2] * 11 + [0.5 * (1.0 - 2e-15)] * 13
    w_p06 = exp_mod._paired_wilcoxon_signed_rank(a_p06, b_p06, u_a=[4e-15] * 24, u_b=[4e-15] * 24)
    _expect(w_p06["m_nonzero"] == 11 and w_p06["median_diff"] == 0.0 and not w_p06["favorable_direction"], f"R9-P0-6 filtered median must stay 0.0: {w_p06}")

    # R9-P1-1: Invalid held-out onset with 2e-8 nonzero norm!
    def _r9_p1_1_heldout_invalid_nonzero(a, b, c):
        arm = a["per_world_dt01"][0]["arms"]["frozen_norm_matched_K"]
        r1a = 0.30 * skew_basis[1] + 0.015 * skew_basis[0]
        r1b = 0.30 * skew_basis[1] - 0.015 * skew_basis[0]
        arm.update(exp_mod._score_order_pair(r1a, r1b, 2e-8 * skew_basis[2], np.zeros((12, 12)), valid_flags=(True, True, False, False)))
        arm["onset"].update({"n_valid": 2, "n_multiview_cv": 2, "probe_onset_valid": [True, True, False, False], "raw_cos_values": [1.0, 1.0], "abstain_reasons": {"OK_MULTIVIEW_CV": 2, "BELOW_DOSE_FLOOR": 2}})
    _expect_fail("R9-P1-1: invalid held-out onset with 2e-8 nonzero rep", _r9_p1_1_heldout_invalid_nonzero, regen=True)

    # R9-P1-2: Matched-null order arm with 8e-13 rep2 difference!
    def _r9_p1_2_mn_tiny_diff(a, b, c):
        mn = a["per_world_dt01"][0]["arms"]["trans_matched_null"]
        r1 = 0.10 * skew_basis[1]
        mn.update(exp_mod._score_order_pair(r1, r1, r1 + 4e-13 * skew_basis[0], r1 - 4e-13 * skew_basis[0]))
    _expect_fail("R9-P1-2: trans_matched_null with 8e-13 rep2 difference", _r9_p1_2_mn_tiny_diff, regen=True)

    # R9-P1-3a/b/c: unseen_phi=1e-10 with exp=9e-13, unseen_phi=0 with nonzero power, and total_step_caps=15360 with nv=4!
    _expect_fail("R9-P1-3a: unseen_phi=1e-10 with exposure=9e-13", lambda a, b, c: (c["per_scenario_order"][0]["arms"]["living_frontier_ro"].update({"unseen_phi_burg": 1e-10}), c["per_scenario_order"][0]["arms"]["living_frontier_ro"]["unseen_gate_obs"].update({"cue_exposure_mass": 9e-13})), regen=True)
    _expect_fail("R9-P1-3b: unseen_phi=0 with nonzero power", lambda a, b, c: c["per_scenario_order"][0]["arms"]["living_frontier_ro"]["unseen_gate_obs"].update({"current_power": 0.0629, "noise_power": 0.12, "power_noise_ratio": 0.0629 / 0.12, "transient_mass": 0.92139}), regen=True)
    _expect_fail("R9-P1-3c: total_step_caps=15360 with 4 valid onsets", lambda a, b, c: (a["per_world_dt01"][0]["arms"]["living_frontier_ro"]["onset"].update({"total_step_caps": 15360}), a["per_world_dt01"][0]["arms"]["living_flat_matched_ro"]["onset"].update({"total_step_caps": 15360})), regen=True)

    # R9-P1-4: Forged vocab_size=1 and billion-token bridge!
    _expect_fail("R9-P1-4a: forged vocab_size=1 in prose_manifold_meta", lambda a, b, c: c["prose_manifold_meta"].update({"vocab_size": 1}), regen=False)
    _expect_fail("R9-P1-4b: billion retained tokens in bridge1", lambda a, b, c: c["per_scenario_order"][0]["per_stream_tokens"]["bridge1"].update({"retained": 1_000_000_000}), regen=False)

    # R9-P1-5: Positive reliability regression — rank-1 orthogonal endpoint Grams (direct inner product 0.0) MUST NOT falsely reject!
    z_orth1 = np.outer(np.ones(24, dtype=np.float64), q_hat)
    z_orth2 = np.outer(np.array([1.0] * 12 + [-1.0] * 12, dtype=np.float64), q_hat)
    f1_r1, f2_r1, f3_r1 = copy.deepcopy(f1_ok), copy.deepcopy(f2_ok), copy.deepcopy(f3_ok)
    f1_r1["per_world_dt01"][0]["arms"]["static_full_Z"] = exp_mod._score_order_pair(z_orth1, z_orth2, z_orth1, z_orth2)
    f1_r1["per_world_dt01"][0]["arms"]["static_gram_ZZt"] = exp_mod._score_order_pair(z_orth1 @ z_orth1.T, z_orth2 @ z_orth2.T, z_orth1 @ z_orth1.T, z_orth2 @ z_orth2.T)
    f1_r1["per_world_dt01"][0]["arms"]["living_frontier_ro"]["z_gap"] = float(np.linalg.norm(z_orth1 - z_orth2, "fro") / math.sqrt(24.0))
    f1_r1, f2_r1, f3_r1 = _build_consistent_bundle(f1_r1["per_world_dt01"], f1_r1["per_world_dt005"], f2_r1["per_world"], f3_r1["per_scenario_order"], f3_r1["per_scenario_donor"])
    v_r1 = exp_mod.evaluate_preregistered_verdicts(f1_r1, f2_r1, f3_r1, is_confirmatory=True)
    _expect(v_r1["universal_integrity_ok"], f"R9-P1-5 rank-1 orthogonal static Grams MUST pass integrity: {v_r1}")

    # ---- ALL 7 Astra R10 Adversarial & Physical Reliability Regressions (2 P0, 5 P1) ----
    # R10-P0-1a & 1b: Contradictory zero raw_norms_sq on 1e-6 / 1e-8 held-out static_pull_q AND 2e-8 invalid onset probe!
    def _r10_p0_1a_zero_pull_1e6(a, b, c):
        e_orth = np.zeros(12, dtype=np.float64); e_orth[1] = 1.0
        u = 0.1 * q_hat + math.sqrt(0.99) * e_orth
        v = 0.1 * q_hat - math.sqrt(0.99) * e_orth
        rec = exp_mod._score_order_pair(u, v, 1e-6 * u, 1e-6 * v)
        rec["raw_norms_sq"] = [rec["raw_norms_sq"][0], rec["raw_norms_sq"][1], 0.0, 0.0]
        a["per_world_dt01"][0]["arms"]["static_pull_q"] = rec
    _expect_fail("R10-P0-1a: static_pull_q held-out 1e-6 claiming raw_norms_sq=[0,0]", _r10_p0_1a_zero_pull_1e6, regen=True)

    def _r10_p0_1b_zero_pull_1e8(a, b, c):
        e_orth = np.zeros(12, dtype=np.float64); e_orth[1] = 1.0
        u = 0.1 * q_hat + math.sqrt(0.99) * e_orth
        v = 0.1 * q_hat - math.sqrt(0.99) * e_orth
        rec = exp_mod._score_order_pair(u, v, 1e-8 * u, 1e-8 * v)
        rec["raw_norms_sq"] = [rec["raw_norms_sq"][0], rec["raw_norms_sq"][1], 0.0, 0.0]
        a["per_world_dt01"][0]["arms"]["static_pull_q"] = rec
    _expect_fail("R10-P0-1b: static_pull_q held-out 1e-8 claiming raw_norms_sq=[0,0]", _r10_p0_1b_zero_pull_1e8, regen=True)

    def _r10_p0_1c_invalid_probe_zero_flag(a, b, c):
        arm = a["per_world_dt01"][0]["arms"]["frozen_norm_matched_K"]
        r1a = 0.30 * skew_basis[1] + 0.015 * skew_basis[0]
        r1b = 0.30 * skew_basis[1] - 0.015 * skew_basis[0]
        rec = exp_mod._score_order_pair(r1a, r1b, 2e-8 * skew_basis[2], np.zeros((12, 12)), valid_flags=(True, True, False, False))
        rec["raw_norms_sq"][2] = 0.0
        arm.update(rec)
        arm["onset"].update({"n_valid": 2, "n_multiview_cv": 2, "probe_onset_valid": [True, True, False, False], "raw_cos_values": [1.0, 1.0], "abstain_reasons": {"OK_MULTIVIEW_CV": 2, "BELOW_DOSE_FLOOR": 2}})
    _expect_fail("R10-P0-1c: invalid held-out 2e-8 probe claiming raw_norms_sq[2]=0.0", _r10_p0_1c_invalid_probe_zero_flag, regen=True)

    # R10-P0-2: Ill-conditioned Schur underestimate (lam=5.33e-10, exact=1.0000001) forged fixed_noisy_cos_matrix MUST reject!
    P_r10 = [skew_basis[i] - sum(skew_basis[:4]) / 4.0 + 1e-5 * skew_basis[4] for i in range(4)]
    c0_r10 = [1.1518209712710966e-05, 1.1633391809838075e-05, 1.1518209712710966e-05, 1.1518209712710966e-05]
    C_r10 = np.array([np.roll(c0_r10, i) for i in range(4)], dtype=np.float64)

    def _r10_p0_2_bundle(a, b, c):
        E_r10 = [p + 0.005 * (i + 1) * skew_basis[5] for i, p in enumerate(P_r10)]
        for wi, r in enumerate(b["per_world"]):
            rec = _score_real_donor(P_r10, E_r10, 889900 + wi)
            rec["fixed_noisy_cos_matrix"] = C_r10.tolist()
            rec["fixed_noisy_acc"] = 0.0
            r["arms"]["frozen_sym_chiral"] = rec
    _expect_fail("R10-P0-2: ill-conditioned lam=5.33e-10 forged fixed_noisy_cos_matrix", _r10_p0_2_bundle, regen=True)

    # R10-P1-1 & R10-P1-2: Positive physical reliability tests on ACTUAL dry world 2100 sensor outputs!
    Z0_2100, K0_2100, _, rng_2100, _ = exp_mod._make_birth_world(2100, N=24, D=12)
    cfg_2100 = LivingSensorConfig()
    Q21, _ = np.linalg.qr(rng_2100.standard_normal((12, 6)))
    sub21 = Q21[:, :5]
    def _j21(mu, sc): return exp_mod._unit_vec(mu + sc * (sub21 @ rng_2100.standard_normal(5)))
    t1_21 = [[_j21(Q21[:, ax], 0.08) for _ in range(3)] for ax in range(4)]
    t2_21 = [[_j21(Q21[:, ax], 0.08) for _ in range(3)] for ax in range(4)]
    e1_21 = [_j21(Q21[:, 4], 0.06) for _ in range(4)]
    e2_21 = [_j21(Q21[:, 4], 0.06) for _ in range(4)]
    def _don21(ts): a0, b0, c0, d0 = ts; return [a0 + b0 + c0 + d0, a0 + c0 + b0 + d0, a0 + d0 + b0 + c0, b0 + a0 + d0 + c0]
    def _sfz21(ds1, ds2, eb1, eb2):
        r1s, r2s = [], []
        for di in range(4):
            m1 = LivingZeroNNPerturbationSensor(Z0_2100, K0_2100, config=cfg_2100); m1.stream_sequence(ds1[di] + eb1, steps_per_item=5, dt=0.1)
            m2 = LivingZeroNNPerturbationSensor(Z0_2100, K0_2100, config=cfg_2100); m2.stream_sequence(ds2[di] + eb2, steps_per_item=5, dt=0.1)
            r1s.append(m1.Z.copy()); r2s.append(m2.Z.copy())
        return exp_mod._score_4way_donor_unified(
            r1s, r2s, rel_noise_std=0.10, abs_noise_frob=0.01,
            rng_rel=np.random.default_rng(2100 * 97 + 20), rng_abs=np.random.default_rng(2100 * 97 + 21),
            is_skew_matrix=False, valid_1=[True] * 4, valid_2=[True] * 4,
        )
    for eps_p11 in (1e-6, 1e-7):
        t2_e = [[exp_mod._unit_vec(x + eps_p11 * (y - x)) for x, y in zip(g1, g2)] for g1, g2 in zip(t1_21, t2_21)]
        e2_e = [exp_mod._unit_vec(x + eps_p11 * (y - x)) for x, y in zip(e1_21, e2_21)]
        rec_p11 = _sfz21(_don21(t1_21), _don21(t2_e), e1_21, e2_e)
        err_p11, _ = exp_mod._validate_donor_arm_row(f"r10_p11_eps_{eps_p11}", rec_p11)
        _expect(err_p11 is None, f"R10-P1-1 physical near-coincident replicates eps={eps_p11} MUST validate: {err_p11}")
    for eps_p12 in (1e-7, 5e-8):
        t1_n = [list(g) for g in t1_21]
        t1_n[2] = [exp_mod._unit_vec(x + eps_p12 * (y - x)) for x, y in zip(t1_21[1], t1_21[2])]
        rec_p12 = _sfz21(_don21(t1_n), _don21(t2_21), e1_21, e2_21)
        err_p12, _ = exp_mod._validate_donor_arm_row(f"r10_p12_eps_{eps_p12}", rec_p12)
        _expect(err_p12 is None, f"R10-P1-2 physical near-coincident prototypes eps={eps_p12} MUST validate: {err_p12}")

    # R10-P1-3: Donor trans_matched_null with 2.01e-16 G8 diagonal discrepancy!
    def _r10_p1_3_donor_mn_ulp(a, b, c):
        mn = b["per_world"][0]["arms"]["trans_matched_null"]
        mn["donor_gram_8x8"][0][0] += 2.0122792321e-16
        mn["proto_norms"][0] = math.sqrt(mn["donor_gram_8x8"][0][0])
        mn["rms_rep_norm"] = math.sqrt(sum(mn["donor_gram_8x8"][j][j] for j in range(4)) / 4.0)
    _expect_fail("R10-P1-3: donor trans_matched_null 2.01e-16 G8 diagonal discrepancy", _r10_p1_3_donor_mn_ulp, regen=True)

    # R10-P1-4a & 4b: Bool-for-int and float-for-int substitutions in prose_manifold_meta & per_stream_tokens!
    _expect_fail("R10-P1-4a: bool-for-int in prose_manifold_meta", lambda a, b, c: c["prose_manifold_meta"].update({"train_conf_sentence_overlap": False}), regen=False)
    _expect_fail("R10-P1-4b: float-for-int in prose_manifold_meta", lambda a, b, c: c["prose_manifold_meta"].update({"vocab_size": float(c["prose_manifold_meta"]["vocab_size"])}), regen=False)
    _expect_fail("R10-P1-4c: bool-for-int in per_stream_tokens", lambda a, b, c: c["per_scenario_order"][0]["per_stream_tokens"]["bridge1"].update({"oov_skipped": False}), regen=False)
    _expect_fail("R10-P1-4d: float-for-int in per_stream_tokens", lambda a, b, c: c["per_scenario_order"][0]["per_stream_tokens"]["bridge1"].update({"retained": float(c["per_scenario_order"][0]["per_stream_tokens"]["bridge1"]["retained"])}), regen=False)

    # R10-P1-5a & 5b: cue_exposure_mass=96.0000000005 AND P_cur=1e-32, M=1e-18 (P_cur/M^2=10000)!
    def _r10_p1_5a_cexp_over_96(a, b, c):
        a["per_world_dt01"][0]["arms"]["living_frontier_ro"]["gate_ab"]["cue_exposure_mass"] = 96.0000000005
        a["per_world_dt01"][0]["arms"]["living_frontier_ro"]["cue_exposure_ab"] = 96.0000000005
        a["per_world_dt01"][0]["arms"]["living_flat_matched_ro"]["gate_ab"]["cue_exposure_mass"] = 96.0000000005
        a["per_world_dt01"][0]["arms"]["living_flat_matched_ro"]["cue_exposure_ab"] = 96.0000000005
    _expect_fail("R10-P1-5a: cue_exposure_mass=96.0000000005 > 96*(1+1e-13)", _r10_p1_5a_cexp_over_96, regen=True)

    def _r10_p1_5b_tiny_power_mass(a, b, c):
        g = a["per_world_dt01"][0]["arms"]["living_frontier_ro"]["cold_gate_obs"]
        g.update({
            "onset_valid": True, "current_power": 1e-32, "noise_power": 1e-31, "power_noise_ratio": 0.0,
            "transient_mass": 1e-18, "cue_current_power": 0.0, "cue_noise_power": 0.0, "cue_power_noise_ratio": 0.0,
            "cue_transient_mass": 0.0, "cue_exposure_mass": 0.0,
            "matrix_gate_open": False, "cue_power_gate_open": False, "cue_response_gate_open": False,
        })
        a["per_world_dt01"][0]["arms"]["living_frontier_ro"]["cold_mass"] = 1e-18
    _expect_fail("R10-P1-5b: P_cur=1e-32, M=1e-18 violates pure multiplicative P_cur <= M^2", _r10_p1_5b_tiny_power_mass, regen=True)

    # ---- ALL 5 Astra R11 Adversarial & Physical Reliability Regressions (1 P0, 4 P1) ----
    # R11-P0-1a & 1b: Zero-diagonal column bypass G4[1][2]=-4e-16 on permuted_chance_null AND G4[0][1]=1e-16 on trans_matched_null!
    def _r11_p0_1a_zero_diag_col(a, b, c):
        x = 0.40 * skew_basis[1] + 0.5e-8 * skew_basis[0]
        y = 0.40 * skew_basis[1] - 0.5e-8 * skew_basis[0]
        rec = exp_mod._score_order_pair(x, y, x, y)
        rec["order_diff_gram_4x4"][1][2] = -4e-16
        for r in a["per_world_dt01"]:
            for k_an in ("permuted_chance_null", "permuted_shared_order"):
                arm = r["arms"][k_an]
                arm.update(rec)
                for gk, pval in (("gate_ab", rec["raw_norms_sq"][0]), ("gate_ba", rec["raw_norms_sq"][1])):
                    arm[gk].update({
                        "current_power": pval, "noise_power": pval / 2.0, "power_noise_ratio": 2.0,
                        "transient_mass": math.sqrt(pval), "cue_current_power": 0.0, "cue_noise_power": 0.0,
                        "cue_power_noise_ratio": 0.0, "cue_transient_mass": 0.0, "cue_exposure_mass": 0.2,
                        "matrix_gate_open": False, "cue_power_gate_open": False, "cue_response_gate_open": False,
                    })
                arm.update({"mass_ab": math.sqrt(rec["raw_norms_sq"][0]), "mass_ba": math.sqrt(rec["raw_norms_sq"][1]), "ratio_ab": 2.0, "cue_ratio_ab": 0.0, "cue_exposure_ab": 0.2})
    _expect_fail("R11-P0-1a: zero-diagonal column bypass G4[1][2]=-4e-16", _r11_p0_1a_zero_diag_col, regen=True)

    def _r11_p0_1b_mn_col(a, b, c):
        a["per_world_dt01"][0]["arms"]["trans_matched_null"]["order_diff_gram_4x4"][0][1] = 1e-16
    _expect_fail("R11-P0-1b: trans_matched_null zero-diagonal column G4[0][1]=1e-16", _r11_p0_1b_mn_col, regen=True)

    # R11-P1-1: Genuine physical world 2000 exact-zero held-out readouts (Burg familiarity = [>0, >0, 0, 0]) MUST validate!
    Z0_2000, K0_2000, _, rng_2000, _ = exp_mod._make_birth_world(2000, N=24, D=12)
    cfg_2000 = LivingSensorConfig()
    Q20, _ = np.linalg.qr(rng_2000.standard_normal((12, 4)))
    s20_a1 = [exp_mod._unit_vec(Q20[:, 0] + 0.08 * (Q20[:, :3] @ rng_2000.standard_normal(3))) for _ in range(4)]
    s20_b1 = [exp_mod._unit_vec(Q20[:, 1] + 0.08 * (Q20[:, :3] @ rng_2000.standard_normal(3))) for _ in range(4)]
    s20_c1 = [exp_mod._unit_vec(Q20[:, 2] + 0.06 * (Q20[:, :3] @ rng_2000.standard_normal(3))) for _ in range(4)]
    I12 = np.eye(12, dtype=np.float64)
    s20_a2 = [exp_mod._unit_vec(I12[:, 3] + 0.08 * (I12[:, 3:6] @ rng_2000.standard_normal(3))) for _ in range(4)]
    s20_b2 = [exp_mod._unit_vec(I12[:, 4] + 0.08 * (I12[:, 3:6] @ rng_2000.standard_normal(3))) for _ in range(4)]
    s20_c2 = [exp_mod._unit_vec(I12[:, 5] + 0.06 * (I12[:, 3:6] @ rng_2000.standard_normal(3))) for _ in range(4)]
    q_orth20 = I12[:, 0].copy()
    p20_res = []
    for seq_20 in (s20_a1 + s20_b1 + s20_c1, s20_b1 + s20_a1 + s20_c1, s20_a2 + s20_b2 + s20_c2, s20_b2 + s20_a2 + s20_c2):
        m20 = LivingZeroNNPerturbationSensor(Z0_2000, K0_2000, config=cfg_2000)
        m20.stream_sequence(seq_20, steps_per_item=6, dt=0.1)
        p20_res.append(m20.probe_perturbation_paired_readouts(q_orth20, dt=0.1, n_steps=80))
    for lbl20, mats20 in (
        ("frontier", [x.frontier.bivector_integral for x in p20_res]),
        ("flat", [x.flat_gain_matched.bivector_integral for x in p20_res]),
        ("cue_vec", [x.frontier.bivector_integral @ q_orth20 for x in p20_res]),
    ):
        rec20 = exp_mod._score_order_pair(*mats20)
        _expect(rec20["raw_norms_sq"][2] == 0.0 and rec20["raw_norms_sq"][3] == 0.0, f"R11-P1-1 {lbl20} must have exact zero heldout norms")
        err20, _ = exp_mod._validate_order_arm_row(f"r11_p11_{lbl20}", rec20, expect_gates=False, expect_cold_unseen=False, expect_lean_ref=False, is_f3=False)
        _expect(err20 is None, f"R11-P1-1 genuine zero held-out {lbl20} MUST validate: {err20}")

    # R11-P1-2: Genuine near-coincident physical prototypes at eps = 3e-8, 2e-8, 1e-8, 1e-12, 0.0 MUST validate!
    for eps_p12b in (3e-8, 2e-8, 1e-8, 1e-12, 0.0):
        t1_n = [list(g) for g in t1_21]
        t1_n[2] = [exp_mod._unit_vec(x + eps_p12b * (y - x)) for x, y in zip(t1_21[1], t1_21[2])]
        rec_p12b = _sfz21(_don21(t1_n), _don21(t2_21), e1_21, e2_21)
        err_p12b, _ = exp_mod._validate_donor_arm_row(f"r11_p12_eps_{eps_p12b}", rec_p12b)
        _expect(err_p12b is None, f"R11-P1-2 physical near-coincident prototypes eps={eps_p12b} MUST validate: {err_p12b}")

    # R11-P1-3: Genuine all-groups-converging physical donor histories (eps = 1e-3, 1e-5, 1e-6, 1e-8, 1e-12) MUST validate!
    for eps_p13 in (1e-3, 1e-5, 1e-6, 1e-8, 1e-12):
        t1_c = [[exp_mod._unit_vec(x + eps_p13 * (y - x)) for x, y in zip(t1_21[0], g)] for g in t1_21]
        t2_c = [[exp_mod._unit_vec(x + eps_p13 * (y - x)) for x, y in zip(t2_21[0], g)] for g in t2_21]
        rec_p13 = _sfz21(_don21(t1_c), _don21(t2_c), e1_21, e2_21)
        err_p13, _ = exp_mod._validate_donor_arm_row(f"r11_p13_eps_{eps_p13}", rec_p13)
        _expect(err_p13 is None, f"R11-P1-3 physical converging donor groups eps={eps_p13} MUST validate: {err_p13}")

    # R11-P1-4a & 4b: Exact registered onset ceilings 5e-2 and 1e-3 (zero unregistered +1e-12 allowance)!
    _expect_fail("R11-P1-4a: max_fitted_plane_ratio_residual=0.0500000000005 > 5e-2", lambda a, b, c: a["per_world_dt01"][0]["arms"]["frozen_norm_matched_K"]["onset"].update({"max_fitted_plane_ratio_residual": 0.050000000000500006}), regen=True)
    _expect_fail("R11-P1-4b: max_heldout_third_site_err=0.0010000000005 > 1e-3", lambda a, b, c: a["per_world_dt01"][0]["arms"]["frozen_norm_matched_K"]["onset"].update({"max_heldout_third_site_err": 0.0010000000005}), regen=True)

    # ---- ALL 7 Astra R12 Adversarial & Physical Reliability Regressions (2 P0, 5 P1) ----
    # R12-P0-1: Contradictory shared rep1 training history (1e-16 contrast difference between permuted_chance_null & permuted_shared_order)!
    def _r12_p0_1_contradictory_perm(a, b, c):
        x = 0.40 * skew_basis[1] + 0.5e-8 * skew_basis[0]
        y = 0.40 * skew_basis[1] - 0.5e-8 * skew_basis[0]
        rec_xy = exp_mod._score_order_pair(x, y, x, y)
        rec_xx = exp_mod._score_order_pair(x, x, x, y)
        for r in a["per_world_dt01"]:
            for k_an, rec_use in (("permuted_shared_order", rec_xy), ("permuted_chance_null", rec_xx)):
                arm = r["arms"][k_an]
                arm.update(rec_use)
                for gk, pval in (("gate_ab", rec_use["raw_norms_sq"][0]), ("gate_ba", rec_use["raw_norms_sq"][1])):
                    arm[gk].update({
                        "current_power": pval, "noise_power": pval / 2.0, "power_noise_ratio": 2.0,
                        "transient_mass": math.sqrt(pval), "cue_current_power": 0.0, "cue_noise_power": 0.0,
                        "cue_power_noise_ratio": 0.0, "cue_transient_mass": 0.0, "cue_exposure_mass": 0.2,
                        "matrix_gate_open": False, "cue_power_gate_open": False, "cue_response_gate_open": False,
                    })
                arm.update({"mass_ab": math.sqrt(rec_use["raw_norms_sq"][0]), "mass_ba": math.sqrt(rec_use["raw_norms_sq"][1]), "ratio_ab": 2.0, "cue_ratio_ab": 0.0, "cue_exposure_ab": 0.2})
    _expect_fail("R12-P0-1: contradictory 1e-16 shared perm rep1 training history", _r12_p0_1_contradictory_perm, regen=True)

    # R12-P0-2: Unequal noisy cosines (8e-15) for identical prototypes P = [B0, B1, B1, B3]!
    def _r12_p0_2_unequal_dup_noisy(a, b, c):
        P_dup = [skew_basis[0], skew_basis[1], skew_basis[1], skew_basis[3]]
        rec = _score_real_donor(P_dup, P_dup, 772211)
        rec["fixed_noisy_cos_matrix"][0][2] = float(rec["fixed_noisy_cos_matrix"][0][1]) + 8e-15
        b["per_world"][0]["arms"]["frozen_sym_chiral"] = rec
    _expect_fail("R12-P0-2: 8e-15 unequal noisy cosine on identical prototypes", _r12_p0_2_unequal_dup_noisy, regen=True)

    # R12-P1-1: Genuine physical world 2100 zero donor readouts (0/4, 4/0, 4/4) MUST validate!
    I12_21 = np.eye(12, dtype=np.float64)
    t_orth_21 = [[exp_mod._unit_vec(I12_21[:, 3 + ax] + 0.08 * (I12_21[:, 3:8] @ rng_2100.standard_normal(5))) for _ in range(3)] for ax in range(4)]
    e_orth_21 = [exp_mod._unit_vec(I12_21[:, 7] + 0.06 * (I12_21[:, 3:8] @ rng_2100.standard_normal(5))) for _ in range(4)]
    q_orth21 = I12_21[:, 0].copy()
    def _live_front_21(ds1, ds2, eb1, eb2):
        r1s, r2s, v1s, v2s = [], [], [], []
        for di in range(4):
            m1 = LivingZeroNNPerturbationSensor(Z0_2100, K0_2100, config=cfg_2100); m1.stream_sequence(ds1[di] + eb1, steps_per_item=5, dt=0.1)
            m2 = LivingZeroNNPerturbationSensor(Z0_2100, K0_2100, config=cfg_2100); m2.stream_sequence(ds2[di] + eb2, steps_per_item=5, dt=0.1)
            o1 = m1.probe_perturbation(q_orth21, dt=0.1, n_steps=80); o2 = m2.probe_perturbation(q_orth21, dt=0.1, n_steps=80)
            r1s.append(o1.bivector_integral); v1s.append(bool(o1.onset_raw_token.valid))
            r2s.append(o2.bivector_integral); v2s.append(bool(o2.onset_raw_token.valid))
        return exp_mod._score_4way_donor_unified(
            r1s, r2s, rel_noise_std=0.10, abs_noise_frob=0.01,
            rng_rel=np.random.default_rng(2100 * 97 + 10), rng_abs=np.random.default_rng(2100 * 97 + 11),
            is_skew_matrix=True, valid_1=v1s, valid_2=v2s,
        )
    for lbl_z, d1_z, d2_z, eb1_z, eb2_z, exp_pf, exp_ab in (
        ("0_4", _don21(t1_21), _don21(t_orth_21), e1_21, e_orth_21, 0, 4),
        ("4_0", _don21(t_orth_21), _don21(t1_21), e_orth_21, e1_21, 4, 0),
        ("4_4", _don21(t_orth_21), _don21(t_orth_21), e_orth_21, e_orth_21, 4, 4),
    ):
        rec_z = _live_front_21(d1_z, d2_z, eb1_z, eb2_z)
        _expect(rec_z["n_prototype_failures"] == exp_pf and rec_z["n_abstentions"] == exp_ab, f"R12-P1-1 {lbl_z} counts mismatch")
        err_z, _ = exp_mod._validate_donor_arm_row(f"r12_p11_{lbl_z}", rec_z)
        _expect(err_z is None, f"R12-P1-1 genuine zero donor readout {lbl_z} MUST validate: {err_z}")

    # R12-P1-2: Genuine asymmetric converging evaluation histories (eps = 1e-3, 1e-6, 1e-8, 0.0) MUST validate!
    for eps_e in (1e-3, 1e-6, 1e-8, 0.0):
        t2_conv = [[exp_mod._unit_vec(x + eps_e * (y - x)) for x, y in zip(t2_21[0], g)] for g in t2_21]
        rec_e = _sfz21(_don21(t1_21), _don21(t2_conv), e1_21, e2_21)
        err_e, _ = exp_mod._validate_donor_arm_row(f"r12_p12_eval_{eps_e}", rec_e)
        _expect(err_e is None, f"R12-P1-2 asymmetric converging eval eps={eps_e} MUST validate: {err_e}")

    # R12-P1-3: Genuine COMBINED near-coincident prototypes (1e-10, 1e-12, 1e-14) AND replicates (eta=1e-6 & 0.0) MUST validate!
    for eta_c in (1e-6, 0.0):
        for eps_c in (1e-10, 1e-12, 1e-14):
            t1_n = [list(g) for g in t1_21]
            t1_n[2] = [exp_mod._unit_vec(x + eps_c * (y - x)) for x, y in zip(t1_21[1], t1_21[2])]
            t2_n = [[exp_mod._unit_vec(x + eta_c * (y - x)) for x, y in zip(g1, g2)] for g1, g2 in zip(t1_n, t2_21)]
            e2_n = [exp_mod._unit_vec(x + eta_c * (y - x)) for x, y in zip(e1_21, e2_21)]
            rec_c = _sfz21(_don21(t1_n), _don21(t2_n), e1_21, e2_n)
            err_c, _ = exp_mod._validate_donor_arm_row(f"r12_p13_eta{eta_c}_eps{eps_c}", rec_c)
            _expect(err_c is None, f"R12-P1-3 combined eta={eta_c} eps={eps_c} MUST validate: {err_c}")

    # R12-P1-4: Genuine identical prototypes (eps_p=0) + independently converging evals (1e-2, 1e-5, 1e-7) MUST validate with exact 0.0 cnet!
    t1_id = [list(t1_21[0]) for _ in range(4)]
    for eps_id in (1e-2, 1e-5, 1e-7):
        t2_conv = [[exp_mod._unit_vec(x + eps_id * (y - x)) for x, y in zip(t2_21[0], g)] for g in t2_21]
        rec_id = _sfz21(_don21(t1_id), _don21(t2_conv), e1_21, e2_21)
        _expect(rec_id["centered_net_donor_separation"] == 0.0, f"R12-P1-4 identical prototypes must yield exact 0.0 cnet: {rec_id['centered_net_donor_separation']}")
        err_id, _ = exp_mod._validate_donor_arm_row(f"r12_p14_eps{eps_id}", rec_id)
        _expect(err_id is None, f"R12-P1-4 identical prototypes eps_e={eps_id} MUST validate: {err_id}")

    # R12-P1-5: 2-pair eps=2e-15 skew construction with infeasible [0, 8e-15, 0, 8e-15] noisy row MUST reject!
    def _r12_p1_5_two_pair_forged(a, b, c):
        eps15 = 2e-15; a15 = 0.5; b15 = math.sqrt(1.0 - a15 * a15)
        x15 = skew_basis[0]; y15 = a15 * skew_basis[0] + b15 * skew_basis[1]
        P15 = [
            x15,
            x15 + eps15 * (0.6 * skew_basis[1] + 0.8 * skew_basis[2]),
            y15,
            y15 + eps15 * (0.6 * (b15 * x15 - a15 * skew_basis[1]) + 0.8 * skew_basis[2]),
        ]
        rec15 = _score_real_donor(P15, [skew_basis[3]] * 4, 881515)
        rec15["fixed_noisy_cos_matrix"] = [[0.0, 8e-15, 0.0, 8e-15], [0.0]*4, [0.0]*4, [0.0]*4]
        rec15["fixed_noisy_acc"] = 0.0
        b["per_world"][0]["arms"]["frozen_sym_chiral"] = rec15
    _expect_fail("R12-P1-5: 2-pair eps=2e-15 forged [0, 8e-15, 0, 8e-15] noisy row", _r12_p1_5_two_pair_forged, regen=True)

    # Self-audit v13 regressions: symmetric identical evals exact 0.0 cnet, 1e-12+1ULP QR floor boundary, 1e154 rms safety!
    rec_ideval = _score_real_donor([skew_basis[i] for i in range(4)], [skew_basis[4]] * 4, 91920)
    _expect(rec_ideval["centered_net_donor_separation"] == 0.0 and rec_ideval["fisher_snr"] == 1.0, "Identical evals must yield exact 0.0 cnet and 1.0 fisher")
    _expect(exp_mod._validate_donor_arm_row("v13_ident_evals", rec_ideval)[0] is None, "Identical evals must validate cleanly")
    ulp_floor = math.nextafter(1e-12, math.inf)
    rec_ulp = _score_real_donor([ulp_floor * skew_basis[i] for i in range(4)], [ulp_floor * skew_basis[i] for i in range(4)], 91921)
    _expect(exp_mod._validate_donor_arm_row("v13_ulp_floor", rec_ulp)[0] is None, "1e-12+1ULP QR boundary must validate cleanly")
    rec_big = _score_real_donor([1e150 * skew_basis[i] for i in range(4)], [1e150 * skew_basis[i] for i in range(4)], 91922)
    _expect(math.isfinite(rec_big["rms_rep_norm"]) and exp_mod._validate_donor_arm_row("v13_1e150_safe", rec_big)[0] is None, "1e150 finite Gram must stay overflow-safe")
    rec_ovf = copy.deepcopy(rec_big)
    rec_ovf["donor_coord_witness_8x8"] = [[float(x) * 1e4 for x in row] for row in rec_big["donor_coord_witness_8x8"]]
    _expect(exp_mod._validate_donor_arm_row("v13_1e154_ovf", rec_ovf)[0] is not None, "1e154 overflow witness must reject cleanly")

    # ---- ALL 7 Astra R13 Adversarial & Physical Reliability Regressions (2 P0, 5 P1) ----
    # R13-P0-1: Identical training vectors x==x carrying contradictory raw_norms_sq[1]=0.03125-2e-15 gate power!
    def _r13_p0_1_ident_train_gate(a, b, c):
        arm = a["per_world_dt01"][0]["arms"]["frozen_dormant_K"]
        x = np.zeros((12, 12), dtype=np.float64)
        x[10, 11] = 0.125; x[11, 10] = -0.125
        arm.update(exp_mod._score_order_pair(x, x, x, x))
        g = _gate_from_trajectory(x, osc_orth=0.0, cue_exposure=0.2)
        g.update(noise_power=0.015625, power_noise_ratio=2.0, matrix_gate_open=False)
        cut = 0.03125 - 2e-15
        arm["raw_norms_sq"][1] = cut
        g_ba = copy.deepcopy(g)
        g_ba.update(current_power=cut, noise_power=cut / 4.0, power_noise_ratio=4.0, matrix_gate_open=False)
        arm.update(gate_ab=g, gate_ba=g_ba, mass_ab=g["transient_mass"], mass_ba=g_ba["transient_mass"], ratio_ab=2.0, cue_ratio_ab=0.0, cue_exposure_ab=0.2, matrix_gate_ab=False, matrix_gate_ba=False)
    _expect_fail("R13-P0-1: identical training vectors x==x with contradictory raw_norms_sq[1]=cut", _r13_p0_1_ident_train_gate, regen=True)

    # R13-P0-2: Globally scaled Cauchy-Schwarz slack with z=1e-14*B[0] claiming raw_norms_sq[2:]=[1e-40, 1e-40]!
    def _r13_p0_2_cs_slack(a, b, c):
        for row in c["per_scenario_order"][:5]:
            arm = row["arms"]["living_frontier_ro"]
            x = 0.25 * skew_basis[1]; y = 0.225 * skew_basis[0]; z = 1e-14 * skew_basis[0]
            arm.update(exp_mod._score_order_pair(x + y, x - y, z, -z))
            arm["raw_norms_sq"][2:] = [1e-40, 1e-40]
    _expect_fail("R13-P0-2: held-out raw_norms_sq=[1e-40, 1e-40] contradicting 1e-14 projection", _r13_p0_2_cs_slack, regen=True)
    # Positive check: genuine 1e-20 held-out vectors have |s_ab2 - s_ba2| <= 2e-20 and heldout_decision_vec == [0, 0]!
    rec_1e20 = exp_mod._score_order_pair(0.25 * skew_basis[1] + 0.225 * skew_basis[0], 0.25 * skew_basis[1] - 0.225 * skew_basis[0], 1e-20 * skew_basis[0], -1e-20 * skew_basis[0])
    _expect(abs(rec_1e20["replicable_order_margin"]) <= 2.0001e-20 and rec_1e20["heldout_decision_vec"] == [0, 0] and not rec_1e20["blind_sep"], f"R13-P0-2 genuine 1e-20 order pair must stay <= 2e-20: {rec_1e20}")

    # R13-P1-1: Genuine physical world 2100 noisy eval crossing below 1e-12 floor MUST score and validate cleanly!
    q_r13 = exp_mod._unit_vec(Q21[:, 5] + 0.0024444007873535164 * Q21[:, 0])
    def _ro_r13_p11(ts, br):
        out_r = []
        for ds in _don21(ts):
            s = LivingZeroNNPerturbationSensor(Z0_2100, K0_2100, config=cfg_2100)
            s.stream_sequence(ds + br, steps_per_item=5, dt=0.1)
            o = s.probe_perturbation(q_r13, dt=0.1, n_steps=80)
            _expect(o.onset_raw_token.valid, "R13-P1-1 probe onset must be valid")
            out_r.append(o.bivector_integral)
        return out_r
    rec_r13_p11 = exp_mod._score_4way_donor_unified(
        _ro_r13_p11(t1_21, e1_21), _ro_r13_p11(t2_21, e2_21),
        rel_noise_std=0.10, abs_noise_frob=0.01,
        rng_rel=np.random.default_rng(2100 * 97 + 2), rng_abs=np.random.default_rng(2100 * 97 + 3),
        is_skew_matrix=True,
    )
    _expect(rec_r13_p11["complete_coverage"] and exp_mod._validate_donor_arm_row("r13_p11_subfloor_noise", rec_r13_p11)[0] is None, "R13-P1-1 sub-1e-12 noisy eval MUST score and validate cleanly")

    # R13-P1-2: Genuine physical world 2100 eps=2.629350638017058e-6 identical-replicate zero-noise identity MUST pass!
    t_r13 = [list(g) for g in t1_21]
    t_r13[2] = [exp_mod._unit_vec(x + 2.629350638017058e-6 * (y - x)) for x, y in zip(t_r13[1], t_r13[2])]
    rec_r13_p12 = _sfz21(_don21(t_r13), _don21(t_r13), e1_21, e1_21)
    _expect(exp_mod._validate_donor_arm_row("r13_p12_zero_noise", rec_r13_p12)[0] is None, "R13-P1-2 clean/zero-noise identity MUST pass and validate")

    # R13-P1-3: Evaluation permutation MUST preserve identical permuted eval_valid_mask AND pass cross-arm derangement!
    rng_p13 = np.random.default_rng(2100)
    def _sk_p13():
        xm = rng_p13.standard_normal((12, 12))
        return (xm - xm.T) / 64.0
    P_p13 = [_sk_p13() for _ in range(4)]
    E_base_p13 = [_sk_p13() for _ in range(4)]
    for scale_p13 in (math.nextafter(1e-12, math.inf), math.nextafter(math.nextafter(1e-12, math.inf), math.inf)):
        E_p13 = [e.copy() for e in E_base_p13]
        E_p13[0] *= scale_p13 / float(np.linalg.norm(E_p13[0]))
        D_p13 = E_p13[1:] + E_p13[:1]
        live_p13 = exp_mod._score_4way_donor_unified(P_p13, E_p13, rel_noise_std=0.1, abs_noise_frob=0.01, rng_rel=np.random.default_rng(2100 * 97 + 2), rng_abs=np.random.default_rng(2100 * 97 + 3), is_skew_matrix=True)
        reas_p13 = exp_mod._score_4way_donor_unified(P_p13, D_p13, rel_noise_std=0.1, abs_noise_frob=0.01, rng_rel=np.random.default_rng(2100 * 97 + 6), rng_abs=np.random.default_rng(2100 * 97 + 7), is_skew_matrix=True)
        exp_reas_mask = [live_p13["eval_valid_mask"][(i + 1) % 4] for i in range(4)]
        _expect(reas_p13["eval_valid_mask"] == exp_reas_mask, f"R13-P1-3 masks must permute identically: {live_p13['eval_valid_mask']} vs {reas_p13['eval_valid_mask']}")
        _expect(exp_mod._validate_donor_arm_row("r13_p13_live", live_p13)[0] is None and exp_mod._validate_donor_arm_row("r13_p13_reas", reas_p13)[0] is None, "R13-P1-3 live & reassigned must both validate")
        R_l13 = np.asarray(live_p13["donor_coord_witness_8x8"]); R_r13 = np.asarray(reas_p13["donor_coord_witness_8x8"])
        _expect(np.array_equal(R_l13[:4, :4], R_r13[:4, :4]) and all(np.array_equal(R_r13[:4, 4 + i], R_l13[:4, 4 + ((i + 1) % 4)]) for i in range(4)), "R13-P1-3 derangement prototype-subspace projection must remain bit-exact")

    # R13-P1-4: Held-out cue contraction with exact zero matrix T==0 and 1e-7 nonzero cue vector MUST reject!
    def _r13_p1_4_zero_mat_nonzero_cue(a, b, c):
        arms_01 = a["per_world_dt01"][0]["arms"]
        x = 0.25 * skew_basis[1]; y = 0.325 * skew_basis[0]; z = np.zeros_like(x)
        arms_01["living_frontier_ro"].update(exp_mod._score_order_pair(x + y, x - y, z, z))
        arms_01["living_cue_vec"].update(exp_mod._score_order_pair((x + y) @ q_hat, (x - y) @ q_hat, 1e-7 * np.eye(12)[9], np.zeros(12)))
        a["per_world_dt005"][0]["arms"] = copy.deepcopy(arms_01)
    _expect_fail("R13-P1-4: exact zero held-out matrix with 1e-7 nonzero living_cue_vec", _r13_p1_4_zero_mat_nonzero_cue, regen=True)

    # R13-P1-5: 1e80 asymmetric Gram & overflow witness / gate intermediate overflow MUST reject cleanly!
    def _r13_p1_5_overflow_asym(a, b, c):
        arm, _ = _mk_traj_order_arm(1e80, 1e80, 1e80, is_open=True, is_f3=False, onset_dict=_mk_onset())
        arm["order_diff_gram_4x4"][0][1] += 2e159
        arm["order_diff_gram_4x4"][1][0] -= 2e159
        a["per_world_dt01"][0]["arms"]["dyn_no_meta"] = arm
    _expect_fail("R13-P1-5: 1e80 asymmetric order_diff_gram_4x4", _r13_p1_5_overflow_asym, regen=True)
    # Direct order_coord_witness_4x4 unit rejections (nonzero R_ord[2:, :2], 1e160 overflow, gate 1e160/1e308 overflow)!
    ord_ok = exp_mod._score_order_pair(skew_basis[0], skew_basis[1], skew_basis[0], skew_basis[1])
    _expect(exp_mod._validate_order_arm_row("ord_valid", ord_ok, expect_gates=False, expect_cold_unseen=False, expect_lean_ref=False, is_f3=False)[0] is None, "Valid order witness must pass")
    ord_bad_r = copy.deepcopy(ord_ok); ord_bad_r["order_coord_witness_4x4"][2][0] = 1e-9
    _expect(exp_mod._validate_order_arm_row("ord_bad_rows", ord_bad_r, expect_gates=False, expect_cold_unseen=False, expect_lean_ref=False, is_f3=False)[0] is not None, "Nonzero R_ord[2:, :2] MUST reject")
    ord_ovf = copy.deepcopy(ord_ok); ord_ovf["order_coord_witness_4x4"] = [[float(x) * 1e160 for x in row] for row in ord_ok["order_coord_witness_4x4"]]
    _expect(exp_mod._validate_order_arm_row("ord_ovf", ord_ovf, expect_gates=False, expect_cold_unseen=False, expect_lean_ref=False, is_f3=False)[0] is not None, "1e160 order witness overflow MUST reject")
    g_ovf = _gate_from_trajectory(skew_basis[0], osc_orth=0.0, cue_exposure=0.2)
    g_ovf.update(current_power=1e300, noise_power=1e308, transient_mass=1e200, power_noise_ratio=1e-8, matrix_gate_open=False)
    _expect(exp_mod._validate_gate_obs("gate_ovf", g_ovf) is not None, "Gate intermediate overflow (mass=1e200, npw=1e308) MUST reject")

    # ---- ALL 6 Astra R14 Adversarial & Numerical Reliability Regressions (4 P0, 2 P1) ----
    # R14-P0-1: Orthogonal coordinate permutation AND dense random O(12) rotation of x+y, x-y, 2x, -2x (x _|_ y) MUST NEVER yield blind_sep!
    rng_r14 = np.random.default_rng(14001)
    for k_r14 in (2, 0):
        x14 = 0.25 * skew_basis[1]; y14 = 1e-7 * skew_basis[k_r14]
        rec14 = exp_mod._score_order_pair(x14 + y14, x14 - y14, 2.0 * x14, -2.0 * x14)
        _expect(rec14["s_ab2"] == 0.0 and rec14["s_ba2"] == 0.0 and rec14["heldout_decision_vec"] == [0, 0] and not rec14["blind_sep"], f"R14-P0-1 axis-aligned k={k_r14} must give exact 0 projections: {rec14}")
    for _ in range(10):
        Q14, _ = np.linalg.qr(rng_r14.standard_normal((12, 12)))
        x14r = 0.25 * (Q14 @ skew_basis[1] @ Q14.T)
        y14r = 1e-7 * (Q14 @ skew_basis[0] @ Q14.T)
        rec14r = exp_mod._score_order_pair(x14r + y14r, x14r - y14r, 2.0 * x14r, -2.0 * x14r)
        _expect(rec14r["heldout_decision_vec"] == [0, 0] and not rec14r["blind_sep"], f"R14-P0-1 dense-rotated orthogonal pair must remain unresolved [0,0]: {rec14r}")

    # R14-P0-2: Antipodal held-out matrices (z, -z) with identical nonzero cue vectors (z@q, z@q) MUST reject!
    def _r14_p0_2_antipodal_cue(a, b, c):
        x = 0.25 * skew_basis[1]; y = 0.325 * skew_basis[0]; z = 1e-8 * skew_basis[0]
        for rows in (a["per_world_dt01"], a["per_world_dt005"]):
            for row in rows[:3]:
                row["arms"]["living_frontier_ro"].update(exp_mod._score_order_pair(x + y, x - y, z, -z))
                row["arms"]["living_cue_vec"].update(exp_mod._score_order_pair((x + y) @ q_hat, (x - y) @ q_hat, z @ q_hat, z @ q_hat))
    _expect_fail("R14-P0-2: antipodal held-out matrices with identical cue vectors", _r14_p0_2_antipodal_cue, regen=True)

    # R14-P0-3: Underflowing 1e-200 witness column bypassing static_pull_q zero-or-unit MUST reject!
    def _r14_p0_3_underflow_static_pull(a, b, c):
        u14, v14 = np.eye(12)[0], np.eye(12)[1]
        p_t = [math.sqrt(0.75) * u14 + 0.5 * v14, math.sqrt(0.75) * u14 - 0.5 * v14]
        p_m = [math.sqrt(0.75) * u14 - 0.5 * v14, math.sqrt(0.75) * u14 + 0.5 * v14]
        a["per_world_dt01"][0]["arms"]["static_pull_q"] = exp_mod._score_order_pair(1e-200 * p_t[0], 1e-200 * p_t[1], p_m[0], p_m[1])
    _expect_fail("R14-P0-3: 1e-200 underflowing witness column on static_pull_q", _r14_p0_3_underflow_static_pull, regen=True)

    # R14-P0-4: Impossible 1e-30 inner product on 1e-20 cross-resolution contrasts (product=1e-40) MUST reject!
    def _r14_p0_4_cross_res_additive(a, b, c):
        for rows in (a["per_world_dt01"], a["per_world_dt005"]):
            lf = rows[0]["arms"]["living_frontier_ro"]
            rep14, ts14 = _mk_traj_order_arm(1e-20, 0.0, 0.1, is_open=True, is_f3=False, onset_dict=lf["onset"])
            lf.update(rep14)
            rows[0]["arms"]["living_cue_vec"] = exp_mod._score_order_pair(*(t @ q_hat for t in ts14))
        a["per_world_dt01"][0]["train_contrast_inner_dt01_vs_dt005"] = 1e-30
        a["per_world_dt01"][0]["train_contrast_cos_dt01_vs_dt005"] = 1.0
    _expect_fail("R14-P0-4: 1e-30 impossible cross-resolution inner product on 1e-20 contrasts", _r14_p0_4_cross_res_additive, regen=True)

    # R14-P1-1: Valid donor evaluation near 1e-12 with 1% orth component MUST pass postcondition & derangement under BOTH orderings!
    rng_14p11 = np.random.default_rng(2100)
    def _sk_14():
        xm = rng_14p11.standard_normal((12, 12))
        return (xm - xm.T) / 64.0
    P14_1 = [_sk_14() for _ in range(4)]
    E14_1 = [_sk_14() for _ in range(4)]
    for _ in range(10):
        x14_e = P14_1[0] + 0.01 * _sk_14()
    E14_1[0] = x14_e * (math.nextafter(1e-12, math.inf) / exp_mod._safe_norm(x14_e))
    live_14_1 = exp_mod._score_4way_donor_unified(P14_1, E14_1, rel_noise_std=0.1, abs_noise_frob=0.01, rng_rel=np.random.default_rng(2100 * 97 + 2), rng_abs=np.random.default_rng(2100 * 97 + 3), is_skew_matrix=True)
    perm_14_1 = exp_mod._score_4way_donor_unified(P14_1, E14_1[1:] + E14_1[:1], rel_noise_std=0.1, abs_noise_frob=0.01, rng_rel=np.random.default_rng(2100 * 97 + 6), rng_abs=np.random.default_rng(2100 * 97 + 7), is_skew_matrix=True)
    _expect(live_14_1["complete_coverage"] and perm_14_1["complete_coverage"], "R14-P1-1 both orderings must keep complete_coverage")
    _expect(exp_mod._validate_donor_arm_row("r14_p11_orig", live_14_1)[0] is None and exp_mod._validate_donor_arm_row("r14_p11_perm", perm_14_1)[0] is None, "R14-P1-1 both orderings MUST validate")
    R_l14 = np.asarray(live_14_1["donor_coord_witness_8x8"]); R_p14 = np.asarray(perm_14_1["donor_coord_witness_8x8"])
    _expect(np.array_equal(R_l14[:4, :4], R_p14[:4, :4]) and all(np.array_equal(R_p14[:4, 4 + i], R_l14[:4, 4 + ((i + 1) % 4)]) for i in range(4)), "R14-P1-1 derangement prototype-subspace must stay bit-exact")

    # R14-P1-2: Exact saturating near-coincident skew contraction (eps=1e-10, 1e-12, 1e-14, 0.0) MUST PASS complete verdict integrity!
    def _blade14(i_idx):
        u_b = np.outer(q_hat, np.eye(12)[i_idx])
        return u_b - u_b.T
    tr14 = [0.25 * skew_basis[1] + s * 0.325 * skew_basis[0] for s in (1.0, -1.0)]
    bx14 = 0.25 * _blade14(7)
    for eps14_c in (1e-10, 1e-12, 1e-14, 0.0):
        by14 = (1.0 + eps14_c) * bx14 + eps14_c * _blade14(9)
        f1_c, f2_c, f3_c = copy.deepcopy(f1_ok), copy.deepcopy(f2_ok), copy.deepcopy(f3_ok)
        for rows_c in (f1_c["per_world_dt01"], f1_c["per_world_dt005"]):
            rows_c[0]["arms"]["living_frontier_ro"].update(exp_mod._score_order_pair(*tr14, bx14, by14))
            rows_c[0]["arms"]["living_cue_vec"].update(exp_mod._score_order_pair(*(t @ q_hat for t in (*tr14, bx14, by14))))
        f1_c, f2_c, f3_c = _build_consistent_bundle(f1_c["per_world_dt01"], f1_c["per_world_dt005"], f2_c["per_world"], f3_c["per_scenario_order"], f3_c["per_scenario_donor"])
        v_c14 = exp_mod.evaluate_preregistered_verdicts(f1_c, f2_c, f3_c, is_confirmatory=True)
        _expect(v_c14["universal_integrity_ok"], f"R14-P1-2 exact saturating skew contraction eps={eps14_c} MUST pass integrity: {v_c14}")

    # Pooled-median vs median-of-medians counterexample
    r1_pool = [_mk_f1_row(s, cos_vals=(0.999982, 0.999982, 1.0, 1.0) if i < 13 else (0.999982, 0.999982, 0.999982, 0.999982), include_train_cos=True) for i, s in enumerate(exp_mod.CONF_F1_SEEDS)]
    f1_p, f2_p, f3_p = _build_consistent_bundle(r1_pool, r1_005, r2, r3o, r3d)
    v_p = exp_mod.evaluate_preregistered_verdicts(f1_p, f2_p, f3_p, is_confirmatory=True)
    _expect(not v_p["verdicts"]["H1d_purity_frame_cv_zero_false"], f"Pooled 96-probe median 0.999982 must FAIL H1d: {v_p}")


def test_reversed_arm_order_parity_and_fail_closed_validation():
    sensor, rng = _make_sensor(seed=15, N=16, D=8)
    qa = rng.standard_normal(8); qa /= np.linalg.norm(qa)
    qb = rng.standard_normal(8); qb /= np.linalg.norm(qb)
    q = rng.standard_normal(8); q /= np.linalg.norm(q)

    c1a, c1b = sensor.clone(), sensor.clone()
    c1a.stream_sequence([qa, qb], steps_per_item=3, dt=0.1)
    c1b.stream_sequence([qb, qa], steps_per_item=3, dt=0.1)
    r1a = c1a.probe_perturbation(q, dt=0.1, n_steps=20)
    r1b = c1b.probe_perturbation(q, dt=0.1, n_steps=20)

    c2b, c2a = sensor.clone(), sensor.clone()
    c2b.stream_sequence([qb, qa], steps_per_item=3, dt=0.1)
    c2a.stream_sequence([qa, qb], steps_per_item=3, dt=0.1)
    r2b = c2b.probe_perturbation(q, dt=0.1, n_steps=20)
    r2a = c2a.probe_perturbation(q, dt=0.1, n_steps=20)
    _expect(np.array_equal(r1a.bivector_integral, r2a.bivector_integral), "Reversed arm order drift on A")
    _expect(np.array_equal(r1b.bivector_integral, r2b.bivector_integral), "Reversed arm order drift on B")

    with pytest.raises(ValueError):
        LivingSensorConfig(tau_fast=3.0, tau_slow=1.0)
    with pytest.raises(ValueError):
        LivingSensorConfig(coupling_norm_mode="bogus")
    with pytest.raises(TypeError):
        LivingSensorConfig(living_k=1)  # type: ignore[arg-type]


def test_confirmatory_allow_dirty_cli_fail_closed():
    """Isolated CLI guard test: `--confirmatory --allow-dirty` MUST abort immediately before any run."""
    proc = subprocess.run(
        [sys.executable, str(DRIVER_PATH), "--confirmatory", "--allow-dirty"],
        capture_output=True,
        text=True,
        check=False,
    )
    _expect(proc.returncode != 0 and "forbidden" in (proc.stderr + proc.stdout).lower(), "--confirmatory --allow-dirty must abort!")
