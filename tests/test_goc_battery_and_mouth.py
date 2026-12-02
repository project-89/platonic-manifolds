"""Unit, behavioral, parity, & synthetic-ruler invariant tests for `zero_nn.goc_battery_and_mouth` (`v0.12.0`)."""
from __future__ import annotations

import ast
import importlib.util
import inspect
import sys
import textwrap
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

import zero_nn
from zero_nn.goc_battery_and_mouth import (
    _transport_sphere,
    calibrate_c1_ruler,
    calibrate_c3_prime_curvature_ruler,
    center_renorm,
    fit_analytical_organ4_mouth,
    loop_fisher_holonomy_angle,
    mouth_full_vocab_distribution_batch,
    mouth_slice_distribution,
    pas_sphere_prefix,
    physical_c0_internal_cleanup,
    run_c2_looping_battery,
    run_c3a_fisher_holonomy_battery,
    run_c3b_gauge_holonomy_and_closure,
    run_c4_poise_battery,
    run_c5_self_access_battery,
    sample_cov_matched_directions,
    speak_organ4_50k_mouth,
    svd_ridge_gcv_fit_predict,
    vr_max_h1_persistence_exact,
)


def test_zero_nn_version_012() -> None:
    parts = tuple(int(x) for x in zero_nn.__version__.split(".")[:3])
    assert parts >= (0, 12, 0)


def test_zero_argmax_in_physical_c0_internal_cleanup_ast() -> None:
    src = textwrap.dedent(inspect.getsource(physical_c0_internal_cleanup))
    tree = ast.parse(src)
    forbidden = {
        "argmax", "argmin", "argsort", "argpartition",
        "amax", "amin", "nanargmax", "nanargmin",
        "sort", "sorted", "partition", "getattr", "max", "min",
    }
    for node in ast.walk(tree):
        if isinstance(node, ast.Name):
            assert node.id not in forbidden
        elif isinstance(node, ast.Attribute):
            assert node.attr not in forbidden


def test_physical_c0_internal_cleanup_behavior_win_and_abstain() -> None:
    """Behavioral test of `physical_c0_internal_cleanup` exercising BOTH winner & fail-closed abstain paths."""

    @dataclass
    class _DummyCfg:
        dim: int
        n_fast_registers: int
        n_outer_registers: int
        n_steps: int
        gap_steps: int
        g_recall: float
        mu_recall: float
        recall_drive_power: float

    class _DummyBody:
        def __init__(self, cfg: _DummyCfg, seed: int = 0) -> None:
            self.cfg = cfg
            self.keys: list[np.ndarray] = []
            self.vals: list[np.ndarray] = []

        def present_and_learn(self, k: np.ndarray, v: np.ndarray, commit_broadcast: float = 0.0) -> None:
            self.keys.append(k.copy())
            self.vals.append(v.copy())

        def query_recall(self, x: np.ndarray) -> dict[str, Any]:
            sims = np.array([float(np.dot(k, x)) for k in self.keys], dtype=np.float64)
            high = [i for i, s in enumerate(sims) if s > 0.85]
            if len(high) == 1:
                return {"y_out": self.vals[high[0]].copy(), "n_lit": 1}
            y_mix = np.zeros(self.cfg.dim, dtype=np.float64)
            for i in high:
                y_mix += 0.5 * self.vals[i]
            return {"y_out": y_mix, "n_lit": len(high)}

    protos = [np.eye(8)[i] for i in range(4)]
    noisy = protos[2] + 0.1 * protos[0]
    noisy /= np.linalg.norm(noisy)
    res_win = physical_c0_internal_cleanup(noisy, protos, _DummyBody, _DummyCfg, seed=1)
    assert res_win["cleaned"] is True
    assert res_win["abstained"] is False
    assert res_win["proto_idx"] == 2
    assert float(np.dot(res_win["z_clean"], protos[2])) > 0.999999

    ambig = (protos[0] + protos[1]) / np.sqrt(2.0)
    res_abs = physical_c0_internal_cleanup(ambig, protos, _DummyBody, _DummyCfg, seed=2)
    assert res_abs["cleaned"] is False
    assert res_abs["abstained"] is True
    assert res_abs["proto_idx"] is None
    assert float(np.dot(res_abs["z_clean"], ambig)) > 0.999999


def test_vr_exact_h1_circle_analytic_and_c1_ruler() -> None:
    th = np.linspace(0.0, 2.0 * np.pi, 60, endpoint=False)
    circ = np.c_[np.cos(th), np.sin(th)]
    pers = vr_max_h1_persistence_exact(circ)
    analytic = float(np.sqrt(3.0) - 2.0 * np.sin(np.pi / 60.0))
    assert abs(pers - analytic) < 1e-12
    ruler = calibrate_c1_ruler(dim=24, n_pool=180, n_sub=48, n_rep=3, n_null=8, min_pass=2, amp_scale=2.0, seed=42001)
    assert ruler["ruler_passed"] is True


def test_c2_looping_frozen_roundoff_guard_and_c3a_dense_vs_qr_parity() -> None:
    rng = np.random.default_rng(42018)
    t = np.linspace(0.0, 8.0 * np.pi, 160, endpoint=False)
    traj = np.zeros((len(t), 8), dtype=np.float64)
    traj[:, 0] = np.cos(t)
    traj[:, 1] = np.sin(t)
    c2_pos = run_c2_looping_battery(center_renorm(traj), min_lag=5, q=90.0)
    assert c2_pos["pass"] is True
    assert c2_pos["n_nonzero_winding"] > 0

    frozen_noisy = np.ones((80, 8), dtype=np.float64) + 1e-15 * rng.standard_normal((80, 8))
    Zc_f = center_renorm(frozen_noisy)
    assert float(np.max(np.abs(Zc_f))) == 0.0
    c2_neg = run_c2_looping_battery(Zc_f, min_lag=5, q=90.0)
    assert c2_neg["pass"] is False
    assert c2_neg["n_returning_segments"] == 0

    e0 = np.array([1.0, 0.0, 0.0, 0.0])
    e1 = np.array([0.0, 1.0, 0.0, 0.0])
    e2 = np.array([0.0, 0.0, 1.0, 0.0])
    r_oct = loop_fisher_holonomy_angle(np.stack([e0, e1, e2], axis=0), n_probe=6, seed=0)
    assert r_oct["mean_angle"] > 0.5

    great_circle = np.stack([e0, (e0 + e1) / np.sqrt(2.0), e1, (e0 + e1) / np.sqrt(2.0)], axis=0)
    r_gc = loop_fisher_holonomy_angle(great_circle, n_probe=6, seed=0)
    assert r_gc["mean_angle"] < 1e-7

    probs_loop = np.array([
        [0.90, 0.05, 0.04, 0.01],
        [0.05, 0.90, 0.04, 0.01],
        [0.04, 0.05, 0.90, 0.01],
        [0.90, 0.05, 0.04, 0.01],
    ], dtype=np.float64)
    c3a_pos = run_c3a_fisher_holonomy_battery(probs_loop, [(0, 3)], seed=3)
    assert c3a_pos["pass"] is True and c3a_pos["mean_angle"] > 0.1 and c3a_pos["mean_soi"] > 0.0
    probs_const = np.tile(np.array([[0.25, 0.25, 0.25, 0.25]]), (6, 1))
    c3a_neg = run_c3a_fisher_holonomy_battery(probs_const, [(0, 5)], seed=3)
    assert c3a_neg["pass"] is False and c3a_neg["mean_angle"] == 0.0

    # Direct same-probe dense vs thin-QR exact parity check (`< 1e-12`) in D = 200!
    D_hi, L_loop = 200, 6
    U_hi = rng.standard_normal((L_loop, D_hi))
    U_hi /= np.linalg.norm(U_hi, axis=1, keepdims=True)
    Q_hi, R_hi = np.linalg.qr(U_hi.T, mode="reduced")
    U_sub = R_hi.T
    v_full = rng.standard_normal(D_hi)
    v_full -= float(np.dot(v_full, U_hi[0])) * U_hi[0]
    v_full /= np.linalg.norm(v_full)
    # Dense full-D transport
    w_dense = v_full.copy()
    for i in range(L_loop - 1):
        w_dense = _transport_sphere(U_hi[i], U_hi[i + 1], w_dense)
    w_dense = _transport_sphere(U_hi[-1], U_hi[0], w_dense)
    w_dense -= float(np.dot(w_dense, U_hi[0])) * U_hi[0]
    w_dense /= np.linalg.norm(w_dense)
    ang_dense = float(np.arccos(np.clip(np.dot(v_full, w_dense), -1.0, 1.0)))
    # Thin-QR subspace transport on the exact same probe
    v_par = Q_hi.T @ v_full
    perp_sq = max(0.0, 1.0 - float(np.dot(v_par, v_par)))
    w_par = v_par.copy()
    for i in range(L_loop - 1):
        w_par = _transport_sphere(U_sub[i], U_sub[i + 1], w_par)
    w_par = _transport_sphere(U_sub[-1], U_sub[0], w_par)
    w_par -= float(np.dot(w_par, U_sub[0])) * U_sub[0]
    w_norm = float(np.sqrt(float(np.dot(w_par, w_par)) + perp_sq))
    ang_qr = float(np.arccos(np.clip((float(np.dot(v_par, w_par)) + perp_sq) / w_norm, -1.0, 1.0)))
    assert abs(ang_dense - ang_qr) < 1e-12

    # High-D thin-QR API check on embedded octant vs great-circle in R^200
    u_oct_hi = np.zeros((3, 200), dtype=np.float64)
    u_oct_hi[0, 0] = 1.0
    u_oct_hi[1, 1] = 1.0
    u_oct_hi[2, 2] = 1.0
    r_oct_hi = loop_fisher_holonomy_angle(u_oct_hi, n_probe=12, seed=4)
    assert r_oct_hi["mean_angle"] > 0.02 and abs(r_oct_hi["loop_length"] - 1.5 * np.pi) < 1e-12
    u_gc_hi = np.zeros((4, 200), dtype=np.float64)
    u_gc_hi[0, 0] = 1.0
    u_gc_hi[1, 0], u_gc_hi[1, 1] = 1.0 / np.sqrt(2.0), 1.0 / np.sqrt(2.0)
    u_gc_hi[2, 1] = 1.0
    u_gc_hi[3] = u_gc_hi[1]
    r_gc_hi = loop_fisher_holonomy_angle(u_gc_hi, n_probe=12, seed=4)
    assert r_gc_hi["mean_angle"] < 1e-7


def test_c3b_goldilocks_holonomy_closure_and_c3_prime_honest_ruler() -> None:
    rng = np.random.default_rng(42017)
    R_rot = np.eye(8)
    R_rot[:2, :2] = [[0.0, -1.0], [1.0, 0.0]]
    R_flip = np.eye(8)
    R_flip[0, 0] = -1.0
    R_flip[2, 2] = -1.0
    states = rng.standard_normal((8, 8))
    states /= np.linalg.norm(states, axis=1, keepdims=True)
    words = [[0, 0, 0, 0], [1, 1], [0, 1, 0, 1]]

    na = run_c3b_gauge_holonomy_and_closure({0: R_rot, 1: R_flip}, words, states, dim=8)
    assert na["mean_comm_holonomy"] > 1.0
    assert na["mean_identity_loop_closure"] > 0.999999
    assert na["goldilocks_holonomy_closure_index"] > 1.0
    assert na["n_missing_op_steps"] == 0

    ab = run_c3b_gauge_holonomy_and_closure({0: R_rot, 1: R_rot @ R_rot}, words, states, dim=8)
    assert ab["mean_comm_holonomy"] < 1e-14
    assert ab["goldilocks_holonomy_closure_index"] < 1e-14

    em = run_c3b_gauge_holonomy_and_closure({}, words, states, dim=8)
    assert em["n_missing_op_steps"] > 0 and em["goldilocks_holonomy_closure_index"] == 0.0

    r3p = calibrate_c3_prime_curvature_ruler(seed=42003)
    assert r3p["ruler_passed"] is False
    assert r3p["status"] == "RULER_FAILED_WITHHELD_PER_GOC_V31"


def test_c4_poise_svd_ridge_and_organ4_mouth_batch() -> None:
    rng = np.random.default_rng(42007)
    t = np.linspace(0.0, 6.0 * np.pi, 80, endpoint=False)
    walk = np.zeros((80, 6), dtype=np.float64)
    walk[:, 0] = np.cos(t)
    walk[:, 1] = np.sin(t)
    walk[:, 2] = 0.4 * np.cos(2.0 * t)
    walk[:, 3] = 0.4 * np.sin(2.0 * t)
    pert_pas = [pas_sphere_prefix(center_renorm(walk + 0.05 * rng.standard_normal(walk.shape))) for _ in range(4)]
    c4_pos = run_c4_poise_battery(center_renorm(walk), pert_pas, sigma=0.05, n_shuffle=20, seed=11)
    assert c4_pos["above_surrogate"] is True
    assert c4_pos["susceptibility_chi"] > 0.0

    frozen = np.ones((40, 6), dtype=np.float64) + 1e-15 * rng.standard_normal((40, 6))
    c4_neg = run_c4_poise_battery(center_renorm(frozen), [], sigma=0.05, n_shuffle=20, seed=11)
    assert c4_neg["pass_i"] is False
    assert c4_neg["adjacent_alignment"] == 1.0
    assert c4_neg["susceptibility_chi"] == 0.0

    X_tr = rng.standard_normal((120, 6))
    w_gt = np.array([2.0, -1.5, 0.5, 0.0, 1.0, -0.8])
    y_tr = X_tr @ w_gt + 0.05 * rng.standard_normal(120)
    X_te = rng.standard_normal((40, 6))
    y_te = X_te @ w_gt
    y_hat, w_est, alpha = svd_ridge_gcv_fit_predict(X_tr, y_tr, X_te)
    assert y_hat is not None and alpha > 0.0
    assert float(np.linalg.norm(w_est - w_gt)) < 0.15
    assert float(np.mean((y_hat - y_te) ** 2)) < 0.02

    Z_atlas = rng.standard_normal((1000, 32))
    Z_atlas /= np.linalg.norm(Z_atlas, axis=1, keepdims=True)
    X_st = np.eye(8, 16)
    tids_s0 = [10, 20, 30, 40, 50, 60, 70, 80]
    tids_s1 = [110, 120, 130, 140, 150, 160, 170, 180]
    projs = fit_analytical_organ4_mouth(X_st, [Z_atlas[tids_s0], Z_atlas[tids_s1]])
    for i in range(8):
        out = speak_organ4_50k_mouth(X_st[i], projs, Z_atlas, beta=12.0)
        assert out["scored_vocab_size"] == 1000
        assert out["spoken_token_ids"] == [tids_s0[i], tids_s1[i]]
        assert out["mean_entropy"] > 0.0
    p_sl, ent_sl = mouth_slice_distribution(X_st[0], projs[0], Z_atlas, beta=12.0)
    P_b, H_b = mouth_full_vocab_distribution_batch(X_st[:3], projs[0], Z_atlas, beta=12.0)
    assert P_b.shape == (3, 1000) and H_b.shape == (3,)
    assert float(np.max(np.abs(P_b[0] - p_sl))) < 1e-12
    assert abs(float(H_b[0]) - ent_sl) < 1e-12

    n_ep, T = 6, 40
    own = rng.standard_normal((n_ep * T, 8))
    other = rng.standard_normal((n_ep * T, 8))
    ep = np.repeat(np.arange(n_ep), T)
    w_true = rng.standard_normal(8)
    y_sig = own @ w_true + 0.3 * rng.standard_normal(n_ep * T)
    c5_pos = run_c5_self_access_battery(own, other, y_sig, ep, lags=4, n_folds=3, n_perm=19, seed=5)
    assert c5_pos["dR2"] > 0.50 and c5_pos["pass_a"] is True

    y_decoupled = other @ w_true + 0.3 * rng.standard_normal(n_ep * T)
    c5_neg = run_c5_self_access_battery(own, other, y_decoupled, ep, lags=4, n_folds=3, n_perm=19, seed=5)
    assert c5_neg["dR2"] < 0.05 and c5_neg["pass_a"] is False

    dirs = sample_cov_matched_directions(own, n_dirs=5, seed=7)
    assert len(dirs) == 5
    for d, sd in dirs:
        assert abs(float(np.linalg.norm(d)) - 1.0) < 1e-12 and sd > 0.0

    for mod in ("torch", "mlx", "transformers", "sklearn", "ripser"):
        assert mod not in sys.modules


def test_exp17_v21_seed_disjointness() -> None:
    """Machine-checked disjointness across ALL dry-run, confirmatory, internal, and legacy seeds."""
    bench_path = (
        Path(__file__).resolve().parents[1]
        / "experiments"
        / "exp_next_17_stage_s3_living_mind_mouth_and_goc"
        / "bench_exp_next_17_mouth_and_goc.py"
    )
    if not bench_path.exists():
        return
    # Verify seed disjointness strictly via pure AST/module load (if sibling foundation present)
    found_dir = Path(__file__).resolve().parents[2] / "foundation"
    if not found_dir.is_dir():
        return
    spec = importlib.util.spec_from_file_location("_bench_exp17_seed_check", bench_path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    res = mod.verify_seed_disjointness()
    assert res["passed"] is True
    assert res["n_dry_run_seeds"] == res["n_dry_run_unique"]
    assert res["n_confirmatory_seeds"] == res["n_confirmatory_unique"]
    assert res["n_cross_mode_overlap"] == 0
    assert res["min_derived_seed"] >= 100_000
