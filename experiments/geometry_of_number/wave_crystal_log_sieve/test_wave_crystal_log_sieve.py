"""Unit and invariant test suite for Experiment R-J7 (wave_crystal_log_sieve).

Compatible with both standard (`python3 -B`) and optimized (`python3 -B -O`) execution (never uses
bare `assert`). Strictly executes on DEV_SEEDS (1200001..1200024) — never opens sealed 1400xxx worlds.
"""
from __future__ import annotations

import math
import sys
from pathlib import Path
import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[3]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from experiments.geometry_of_number.wave_crystal_log_sieve.physics import (
    ClosedLoopWaveCrystalParams,
    LogDirichletCavityParams,
    audit_log_dirichlet_ode,
    audit_wave_crystal_closed_loop_ode,
    eval_wave_crystal_free_capital,
    evolve_log_dirichlet_cavity,
    mu_gate,
    shifted_clr_slope,
    verify_first_laws,
)
from experiments.geometry_of_number.wave_crystal_log_sieve.run import compute_bundle_digests
from experiments.geometry_of_number.wave_crystal_log_sieve.score import apply_holm, paired_test
from experiments.geometry_of_number.wave_crystal_log_sieve.worlds import (
    ALL_PRODUCTION_SEEDS,
    DEV_SEEDS,
    assert_disjoint_splits,
    make_manybody_anonymous_world,
    make_unordered_log_cavity_world,
    make_unordered_medium_shift_world,
)


def _check(cond: bool, msg: str) -> None:
    if not cond:
        raise AssertionError(msg)


def test_seed_namespace_and_split_seals() -> None:
    assert_disjoint_splits()
    _check(min(ALL_PRODUCTION_SEEDS) >= 1400000, "Confirmatory seeds must be >= 1400000")
    _check(len(set(ALL_PRODUCTION_SEEDS) & set(DEV_SEEDS)) == 0, "DEV/Confirmatory seed collision")

    w_mb = make_manybody_anonymous_world(DEV_SEEDS[0], W=56, frac_lie=0.25, holdout_frac=0.06)
    obs_s = set(map(tuple, w_mb.obs_edges.tolist()))
    held_s = set(map(tuple, w_mb.held_edges.tolist()))
    _check(len(obs_s & held_s) == 0, "Observed and held-out graph edges overlap")

    w_lc = make_unordered_log_cavity_world(DEV_SEEDS[1], d_max=53)
    # Verify tubes are genuinely unordered (not monotonically sorted)
    _check(not bool(np.all(np.diff(w_lc.tubes) >= 0.0)), "Unordered resonator cloud was accidentally sorted")

    w_ms = make_unordered_medium_shift_world(DEV_SEEDS[2], d_max=45)
    _check(not bool(np.all(np.diff(w_ms.tubes) >= 0.0)), "Unordered medium-shift cloud was accidentally sorted")


def test_first_laws_and_8sector_gradient_fd() -> None:
    fl = verify_first_laws(DEV_SEEDS[0])
    _check(fl["projective_warp_err"] <= 1e-13, f"Projective warp err too large: {fl['projective_warp_err']}")
    _check(fl["mu_gate_err"] <= 1e-14 and fl["mu_gate_in_unit"] == 1.0, "mu_gate bounds/evenness failed")
    _check(fl["log_law_mismatches"] == 0.0, f"Log law mismatches: {fl['log_law_mismatches']}")
    _check(fl["horizon_mismatches"] == 0.0 and fl["witness_2491_118_ok"] == 1.0, "D_max=53 horizon check failed")
    _check(fl["perm_invariance_err"] <= 1e-13 and fl["sigma2_max_psi_abs"] < 0.90, "Dirichlet contraction failed")
    _check(fl["euler_cross_echo_err"] <= 1e-13, "Euler two-prime cross-echo failed")
    _check(fl["sv_det_err"] <= 1e-13 and fl["sv_shadow_dh_max"] <= 1e-11, "Stormer-Verlet conservation failed")

    # Finite-difference check on mu_gate derivative and 8-sector F_wc scalar wave derivatives (kw, uw)
    rng = np.random.default_rng(DEV_SEEDS[3])
    lams = rng.uniform(-1.2, 1.4, size=12)
    _, dmu_an = mu_gate(lams, lam_gate=0.05)
    eps = 1e-7
    mu_p, _ = mu_gate(lams + eps, lam_gate=0.05)
    mu_m, _ = mu_gate(lams - eps, lam_gate=0.05)
    _check(float(np.max(np.abs(dmu_an - (mu_p - mu_m) / (2.0 * eps)))) <= 1e-8, "mu_gate derivative FD mismatch")

    w = make_manybody_anonymous_world(DEV_SEEDS[1], W=20, frac_lie=0.25, holdout_frac=0.06)
    p = ClosedLoopWaveCrystalParams()
    x = rng.normal(0.0, 1.0, size=w.W)
    y = rng.normal(0.0, 0.2, size=w.W)
    lam = rng.uniform(-0.1, 1.0, size=w.M_op)
    bt = rng.normal(0.0, 0.1, size=w.M_op)
    K = rng.uniform(0.2, 1.4, size=len(w.obs_edges))
    Kw = rng.uniform(0.3, 1.4, size=w.W)
    kw, uw = 45.0, -0.85
    s0_sq = 0.015
    sr = math.sqrt(899.0 / (float(w.W * w.W) - 1.0))
    sig = p.sigma_fine_factor * sr
    beta_a = p.beta_base / (sr * sr)

    f_kw_p = eval_wave_crystal_free_capital(x, y, lam, bt, K, kw + eps, uw, Kw, w.obs_edges, sig, p.tau_fine, beta_a, p.g_sw, s0_sq, p)
    f_kw_m = eval_wave_crystal_free_capital(x, y, lam, bt, K, kw - eps, uw, Kw, w.obs_edges, sig, p.tau_fine, beta_a, p.g_sw, s0_sq, p)
    fd_kw = (f_kw_p - f_kw_m) / (2.0 * eps)
    mu_v, _ = mu_gate(lam, lam_gate=p.lam_gate)
    w_loc = s0_sq / (s0_sq + bt * bt)
    an_kw = -p.g_sw * float(np.sum(Kw * (x - uw) * np.sin(kw * (x - uw)))) - p.g_step * float(np.sum((1.0 - mu_v) * w_loc * bt * np.sin(kw * bt)))
    _check(abs(fd_kw - an_kw) <= 1e-6, f"g_kw FD mismatch: {fd_kw} vs {an_kw}")

    f_uw_p = eval_wave_crystal_free_capital(x, y, lam, bt, K, kw, uw + eps, Kw, w.obs_edges, sig, p.tau_fine, beta_a, p.g_sw, s0_sq, p)
    f_uw_m = eval_wave_crystal_free_capital(x, y, lam, bt, K, kw, uw - eps, Kw, w.obs_edges, sig, p.tau_fine, beta_a, p.g_sw, s0_sq, p)
    fd_uw = (f_uw_p - f_uw_m) / (2.0 * eps)
    d_coeff = np.exp(-0.5 * lam) - np.exp(0.5 * lam)
    an_uw = p.g_sw * float(np.sum(Kw * kw * np.sin(kw * (x - uw)))) - p.g_orig * float(np.sum(mu_v * (d_coeff * uw - bt) * d_coeff))
    _check(abs(fd_uw - an_uw) <= 1e-5, f"g_uw FD mismatch: {fd_uw} vs {an_uw}")

    # Full 8-sector central FD check across remaining 6 array sectors (x, y, lam, bt, K, Kw)
    src, dst, op = w.obs_edges[:, 0], w.obs_edges[:, 1], w.obs_edges[:, 2]
    E = len(w.obs_edges)
    M_dst = np.zeros((E, w.W), dtype=np.float64); M_dst[np.arange(E), dst] = 1.0
    M_src = np.zeros((E, w.W), dtype=np.float64); M_src[np.arange(E), src] = 1.0
    M_op_m = np.zeros((E, w.M_op), dtype=np.float64); M_op_m[np.arange(E), op] = 1.0
    s2 = sig * sig
    ep, em = np.exp(0.5 * lam)[op], np.exp(-0.5 * lam)[op]
    dx = em * x[dst] - ep * x[src] - bt[op]
    dy = em * y[dst] - ep * y[src]
    den = s2 + dx * dx + dy * dy
    ce = (s2 - (dx * dx + dy * dy)) / den
    fac = -(4.0 * s2) / (den * den)
    kfx, kfy = K * fac * dx, K * fac * dy
    dfx, dfy = x[:, None] - x[None, :], y[:, None] - y[None, :]
    lg = -beta_a * (dfx * dfx + dfy * dfy); lg -= np.max(lg, axis=1, keepdims=True)
    P = np.exp(lg); P /= np.sum(P, axis=1, keepdims=True); Ps = P + P.T
    gd = p.tau_fine * beta_a
    ph_w = kw * (x - uw)
    mu_v, dmu_v = mu_gate(lam, lam_gate=p.lam_gate)
    dd_coeff = -0.5 * (np.exp(-0.5 * lam) + np.exp(0.5 * lam))
    delta0 = d_coeff * uw - bt
    dw_loc = -(2.0 * s0_sq * bt) / ((s0_sq + bt * bt) ** 2)

    an_gx = (kfx * em) @ M_dst - (kfx * ep) @ M_src - p.g1 * float(np.sum(x)) - (p.gv / float(w.W)) * (float(np.mean(x * x)) - 1.0) * x + 2.0 * gd * np.sum(Ps * dfx, axis=1) - p.g_sw * Kw * kw * np.sin(ph_w)
    an_gy = (kfy * em) @ M_dst - (kfy * ep) @ M_src - p.gy * y + 2.0 * gd * np.sum(Ps * dfy, axis=1)
    an_gl = (-0.5 * (kfx * (em * x[dst] + ep * x[src]) + kfy * (em * y[dst] + ep * y[src]))) @ M_op_m - dmu_v * (p.g_flat + p.g_step * w_loc * np.cos(kw * bt)) - 0.5 * p.g_orig * dmu_v * (delta0 * delta0) - p.g_orig * mu_v * delta0 * (dd_coeff * uw)
    an_gb = (-kfx) @ M_op_m + p.g_step * (1.0 - mu_v) * (dw_loc * np.cos(kw * bt) - w_loc * kw * np.sin(kw * bt)) + p.g_orig * mu_v * delta0
    an_gK = ce - shifted_clr_slope(K, p.r_e, p.k_obs)
    an_gKw = p.g_sw * (np.cos(ph_w) - shifted_clr_slope(Kw, p.r_w, p.k_obs))

    def _fd_vec(arr: np.ndarray, eval_fn) -> np.ndarray:
        out = np.empty_like(arr)
        for i in range(len(arr)):
            ap, am = arr.copy(), arr.copy()
            ap[i] += eps
            am[i] -= eps
            out[i] = (eval_fn(ap) - eval_fn(am)) / (2.0 * eps)
        return out

    _check(float(np.max(np.abs(_fd_vec(x, lambda v: eval_wave_crystal_free_capital(v, y, lam, bt, K, kw, uw, Kw, w.obs_edges, sig, p.tau_fine, beta_a, p.g_sw, s0_sq, p)) - an_gx))) <= 1e-5, "gx FD mismatch")
    _check(float(np.max(np.abs(_fd_vec(y, lambda v: eval_wave_crystal_free_capital(x, v, lam, bt, K, kw, uw, Kw, w.obs_edges, sig, p.tau_fine, beta_a, p.g_sw, s0_sq, p)) - an_gy))) <= 1e-5, "gy FD mismatch")
    _check(float(np.max(np.abs(_fd_vec(lam, lambda v: eval_wave_crystal_free_capital(x, y, v, bt, K, kw, uw, Kw, w.obs_edges, sig, p.tau_fine, beta_a, p.g_sw, s0_sq, p)) - an_gl))) <= 1e-5, "gl FD mismatch")
    _check(float(np.max(np.abs(_fd_vec(bt, lambda v: eval_wave_crystal_free_capital(x, y, lam, v, K, kw, uw, Kw, w.obs_edges, sig, p.tau_fine, beta_a, p.g_sw, s0_sq, p)) - an_gb))) <= 1e-5, "gb FD mismatch")
    _check(float(np.max(np.abs(_fd_vec(K, lambda v: eval_wave_crystal_free_capital(x, y, lam, bt, v, kw, uw, Kw, w.obs_edges, sig, p.tau_fine, beta_a, p.g_sw, s0_sq, p)) - an_gK))) <= 1e-5, "gK FD mismatch")
    _check(float(np.max(np.abs(_fd_vec(Kw, lambda v: eval_wave_crystal_free_capital(x, y, lam, bt, K, kw, uw, v, w.obs_edges, sig, p.tau_fine, beta_a, p.g_sw, s0_sq, p)) - an_gKw))) <= 1e-5, "gKw FD mismatch")


def test_unordered_permutation_equivariance_and_ode_audits() -> None:
    w = make_unordered_log_cavity_world(DEV_SEEDS[2], d_max=53)
    p_ld = LogDirichletCavityParams(steps_cav=40)
    w_one = np.ones(len(w.train_pulses[:400]), dtype=np.float64)
    k0, psi0 = evolve_log_dirichlet_cavity(w.tubes, w.train_pulses[:400], w_one, w.omega_true, "clr", True, None, p_ld)
    perm = np.random.default_rng(DEV_SEEDS[4]).permutation(len(w.tubes))
    kp, psip = evolve_log_dirichlet_cavity(w.tubes[perm], w.train_pulses[:400], w_one, w.omega_true, "clr", True, None, p_ld)
    _check(float(np.max(np.abs(k0[perm] - kp))) <= 1e-12, "Log-Dirichlet ODE failed unordered permutation equivariance")
    _check(abs(psi0 - psip) <= 1e-12 and psi0 < 0.85, "Log-Dirichlet contraction drifted under permutation")

    ld_aud = audit_log_dirichlet_ode(w.tubes, w.train_pulses, w.omega_true, LogDirichletCavityParams())
    _check(ld_aud["work_auto"] == 0.0 and ld_aud["balance_err"] <= 1e-4 and ld_aud["multibounce_refine_ratio"] <= 0.35, f"Log-Dirichlet ODE audit failed: {ld_aud}")

    w_mb = make_manybody_anonymous_world(DEV_SEEDS[1], W=56, frac_lie=0.25, holdout_frac=0.06)
    wc_aud = audit_wave_crystal_closed_loop_ode(w_mb.W, w_mb.M_op, w_mb.obs_edges, DEV_SEEDS[1] + 55)
    _check(
        wc_aud["work_auto"] == 0.0
        and wc_aud["balance_err"] <= 1e-4
        and wc_aud["min_dF_auto"] >= -1e-6
        and wc_aud["restore_F_diff"] == 0.0
        and wc_aud["refine_ratio"] <= 0.30,
        f"Closed-loop 8-sector Wave-Crystal ODE audit failed: {wc_aud}",
    )


def test_holm_and_bundle_digests() -> None:
    a = np.ones(24, dtype=np.float64)
    b = np.zeros(24, dtype=np.float64)
    t1 = paired_test(a, b, "test_all_wins", True, "mean")
    t2 = paired_test(b, a, "test_all_losses", True, "mean")
    fam = apply_holm([t1, t2])
    _check(fam[0]["p_holm"] < 1e-6 and fam[1]["p_holm"] == 1.0, f"Holm adjustment failed: {fam}")
    per_f, b_sha = compute_bundle_digests()
    _check(len(per_f) == 12 and len(b_sha) == 64, "Bundle digest verification failed")


def main() -> None:
    test_seed_namespace_and_split_seals()
    test_first_laws_and_8sector_gradient_fd()
    test_unordered_permutation_equivariance_and_ode_audits()
    test_holm_and_bundle_digests()
    print("ALL R-J7 UNIT & INVARIANT TESTS PASSED.")


if __name__ == "__main__":
    main()
