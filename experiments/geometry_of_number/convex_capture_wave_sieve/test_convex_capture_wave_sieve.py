"""Unit tests for Experiment R-J11 (convex_capture_wave_sieve).

Compatible with both `python3 -B` and `python3 -B -O` (uses explicit _check() raises instead of assert)
and strictly restricts all test executions to DEV_SEEDS (< 1300000) so sealed confirmatory worlds
(>= 1800000) remain untouched prior to PIN.
"""
from __future__ import annotations

import os
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["VECLIB_MAXIMUM_THREADS"] = "1"

import ast
from pathlib import Path
import sys
import unittest
import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[3]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from experiments.geometry_of_number.convex_capture_wave_sieve.physics import (
    ConvexCaptureWaveCrystalParams,
    LogDirichletCavityParams,
    airy_zero_dc,
    airy_zero_dc_deriv,
    audit_convex_capture_wave_crystal_ode,
    compute_channel_weights,
    cosine_cool,
    emit_crystal_overtone_wavetrain,
    eta_u_for_span,
    eval_convex_capture_free_capital,
    g_sw_for_span,
    lam_cap_for_span,
    lock_carrier_wave,
    lock_pulse_coherent_resonator_carrier,
    mu_gate,
    r_batch_for_span,
    reanneal_bell,
    shifted_clr_slope,
    verify_first_laws,
    warp_capture_gate,
)
from experiments.geometry_of_number.convex_capture_wave_sieve.run import BUNDLE_FILES, compute_bundle_digests
from experiments.geometry_of_number.convex_capture_wave_sieve.score import _ignite_stats, apply_holm, paired_test
from experiments.geometry_of_number.convex_capture_wave_sieve.worlds import (
    ALL_PRODUCTION_SEEDS,
    DEV_SEEDS,
    W68_SEED_OFFSET,
    W84_SEED_OFFSET,
    assert_disjoint_splits,
    make_e2e_medium_shift_world,
    make_e2e_unordered_cloud_world,
    make_manybody_anonymous_world,
)


def _check(cond: bool, msg: str = "Check failed") -> None:
    if not cond:
        raise AssertionError(msg)


class TestConvexCaptureWaveSieve(unittest.TestCase):
    def test_splits_and_bundle_files_exist(self) -> None:
        assert_disjoint_splits()
        _check(min(ALL_PRODUCTION_SEEDS) >= 1800000, "Confirmatory seeds must be >= 1800000")
        _check(max(DEV_SEEDS) + W84_SEED_OFFSET < 1300000, "DEV_SEEDS (+ W84 offset) must remain < 1300000")
        _check(len(set(ALL_PRODUCTION_SEEDS)) == len(ALL_PRODUCTION_SEEDS), "All production & W68/W84 seeds must be unique")
        per_file, digest = compute_bundle_digests()
        _check(len(per_file) == len(BUNDLE_FILES) == 12, f"Expected 12 bundle files, got {len(per_file)}")
        _check(len(digest) == 64, "Invalid SHA-256 bundle digest")

    def test_zero_oracle_training_pulses_and_zero_label_leakage(self) -> None:
        wc = make_e2e_unordered_cloud_world(DEV_SEEDS[0], d_max=83, n_defects=338)
        sw = make_e2e_medium_shift_world(DEV_SEEDS[0], d_max=53)
        _check(len(wc.tubes) == 420, f"Expected 420 tubes at D_max=83, got {len(wc.tubes)}")
        _check(len(sw.tubes) == 364, f"Expected 364 tubes at D_max=53 shift, got {len(sw.tubes)}")
        _check(not hasattr(wc, "train_pulses"), "E2EUnorderedCloudWorld must have zero oracle train_pulses")
        _check(not hasattr(sw, "ep1_pulses") and not hasattr(sw, "ep2_pulses"), "E2EMediumShiftWorld must have zero oracle pulses")
        _check(not np.all(np.diff(wc.tubes) >= 0.0), "Unordered cloud tubes must not be sorted")
        _check(not np.all(np.diff(sw.tubes) >= 0.0), "Unordered shift tubes must not be sorted")

        phys_src = (REPO_ROOT / "experiments/geometry_of_number/convex_capture_wave_sieve/physics.py").read_text()
        tree = ast.parse(phys_src)
        forbidden = {"is_lie", "held_edges", "band_71_83_comp_ints", "band_89_rough_ints", "ep2_int_label"}
        for node in ast.walk(tree):
            if isinstance(node, ast.Attribute) and node.attr in forbidden:
                raise AssertionError(f"Forbidden label attribute {node.attr} referenced in physics.py")

    def test_first_laws_reanneal_bell_and_airy_phase_lock(self) -> None:
        fl = verify_first_laws(DEV_SEEDS[0])
        _check(fl["channel_cap_eq_err"] <= 1e-13 and fl["channel_dom_ok"] == 1.0, "Channel balance first law failed")
        _check(fl["lorentz_deriv_err"] <= 1e-10 and fl["lorentz_fluid_vs_glass_ok"] == 1.0, "Lorentz fluid-vs-glass law failed")
        _check(
            fl["reanneal_pot_deriv_err"] <= 1e-10
            and fl["reanneal_curv_deriv_err"] <= 1e-9
            and fl["reanneal_convex_vs_spinodal_ok"] == 1.0
            and fl["reanneal_cold_trap_vs_warm_renuc_ok"] == 1.0
            and fl["reanneal_bell_boundary_ok"] == 1.0,
            "Defect-healing convex re-annealing & re-nucleation first law failed",
        )
        _check(
            fl["courant_inv_err"] <= 1e-13
            and fl["rouse_phase_inv_err"] <= 1e-13
            and fl["courant_legacy_blowup_ok"] == 1.0,
            "Courant/Rouse scaling first law failed",
        )
        _check(fl["lever_inv_err"] <= 1e-14 and fl["lever_sub_half_and_growth_ok"] == 1.0, "Lever-arm scaling first law failed")
        _check(fl["airy_half_angle_err"] <= 1e-14 and fl["pull_in_isolation_ok"] == 1.0 and fl["airy_lock_err"] <= 1e-14, "Airy/pull-in law failed")
        _check(
            fl["airy_zero_dc_deriv_err"] <= 1e-7
            and fl["airy_zero_dc_int_eq_err"] <= 1e-9
            and fl["airy_restoring_and_defect_extinct_ok"] == 1.0
            and fl["sum_freq_noncancel_err"] <= 1e-13
            and fl["sum_freq_quad_polish_ok"] == 1.0,
            "Airy zero-DC phase-lock & sum-frequency wobble law failed",
        )
        _check(fl["warp_gate_err"] <= 1e-14 and fl["warp_mult23_energy_max"] <= 5e-3, "Warp gate law failed")
        _check(fl["cw_dark_ok"] == 1.0 and fl["cw_ignite_drift"] > 0.0, "CliffordCLR darkness/ignition check failed")
        _check(fl["fk_slip_mismatches"] == 0.0, "FK +1 slip check failed")
        _check(fl["horizon_mismatches"] == 0.0 and fl["witness_3599_5041_5183_7921_ok"] == 1.0, "3-rung horizon witness check failed")

        p = ConvexCaptureWaveCrystalParams()
        _check(p.k_start1_frac < p.w_start1_frac < p.w_end1_frac < 1.0, "Pre-freeze fractions must satisfy k < w_start < w_end < 1")
        t_w_start = p.w_start1_frac * p.t_cool1
        t_w_span = (p.w_end1_frac - p.w_start1_frac) * p.t_cool1
        for tp in (p.t_cool1, p.t_cool1 + 5.0, 75.0):
            rw_s, drw_s = cosine_cool(tp - t_w_start, t_w_span)
            _check(rw_s == 0.0 and drw_s == 0.0, "Channel weight ramp must have zero velocity at and after t_cool1")
        for tp in (p.t_bell_base, p.t_bell_base + 5.0, p.t_bell_base + p.t_settle_base):
            wh, dwh = reanneal_bell(tp, p.t_bell_base)
            _check(wh == 0.0 and dwh == 0.0, "Cycle-2 re-annealing bell must be identically zero on [t_bell, t_bell + t_settle]")
        _check(r_batch_for_span(56, p) == 24 and r_batch_for_span(68, p) == 48 and r_batch_for_span(84, p) == 36, "Matched r_batch mismatch")
        _check(abs(eta_u_for_span(84, p.eta_u_base, True) / eta_u_for_span(56, p.eta_u_base, True) - ((56.0 / 84.0) ** 2)) <= 1e-15, "Courant eta_u ratio mismatch")

        # Finite-difference check on airy_zero_dc_deriv
        th_pts = np.array([-2.3, -0.41, 0.19, 1.87, 4.12], dtype=np.float64)
        eps = 1e-7
        fd_airy = (airy_zero_dc(th_pts + eps, 0.965) - airy_zero_dc(th_pts - eps, 0.965)) / (2.0 * eps)
        an_airy = airy_zero_dc_deriv(th_pts, 0.965)
        _check(float(np.max(np.abs(fd_airy - an_airy) / (1.0 + np.abs(an_airy)))) <= 1e-8, "airy_zero_dc_deriv FD mismatch")

        lam = np.array([-0.0006, 0.0003, 0.0009, -0.0002, 0.6931, 1.0986], dtype=np.float64)
        lc84 = lam_cap_for_span(84)
        _, _, dg = warp_capture_gate(lam, lam_gate=0.05, lam_cap=lc84)
        eps_g = 1e-8
        for j in range(len(lam)):
            lp, lm = lam.copy(), lam.copy()
            lp[j] += eps_g
            lm[j] -= eps_g
            fd = (warp_capture_gate(lp, 0.05, lc84)[0] - warp_capture_gate(lm, 0.05, lc84)[0]) / (2.0 * eps_g)
            _check(abs(float(dg[j]) - fd) <= 1e-4 * (1.0 + abs(fd)), f"dG_cap/dlam[{j}] mismatch at W=84: {dg[j]} vs {fd}")

    def test_full_8sector_free_capital_gradients_w18_and_w84(self) -> None:
        """Central finite-difference verification of all 8 sectors of F_wc at both W <= 56 and W = 84."""
        params = ConvexCaptureWaveCrystalParams()
        for span_w, seed_idx in ((18, 2), (84, 5)):
            w = make_manybody_anonymous_world(DEV_SEEDS[seed_idx], W=span_w)
            W, M_op, edges = w.W, w.M_op, w.obs_edges
            E = len(edges)
            rng = np.random.default_rng(DEV_SEEDS[seed_idx + 1])

            xs = rng.normal(0.0, 0.5, size=W)
            ys = rng.normal(0.0, 0.2, size=W)
            ls = np.array([-0.0003, 0.0002, -0.0002, 0.0004, 0.69, 1.10], dtype=np.float64)
            bs = rng.normal(0.0, 0.1, size=M_op)
            Ks = rng.uniform(0.2, 1.4, size=E)
            kws = 42.5
            uws = -0.42
            Kws = rng.uniform(0.1, 1.2, size=W)
            sig, tau, beta_a, s0_sq = 0.05, 0.04, 80.0, 0.02

            _, w_edge = compute_channel_weights(edges, M_op, params.cap_power)
            lc_w = lam_cap_for_span(W, params.lam_cap_0, params.lever_exp)
            g_sw_w = g_sw_for_span(W, params.g_sw, params.gsw_exp)

            src, dst, op = edges[:, 0], edges[:, 1], edges[:, 2]
            M_dst = np.zeros((E, W), dtype=np.float64); M_dst[np.arange(E), dst] = 1.0
            M_src = np.zeros((E, W), dtype=np.float64); M_src[np.arange(E), src] = 1.0
            M_op_m = np.zeros((E, M_op), dtype=np.float64); M_op_m[np.arange(E), op] = 1.0

            s2 = sig * sig
            ep, em = np.exp(0.5 * ls)[op], np.exp(-0.5 * ls)[op]
            dx, dy = em * xs[dst] - ep * xs[src] - bs[op], em * ys[dst] - ep * ys[src]
            den = s2 + dx * dx + dy * dy
            ce = (s2 - (dx * dx + dy * dy)) / den
            fac = -(4.0 * s2) / (den * den)
            wk = w_edge * Ks
            kfx, kfy = wk * fac * dx, wk * fac * dy
            gx = (kfx * em) @ M_dst - (kfx * ep) @ M_src - params.g1 * float(np.sum(xs)) - (params.gv / float(W)) * (float(np.mean(xs * xs)) - 1.0) * xs
            gy = (kfy * em) @ M_dst - (kfy * ep) @ M_src - params.gy * ys
            dfx, dfy = xs[:, None] - xs[None, :], ys[:, None] - ys[None, :]
            lg = -beta_a * (dfx * dfx + dfy * dfy); lg -= np.max(lg, axis=1, keepdims=True)
            P = np.exp(lg); P /= np.sum(P, axis=1, keepdims=True); Ps = P + P.T
            gx += 2.0 * (tau * beta_a) * np.sum(Ps * dfx, axis=1)
            gy += 2.0 * (tau * beta_a) * np.sum(Ps * dfy, axis=1)
            gl = (-0.5 * (kfx * (em * xs[dst] + ep * xs[src]) + kfy * (em * ys[dst] + ep * ys[src]))) @ M_op_m
            gb = (-kfx) @ M_op_m

            ph_w = kws * (xs - uws); sin_pw = np.sin(ph_w); cos_pw = np.cos(ph_w)
            mu_v, dmu_v = mu_gate(ls, lam_gate=params.lam_gate)
            em_l, ep_l = np.exp(-0.5 * ls), np.exp(0.5 * ls)
            d_coeff = em_l - ep_l; dd_coeff = -0.5 * (em_l + ep_l); delta0 = d_coeff * uws - bs
            w_loc = s0_sq / (s0_sq + bs * bs); dw_loc = -(2.0 * s0_sq * bs) / ((s0_sq + bs * bs) ** 2)
            cos_kb, sin_kb = np.cos(kws * bs), np.sin(kws * bs)
            G_cap, _, dG_dl = warp_capture_gate(ls, params.lam_gate, lc_w)
            one_plus_m = 0.5 * (3.0 + cos_pw)
            cw_vec = G_cap * one_plus_m - 1.0
            sw_sum = float(np.sum(Kws * one_plus_m))

            gx += -0.5 * g_sw_w * G_cap * Kws * kws * sin_pw
            gl += (
                g_sw_w * sw_sum * dG_dl
                - dmu_v * (params.g_flat + params.g_step * w_loc * cos_kb)
                - 0.5 * params.g_orig * dmu_v * (delta0 * delta0)
                - params.g_orig * mu_v * delta0 * (dd_coeff * uws)
            )
            gb += params.g_step * (1.0 - mu_v) * (dw_loc * cos_kb - w_loc * kws * sin_kb) + params.g_orig * mu_v * delta0
            g_kw = -0.5 * g_sw_w * G_cap * float(np.sum(Kws * (xs - uws) * sin_pw)) - params.g_step * float(np.sum((1.0 - mu_v) * w_loc * bs * sin_kb))
            g_uw = 0.5 * g_sw_w * G_cap * float(np.sum(Kws * kws * sin_pw)) - params.g_orig * float(np.sum(mu_v * delta0 * d_coeff))
            g_Ke = w_edge * (ce - shifted_clr_slope(Ks, params.r_e, params.k_obs))
            g_Kw = g_sw_w * (cw_vec - shifted_clr_slope(Kws, params.r_w, params.k_obs))

            eps = 1e-7
            def _eval(x_=xs, y_=ys, l_=ls, b_=bs, K_=Ks, kw_=kws, uw_=uws, Kw_=Kws) -> float:
                return eval_convex_capture_free_capital(
                    x_, y_, l_, b_, K_, kw_, uw_, Kw_, edges, M_op, sig, tau, beta_a, s0_sq, params
                )

            for idx in (0, 5, 12):
                xp, xm = xs.copy(), xs.copy(); xp[idx] += eps; xm[idx] -= eps
                _check(abs((_eval(x_=xp) - _eval(x_=xm)) / (2 * eps) - float(gx[idx])) <= 1e-5, f"dF/dx mismatch W={W}")
                yp, ym = ys.copy(), ys.copy(); yp[idx] += eps; ym[idx] -= eps
                _check(abs((_eval(y_=yp) - _eval(y_=ym)) / (2 * eps) - float(gy[idx])) <= 1e-5, f"dF/dy mismatch W={W}")
                kwp, kwm = Kws.copy(), Kws.copy(); kwp[idx] += eps; kwm[idx] -= eps
                _check(abs((_eval(Kw_=kwp) - _eval(Kw_=kwm)) / (2 * eps) - float(g_Kw[idx])) <= 1e-5, f"dF/dKw mismatch W={W}")

            for j in range(M_op):
                lp, lm = ls.copy(), ls.copy(); lp[j] += 1e-8; lm[j] -= 1e-8
                fd_l = (_eval(l_=lp) - _eval(l_=lm)) / 2e-8
                _check(abs(fd_l - float(gl[j])) <= 1e-4 * (1.0 + abs(fd_l)), f"dF/dlam[{j}] mismatch W={W}: {fd_l} vs {gl[j]}")
                bp, bm = bs.copy(), bs.copy(); bp[j] += eps; bm[j] -= eps
                _check(abs((_eval(b_=bp) - _eval(b_=bm)) / (2 * eps) - float(gb[j])) <= 1e-5, f"dF/dbt mismatch W={W}")

            for e_idx in (0, E // 2, E - 1):
                kp, km = Ks.copy(), Ks.copy(); kp[e_idx] += eps; km[e_idx] -= eps
                _check(abs((_eval(K_=kp) - _eval(K_=km)) / (2 * eps) - float(g_Ke[e_idx])) <= 1e-5, f"dF/dKe mismatch W={W}")

            _check(abs((_eval(kw_=kws + eps) - _eval(kw_=kws - eps)) / (2 * eps) - g_kw) <= 1e-4, f"dF/dkw mismatch W={W}")
            _check(abs((_eval(uw_=uws + eps) - _eval(uw_=uws - eps)) / (2 * eps) - g_uw) <= 1e-5, f"dF/duw mismatch W={W}")

    def test_airy_carrier_polishing_sub_1e5_on_d83_and_tilted_shift(self) -> None:
        cav_p = LogDirichletCavityParams()
        wc83 = make_e2e_unordered_cloud_world(DEV_SEEDS[0], d_max=83, n_defects=338)
        om_raw, _ = lock_carrier_wave(wc83.tubes, mode="clr", params=cav_p, airy_polish=False)
        om_pol, _ = lock_carrier_wave(wc83.tubes, mode="clr", params=cav_p, airy_polish=True)
        err_raw = abs(om_raw - wc83.omega_true) / wc83.omega_true
        err_pol = abs(om_pol - wc83.omega_true) / wc83.omega_true
        _check(err_pol <= 5e-6 and err_pol < 0.25 * err_raw, f"Airy polish failed on D=83: raw={err_raw}, pol={err_pol}")

        sw = make_e2e_medium_shift_world(DEV_SEEDS[0], d_max=53)
        r_tilted = 1.006 * np.arange(1, 69, dtype=np.float64)
        p_ep1 = emit_crystal_overtone_wavetrain(r_tilted, sw.lam1, sw.lam_rival1, DEV_SEEDS[1], r_horizon=4200.0)
        p_ep2 = emit_crystal_overtone_wavetrain(r_tilted, sw.lam2, sw.lam_rival2, DEV_SEEDS[2], r_horizon=4200.0)
        om1, _ = lock_pulse_coherent_resonator_carrier(p_ep1, sw.tubes, mode="clr", params=cav_p, airy_polish=True)
        om2, _ = lock_pulse_coherent_resonator_carrier(p_ep2, sw.tubes, mode="clr", params=cav_p, airy_polish=True)
        err1 = abs(om1 - sw.omega1_true) / sw.omega1_true
        err2 = abs(om2 - sw.omega2_true) / sw.omega2_true
        _check(max(err1, err2) <= 1e-5, f"Airy-polished resonator pull-in error too large on D_max=53 under +0.6% tilt: {err1}, {err2}")

    def test_holm_paired_sign_and_ignite_sentinel_handling(self) -> None:
        a = np.ones(16, dtype=np.float64)
        b = np.zeros(16, dtype=np.float64)
        res = paired_test(a, b, "unit_tag_16", True, "mean")
        _check(res["wins"] == 16 and res["losses"] == 0, "Expected 16-0 sign test")
        _check(abs(res["p_sign"] - (0.5 ** 16)) <= 1e-20, "Exact binomial p_sign mismatch")
        fam = apply_holm([
            {"p_raw": 0.002},
            {"p_raw": 0.015},
            {"p_raw": 0.012},
        ])
        _check(abs(fam[0]["p_holm"] - 0.006) <= 1e-12, "Holm rank-1 mismatch")
        _check(fam[1]["p_holm"] >= fam[2]["p_holm"], "Holm monotonicity violated")
        ig_frac, ig_mean = _ignite_stats(np.array([-1.0, 4.0, 6.0, -1.0], dtype=np.float64))
        _check(abs(ig_frac - 0.5) <= 1e-12 and abs(ig_mean - 5.0) <= 1e-12, "Sentinel handling in _ignite_stats failed")

    def test_post_ignition_production_dt_energy_balance_w84(self) -> None:
        w84 = make_manybody_anonymous_world(DEV_SEEDS[3] + W84_SEED_OFFSET, W=84)
        fast_p = ConvexCaptureWaveCrystalParams(
            steps_stage1=800, t_cool1=2.0, t_k_span1=0.6, t_bell_base=1.5, t_settle_base=0.5, t_cool2=0.8
        )
        res = audit_convex_capture_wave_crystal_ode(w84.W, w84.M_op, w84.obs_edges, DEV_SEEDS[3], fast_p)
        _check(res["work_auto"] == 0.0, f"Expected work_auto == 0.0, got {res['work_auto']}")
        _check(res["balance_err_prod_dt"] <= 5e-3, f"Production-dt balance_err too large on W=84: {res['balance_err_prod_dt']}")
        _check(res["balance_err"] <= 1e-4, f"Quarter-dt balance_err too large on W=84: {res['balance_err']}")
        _check(res["min_dF_auto"] >= -1e-6, f"MonotoneOn violated on W=84: {res['min_dF_auto']}")


if __name__ == "__main__":
    unittest.main()
