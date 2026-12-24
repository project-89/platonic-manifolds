"""Unit tests for Experiment R-J8 (warp_gated_wave_sieve).

Compatible with both `python3 -B` and `python3 -B -O` (uses explicit _check() raises instead of assert)
and strictly restricts all test executions to DEV_SEEDS (< 1500000) so sealed confirmatory worlds
remain untouched prior to PIN.
"""
from __future__ import annotations

import os
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["VECLIB_MAXIMUM_THREADS"] = "1"

import ast
import math
from pathlib import Path
import sys
import unittest
import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[3]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from experiments.geometry_of_number.warp_gated_wave_sieve.physics import (
    WarpGatedWaveCrystalParams,
    bessel_r0,
    eval_warp_gated_free_capital,
    mu_gate,
    shifted_clr_cost,
    shifted_clr_slope,
    verify_first_laws,
    warp_capture_gate,
)
from experiments.geometry_of_number.warp_gated_wave_sieve.run import BUNDLE_FILES, compute_bundle_digests
from experiments.geometry_of_number.warp_gated_wave_sieve.score import apply_holm, paired_test
from experiments.geometry_of_number.warp_gated_wave_sieve.worlds import (
    ALL_PRODUCTION_SEEDS,
    DEV_SEEDS,
    assert_disjoint_splits,
    make_e2e_medium_shift_world,
    make_e2e_unordered_cloud_world,
    make_manybody_anonymous_world,
)


def _check(cond: bool, msg: str = "Check failed") -> None:
    if not cond:
        raise AssertionError(msg)


class TestWarpGatedWaveSieve(unittest.TestCase):
    def test_splits_and_bundle_files_exist(self) -> None:
        assert_disjoint_splits()
        _check(min(ALL_PRODUCTION_SEEDS) >= 1500000, "Confirmatory seeds must be >= 1500000")
        _check(max(DEV_SEEDS) < 1300000, "DEV_SEEDS must remain < 1300000")
        per_file, digest = compute_bundle_digests()
        _check(len(per_file) == len(BUNDLE_FILES) == 12, f"Expected 12 bundle files, got {len(per_file)}")
        _check(len(digest) == 64, "Invalid SHA-256 bundle digest")

    def test_zero_oracle_training_pulses_and_zero_label_leakage(self) -> None:
        wc = make_e2e_unordered_cloud_world(DEV_SEEDS[0], d_max=53)
        sw = make_e2e_medium_shift_world(DEV_SEEDS[0], d_max=45)
        _check(not hasattr(wc, "train_pulses"), "E2EUnorderedCloudWorld must have zero oracle train_pulses")
        _check(not hasattr(sw, "ep1_pulses") and not hasattr(sw, "ep2_pulses"), "E2EMediumShiftWorld must have zero oracle pulses")
        _check(not np.all(np.diff(wc.tubes) >= 0.0), "Unordered cloud tubes must not be sorted")
        _check(not np.all(np.diff(sw.tubes) >= 0.0), "Unordered shift tubes must not be sorted")

        # AST audit: solver functions in physics.py must never reference evaluation-only label fields
        phys_src = (REPO_ROOT / "experiments/geometry_of_number/warp_gated_wave_sieve/physics.py").read_text()
        tree = ast.parse(phys_src)
        forbidden = {"is_lie", "held_edges", "band_59_67_comp_ints", "band_71_rough_ints", "ep2_int_label"}
        for node in ast.walk(tree):
            if isinstance(node, ast.Attribute) and node.attr in forbidden:
                raise AssertionError(f"Forbidden label attribute {node.attr} referenced in physics.py")

    def test_first_laws_and_warp_gate_derivative(self) -> None:
        fl = verify_first_laws(DEV_SEEDS[0])
        _check(fl["warp_gate_err"] <= 1e-14, f"warp_gate_err too large: {fl['warp_gate_err']}")
        _check(fl["cw_dark_ok"] == 1.0 and fl["cw_ignite_drift"] > 0.0, "CliffordCLR darkness/ignition check failed")
        _check(fl["fk_slip_mismatches"] == 0.0, "FK +1 slip check failed")
        _check(fl["horizon_mismatches"] == 0.0 and fl["witness_3599_5041_ok"] == 1.0, "Horizon witness check failed")

        rng = np.random.default_rng(DEV_SEEDS[1])
        lam = np.array([-0.0008, 0.0004, 0.0012, -0.0003, 0.6931, 1.0986], dtype=np.float64)
        _, _, dg = warp_capture_gate(lam, lam_gate=0.05, lam_cap=0.0005)
        eps = 1e-8
        for j in range(len(lam)):
            lp, lm = lam.copy(), lam.copy()
            lp[j] += eps
            lm[j] -= eps
            fd = (warp_capture_gate(lp, 0.05, 0.0005)[0] - warp_capture_gate(lm, 0.05, 0.0005)[0]) / (2.0 * eps)
            _check(abs(float(dg[j]) - fd) <= 1e-4 * (1.0 + abs(fd)), f"dG_cap/dlam[{j}] mismatch: {dg[j]} vs {fd}")

    def test_full_8sector_warp_gated_free_capital_gradients(self) -> None:
        """Central finite-difference verification of all 8 sectors of F_wc in eval_warp_gated_free_capital."""
        w = make_manybody_anonymous_world(DEV_SEEDS[2], W=18)
        W, M_op, edges = w.W, w.M_op, w.obs_edges
        E = len(edges)
        params = WarpGatedWaveCrystalParams()
        rng = np.random.default_rng(DEV_SEEDS[3])

        xs = rng.normal(0.0, 0.5, size=W)
        ys = rng.normal(0.0, 0.2, size=W)
        ls = np.array([-0.0007, 0.0005, -0.0004, 0.0009, 0.69, 1.10], dtype=np.float64)
        bs = rng.normal(0.0, 0.1, size=M_op)
        Ks = rng.uniform(0.2, 1.4, size=E)
        kws = 38.5
        uws = -0.42
        Kws = rng.uniform(0.1, 1.2, size=W)
        sig, tau, beta_a, s0_sq = 0.06, 0.04, 80.0, 0.02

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
        kfx, kfy = Ks * fac * dx, Ks * fac * dy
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
        G_cap, _, dG_dl = warp_capture_gate(ls, params.lam_gate, params.lam_cap)
        one_plus_m = 0.5 * (3.0 + cos_pw)
        cw_vec = G_cap * one_plus_m - 1.0
        sw_sum = float(np.sum(Kws * one_plus_m))

        gx += -0.5 * params.g_sw * G_cap * Kws * kws * sin_pw
        gl += (
            params.g_sw * sw_sum * dG_dl
            - dmu_v * (params.g_flat + params.g_step * w_loc * cos_kb)
            - 0.5 * params.g_orig * dmu_v * (delta0 * delta0)
            - params.g_orig * mu_v * delta0 * (dd_coeff * uws)
        )
        gb += params.g_step * (1.0 - mu_v) * (dw_loc * cos_kb - w_loc * kws * sin_kb) + params.g_orig * mu_v * delta0
        g_kw = -0.5 * params.g_sw * G_cap * float(np.sum(Kws * (xs - uws) * sin_pw)) - params.g_step * float(np.sum((1.0 - mu_v) * w_loc * bs * sin_kb))
        g_uw = 0.5 * params.g_sw * G_cap * float(np.sum(Kws * kws * sin_pw)) - params.g_orig * float(np.sum(mu_v * delta0 * d_coeff))
        g_Ke = ce - shifted_clr_slope(Ks, params.r_e, params.k_obs)
        g_Kw = params.g_sw * (cw_vec - shifted_clr_slope(Kws, params.r_w, params.k_obs))

        eps = 1e-7
        def _eval(x_=xs, y_=ys, l_=ls, b_=bs, K_=Ks, kw_=kws, uw_=uws, Kw_=Kws) -> float:
            return eval_warp_gated_free_capital(x_, y_, l_, b_, K_, kw_, uw_, Kw_, edges, sig, tau, beta_a, s0_sq, params)

        for idx in (0, 5, 12):
            xp, xm = xs.copy(), xs.copy(); xp[idx] += eps; xm[idx] -= eps
            _check(abs((_eval(x_=xp) - _eval(x_=xm)) / (2 * eps) - float(gx[idx])) <= 1e-5, "dF/dx mismatch")
            yp, ym = ys.copy(), ys.copy(); yp[idx] += eps; ym[idx] -= eps
            _check(abs((_eval(y_=yp) - _eval(y_=ym)) / (2 * eps) - float(gy[idx])) <= 1e-5, "dF/dy mismatch")
            kwp, kwm = Kws.copy(), Kws.copy(); kwp[idx] += eps; kwm[idx] -= eps
            _check(abs((_eval(Kw_=kwp) - _eval(Kw_=kwm)) / (2 * eps) - float(g_Kw[idx])) <= 1e-5, "dF/dKw mismatch")

        for j in range(M_op):
            lp, lm = ls.copy(), ls.copy(); lp[j] += 1e-8; lm[j] -= 1e-8
            fd_l = (_eval(l_=lp) - _eval(l_=lm)) / 2e-8
            _check(abs(fd_l - float(gl[j])) <= 1e-4 * (1.0 + abs(fd_l)), f"dF/dlam[{j}] mismatch: {fd_l} vs {gl[j]}")
            bp, bm = bs.copy(), bs.copy(); bp[j] += eps; bm[j] -= eps
            _check(abs((_eval(b_=bp) - _eval(b_=bm)) / (2 * eps) - float(gb[j])) <= 1e-5, "dF/dbt mismatch")

        for e_idx in (0, E // 2, E - 1):
            kp, km = Ks.copy(), Ks.copy(); kp[e_idx] += eps; km[e_idx] -= eps
            _check(abs((_eval(K_=kp) - _eval(K_=km)) / (2 * eps) - float(g_Ke[e_idx])) <= 1e-5, "dF/dKe mismatch")

        _check(abs((_eval(kw_=kws + eps) - _eval(kw_=kws - eps)) / (2 * eps) - g_kw) <= 1e-4, "dF/dkw mismatch")
        _check(abs((_eval(uw_=uws + eps) - _eval(uw_=uws - eps)) / (2 * eps) - g_uw) <= 1e-5, "dF/duw mismatch")

    def test_holm_and_paired_sign_test(self) -> None:
        a = np.ones(24, dtype=np.float64)
        b = np.zeros(24, dtype=np.float64)
        res = paired_test(a, b, "unit_tag", True, "mean")
        _check(res["wins"] == 24 and res["losses"] == 0, "Expected 24-0 sign test")
        _check(abs(res["p_sign"] - (0.5 ** 24)) <= 1e-20, "Exact binomial p_sign mismatch")
        fam = apply_holm([
            {"p_raw": 0.002},
            {"p_raw": 0.015},
            {"p_raw": 0.012},
        ])
        _check(abs(fam[0]["p_holm"] - 0.006) <= 1e-12, "Holm rank-1 mismatch")
        _check(fam[1]["p_holm"] >= fam[2]["p_holm"], "Holm monotonicity violated")


if __name__ == "__main__":
    unittest.main()
