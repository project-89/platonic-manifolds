"""10-Second DEV Check v17: Matched Kw_init = 0.02 always_on_washboard_clr (G_cap === 1) vs warp_gated_wave_clr."""
from __future__ import annotations

import os
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["VECLIB_MAXIMUM_THREADS"] = "1"

from concurrent.futures import ProcessPoolExecutor
import math
import pickle
import sys
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from experiments.geometry_of_number.warp_gated_wave_sieve_dev.scout_rj8_v7 import CACHE_PATH
from experiments.geometry_of_number.warp_gated_wave_sieve_dev.scout_rj8_v3 import warp_gate_lam_only
from experiments.geometry_of_number.wave_crystal_log_sieve.physics import (
    ClosedLoopWaveCrystalParams,
    bessel_r0,
    cosine_cool,
    eval_log_dirichlet_chi2_sieve,
    mu_gate,
)


def run_matched_ablation(s1_item, use_warp_gate: bool):
    sd, w, xb0, yb0, lb0, bb0, Kb0 = s1_item
    W, M_op, edges = w.W, w.M_op, w.obs_edges
    xb, yb, lb, bb, Kb = xb0.copy(), yb0.copy(), lb0.copy(), bb0.copy(), Kb0.copy()
    params = ClosedLoopWaveCrystalParams()
    E = len(edges)
    src, dst, op = edges[:, 0], edges[:, 1], edges[:, 2]
    M_dst = np.zeros((E, W), dtype=np.float64); M_dst[np.arange(E), dst] = 1.0
    M_src = np.zeros((E, W), dtype=np.float64); M_src[np.arange(E), src] = 1.0
    M_op_m = np.zeros((E, M_op), dtype=np.float64); M_op_m[np.arange(E), op] = 1.0
    N_op = np.maximum(np.sum(M_op_m, axis=0), 1.0)
    deg_scale = (np.mean(N_op) / N_op) ** params.deg_power
    sr = math.sqrt(899.0 / (float(W * W) - 1.0))
    sig_c, sig_f = params.sigma_cold_factor * sr, params.sigma_fine_factor * sr
    beta_a, eta_u = params.beta_base / (sr * sr), params.eta_u_base * (30.0 / float(W))

    k_mean_op = (Kb @ M_op_m) / N_op
    act_add = (np.abs(lb) < 0.25) & (k_mean_op > 0.25)
    if np.any(act_add) and float(np.median(bb[act_add])) < 0.0:
        xb, bb = -xb, -bb
    pos_add = np.abs(bb[act_add]); pos_add = pos_add[pos_add > 0.25 * (1.5 / float(W))]
    s_unit = float(np.min(pos_add))
    kw = (2.0 * math.pi) / s_unit
    s0_sq = (1.25 * s_unit) ** 2
    act_mult = (lb >= 0.35) & (k_mean_op > 0.20)
    uw = float(np.median(bb[act_mult] / (-2.0 * np.sinh(0.5 * lb[act_mult]))))
    Kw = np.full(W, 0.02, dtype=np.float64)

    for st in range(7500):
        for stage in range(2):
            tp = (st + 0.5 * stage) * 0.004
            wf, _ = cosine_cool(tp, 8.0)
            sig = sig_f + (sig_c - sig_f) * wf
            tau_t = params.tau_fine + (params.tau_coarse - params.tau_fine) * wf
            gd_t = tau_t * beta_a
            sc2 = (sig / sig_c) ** 2
            eu_t, elb_vec = eta_u * sc2, (params.eta_lb_fine * sc2) * deg_scale
            xs, ys, ls, bs, Ks, kws, uws, Kws = (xb, yb, lb, bb, Kb, kw, uw, Kw) if stage == 0 else (xm, ym, lm, bm, Km, kwm, uwm, Kwm)
            s2 = sig * sig
            ep, em = np.exp(0.5 * ls)[op], np.exp(-0.5 * ls)[op]
            dx, dy = em * xs[dst] - ep * xs[src] - bs[op], em * ys[dst] - ep * ys[src]
            den = s2 + dx * dx + dy * dy; ce = (s2 - (dx * dx + dy * dy)) / den; fac = -(4.0 * s2) / (den * den)
            kfx, kfy = Ks * fac * dx, Ks * fac * dy
            gx = (kfx * em) @ M_dst - (kfx * ep) @ M_src - params.g1 * float(np.sum(xs)) - (params.gv / float(W)) * (float(np.mean(xs * xs)) - 1.0) * xs
            gy = (kfy * em) @ M_dst - (kfy * ep) @ M_src - params.gy * ys
            dfx, dfy = xs[:, None] - xs[None, :], ys[:, None] - ys[None, :]
            lg = -beta_a * (dfx * dfx + dfy * dfy); lg -= np.max(lg, axis=1, keepdims=True)
            P = np.exp(lg); P /= np.sum(P, axis=1, keepdims=True); Ps = P + P.T
            gx += 2.0 * gd_t * np.sum(Ps * dfx, axis=1); gy += 2.0 * gd_t * np.sum(Ps * dfy, axis=1)
            gl = (-0.5 * (kfx * (em * xs[dst] + ep * xs[src]) + kfy * (em * ys[dst] + ep * ys[src]))) @ M_op_m
            gb = (-kfx) @ M_op_m
            ph_w = kws * (xs - uws); sin_pw = np.sin(ph_w); cos_pw = np.cos(ph_w)
            mu_v, dmu_v = mu_gate(ls, lam_gate=params.lam_gate)
            em_l, ep_l = np.exp(-0.5 * ls), np.exp(0.5 * ls); d_coeff = em_l - ep_l; dd_coeff = -0.5 * (em_l + ep_l); delta0 = d_coeff * uws - bs
            w_loc = s0_sq / (s0_sq + bs * bs); dw_loc = -(2.0 * s0_sq * bs) / ((s0_sq + bs * bs) ** 2)
            cos_kb, sin_kb = np.cos(kws * bs), np.sin(kws * bs)
            if use_warp_gate:
                G_cap, _, dG_dl = warp_gate_lam_only(ls, params.lam_gate, 0.0005)
            else:
                G_cap, dG_dl = 1.0, np.zeros_like(ls)
            one_plus_m = 0.5 * (3.0 + cos_pw); cw_vec = G_cap * one_plus_m - 1.0
            sw_sum = float(np.sum(Kws * one_plus_m)); kw_mean = float(np.mean(Kws))
            euw_t = params.eta_uw_init / (1.0 + 280.0 * (kw_mean * kw_mean))
            gx += -0.5 * 0.020 * G_cap * Kws * kws * sin_pw
            gl += 0.020 * sw_sum * dG_dl - dmu_v * (28.0 + 1.8 * w_loc * cos_kb) - 0.5 * 10.0 * dmu_v * (delta0 * delta0) - 10.0 * mu_v * delta0 * (dd_coeff * uws)
            gb += 1.8 * (1.0 - mu_v) * (dw_loc * cos_kb - w_loc * kws * sin_kb) + 10.0 * mu_v * delta0
            g_kw = -0.5 * 0.020 * G_cap * float(np.sum(Kws * (xs - uws) * sin_pw)) - 1.8 * float(np.sum((1.0 - mu_v) * w_loc * bs * sin_kb))
            g_uw = 0.5 * 0.020 * G_cap * float(np.sum(Kws * kws * sin_pw)) - 10.0 * float(np.sum(mu_v * delta0 * d_coeff))
            dk = params.eta_k * (bessel_r0(Ks + params.k_obs) * ce - 2.0 * Ks / params.r_e)
            dkw = params.eta_k * (bessel_r0(Kws + params.k_obs) * cw_vec - 2.0 * Kws / params.r_w)
            if stage == 0:
                xm, ym = xb + 0.5 * 0.004 * eu_t * gx, yb + 0.5 * 0.004 * eu_t * gy
                lm, bm = lb + 0.5 * 0.004 * elb_vec * gl, bb + 0.5 * 0.004 * elb_vec * gb
                Km = np.maximum(Kb + 0.5 * 0.004 * dk, 1e-30)
                kwm = max(kws + 0.5 * 0.004 * params.eta_kw * g_kw, 0.5)
                uwm = uws + 0.5 * 0.004 * euw_t * g_uw
                Kwm = np.maximum(Kw + 0.5 * 0.004 * dkw, 1e-30)
            else:
                xb, yb = xb + 0.004 * eu_t * gx, yb + 0.004 * eu_t * gy
                lb, bb = lb + 0.004 * elb_vec * gl, bb + 0.004 * elb_vec * gb
                Kb = np.maximum(Kb + 0.004 * dk, 1e-30)
                kw = max(kw + 0.004 * params.eta_kw * g_kw, 0.5)
                uw = uw + 0.004 * euw_t * g_uw
                Kw = np.maximum(Kw + 0.004 * dkw, 1e-30)

    r_wave = (kw * (xb - uw)) / (2.0 * math.pi)
    sv = eval_log_dirichlet_chi2_sieve(r_wave, w.perm, w.true_int, n_start=25)
    return sv["log_prime_auroc"], sv["log_factor_acc"], sv["med_dr"]


def _pair(it):
    wg = run_matched_ablation(it, True)
    ao = run_matched_ablation(it, False)
    return wg[0], wg[1], wg[2], ao[0], ao[1], ao[2]


def main():
    with CACHE_PATH.open("rb") as f:
        s1 = pickle.load(f)
    with ProcessPoolExecutor(max_workers=8) as ex:
        rows = list(ex.map(_pair, s1))
    wa, wf, wd, aa, af, ad = zip(*rows)
    wins_auc = sum(a > b + 1e-14 for a, b in zip(wa, aa))
    wins_dr = sum(a < b - 1e-14 for a, b in zip(wd, ad))
    print(f"Matched Kw_init=0.02 (n=24): WarpGated auc={np.mean(wa):.4f}, dr={np.median(wd):.6f} vs Ungated G_cap=1 auc={np.mean(aa):.4f} (1.0={sum(x==1.0 for x in aa)}/24), dr={np.median(ad):.6f} | auc_wins={wins_auc}, dr_wins={wins_dr}")


if __name__ == "__main__":
    main()
