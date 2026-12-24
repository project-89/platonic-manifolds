"""8-Second Cached Stage-2 DEV Scout v6 for Experiment R-J8 (strictly DEV seeds 1200001..1200024).

Tests g_flat_eff = 38..45 + zero-bias step_term = (cos(kw*bt) - 1) + gentle autonomous warp-gated
washboard lock so we combine v1's 23/24 (0.976 AUROC) un-warping power with v5's med_dr <= 0.002!
Also prints per-seed diagnostics on any world with dr > 0.10.
"""
from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
import math
import pickle
import sys
import time
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from experiments.geometry_of_number.wave_crystal_log_sieve.physics import (
    ClosedLoopWaveCrystalParams,
    bessel_r0,
    cosine_cool,
    eval_log_dirichlet_chi2_sieve,
    mu_gate,
)
from experiments.geometry_of_number.warp_gated_wave_sieve_dev.scout_rj8_v3 import (
    warp_gate_lam_only,
)

import os
CACHE_PATH = Path(os.environ.get("RJ8_DEV_CACHE", ".rj8_s1_dev56.pkl"))


def run_stage2_v6(
    s1_item,
    g_flat_eff: float = 40.0,
    g_orig_eff: float = 12.0,
    g_sw_eff: float = 0.008,
    lam_cap: float = 0.00035,
    t_total2: float = 30.0,
):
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
    sig_c = params.sigma_cold_factor * sr
    sig_f = params.sigma_fine_factor * sr
    beta_a = params.beta_base / (sr * sr)
    eta_u = params.eta_u_base * (30.0 / float(W))

    k_mean_op = (Kb @ M_op_m) / N_op
    act_add = (np.abs(lb) < 0.25) & (k_mean_op > 0.25)
    if not np.any(act_add):
        act_add = np.abs(lb) < 0.30
    if np.any(act_add) and float(np.median(bb[act_add])) < 0.0:
        xb, bb = -xb, -bb

    pos_add = np.abs(bb[act_add])
    pos_add = pos_add[pos_add > 0.25 * (1.5 / float(W))]
    s_unit = float(np.min(pos_add)) if len(pos_add) > 0 else (2.0 / float(W))
    kw = (2.0 * math.pi) / s_unit
    s0_sq = (1.25 * s_unit) ** 2

    act_mult = (lb >= 0.35) & (k_mean_op > 0.20)
    if np.any(act_mult):
        sh_m = -2.0 * np.sinh(0.5 * lb[act_mult])
        uw = float(np.median(bb[act_mult] / sh_m))
    else:
        uw = float(np.min(xb) - s_unit)

    Kw = np.full(W, 0.02, dtype=np.float64)
    g_step_eff = 12.0

    dt2 = params.dt_stage2
    t_cool2 = 8.0
    steps_s2 = int(round(t_total2 / dt2))

    for st in range(steps_s2):
        for stage in range(2):
            tp = (st + 0.5 * stage) * dt2
            wf, _ = cosine_cool(tp, t_cool2)
            sig = sig_f + (sig_c - sig_f) * wf
            tau_t = params.tau_fine + (params.tau_coarse - params.tau_fine) * wf
            gd_t = tau_t * beta_a
            sc2 = (sig / sig_c) ** 2
            eu_t = eta_u * sc2
            elb_vec = (params.eta_lb_fine * sc2) * deg_scale

            xs, ys, ls, bs, Ks, kws, uws, Kws = (
                (xb, yb, lb, bb, Kb, kw, uw, Kw) if stage == 0 else (xm, ym, lm, bm, Km, kwm, uwm, Kwm)
            )
            s2 = sig * sig
            ep, em = np.exp(0.5 * ls)[op], np.exp(-0.5 * ls)[op]
            dx = em * xs[dst] - ep * xs[src] - bs[op]
            dy = em * ys[dst] - ep * ys[src]
            den = s2 + dx * dx + dy * dy
            ce = (s2 - (dx * dx + dy * dy)) / den
            fac = -(4.0 * s2) / (den * den)
            kfx, kfy = Ks * fac * dx, Ks * fac * dy
            gx = (
                (kfx * em) @ M_dst
                - (kfx * ep) @ M_src
                - params.g1 * float(np.sum(xs))
                - (params.gv / float(W)) * (float(np.mean(xs * xs)) - 1.0) * xs
            )
            gy = (kfy * em) @ M_dst - (kfy * ep) @ M_src - params.gy * ys
            dfx, dfy = xs[:, None] - xs[None, :], ys[:, None] - ys[None, :]
            lg = -beta_a * (dfx * dfx + dfy * dfy)
            lg -= np.max(lg, axis=1, keepdims=True)
            P = np.exp(lg)
            P /= np.sum(P, axis=1, keepdims=True)
            Ps = P + P.T
            gx += 2.0 * gd_t * np.sum(Ps * dfx, axis=1)
            gy += 2.0 * gd_t * np.sum(Ps * dfy, axis=1)
            gl = (-0.5 * (kfx * (em * xs[dst] + ep * xs[src]) + kfy * (em * ys[dst] + ep * ys[src]))) @ M_op_m
            gb = (-kfx) @ M_op_m

            ph_w = kws * (xs - uws)
            sin_pw = np.sin(ph_w)
            cos_pw = np.cos(ph_w)
            mu_v, dmu_v = mu_gate(ls, lam_gate=params.lam_gate)
            em_l, ep_l = np.exp(-0.5 * ls), np.exp(0.5 * ls)
            d_coeff = em_l - ep_l
            dd_coeff = -0.5 * (em_l + ep_l)
            delta0 = d_coeff * uws - bs
            w_loc = s0_sq / (s0_sq + bs * bs)
            dw_loc = -(2.0 * s0_sq * bs) / ((s0_sq + bs * bs) ** 2)
            cos_kb = np.cos(kws * bs)
            sin_kb = np.sin(kws * bs)
            step_term = cos_kb - 1.0

            G_cap, _, dG_dl = warp_gate_lam_only(ls, params.lam_gate, lam_cap)
            one_plus_m = 0.5 * (3.0 + cos_pw)
            cw_vec = G_cap * one_plus_m - 1.0
            sw_sum = float(np.sum(Kws * one_plus_m))
            kw_mean = float(np.mean(Kws))
            euw_t = params.eta_uw_init / (1.0 + 280.0 * (kw_mean * kw_mean))

            gx += -0.5 * g_sw_eff * G_cap * Kws * kws * sin_pw
            gl += (
                g_sw_eff * sw_sum * dG_dl
                - dmu_v * (g_flat_eff + g_step_eff * w_loc * step_term)
                - 0.5 * g_orig_eff * dmu_v * (delta0 * delta0)
                - g_orig_eff * mu_v * delta0 * (dd_coeff * uws)
            )
            gb += g_step_eff * (1.0 - mu_v) * (dw_loc * step_term - w_loc * kws * sin_kb) + g_orig_eff * mu_v * delta0
            g_kw = (
                -0.5 * g_sw_eff * G_cap * float(np.sum(Kws * (xs - uws) * sin_pw))
                - g_step_eff * float(np.sum((1.0 - mu_v) * w_loc * bs * sin_kb))
            )
            g_uw = 0.5 * g_sw_eff * G_cap * float(np.sum(Kws * kws * sin_pw)) - g_orig_eff * float(np.sum(mu_v * delta0 * d_coeff))

            dk = params.eta_k * (bessel_r0(Ks + params.k_obs) * ce - 2.0 * Ks / params.r_e)
            dkw = params.eta_k * (bessel_r0(Kws + params.k_obs) * cw_vec - 2.0 * Kws / params.r_w)

            if stage == 0:
                xm, ym = xb + 0.5 * dt2 * eu_t * gx, yb + 0.5 * dt2 * eu_t * gy
                lm, bm = lb + 0.5 * dt2 * elb_vec * gl, bb + 0.5 * dt2 * elb_vec * gb
                Km = np.maximum(Kb + 0.5 * dt2 * dk, 1e-30)
                kwm = max(kws + 0.5 * dt2 * params.eta_kw * g_kw, 0.5)
                uwm = uws + 0.5 * dt2 * euw_t * g_uw
                Kwm = np.maximum(Kw + 0.5 * dt2 * dkw, 1e-30)
            else:
                xb, yb = xb + dt2 * eu_t * gx, yb + dt2 * eu_t * gy
                lb, bb = lb + dt2 * elb_vec * gl, bb + dt2 * elb_vec * gb
                Kb = np.maximum(Kb + dt2 * dk, 1e-30)
                kw = max(kw + dt2 * params.eta_kw * g_kw, 0.5)
                uw = uw + dt2 * euw_t * g_uw
                Kw = np.maximum(Kw + dt2 * dkw, 1e-30)

    r_wave = (kw * (xb - uw)) / (2.0 * math.pi)
    sv = eval_log_dirichlet_chi2_sieve(r_wave, w.perm, w.true_int, n_start=25)
    return sd, sv["log_prime_auroc"], sv["log_factor_acc"], sv["med_dr"], float(np.mean(Kw)), G_cap


def _w(args):
    it, gf, go, gsw, lc, tt = args
    return run_stage2_v6(it, g_flat_eff=gf, g_orig_eff=go, g_sw_eff=gsw, lam_cap=lc, t_total2=tt)


def main():
    with CACHE_PATH.open("rb") as f:
        s1_56 = pickle.load(f)

    configs = [
        ("gf40_go12_gsw006_lc28_t32", 40.0, 12.0, 0.006, 0.00028, 32.0),
        ("gf46_go14_gsw006_lc28_t32", 46.0, 14.0, 0.006, 0.00028, 32.0),
        ("gf54_go16_gsw006_lc26_t32", 54.0, 16.0, 0.006, 0.00026, 32.0),
        ("gf54_go16_gsw008_lc26_t34", 54.0, 16.0, 0.008, 0.00026, 34.0),
    ]
    for label, gf, go, gsw, lc, tt in configs:
        t1 = time.time()
        with ProcessPoolExecutor(max_workers=8) as ex:
            rows = list(ex.map(_w, [(it, gf, go, gsw, lc, tt) for it in s1_56]))
        sds, aucs, facs, drs, kwm, gcs = zip(*rows)
        outliers = [(s, round(d, 3), round(a, 3)) for s, d, a in zip(sds, drs, aucs) if d > 0.15]
        print(
            f"  {label} ({time.time()-t1:.1f}s): auc={np.mean(aucs):.4f} (1.0={sum(a==1.0 for a in aucs)}/24), "
            f"fac={np.mean(facs):.4f}, med_dr={np.median(drs):.6f}, dr>0.2={sum(d>0.2 for d in drs)}/24, "
            f"Kw={np.mean(kwm):.3f}, Gcap={np.mean(gcs):.3f} | tail={outliers}"
        )


if __name__ == "__main__":
    main()
