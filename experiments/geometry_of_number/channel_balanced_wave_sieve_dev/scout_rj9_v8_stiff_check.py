"""DEV scout v8: verify state-damped lambda mobility `eta_lam_stiff` eliminates explicit RK2
period-2 bounce and production-dt energy-balance error on both W = 56 and W = 68 (DEV_SEEDS only!)."""
from __future__ import annotations

import os
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["VECLIB_MAXIMUM_THREADS"] = "1"

from concurrent.futures import ProcessPoolExecutor
import math
from pathlib import Path
import sys
import time
import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[3]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from experiments.geometry_of_number.channel_balanced_wave_sieve.worlds import (
    DEV_SEEDS,
    W68_SEED_OFFSET,
    make_manybody_anonymous_world,
)
from experiments.geometry_of_number.channel_balanced_wave_sieve.physics import (
    ChannelBalancedWaveCrystalParams,
    bessel_r0,
    compute_channel_weights,
    cosine_cool,
    eval_channel_balanced_free_capital,
    eval_log_dirichlet_chi2_sieve,
    g_sw_for_span,
    lam_cap_for_span,
    mu_gate,
    run_conformal_stage1,
    shifted_clr_slope,
    warp_capture_gate,
)


def run_damped_stage2(W: int, seed: int, eta_lam_stiff: float, check_monotone: bool = False):
    w = make_manybody_anonymous_world(seed, W=W, frac_lie=0.25, holdout_frac=0.06)
    params = ChannelBalancedWaveCrystalParams()
    M_op = w.M_op
    edges = w.obs_edges
    xb, yb, lb, bb, Kb = run_conformal_stage1(W, M_op, edges, "clr", seed + 17, params, use_channel_balance=True)

    E = len(edges)
    src, dst, op = edges[:, 0], edges[:, 1], edges[:, 2]
    M_dst = np.zeros((E, W), dtype=np.float64); M_dst[np.arange(E), dst] = 1.0
    M_src = np.zeros((E, W), dtype=np.float64); M_src[np.arange(E), src] = 1.0
    M_op_m = np.zeros((E, M_op), dtype=np.float64); M_op_m[np.arange(E), op] = 1.0
    N_op = np.maximum(np.sum(M_op_m, axis=0), 1.0)
    deg_scale_base = (np.mean(N_op) / N_op) ** params.deg_power
    w_target_op, w_target_edge = compute_channel_weights(edges, M_op, params.cap_power)
    elb_s2_scale = deg_scale_base / w_target_op

    sr = math.sqrt(899.0 / (float(W * W) - 1.0))
    sig_c = params.sigma_cold_factor * sr
    sig_f = params.sigma_fine_factor * sr
    beta_a = params.beta_base / (sr * sr)
    eta_u = params.eta_u_base * (30.0 / float(W))
    scale_w = float(W) / 56.0 if W > 56 else 1.0
    tau_c_w = params.tau_coarse * (scale_w ** 0.5)
    tau_f_w = params.tau_fine * (scale_w ** 0.5)
    lc_w = lam_cap_for_span(W, params.lam_cap_0, params.lever_exp)
    g_sw_w = g_sw_for_span(W, params.g_sw, params.gsw_exp)
    gf_w = params.g_flat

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
        uw = float(np.median(bb[act_mult] / (-2.0 * np.sinh(0.5 * lb[act_mult]))))
    else:
        uw = float(np.min(xb) - s_unit)

    Kw = np.full(W, params.kw_bond_init, dtype=np.float64)
    t_cool2 = params.t_cool2 * (scale_w ** 1.25)
    t_tot2 = (params.t_stage2_w68_base if W > 56 else params.t_stage2_w56) * (scale_w ** 1.5)
    steps_s2 = int(round(t_tot2 / params.dt_stage2))
    dt2 = params.dt_stage2

    neg_steps = 0
    auto_steps = 0
    min_dF = 0.0
    F_prev = None
    t_ig_08 = -1.0
    t_ig_20 = -1.0

    for st in range(steps_s2):
        for stage in range(2):
            tp = (st + 0.5 * stage) * dt2
            wf, _ = cosine_cool(tp, t_cool2)
            sig = sig_f + (sig_c - sig_f) * wf
            tau_t = tau_f_w + (tau_c_w - tau_f_w) * wf
            gd_t = tau_t * beta_a
            sc2 = (sig / sig_c) ** 2
            eu_t = eta_u * sc2
            elb_vec = (params.eta_lb_fine * sc2) * elb_s2_scale

            xs, ys, ls, bs, Ks, kws, uws, Kws = (
                (xb, yb, lb, bb, Kb, kw, uw, Kw) if stage == 0 else (xm, ym, lm, bm, Km, kwm, uwm, Kwm)
            )
            kw_mean = float(np.mean(Kws))
            lam_damp = 1.0 + eta_lam_stiff * (g_sw_w * float(W) * kw_mean / (lc_w * lc_w)) * elb_vec
            elb_lam = elb_vec / lam_damp

            s2 = sig * sig
            ep, em = np.exp(0.5 * ls)[op], np.exp(-0.5 * ls)[op]
            dx = em * xs[dst] - ep * xs[src] - bs[op]
            dy = em * ys[dst] - ep * ys[src]
            den = s2 + dx * dx + dy * dy
            ce = (s2 - (dx * dx + dy * dy)) / den
            fac = -(4.0 * s2) / (den * den)
            wk = w_target_edge * Ks
            kfx, kfy = wk * fac * dx, wk * fac * dy
            gx = (kfx * em) @ M_dst - (kfx * ep) @ M_src - params.g1 * float(np.sum(xs)) - (params.gv / float(W)) * (float(np.mean(xs * xs)) - 1.0) * xs
            gy = (kfy * em) @ M_dst - (kfy * ep) @ M_src - params.gy * ys
            dfx, dfy = xs[:, None] - xs[None, :], ys[:, None] - ys[None, :]
            lg = -beta_a * (dfx * dfx + dfy * dfy); lg -= np.max(lg, axis=1, keepdims=True)
            P = np.exp(lg); P /= np.sum(P, axis=1, keepdims=True); Ps = P + P.T
            gx += 2.0 * gd_t * np.sum(Ps * dfx, axis=1)
            gy += 2.0 * gd_t * np.sum(Ps * dfy, axis=1)
            gl = (-0.5 * (kfx * (em * xs[dst] + ep * xs[src]) + kfy * (em * ys[dst] + ep * ys[src]))) @ M_op_m
            gb = (-kfx) @ M_op_m

            ph_w = kws * (xs - uws)
            sin_pw, cos_pw = np.sin(ph_w), np.cos(ph_w)
            mu_v, dmu_v = mu_gate(ls, lam_gate=params.lam_gate)
            em_l, ep_l = np.exp(-0.5 * ls), np.exp(0.5 * ls)
            d_coeff = em_l - ep_l
            dd_coeff = -0.5 * (em_l + ep_l)
            delta0 = d_coeff * uws - bs
            w_loc = s0_sq / (s0_sq + bs * bs)
            dw_loc = -(2.0 * s0_sq * bs) / ((s0_sq + bs * bs) ** 2)
            cos_kb, sin_kb = np.cos(kws * bs), np.sin(kws * bs)
            G_cap, _, dG_dl = warp_capture_gate(ls, params.lam_gate, lc_w)
            one_plus_m = 0.5 * (3.0 + cos_pw)
            cw_vec = G_cap * one_plus_m - 1.0
            sw_sum = float(np.sum(Kws * one_plus_m))
            euw_t = params.eta_uw_init / (1.0 + params.eta_uw_damp * (kw_mean * kw_mean))

            gx += -0.5 * g_sw_w * G_cap * Kws * kws * sin_pw
            gl += (
                g_sw_w * sw_sum * dG_dl
                - dmu_v * (gf_w + params.g_step * w_loc * cos_kb)
                - 0.5 * params.g_orig * dmu_v * (delta0 * delta0)
                - params.g_orig * mu_v * delta0 * (dd_coeff * uws)
            )
            gb += params.g_step * (1.0 - mu_v) * (dw_loc * cos_kb - w_loc * kws * sin_kb) + params.g_orig * mu_v * delta0
            g_kw = -0.5 * g_sw_w * G_cap * float(np.sum(Kws * (xs - uws) * sin_pw)) - params.g_step * float(np.sum((1.0 - mu_v) * w_loc * bs * sin_kb))
            g_uw = 0.5 * g_sw_w * G_cap * float(np.sum(Kws * kws * sin_pw)) - params.g_orig * float(np.sum(mu_v * delta0 * d_coeff))
            dk = params.eta_k * (bessel_r0(Ks + params.k_obs) * ce - 2.0 * Ks / params.r_e)
            dkw = params.eta_k * (bessel_r0(Kws + params.k_obs) * cw_vec - 2.0 * Kws / params.r_w)

            if stage == 0:
                xm, ym = xb + 0.5 * dt2 * eu_t * gx, yb + 0.5 * dt2 * eu_t * gy
                lm, bm = lb + 0.5 * dt2 * elb_lam * gl, bb + 0.5 * dt2 * elb_vec * gb
                Km = np.maximum(Kb + 0.5 * dt2 * dk, 1e-30)
                kwm = max(kws + 0.5 * dt2 * params.eta_kw * g_kw, 0.5)
                uwm = uws + 0.5 * dt2 * euw_t * g_uw
                Kwm = np.maximum(Kw + 0.5 * dt2 * dkw, 1e-30)
            else:
                xb, yb = xb + dt2 * eu_t * gx, yb + dt2 * eu_t * gy
                lb, bb = lb + dt2 * elb_lam * gl, bb + dt2 * elb_vec * gb
                Kb = np.maximum(Kb + dt2 * dk, 1e-30)
                kw = max(kw + dt2 * params.eta_kw * g_kw, 0.5)
                uw = uw + dt2 * euw_t * g_uw
                Kw = np.maximum(Kw + dt2 * dkw, 1e-30)
                mkw = float(np.mean(Kw))
                if t_ig_08 < 0.0 and mkw > 0.08:
                    t_ig_08 = tp
                if t_ig_20 < 0.0 and mkw > 0.20:
                    t_ig_20 = tp

        if check_monotone and (st * dt2) >= t_cool2:
            Fn = eval_channel_balanced_free_capital(xb, yb, lb, bb, Kb, kw, uw, Kw, edges, M_op, sig_f, tau_f_w, beta_a, s0_sq, params)
            if F_prev is not None:
                auto_steps += 1
                df = Fn - F_prev
                min_dF = min(min_dF, df)
                if df < -1e-6:
                    neg_steps += 1
            F_prev = Fn

    r_wave = (kw * (xb - uw)) / (2.0 * math.pi)
    sv = eval_log_dirichlet_chi2_sieve(r_wave, w.perm, w.true_int, n_start=(25 if W == 56 else 35))
    max_add = float(np.max(np.abs(lb[np.exp(lb) <= 1.35]))) if np.any(np.exp(lb) <= 1.35) else 0.0
    return {
        "seed": seed,
        "W": W,
        "auc": sv["log_prime_auroc"],
        "fac": sv["log_factor_acc"],
        "med_dr": sv["med_dr"],
        "n_mult": float(np.sum(np.exp(lb) > 1.35)),
        "max_add": max_add,
        "kw_end": float(np.mean(Kw)),
        "t_ig_08": t_ig_08,
        "t_ig_20": t_ig_20,
        "neg_steps": neg_steps,
        "auto_steps": auto_steps,
        "min_dF": min_dF,
    }


def _w56_task(seed: int):
    return run_damped_stage2(56, seed, 0.015, check_monotone=(seed in DEV_SEEDS[:3]))


def _w68_task(seed: int):
    return run_damped_stage2(68, seed + W68_SEED_OFFSET, 0.015, check_monotone=(seed in DEV_SEEDS[:3]))


if __name__ == "__main__":
    t0 = time.time()
    with ProcessPoolExecutor(max_workers=8) as ex:
        f56 = [ex.submit(_w56_task, s) for s in DEV_SEEDS]
        f68 = [ex.submit(_w68_task, s) for s in DEV_SEEDS]
        r56 = [f.result() for f in f56]
        r68 = [f.result() for f in f68]

    for label, rows in (("W=56", r56), ("W=68", r68)):
        aucs = [r["auc"] for r in rows]
        facs = [r["fac"] for r in rows]
        drs = [r["med_dr"] for r in rows]
        mults = [r["n_mult"] >= 1.99 for r in rows]
        kws = [r["kw_end"] for r in rows]
        ig20 = [r["t_ig_20"] >= 0 for r in rows]
        ig08 = [r["t_ig_08"] >= 0 for r in rows]
        adds = [r["max_add"] for r in rows]
        print(
            f"[{label}] auc={np.mean(aucs):.4f} (perf={np.mean([a>=1-1e-12 for a in aucs]):.3f}) "
            f"fac={np.mean(facs):.4f} med_dr={np.median(drs):.6f} slips={sum(d>0.2 for d in drs)}/24 "
            f"mult2={np.mean(mults):.4f} med_add_lam={np.median(adds):.2e} "
            f"mean_Kw_end={np.mean(kws):.3f} ig08={sum(ig08)}/24 ig20={sum(ig20)}/24"
        )
        for r in rows[:3]:
            print(f"  monotone seed={r['seed']}: neg_steps={r['neg_steps']}/{r['auto_steps']} min_dF={r['min_dF']:.3e}")
    print(f"elapsed={time.time()-t0:.1f}s")
