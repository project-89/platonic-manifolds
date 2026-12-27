"""DEV scout v1 for Experiment R-J10 (prefreeze_scale_wave_sieve):
Strictly uses DEV_SEEDS (1200001..1200024, +10000 for W=68, +20000 for W=84; all < 1300000).
Diagnoses:
  1. Pre-freeze fluid-phase CLR + channel-balance turn-on + unified T2(W) = 45 * (W/56)^1.5 on W=56.
  2. Exact mechanical anatomy of upper-tail detachments on W=68 and W=84 (is it Stage-1 post-freeze fold,
     one-sided boundary InfoNCE repulsion, or sparse boundary cut?), and tests label-free inverse-degree
     bond capacity / boundary-balanced repulsion on W=68 and W=84.
"""
from __future__ import annotations

import os
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["VECLIB_MAXIMUM_THREADS"] = "1"

from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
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
    make_manybody_anonymous_world,
)
from experiments.geometry_of_number.channel_balanced_wave_sieve.physics import (
    ChannelBalancedWaveCrystalParams,
    bessel_r0,
    compute_channel_weights,
    cosine_cool,
    eval_conformal_free_capital,
    eval_log_dirichlet_chi2_sieve,
    g_sw_for_span,
    init_conformal_batch,
    lam_cap_for_span,
    mu_gate,
    warp_capture_gate,
)


def run_prefreeze_crystal(
    W: int,
    seed: int,
    k_start_frac: float = 0.55,
    w_start_frac: float = 0.72,
    t_s2_base: float = 45.0,
    vertex_deg_balance: float = 0.0,
):
    w = make_manybody_anonymous_world(seed, W=W, frac_lie=0.25, holdout_frac=0.06)
    M_op = w.M_op
    edges = w.obs_edges
    params = ChannelBalancedWaveCrystalParams()

    E = len(edges)
    src, dst, op = edges[:, 0], edges[:, 1], edges[:, 2]
    M_dst = np.zeros((E, W), dtype=np.float64); M_dst[np.arange(E), dst] = 1.0
    M_src = np.zeros((E, W), dtype=np.float64); M_src[np.arange(E), src] = 1.0
    M_op_m = np.zeros((E, M_op), dtype=np.float64); M_op_m[np.arange(E), op] = 1.0
    N_op = np.maximum(np.sum(M_op_m, axis=0), 1.0)
    deg_scale_base = (np.mean(N_op) / N_op) ** params.deg_power

    w_target_op, w_ch_edge = compute_channel_weights(edges, M_op, params.cap_power)

    # Anonymous label-free endpoint-degree edge weight: protects low-degree upper-tail bridges!
    if vertex_deg_balance > 0.0:
        v_deg = np.maximum(np.bincount(src, minlength=W) + np.bincount(dst, minlength=W), 1).astype(np.float64)
        v_bar = float(np.mean(v_deg))
        e_deg_mean = 0.5 * (v_deg[src] + v_deg[dst])
        w_v_edge = (v_bar / e_deg_mean) ** vertex_deg_balance
        w_v_edge /= float(np.mean(w_v_edge))
    else:
        w_v_edge = np.ones(E, dtype=np.float64)

    w_target_edge = w_ch_edge * w_v_edge
    # Effective mean edge weight on each operator channel so intensive operator mobility stays balanced
    w_eff_op = (w_target_edge @ M_op_m) / N_op

    sr = math.sqrt(899.0 / (float(W * W) - 1.0))
    sig_c = params.sigma_cold_factor * sr
    sig_f = params.sigma_fine_factor * sr
    beta_a = params.beta_base / (sr * sr)
    eta_u = params.eta_u_base * (30.0 / float(W))

    scale_w = float(W) / 56.0 if W > 56 else 1.0
    tau_c_w = params.tau_coarse * (scale_w ** 0.5)
    tau_f_w = params.tau_fine * (scale_w ** 0.5)
    r_batch = 24 if W <= 56 else (48 if W <= 68 else 64)

    t_cool1 = params.t_cool1 * (scale_w ** 1.5)
    t_tot1 = (params.steps_stage1 * params.dt_stage1) * (scale_w ** 1.5)
    steps_s1 = int(round(t_tot1 / params.dt_stage1))
    t_k_start1 = k_start_frac * t_cool1
    t_k_span1 = params.t_k_span1 * scale_w
    t_w_start1 = w_start_frac * t_cool1
    t_w_span1 = params.t_k_span1 * scale_w

    rng = np.random.default_rng(seed + 101)
    x, y, lam, bt = init_conformal_batch(rng, r_batch, W, M_op)
    K = np.full((r_batch, E), params.k0, dtype=np.float64)

    dt1 = params.dt_stage1
    gd1 = tau_c_w * beta_a
    for st in range(steps_s1):
        for stage in range(2):
            tp = (st + 0.5 * stage) * dt1
            wc, _ = cosine_cool(tp, t_cool1)
            sig = sig_c + (params.sigma_hot - sig_c) * wc
            elb_base = min(params.eta_lb_coarse, params.eta_lb_stage1_cold * ((sig / sig_c) ** 2))
            ek = 0.0 if tp < t_k_start1 else params.eta_k * min(1.0, (tp - t_k_start1) / t_k_span1)
            rw_s = 0.0 if tp <= t_w_start1 else (1.0 - cosine_cool(tp - t_w_start1, t_w_span1)[0])
            w_op_now = 1.0 + rw_s * (w_eff_op - 1.0)
            w_edge_now = (1.0 + rw_s * (w_target_edge - 1.0))[None, :]
            elb_vec = ((elb_base * deg_scale_base) / w_op_now)[None, :]

            xs, ys, ls, bs, Ks = (x, y, lam, bt, K) if stage == 0 else (xm, ym, lm, bm, Km)
            s2 = sig * sig
            ep, em = np.exp(0.5 * ls)[:, op], np.exp(-0.5 * ls)[:, op]
            dx = em * xs[:, dst] - ep * xs[:, src] - bs[:, op]
            dy = em * ys[:, dst] - ep * ys[:, src]
            den = s2 + dx * dx + dy * dy
            ce = (s2 - (dx * dx + dy * dy)) / den
            fac = -(4.0 * s2) / (den * den)
            wk = w_edge_now * Ks
            kfx, kfy = wk * fac * dx, wk * fac * dy
            gx = (
                (kfx * em) @ M_dst
                - (kfx * ep) @ M_src
                - params.g1 * np.sum(xs, axis=1, keepdims=True)
                - (params.gv / float(W)) * (np.mean(xs * xs, axis=1, keepdims=True) - 1.0) * xs
            )
            gy = (kfy * em) @ M_dst - (kfy * ep) @ M_src - params.gy * ys
            dfx, dfy = xs[:, :, None] - xs[:, None, :], ys[:, :, None] - ys[:, None, :]
            lg = -beta_a * (dfx * dfx + dfy * dfy)
            lg -= np.max(lg, axis=2, keepdims=True)
            P = np.exp(lg)
            P /= np.sum(P, axis=2, keepdims=True)
            Ps = P + np.swapaxes(P, 1, 2)
            gx += 2.0 * gd1 * np.sum(Ps * dfx, axis=2)
            gy += 2.0 * gd1 * np.sum(Ps * dfy, axis=2)
            gl = (-0.5 * (kfx * (em * xs[:, dst] + ep * xs[:, src]) + kfy * (em * ys[:, dst] + ep * ys[:, src]))) @ M_op_m
            gb = (-kfx) @ M_op_m
            dk = np.zeros_like(Ks) if ek <= 0.0 else ek * (bessel_r0(Ks + params.k_obs) * ce - 2.0 * Ks / params.r_e)
            if stage == 0:
                xm, ym = x + 0.5 * dt1 * eta_u * gx, y + 0.5 * dt1 * eta_u * gy
                lm, bm = ls + 0.5 * dt1 * elb_vec * gl, bs + 0.5 * dt1 * elb_vec * gb
                Km = np.maximum(K + 0.5 * dt1 * dk, 1e-30)
            else:
                x, y = x + dt1 * eta_u * gx, y + dt1 * eta_u * gy
                lam, bt = lam + dt1 * elb_vec * gl, bt + dt1 * elb_vec * gb
                K = np.maximum(K + dt1 * dk, 1e-30)

    F1, _, _, _ = eval_conformal_free_capital(
        x, y, lam, bt, K, edges, params.r_e, sig_c, params.g1, params.gv, params.gy,
        tau_c_w, beta_a, k_obs=params.k_obs, w_edge=w_target_edge,
    )
    best = int(np.argmax(F1))
    xb, yb, lb, bb, Kb = x[best].copy(), y[best].copy(), lam[best].copy(), bt[best].copy(), K[best].copy()

    # Stage 2
    elb_s2_scale = deg_scale_base / w_eff_op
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
    t_tot2 = t_s2_base * (scale_w ** 1.5)
    steps_s2 = int(round(t_tot2 / params.dt_stage2))
    dt2 = params.dt_stage2
    t_ignite = -1.0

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
            s2 = sig * sig
            ep, em = np.exp(0.5 * ls)[op], np.exp(-0.5 * ls)[op]
            dx = em * xs[dst] - ep * xs[src] - bs[op]
            dy = em * ys[dst] - ep * ys[src]
            den = s2 + dx * dx + dy * dy
            ce = (s2 - (dx * dx + dy * dy)) / den
            fac = -(4.0 * s2) / (den * den)
            wk = w_target_edge * Ks
            kfx, kfy = wk * fac * dx, wk * fac * dy
            gx = (
                (kfx * em) @ M_dst
                - (kfx * ep) @ M_src
                - params.g1 * float(np.sum(xs))
                - (params.gv / float(W)) * (float(np.mean(xs * xs)) - 1.0) * xs
            )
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
            kw_mean = float(np.mean(Kws))
            euw_t = params.eta_uw_init / (1.0 + params.eta_uw_damp * (kw_mean * kw_mean))
            om6_stiff = (1.0 - mu_v) ** 6
            lam_damp = 1.0 + params.eta_lam_stiff * om6_stiff * (g_sw_w * float(W) * kw_mean / (lc_w * lc_w)) * elb_vec
            elb_lam = elb_vec / lam_damp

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
                if t_ignite < 0.0 and float(np.mean(Kw)) > params.kw_ignite_thresh:
                    t_ignite = tp

    r_wave = (kw * (xb - uw)) / (2.0 * math.pi)
    n_st = 25 if W == 56 else (35 if W == 68 else 43)
    sv = eval_log_dirichlet_chi2_sieve(r_wave, w.perm, w.true_int, n_start=n_st)
    return {
        "seed": seed,
        "W": W,
        "n_mult": float(np.sum(np.exp(lb) > 1.35)),
        "t_ignite": t_ignite,
        "med_dr": sv["med_dr"],
        "tail_max_dr": sv["tail_max_dr"],
        "auc": sv["log_prime_auroc"],
        "fac": sv["log_factor_acc"],
        "r_err": np.abs(r_wave[w.perm] - np.arange(1, W + 1, dtype=np.float64)),
    }


def _worker(args):
    return run_prefreeze_crystal(*args)


if __name__ == "__main__":
    t0 = time.time()
    configs = [
        ("W=56 prefreeze(vdeg=0.0)", [(56, s, 0.55, 0.72, 45.0, 0.0) for s in DEV_SEEDS]),
        ("W=56 prefreeze(vdeg=0.45)", [(56, s, 0.55, 0.72, 45.0, 0.45) for s in DEV_SEEDS]),
        ("W=68 prefreeze(vdeg=0.0)", [(68, s + 10000, 0.55, 0.72, 45.0, 0.0) for s in DEV_SEEDS]),
        ("W=68 prefreeze(vdeg=0.45)", [(68, s + 10000, 0.55, 0.72, 45.0, 0.45) for s in DEV_SEEDS]),
        ("W=84 prefreeze(vdeg=0.0)", [(84, s + 20000, 0.55, 0.72, 45.0, 0.0) for s in DEV_SEEDS[:12]]),
        ("W=84 prefreeze(vdeg=0.45)", [(84, s + 20000, 0.55, 0.72, 45.0, 0.45) for s in DEV_SEEDS[:12]]),
    ]
    for name, tasks in configs:
        with ProcessPoolExecutor(max_workers=8) as ex:
            rows = list(ex.map(_worker, tasks))
        n = len(rows)
        aucs = [r["auc"] for r in rows]
        facs = [r["fac"] for r in rows]
        drs = [r["med_dr"] for r in rows]
        tdet = [r["tail_max_dr"] > 1.50 for r in rows]
        mults = [r["n_mult"] >= 1.99 for r in rows]
        igs = [r["t_ignite"] >= 0 for r in rows]
        slips = [r["med_dr"] > 0.20 for r in rows]
        print(
            f"[{name:26s}] auc={np.mean(aucs):.4f} (perf={sum(a>=1-1e-12 for a in aucs)}/{n}) "
            f"fac={np.mean(facs):.4f} med_dr={np.median(drs):.6f} slips={sum(slips)}/{n} "
            f"tail_det={sum(tdet)}/{n} mult2={sum(mults)}/{n} ig={sum(igs)}/{n}"
        )
        for r in rows:
            if r["tail_max_dr"] > 1.50 or r["auc"] < 0.99:
                bad_ns = [i + 1 for i, e in enumerate(r["r_err"]) if e > 0.5]
                print(f"    seed={r['seed']} auc={r['auc']:.3f} med_dr={r['med_dr']:.4f} tail_dr={r['tail_max_dr']:.2f} ig={r['t_ignite']:.1f} bad_n={bad_ns[:12]}")
    print(f"elapsed={time.time()-t0:.1f}s")
