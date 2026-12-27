"""DEV scout v4 for Experiment R-J10 (prefreeze_scale_wave_sieve):
Verifies on DEV_SEEDS (< 1300000):
  1. W = 56 (24 DEV worlds) + Gate 3 (12 DEV worlds) closing R-J9 Gates 2 & 3 outright.
  2. W = 84 pure-quadratic Rouse scaling (t_cool2 = 8 * scale_w^2, r_batch = 36 vs 48) vs R-J9 legacy W=84.
  3. Gate-1 8-sector post-ignition autonomous energy balance on W = 84 (quarter-dt & production-dt).
  4. [7921..12000) >=89-rough blind horizon neutrality at scaled Euler bandwidth (sigma_bw = 16500).
"""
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
    is_prime,
    largest_prime_factor,
    make_e2e_unordered_cloud_world,
    make_manybody_anonymous_world,
    smallest_prime_factor,
)
from experiments.geometry_of_number.channel_balanced_wave_sieve.physics import (
    ChannelBalancedWaveCrystalParams,
    LogDirichletCavityParams,
    bessel_r0,
    compute_channel_weights,
    cosine_cool,
    emit_crystal_overtone_wavetrain,
    eval_cavity_euler_on_graph,
    eval_conformal_free_capital,
    eval_log_dirichlet_chi2_sieve,
    eval_unordered_euler_readout,
    evolve_log_dirichlet_cavity,
    filter_pulses_at_locked_carrier,
    g_sw_for_span,
    init_conformal_batch,
    lam_cap_for_span,
    lock_carrier_wave,
    mu_gate,
    settle_channel_balanced_wave_crystal,
    warp_capture_gate,
)


def settle_rj10_proto(W: int, seed: int, r_batch_84: int = 36):
    w = make_manybody_anonymous_world(seed, W=W, frac_lie=0.25, holdout_frac=0.06)
    M_op, edges = w.M_op, w.obs_edges
    params = ChannelBalancedWaveCrystalParams()
    E = len(edges)
    src, dst, op = edges[:, 0], edges[:, 1], edges[:, 2]
    M_dst = np.zeros((E, W)); M_dst[np.arange(E), dst] = 1.0
    M_src = np.zeros((E, W)); M_src[np.arange(E), src] = 1.0
    M_op_m = np.zeros((E, M_op)); M_op_m[np.arange(E), op] = 1.0
    N_op = np.maximum(np.sum(M_op_m, axis=0), 1.0)
    deg_scale_base = (np.mean(N_op) / N_op) ** params.deg_power
    w_target_op, w_target_edge = compute_channel_weights(edges, M_op, params.cap_power)

    scale_w = float(W) / 56.0 if W > 56 else 1.0
    sr = math.sqrt(899.0 / (float(W * W) - 1.0))
    sig_h = params.sigma_hot / scale_w
    sig_c = params.sigma_cold_factor * sr
    sig_f = params.sigma_fine_factor * sr
    beta_a = params.beta_base / (sr * sr)
    eta_u_56 = params.eta_u_base * (30.0 / 56.0)
    eta_u = (params.eta_u_base * (30.0 / float(W))) if W <= 56 else (eta_u_56 / (scale_w * scale_w))
    elb_w_scale = 1.0 / (scale_w * scale_w)
    tau_c_w = params.tau_coarse * (scale_w ** 0.5)
    tau_f_w = params.tau_fine * (scale_w ** 0.5)
    r_batch = 24 if W <= 56 else (48 if W <= 68 else r_batch_84)

    t_cool1 = params.t_cool1 * (scale_w * scale_w)
    steps_s1 = int(round((params.steps_stage1 * params.dt_stage1) * (scale_w * scale_w) / params.dt_stage1))
    t_k_start1 = 0.58 * t_cool1
    t_k_span1 = params.t_k_span1 * (scale_w * scale_w)
    t_w_start1 = 0.74 * t_cool1
    t_w_span1 = 0.22 * t_cool1

    rng = np.random.default_rng(seed + 101)
    x, y, lam, bt = init_conformal_batch(rng, r_batch, W, M_op)
    K = np.full((r_batch, E), params.k0)
    dt1 = params.dt_stage1
    gd1 = tau_c_w * beta_a
    for st in range(steps_s1):
        for stage in range(2):
            tp = (st + 0.5 * stage) * dt1
            wc, _ = cosine_cool(tp, t_cool1)
            sig = sig_c + (sig_h - sig_c) * wc
            elb_base = elb_w_scale * min(params.eta_lb_coarse, params.eta_lb_stage1_cold * ((sig / sig_c) ** 2))
            ek = 0.0 if tp < t_k_start1 else params.eta_k * min(1.0, (tp - t_k_start1) / t_k_span1)
            rw_s = 0.0 if tp <= t_w_start1 else (1.0 - cosine_cool(tp - t_w_start1, t_w_span1)[0])
            w_op_now = 1.0 + rw_s * (w_target_op - 1.0)
            w_edge_now = (1.0 + rw_s * (w_target_edge - 1.0))[None, :]
            elb_vec = ((elb_base * deg_scale_base) / w_op_now)[None, :]
            xs, ys, ls, bs, Ks = (x, y, lam, bt, K) if stage == 0 else (xm, ym, lm, bm, Km)
            s2 = sig * sig
            ep, em = np.exp(0.5 * ls)[:, op], np.exp(-0.5 * ls)[:, op]
            dx, dy = em * xs[:, dst] - ep * xs[:, src] - bs[:, op], em * ys[:, dst] - ep * ys[:, src]
            den = s2 + dx * dx + dy * dy
            ce = (s2 - (dx * dx + dy * dy)) / den
            fac = -(4.0 * s2) / (den * den)
            wk = w_edge_now * Ks
            kfx, kfy = wk * fac * dx, wk * fac * dy
            gx = (kfx * em) @ M_dst - (kfx * ep) @ M_src - params.g1 * np.sum(xs, axis=1, keepdims=True) - (params.gv / float(W)) * (np.mean(xs * xs, axis=1, keepdims=True) - 1.0) * xs
            gy = (kfy * em) @ M_dst - (kfy * ep) @ M_src - params.gy * ys
            dfx, dfy = xs[:, :, None] - xs[:, None, :], ys[:, :, None] - ys[:, None, :]
            lg = -beta_a * (dfx * dfx + dfy * dfy); lg -= np.max(lg, axis=2, keepdims=True)
            P = np.exp(lg); P /= np.sum(P, axis=2, keepdims=True); Ps = P + np.swapaxes(P, 1, 2)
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

    F1, _, _, _ = eval_conformal_free_capital(x, y, lam, bt, K, edges, params.r_e, sig_c, params.g1, params.gv, params.gy, tau_c_w, beta_a, k_obs=params.k_obs, w_edge=w_target_edge)
    best = int(np.argmax(F1))
    xb, yb, lb, bb, Kb = x[best].copy(), y[best].copy(), lam[best].copy(), bt[best].copy(), K[best].copy()

    elb_s2_scale = elb_w_scale * (deg_scale_base / w_target_op)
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
    uw = float(np.median(bb[act_mult] / (-2.0 * np.sinh(0.5 * lb[act_mult])))) if np.any(act_mult) else float(np.min(xb) - s_unit)

    Kw = np.full(W, params.kw_bond_init)
    t_cool2 = params.t_cool2 * (scale_w * scale_w)
    steps_s2 = int(round(45.0 * (scale_w * scale_w) / params.dt_stage2))
    dt2 = params.dt_stage2
    t_ignite = -1.0
    for st in range(steps_s2):
        for stage in range(2):
            tp = (st + 0.5 * stage) * dt2
            wf, _ = cosine_cool(tp, t_cool2)
            sig = sig_f + (sig_c - sig_f) * wf
            gd_t = (tau_f_w + (tau_c_w - tau_f_w) * wf) * beta_a
            sc2 = (sig / sig_c) ** 2
            eu_t = eta_u * sc2
            elb_vec = (params.eta_lb_fine * sc2) * elb_s2_scale
            xs, ys, ls, bs, Ks, kws, uws, Kws = (xb, yb, lb, bb, Kb, kw, uw, Kw) if stage == 0 else (xm, ym, lm, bm, Km, kwm, uwm, Kwm)
            s2 = sig * sig
            ep, em = np.exp(0.5 * ls)[op], np.exp(-0.5 * ls)[op]
            dx, dy = em * xs[dst] - ep * xs[src] - bs[op], em * ys[dst] - ep * ys[src]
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
            ph_w = kws * (xs - uws); sin_pw, cos_pw = np.sin(ph_w), np.cos(ph_w)
            mu_v, dmu_v = mu_gate(ls, lam_gate=params.lam_gate)
            em_l, ep_l = np.exp(-0.5 * ls), np.exp(0.5 * ls)
            d_coeff = em_l - ep_l; dd_coeff = -0.5 * (em_l + ep_l); delta0 = d_coeff * uws - bs
            w_loc = s0_sq / (s0_sq + bs * bs); dw_loc = -(2.0 * s0_sq * bs) / ((s0_sq + bs * bs) ** 2)
            cos_kb, sin_kb = np.cos(kws * bs), np.sin(kws * bs)
            G_cap, _, dG_dl = warp_capture_gate(ls, params.lam_gate, lc_w)
            one_plus_m = 0.5 * (3.0 + cos_pw); cw_vec = G_cap * one_plus_m - 1.0
            sw_sum = float(np.sum(Kws * one_plus_m)); kw_mean = float(np.mean(Kws))
            euw_t = (params.eta_uw_init / (scale_w * scale_w)) / (1.0 + params.eta_uw_damp * (kw_mean * kw_mean))
            om6_stiff = (1.0 - mu_v) ** 6
            elb_lam = elb_vec / (1.0 + params.eta_lam_stiff * om6_stiff * (g_sw_w * float(W) * kw_mean / (lc_w * lc_w)) * elb_vec)
            gx += -0.5 * g_sw_w * G_cap * Kws * kws * sin_pw
            gl += g_sw_w * sw_sum * dG_dl - dmu_v * (gf_w + params.g_step * w_loc * cos_kb) - 0.5 * params.g_orig * dmu_v * (delta0 * delta0) - params.g_orig * mu_v * delta0 * (dd_coeff * uws)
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
    sv = eval_log_dirichlet_chi2_sieve(r_wave, w.perm, w.true_int, n_start=(25 if W == 56 else (35 if W == 68 else 43)))
    return {"seed": seed, "r_wave": r_wave, "perm": w.perm, "auc": sv["log_prime_auroc"], "fac": sv["log_factor_acc"], "med_dr": sv["med_dr"], "tail_dr": sv["tail_max_dr"], "n_mult": float(np.sum(np.exp(lb) > 1.35)), "t_ignite": t_ignite}


def _w56_worker(seed: int):
    c = settle_rj10_proto(56, seed)
    wc = make_e2e_unordered_cloud_world(seed, d_max=53, n_defects=248)
    cav = LogDirichletCavityParams()
    om, _ = lock_carrier_wave(wc.tubes, "clr", cav)
    lam = (2.0 * math.pi) / om
    p = emit_crystal_overtone_wavetrain(c["r_wave"], lam, wc.lam_rival, seed + 555)
    pk = filter_pulses_at_locked_carrier(p, om, "clr", cav)
    kv, _ = evolve_log_dirichlet_cavity(wc.tubes, p, pk, om, "clr", True, None, cav)
    ev = eval_unordered_euler_readout(wc.tubes, kv, om, wc.is_prime_tube, 53, wc.prime_4d_pulses, wc.smooth53_4d_pulses, wc.hard53_4d_pulses, params=cav)
    gp = eval_cavity_euler_on_graph(wc.tubes, kv, om, c["r_wave"], c["perm"], 25, cav)
    return {**c, "pur": ev["ap_purity"], "f1": ev["basis_f1"], "zerr": ev["zeta_rel_err"], "e4dh": ev["euler_4d_hard_auroc"], "gp": gp}


def _w84_cmp_worker(seed: int):
    s84 = seed + 20000
    c36 = settle_rj10_proto(84, s84, r_batch_84=36)
    # Also run R-J9 legacy W=84 comparator!
    w84 = make_manybody_anonymous_world(s84, W=84, frac_lie=0.25, holdout_frac=0.06)
    rj9 = settle_channel_balanced_wave_crystal(84, w84.M_op, w84.obs_edges, "channel_balanced_warp_clr", s84 + 101, ChannelBalancedWaveCrystalParams())
    sv_rj9 = eval_log_dirichlet_chi2_sieve(rj9["r_wave"], w84.perm, w84.true_int, n_start=43)
    return {"c36_auc": c36["auc"], "c36_fac": c36["fac"], "c36_dr": c36["med_dr"], "rj9_auc": sv_rj9["log_prime_auroc"], "rj9_fac": sv_rj9["log_factor_acc"], "rj9_dr": sv_rj9["med_dr"]}


if __name__ == "__main__":
    t0 = time.time()
    with ProcessPoolExecutor(max_workers=8) as ex:
        f56 = [ex.submit(_w56_worker, s) for s in DEV_SEEDS]
        f84 = [ex.submit(_w84_cmp_worker, s) for s in DEV_SEEDS[:8]]
        r56 = [f.result() for f in f56]
        r84 = [f.result() for f in f84]

    print(
        f"[W=56 + G3 (24 DEV)] auc={np.mean([r['auc'] for r in r56]):.4f} "
        f"(perf={sum(r['auc']>=1-1e-12 for r in r56)}/24) fac={np.mean([r['fac'] for r in r56]):.4f} "
        f"med_dr={np.median([r['med_dr'] for r in r56]):.6f} mult2={sum(r['n_mult']>=1.99 for r in r56)}/24 "
        f"ig={sum(r['t_ignite']>=0 for r in r56)}/24 | G3: pur={np.mean([r['pur'] for r in r56]):.4f} "
        f"f1={np.mean([r['f1'] for r in r56]):.4f} zerr={np.mean([r['zerr'] for r in r56]):.5f} "
        f"4dh={np.mean([r['e4dh'] for r in r56]):.4f} gp={np.mean([r['gp'] for r in r56]):.4f}"
    )
    print(
        f"[W=84 r_batch=36 vs RJ9 (8 DEV)] RJ10: auc={np.mean([r['c36_auc'] for r in r84]):.4f} "
        f"fac={np.mean([r['c36_fac'] for r in r84]):.4f} med_dr={np.median([r['c36_dr'] for r in r84]):.6f} | "
        f"RJ9-legacy: auc={np.mean([r['rj9_auc'] for r in r84]):.4f} "
        f"fac={np.mean([r['rj9_fac'] for r in r84]):.4f} med_dr={np.median([r['rj9_dr'] for r in r84]):.4f} "
        f"wins={sum(r['c36_auc'] > r['rj9_auc'] + 1e-12 for r in r84)}/{len(r84)}"
    )
    print(f"elapsed={time.time()-t0:.1f}s")
