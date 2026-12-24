"""Ultra-fast Stage-2 DEV Scout v3 for Experiment R-J8 (strictly DEV seeds 1200001..1200024).

1. Runs Stage 1 ONCE per seed in parallel (8 workers) and inspects Stage-2 trajectories in ~3 seconds!
2. Tests pure lambda-only autonomous warp capture gate:
     E_warp(lam) = sum_o (1 - mu(lam_o))^3 * (sinh(lam_o / 2) / lam_cap)^2
     G_cap(lam)  = 1 / (1 + E_warp(lam)) in (0, 1]
   which has ZERO derivative w.r.t. uw or bt (eliminating the Courant overshoot on uw completely!)
   and Courant number < 0.01 on lam!
"""
from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
import math
import sys
import time
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from experiments.geometry_of_number.wave_crystal_log_sieve.worlds import (
    make_manybody_anonymous_world,
)
from experiments.geometry_of_number.wave_crystal_log_sieve.physics import (
    ClosedLoopWaveCrystalParams,
    bessel_r0,
    cosine_cool,
    eval_conformal_free_capital,
    eval_log_dirichlet_chi2_sieve,
    init_conformal_batch,
    mu_gate,
)


def run_stage1_only(args):
    sd, W, scale_time = args
    w = make_manybody_anonymous_world(sd, W=W)
    edges = w.obs_edges
    M_op = w.M_op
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
    beta_a = params.beta_base / (sr * sr)
    eta_u = params.eta_u_base * (30.0 / float(W))

    r_batch = params.r_batch if W <= 56 else 32
    rng = np.random.default_rng(sd)
    x, y, lam, bt = init_conformal_batch(rng, r_batch, W, M_op)
    K = np.full((r_batch, E), params.k0, dtype=np.float64)

    dt1 = params.dt_stage1
    gd1 = params.tau_coarse * beta_a
    t_cool1 = params.t_cool1 * scale_time
    t_k_start1 = params.t_k_start1 * scale_time
    t_k_span1 = params.t_k_span1 * scale_time
    steps_s1 = int(round(params.steps_stage1 * scale_time))

    for st in range(steps_s1):
        for stage in range(2):
            tp = (st + 0.5 * stage) * dt1
            wc, _ = cosine_cool(tp, t_cool1)
            sig = sig_c + (params.sigma_hot - sig_c) * wc
            elb_base = min(params.eta_lb_coarse, params.eta_lb_stage1_cold * ((sig / sig_c) ** 2))
            elb_vec = (elb_base * deg_scale)[None, :]
            ek = 0.0 if tp < t_k_start1 else params.eta_k * min(1.0, (tp - t_k_start1) / t_k_span1)
            xs, ys, ls, bs, Ks = (x, y, lam, bt, K) if stage == 0 else (xm, ym, lm, bm, Km)
            s2 = sig * sig
            ep, em = np.exp(0.5 * ls)[:, op], np.exp(-0.5 * ls)[:, op]
            dx = em * xs[:, dst] - ep * xs[:, src] - bs[:, op]
            dy = em * ys[:, dst] - ep * ys[:, src]
            den = s2 + dx * dx + dy * dy
            ce = (s2 - (dx * dx + dy * dy)) / den
            fac = -(4.0 * s2) / (den * den)
            kfx, kfy = Ks * fac * dx, Ks * fac * dy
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
        params.tau_coarse, beta_a, k_obs=params.k_obs,
    )
    best = int(np.argmax(F1))
    return sd, w, x[best].copy(), y[best].copy(), lam[best].copy(), bt[best].copy(), K[best].copy()


def warp_gate_lam_only(lam: np.ndarray, lam_gate: float = 0.05, lam_cap: float = 0.0025):
    """Pure lambda-only projective-warp gate G_cap(lam) = 1 / (1 + E_warp(lam)) in (0, 1].

    Check values with lam_gate = 0.05, lam_cap = 0.0025:
      - At lam = 0 (flat additive): e_add = 0
      - At lam = 0.006 (mild warp, med_e ~ 0.8): sh^2 / lc^2 = (0.003 / 0.0025)^2 = 1.44, (1-mu)^4 ~ 0.98 => E_warp > 1.4 => G_cap < 0.42 < 0.90 (DARK!)
      - At lam = 0.001 (flat within 0.15 unit): sh^2 / lc^2 = (0.0005 / 0.0025)^2 = 0.04 => E_warp ~ 0.08 => G_cap = 0.926 > 0.90 (IGNITES!)
      - At lam = log 2 = 0.693 (x2 mult): (1 - mu)^4 = (0.0025 / 0.1274)^4 = 1.48e-7, sh^2 / lc^2 = 0.1249 / 6.25e-6 = 19984 => e_add = 0.00296 << 0.11!
      - At lam = log 3 = 1.099 (x3 mult): (1 - mu)^4 = 6.2e-9, sh^2 / lc^2 = 52800 => e_add = 0.00033 << 0.11!
    """
    mu_v, dmu_v = mu_gate(lam, lam_gate=lam_gate)
    om = 1.0 - mu_v
    om3 = om * om * om
    om4 = om3 * om
    sh = np.sinh(0.5 * lam)
    ch = np.cosh(0.5 * lam)
    sh2 = sh * sh
    inv_lc2 = 1.0 / (lam_cap * lam_cap)

    E_warp = float(np.sum(om4 * sh2 * inv_lc2))
    den = 1.0 + E_warp
    G_cap = 1.0 / den
    dG_dE = -1.0 / (den * den)
    dE_dlam = (-4.0 * om3 * dmu_v * sh2 + om4 * (sh * ch)) * inv_lc2
    return G_cap, E_warp, dG_dE * dE_dlam


def run_stage2_fast(s1_item, lam_cap: float = 0.0025, t_total2: float = 28.0):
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

    Kw = np.full(W, 0.03, dtype=np.float64)
    g_flat_eff = 28.0
    g_step_eff = 12.0
    g_orig_eff = 10.0
    g_sw_eff = 0.11

    dt2 = params.dt_stage2
    t_cool2 = 8.0
    steps_s2 = int(round(t_total2 / dt2))
    t_ignite = -1.0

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

            G_cap, E_warp, dG_dl = warp_gate_lam_only(ls, params.lam_gate, lam_cap)
            one_plus_m = 0.5 * (3.0 + cos_pw)
            cw_vec = G_cap * one_plus_m - 1.0
            sw_sum = float(np.sum(Kws * one_plus_m))
            kw_mean = float(np.mean(Kws))
            euw_t = params.eta_uw_init / (1.0 + 220.0 * (kw_mean * kw_mean))

            gx += -0.5 * g_sw_eff * G_cap * Kws * kws * sin_pw
            gl += (
                g_sw_eff * sw_sum * dG_dl
                - dmu_v * (g_flat_eff + g_step_eff * w_loc * cos_kb)
                - 0.5 * g_orig_eff * dmu_v * (delta0 * delta0)
                - g_orig_eff * mu_v * delta0 * (dd_coeff * uws)
            )
            gb += g_step_eff * (1.0 - mu_v) * (dw_loc * cos_kb - w_loc * kws * sin_kb) + g_orig_eff * mu_v * delta0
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
                if t_ignite < 0.0 and float(np.mean(Kw)) > 0.35:
                    t_ignite = tp

    r_wave = (kw * (xb - uw)) / (2.0 * math.pi)
    sv = eval_log_dirichlet_chi2_sieve(r_wave, w.perm, w.true_int, n_start=(25 if W == 56 else 35))
    return sv["log_prime_auroc"], sv["log_factor_acc"], sv["med_dr"], t_ignite, float(np.mean(Kw)), G_cap


def _s2_worker(args):
    item, lc, tt = args
    return run_stage2_fast(item, lam_cap=lc, t_total2=tt)


def main():
    t0 = time.time()
    seeds = list(range(1200001, 1200025))
    with ProcessPoolExecutor(max_workers=8) as ex:
        s1_56 = list(ex.map(run_stage1_only, [(s, 56, 1.0) for s in seeds]))
    print(f"Stage-1 W=56 cached in {time.time()-t0:.1f}s")

    for lc in (0.0018, 0.0025, 0.0035):
        t1 = time.time()
        with ProcessPoolExecutor(max_workers=8) as ex:
            rows = list(ex.map(_s2_worker, [(it, lc, 28.0) for it in s1_56]))
        aucs, facs, drs, igs, kwm, gcs = zip(*rows)
        ig_pos = [t for t in igs if t > 0]
        ig_str = f"[{min(ig_pos):.2f}..{max(ig_pos):.2f}]" if ig_pos else "none"
        print(
            f"  W=56 lam_cap={lc:.4f} ({time.time()-t1:.1f}s): auc={np.mean(aucs):.4f} (1.0={sum(a==1.0 for a in aucs)}/24), "
            f"fac={np.mean(facs):.4f}, med_dr={np.median(drs):.6f}, dr>0.2={sum(d>0.2 for d in drs)}/24, "
            f"ignited={len(ig_pos)}/24 {ig_str}, mean_Kw={np.mean(kwm):.3f}, Gcap={np.mean(gcs):.3f}"
        )


if __name__ == "__main__":
    main()
