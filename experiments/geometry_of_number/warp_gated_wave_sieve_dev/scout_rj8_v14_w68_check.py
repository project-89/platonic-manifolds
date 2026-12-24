"""80-Second Check v14: W = 68 Anonymous Crystal with Proper Size-Scaled Repulsion tau * (W / 56)
driving the Unordered 360-Resonator D_max = 67 Cloud to rescue [3481..4488] (59/61/67 semiprimes)!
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
    is_prime,
    largest_prime_factor,
    make_manybody_anonymous_world,
    smallest_prime_factor,
)
from experiments.geometry_of_number.wave_crystal_log_sieve.physics import (
    ClosedLoopWaveCrystalParams,
    LogDirichletCavityParams,
    bessel_r0,
    cosine_cool,
    eval_conformal_free_capital,
    eval_log_dirichlet_chi2_sieve,
    eval_unordered_euler_readout,
    evolve_log_dirichlet_cavity,
    init_conformal_batch,
    lock_carrier_wave,
    mu_gate,
)
from experiments.geometry_of_number.warp_gated_wave_sieve_dev.scout_rj8_v3 import warp_gate_lam_only
from experiments.geometry_of_number.warp_gated_wave_sieve_dev.scout_rj8_e2e import make_dev_e2e_cloud
from experiments.geometry_of_number.warp_gated_wave_sieve_dev.scout_rj8_v9_e2e_check import emit_physical_crystal_wavetrain
from experiments.geometry_of_number.warp_gated_wave_sieve_dev.scout_rj8_v10_quick import filter_pulses_at_locked_carrier


def settle_w68_proper(sd: int):
    W = 68
    w = make_manybody_anonymous_world(sd, W=W)
    edges, M_op = w.obs_edges, w.M_op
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
    scale_w = float(W) / 56.0
    # Because P_ij ~ 1/W inside InfoNCE mean, tau must scale by +(W / 56) (or 1.0) — NOT (56 / W)^2!
    tau_c_w = params.tau_coarse * (scale_w ** 0.5)
    tau_f_w = params.tau_fine * (scale_w ** 0.5)
    eta_u = params.eta_u_base * (30.0 / float(W))

    r_batch = 48
    rng = np.random.default_rng(sd)
    x, y, lam, bt = init_conformal_batch(rng, r_batch, W, M_op)
    K = np.full((r_batch, E), params.k0, dtype=np.float64)

    dt1 = params.dt_stage1
    gd1 = tau_c_w * beta_a
    t_cool1 = params.t_cool1 * (scale_w ** 1.5)
    t_k_start1 = params.t_k_start1 * (scale_w ** 1.5)
    t_k_span1 = params.t_k_span1 * scale_w
    steps_s1 = int(round(params.steps_stage1 * (scale_w ** 1.5)))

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
            gx = (kfx * em) @ M_dst - (kfx * ep) @ M_src - params.g1 * np.sum(xs, axis=1, keepdims=True) - (params.gv / float(W)) * (np.mean(xs * xs, axis=1, keepdims=True) - 1.0) * xs
            gy = (kfy * em) @ M_dst - (kfy * ep) @ M_src - params.gy * ys
            dfx, dfy = xs[:, :, None] - xs[:, None, :], ys[:, :, None] - ys[:, None, :]
            lg = -beta_a * (dfx * dfx + dfy * dfy); lg -= np.max(lg, axis=2, keepdims=True)
            P = np.exp(lg); P /= np.sum(P, axis=2, keepdims=True); Ps = P + np.swapaxes(P, 1, 2)
            gx += 2.0 * gd1 * np.sum(Ps * dfx, axis=2); gy += 2.0 * gd1 * np.sum(Ps * dfy, axis=2)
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
        tau_c_w, beta_a, k_obs=params.k_obs,
    )
    best = int(np.argmax(F1))
    xb, yb, lb, bb, Kb = x[best].copy(), y[best].copy(), lam[best].copy(), bt[best].copy(), K[best].copy()

    k_mean_op = (Kb @ M_op_m) / N_op
    act_add = (np.abs(lb) < 0.25) & (k_mean_op > 0.25)
    if not np.any(act_add):
        act_add = np.abs(lb) < 0.30
    if np.any(act_add) and float(np.median(bb[act_add])) < 0.0:
        xb, bb = -xb, -bb
    pos_add = np.abs(bb[act_add]); pos_add = pos_add[pos_add > 0.25 * (1.5 / float(W))]
    s_unit = float(np.min(pos_add)) if len(pos_add) > 0 else (2.0 / float(W))
    kw = (2.0 * math.pi) / s_unit
    s0_sq = (1.25 * s_unit) ** 2
    act_mult = (lb >= 0.35) & (k_mean_op > 0.20)
    uw = float(np.median(bb[act_mult] / (-2.0 * np.sinh(0.5 * lb[act_mult])))) if np.any(act_mult) else float(np.min(xb) - s_unit)
    Kw = np.full(W, 0.02, dtype=np.float64)

    dt2 = params.dt_stage2
    t_cool2 = 8.0 * scale_w
    steps_s2 = int(round((34.0 * scale_w) / dt2))
    for st in range(steps_s2):
        for stage in range(2):
            tp = (st + 0.5 * stage) * dt2
            wf, _ = cosine_cool(tp, t_cool2)
            sig = sig_f + (sig_c - sig_f) * wf
            tau_t = tau_f_w + (tau_c_w - tau_f_w) * wf
            gd_t = tau_t * beta_a
            sc2 = (sig / sig_c) ** 2
            eu_t = eta_u * sc2
            elb_vec = (params.eta_lb_fine * sc2) * deg_scale
            xs, ys, ls, bs, Ks, kws, uws, Kws = (xb, yb, lb, bb, Kb, kw, uw, Kw) if stage == 0 else (xm, ym, lm, bm, Km, kwm, uwm, Kwm)
            s2 = sig * sig
            ep, em = np.exp(0.5 * ls)[op], np.exp(-0.5 * ls)[op]
            dx = em * xs[dst] - ep * xs[src] - bs[op]; dy = em * ys[dst] - ep * ys[src]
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
            cos_kb = np.cos(kws * bs); sin_kb = np.sin(kws * bs)
            G_cap, _, dG_dl = warp_gate_lam_only(ls, params.lam_gate, 0.0005)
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
    sv68 = eval_log_dirichlet_chi2_sieve(r_wave, w.perm, w.true_int, n_start=35)
    cp = LogDirichletCavityParams(gamma_max_dir=1400.0, n_freq_dir=1152)
    b59_c = np.array([n for n in range(3481, 4489) if (not is_prime(n)) and smallest_prime_factor(n) >= 59 and largest_prime_factor(n) <= 67], dtype=np.float64)
    b59_p = np.array([n for n in range(3481, 4489) if is_prime(n)][:80], dtype=np.float64)
    b71_c = np.array([n for n in range(5041, 6500) if (not is_prime(n)) and smallest_prime_factor(n) >= 71], dtype=np.float64)
    b71_p = np.array([n for n in range(5041, 6500) if is_prime(n)][:80], dtype=np.float64)

    l67, _, lr67, t67, ip67, _ = make_dev_e2e_cloud(sd, d_max=67, n_defects=294)
    om67, _ = lock_carrier_wave(t67, "clr", cp)
    p67 = emit_physical_crystal_wavetrain(r_wave, (2.0 * np.pi) / om67, lr67, sd, r_horizon=5500.0)
    pk67 = filter_pulses_at_locked_carrier(p67, om67, cp)
    k67, _ = evolve_log_dirichlet_cavity(t67, p67, pk67, om67, "clr", True, None, cp)
    r67 = eval_unordered_euler_readout(t67, k67, om67, ip67, 67, b59_p * l67, b59_c * l67, b59_c * l67, b71_c * l67, b71_p * l67, cp)
    return sv68["log_prime_auroc"], sv68["med_dr"], r67["ap_purity"], r67["basis_f1"], r67["euler_4d_hard_auroc"], r67["rough_horizon_auroc"]


def main():
    t0 = time.time()
    with ProcessPoolExecutor(max_workers=8) as ex:
        rows = list(ex.map(settle_w68_proper, list(range(1200001, 1200017))))
    auc68, dr68, pur67, f1_67, a67, h71 = zip(*rows)
    print(f"W=68 Proper Scaling ({time.time()-t0:.1f}s, n=16): crystal_auc={np.mean(auc68):.4f} (1.0={sum(x==1.0 for x in auc68)}/16, med_dr={np.median(dr68):.6f}, dr>0.2={sum(x>0.2 for x in dr68)}/16)")
    print(f"  D67 E2E: pur={np.mean(pur67):.5f}, f1={np.mean(f1_67):.5f} (1.0={sum(x==1.0 for x in f1_67)}/16), [3481..4488] AUROC={np.mean(a67):.5f}, [5041..6499] (>67-rough)={np.mean(h71):.5f}")


if __name__ == "__main__":
    main()
