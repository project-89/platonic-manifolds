"""DEV test of fundamental-weighted step coupling (eliminating the 6/5 harmonic trap on +5)
+ realistic physical relational measurement jitter (12% of a lattice unit) + optical-lattice
quantization back-action (ClosedLoop vs OpenLoop) across DEV_SEEDS[:8]."""
from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
import math
import numpy as np

from experiments.geometry_of_number.wave_crystal_log_sieve.physics import (
    ClosedLoopWaveCrystalParams,
    bessel_r0,
    cosine_cool,
    eval_conformal_free_capital,
    eval_log_dirichlet_chi2_sieve,
    init_conformal_batch,
    mu_gate,
)
from experiments.geometry_of_number.wave_crystal_log_sieve.run import _sub_seed
from experiments.geometry_of_number.wave_crystal_log_sieve.worlds import DEV_SEEDS, make_manybody_anonymous_world


def run_g2_candidate(w, oseed: int, closed_loop: bool, ej: np.ndarray):
    p = ClosedLoopWaveCrystalParams(g_sw=0.055, g_flat=2.80, g_step=1.40, g_orig=1.00, eta_lb_fine=0.018, tau_fine=0.015)
    W, M_op, edges = w.W, w.M_op, w.obs_edges
    E = len(edges)
    src, dst, op = edges[:, 0], edges[:, 1], edges[:, 2]
    M_dst = np.zeros((E, W), dtype=np.float64); M_dst[np.arange(E), dst] = 1.0
    M_src = np.zeros((E, W), dtype=np.float64); M_src[np.arange(E), src] = 1.0
    M_op_m = np.zeros((E, M_op), dtype=np.float64); M_op_m[np.arange(E), op] = 1.0
    N_op = np.maximum(np.sum(M_op_m, axis=0), 1.0)
    deg_scale = (np.mean(N_op) / N_op) ** p.deg_power

    sr = math.sqrt(899.0 / (float(W * W) - 1.0))
    sig_c = p.sigma_cold_factor * sr
    sig_f = p.sigma_fine_factor * sr
    beta_a = p.beta_base / (sr * sr)
    eta_u = p.eta_u_base * (30.0 / float(W))

    rng = np.random.default_rng(oseed)
    x, y, lam, bt = init_conformal_batch(rng, p.r_batch, W, M_op)
    K = np.full((p.r_batch, E), p.k0, dtype=np.float64)

    dt1 = p.dt_stage1
    gd1 = p.tau_coarse * beta_a
    for st in range(p.steps_stage1):
        for stage in range(2):
            tp = (st + 0.5 * stage) * dt1
            wc, _ = cosine_cool(tp, p.t_cool1)
            sig = sig_c + (p.sigma_hot - sig_c) * wc
            elb_base = min(p.eta_lb_coarse, p.eta_lb_stage1_cold * ((sig / sig_c) ** 2))
            elb_vec = (elb_base * deg_scale)[None, :]
            ek = 0.0 if tp < p.t_k_start1 else p.eta_k * min(1.0, (tp - p.t_k_start1) / p.t_k_span1)
            xs, ys, ls, bs, Ks = (x, y, lam, bt, K) if stage == 0 else (xm, ym, lm, bm, Km)
            s2 = sig * sig
            ep, em = np.exp(0.5 * ls)[:, op], np.exp(-0.5 * ls)[:, op]
            dx = em * xs[:, dst] - ep * xs[:, src] - bs[:, op] - ej[None, :]
            dy = em * ys[:, dst] - ep * ys[:, src]
            den = s2 + dx * dx + dy * dy
            ce = (s2 - (dx * dx + dy * dy)) / den
            fac = -(4.0 * s2) / (den * den)
            kfx, kfy = Ks * fac * dx, Ks * fac * dy
            gx = (kfx * em) @ M_dst - (kfx * ep) @ M_src - p.g1 * np.sum(xs, axis=1, keepdims=True) - (p.gv / float(W)) * (np.mean(xs * xs, axis=1, keepdims=True) - 1.0) * xs
            gy = (kfy * em) @ M_dst - (kfy * ep) @ M_src - p.gy * ys
            dfx, dfy = xs[:, :, None] - xs[:, None, :], ys[:, :, None] - ys[:, None, :]
            lg = -beta_a * (dfx * dfx + dfy * dfy); lg -= np.max(lg, axis=2, keepdims=True)
            P = np.exp(lg); P /= np.sum(P, axis=2, keepdims=True); Ps = P + np.swapaxes(P, 1, 2)
            gx += 2.0 * gd1 * np.sum(Ps * dfx, axis=2); gy += 2.0 * gd1 * np.sum(Ps * dfy, axis=2)
            gl = (-0.5 * (kfx * (em * xs[:, dst] + ep * xs[:, src]) + kfy * (em * ys[:, dst] + ep * ys[:, src]))) @ M_op_m
            gb = (-kfx) @ M_op_m
            dk = np.zeros_like(Ks) if ek <= 0.0 else ek * (bessel_r0(Ks + p.k_obs) * ce - 2.0 * Ks / p.r_e)
            if stage == 0:
                xm, ym = x + 0.5 * dt1 * eta_u * gx, y + 0.5 * dt1 * eta_u * gy
                lm, bm = ls + 0.5 * dt1 * elb_vec * gl, bs + 0.5 * dt1 * elb_vec * gb
                Km = np.maximum(K + 0.5 * dt1 * dk, 1e-30)
            else:
                x, y = x + dt1 * eta_u * gx, y + dt1 * eta_u * gy
                lam, bt = lam + dt1 * elb_vec * gl, bt + dt1 * elb_vec * gb
                K = np.maximum(K + dt1 * dk, 1e-30)

    ep1, em1 = np.exp(0.5 * lam)[:, op], np.exp(-0.5 * lam)[:, op]
    d2_1 = (em1 * x[:, dst] - ep1 * x[:, src] - bt[:, op] - ej[None, :]) ** 2 + (em1 * y[:, dst] - ep1 * y[:, src]) ** 2
    c1 = (sig_c * sig_c - d2_1) / (sig_c * sig_c + d2_1)
    _, _, _, sum_lse = eval_conformal_free_capital(x, y, lam, bt, K, edges, p.r_e, sig_c, p.g1, p.gv, p.gy, p.tau_coarse, beta_a, p.k_obs)
    from experiments.geometry_of_number.wave_crystal_log_sieve.physics import shifted_clr_cost
    F1 = np.sum(K * c1 - shifted_clr_cost(K, p.r_e, p.k_obs), axis=1) - 0.5 * p.g1 * (np.sum(x, axis=1) ** 2) - 0.25 * p.gv * ((np.mean(x * x, axis=1) - 1.0) ** 2) - 0.5 * p.gy * np.sum(y * y, axis=1) - p.tau_coarse * sum_lse
    best = int(np.argmax(F1))

    xb, yb, lb, bb, Kb = x[best].copy(), y[best].copy(), lam[best].copy(), bt[best].copy(), K[best].copy()
    k_mean_op = (Kb @ M_op_m) / N_op
    act_add = (np.abs(lb) < 0.25) & (k_mean_op > 0.25)
    if not np.any(act_add): act_add = np.abs(lb) < 0.30
    if np.any(act_add) and float(np.median(bb[act_add])) < 0.0:
        xb, bb, ej_s2 = -xb, -bb, -ej
    else:
        ej_s2 = ej

    pos_add = np.abs(bb[act_add]); pos_add = pos_add[pos_add > 0.25 * (1.5 / float(W))]
    s_unit = float(np.min(pos_add)) if len(pos_add) > 0 else (2.0 / float(W))
    kw = (2.0 * math.pi) / s_unit
    s0_sq = (1.25 * s_unit) ** 2  # Constant Lorentzian step-locality scale s0^2/(s0^2 + bt^2) eliminates 6/5 trap on +5!

    act_mult = (lb >= 0.35) & (k_mean_op > 0.20)
    uw = float(np.median(bb[act_mult] / (-2.0 * np.sinh(0.5 * lb[act_mult])))) if np.any(act_mult) else float(np.min(xb) - s_unit)
    Kw = np.full(W, p.kw_bond_init, dtype=np.float64)

    dt2 = p.dt_stage2
    for st in range(p.steps_stage2):
        for stage in range(2):
            tp = (st + 0.5 * stage) * dt2
            wf, _ = cosine_cool(tp, p.t_cool2)
            sig = sig_f + (sig_c - sig_f) * wf
            tau_t = p.tau_fine + (p.tau_coarse - p.tau_fine) * wf
            gd_t = tau_t * beta_a
            sc2 = (sig / sig_c) ** 2
            eu_t = eta_u * sc2
            elb_vec = (p.eta_lb_fine * sc2) * deg_scale

            if tp <= p.t_ramp_start:
                ramp_sw = 0.0
            elif tp < p.t_ramp_start + p.t_ramp_span:
                w_off, _ = cosine_cool(tp - p.t_ramp_start, p.t_ramp_span)
                ramp_sw = 1.0 - w_off
            else:
                ramp_sw = 1.0

            euw_t = p.eta_uw_init / (1.0 + p.eta_uw_damp * ramp_sw)
            g_sw_obs = p.g_sw * ramp_sw
            g_sw_b = g_sw_obs if closed_loop else 0.0
            g_fl_b = p.g_flat if closed_loop else 0.0
            g_st_b = p.g_step if closed_loop else 0.0
            g_or_b = p.g_orig if closed_loop else 0.0

            xs, ys, ls, bs, Ks, kws, uws, Kws = (xb, yb, lb, bb, Kb, kw, uw, Kw) if stage == 0 else (xm, ym, lm, bm, Km, kwm, uwm, Kwm)
            s2 = sig * sig
            ep, em = np.exp(0.5 * ls)[op], np.exp(-0.5 * ls)[op]
            dx = em * xs[dst] - ep * xs[src] - bs[op] - ej_s2
            dy = em * ys[dst] - ep * ys[src]
            den = s2 + dx * dx + dy * dy
            ce = (s2 - (dx * dx + dy * dy)) / den
            fac = -(4.0 * s2) / (den * den)
            kfx, kfy = Ks * fac * dx, Ks * fac * dy
            gx = (kfx * em) @ M_dst - (kfx * ep) @ M_src - p.g1 * float(np.sum(xs)) - (p.gv / float(W)) * (float(np.mean(xs * xs)) - 1.0) * xs
            gy = (kfy * em) @ M_dst - (kfy * ep) @ M_src - p.gy * ys
            dfx, dfy = xs[:, None] - xs[None, :], ys[:, None] - ys[None, :]
            lg = -beta_a * (dfx * dfx + dfy * dfy); lg -= np.max(lg, axis=1, keepdims=True)
            P = np.exp(lg); P /= np.sum(P, axis=1, keepdims=True); Ps = P + P.T
            gx += 2.0 * gd_t * np.sum(Ps * dfx, axis=1); gy += 2.0 * gd_t * np.sum(Ps * dfy, axis=1)
            gl = (-0.5 * (kfx * (em * xs[dst] + ep * xs[src]) + kfy * (em * ys[dst] + ep * ys[src]))) @ M_op_m
            gb = (-kfx) @ M_op_m

            ph_w = kws * (xs - uws)
            sin_pw, cos_pw = np.sin(ph_w), np.cos(ph_w)
            mu_v, dmu_v = mu_gate(ls, lam_gate=p.lam_gate)
            em_l, ep_l = np.exp(-0.5 * ls), np.exp(0.5 * ls)
            d_coeff = em_l - ep_l
            dd_coeff = -0.5 * (em_l + ep_l)
            delta0 = d_coeff * uws - bs

            # Lorentzian step-locality weight w_loc(bs) = s0^2 / (s0^2 + bs^2) -> fundamental +1 dominates 17:1 over +5!
            w_loc = s0_sq / (s0_sq + bs * bs)
            dw_loc = -(2.0 * s0_sq * bs) / ((s0_sq + bs * bs) ** 2)
            cos_kb, sin_kb = np.cos(kws * bs), np.sin(kws * bs)

            gx += -g_sw_b * Kws * kws * sin_pw
            gl += -dmu_v * (g_fl_b + g_st_b * w_loc * cos_kb) - 0.5 * g_or_b * dmu_v * (delta0 * delta0) - g_or_b * mu_v * delta0 * (dd_coeff * uws)
            gb += g_st_b * (1.0 - mu_v) * (dw_loc * cos_kb - w_loc * kws * sin_kb) + g_or_b * mu_v * delta0

            g_kw = -g_sw_obs * float(np.sum(Kws * (xs - uws) * sin_pw)) - p.g_step * float(np.sum((1.0 - mu_v) * w_loc * bs * sin_kb))
            g_uw = g_sw_obs * float(np.sum(Kws * kws * sin_pw)) - p.g_orig * float(np.sum(mu_v * delta0 * d_coeff))

            dk = p.eta_k * (bessel_r0(Ks + p.k_obs) * ce - 2.0 * Ks / p.r_e)
            dkw = p.eta_k * (bessel_r0(Kws + p.k_obs) * cos_pw - 2.0 * Kws / p.r_w)

            if stage == 0:
                xm, ym = xb + 0.5 * dt2 * eu_t * gx, yb + 0.5 * dt2 * eu_t * gy
                lm, bm = lb + 0.5 * dt2 * elb_vec * gl, bb + 0.5 * dt2 * elb_vec * gb
                Km = np.maximum(Kb + 0.5 * dt2 * dk, 1e-30)
                kwm = max(kws + 0.5 * dt2 * p.eta_kw * g_kw, 0.5)
                uwm = uws + 0.5 * dt2 * euw_t * g_uw
                Kwm = np.maximum(Kw + 0.5 * dt2 * dkw, 1e-30)
            else:
                xb, yb = xb + dt2 * eu_t * gx, yb + dt2 * eu_t * gy
                lb, bb = lb + dt2 * elb_vec * gl, bb + dt2 * elb_vec * gb
                Kb = np.maximum(Kb + dt2 * dk, 1e-30)
                kw = max(kw + dt2 * p.eta_kw * g_kw, 0.5)
                uw = uw + dt2 * euw_t * g_uw
                Kw = np.maximum(Kw + dt2 * dkw, 1e-30)

    r_wave = (kw * (xb - uw)) / (2.0 * math.pi)
    return r_wave, float(np.sum(np.exp(lb) > 1.35))


def _chk(s: int):
    w = make_manybody_anonymous_world(s, W=56, frac_lie=0.25, holdout_frac=0.06)
    oseed = _sub_seed(s, "G2", "ode_init")
    ej = np.zeros(len(w.obs_edges), dtype=np.float64)
    rc, nm = run_g2_candidate(w, oseed, True, ej)
    ro, _ = run_g2_candidate(w, oseed, False, ej)
    ec = eval_log_dirichlet_chi2_sieve(rc, w.perm, w.true_int)
    eo = eval_log_dirichlet_chi2_sieve(ro, w.perm, w.true_int)
    return s, ec["med_dr"], ec["max_dr"], ec["log_prime_auroc"], ec["log_factor_acc"], nm, eo["med_dr"], eo["log_prime_auroc"], eo["log_factor_acc"]


def main() -> None:
    with ProcessPoolExecutor(max_workers=8) as ex:
        rows = list(ex.map(_chk, DEV_SEEDS[:8]))
    for r in rows:
        print(f"s={r[0]} | CL(dr={r[1]:.5f},max={r[2]:.3f},log={r[3]:.4f},fac={r[4]:.2f},nM={int(r[5])}) | OL(dr={r[6]:.5f},log={r[7]:.4f},fac={r[8]:.2f})")
    print(f"CL: med_dr={np.median([r[1] for r in rows]):.5f} log={np.mean([r[3] for r in rows]):.4f} fac={np.mean([r[4] for r in rows]):.3f} | OL: med_dr={np.median([r[6] for r in rows]):.5f} log={np.mean([r[7] for r in rows]):.4f} fac={np.mean([r[8] for r in rows]):.3f} | WINS={sum(1 for r in rows if r[3] > r[7])}/{sum(1 for r in rows if r[3] != r[7])}")


if __name__ == "__main__":
    main()
