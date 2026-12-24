"""DEV Scout v3 for Experiment R-J7:
1. Door 1: Adiabatic optical-lattice ramp AFTER repulsion relaxation (tau: 0.30 -> 0.003 over [0, 14],
   smooth wave turn-on over [14, 18], pure zero-work autonomous closed-loop Wave <-> Crystal co-evolution
   over [18, 26]) — ZERO post-hoc Schur matrix solver! Directly tests causal Wave -> Crystal back-action
   (ClosedLoop vs OpenLoop passive wave observer) + degree-balanced scaling protection + Repelled IRLS!
2. Door 2: Convergent half-plane (sigma = 1.55 > 1) Cascaded Euler-Product Wave Z_K(1.55 + i*gamma)
   on UNORDERED 300-resonator clouds (Carrier OFF!), testing collective 4-digit prime vs 53-smooth composite
   and hard-semiprime isolation WITHOUT trial division x_n / L_a!
"""
from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
import math
import time
from typing import Dict, Tuple
import numpy as np

from experiments.geometry_of_number.living_wave_sieve.worlds import (
    DEV_SEEDS,
    is_prime,
    make_manybody_anonymous_world,
    make_waveguide_device_world,
    prime_factors_le,
    smallest_prime_factor,
)
from experiments.geometry_of_number.living_wave_sieve.physics import (
    WaveguideSieveParams,
    airy_pos,
    airy_zero_dc,
    bessel_r0,
    cosine_cool,
    eval_conformal_free_capital,
    init_conformal_batch,
    lock_carrier_wave,
)
from experiments.geometry_of_number.wave_crystal_log_sieve_dev.scout_rj7_doors import (
    eval_log_dirichlet_chi2_sieve,
    mu_gate,
    solve_repelled_irls_oracle,
)


def run_closed_loop_v3(
    W: int,
    M_op: int,
    edges: np.ndarray,
    seed: int,
    closed_loop_backaction: bool = True,
    bond_mode: str = "clr",
) -> Tuple[np.ndarray, Dict[str, float]]:
    E = len(edges)
    src, dst, op = edges[:, 0], edges[:, 1], edges[:, 2]
    M_dst = np.zeros((E, W), dtype=np.float64); M_dst[np.arange(E), dst] = 1.0
    M_src = np.zeros((E, W), dtype=np.float64); M_src[np.arange(E), src] = 1.0
    M_op_m = np.zeros((E, M_op), dtype=np.float64); M_op_m[np.arange(E), op] = 1.0
    N_op = np.maximum(np.sum(M_op_m, axis=0), 1.0)
    deg_scale = np.sqrt(np.mean(N_op) / N_op)

    r_param = 5.0
    k_obs = 0.018
    sr = math.sqrt(899.0 / (float(W * W) - 1.0))
    sig_hot = 1.40
    sig_c = 0.28 * sr
    sig_f = 0.055 * sr
    beta_a = 350.0 / (sr * sr)
    eta_u = 0.10 * (30.0 / float(W))
    eta_lb_coarse = 0.11
    eta_lb_cold1 = 0.012
    eta_lb_fine = 0.008
    eta_k = 1.20
    decay_matched = (2.0 * eta_k) / r_param
    g1, gv, gy_c = 0.20, 8.0, 2.0
    tau_c, tau_f = 0.30, 0.0025  # Low cold repulsion so bonded crystal straightens before optical lattice locks!

    rng = np.random.default_rng(seed)
    r_batch = 14
    x, y, lam, bt = init_conformal_batch(rng, r_batch, W, M_op)
    K = np.full((r_batch, E), 0.40, dtype=np.float64)

    dt1 = 0.006
    gd1 = tau_c * beta_a
    for st in range(11500):
        for stage in range(2):
            tp = (st + 0.5 * stage) * dt1
            wc, _ = cosine_cool(tp, 34.0)
            sig = sig_c + (sig_hot - sig_c) * wc
            elb_base = min(eta_lb_coarse, eta_lb_cold1 * ((sig / sig_c) ** 2))
            elb_vec = (elb_base * deg_scale)[None, :]
            ek = 0.0 if tp < 34.0 else eta_k * min(1.0, (tp - 34.0) / 10.0)
            xs, ys, ls, bs, Ks = (x, y, lam, bt, K) if stage == 0 else (xm, ym, lm, bm, Km)
            s2 = sig * sig
            ep, em = np.exp(0.5 * ls)[:, op], np.exp(-0.5 * ls)[:, op]
            dx = em * xs[:, dst] - ep * xs[:, src] - bs[:, op]
            dy = em * ys[:, dst] - ep * ys[:, src]
            den = s2 + dx * dx + dy * dy
            ce = (s2 - (dx * dx + dy * dy)) / den
            fac = -(4.0 * s2) / (den * den)
            kfx, kfy = Ks * fac * dx, Ks * fac * dy
            gx = (kfx * em) @ M_dst - (kfx * ep) @ M_src - g1 * np.sum(xs, axis=1, keepdims=True) - (gv / float(W)) * (np.mean(xs * xs, axis=1, keepdims=True) - 1.0) * xs
            gy = (kfy * em) @ M_dst - (kfy * ep) @ M_src - gy_c * ys
            dfx, dfy = xs[:, :, None] - xs[:, None, :], ys[:, :, None] - ys[:, None, :]
            lg = -beta_a * (dfx * dfx + dfy * dfy); lg -= np.max(lg, axis=2, keepdims=True)
            P = np.exp(lg); P /= np.sum(P, axis=2, keepdims=True); Ps = P + np.swapaxes(P, 1, 2)
            gx += 2.0 * gd1 * np.sum(Ps * dfx, axis=2); gy += 2.0 * gd1 * np.sum(Ps * dfy, axis=2)
            gl = (-0.5 * (kfx * (em * xs[:, dst] + ep * xs[:, src]) + kfy * (em * ys[:, dst] + ep * ys[:, src]))) @ M_op_m
            gb = (-kfx) @ M_op_m
            if bond_mode == "frozen" or ek <= 0.0:
                dk = np.zeros_like(Ks)
            elif bond_mode == "simple_ac":
                dk = (ek / eta_k) * (eta_k * np.maximum(ce, 0.0) - decay_matched * Ks)
            else:
                dk = ek * (bessel_r0(Ks + k_obs) * ce - 2.0 * Ks / r_param)
            if stage == 0:
                xm, ym = x + 0.5 * dt1 * eta_u * gx, y + 0.5 * dt1 * eta_u * gy
                lm, bm = ls + 0.5 * dt1 * elb_vec * gl, bs + 0.5 * dt1 * elb_vec * gb
                Km = np.maximum(K + 0.5 * dt1 * dk, 1e-30)
            else:
                x, y = x + dt1 * eta_u * gx, y + dt1 * eta_u * gy
                lam, bt = lam + dt1 * elb_vec * gl, bt + dt1 * elb_vec * gb
                K = np.maximum(K + dt1 * dk, 1e-30)

    F1, c1, _, sum_lse = eval_conformal_free_capital(
        x, y, lam, bt, K, edges, r_param, sig_c, g1, gv, gy_c, tau_c, beta_a, k_obs=k_obs
    )
    if bond_mode == "clr":
        best = int(np.argmax(F1))
    else:
        w_arm = K if bond_mode != "frozen" else np.ones_like(K)
        best = int(np.argmax(np.sum(w_arm * c1, axis=1) - tau_c * sum_lse))

    xb = x[best].copy()
    yb = y[best].copy()
    lb = lam[best].copy()
    bb = bt[best].copy()
    Kb = K[best].copy()

    # Stage 2A ([0, 15.0]): Cool sig -> sig_f, tau -> tau_f, and soft-release g1/gv -> 0.01*g1/gv so bonded crystal straightens!
    dt2 = 0.005
    for st in range(3400):
        for stage in range(2):
            tp = (st + 0.5 * stage) * dt2
            wf, _ = cosine_cool(tp, 15.0)
            sig = sig_f + (sig_c - sig_f) * wf
            tau_t = tau_f + (tau_c - tau_f) * wf
            g1_t = g1 * (0.02 + 0.98 * wf)
            gv_t = gv * (0.02 + 0.98 * wf)
            gd_t = tau_t * beta_a
            sc2 = (sig / sig_c) ** 2
            eu_t = eta_u * sc2
            elb_vec = (eta_lb_fine * sc2) * deg_scale
            xs, ys, ls, bs, Ks = (xb, yb, lb, bb, Kb) if stage == 0 else (xm, ym, lm, bm, Km)
            s2 = sig * sig
            ep, em = np.exp(0.5 * ls)[op], np.exp(-0.5 * ls)[op]
            dx = em * xs[dst] - ep * xs[src] - bs[op]
            dy = em * ys[dst] - ep * ys[src]
            den = s2 + dx * dx + dy * dy
            ce = (s2 - (dx * dx + dy * dy)) / den
            fac = -(4.0 * s2) / (den * den)
            kfx, kfy = Ks * fac * dx, Ks * fac * dy
            gx = (kfx * em) @ M_dst - (kfx * ep) @ M_src - g1_t * float(np.sum(xs)) - (gv_t / float(W)) * (float(np.mean(xs * xs)) - 1.0) * xs
            gy = (kfy * em) @ M_dst - (kfy * ep) @ M_src - gy_c * ys
            dfx, dfy = xs[:, None] - xs[None, :], ys[:, None] - ys[None, :]
            lg = -beta_a * (dfx * dfx + dfy * dfy); lg -= np.max(lg, axis=1, keepdims=True)
            P = np.exp(lg); P /= np.sum(P, axis=1, keepdims=True); Ps = P + P.T
            gx += 2.0 * gd_t * np.sum(Ps * dfx, axis=1)
            gy += 2.0 * gd_t * np.sum(Ps * dfy, axis=1)
            gl = (-0.5 * (kfx * (em * xs[dst] + ep * xs[src]) + kfy * (em * ys[dst] + ep * ys[src]))) @ M_op_m
            gb = (-kfx) @ M_op_m
            if bond_mode == "frozen":
                dk = np.zeros_like(Ks)
            elif bond_mode == "simple_ac":
                dk = eta_k * np.maximum(ce, 0.0) - decay_matched * Ks
            else:
                dk = eta_k * (bessel_r0(Ks + k_obs) * ce - 2.0 * Ks / r_param)
            if stage == 0:
                xm, ym = xb + 0.5 * dt2 * eu_t * gx, yb + 0.5 * dt2 * eu_t * gy
                lm, bm = lb + 0.5 * dt2 * elb_vec * gl, bb + 0.5 * dt2 * elb_vec * gb
                Km = np.maximum(Kb + 0.5 * dt2 * dk, 1e-30)
            else:
                xb, yb = xb + dt2 * eu_t * gx, yb + dt2 * eu_t * gy
                lb, bb = lb + dt2 * elb_vec * gl, bb + dt2 * elb_vec * gb
                Kb = np.maximum(Kb + dt2 * dk, 1e-30)

    # Now lock carrier wave (kw, uw) onto the straightened crystal & ramp closed-loop optical lattice!
    k_mean_op = (Kb @ M_op_m) / N_op
    mu_init, _ = mu_gate(lb)
    act_add = (mu_init < 0.20) & (k_mean_op > 0.25)
    if not np.any(act_add):
        act_add = mu_init < 0.25
    if np.any(act_add) and float(np.median(bb[act_add])) < 0.0:
        xb = -xb
        bb = -bb

    pos_add = np.abs(bb[act_add])
    pos_add = pos_add[pos_add > 0.25 * (2.0 / float(W))]
    s_unit = float(np.min(pos_add)) if len(pos_add) > 0 else (3.46 / float(W))
    kw = (2.0 * math.pi) / s_unit

    act_mult = (mu_init >= 0.20) & (k_mean_op > 0.20)
    if np.any(act_mult):
        sh_m = -2.0 * np.sinh(0.5 * lb[act_mult])
        uw = float(np.median(bb[act_mult] / sh_m))
    else:
        uw = float(np.min(xb) - s_unit)
    Kw = np.full(W, 0.80, dtype=np.float64)

    # Stage 2B ([0, 12.0]): Smooth optical-lattice ramp over [0, 4.0], then pure zero-work autonomous Wave <-> Crystal [4.0, 12.0]!
    g_sw_target = 0.045 if closed_loop_backaction else 0.0
    g_step_target = 0.20 if closed_loop_backaction else 0.0
    g_orig_target = 3.00 if closed_loop_backaction else 0.0
    g_sw_obs, g_step_obs, g_orig_obs = 0.045, 0.20, 3.00
    r_w = 5.0
    sc2_f = (sig_f / sig_c) ** 2
    eu_f = eta_u * sc2_f
    elb_f = (eta_lb_fine * sc2_f) * deg_scale
    g1_f, gv_f, gd_f = 0.02 * g1, 0.02 * gv, tau_f * beta_a

    for st in range(2400):
        for stage in range(2):
            tp = (st + 0.5 * stage) * dt2
            w_ramp_off, _ = cosine_cool(tp, 4.0)
            ramp = 1.0 - w_ramp_off  # 0 -> 1 over [0, 4.0], identically 1.0 on [4.0, 12.0]!
            g_sw = g_sw_target * ramp
            g_step = g_step_target * ramp
            g_orig = g_orig_target * ramp
            ekw_t = 0.06 * sc2_f / max(kw * kw, 1.0)
            euw_t = 0.18 * sc2_f / max(kw * kw, 1.0)

            xs, ys, ls, bs, Ks, kws, uws, Kws = (
                (xb, yb, lb, bb, Kb, kw, uw, Kw) if stage == 0 else (xm, ym, lm, bm, Km, kwm, uwm, Kwm)
            )
            s2 = sig_f * sig_f
            ep, em = np.exp(0.5 * ls)[op], np.exp(-0.5 * ls)[op]
            dx = em * xs[dst] - ep * xs[src] - bs[op]
            dy = em * ys[dst] - ep * ys[src]
            den = s2 + dx * dx + dy * dy
            ce = (s2 - (dx * dx + dy * dy)) / den
            fac = -(4.0 * s2) / (den * den)
            kfx, kfy = Ks * fac * dx, Ks * fac * dy
            gx = (kfx * em) @ M_dst - (kfx * ep) @ M_src - g1_f * float(np.sum(xs)) - (gv_f / float(W)) * (float(np.mean(xs * xs)) - 1.0) * xs
            gy = (kfy * em) @ M_dst - (kfy * ep) @ M_src - gy_c * ys
            dfx, dfy = xs[:, None] - xs[None, :], ys[:, None] - ys[None, :]
            lg = -beta_a * (dfx * dfx + dfy * dfy); lg -= np.max(lg, axis=1, keepdims=True)
            P = np.exp(lg); P /= np.sum(P, axis=1, keepdims=True); Ps = P + P.T
            gx += 2.0 * gd_f * np.sum(Ps * dfx, axis=1)
            gy += 2.0 * gd_f * np.sum(Ps * dfy, axis=1)
            gl = (-0.5 * (kfx * (em * xs[dst] + ep * xs[src]) + kfy * (em * ys[dst] + ep * ys[src]))) @ M_op_m
            gb = (-kfx) @ M_op_m

            ph_w = kws * (xs - uws)
            sin_pw = np.sin(ph_w)
            cos_pw = np.cos(ph_w)
            mu_v, dmu_v = mu_gate(ls)
            em_l, ep_l = np.exp(-0.5 * ls), np.exp(0.5 * ls)
            d_coeff = em_l - ep_l
            dd_coeff = -0.5 * (em_l + ep_l)
            delta0 = d_coeff * uws - bs

            gx += -g_sw * Kws * kws * sin_pw
            gl += (
                -g_step * dmu_v * np.cos(kws * bs)
                - 0.5 * g_orig * dmu_v * (delta0 * delta0)
                - g_orig * mu_v * delta0 * (dd_coeff * uws)
            )
            gb += -g_step * (1.0 - mu_v) * kws * np.sin(kws * bs) + g_orig * mu_v * delta0

            g_kw = -g_sw_obs * float(np.sum(Kws * (xs - uws) * sin_pw)) - g_step_obs * float(np.sum((1.0 - mu_v) * bs * np.sin(kws * bs)))
            g_uw = g_sw_obs * float(np.sum(Kws * kws * sin_pw)) - g_orig_obs * float(np.sum(mu_v * delta0 * d_coeff))

            if bond_mode == "frozen":
                dk = np.zeros_like(Ks)
                dkw = np.zeros_like(Kws)
            elif bond_mode == "simple_ac":
                dk = eta_k * np.maximum(ce, 0.0) - decay_matched * Ks
                dkw = eta_k * np.maximum(cos_pw, 0.0) - (2.0 * eta_k / r_w) * Kws
            else:
                dk = eta_k * (bessel_r0(Ks + k_obs) * ce - 2.0 * Ks / r_param)
                dkw = eta_k * (bessel_r0(Kws + k_obs) * cos_pw - 2.0 * Kws / r_w)

            if stage == 0:
                xm, ym = xb + 0.5 * dt2 * eu_f * gx, yb + 0.5 * dt2 * eu_f * gy
                lm, bm = lb + 0.5 * dt2 * elb_f * gl, bb + 0.5 * dt2 * elb_f * gb
                Km = np.maximum(Kb + 0.5 * dt2 * dk, 1e-30)
                kwm = max(kws + 0.5 * dt2 * ekw_t * g_kw, 0.5)
                uwm = uws + 0.5 * dt2 * euw_t * g_uw
                Kwm = np.maximum(Kw + 0.5 * dt2 * dkw, 1e-30)
            else:
                xb, yb = xb + dt2 * eu_f * gx, yb + dt2 * eu_f * gy
                lb, bb = lb + dt2 * elb_f * gl, bb + dt2 * elb_f * gb
                Kb = np.maximum(Kb + dt2 * dk, 1e-30)
                kw = max(kw + dt2 * ekw_t * g_kw, 0.5)
                uw = uw + dt2 * euw_t * g_uw
                Kw = np.maximum(Kw + dt2 * dkw, 1e-30)

    r_wave = (kw * (xb - uw)) / (2.0 * math.pi)
    return r_wave, {"kw": kw, "uw": uw, "n_mult": float(np.sum(np.exp(lb) > 1.35))}


def test_door2_v3(seed: int) -> Dict[str, float]:
    """Convergent half-plane sigma = 1.55 > 1 Cascaded Euler-Product Wave Z_K(1.55 + i*gamma)
    on UNORDERED 300-resonator clouds (Carrier OFF!)."""
    w = make_waveguide_device_world(seed, d_max=53)
    rng = np.random.default_rng(seed + 909)
    perm_t = rng.permutation(len(w.tubes))
    tubes_u = w.tubes[perm_t]
    isp_u = w.is_prime_tube[perm_t]

    params = WaveguideSieveParams()
    w_est, kc = lock_carrier_wave(w.train_pulses, mode="clr", params=params)
    lam_est = (2.0 * math.pi) / w_est

    n_cav = len(tubes_u)
    r_est = np.maximum(tubes_u / lam_est, 1.2)
    u_cav = np.log(r_est)
    q_car = airy_pos(w_est * tubes_u, params.gamma_carrier)

    w_all = kc / max(float(np.sum(kc)), 1e-12)
    keep = w_all > (0.02 / len(w.train_pulses))
    p_act = w.train_pulses[keep]
    w_norm = w_all[keep]; w_norm /= float(np.sum(w_norm))
    th_sub = 2.0 * math.pi * (p_act[None, :] / tubes_u[:, None])
    inv_rho = np.minimum((2.0 * math.pi) / np.maximum(w_est * tubes_u, 1e-6), 1.0)
    c_pulse_raw = np.clip(((q_car[:, None] * airy_zero_dc(th_sub, params.gamma_sub)) @ w_norm) / np.maximum(inv_rho, 1e-3), -1.0, 1.0)

    sigma_d = 2.0
    gammas = np.linspace(0.0, 820.0, 768, dtype=np.float64)
    w_win = np.exp(-0.5 * ((gammas / (0.36 * 820.0)) ** 2)); w_win[0] *= 0.5; w_win /= float(np.sum(w_win))
    decay_u = np.exp(-sigma_d * u_cav); grow_u = np.exp(sigma_d * u_cav)
    ph_u = np.outer(gammas, u_cav); cos_ph, sin_ph = np.cos(ph_u), np.sin(ph_u)
    eta_cav = 0.125 * params.r_cav; dt = 0.12

    kv = np.full(n_cav, 0.80, dtype=np.float64)
    for _ in range(320):
        for st in range(2):
            ks = kv if st == 0 else km
            ap = 1.0 - np.exp(-params.alpha_abs * np.maximum(ks, 0.0))
            em_w = ap * q_car * decay_u
            psi_re = cos_ph @ em_w; psi_im = -sin_ph @ em_w
            psi2_re = psi_re * psi_re - psi_im * psi_im; psi2_im = 2.0 * psi_re * psi_im
            d_re, d_im = 1.0 - psi_re, -psi_im
            dn2 = np.maximum(d_re * d_re + d_im * d_im, 0.04)
            eb_re = (psi2_re * d_re + psi2_im * d_im) / dn2
            eb_im = (psi2_im * d_re - psi2_re * d_im) / dn2
            echo_c = np.clip(grow_u * ((w_win * eb_re) @ cos_ph - (w_win * eb_im) @ sin_ph), 0.0, 1.5)
            cv = np.clip(c_pulse_raw - 1.35 * q_car * echo_c, -1.0, 1.0)
            dk = eta_cav * (bessel_r0(ks + params.k_obs_seed) * cv - (2.0 * ks) / params.r_cav)
            if st == 0:
                km = np.maximum(kv + 0.5 * dt * dk, 0.0)
            else:
                kv = np.maximum(kv + dt * dk, 0.0)

    ap_star = 1.0 - np.exp(-params.alpha_abs * np.maximum(kv, 0.0))

    # Convergent half-plane sigma = 1.55 > 1 (zero Nyquist wrap e^{-1.55 * 25.13} = 1.2e-17!)
    # Gaussian spectral bandwidth sigma_gamma = 11000 => sigma_u = 9.1e-5 < 1/2808 = 3.56e-4!
    sig_e = 1.55
    g_e = np.arange(0.0, 28000.0, 0.35, dtype=np.float64)  # period 2*pi/0.35 = 17.95 > 2*7.94!
    w_e = np.exp(-0.5 * ((g_e / 10500.0) ** 2)); w_e[0] *= 0.5; w_e /= float(np.sum(w_e))
    s_e = sig_e + 1j * g_e

    z_prod = np.ones_like(s_e, dtype=np.complex128)
    z_lin = np.zeros_like(s_e, dtype=np.complex128)
    for a in range(n_cav):
        if ap_star[a] > 1e-3:
            term = ap_star[a] * np.exp(-s_e * u_cav[a])
            z_prod /= (1.0 - term)
            z_lin += term
    z_comp = z_prod - 1.0 - z_lin

    hard_smooth = np.array([n for n in range(1001, 2809) if (not is_prime(n)) and smallest_prime_factor(n) >= 17 and max(prime_factors_le(n, n)) <= 53], dtype=np.float64)
    hs_pulses = hard_smooth * w.lam0 + rng.normal(0.0, 0.015 * w.lam0, size=len(hard_smooth))

    def eval_echo(pulses_arr: np.ndarray) -> np.ndarray:
        u_t = np.log(np.maximum(pulses_arr / lam_est, 2.0))
        out = np.empty(len(u_t), dtype=np.float64)
        wz_re = w_e * z_comp.real
        wz_im = w_e * z_comp.imag
        # Chunked to keep memory tiny
        for i0 in range(0, len(u_t), 25):
            uc = u_t[i0:i0 + 25]
            ph = np.outer(g_e, uc)
            out[i0:i0 + 25] = np.exp(sig_e * uc) * (wz_re @ np.cos(ph) - wz_im @ np.sin(ph))
        return out

    ep_p = eval_echo(w.prime_pulses)
    ep_cg = eval_echo(w.cgen_pulses)
    ep_hs = eval_echo(hs_pulses)

    def auc_sil(p_ec, c_ec):
        ps, cs = -p_ec, -c_ec
        wins = sum(float(np.sum(p > cs)) + 0.5 * float(np.sum(p == cs)) for p in ps)
        return float(wins / (len(ps) * len(cs)))

    return {
        "seed": seed,
        "pur": float(np.sum(ap_star[isp_u]) / np.sum(ap_star)),
        "auc_4d_smooth": auc_sil(ep_p, ep_cg),
        "auc_4d_hard_smooth": auc_sil(ep_p, ep_hs),
        "med_echo_prime": float(np.median(ep_p)),
        "med_echo_hard": float(np.median(ep_hs)),
    }


def _d1_v3(seed: int) -> Dict[str, float]:
    # Test both 25% lies (direct R-J6 comparison) and 30% lies (harder stress regime!)
    w25 = make_manybody_anonymous_world(seed, W=56, frac_lie=0.25, holdout_frac=0.06)
    r_cl25, m25 = run_closed_loop_v3(w25.W, w25.M_op, w25.obs_edges, seed + 101, True, "clr")
    r_ol25, _ = run_closed_loop_v3(w25.W, w25.M_op, w25.obs_edges, seed + 101, False, "clr")
    ev_cl25 = eval_log_dirichlet_chi2_sieve(r_cl25, w25.perm, w25.true_int)
    ev_ol25 = eval_log_dirichlet_chi2_sieve(r_ol25, w25.perm, w25.true_int)

    w30 = make_manybody_anonymous_world(seed, W=60, frac_lie=0.30, holdout_frac=0.06)
    r_cl30, m30 = run_closed_loop_v3(w30.W, w30.M_op, w30.obs_edges, seed + 202, True, "clr")
    r_ol30, _ = run_closed_loop_v3(w30.W, w30.M_op, w30.obs_edges, seed + 202, False, "clr")
    r_rep30 = solve_repelled_irls_oracle(w30.W, w30.M_op, w30.obs_edges, seed + 202)
    ev_cl30 = eval_log_dirichlet_chi2_sieve(r_cl30, w30.perm, w30.true_int)
    ev_ol30 = eval_log_dirichlet_chi2_sieve(r_ol30, w30.perm, w30.true_int)
    ev_rep30 = eval_log_dirichlet_chi2_sieve(r_rep30, w30.perm, w30.true_int)
    return {
        "seed": seed,
        "cl25_dr": ev_cl25["med_dr"], "cl25_log": ev_cl25["log_prime_auroc"], "cl25_fac": ev_cl25["log_factor_acc"], "nM25": m25["n_mult"],
        "ol25_dr": ev_ol25["med_dr"], "ol25_log": ev_ol25["log_prime_auroc"],
        "cl30_dr": ev_cl30["med_dr"], "cl30_log": ev_cl30["log_prime_auroc"], "cl30_fac": ev_cl30["log_factor_acc"], "nM30": m30["n_mult"],
        "ol30_dr": ev_ol30["med_dr"], "ol30_log": ev_ol30["log_prime_auroc"],
        "rep30_dr": ev_rep30["med_dr"], "rep30_log": ev_rep30["log_prime_auroc"],
    }


def main() -> None:
    t0 = time.time()
    seeds = DEV_SEEDS[:8]
    with ProcessPoolExecutor(max_workers=8) as ex:
        d1 = list(ex.map(_d1_v3, seeds))
        d2 = list(ex.map(test_door2_v3, seeds))

    print("=== DOOR 1 V3: ADIABATIC CLOSED-LOOP WAVE <-> CRYSTAL (ZERO SCHUR SOLVER, LOG CHI^2 SIEVE) ===")
    for r in d1:
        print(
            f"s={r['seed']} | [25%] CL(dr={r['cl25_dr']:.5f},logAUC={r['cl25_log']:.4f},fac={r['cl25_fac']:.2f},nM={int(r['nM25'])}) "
            f"vs OL(dr={r['ol25_dr']:.5f},logAUC={r['ol25_log']:.4f}) | "
            f"[30%] CL(dr={r['cl30_dr']:.5f},logAUC={r['cl30_log']:.4f},fac={r['cl30_fac']:.2f},nM={int(r['nM30'])}) "
            f"vs OL(dr={r['ol30_dr']:.5f},logAUC={r['ol30_log']:.4f}) vs RepIRLS(dr={r['rep30_dr']:.3f},logAUC={r['rep30_log']:.4f})"
        )
    print(
        f"MEANS [25%]: CL logAUC={np.mean([r['cl25_log'] for r in d1]):.4f} (med_dr={np.median([r['cl25_dr'] for r in d1]):.5f}) "
        f"vs OL logAUC={np.mean([r['ol25_log'] for r in d1]):.4f} (med_dr={np.median([r['ol25_dr'] for r in d1]):.5f})"
    )
    print(
        f"MEANS [30%]: CL logAUC={np.mean([r['cl30_log'] for r in d1]):.4f} (med_dr={np.median([r['cl30_dr'] for r in d1]):.5f}) "
        f"vs OL logAUC={np.mean([r['ol30_log'] for r in d1]):.4f} (med_dr={np.median([r['ol30_dr'] for r in d1]):.5f}) "
        f"vs RepIRLS={np.mean([r['rep30_log'] for r in d1]):.4f}"
    )

    print("\n=== DOOR 2 V3: CONVERGENT HALF-PLANE (sigma=1.55) 4-DIGIT EULER-PRODUCT WAVE SIEVE (ZERO TRIAL DIVISION!) ===")
    for r in d2:
        print(
            f"s={r['seed']} | pur={r['pur']:.4f} | 4d_Smooth_AUC={r['auc_4d_smooth']:.4f} "
            f"4d_HardSemiprime_AUC={r['auc_4d_hard_smooth']:.4f} | medEcho(prime={r['med_echo_prime']:.4f}, hardComp={r['med_echo_hard']:.4f})"
        )
    print(f"Elapsed: {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
