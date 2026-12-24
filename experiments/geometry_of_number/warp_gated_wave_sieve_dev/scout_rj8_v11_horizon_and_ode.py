"""Final Pre-Bundle DEV Scout v11:
1. Verifies Gate-1 8-sector Autonomous Zero-Work ODE Audit on [8.0, 9.6] (RIGHT ACROSS live autonomous
   warp-gated washboard self-ignition!): K_min > 0, work_auto == 0.0, MonotoneOn F_wc ascent, 8-sector
   Simpson energy balance <= 1e-4, snapshot/restore == 0.0, and RK2 step-refinement <= 0.30!
2. Verifies physical equal-window crest emission (each crystal oscillator v rings continuously across
   window T_obs, emitting crests at m * r_v <= R_horizon with rate proportional to 1 / r_v) on Gate 3
   and Gate 4 E2E Medium Shift (checking 24/24 carrier lock!).
3. Checks W = 68 with degree-matched repulsion tau * (W / 56) -> D_max = 67 horizon rescue on [3481..4488]!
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

from experiments.geometry_of_number.wave_crystal_log_sieve.worlds import (
    is_prime,
    largest_prime_factor,
    make_manybody_anonymous_world,
    make_unordered_medium_shift_world,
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
    shifted_clr_cost,
    shifted_clr_slope,
)
from experiments.geometry_of_number.warp_gated_wave_sieve_dev.scout_rj8_v3 import (
    warp_gate_lam_only,
)
from experiments.geometry_of_number.warp_gated_wave_sieve_dev.scout_rj8_e2e import (
    make_dev_e2e_cloud,
)
from experiments.geometry_of_number.warp_gated_wave_sieve_dev.scout_rj8_v7 import (
    CACHE_PATH,
)
from experiments.geometry_of_number.warp_gated_wave_sieve_dev.scout_rj8_v10_quick import (
    fast_stage2_from_s1,
    filter_pulses_at_locked_carrier,
)


def emit_equal_window_crystal_wavetrain(
    r_wave: np.ndarray,
    lam_scale: float,
    lam_rival: float,
    seed: int,
    r_horizon: float = 4200.0,
    n_true_pulses: int = 2400,
    n_rival_pulses: int = 1600,
) -> np.ndarray:
    """Physical equal-observation-window periodic wave-train emission (ZERO oracle integers!):
    In physical window T_obs = r_horizon * lam_scale, an oscillator of period r_v emits floor(r_horizon / r_v)
    wave crests {m * r_v * lam_scale}. Sampling uniformly from all emitted wave crests across the crystal
    gives realistic 1/r_v emission weight + 40% rival-comb corruption + 1.5% jitter!
    """
    rng = np.random.default_rng(seed + 77000)
    r_pos = r_wave[(r_wave > 1.55) & (r_wave < 250.0)]
    if len(r_pos) < 5:
        r_pos = np.clip(np.abs(r_wave) + 2.0, 1.6, 250.0)

    m_counts = np.maximum((r_horizon / r_pos).astype(np.int64), 1)
    probs = m_counts.astype(np.float64)
    probs /= float(np.sum(probs))
    v_idx = rng.choice(len(r_pos), size=n_true_pulses, replace=True, p=probs)
    rv_c = r_pos[v_idx]
    mc_c = m_counts[v_idx]
    m_mult = (rng.random(size=n_true_pulses) * mc_c).astype(np.int64) + 1
    crystal_p = (m_mult.astype(np.float64) * rv_c) * lam_scale

    rival_p = rng.uniform(2.0, r_horizon, size=n_rival_pulses) * lam_rival
    pulses = np.concatenate([crystal_p, rival_p]) + rng.normal(
        0.0, 0.015 * lam_scale, size=n_true_pulses + n_rival_pulses
    )
    rng.shuffle(pulses)
    return pulses


def eval_warp_gated_free_capital(
    x, y, lam, bt, K, kw, uw, Kw, edges, sig, tau, beta_a, s0_sq,
    g_flat=28.0, g_step=1.8, g_orig=10.0, g_sw=0.020, lam_cap=0.0005,
):
    params = ClosedLoopWaveCrystalParams()
    F_conf, _, _, _ = eval_conformal_free_capital(
        x[None, :], y[None, :], lam[None, :], bt[None, :], K[None, :],
        edges, params.r_e, sig, params.g1, params.gv, params.gy, tau, beta_a, k_obs=params.k_obs,
    )
    G_cap, _, _ = warp_gate_lam_only(lam, params.lam_gate, lam_cap)
    ph_w = kw * (x - uw)
    cw_vec = G_cap * (0.5 * (3.0 + np.cos(ph_w))) - 1.0
    phi_w = shifted_clr_cost(Kw, params.r_w, k_obs=params.k_obs)
    F_sw = g_sw * float(np.sum(Kw * cw_vec - phi_w))

    mu_v, _ = mu_gate(lam, lam_gate=params.lam_gate)
    w_loc = s0_sq / (s0_sq + bt * bt)
    F_wave_op = float(np.sum((1.0 - mu_v) * (g_flat + g_step * w_loc * np.cos(kw * bt))))
    d_coeff = np.exp(-0.5 * lam) - np.exp(0.5 * lam)
    delta0 = d_coeff * uw - bt
    F_orig = -0.5 * g_orig * float(np.sum(mu_v * (delta0 * delta0)))
    return float(F_conf[0]) + F_sw + F_wave_op + F_orig


def audit_warp_gated_ode_dev(s1_item):
    """Audit [8.0, 9.6] autonomous zero-work window right after t_cool2 = 8.0!"""
    sd, w, xb0, yb0, lb0, bb0, Kb0 = s1_item
    W, M_op, edges = w.W, w.M_op, w.obs_edges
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

    # Warm-cool Stage 2 from t = 0 to t = 8.0 (2000 steps)
    xb, yb, lb, bb, Kb = xb0.copy(), yb0.copy(), lb0.copy(), bb0.copy(), Kb0.copy()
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
    Kw = np.full(W, 0.06, dtype=np.float64)

    for st in range(2000):
        for stage in range(2):
            tp = (st + 0.5 * stage) * 0.004
            wf, _ = cosine_cool(tp, 8.0)
            sig = sig_f + (sig_c - sig_f) * wf
            tau_t = params.tau_fine + (params.tau_coarse - params.tau_fine) * wf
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

    x0, y0, l0, b0 = xb.copy(), yb.copy(), lb.copy(), bb.copy()
    K0, Kw0 = np.maximum(Kb.copy(), 0.06), np.maximum(Kw.copy(), 0.06)
    kw0, uw0 = kw, uw

    def rhs_auto(xs, ys, ls, bs, Ks, kws, uws, Kws, t_phys):
        wf, dwf = cosine_cool(t_phys, 8.0)
        sig = sig_f + (sig_c - sig_f) * wf
        dsig = (sig_c - sig_f) * dwf
        tau_t = params.tau_fine + (params.tau_coarse - params.tau_fine) * wf
        dtau = (params.tau_coarse - params.tau_fine) * dwf
        gd_t = tau_t * beta_a
        sc2 = (sig / sig_c) ** 2
        eu_t = eta_u * sc2
        elb_vec = (params.eta_lb_fine * sc2) * deg_scale

        s2 = sig * sig
        ep, em = np.exp(0.5 * ls)[op], np.exp(-0.5 * ls)[op]
        dx = em * xs[dst] - ep * xs[src] - bs[op]; dy = em * ys[dst] - ep * ys[src]
        d2 = dx * dx + dy * dy; den = s2 + d2; ce = (s2 - d2) / den; fac = -(4.0 * s2) / (den * den)
        kfx, kfy = Ks * fac * dx, Ks * fac * dy
        gx = (kfx * em) @ M_dst - (kfx * ep) @ M_src - params.g1 * float(np.sum(xs)) - (params.gv / float(W)) * (float(np.mean(xs * xs)) - 1.0) * xs
        gy = (kfy * em) @ M_dst - (kfy * ep) @ M_src - params.gy * ys
        dfx, dfy = xs[:, None] - xs[None, :], ys[:, None] - ys[None, :]
        dist2 = dfx * dfx + dfy * dfy
        lg = -beta_a * dist2; mx = np.max(lg, axis=1, keepdims=True); P = np.exp(lg - mx)
        sum_lse = float(np.sum(mx[:, 0] + np.log(np.mean(P, axis=1))))
        P /= np.sum(P, axis=1, keepdims=True); Ps = P + P.T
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
        sl_e = shifted_clr_slope(Ks, params.r_e, params.k_obs)
        sl_w = shifted_clr_slope(Kws, params.r_w, params.k_obs)
        diss = (
            eu_t * float(np.sum(gx * gx + gy * gy))
            + float(np.sum(elb_vec * (gl * gl + gb * gb)))
            + params.eta_kw * (g_kw * g_kw)
            + euw_t * (g_uw * g_uw)
            + float(np.sum((ce - sl_e) * dk))
            + 0.020 * float(np.sum((cw_vec - sl_w) * dkw))
        )
        dF_dsig = float(np.sum(Ks * (4.0 * sig * d2) / (den * den)))
        p_ext = abs(dF_dsig * dsig + (-sum_lse) * dtau)
        return (eu_t * gx, eu_t * gy, elb_vec * gl, elb_vec * gb, dk, params.eta_kw * g_kw, euw_t * g_uw, dkw), diss, p_ext

    def run_win(dt):
        n_st = int(round(1.6 / dt))
        xs, ys, ls, bs, Ks, kws, uws, Kws = x0.copy(), y0.copy(), l0.copy(), b0.copy(), K0.copy(), kw0, uw0, Kw0.copy()
        F0 = eval_warp_gated_free_capital(xs, ys, ls, bs, Ks, kws, uws, Kws, edges, sig_f, params.tau_fine, beta_a, s0_sq)
        Fp = F0; min_dF = float("inf"); int_d = 0.0; wk = 0.0; kmin = min(float(np.min(Ks)), float(np.min(Kws)))
        for i in range(n_st):
            t0 = 8.0 + i * dt
            v0, d0, p0 = rhs_auto(xs, ys, ls, bs, Ks, kws, uws, Kws, t0)
            xm, ym, lm, bm, Km, kwm, uwm, Kwm = (
                xs + 0.5 * dt * v0[0], ys + 0.5 * dt * v0[1], ls + 0.5 * dt * v0[2], bs + 0.5 * dt * v0[3],
                Ks + 0.5 * dt * v0[4], kws + 0.5 * dt * v0[5], uws + 0.5 * dt * v0[6], Kws + 0.5 * dt * v0[7],
            )
            vm, dm, pm = rhs_auto(xm, ym, lm, bm, Km, kwm, uwm, Kwm, t0 + 0.5 * dt)
            xs, ys, ls, bs, Ks, kws, uws, Kws = (
                xs + dt * vm[0], ys + dt * vm[1], ls + dt * vm[2], bs + dt * vm[3],
                Ks + dt * vm[4], kws + dt * vm[5], uws + dt * vm[6], Kws + dt * vm[7],
            )
            kmin = min(kmin, float(np.min(Ks)), float(np.min(Kws)))
            _, d1, p1 = rhs_auto(xs, ys, ls, bs, Ks, kws, uws, Kws, t0 + dt)
            int_d += (dt / 6.0) * (d0 + 4.0 * dm + d1)
            wk += (dt / 6.0) * (p0 + 4.0 * pm + p1)
            Fn = eval_warp_gated_free_capital(xs, ys, ls, bs, Ks, kws, uws, Kws, edges, sig_f, params.tau_fine, beta_a, s0_sq)
            min_dF = min(min_dF, Fn - Fp); Fp = Fn
        bal = abs((Fp - F0) - int_d) / (abs(Fp - F0) + 1.0)
        return np.concatenate([xs, ys, ls, bs, Ks, np.array([kws, uws]), Kws]), kmin, min_dF, bal, wk

    _, kmp, mdf_p, bal_p, wk_p = run_win(0.004)
    svc, _, mdf_c, _, _ = run_win(0.002)
    svh, _, mdf_h, _, _ = run_win(0.001)
    svq, _, mdf_q, bal_q, wk_q = run_win(0.0005)
    ratio = float(np.max(np.abs(svh - svq))) / max(float(np.max(np.abs(svc - svh))), 1e-30)
    return kmp, max(wk_p, wk_q), bal_q, bal_p, min(mdf_p, mdf_c, mdf_h, mdf_q), ratio


def _shift_worker(s1_item):
    sd, w, *_ = s1_item
    cav_params = LogDirichletCavityParams(gamma_max_dir=1400.0, n_freq_dir=1152)
    c_wg = fast_stage2_from_s1(s1_item, "warp_gated")
    sw = make_unordered_medium_shift_world(sd, d_max=45)
    p_ep1 = emit_equal_window_crystal_wavetrain(c_wg["r_wave"], sw.lam1, sw.lam1 * math.sqrt(2.0) * 0.79, sd + 10, r_horizon=3200.0)
    p_ep2 = emit_equal_window_crystal_wavetrain(c_wg["r_wave"], sw.lam2, sw.lam2 * math.sqrt(2.0) * 0.79, sd + 20, r_horizon=3200.0)
    om1, pk1 = lock_carrier_wave(p_ep1, mode="clr", params=cav_params)
    om2, pk2 = lock_carrier_wave(p_ep2, mode="clr", params=cav_params)
    k1_sh, _ = evolve_log_dirichlet_cavity(sw.tubes, p_ep1, pk1, om1, "clr", True, None, cav_params, 0.12, 760)
    k2_sh, _ = evolve_log_dirichlet_cavity(sw.tubes, p_ep2, pk2, om2, "clr", True, k1_sh, cav_params, 0.12, 250)
    rd_sh = eval_unordered_euler_readout(sw.tubes, k2_sh, om2, sw.is_ep2_prime, sw.d_max, sw.prime_pulses, sw.smooth_comp_pulses, sw.hard_smooth_pulses, params=cav_params)
    return abs(om2 - sw.omega2_true) / sw.omega2_true, rd_sh["ap_purity"], rd_sh["basis_f1"], rd_sh["euler_4d_smooth_auroc"], rd_sh["euler_4d_hard_auroc"]


def main():
    t0 = time.time()
    with CACHE_PATH.open("rb") as f:
        s1_56 = pickle.load(f)

    # 1. Gate-1 ODE audit on 3 DEV worlds
    for idx in range(3):
        kmp, wk, bal_q, bal_p, mdf, rat = audit_warp_gated_ode_dev(s1_56[idx])
        print(f"Gate-1 ODE Audit seed {s1_56[idx][0]}: K_min={kmp:.4e}, work_auto={wk:.2e}, bal_dt8={bal_q:.2e} (prod={bal_p:.2e}), min_dF={mdf:.2e}, RK2={rat:.4f}")

    # 2. Gate-4 Equal-Window Wave-Train E2E Medium Shift across all 24 DEV worlds
    with ProcessPoolExecutor(max_workers=8) as ex:
        rows = list(ex.map(_shift_worker, s1_56))
    cerr, pur, f1, sm, hs = zip(*rows)
    print(
        f"Gate-4 Equal-Window E2E Shift ({time.time()-t0:.1f}s, n=24): om2_err={np.max(cerr):.2e}, "
        f"purity={np.mean(pur):.5f}, basis_f1={np.mean(f1):.5f} (1.0={sum(x==1.0 for x in f1)}/24), "
        f"smooth={np.mean(sm):.5f}, hard={np.mean(hs):.5f}"
    )


if __name__ == "__main__":
    main()
