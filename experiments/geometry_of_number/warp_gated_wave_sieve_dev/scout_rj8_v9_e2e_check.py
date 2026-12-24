"""Fast DEV Scout v9: Verifying Physical Multi-Cycle Crystal Wave-Train E2E Coupling,
W=68 Invariant Repulsion Scaling, and Gate-1 Live Washboard-Ignition ODE Ascent Audit!

Strictly uses DEV seeds < 1300000.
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
    evolve_spatial_cascade_baseline,
    init_conformal_batch,
    lock_carrier_wave,
    mu_gate,
    settle_closed_loop_wave_crystal,
    shifted_clr_cost,
    shifted_clr_slope,
    solve_repelled_irls_oracle,
)
from experiments.geometry_of_number.warp_gated_wave_sieve_dev.scout_rj8_v3 import (
    warp_gate_lam_only,
)
from experiments.geometry_of_number.warp_gated_wave_sieve_dev.scout_rj8_e2e import (
    make_dev_e2e_cloud,
)
from experiments.geometry_of_number.warp_gated_wave_sieve_dev.scout_rj8_v7 import (
    CACHE_PATH,
    run_stage2_v7,
)


def emit_physical_crystal_wavetrain(
    r_wave: np.ndarray,
    lam_est_cloud: float,
    lam_rival: float,
    seed: int,
    r_horizon: float = 4200.0,
    n_true_pulses: int = 2400,
    n_rival_pulses: int = 1600,
) -> np.ndarray:
    """Physical periodic wave-train emission from settled crystal oscillators (ZERO oracle integers!):

    Each settled crystal oscillator v with positive wave period r_v > 1.5 naturally rings at its own
    periodic overtone train {m * r_v : m = 1, 2, ... up to r_horizon}, converted to physical medium
    pulses P = m * r_v * lam_est_cloud (+ 1.5% jitter) and mixed with 40% rival-comb decoy pulses!
    If r_v is non-integer (warped open-loop, repelled IRLS, or +0.5 ridge stall), m * r_v dephases
    rapidly across m and fails to drive resonant cavity modes!
    """
    rng = np.random.default_rng(seed + 77000)
    r_pos = r_wave[(r_wave > 1.55) & (r_wave < 250.0)]
    if len(r_pos) < 5:
        r_pos = np.clip(np.abs(r_wave) + 2.0, 1.6, 250.0)

    # Sample crystal oscillators & physical cycle counts m >= 1 uniformly up to r_horizon
    v_idx = rng.integers(0, len(r_pos), size=n_true_pulses)
    rv_chosen = r_pos[v_idx]
    m_max = np.maximum((r_horizon / rv_chosen).astype(np.int64), 1)
    m_mult = np.array([int(rng.integers(1, int(mm) + 1)) for mm in m_max], dtype=np.float64)
    crystal_pulses = (m_mult * rv_chosen) * lam_est_cloud

    rival_pulses = rng.uniform(2.0, r_horizon, size=n_rival_pulses) * lam_rival
    pulses = np.concatenate([crystal_pulses, rival_pulses]) + rng.normal(
        0.0, 0.015 * lam_est_cloud, size=n_true_pulses + n_rival_pulses
    )
    rng.shuffle(pulses)
    return pulses


def eval_cavity_euler_on_graph(
    tubes: np.ndarray,
    kv: np.ndarray,
    omega_est: float,
    r_wave: np.ndarray,
    perm: np.ndarray,
    n_start: int,
    params: LogDirichletCavityParams,
) -> float:
    """Classify Organ 1's unseen graph vertices [n_start..W] (coprime to 6) using Organ 2's settled
    unordered resonator cloud Euler-product composite wave at graph-scale bandwidth gamma_max = 450!"""
    W = len(r_wave)
    lam_est = (2.0 * math.pi) / omega_est
    ap = 1.0 - np.exp(-params.alpha_abs * np.maximum(kv, 0.0))
    u_cav = np.log(np.maximum(tubes / lam_est, 1.2))

    sig_g = 1.55
    g_g = np.linspace(0.0, 450.0, 512, dtype=np.float64)
    w_g = np.exp(-0.5 * ((g_g / 185.0) ** 2))
    w_g[0] *= 0.5
    w_g /= float(np.sum(w_g))
    s_g = sig_g + 1j * g_g

    z_prod = np.ones_like(s_g, dtype=np.complex128)
    z_lin = np.zeros_like(s_g, dtype=np.complex128)
    for a in range(len(tubes)):
        if ap[a] > 1e-3:
            term = ap[a] * np.exp(-s_g * u_cav[a])
            z_prod /= (1.0 - term)
            z_lin += term
    z_comp = z_prod - 1.0 - z_lin
    wz_re, wz_im = w_g * z_comp.real, w_g * z_comp.imag

    p_sc, c_sc = [], []
    for nv in range(n_start, W + 1):
        if math.gcd(nv, 6) != 1:
            continue
        rv = float(r_wave[int(perm[nv - 1])])
        if rv <= 1.2:
            sil = -10.0
        else:
            uv = math.log(rv)
            echo = math.exp(sig_g * uv) * float(wz_re @ np.cos(g_g * uv) - wz_im @ np.sin(g_g * uv))
            sil = -echo
        if is_prime(nv):
            p_sc.append(sil)
        else:
            c_sc.append(sil)
    pa, ca = np.array(p_sc), np.array(c_sc)
    wins = sum(float(np.sum(p > ca)) + 0.5 * float(np.sum(p == ca)) for p in pa)
    return float(wins / max(1, len(pa) * len(ca)))


def settle_w68_invariant(sd: int):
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
    sr56 = math.sqrt(899.0 / (56.0 * 56.0 - 1.0))
    sig_c = params.sigma_cold_factor * sr
    sig_f = params.sigma_fine_factor * sr
    beta_a = params.beta_base / (sr * sr)
    # Keep gd1 = tau_coarse * beta_a W-invariant relative to W=56!
    tau_c_w = params.tau_coarse * ((sr / sr56) ** 2)
    tau_f_w = params.tau_fine * ((sr / sr56) ** 2)
    eta_u = params.eta_u_base * (30.0 / float(W))
    scale_w = float(W) / 56.0

    r_batch = 32
    rng = np.random.default_rng(sd)
    x, y, lam, bt = init_conformal_batch(rng, r_batch, W, M_op)
    K = np.full((r_batch, E), params.k0, dtype=np.float64)

    dt1 = params.dt_stage1
    gd1 = tau_c_w * beta_a
    t_cool1 = params.t_cool1 * scale_w
    t_k_start1 = params.t_k_start1 * scale_w
    t_k_span1 = params.t_k_span1 * scale_w
    steps_s1 = int(round(params.steps_stage1 * scale_w))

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
        tau_c_w, beta_a, k_obs=params.k_obs,
    )
    best = int(np.argmax(F1))
    s1_item = (sd, w, x[best].copy(), y[best].copy(), lam[best].copy(), bt[best].copy(), K[best].copy())
    # Run Stage 2 with matched tau_f_w / tau_c_w
    xb, yb, lb, bb, Kb = s1_item[2], s1_item[3], s1_item[4], s1_item[5], s1_item[6]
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
    Kw = np.full(W, 0.02, dtype=np.float64)

    dt2 = params.dt_stage2
    t_cool2 = 8.0 * scale_w
    steps_s2 = int(round((30.0 * scale_w) / dt2))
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
            dx = em * xs[dst] - ep * xs[src] - bs[op]
            dy = em * ys[dst] - ep * ys[src]
            den = s2 + dx * dx + dy * dy
            ce = (s2 - (dx * dx + dy * dy)) / den
            fac = -(4.0 * s2) / (den * den)
            kfx, kfy = Ks * fac * dx, Ks * fac * dy
            gx = (kfx * em) @ M_dst - (kfx * ep) @ M_src - params.g1 * float(np.sum(xs)) - (params.gv / float(W)) * (float(np.mean(xs * xs)) - 1.0) * xs
            gy = (kfy * em) @ M_dst - (kfy * ep) @ M_src - params.gy * ys
            dfx, dfy = xs[:, None] - xs[None, :], ys[:, None] - ys[None, :]
            lg = -beta_a * (dfx * dfx + dfy * dfy)
            lg -= np.max(lg, axis=1, keepdims=True)
            P = np.exp(lg); P /= np.sum(P, axis=1, keepdims=True); Ps = P + P.T
            gx += 2.0 * gd_t * np.sum(Ps * dfx, axis=1)
            gy += 2.0 * gd_t * np.sum(Ps * dfy, axis=1)
            gl = (-0.5 * (kfx * (em * xs[dst] + ep * xs[src]) + kfy * (em * ys[dst] + ep * ys[src]))) @ M_op_m
            gb = (-kfx) @ M_op_m
            ph_w = kws * (xs - uws); sin_pw = np.sin(ph_w); cos_pw = np.cos(ph_w)
            mu_v, dmu_v = mu_gate(ls, lam_gate=params.lam_gate)
            em_l, ep_l = np.exp(-0.5 * ls), np.exp(0.5 * ls)
            d_coeff = em_l - ep_l; dd_coeff = -0.5 * (em_l + ep_l); delta0 = d_coeff * uws - bs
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
    return w, r_wave


def _e2e_worker(s1_item):
    sd, w, xb0, yb0, lb0, bb0, Kb0 = s1_item
    cav_params = LogDirichletCavityParams(gamma_max_dir=1400.0, n_freq_dir=1152)
    p4d = np.array([n for n in range(1001, 2809) if is_prime(n)][:80], dtype=np.float64)
    sm4d = np.array([n for n in range(1001, 2809) if (not is_prime(n)) and largest_prime_factor(n) <= 53][:100], dtype=np.float64)
    hs4d = np.array([n for n in range(1001, 2809) if (not is_prime(n)) and smallest_prime_factor(n) >= 17 and largest_prime_factor(n) <= 53], dtype=np.float64)
    b59_comp = np.array([n for n in range(3481, 4489) if (not is_prime(n)) and smallest_prime_factor(n) >= 59 and largest_prime_factor(n) <= 67], dtype=np.float64)
    b59_prime = np.array([n for n in range(3481, 4489) if is_prime(n)][:60], dtype=np.float64)
    b71_rough = np.array([n for n in range(5041, 6500) if (not is_prime(n)) and smallest_prime_factor(n) >= 71], dtype=np.float64)
    b71_prime = np.array([n for n in range(5041, 6500) if is_prime(n)][:60], dtype=np.float64)

    # Settle Warp-Gated Stage 2 quickly from cached Stage 1
    # Reconstruct r_wave for Warp-Gated
    # Also compare Open-Loop and Repelled IRLS end-to-end!
    from experiments.geometry_of_number.warp_gated_wave_sieve_dev.scout_rj8_v8_full_dev import settle_warp_gated_candidate
    c_wg = settle_warp_gated_candidate(56, w.M_op, w.obs_edges, sd)
    c_irls = solve_repelled_irls_oracle(56, w.M_op, w.obs_edges, sd)

    lam0, om_true, lam_riv, tubes53, isp53, _ = make_dev_e2e_cloud(sd, d_max=53, n_defects=248)
    om_cloud, _ = lock_carrier_wave(tubes53, mode="clr", params=cav_params)
    lam_est_cloud = (2.0 * math.pi) / om_cloud

    pulses_wg = emit_physical_crystal_wavetrain(c_wg["r_wave"], lam_est_cloud, lam_riv, sd, r_horizon=4200.0)
    om_p, pk_wg = lock_carrier_wave(pulses_wg, mode="clr", params=cav_params)
    kv_wg, _ = evolve_log_dirichlet_cavity(tubes53, pulses_wg, pk_wg, om_p, mode="clr", params=cav_params)
    rd53 = eval_unordered_euler_readout(
        tubes53, kv_wg, om_p, isp53, 53,
        p4d * lam0, sm4d * lam0, hs4d * lam0,
        b59_comp * lam0, b59_prime * lam0,
        params=cav_params,
    )
    gp_wg = eval_cavity_euler_on_graph(tubes53, kv_wg, om_p, c_wg["r_wave"], w.perm, 25, cav_params)

    pulses_irls = emit_physical_crystal_wavetrain(c_irls["r_wave"], lam_est_cloud, lam_riv, sd, r_horizon=4200.0)
    om_i, pk_i = lock_carrier_wave(pulses_irls, mode="clr", params=cav_params)
    kv_i, _ = evolve_log_dirichlet_cavity(tubes53, pulses_irls, pk_i, om_i, mode="clr", params=cav_params)
    rd_irls = eval_unordered_euler_readout(tubes53, kv_i, om_i, isp53, 53, p4d * lam0, sm4d * lam0, hs4d * lam0, params=cav_params)

    # Wider W=68 -> D_max=67 with W-invariant repulsion gd1!
    w68, r68 = settle_w68_invariant(sd)
    sv68 = eval_log_dirichlet_chi2_sieve(r68, w68.perm, w68.true_int, n_start=35)
    lam0_67, _, lam_riv_67, tubes67, isp67, _ = make_dev_e2e_cloud(sd, d_max=67, n_defects=294)
    om_c67, _ = lock_carrier_wave(tubes67, mode="clr", params=cav_params)
    pulses67 = emit_physical_crystal_wavetrain(r68, (2.0 * math.pi) / om_c67, lam_riv_67, sd, r_horizon=5500.0)
    om_p67, pk67 = lock_carrier_wave(pulses67, mode="clr", params=cav_params)
    kv67, _ = evolve_log_dirichlet_cavity(tubes67, pulses67, pk67, om_p67, mode="clr", params=cav_params)
    rd67 = eval_unordered_euler_readout(
        tubes67, kv67, om_p67, isp67, 67,
        b59_prime * lam0_67, sm4d * lam0_67, b59_comp * lam0_67,
        b71_rough * lam0_67, b71_prime * lam0_67,
        params=cav_params,
    )

    return (
        rd53["ap_purity"], rd53["basis_f1"], rd53["zeta_rel_err"], rd53["euler_4d_smooth_auroc"], rd53["euler_4d_hard_auroc"],
        gp_wg, rd_irls["basis_f1"], rd_irls["euler_4d_hard_auroc"],
        sv68["log_prime_auroc"], sv68["med_dr"],
        rd67["ap_purity"], rd67["basis_f1"], rd53["rough_horizon_auroc"], rd67["euler_4d_hard_auroc"], rd67["rough_horizon_auroc"],
    )


def main():
    t0 = time.time()
    with CACHE_PATH.open("rb") as f:
        s1_56 = pickle.load(f)
    with ProcessPoolExecutor(max_workers=8) as ex:
        rows = list(ex.map(_e2e_worker, s1_56[:12]))
    (
        pur53, f1_53, z53, sm53, hs53,
        gp_wg, irls_f1, irls_hs,
        auc68, dr68,
        pur67, f1_67, h53_59, h67_59, h67_71,
    ) = zip(*rows)
    print(f"Elapsed ({len(rows)} DEV worlds): {time.time()-t0:.1f}s")
    print(f"1. E2E W=56->D53 Multi-Cycle WaveTrain: purity={np.mean(pur53):.5f}, basis_f1={np.mean(f1_53):.5f} (1.0={sum(x==1.0 for x in f1_53)}/12), zeta_err={np.mean(z53):.5f}")
    print(f"   4D smooth AUROC={np.mean(sm53):.5f}, 4D hard AUROC={np.mean(hs53):.5f}, Cross-Organ Graph Euler AUROC={np.mean(gp_wg):.5f}")
    print(f"   vs E2E Repelled-IRLS: basis_f1={np.mean(irls_f1):.4f}, 4D hard AUROC={np.mean(irls_hs):.4f}")
    print(f"2. Wider W=68 (invariant gd1) -> D67: W68 crystal auc={np.mean(auc68):.4f} (1.0={sum(x==1.0 for x in auc68)}/12, med_dr={np.median(dr68):.6f})")
    print(f"   D67 E2E purity={np.mean(pur67):.5f}, basis_f1={np.mean(f1_67):.5f} (1.0={sum(x==1.0 for x in f1_67)}/12)")
    print(f"   [3481..4488] (59/61/67 composites): D53={np.mean(h53_59):.4f} -> D67={np.mean(h67_59):.4f} (wins={sum(b>a for a,b in zip(h53_59,h67_59))}/12)")
    print(f"   New >67-rough horizon [5041..6499] (spf>=71): D67={np.mean(h67_71):.4f}")


if __name__ == "__main__":
    main()
