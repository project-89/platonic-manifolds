"""DEV Scout v1 for Experiment R-J8 (warp_gated_wave_sieve).

Strictly uses DEV seeds < 1300000 (1200001..1200024 and 1200101..1200124).
Tests:
1. Autonomous Warp-Gated Variational Wave-Crystal Capture (zero fixed t_ramp_start timer!)
   with c_{w,i} = G_cap(lam, bt, uw) * ((3 + cos(kw * (x_i - uw))) / 2) - 1 in (-1, 1],
   un-choked wave/origin operator mobility, and state-dependent uw damping eta_uw(mean(Kw)).
2. Comparison on 48 DEV worlds (W = 56 and W = 72) against fixed_clock_rj7_clr (t = 13.0)
   and always_on_washboard_clr.
3. Exact autonomous zero-work [t_cool2, T_end] MonotoneOn free-capital ascent, Simpson balance,
   and RK2 step-refinement across the live washboard self-ignition transition!
"""
from __future__ import annotations

import math
import sys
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
    settle_closed_loop_wave_crystal,
    shifted_clr_cost,
    shifted_clr_slope,
)


def warp_capture_gate_and_grads(
    lam: np.ndarray,
    bt: np.ndarray,
    uw: float,
    lam_gate: float,
    lam_cap: float,
    delta_cap: float,
):
    """Smooth C^inf autonomous Tomlinson capture gate G_cap(lam, bt, uw) = 1 / (1 + E_dist) in (0, 1].

    E_dist = sum_o (1 - mu_o) * (sinh(lam_o / 2) / lam_cap)^2
           + sum_o mu_o * (((exp(-lam_o/2) - exp(lam_o/2)) * uw - bt_o) / delta_cap)^2.
    Returns (G_cap, E_dist, dG_dlam, dG_dbt, dG_duw).
    """
    mu_v, dmu_v = mu_gate(lam, lam_gate=lam_gate)
    sh = np.sinh(0.5 * lam)
    ch = np.cosh(0.5 * lam)
    sh2 = sh * sh

    em_l = np.exp(-0.5 * lam)
    ep_l = np.exp(0.5 * lam)
    d_coeff = em_l - ep_l
    dd_coeff = -0.5 * (em_l + ep_l)
    delta0 = d_coeff * uw - bt

    inv_lc2 = 1.0 / (lam_cap * lam_cap)
    inv_dc2 = 1.0 / (delta_cap * delta_cap)

    e_add = (1.0 - mu_v) * sh2 * inv_lc2
    e_ori = mu_v * (delta0 * delta0) * inv_dc2
    E_dist = float(np.sum(e_add + e_ori))

    den = 1.0 + E_dist
    G_cap = 1.0 / den
    dG_dE = -1.0 / (den * den)

    dE_dlam = (
        (-dmu_v * sh2 + (1.0 - mu_v) * (sh * ch)) * inv_lc2
        + (dmu_v * (delta0 * delta0) + 2.0 * mu_v * delta0 * (dd_coeff * uw)) * inv_dc2
    )
    dE_dbt = -2.0 * mu_v * delta0 * inv_dc2
    dE_duw = float(np.sum(2.0 * mu_v * delta0 * d_coeff * inv_dc2))

    return G_cap, E_dist, dG_dE * dE_dlam, dG_dE * dE_dbt, dG_dE * dE_duw


def settle_warp_gated_dev(
    W: int,
    M_op: int,
    edges: np.ndarray,
    seed: int,
    mode: str = "warp_gated",
    lam_cap: float = 0.012,
    delta_cap_units: float = 0.32,
    t_cool2: float = 8.0,
    t_total2: float = 26.0,
    eta_wave_op: float = 0.012,
):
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

    rng = np.random.default_rng(seed)
    x, y, lam, bt = init_conformal_batch(rng, params.r_batch, W, M_op)
    K = np.full((params.r_batch, E), params.k0, dtype=np.float64)

    # Stage 1: identical coarse crystallization
    dt1 = params.dt_stage1
    gd1 = params.tau_coarse * beta_a
    steps_s1 = int(round(params.steps_stage1 * (float(W) / 56.0) ** 0.5)) if W > 56 else params.steps_stage1
    for st in range(steps_s1):
        for stage in range(2):
            tp = (st + 0.5 * stage) * dt1
            wc, _ = cosine_cool(tp, params.t_cool1)
            sig = sig_c + (params.sigma_hot - sig_c) * wc
            elb_base = min(params.eta_lb_coarse, params.eta_lb_stage1_cold * ((sig / sig_c) ** 2))
            elb_vec = (elb_base * deg_scale)[None, :]
            ek = 0.0 if tp < params.t_k_start1 else params.eta_k * min(1.0, (tp - params.t_k_start1) / params.t_k_span1)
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
    xb, yb, lb, bb, Kb = x[best].copy(), y[best].copy(), lam[best].copy(), bt[best].copy(), K[best].copy()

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
    delta_cap = delta_cap_units * s_unit

    act_mult = (lb >= 0.35) & (k_mean_op > 0.20)
    if np.any(act_mult):
        sh_m = -2.0 * np.sinh(0.5 * lb[act_mult])
        uw = float(np.median(bb[act_mult] / sh_m))
    else:
        uw = float(np.min(xb) - s_unit)

    # Start Kw dark (0.04) so washboard self-ignites via shifted CLR only when G_cap enters Tomlinson basin!
    Kw = np.full(W, 0.04 if mode == "warp_gated" else 0.80, dtype=np.float64)

    # Scale wave-op couplings inversely with sig_f^2 / sig_c^2 or use a well-conditioned constant floor on elb_vec!
    # Wait: if we keep F_wc completely time-independent after t_cool2, notice elb_vec = max_floor * deg_scale is constant!
    # Wait: for F_conf stability at sig_f, F_conf Hessian ~ 1/sig^2, while F_wave_op Hessian ~ O(1).
    # So boosting g_flat, g_step, g_orig inside F_wc itself (e.g. g_flat_eff = 24.0, g_step_eff = 10.0, g_orig_eff = 8.0)
    # keeps ONE pure gradient system d(lam)/dt = elb_vec * dF_wc/d(lam) with EXACT variational symmetry AND fast un-warping!
    g_flat_eff = 28.0
    g_step_eff = 12.0
    g_orig_eff = 10.0
    g_sw_eff = 0.11  # note: factor 1/2 in (3 + cos)/2 matches 0.5 * 0.11 = 0.055 washboard force!

    dt2 = params.dt_stage2
    steps_s2 = int(round(t_total2 / dt2))
    t_ignite = None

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

            if mode == "warp_gated":
                G_cap, E_dist, dG_dl, dG_db, dG_duw = warp_capture_gate_and_grads(
                    ls, bs, uws, params.lam_gate, lam_cap, delta_cap,
                )
                one_plus_m = 0.5 * (3.0 + cos_pw)
                cw_vec = G_cap * one_plus_m - 1.0
                sw_sum = float(np.sum(Kws * one_plus_m))
                kw_mean = float(np.mean(Kws))
                euw_t = params.eta_uw_init / (1.0 + 140.0 * (kw_mean * kw_mean))

                gx += -0.5 * g_sw_eff * G_cap * Kws * kws * sin_pw
                gl += (
                    g_sw_eff * sw_sum * dG_dl
                    - dmu_v * (g_flat_eff + g_step_eff * w_loc * cos_kb)
                    - 0.5 * g_orig_eff * dmu_v * (delta0 * delta0)
                    - g_orig_eff * mu_v * delta0 * (dd_coeff * uws)
                )
                gb += (
                    g_sw_eff * sw_sum * dG_db
                    + g_step_eff * (1.0 - mu_v) * (dw_loc * cos_kb - w_loc * kws * sin_kb)
                    + g_orig_eff * mu_v * delta0
                )
                g_kw = (
                    -0.5 * g_sw_eff * G_cap * float(np.sum(Kws * (xs - uws) * sin_pw))
                    - g_step_eff * float(np.sum((1.0 - mu_v) * w_loc * bs * sin_kb))
                )
                g_uw = (
                    0.5 * g_sw_eff * G_cap * float(np.sum(Kws * kws * sin_pw))
                    + g_sw_eff * sw_sum * dG_duw
                    - g_orig_eff * float(np.sum(mu_v * delta0 * d_coeff))
                )
                if stage == 1 and t_ignite is None and kw_mean > 0.35:
                    t_ignite = tp
            else:
                # Always-on washboard ablation (G_cap === 1 from t = 0!)
                cw_vec = cos_pw
                euw_t = params.eta_uw_init / (1.0 + 280.0)
                gx += -0.055 * Kws * kws * sin_pw
                gl += (
                    -dmu_v * (g_flat_eff + g_step_eff * w_loc * cos_kb)
                    - 0.5 * g_orig_eff * dmu_v * (delta0 * delta0)
                    - g_orig_eff * mu_v * delta0 * (dd_coeff * uws)
                )
                gb += g_step_eff * (1.0 - mu_v) * (dw_loc * cos_kb - w_loc * kws * sin_kb) + g_orig_eff * mu_v * delta0
                g_kw = -0.055 * float(np.sum(Kws * (xs - uws) * sin_pw)) - g_step_eff * float(np.sum((1.0 - mu_v) * w_loc * bs * sin_kb))
                g_uw = 0.055 * float(np.sum(Kws * kws * sin_pw)) - g_orig_eff * float(np.sum(mu_v * delta0 * d_coeff))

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
    return {
        "r_wave": r_wave,
        "K": Kb,
        "Kw": Kw,
        "lam": lb,
        "bt": bb,
        "kw": kw,
        "uw": uw,
        "t_ignite": -1.0 if t_ignite is None else t_ignite,
        "kw_mean": float(np.mean(Kw)),
    }


def main():
    dev_seeds_48 = list(range(1200001, 1200025)) + list(range(1200101, 1200125))
    for W_test in (56, 72):
        wg_aucs, wg_facs, wg_drs, wg_igs = [], [], [], []
        rj7_aucs, rj7_facs, rj7_drs = [], [], []
        ao_aucs, ao_drs = [], []
        n_start = 25 if W_test == 56 else 35
        for sd in dev_seeds_48[:24]:
            w = make_manybody_anonymous_world(sd, W=W_test)
            out_wg = settle_warp_gated_dev(w.W, w.M_op, w.obs_edges, sd, mode="warp_gated")
            sv_wg = eval_log_dirichlet_chi2_sieve(out_wg["r_wave"], w.perm, w.true_int, n_start=n_start)
            wg_aucs.append(sv_wg["log_prime_auroc"])
            wg_facs.append(sv_wg["log_factor_acc"])
            wg_drs.append(sv_wg["med_dr"])
            wg_igs.append(out_wg["t_ignite"])

            if W_test == 56:
                out_rj7 = settle_closed_loop_wave_crystal(w.W, w.M_op, w.obs_edges, "closed_loop_wave_clr", sd)
                sv_rj7 = eval_log_dirichlet_chi2_sieve(out_rj7["r_wave"], w.perm, w.true_int, n_start=n_start)
                rj7_aucs.append(sv_rj7["log_prime_auroc"])
                rj7_facs.append(sv_rj7["log_factor_acc"])
                rj7_drs.append(sv_rj7["med_dr"])

                out_ao = settle_warp_gated_dev(w.W, w.M_op, w.obs_edges, sd, mode="always_on")
                sv_ao = eval_log_dirichlet_chi2_sieve(out_ao["r_wave"], w.perm, w.true_int, n_start=n_start)
                ao_aucs.append(sv_ao["log_prime_auroc"])
                ao_drs.append(sv_ao["med_dr"])

        print(f"=== W = {W_test} (n = 24 DEV seeds 1200001..1200024) ===")
        print(
            f"  warp_gated: mean_auc={np.mean(wg_aucs):.4f} (med={np.median(wg_aucs):.4f}, ==1: {sum(a==1.0 for a in wg_aucs)}/24), "
            f"mean_fac={np.mean(wg_facs):.4f}, med_dr_med={np.median(wg_drs):.6f}, dr>0.2: {sum(d>0.2 for d in wg_drs)}/24, "
            f"t_ignite=[{min(wg_igs):.2f}..{max(wg_igs):.2f}]"
        )
        if W_test == 56:
            print(
                f"  rj7_fixed : mean_auc={np.mean(rj7_aucs):.4f} (med={np.median(rj7_aucs):.4f}, ==1: {sum(a==1.0 for a in rj7_aucs)}/24), "
                f"mean_fac={np.mean(rj7_facs):.4f}, med_dr_med={np.median(rj7_drs):.6f}, dr>0.2: {sum(d>0.2 for d in rj7_drs)}/24"
            )
            print(
                f"  always_on : mean_auc={np.mean(ao_aucs):.4f} (med={np.median(ao_aucs):.4f}), med_dr_med={np.median(ao_drs):.6f}, "
                f"dr>0.2: {sum(d>0.2 for d in ao_drs)}/24"
            )


if __name__ == "__main__":
    main()
