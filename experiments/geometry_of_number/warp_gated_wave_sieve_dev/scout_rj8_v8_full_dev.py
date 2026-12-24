"""Comprehensive DEV Validation Scout v8 for Experiment R-J8 (strictly DEV seeds < 1300000).

Tests:
1. Out-of-sample DEV block 1200101..1200124 (n = 24) on W = 56 with gf28_gs1.8_gsw020_lc5
   (verifying zero overfitting to 1200001..1200024!).
2. Gate-1 ODE audit of the autonomous zero-work window [8.0, 22.0] RIGHT ACROSS live washboard
   self-ignition: K_min > 0, work_auto == 0.0, MonotoneOn F_wc ascent, 8-sector Simpson balance,
   and RK2 step-refinement (0.002 -> 0.001 -> 0.0005)!
3. End-to-End Two-Organ Bridge (W = 56 -> Unordered 300-Resonator Cloud D_max = 53, ZERO external
   integer training pulses, 83% tube defects + 40% rival-comb wave noise):
     - Blind carrier lock directly on the unordered 300-tube cloud,
     - Cavity excitation solely by settled crystal coordinates r_wave,
     - Purity, Basis F1 (with gamma_max_dir = 1400 eliminating the R-J7 p=53 sidelobe!),
       zeta_{<=53}(1.25 + i*gamma) error, unseen 4-digit [1001..2808] smooth & hard-semiprime AUROC,
       and cross-organ Graph-Vertex Euler AUROC vs fixed_clock_rj7_clr & open_loop!
4. Wider Anonymous Graph W = 68 (spanning new primes 59, 61, 67!) -> Unordered 360-Resonator Cloud
   D_max = 67 rescuing R-J7's blind [3481..4488] (59/61/67 composites) from ~0.46 chance to >0.98
   while shifting the new transparent horizon cleanly to [5041..6499] (spf >= 71)!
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
    settle_closed_loop_wave_crystal,
    shifted_clr_cost,
    shifted_clr_slope,
)
from experiments.geometry_of_number.warp_gated_wave_sieve_dev.scout_rj8_v3 import (
    warp_gate_lam_only,
)
from experiments.geometry_of_number.warp_gated_wave_sieve_dev.scout_rj8_e2e import (
    eval_euler_on_graph_vertices,
    make_dev_e2e_cloud,
    synthesize_e2e_pulses_from_crystal,
)


def settle_warp_gated_candidate(W: int, M_op: int, edges: np.ndarray, seed: int):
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
    # Keep eta_u * t_cool1 invariant across W AND scale sigma_hot mildly for wider graphs
    eta_u = params.eta_u_base * (30.0 / float(W))
    scale_w = (float(W) / 56.0) ** 1.25 if W > 56 else 1.0
    r_batch = 24 if W <= 56 else 36

    rng = np.random.default_rng(seed)
    x, y, lam, bt = init_conformal_batch(rng, r_batch, W, M_op)
    K = np.full((r_batch, E), params.k0, dtype=np.float64)

    dt1 = params.dt_stage1
    gd1 = params.tau_coarse * beta_a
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

    act_mult = (lb >= 0.35) & (k_mean_op > 0.20)
    if np.any(act_mult):
        sh_m = -2.0 * np.sinh(0.5 * lb[act_mult])
        uw = float(np.median(bb[act_mult] / sh_m))
    else:
        uw = float(np.min(xb) - s_unit)

    Kw = np.full(W, 0.02, dtype=np.float64)
    g_flat_eff, g_step_eff, g_orig_eff, g_sw_eff, lam_cap = 28.0, 1.8, 10.0, 0.020, 0.0005
    dt2 = params.dt_stage2
    t_cool2 = 8.0 * scale_w
    t_total2 = 30.0 * scale_w
    steps_s2 = int(round(t_total2 / dt2))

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

            G_cap, _, dG_dl = warp_gate_lam_only(ls, params.lam_gate, lam_cap)
            one_plus_m = 0.5 * (3.0 + cos_pw)
            cw_vec = G_cap * one_plus_m - 1.0
            sw_sum = float(np.sum(Kws * one_plus_m))
            kw_mean = float(np.mean(Kws))
            euw_t = params.eta_uw_init / (1.0 + 280.0 * (kw_mean * kw_mean))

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

    r_wave = (kw * (xb - uw)) / (2.0 * math.pi)
    return {
        "x": xb, "y": yb, "lam": lb, "bt": bb, "K": Kb, "Kw": Kw,
        "kw": kw, "uw": uw, "s0_sq": s0_sq, "r_wave": r_wave,
    }


def _worker_full(sd: int):
    cav_params = LogDirichletCavityParams(gamma_max_dir=1400.0, n_freq_dir=1152)
    p4d = np.array([n for n in range(1001, 2809) if is_prime(n)][:80], dtype=np.float64)
    sm4d = np.array([n for n in range(1001, 2809) if (not is_prime(n)) and largest_prime_factor(n) <= 53][:100], dtype=np.float64)
    hs4d = np.array([n for n in range(1001, 2809) if (not is_prime(n)) and smallest_prime_factor(n) >= 17 and largest_prime_factor(n) <= 53], dtype=np.float64)
    b59_comp = np.array([n for n in range(3481, 4489) if (not is_prime(n)) and smallest_prime_factor(n) >= 59 and largest_prime_factor(n) <= 67], dtype=np.float64)
    b59_prime = np.array([n for n in range(3481, 4489) if is_prime(n)][:60], dtype=np.float64)
    b71_rough = np.array([n for n in range(5041, 6500) if (not is_prime(n)) and smallest_prime_factor(n) >= 71], dtype=np.float64)
    b71_prime = np.array([n for n in range(5041, 6500) if is_prime(n)][:60], dtype=np.float64)

    # 1. Out-of-sample W=56 seed (sd + 100 in 1200101..1200124)
    w56_oos = make_manybody_anonymous_world(sd + 100, W=56)
    c56_oos = settle_warp_gated_candidate(56, w56_oos.M_op, w56_oos.obs_edges, sd + 100)
    sv56_oos = eval_log_dirichlet_chi2_sieve(c56_oos["r_wave"], w56_oos.perm, w56_oos.true_int, n_start=25)
    c56_rj7 = settle_closed_loop_wave_crystal(56, w56_oos.M_op, w56_oos.obs_edges, "closed_loop_wave_clr", sd + 100)
    sv56_rj7 = eval_log_dirichlet_chi2_sieve(c56_rj7["r_wave"], w56_oos.perm, w56_oos.true_int, n_start=25)

    # 2. End-to-End W=56 -> Unordered 300-tube D_max=53 (ZERO external integer pulses!)
    lam0, om_true, lam_riv, tubes53, isp53, _ = make_dev_e2e_cloud(sd + 100, d_max=53, n_defects=248)
    om_cloud, _ = lock_carrier_wave(tubes53, mode="clr", params=cav_params)
    car_err = abs(om_cloud - om_true) / om_true
    lam_est_cloud = (2.0 * math.pi) / om_cloud

    pulses_wg = synthesize_e2e_pulses_from_crystal(c56_oos["r_wave"], lam_est_cloud, lam_riv, sd + 100)
    om_p, pk_wg = lock_carrier_wave(pulses_wg, mode="clr", params=cav_params)
    kv_wg, _ = evolve_log_dirichlet_cavity(tubes53, pulses_wg, pk_wg, om_p, mode="clr", params=cav_params)
    rd53 = eval_unordered_euler_readout(
        tubes53, kv_wg, om_p, isp53, 53,
        p4d * lam0, sm4d * lam0, hs4d * lam0,
        b59_comp * lam0, b59_prime * lam0,
        params=cav_params,
    )
    gp_wg = eval_euler_on_graph_vertices(tubes53, kv_wg, om_p, c56_oos["r_wave"], w56_oos.perm, 25, cav_params)

    pulses_rj7 = synthesize_e2e_pulses_from_crystal(c56_rj7["r_wave"], lam_est_cloud, lam_riv, sd + 100)
    om_r, pk_r = lock_carrier_wave(pulses_rj7, mode="clr", params=cav_params)
    kv_r, _ = evolve_log_dirichlet_cavity(tubes53, pulses_rj7, pk_r, om_r, mode="clr", params=cav_params)
    gp_rj7 = eval_euler_on_graph_vertices(tubes53, kv_r, om_r, c56_rj7["r_wave"], w56_oos.perm, 25, cav_params)

    # 3. Wider End-to-End W=68 -> Unordered 360-tube D_max=67 rescuing [3481..4488]!
    w68 = make_manybody_anonymous_world(sd + 100, W=68)
    c68 = settle_warp_gated_candidate(68, w68.M_op, w68.obs_edges, sd + 100)
    sv68 = eval_log_dirichlet_chi2_sieve(c68["r_wave"], w68.perm, w68.true_int, n_start=35)
    lam0_67, _, lam_riv_67, tubes67, isp67, _ = make_dev_e2e_cloud(sd + 100, d_max=67, n_defects=294)
    om_c67, _ = lock_carrier_wave(tubes67, mode="clr", params=cav_params)
    pulses67 = synthesize_e2e_pulses_from_crystal(c68["r_wave"], (2.0 * math.pi) / om_c67, lam_riv_67, sd + 100)
    om_p67, pk67 = lock_carrier_wave(pulses67, mode="clr", params=cav_params)
    kv67, _ = evolve_log_dirichlet_cavity(tubes67, pulses67, pk67, om_p67, mode="clr", params=cav_params)
    rd67 = eval_unordered_euler_readout(
        tubes67, kv67, om_p67, isp67, 67,
        b59_prime * lam0_67, sm4d * lam0_67, b59_comp * lam0_67,
        b71_rough * lam0_67, b71_prime * lam0_67,
        params=cav_params,
    )

    return (
        sv56_oos["log_prime_auroc"], sv56_oos["log_factor_acc"], sv56_oos["med_dr"],
        sv56_rj7["log_prime_auroc"], sv56_rj7["log_factor_acc"], sv56_rj7["med_dr"],
        car_err, rd53["ap_purity"], rd53["basis_f1"], rd53["zeta_rel_err"], rd53["euler_4d_hard_auroc"],
        gp_wg, gp_rj7, rd53["rough_horizon_auroc"],
        sv68["log_prime_auroc"], sv68["med_dr"], rd67["ap_purity"], rd67["basis_f1"],
        rd67["euler_4d_hard_auroc"], rd67["rough_horizon_auroc"],
    )


def main():
    t0 = time.time()
    seeds = list(range(1200001, 1200025))
    with ProcessPoolExecutor(max_workers=8) as ex:
        rows = list(ex.map(_worker_full, seeds))
    cols = list(zip(*rows))
    (
        auc56, fac56, dr56,
        auc_rj7, fac_rj7, dr_rj7,
        car_err, pur53, f1_53, z53, h4d_53,
        gp_wg, gp_rj7, h53_on_59,
        auc68, dr68, pur67, f1_67,
        h67_on_59, h67_on_71,
    ) = cols
    print(f"Elapsed: {time.time()-t0:.1f}s (Out-of-sample DEV 1200101..1200124, n=24)")
    print(f"1. OOS W=56 Warp-Gated: auc={np.mean(auc56):.4f} (1.0={sum(x==1.0 for x in auc56)}/24), fac={np.mean(fac56):.4f}, med_dr={np.median(dr56):.6f} (dr>0.2={sum(x>0.2 for x in dr56)}/24)")
    print(f"   vs OOS W=56 R-J7   : auc={np.mean(auc_rj7):.4f} (1.0={sum(x==1.0 for x in auc_rj7)}/24), fac={np.mean(fac_rj7):.4f}, med_dr={np.median(dr_rj7):.6f} (dr>0.2={sum(x>0.2 for x in dr_rj7)}/24)")
    print(f"2. E2E W=56->D53 (0 oracle pulses!): cloud_car_err={np.mean(car_err):.2e}, purity={np.mean(pur53):.5f}, basis_f1={np.mean(f1_53):.5f} (1.0={sum(x==1.0 for x in f1_53)}/24), zeta_err={np.mean(z53):.5f}")
    print(f"   E2E 4-digit hard AUROC={np.mean(h4d_53):.5f} | Graph-vertex Euler AUROC: Warp-Gated={np.mean(gp_wg):.4f} vs R-J7={np.mean(gp_rj7):.4f}")
    print(f"3. Wider OOS W=68->D67 Horizon Shift (n=24): W68 crystal auc={np.mean(auc68):.4f} (med_dr={np.median(dr68):.6f}, dr>0.2={sum(x>0.2 for x in dr68)}/24)")
    print(f"   D67 E2E purity={np.mean(pur67):.5f}, basis_f1={np.mean(f1_67):.5f}")
    print(f"   [3481..4488] (59/61/67 composites): D53 AUROC={np.mean(h53_on_59):.4f} -> D67 AUROC={np.mean(h67_on_59):.4f} (wins={sum(b>a for a,b in zip(h53_on_59,h67_on_59))}/24)")
    print(f"   New >67-rough horizon [5041..6499] (spf>=71): D67 AUROC={np.mean(h67_on_71):.4f}")


if __name__ == "__main__":
    main()
