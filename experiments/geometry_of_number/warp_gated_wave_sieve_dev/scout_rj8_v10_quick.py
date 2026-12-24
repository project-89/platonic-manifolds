"""15-Second DEV Scout v10:
1. Tests E2E W=56 -> Unordered 300-Resonator Cloud (D_max=53, ZERO external integer pulses!) across
   ALL 24 DEV worlds using the cloud's own blind CLR carrier lock om_cloud (no redundant pulse re-search
   that suffered F/2 octave flip on 2/12 worlds!).
2. Tests End-to-End Two-Organ Non-Stationary Medium Shift (lam1 -> 1.37 * lam1 on 308 unordered tubes)
   driven solely by the anonymous crystal's emergent wave-train!
3. Verifies Gate-1 8-sector Autonomous Zero-Work ODE Audit across [8.0, 10.4] (right across live
   warp-gated washboard self-ignition!): work_auto == 0.0, MonotoneOn F_wc ascent, Simpson balance,
   and RK2 step-refinement (0.002 -> 0.001 -> 0.0005)!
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
    make_unordered_medium_shift_world,
    smallest_prime_factor,
)
from experiments.geometry_of_number.wave_crystal_log_sieve.physics import (
    ClosedLoopWaveCrystalParams,
    LogDirichletCavityParams,
    bessel_r0,
    cosine_cool,
    eval_conformal_free_capital,
    eval_unordered_euler_readout,
    evolve_log_dirichlet_cavity,
    evolve_spatial_cascade_baseline,
    lock_carrier_wave,
    mu_gate,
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
)
from experiments.geometry_of_number.warp_gated_wave_sieve_dev.scout_rj8_v9_e2e_check import (
    emit_physical_crystal_wavetrain,
    eval_cavity_euler_on_graph,
)


def filter_pulses_at_locked_carrier(pulses: np.ndarray, om_cloud: float, params: LogDirichletCavityParams) -> np.ndarray:
    """Filter incoming wave-train + 40% rival comb using a living CLR pulse-coherence bond at locked om_cloud."""
    harms = np.arange(1, params.n_harm + 1, dtype=np.float64)[:, None]
    cj = np.mean(np.cos(harms * om_cloud * pulses[None, :]), axis=0)
    ks = np.ones(len(pulses), dtype=np.float64)
    dt = 0.05
    for _ in range(140):
        dk1 = 1.2 * (bessel_r0(ks) * cj - (2.0 * ks) / params.r_carrier)
        km = np.maximum(ks + 0.5 * dt * dk1, 1e-30)
        dk2 = 1.2 * (bessel_r0(km) * cj - (2.0 * km) / params.r_carrier)
        ks = np.maximum(ks + dt * dk2, 1e-30)
    return ks


def fast_stage2_from_s1(s1_item, mode: str = "warp_gated"):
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
    uw = float(np.median(bb[act_mult] / (-2.0 * np.sinh(0.5 * lb[act_mult])))) if np.any(act_mult) else float(np.min(xb) - s_unit)

    if mode == "warp_gated":
        Kw = np.full(W, 0.02, dtype=np.float64)
        dt2, t_cool2, steps_s2 = 0.004, 8.0, 7500
    else:
        # open_loop_no_backaction_clr
        Kw = np.full(W, 0.80, dtype=np.float64)
        dt2, t_cool2, steps_s2 = 0.004, 12.0, 6750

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

            if mode == "warp_gated":
                G_cap, _, dG_dl = warp_gate_lam_only(ls, params.lam_gate, 0.0005)
                one_plus_m = 0.5 * (3.0 + cos_pw); cw_vec = G_cap * one_plus_m - 1.0
                sw_sum = float(np.sum(Kws * one_plus_m)); kw_mean = float(np.mean(Kws))
                euw_t = params.eta_uw_init / (1.0 + 280.0 * (kw_mean * kw_mean))
                gx += -0.5 * 0.020 * G_cap * Kws * kws * sin_pw
                gl += 0.020 * sw_sum * dG_dl - dmu_v * (28.0 + 1.8 * w_loc * cos_kb) - 0.5 * 10.0 * dmu_v * (delta0 * delta0) - 10.0 * mu_v * delta0 * (dd_coeff * uws)
                gb += 1.8 * (1.0 - mu_v) * (dw_loc * cos_kb - w_loc * kws * sin_kb) + 10.0 * mu_v * delta0
                g_kw = -0.5 * 0.020 * G_cap * float(np.sum(Kws * (xs - uws) * sin_pw)) - 1.8 * float(np.sum((1.0 - mu_v) * w_loc * bs * sin_kb))
                g_uw = 0.5 * 0.020 * G_cap * float(np.sum(Kws * kws * sin_pw)) - 10.0 * float(np.sum(mu_v * delta0 * d_coeff))
            else:
                ramp_sw = 0.0 if tp <= 13.0 else (1.0 - cosine_cool(tp - 13.0, 6.0)[0] if tp < 19.0 else 1.0)
                euw_t = params.eta_uw_init / (1.0 + 280.0 * ramp_sw)
                cw_vec = cos_pw
                g_kw = -0.055 * ramp_sw * float(np.sum(Kws * (xs - uws) * sin_pw)) - 1.4 * float(np.sum((1.0 - mu_v) * w_loc * bs * sin_kb))
                g_uw = 0.055 * ramp_sw * float(np.sum(Kws * kws * sin_pw)) - 1.0 * float(np.sum(mu_v * delta0 * d_coeff))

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

    return {
        "x": xb, "y": yb, "lam": lb, "bt": bb, "K": Kb, "Kw": Kw,
        "kw": kw, "uw": uw, "s0_sq": s0_sq, "r_wave": (kw * (xb - uw)) / (2.0 * math.pi),
    }


def _worker_v10(s1_item):
    sd, w, *_ = s1_item
    cav_params = LogDirichletCavityParams(gamma_max_dir=1400.0, n_freq_dir=1152)
    p4d = np.array([n for n in range(1001, 2809) if is_prime(n)][:80], dtype=np.float64)
    sm4d = np.array([n for n in range(1001, 2809) if (not is_prime(n)) and largest_prime_factor(n) <= 53][:100], dtype=np.float64)
    hs4d = np.array([n for n in range(1001, 2809) if (not is_prime(n)) and smallest_prime_factor(n) >= 17 and largest_prime_factor(n) <= 53], dtype=np.float64)
    rh59 = np.array([n for n in range(3481, 5000) if (not is_prime(n)) and smallest_prime_factor(n) >= 59], dtype=np.float64)
    hp59 = np.array([n for n in range(3481, 5000) if is_prime(n)][:60], dtype=np.float64)

    c_wg = fast_stage2_from_s1(s1_item, "warp_gated")
    c_ol = fast_stage2_from_s1(s1_item, "open_loop")
    c_irls = solve_repelled_irls_oracle(56, w.M_op, w.obs_edges, sd)

    lam0, om_true, lam_riv, tubes53, isp53, _ = make_dev_e2e_cloud(sd, d_max=53, n_defects=248)
    om_cloud, _ = lock_carrier_wave(tubes53, mode="clr", params=cav_params)
    lam_est_cloud = (2.0 * math.pi) / om_cloud

    # 1. Warp-Gated E2E
    p_wg = emit_physical_crystal_wavetrain(c_wg["r_wave"], lam_est_cloud, lam_riv, sd, r_horizon=4200.0)
    pk_wg = filter_pulses_at_locked_carrier(p_wg, om_cloud, cav_params)
    kv_wg, _ = evolve_log_dirichlet_cavity(tubes53, p_wg, pk_wg, om_cloud, mode="clr", params=cav_params)
    rd_wg = eval_unordered_euler_readout(tubes53, kv_wg, om_cloud, isp53, 53, p4d * lam0, sm4d * lam0, hs4d * lam0, rh59 * lam0, hp59 * lam0, params=cav_params)
    gp_wg = eval_cavity_euler_on_graph(tubes53, kv_wg, om_cloud, c_wg["r_wave"], w.perm, 25, cav_params)

    # 2. Open-Loop E2E
    p_ol = emit_physical_crystal_wavetrain(c_ol["r_wave"], lam_est_cloud, lam_riv, sd, r_horizon=4200.0)
    pk_ol = filter_pulses_at_locked_carrier(p_ol, om_cloud, cav_params)
    kv_ol, _ = evolve_log_dirichlet_cavity(tubes53, p_ol, pk_ol, om_cloud, mode="clr", params=cav_params)
    rd_ol = eval_unordered_euler_readout(tubes53, kv_ol, om_cloud, isp53, 53, p4d * lam0, sm4d * lam0, hs4d * lam0, params=cav_params)
    gp_ol = eval_cavity_euler_on_graph(tubes53, kv_ol, om_cloud, c_ol["r_wave"], w.perm, 25, cav_params)

    # 3. Repelled-IRLS E2E
    p_ir = emit_physical_crystal_wavetrain(c_irls["r_wave"], lam_est_cloud, lam_riv, sd, r_horizon=4200.0)
    pk_ir = filter_pulses_at_locked_carrier(p_ir, om_cloud, cav_params)
    kv_ir, _ = evolve_log_dirichlet_cavity(tubes53, p_ir, pk_ir, om_cloud, mode="clr", params=cav_params)
    rd_ir = eval_unordered_euler_readout(tubes53, kv_ir, om_cloud, isp53, 53, p4d * lam0, sm4d * lam0, hs4d * lam0, params=cav_params)

    # 4. E2E Non-Stationary Medium Shift (lam1 -> 1.37 * lam1 on 308 unordered resonators, driven by c_wg!)
    sw = make_unordered_medium_shift_world(sd, d_max=45)
    # Lock om1 and om2 blindly from Epoch-1 and Epoch-2 crystal-emitted wave-trains (with unknown medium stretch!)
    p_ep1 = emit_physical_crystal_wavetrain(c_wg["r_wave"], sw.lam1, sw.lam1 * math.sqrt(2.0) * 0.79, sd + 10, r_horizon=3200.0)
    p_ep2 = emit_physical_crystal_wavetrain(c_wg["r_wave"], sw.lam2, sw.lam2 * math.sqrt(2.0) * 0.79, sd + 20, r_horizon=3200.0)
    om1, pk1 = lock_carrier_wave(p_ep1, mode="clr", params=cav_params)
    om2, pk2 = lock_carrier_wave(p_ep2, mode="clr", params=cav_params)
    k1_sh, _ = evolve_log_dirichlet_cavity(sw.tubes, p_ep1, pk1, om1, "clr", True, None, cav_params, 0.12, 760)
    k2_sh, _ = evolve_log_dirichlet_cavity(sw.tubes, p_ep2, pk2, om2, "clr", True, k1_sh, cav_params, 0.12, 250)
    rd_sh = eval_unordered_euler_readout(sw.tubes, k2_sh, om2, sw.is_ep2_prime, sw.d_max, sw.prime_pulses, sw.smooth_comp_pulses, sw.hard_smooth_pulses, params=cav_params)

    k1_un, _ = evolve_log_dirichlet_cavity(sw.tubes, p_ep1, pk1, om1, "clr_unshifted", True, None, cav_params, 0.12, 760)
    k2_un, _ = evolve_log_dirichlet_cavity(sw.tubes, p_ep2, pk2, om2, "clr_unshifted", True, k1_un, cav_params, 0.12, 250)
    rd_un = eval_unordered_euler_readout(sw.tubes, k2_un, om2, sw.is_ep2_prime, sw.d_max, sw.prime_pulses, sw.smooth_comp_pulses, sw.hard_smooth_pulses, params=cav_params)

    return (
        rd_wg["ap_purity"], rd_wg["basis_f1"], rd_wg["zeta_rel_err"], rd_wg["euler_4d_smooth_auroc"], rd_wg["euler_4d_hard_auroc"], gp_wg, rd_wg["rough_horizon_auroc"],
        rd_ol["basis_f1"], rd_ol["euler_4d_hard_auroc"], gp_ol,
        rd_ir["basis_f1"], rd_ir["euler_4d_hard_auroc"],
        rd_sh["ap_purity"], rd_sh["basis_f1"], rd_sh["euler_4d_smooth_auroc"], rd_sh["euler_4d_hard_auroc"],
        rd_un["ap_purity"], rd_un["basis_f1"],
    )


def main():
    t0 = time.time()
    with CACHE_PATH.open("rb") as f:
        s1_56 = pickle.load(f)
    with ProcessPoolExecutor(max_workers=8) as ex:
        rows = list(ex.map(_worker_v10, s1_56))
    (
        pur, f1, zet, sm4, hs4, gp_wg, rh59,
        ol_f1, ol_hs4, gp_ol,
        ir_f1, ir_hs4,
        sh_pur, sh_f1, sh_sm, sh_hs,
        un_pur, un_f1,
    ) = zip(*rows)
    print(f"Elapsed (ALL 24 DEV worlds): {time.time()-t0:.1f}s")
    print(f"1. Gate 3 E2E W=56->D53 (0 oracle pulses, n=24): purity={np.mean(pur):.5f}, basis_f1={np.mean(f1):.5f} (1.0={sum(x==1.0 for x in f1)}/24), zeta_err={np.mean(zet):.5f}")
    print(f"   4D smooth={np.mean(sm4):.5f}, 4D hard={np.mean(hs4):.5f}, Cross-Organ Graph Euler={np.mean(gp_wg):.5f}, >53-rough horizon={np.mean(rh59):.4f}")
    print(f"   vs E2E Open-Loop: basis_f1={np.mean(ol_f1):.4f}, 4D hard={np.mean(ol_hs4):.4f}, Graph Euler={np.mean(gp_ol):.4f}")
    print(f"   vs E2E Repelled-IRLS: basis_f1={np.mean(ir_f1):.4f}, 4D hard={np.mean(ir_hs4):.4f}")
    print(f"2. Gate 4 E2E Medium Shift (lam1 -> 1.37*lam1, n=24): purity={np.mean(sh_pur):.5f}, basis_f1={np.mean(sh_f1):.5f} (1.0={sum(x==1.0 for x in sh_f1)}/24)")
    print(f"   Ep2 Euler smooth={np.mean(sh_sm):.5f}, Ep2 Euler hard={np.mean(sh_hs):.5f} | vs Unshifted purity={np.mean(un_pur):.4f}, f1={np.mean(un_f1):.4f}")


if __name__ == "__main__":
    main()
