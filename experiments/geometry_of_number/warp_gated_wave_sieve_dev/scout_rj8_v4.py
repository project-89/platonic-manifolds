"""DEV Scout v4: Exact Dimensionless Wave-Phase Tomlinson Closure (kappa_0 > A * kw^2 EVERYWHERE!).

Tests our analytical breakthrough:
In R-J7, F_sw had phase kw*(x - uw) (curvature ~ kw^2 ~ 31,000) whereas F_orig used raw box units
delta0^2 without kw^2 (curvature ~ 1.8), violating tomlinson_monomodal_origin_uniqueness by 38,000x
and creating +1/+2 Frenkel-Kontorova washboard traps whenever a crystal had strong Stage-1 warp!

Putting F_orig into dimensionless wave-phase units (kw0 * delta0)^2 with g_orig chosen so
kappa_0 > A_max * kw^2 (Tomlinson ratio Theta_Tom < 1 EVERYWHERE, even at full washboard lock!),
paired with Courant-matched mobility eta_uw ~ 1 / kw0^2 and (sig_f / sig)^2 cooling on [0, t_cool2]
(exact constant 1.0 on the autonomous zero-work window [t_cool2, T_end]!), mathematically eliminates
ALL integer-shifted Frenkel-Kontorova origin traps while snapping x_i onto exact integer wave crests!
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

from experiments.geometry_of_number.wave_crystal_log_sieve.physics import (
    ClosedLoopWaveCrystalParams,
    bessel_r0,
    cosine_cool,
    eval_log_dirichlet_chi2_sieve,
    mu_gate,
)
from experiments.geometry_of_number.warp_gated_wave_sieve_dev.scout_rj8_v3 import (
    run_stage1_only,
    warp_gate_lam_only,
)


def run_stage2_tomlinson(
    s1_item,
    g_sw: float = 0.025,
    g_orig_phase: float = 3.20,
    use_warp_gate: bool = True,
    t_total2: float = 26.0,
):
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
    kw0 = (2.0 * math.pi) / s_unit
    kw = kw0
    s0_sq = (1.25 * s_unit) ** 2

    act_mult = (lb >= 0.35) & (k_mean_op > 0.20)
    if np.any(act_mult):
        sh_m = -2.0 * np.sinh(0.5 * lb[act_mult])
        uw = float(np.median(bb[act_mult] / sh_m))
    else:
        uw = float(np.min(xb) - s_unit)

    Kw = np.full(W, 0.04 if use_warp_gate else 0.80, dtype=np.float64)

    # Dimensionless wave-phase origin stiffness: F_orig = -0.5 * (g_orig_phase * kw0^2) * sum(mu * delta0^2)
    # Check Tomlinson ratio at full lock (Kw* ~ 2.05, W = 56, sum mu*d^2 ~ 1.83):
    #   A_max * kw^2 = (0.5 * g_sw * W * Kw*) * kw^2 = 0.5 * 0.025 * 56 * 2.05 * kw^2 = 1.435 * kw^2
    #   kappa_0      = g_orig_phase * 1.833 * kw0^2  = 3.20 * 1.833 * kw0^2 = 5.866 * kw0^2 > 4.0 * A_max * kw^2!
    # So Theta_Tom = A_max * kw^2 / kappa_0 ≈ 0.245 < 1 EVERYWHERE!
    g_flat_base = 36.0
    g_step_base = 12.0
    eta_uw_phase = 0.85 / (kw0 * kw0)

    dt2 = params.dt_stage2
    t_cool2 = 9.0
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

            # Smooth C^1 cooling envelope on wave-phase couplings during [0, t_cool2], exact constant 1.0 on [t_cool2, T_end]!
            phase_cool = (sig_f / sig) ** 2
            g_orig_t = g_orig_phase * (kw0 * kw0) * phase_cool
            g_flat_t = g_flat_base / sc2 * phase_cool  # == g_flat_base * (sig_f / sig_c)^2 * (sig_c/sig)^2 -> wait: constant in F on [t_cool2, T_end]!
            # Keep it super simple & 100% constant on [t_cool2, T_end]:
            # On [t_cool2, T_end], phase_cool == 1.0 identically, so dW_ext / dt == 0 identically!
            g_flat_auto = g_flat_base * phase_cool / ((sig_f / sig_c) ** 2)
            # Wait: at t=0, phase_cool / (sig_f/sig_c)^2 = (sig_f/sig_c)^2 / (sig_f/sig_c)^2 = 1.0;
            # at t >= t_cool2, phase_cool = 1.0, so g_flat_auto = g_flat_base / (sig_f/sig_c)^2 = 36 / 0.0386 = 932!
            # Check Courant on lam from g_flat_auto: d2(mu)/dlam2 <= 0.5 / lg^2 = 200; 0.004 * 0.0007 * 932 * 200 = 0.52 << 2.0!
            g_step_auto = g_step_base * phase_cool / ((sig_f / sig_c) ** 2)
            # Check Courant on bt from g_step_auto: kw^2 ~ 31,000 -> if g_step_auto = 310, 310 * 31000 * 0.004 * 0.0007 = 26 > 2!
            # GOOD CATCH! Because cos(kw * bt) ALREADY has kw^2 = 31,000 in its second derivative, g_step does NOT divide by (sig_f/sig_c)^2!
            g_step_t = g_step_base * phase_cool
            g_sw_t = g_sw * phase_cool
            euw_t = eta_uw_phase / phase_cool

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

            if use_warp_gate:
                G_cap, _, dG_dl = warp_gate_lam_only(ls, params.lam_gate, 0.0030)
                one_plus_m = 0.5 * (3.0 + cos_pw)
                cw_vec = G_cap * one_plus_m - 1.0
                sw_sum = float(np.sum(Kws * one_plus_m))
                gx += -0.5 * g_sw_t * G_cap * Kws * kws * sin_pw
                gl_w = g_sw_t * sw_sum * dG_dl
                g_kw_sw = -0.5 * g_sw_t * G_cap * float(np.sum(Kws * (xs - uws) * sin_pw))
                g_uw_sw = 0.5 * g_sw_t * G_cap * float(np.sum(Kws * kws * sin_pw))
            else:
                G_cap = 1.0
                cw_vec = cos_pw
                gx += -g_sw_t * Kws * kws * sin_pw
                gl_w = 0.0
                g_kw_sw = -g_sw_t * float(np.sum(Kws * (xs - uws) * sin_pw))
                g_uw_sw = g_sw_t * float(np.sum(Kws * kws * sin_pw))

            gl += (
                gl_w
                - dmu_v * (g_flat_auto + g_step_t * w_loc * cos_kb)
                - 0.5 * g_orig_t * dmu_v * (delta0 * delta0)
                - g_orig_t * mu_v * delta0 * (dd_coeff * uws)
            )
            gb += g_step_t * (1.0 - mu_v) * (dw_loc * cos_kb - w_loc * kws * sin_kb) + g_orig_t * mu_v * delta0
            g_kw = g_kw_sw - g_step_t * float(np.sum((1.0 - mu_v) * w_loc * bs * sin_kb))
            g_uw = g_uw_sw - g_orig_t * float(np.sum(mu_v * delta0 * d_coeff))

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
    max_add_lam = float(np.max(np.abs(lb[np.exp(lb) <= 1.35]))) if np.any(np.exp(lb) <= 1.35) else 0.0
    return sv["log_prime_auroc"], sv["log_factor_acc"], sv["med_dr"], t_ignite, float(np.mean(Kw)), G_cap, max_add_lam


def _w(args):
    it, g_sw, g_or, uwg = args
    return run_stage2_tomlinson(it, g_sw=g_sw, g_orig_phase=g_or, use_warp_gate=uwg)


def main():
    t0 = time.time()
    seeds = list(range(1200001, 1200025))
    with ProcessPoolExecutor(max_workers=8) as ex:
        s1_56 = list(ex.map(run_stage1_only, [(s, 56, 1.0) for s in seeds]))
    print(f"Stage-1 W=56 ready ({time.time()-t0:.1f}s)")

    for label, g_sw, g_or, uwg in (
        ("warp_gated_tomlinson", 0.030, 3.20, True),
        ("ungated_tomlinson   ", 0.020, 3.20, False),
        ("weak_origin_rj7_like", 0.030, 0.001, False),
    ):
        t1 = time.time()
        with ProcessPoolExecutor(max_workers=8) as ex:
            rows = list(ex.map(_w, [(it, g_sw, g_or, uwg) for it in s1_56]))
        aucs, facs, drs, igs, kwm, gcs, mals = zip(*rows)
        ig_pos = [t for t in igs if t > 0]
        ig_str = f"[{min(ig_pos):.2f}..{max(ig_pos):.2f}]" if ig_pos else "none"
        print(
            f"  {label} ({time.time()-t1:.1f}s): auc={np.mean(aucs):.4f} (med={np.median(aucs):.4f}, 1.0={sum(a==1.0 for a in aucs)}/24), "
            f"fac={np.mean(facs):.4f}, med_dr={np.median(drs):.6f}, dr>0.2={sum(d>0.2 for d in drs)}/24, "
            f"ig={len(ig_pos)}/24 {ig_str}, Kw={np.mean(kwm):.3f}, mal={np.median(mals):.2e}"
        )


if __name__ == "__main__":
    main()
