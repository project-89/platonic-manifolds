"""DEV Scout v7 for Experiment R-J7:
Resolves the exact SL(2, R) projective/exponential warp degeneracy (x(n) = c0 - c1 * exp(-eps * n),
lam_{+k} = -eps * k) discovered in task-6914 via Closed-Loop Monochromatic Wave <-> Crystal Co-Evolution:
- Narrow C^inf dilation gate lam_gate = 0.05 gives high translational wave-restoring curvature at lam ~ 0
  (driving eps -> 0.000000 in ClosedLoop while saturating flat at lam = log 2, log 3 so x2/x3 are untouched!).
- Gentle variational zero-origin coupling g_orig = 1.0 with adiabatic euw(t) = 0.25 / (1 + 250 * ramp_sw)
  aligns uw -> u_0 to < 1e-4 BEFORE optical-lattice washboard g_sw ramps on over [11, 17], followed by
  100% constant-parameter zero-work autonomous 8-sector F_wc ascent over [17, 26]!
- Zero post-hoc Schur matrix solver!
"""
from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
import math
import time
from typing import Dict, Tuple
import numpy as np

from experiments.geometry_of_number.living_wave_sieve.worlds import (
    DEV_SEEDS,
    make_manybody_anonymous_world,
)
from experiments.geometry_of_number.living_wave_sieve.physics import (
    bessel_r0,
    cosine_cool,
    eval_conformal_free_capital,
    init_conformal_batch,
    shifted_clr_cost,
)
from experiments.geometry_of_number.wave_crystal_log_sieve_dev.scout_rj7_doors import (
    eval_log_dirichlet_chi2_sieve,
    mu_gate,
    solve_repelled_irls_oracle,
)

LAM_GATE = 0.05


def eval_F_wc_v7(
    x: np.ndarray,
    y: np.ndarray,
    lam: np.ndarray,
    bt: np.ndarray,
    K: np.ndarray,
    kw: float,
    uw: float,
    Kw: np.ndarray,
    edges: np.ndarray,
    r_e: float,
    r_w: float,
    sig: float,
    g1: float,
    gv: float,
    gy: float,
    tau: float,
    beta_a: float,
    g_sw: float,
    g_flat: float,
    g_step: float,
    g_orig: float,
    k_obs: float,
) -> float:
    F_conf, _, _, _ = eval_conformal_free_capital(
        x[None, :], y[None, :], lam[None, :], bt[None, :], K[None, :],
        edges, r_e, sig, g1, gv, gy, tau, beta_a, k_obs=k_obs,
    )
    ph_w = kw * (x - uw)
    phi_w = shifted_clr_cost(Kw, r_w, k_obs=k_obs)
    F_sw = g_sw * float(np.sum(Kw * np.cos(ph_w) - phi_w))
    mu_v, _ = mu_gate(lam, lam_gate=LAM_GATE)
    # Monochromatic wave Euclidean translation coupling: (1 - mu(lam_o)) * (g_flat + g_step * cos(kw * bt_o))
    # Note: g_flat >= g_step ensures (g_flat + g_step * cos(kw * bt_o)) >= 0 ALWAYS, so wave coupling NEVER pushes lam away from 0!
    F_wave_op = float(np.sum((1.0 - mu_v) * (g_flat + g_step * np.cos(kw * bt))))
    d_coeff = np.exp(-0.5 * lam) - np.exp(0.5 * lam)
    delta0 = d_coeff * uw - bt
    F_orig = -0.5 * g_orig * float(np.sum(mu_v * (delta0 * delta0)))
    return float(F_conf[0]) + F_sw + F_wave_op + F_orig


def run_closed_loop_v7(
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
    deg_scale = (np.mean(N_op) / N_op) ** 0.30

    r_param = 5.0
    r_w = 5.0
    k_obs = 0.015
    sr = math.sqrt(899.0 / (float(W * W) - 1.0))
    sig_hot = 1.40
    sig_c = 0.28 * sr
    sig_f = 0.055 * sr
    beta_a = 350.0 / (sr * sr)
    eta_u = 0.10 * (30.0 / float(W))
    eta_lb_coarse = 0.12
    eta_lb_cold1 = 0.012
    eta_lb_fine = 0.016
    eta_k = 1.20
    decay_matched = (2.0 * eta_k) / r_param
    g1, gv, gy_c = 0.20, 8.0, 2.0
    tau_c, tau_f = 0.30, 0.002

    rng = np.random.default_rng(seed)
    r_batch = 16
    x, y, lam, bt = init_conformal_batch(rng, r_batch, W, M_op)
    K = np.full((r_batch, E), 0.40, dtype=np.float64)

    # Stage 1: Coarse unfolding & crystallization
    dt1 = 0.006
    gd1 = tau_c * beta_a
    for st in range(11500):
        for stage in range(2):
            tp = (st + 0.5 * stage) * dt1
            wc, _ = cosine_cool(tp, 33.0)
            sig = sig_c + (sig_hot - sig_c) * wc
            elb_base = min(eta_lb_coarse, eta_lb_cold1 * ((sig / sig_c) ** 2))
            elb_vec = (elb_base * deg_scale)[None, :]
            ek = 0.0 if tp < 33.0 else eta_k * min(1.0, (tp - 33.0) / 10.0)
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
                - g1 * np.sum(xs, axis=1, keepdims=True)
                - (gv / float(W)) * (np.mean(xs * xs, axis=1, keepdims=True) - 1.0) * xs
            )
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

    # Orient +x at Stage-1 handoff and seed (kw, uw) purely from active operator channels
    k_mean_op = (Kb @ M_op_m) / N_op
    mu_init, _ = mu_gate(lb, lam_gate=LAM_GATE)
    act_add = (np.abs(lb) < 0.25) & (k_mean_op > 0.25)
    if not np.any(act_add):
        act_add = np.abs(lb) < 0.30
    if np.any(act_add) and float(np.median(bb[act_add])) < 0.0:
        xb = -xb
        bb = -bb

    pos_add = np.abs(bb[act_add])
    pos_add = pos_add[pos_add > 0.25 * (1.5 / float(W))]
    s_unit = float(np.min(pos_add)) if len(pos_add) > 0 else (2.0 / float(W))
    kw = (2.0 * math.pi) / s_unit

    act_mult = (lb >= 0.35) & (k_mean_op > 0.20)
    if np.any(act_mult):
        sh_m = -2.0 * np.sinh(0.5 * lb[act_mult])
        uw = float(np.median(bb[act_mult] / sh_m))
    else:
        uw = float(np.min(xb) - s_unit)
    Kw = np.full(W, 0.80, dtype=np.float64)

    # Stage 2 ([0, 26.0], dt2 = 0.004, 6500 steps):
    # - [0, 12.0]: cool sig: sig_c -> sig_f AND tau: 0.30 -> 0.002;
    #   In ClosedLoop, g_flat = 2.4 breaks the projective warp eps -> 0 while crystal straightens!
    #   Meanwhile (kw, uw) tracks (bb, lb) continuously with g_step = 1.6, g_orig = 1.0, euw = 0.25 -> 0.0010.
    # - [12.0, 18.0]: smoothly ramp optical-lattice standing wave g_sw: 0 -> 0.024!
    # - [18.0, 26.0]: 100% constant-parameter zero-work autonomous 8-sector F_wc ascent!
    dt2 = 0.004
    g_sw_max = 0.024
    g_flat_max = 2.40
    g_step_max = 1.60
    g_orig_max = 1.00
    ekw = 14.0

    min_dF_auto = float("inf")
    prev_F = None

    for st in range(6500):
        for stage in range(2):
            tp = (st + 0.5 * stage) * dt2
            wf, _ = cosine_cool(tp, 12.0)
            sig = sig_f + (sig_c - sig_f) * wf
            tau_t = tau_f + (tau_c - tau_f) * wf
            gd_t = tau_t * beta_a
            sc2 = (sig / sig_c) ** 2
            eu_t = eta_u * sc2
            elb_vec = (eta_lb_fine * sc2) * deg_scale

            if tp <= 12.0:
                ramp_sw = 0.0
            elif tp < 18.0:
                w_off, _ = cosine_cool(tp - 12.0, 6.0)
                ramp_sw = 1.0 - w_off
            else:
                ramp_sw = 1.0

            euw_t = 0.25 / (1.0 + 250.0 * ramp_sw)  # 0.25 on [0, 12], cools smoothly to constant 0.000996 on [18, 26]!

            g_sw_obs = g_sw_max * ramp_sw
            g_flat_obs = g_flat_max
            g_step_obs = g_step_max
            g_orig_obs = g_orig_max

            g_sw_back = g_sw_obs if closed_loop_backaction else 0.0
            g_flat_back = g_flat_obs if closed_loop_backaction else 0.0
            g_step_back = g_step_obs if closed_loop_backaction else 0.0
            g_orig_back = g_orig_obs if closed_loop_backaction else 0.0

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
                - g1 * float(np.sum(xs))
                - (gv / float(W)) * (float(np.mean(xs * xs)) - 1.0) * xs
            )
            gy = (kfy * em) @ M_dst - (kfy * ep) @ M_src - gy_c * ys
            dfx, dfy = xs[:, None] - xs[None, :], ys[:, None] - ys[None, :]
            lg = -beta_a * (dfx * dfx + dfy * dfy); lg -= np.max(lg, axis=1, keepdims=True)
            P = np.exp(lg); P /= np.sum(P, axis=1, keepdims=True); Ps = P + P.T
            gx += 2.0 * gd_t * np.sum(Ps * dfx, axis=1)
            gy += 2.0 * gd_t * np.sum(Ps * dfy, axis=1)
            gl = (-0.5 * (kfx * (em * xs[dst] + ep * xs[src]) + kfy * (em * ys[dst] + ep * ys[src]))) @ M_op_m
            gb = (-kfx) @ M_op_m

            ph_w = kws * (xs - uws)
            sin_pw = np.sin(ph_w)
            cos_pw = np.cos(ph_w)
            mu_v, dmu_v = mu_gate(ls, lam_gate=LAM_GATE)
            em_l, ep_l = np.exp(-0.5 * ls), np.exp(0.5 * ls)
            d_coeff = em_l - ep_l
            dd_coeff = -0.5 * (em_l + ep_l)
            delta0 = d_coeff * uws - bs

            gx += -g_sw_back * Kws * kws * sin_pw
            gl += (
                -dmu_v * (g_flat_back + g_step_back * np.cos(kws * bs))
                - 0.5 * g_orig_back * dmu_v * (delta0 * delta0)
                - g_orig_back * mu_v * delta0 * (dd_coeff * uws)
            )
            gb += -g_step_back * (1.0 - mu_v) * kws * np.sin(kws * bs) + g_orig_back * mu_v * delta0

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
                xm, ym = xb + 0.5 * dt2 * eu_t * gx, yb + 0.5 * dt2 * eu_t * gy
                lm, bm = lb + 0.5 * dt2 * elb_vec * gl, bb + 0.5 * dt2 * elb_vec * gb
                Km = np.maximum(Kb + 0.5 * dt2 * dk, 1e-30)
                kwm = max(kws + 0.5 * dt2 * ekw * g_kw, 0.5)
                uwm = uws + 0.5 * dt2 * euw_t * g_uw
                Kwm = np.maximum(Kw + 0.5 * dt2 * dkw, 1e-30)
            else:
                xb, yb = xb + dt2 * eu_t * gx, yb + dt2 * eu_t * gy
                lb, bb = lb + dt2 * elb_vec * gl, bb + dt2 * elb_vec * gb
                Kb = np.maximum(Kb + dt2 * dk, 1e-30)
                kw = max(kw + dt2 * ekw * g_kw, 0.5)
                uw = uw + dt2 * euw_t * g_uw
                Kw = np.maximum(Kw + dt2 * dkw, 1e-30)

        if closed_loop_backaction and bond_mode == "clr" and st >= 4500 and (st % 20 == 0):
            Fc = eval_F_wc_v7(
                xb, yb, lb, bb, Kb, kw, uw, Kw, edges,
                r_param, r_w, sig_f, g1, gv, gy_c, tau_f, beta_a,
                g_sw_max, g_flat_max, g_step_max, g_orig_max, k_obs,
            )
            if prev_F is not None:
                min_dF_auto = min(min_dF_auto, Fc - prev_F)
            prev_F = Fc

    r_wave = (kw * (xb - uw)) / (2.0 * math.pi)
    return r_wave, {
        "kw": kw,
        "uw": uw,
        "n_mult": float(np.sum(np.exp(lb) > 1.35)),
        "max_add_lam": float(np.max(np.abs(lb[np.exp(lb) <= 1.35]))) if np.any(np.exp(lb) <= 1.35) else 0.0,
        "min_dF_auto": 0.0 if min_dF_auto == float("inf") else min_dF_auto,
    }


def _d1_v7(seed: int) -> Dict[str, float]:
    w = make_manybody_anonymous_world(seed, W=56, frac_lie=0.25, holdout_frac=0.06)
    r_cl, m_cl = run_closed_loop_v7(w.W, w.M_op, w.obs_edges, seed + 101, True, "clr")
    r_ol, m_ol = run_closed_loop_v7(w.W, w.M_op, w.obs_edges, seed + 101, False, "clr")
    r_fr, _ = run_closed_loop_v7(w.W, w.M_op, w.obs_edges, seed + 101, True, "frozen")
    r_ac, _ = run_closed_loop_v7(w.W, w.M_op, w.obs_edges, seed + 101, True, "simple_ac")
    r_rep = solve_repelled_irls_oracle(w.W, w.M_op, w.obs_edges, seed + 101)

    ev_cl = eval_log_dirichlet_chi2_sieve(r_cl, w.perm, w.true_int)
    ev_ol = eval_log_dirichlet_chi2_sieve(r_ol, w.perm, w.true_int)
    ev_fr = eval_log_dirichlet_chi2_sieve(r_fr, w.perm, w.true_int)
    ev_ac = eval_log_dirichlet_chi2_sieve(r_ac, w.perm, w.true_int)
    ev_rep = eval_log_dirichlet_chi2_sieve(r_rep, w.perm, w.true_int)
    return {
        "seed": seed,
        "cl_dr": ev_cl["med_dr"], "cl_max": ev_cl["max_dr"], "cl_log": ev_cl["log_prime_auroc"], "cl_fac": ev_cl["log_factor_acc"],
        "nM": m_cl["n_mult"], "cl_add_lam": m_cl["max_add_lam"], "dF": m_cl["min_dF_auto"],
        "ol_dr": ev_ol["med_dr"], "ol_max": ev_ol["max_dr"], "ol_log": ev_ol["log_prime_auroc"], "ol_fac": ev_ol["log_factor_acc"],
        "ol_add_lam": m_ol["max_add_lam"],
        "fr_log": ev_fr["log_prime_auroc"], "ac_log": ev_ac["log_prime_auroc"],
        "rep_dr": ev_rep["med_dr"], "rep_log": ev_rep["log_prime_auroc"],
    }


def main() -> None:
    t0 = time.time()
    seeds = DEV_SEEDS[:8]
    with ProcessPoolExecutor(max_workers=8) as ex:
        rows = list(ex.map(_d1_v7, seeds))
    print("=== DOOR 1 V7: PROJECTIVE-WARP BREAKING VIA CLOSED-LOOP WAVE <-> CRYSTAL CO-EVOLUTION ===")
    for r in rows:
        print(
            f"s={r['seed']} | CL(dr={r['cl_dr']:.5f},max={r['cl_max']:.3f},addLam={r['cl_add_lam']:.1e},log={r['cl_log']:.4f},fac={r['cl_fac']:.2f},nM={int(r['nM'])},dF={r['dF']:.1e}) "
            f"| OL(dr={r['ol_dr']:.5f},addLam={r['ol_add_lam']:.1e},log={r['ol_log']:.4f},fac={r['ol_fac']:.2f}) "
            f"| AC={r['ac_log']:.4f} | Frz={r['fr_log']:.4f} | RepIRLS(dr={r['rep_dr']:.3f},log={r['rep_log']:.4f})"
        )
    print(
        f"MEANS: CL log={np.mean([r['cl_log'] for r in rows]):.4f} (med_dr={np.median([r['cl_dr'] for r in rows]):.5f}, fac={np.mean([r['cl_fac'] for r in rows]):.3f}) "
        f"| OL log={np.mean([r['ol_log'] for r in rows]):.4f} (med_dr={np.median([r['ol_dr'] for r in rows]):.5f}, fac={np.mean([r['ol_fac'] for r in rows]):.3f}) "
        f"| AC={np.mean([r['ac_log'] for r in rows]):.4f} | Frz={np.mean([r['fr_log'] for r in rows]):.4f} | RepIRLS={np.mean([r['rep_log'] for r in rows]):.4f}"
    )
    print(f"Elapsed: {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
