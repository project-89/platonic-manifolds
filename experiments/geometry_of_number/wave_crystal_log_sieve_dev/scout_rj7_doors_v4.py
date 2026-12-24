"""DEV Scout v4 for Experiment R-J7:
Exact 8-sector variational Closed-Loop Wave <-> Crystal Co-Evolution ascending unified F_wc:
- Fixes the accidental 1/kw^2 (~1/25600) freeze on (kw, uw) mobilities (ekw ~ 2.5, euw ~ 0.0012, CFL << 2).
- Strong multiplicative-origin pinning (g_orig = 80.0 vs g_sw = 0.016) eliminates 1-wavelength phase-slip traps.
- Uses R-J6's proven Stage-1 unfolding schedule (r_batch=16, t_cool1=42.0) + gentle degree-balanced operator mobility
  deg_scale = (mean(N_op)/N_op)**0.35 to protect sparse x2/x3 channels without destabilizing Stage 1.
- Tests causal Wave -> Crystal optical-lattice back-action (ClosedLoop vs OpenLoop passive wave observer) under
  matched finite repulsion tau_fine = 0.055 (where open boundaries splay without optical-lattice quantization!),
  plus Frozen-K, Simple-AC, and Repulsion-Stabilized Offline IRLS (repelled_irls_aff), AND checks step-by-step
  autonomous MonotoneOn F_wc ascent on [14.0, 22.0]!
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


def eval_wave_crystal_free_capital(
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
    mu_v, _ = mu_gate(lam)
    F_step = g_step * float(np.sum((1.0 - mu_v) * np.cos(kw * bt)))
    d_coeff = np.exp(-0.5 * lam) - np.exp(0.5 * lam)
    delta0 = d_coeff * uw - bt
    F_orig = -0.5 * g_orig * float(np.sum(mu_v * (delta0 * delta0)))
    return float(F_conf[0]) + F_sw + F_step + F_orig


def run_closed_loop_v4(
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
    deg_scale = (np.mean(N_op) / N_op) ** 0.35

    r_param = 5.0
    r_w = 5.0
    k_obs = 0.015
    sr = math.sqrt(899.0 / (float(W * W) - 1.0))
    sig_hot = 1.45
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
    tau_c, tau_f = 0.30, 0.055

    rng = np.random.default_rng(seed)
    r_batch = 16
    x, y, lam, bt = init_conformal_batch(rng, r_batch, W, M_op)
    K = np.full((r_batch, E), 0.40, dtype=np.float64)

    # Stage 1: R-J6's proven 14000-step coarse crystallization + gentle degree-balanced operator mobility
    dt1 = 0.006
    gd1 = tau_c * beta_a
    for st in range(14000):
        for stage in range(2):
            tp = (st + 0.5 * stage) * dt1
            wc, _ = cosine_cool(tp, 42.0)
            sig = sig_c + (sig_hot - sig_c) * wc
            elb_base = min(eta_lb_coarse, eta_lb_cold1 * ((sig / sig_c) ** 2))
            elb_vec = (elb_base * deg_scale)[None, :]
            ek = 0.0 if tp < 42.0 else eta_k * min(1.0, (tp - 42.0) / 10.0)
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

    # Stage-1 -> Stage-2 carrier-wave seeding (strictly label-free!)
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

    act_mult = (mu_init >= 0.20) & (k_mean_op > 0.20)
    if np.any(act_mult):
        sh_m = -2.0 * np.sinh(0.5 * lb[act_mult])
        uw = float(np.median(bb[act_mult] / sh_m))
    else:
        uw = float(np.min(xb) - s_unit)

    # Local +/-12% phase-lock scan around 2*pi/s_unit so carrier starts locked to global crystal pitch
    kw0 = (2.0 * math.pi) / s_unit
    kw_grid = np.linspace(0.88 * kw0, 1.12 * kw0, 241)
    coh_grid = np.sum(np.cos(np.outer(kw_grid, xb - uw)), axis=1)
    kw = float(kw_grid[int(np.argmax(coh_grid))])
    Kw = np.full(W, 0.80, dtype=np.float64)

    # Stage 2 ([0, 22.0], dt2 = 0.004):
    # - [0, 10.0]: cool sig -> sig_f, tau -> tau_f (0.055)
    # - [6.0, 14.0]: ramp optical-lattice standing wave g_sw: 0 -> 0.018
    # - [14.0, 22.0]: 100% autonomous zero-work 8-sector Wave <-> Crystal co-evolution ascending F_wc!
    dt2 = 0.004
    g_sw_max = 0.018
    g_step_max = 0.16
    g_orig_max = 80.0
    ekw = 1.80
    euw = 0.0010

    min_dF_auto = float("inf")
    prev_F = None

    for st in range(5500):
        for stage in range(2):
            tp = (st + 0.5 * stage) * dt2
            wf, _ = cosine_cool(tp, 10.0)
            sig = sig_f + (sig_c - sig_f) * wf
            tau_t = tau_f + (tau_c - tau_f) * wf
            gd_t = tau_t * beta_a
            sc2 = (sig / sig_c) ** 2
            eu_t = eta_u * sc2
            elb_vec = (eta_lb_fine * sc2) * deg_scale

            if tp <= 6.0:
                ramp_sw = 0.0
            elif tp < 14.0:
                w_off, _ = cosine_cool(tp - 6.0, 8.0)
                ramp_sw = 1.0 - w_off
            else:
                ramp_sw = 1.0

            g_sw_obs = g_sw_max * ramp_sw
            g_step_obs = g_step_max
            g_orig_obs = g_orig_max

            g_sw_back = g_sw_obs if closed_loop_backaction else 0.0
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
            mu_v, dmu_v = mu_gate(ls)
            em_l, ep_l = np.exp(-0.5 * ls), np.exp(0.5 * ls)
            d_coeff = em_l - ep_l
            dd_coeff = -0.5 * (em_l + ep_l)
            delta0 = d_coeff * uws - bs

            gx += -g_sw_back * Kws * kws * sin_pw
            gl += (
                -g_step_back * dmu_v * np.cos(kws * bs)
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
                uwm = uws + 0.5 * dt2 * euw * g_uw
                Kwm = np.maximum(Kw + 0.5 * dt2 * dkw, 1e-30)
            else:
                xb, yb = xb + dt2 * eu_t * gx, yb + dt2 * eu_t * gy
                lb, bb = lb + dt2 * elb_vec * gl, bb + dt2 * elb_vec * gb
                Kb = np.maximum(Kb + dt2 * dk, 1e-30)
                kw = max(kw + dt2 * ekw * g_kw, 0.5)
                uw = uw + dt2 * euw * g_uw
                Kw = np.maximum(Kw + dt2 * dkw, 1e-30)

        # Check autonomous F_wc monotonicity on [14.0, 22.0] for closed_loop + clr!
        t_after = (st + 1) * dt2
        if closed_loop_backaction and bond_mode == "clr" and st >= 3500 and (st % 20 == 0):
            Fc = eval_wave_crystal_free_capital(
                xb, yb, lb, bb, Kb, kw, uw, Kw, edges,
                r_param, r_w, sig_f, g1, gv, gy_c, tau_f, beta_a,
                g_sw_max, g_step_max, g_orig_max, k_obs,
            )
            if prev_F is not None:
                min_dF_auto = min(min_dF_auto, Fc - prev_F)
            prev_F = Fc

    r_wave = (kw * (xb - uw)) / (2.0 * math.pi)
    return r_wave, {
        "kw": kw,
        "uw": uw,
        "n_mult": float(np.sum(np.exp(lb) > 1.35)),
        "min_dF_auto": 0.0 if min_dF_auto == float("inf") else min_dF_auto,
    }


def _d1_v4(seed: int) -> Dict[str, float]:
    w = make_manybody_anonymous_world(seed, W=56, frac_lie=0.25, holdout_frac=0.06)
    r_cl, m_cl = run_closed_loop_v4(w.W, w.M_op, w.obs_edges, seed + 101, True, "clr")
    r_ol, _ = run_closed_loop_v4(w.W, w.M_op, w.obs_edges, seed + 101, False, "clr")
    r_fr, _ = run_closed_loop_v4(w.W, w.M_op, w.obs_edges, seed + 101, True, "frozen")
    r_ac, _ = run_closed_loop_v4(w.W, w.M_op, w.obs_edges, seed + 101, True, "simple_ac")
    r_rep = solve_repelled_irls_oracle(w.W, w.M_op, w.obs_edges, seed + 101)

    ev_cl = eval_log_dirichlet_chi2_sieve(r_cl, w.perm, w.true_int)
    ev_ol = eval_log_dirichlet_chi2_sieve(r_ol, w.perm, w.true_int)
    ev_fr = eval_log_dirichlet_chi2_sieve(r_fr, w.perm, w.true_int)
    ev_ac = eval_log_dirichlet_chi2_sieve(r_ac, w.perm, w.true_int)
    ev_rep = eval_log_dirichlet_chi2_sieve(r_rep, w.perm, w.true_int)
    return {
        "seed": seed,
        "cl_dr": ev_cl["med_dr"], "cl_max": ev_cl["max_dr"], "cl_log": ev_cl["log_prime_auroc"], "cl_fac": ev_cl["log_factor_acc"],
        "nM": m_cl["n_mult"], "min_dF": m_cl["min_dF_auto"],
        "ol_dr": ev_ol["med_dr"], "ol_max": ev_ol["max_dr"], "ol_log": ev_ol["log_prime_auroc"], "ol_fac": ev_ol["log_factor_acc"],
        "fr_dr": ev_fr["med_dr"], "fr_log": ev_fr["log_prime_auroc"],
        "ac_dr": ev_ac["med_dr"], "ac_log": ev_ac["log_prime_auroc"],
        "rep_dr": ev_rep["med_dr"], "rep_log": ev_rep["log_prime_auroc"],
    }


def main() -> None:
    t0 = time.time()
    seeds = DEV_SEEDS[:8]
    with ProcessPoolExecutor(max_workers=8) as ex:
        rows = list(ex.map(_d1_v4, seeds))
    print("=== DOOR 1 V4: 8-SECTOR VARIATIONAL CLOSED-LOOP WAVE <-> CRYSTAL CO-EVOLUTION ===")
    for r in rows:
        print(
            f"s={r['seed']} | CL(dr={r['cl_dr']:.5f},max={r['cl_max']:.4f},logAUC={r['cl_log']:.4f},fac={r['cl_fac']:.2f},nM={int(r['nM'])},minDF={r['min_dF']:.2e}) "
            f"| OL(dr={r['ol_dr']:.5f},max={r['ol_max']:.4f},logAUC={r['ol_log']:.4f},fac={r['ol_fac']:.2f}) "
            f"| AC(log={r['ac_log']:.4f}) | Frz(log={r['fr_log']:.4f}) | RepIRLS(dr={r['rep_dr']:.3f},log={r['rep_log']:.4f})"
        )
    print(
        f"MEANS: CL logAUC={np.mean([r['cl_log'] for r in rows]):.4f} (med_dr={np.median([r['cl_dr'] for r in rows]):.5f}) "
        f"| OL logAUC={np.mean([r['ol_log'] for r in rows]):.4f} (med_dr={np.median([r['ol_dr'] for r in rows]):.5f}) "
        f"| AC={np.mean([r['ac_log'] for r in rows]):.4f} | Frz={np.mean([r['fr_log'] for r in rows]):.4f} "
        f"| RepIRLS={np.mean([r['rep_log'] for r in rows]):.4f}"
    )
    print(f"Elapsed: {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
