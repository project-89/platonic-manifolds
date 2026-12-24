"""DEV Scout for Experiment R-J7: Tackling Door 1 (Closed-Loop Wave-Crystal Co-Evolution + Repelled IRLS)
and Door 2 (Logarithmic Multi-Bounce Dirichlet Sum-Frequency Wave Sieve & Unordered Euler-Product Cavity).

Strictly executes on DEV_SEEDS (1200001..1200008). Permanently preserved in wave_crystal_log_sieve_dev/.
"""
from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
import math
import time
from typing import Dict, Tuple
import numpy as np
from scipy.special import i0e, i1e

from experiments.geometry_of_number.living_wave_sieve.worlds import (
    DEV_SEEDS,
    is_prime,
    make_manybody_anonymous_world,
    make_waveguide_device_world,
    prime_factors_le,
)
from experiments.geometry_of_number.living_wave_sieve.physics import (
    WaveguideSieveParams,
    airy_pos,
    airy_zero_dc,
    bessel_r0,
    cosine_cool,
    evolve_waveguide_irises,
    eval_waveguide_readout,
    init_conformal_batch,
    lock_carrier_wave,
    solve_schur_hookean_collective_mode,
    stormer_verlet_wave,
)


def mu_gate(lam: np.ndarray, lam_gate: float = 0.25) -> Tuple[np.ndarray, np.ndarray]:
    """Smooth C^inf dilation gate mu(lam) = sinh^2(lam/2) / (lg^2 + sinh^2(lam/2)) and d(mu)/d(lam)."""
    sh = np.sinh(0.5 * lam)
    ch = np.cosh(0.5 * lam)
    sh2 = sh * sh
    lg2 = lam_gate * lam_gate
    den = lg2 + sh2
    mu = sh2 / den
    dmu = (lg2 * sh * ch) / (den * den)
    return mu, dmu


def eval_log_dirichlet_chi2_sieve(
    r_all: np.ndarray,
    perm: np.ndarray,
    true_int: np.ndarray,
    n_start: int = 25,
    gamma_max: float = 420.0,
    n_freq: int = 512,
) -> Dict[str, float]:
    """Door 2 on Emergent Graph Coordinates: Pure Logarithmic Sum-Frequency (Chi^(2) Dirichlet Wave) Sieve!

    Maps emergent positive wave coordinates r_a -> u_a = log(r_a), excites ONE collective symplectic
    standing-wave spectrum Psi(gamma_k) = sum_a exp(-i gamma_k u_a), squares the collective wave
    Psi_2(gamma_k) = Psi(gamma_k)^2 (chi^(2) sum-frequency u_a + u_b = log(a * b) — ZERO division r_n / r_d!),
    and projects back onto test log-coordinates u_v = log(r_v).
    """
    W = len(r_all)
    tr = np.arange(1, W + 1, dtype=np.float64)
    med_dr = float(np.median(np.abs(r_all[perm] - tr)))
    max_dr = float(np.max(np.abs(r_all[perm] - tr)))

    cands = np.where(r_all >= 1.6)[0]
    if len(cands) < 5:
        return {"med_dr": med_dr, "max_dr": max_dr, "log_prime_auroc": 0.5, "lin_prime_auroc": 0.5, "log_factor_acc": 0.0}

    rc = np.clip(r_all[cands], 1.6, 1e4)
    uc = np.log(rc)

    # Symplectic frequency bank gamma_k in (0, gamma_max] with Gaussian spectral window
    gammas = np.linspace(1.0, gamma_max, n_freq, dtype=np.float64)
    sigma_g = 0.42 * gamma_max
    w_g = np.exp(-0.5 * ((gammas / sigma_g) ** 2))
    w_g /= float(np.sum(w_g))

    # Collective Dirichlet wave Psi(gamma_k) = sum_a q_int(a) * exp(-i gamma_k u_a)
    cos_int, _ = stormer_verlet_wave(rc)
    q_int = (0.04) / (1.0 - 1.6 * cos_int + 0.64)  # Airy integer sharpness gamma=0.80
    ph_mat = np.outer(gammas, uc)  # (n_freq, n_cands)
    psi_re = np.cos(ph_mat) @ q_int
    psi_im = -np.sin(ph_mat) @ q_int

    # Nonlinear chi^(2) second-harmonic wave bus: Psi(gamma)^2 = (re^2 - im^2) + i (2 re im)
    psi2_re = psi_re * psi_re - psi_im * psi_im
    psi2_im = 2.0 * psi_re * psi_im

    p_log, c_log = [], []
    p_lin, c_lin = [], []
    f_hits, f_tot = 0, 0
    for nv in range(n_start, W + 1):
        if math.gcd(nv, 6) != 1:
            continue
        vid = int(perm[nv - 1])
        rv = float(r_all[vid])
        if rv <= 1.2:
            sil_log = -10.0
            sil_lin = -1.0
        else:
            uv = math.log(rv)
            # Collective chi^(2) Dirichlet echo at u_v (ZERO loop over pairs, ZERO division rv / rc!)
            echo_chi2 = float(np.sum(w_g * (psi2_re * np.cos(gammas * uv) - psi2_im * np.sin(gammas * uv))))
            sil_log = -echo_chi2

            # Also compare linear symplectic sieve on the same emergent wave ruler
            pm = (rc * rc <= rv + 0.5).astype(np.float64)
            cos_rp, _ = stormer_verlet_wave(rv / np.maximum(rc, 0.5))
            rp = 0.04 / (1.0 - 1.6 * cos_rp + 0.64)
            sil_lin = -float(np.max(q_int * pm * rp)) if np.any(pm > 0.0) else -1.0

        if is_prime(nv):
            p_log.append(sil_log)
            p_lin.append(sil_lin)
        else:
            c_log.append(sil_log)
            c_lin.append(sil_lin)
            f_tot += 1
            if rv > 1.2:
                # Logarithmic difference resonance: u_v - u_a in {u_b} via single wave cross-correlation!
                # Re[Psi(gamma) * exp(+i gamma (u_v - u_a))] peaks iff u_v - u_a = u_b (i.e. a * b = n)!
                u_rem = uv - uc  # (n_cands,)
                rem_ph = np.outer(gammas, u_rem)
                rem_match = (w_g * psi_re) @ np.cos(rem_ph) - (w_g * psi_im) @ np.sin(rem_ph)
                valid_f = (uc <= 0.5 * uv + 0.05).astype(np.float64)
                sc_f = q_int * valid_f * np.maximum(rem_match, 0.0)
                if float(np.max(sc_f)) > 0.0:
                    pf_pred = int(true_int[int(cands[int(np.argmax(sc_f))])])
                    if pf_pred in prime_factors_le(nv, nv):
                        f_hits += 1

    def auc(pos_l, neg_l):
        pa, na = np.array(pos_l), np.array(neg_l)
        wins = sum(float(np.sum(p > na)) + 0.5 * float(np.sum(p == na)) for p in pa)
        return float(wins / max(1, len(pa) * len(na)))

    return {
        "med_dr": med_dr,
        "max_dr": max_dr,
        "log_prime_auroc": auc(p_log, c_log),
        "lin_prime_auroc": auc(p_lin, c_lin),
        "log_factor_acc": float(f_hits / max(1, f_tot)),
    }


def run_closed_loop_wave_crystal(
    W: int,
    M_op: int,
    edges: np.ndarray,
    seed: int,
    closed_loop_backaction: bool = True,
    bond_mode: str = "clr",
) -> Tuple[np.ndarray, Dict[str, float]]:
    """Door 1: Closed-loop Wave <-> Crystal Co-Evolution with channel-degree-normalized operator mobility
    and direct wave-phase ruler readout r_i = k_w * (x_i - u_w) / (2 * pi) (ZERO post-hoc Schur solver!)."""
    E = len(edges)
    src, dst, op = edges[:, 0], edges[:, 1], edges[:, 2]
    M_dst = np.zeros((E, W), dtype=np.float64); M_dst[np.arange(E), dst] = 1.0
    M_src = np.zeros((E, W), dtype=np.float64); M_src[np.arange(E), src] = 1.0
    M_op_m = np.zeros((E, M_op), dtype=np.float64); M_op_m[np.arange(E), op] = 1.0
    N_op = np.maximum(np.sum(M_op_m, axis=0), 1.0)  # (M_op,) constant observed edge count per channel!

    r_param = 5.0
    k_obs = 0.015
    sr = math.sqrt(899.0 / (float(W * W) - 1.0))
    sig_hot = 1.40
    sig_c = 0.28 * sr
    sig_f = 0.055 * sr
    beta_a = 350.0 / (sr * sr)
    eta_u = 0.10 * (30.0 / float(W))
    elb_per_edge1 = 0.48
    elb_per_edge2 = 0.35
    eta_k = 1.20
    decay_matched = (2.0 * eta_k) / r_param
    g1, gv, gy_c = 0.20, 8.0, 2.0
    tau_c, tau_f = 0.30, 0.04

    rng = np.random.default_rng(seed)
    r_batch = 10
    x, y, lam, bt = init_conformal_batch(rng, r_batch, W, M_op)
    K = np.full((r_batch, E), 0.40, dtype=np.float64)

    # Stage 1: Coarse crystallization with degree-normalized operator mobility!
    dt1 = 0.006
    gd1 = tau_c * beta_a
    for st in range(11000):
        for stage in range(2):
            tp = (st + 0.5 * stage) * dt1
            wc, _ = cosine_cool(tp, 32.0)
            sig = sig_c + (sig_hot - sig_c) * wc
            elb_vec = np.minimum(0.14, elb_per_edge1 * ((sig / sig_c) ** 2) / N_op)[None, :]
            ek = 0.0 if tp < 32.0 else eta_k * min(1.0, (tp - 32.0) / 10.0)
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

    # Select highest-capital Stage-1 state (enforce positive additive orientation)
    ep, em = np.exp(0.5 * lam)[:, op], np.exp(-0.5 * lam)[:, op]
    d2 = (em * x[:, dst] - ep * x[:, src] - bt[:, op]) ** 2 + (em * y[:, dst] - ep * y[:, src]) ** 2
    c1 = (sig_c * sig_c - d2) / (sig_c * sig_c + d2)
    dfx, dfy = x[:, :, None] - x[:, None, :], y[:, :, None] - y[:, None, :]
    lg = -beta_a * (dfx * dfx + dfy * dfy)
    mx = np.max(lg, axis=2, keepdims=True)
    sum_lse = np.sum(mx[:, :, 0] + np.log(np.mean(np.exp(lg - mx), axis=2)), axis=1)
    best = int(np.argmax(np.sum(K * c1, axis=1) - tau_c * sum_lse))

    xb = x[best].copy()
    yb = y[best].copy()
    lb = lam[best].copy()
    bb = bt[best].copy()
    Kb = K[best].copy()

    # Orient crystal so additive steps point right (+x)
    mu_init, _ = mu_gate(lb)
    add_mask = mu_init < 0.25
    if np.any(add_mask):
        if float(np.median(bb[add_mask])) < 0.0:
            xb = -xb
            bb = -bb

    # Initialize live carrier wave (k_w, u_w, K_w) blindly from Stage-1 operator shifts & fixed points
    add_shifts = np.abs(bb[add_mask]) if np.any(add_mask) else np.array([2.0 / float(W)])
    s_min = max(float(np.min(add_shifts[add_shifts > 1e-4])) if np.any(add_shifts > 1e-4) else (2.0 / float(W)), 1e-3)
    kw_grid = np.linspace(0.5 * (2.0 * math.pi / s_min), 1.45 * (2.0 * math.pi / s_min), 400)
    # Octave-safe fundamental lock on additive shifts
    c_sh = np.mean(np.cos(np.outer(kw_grid, add_shifts)), axis=1)
    c_half = np.maximum(np.mean(np.cos(np.outer(0.5 * kw_grid, add_shifts)), axis=1), 0.0)
    kw = float(kw_grid[int(np.argmax(c_sh - 0.35 * (c_half ** 2)))])

    mult_mask = mu_init >= 0.25
    if np.any(mult_mask):
        sh_m = -2.0 * np.sinh(0.5 * lb[mult_mask])
        uw = float(np.median(bb[mult_mask] / np.where(np.abs(sh_m) > 1e-4, sh_m, 1.0)))
    else:
        uw = float(np.min(xb) - (2.0 * math.pi / kw))
    Kw = np.full(W, 0.50, dtype=np.float64)

    # Stage 2: Closed-Loop Wave <-> Crystal Co-Evolution ascending unified F_wc!
    dt2 = 0.004
    g_sw = 0.035 if closed_loop_backaction else 0.0
    g_step = 0.25 if closed_loop_backaction else 0.0
    g_orig = 4.0 if closed_loop_backaction else 0.0
    # Wave observer always evolves (even in open_loop_no_backaction so the causal difference is strictly Wave->Crystal force!)
    g_sw_obs = 0.035
    g_step_obs = 0.25
    g_orig_obs = 4.0
    r_w = 5.0

    for st in range(7500):
        for stage in range(2):
            tp = (st + 0.5 * stage) * dt2
            wf, _ = cosine_cool(tp, 15.0)
            sig = sig_f + (sig_c - sig_f) * wf
            tau_t = tau_f + (tau_c - tau_f) * wf
            gd_t = tau_t * beta_a
            sc2 = (sig / sig_c) ** 2
            eu_t = eta_u * sc2
            elb_vec = (elb_per_edge2 * sc2) / N_op
            # Wave mobilities scaled by 1/kw^2 so wave phase updates stay CFL-invariant (< 0.15)!
            ekw_t = 0.08 * sc2 / max(kw * kw, 1.0)
            euw_t = 0.20 * sc2 / max(kw * kw, 1.0)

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
            gx = (kfx * em) @ M_dst - (kfx * ep) @ M_src - g1 * float(np.sum(xs)) - (gv / float(W)) * (float(np.mean(xs * xs)) - 1.0) * xs
            gy = (kfy * em) @ M_dst - (kfy * ep) @ M_src - gy_c * ys
            dfx, dfy = xs[:, None] - xs[None, :], ys[:, None] - ys[None, :]
            lg = -beta_a * (dfx * dfx + dfy * dfy); lg -= np.max(lg, axis=1, keepdims=True)
            P = np.exp(lg); P /= np.sum(P, axis=1, keepdims=True); Ps = P + P.T
            gx += 2.0 * gd_t * np.sum(Ps * dfx, axis=1)
            gy += 2.0 * gd_t * np.sum(Ps * dfy, axis=1)
            gl = (-0.5 * (kfx * (em * xs[dst] + ep * xs[src]) + kfy * (em * ys[dst] + ep * ys[src]))) @ M_op_m
            gb = (-kfx) @ M_op_m

            # Wave-Crystal Interaction Terms
            ph_w = kws * (xs - uws)
            sin_pw = np.sin(ph_w)
            cos_pw = np.cos(ph_w)
            mu_v, dmu_v = mu_gate(ls)
            em_l, ep_l = np.exp(-0.5 * ls), np.exp(0.5 * ls)
            d_coeff = em_l - ep_l  # -2 sinh(lam / 2)
            dd_coeff = -0.5 * (em_l + ep_l)  # -cosh(lam / 2)
            delta0 = d_coeff * uws - bs

            # Back-action onto crystal (x, lam, bt) — ZERO when closed_loop_backaction=False!
            gx += -g_sw * Kws * kws * sin_pw
            gl += (
                -g_step * dmu_v * np.cos(kws * bs)
                - 0.5 * g_orig * dmu_v * (delta0 * delta0)
                - g_orig * mu_v * delta0 * (dd_coeff * uws)
            )
            gb += -g_step * (1.0 - mu_v) * kws * np.sin(kws * bs) + g_orig * mu_v * delta0

            # Wave gradients (kw, uw, Kw)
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
                kwm = max(kws + 0.5 * dt2 * ekw_t * g_kw, 0.5)
                uwm = uws + 0.5 * dt2 * euw_t * g_uw
                Kwm = np.maximum(Kw + 0.5 * dt2 * dkw, 1e-30)
            else:
                xb, yb = xb + dt2 * eu_t * gx, yb + dt2 * eu_t * gy
                lb, bb = lb + dt2 * elb_vec * gl, bb + dt2 * elb_vec * gb
                Kb = np.maximum(Kb + dt2 * dk, 1e-30)
                kw = max(kw + dt2 * ekw_t * g_kw, 0.5)
                uw = uw + dt2 * euw_t * g_uw
                Kw = np.maximum(Kw + dt2 * dkw, 1e-30)

    # Direct live wave-phase ruler readout (ZERO post-hoc Schur matrix solver!)
    r_wave = (kw * (xb - uw)) / (2.0 * math.pi)
    return r_wave, {"kw": kw, "uw": uw, "n_mult": float(np.sum(np.exp(lb) > 1.35)), "max_exp_lam": float(np.max(np.exp(lb)))}


def solve_repelled_irls_oracle(W: int, M_op: int, edges: np.ndarray, seed: int) -> np.ndarray:
    """Audit P2-1 Upgrade: Multi-start global Cauchy-IRLS WITH pairwise Boltzmann vertex repulsion!"""
    rng = np.random.default_rng(seed + 777)
    src, dst, op = edges[:, 0], edges[:, 1], edges[:, 2]
    E = len(edges)
    sr = math.sqrt(899.0 / (float(W * W) - 1.0))
    beta_a = 350.0 / (sr * sr)
    gl_grid = np.linspace(0.0, 1.25, 51)
    best_obj = -float("inf")
    best_r = np.ones(W, dtype=np.float64)

    for _ in range(6):
        x = rng.normal(0.0, 1.0, size=W)
        x = (x - np.mean(x)) / max(float(np.std(x)), 1e-6)
        lam = rng.uniform(0.0, 0.9, size=M_op)
        bt = rng.normal(0.0, 0.2, size=M_op)
        w = np.ones(E, dtype=np.float64)
        for it in range(80):
            ep, em = np.exp(0.5 * lam[op]), np.exp(-0.5 * lam[op])
            # Linearized Boltzmann repulsion Laplacian + Cauchy edge Hessian
            dfx = x[:, None] - x[None, :]
            lg = -beta_a * (dfx * dfx); lg -= np.max(lg, axis=1, keepdims=True)
            P = np.exp(lg); P /= np.sum(P, axis=1, keepdims=True)
            tau_it = 0.25 if it < 40 else 0.04
            f_rep = 2.0 * tau_it * beta_a * np.sum((P + P.T) * dfx, axis=1)

            H = 0.05 * np.eye(W, dtype=np.float64)
            rhs = 0.05 * x + 0.08 * f_rep
            np.add.at(H, (dst, dst), w * em * em)
            np.add.at(H, (src, src), w * ep * ep)
            np.add.at(H, (dst, src), -w * em * ep)
            np.add.at(H, (src, dst), -w * em * ep)
            np.add.at(rhs, dst, w * em * bt[op])
            np.add.at(rhs, src, -w * ep * bt[op])
            xn = np.linalg.solve(H, rhs)
            xn -= np.mean(xn)
            sd = float(np.std(xn))
            if sd > 1e-6:
                x = xn / sd
            for o in range(M_op):
                m = op == o
                xs_m, xd_m, wm = x[src[m]], x[dst[m]], w[m]
                ws = max(float(np.sum(wm)), 1e-8)
                d_mat = np.exp(-0.5 * gl_grid)[:, None] * xd_m[None, :] - np.exp(0.5 * gl_grid)[:, None] * xs_m[None, :]
                gb_vec = (d_mat @ wm) / ws
                errs = np.sum(wm[None, :] * ((d_mat - gb_vec[:, None]) ** 2), axis=1)
                bi = int(np.argmin(errs))
                lam[o], bt[o] = float(gl_grid[bi]), float(gb_vec[bi])
            dx = np.exp(-0.5 * lam[op]) * x[dst] - np.exp(0.5 * lam[op]) * x[src] - bt[op]
            sig = max(float(np.median(np.abs(dx))) * 1.4826, 0.03 * sr)
            w = 1.0 / (1.0 + (dx / sig) ** 2)

        dx = np.exp(-0.5 * lam[op]) * x[dst] - np.exp(0.5 * lam[op]) * x[src] - bt[op]
        dfx = x[:, None] - x[None, :]
        lg = -beta_a * (dfx * dfx); mx = np.max(lg, axis=1, keepdims=True)
        lse = np.sum(mx[:, 0] + np.log(np.mean(np.exp(lg - mx), axis=1)))
        obj = -float(np.sum(np.log1p((dx / (0.055 * sr)) ** 2))) - 0.04 * lse
        if obj > best_obj:
            best_obj = obj
            best_r = solve_schur_hookean_collective_mode(W, M_op, edges, x, lam, w, n_iter=400)
    return best_r


def run_unordered_log_dirichlet_cavity(seed: int) -> Dict[str, float]:
    """Door 2 on Unordered 300-Resonator Cloud: Multi-Bounce Logarithmic Dirichlet Sum-Frequency Cavity
    vs Shuffled Spatial Waveguide Cascade + Emergent Euler-Product Zeta Fidelity!"""
    w = make_waveguide_device_world(seed, d_max=53)
    rng = np.random.default_rng(seed + 909)
    # SHUFFLE the 300 physical resonators completely randomly so spatial upstream order is DESTROYED!
    perm_t = rng.permutation(len(w.tubes))
    tubes_u = w.tubes[perm_t]
    isp_u = w.is_prime_tube[perm_t]
    tlab_u = w.tube_int_label[perm_t]

    params = WaveguideSieveParams()
    w_est, kc = lock_carrier_wave(w.train_pulses, mode="clr", params=params)
    lam_est = (2.0 * math.pi) / w_est

    # 1. R-J6 Spatial Waveguide Cascade on the UNORDERED resonator cloud!
    k_spat_shuf = evolve_waveguide_irises(tubes_u, w.train_pulses, kc, w_est, mode="clr", cascade=True, params=params)
    ev_spat_shuf = eval_waveguide_readout(
        tubes_u, k_spat_shuf, isp_u, tlab_u, w.prime_pulses, w.chard_pulses, w.cgen_pulses, w.cgen_ints, w.d_max, params
    )

    # 2. Door 2: Order-Free Multi-Bounce Logarithmic Dirichlet Sum-Frequency Cavity!
    n_cav = len(tubes_u)
    r_est = np.maximum(tubes_u / lam_est, 1.2)
    u_cav = np.log(r_est)
    q_car = airy_pos(w_est * tubes_u, params.gamma_carrier)
    c_car_ac = airy_zero_dc(w_est * tubes_u, params.gamma_carrier)

    # Pulse-driven carrier confirmation on each cavity (zero integer labels!)
    w_all = kc / max(float(np.sum(kc)), 1e-12)
    keep = w_all > (0.02 / len(w.train_pulses))
    p_act = w.train_pulses[keep]
    w_norm = w_all[keep]; w_norm /= float(np.sum(w_norm))
    th_sub = 2.0 * math.pi * (p_act[None, :] / tubes_u[:, None])
    inv_rho = np.minimum((2.0 * math.pi) / np.maximum(w_est * tubes_u, 1e-6), 1.0)
    c_pulse_raw = np.clip(((q_car[:, None] * airy_zero_dc(th_sub, params.gamma_sub)) @ w_norm) / np.maximum(inv_rho, 1e-3), -1.0, 1.0)
    # Unshadowed pulse resonance identifies integer-wavelength cavities (primes + composites ~ +0.85, defects < 0)

    # Broadband damped Dirichlet wave bus s_k = sigma + i * gamma_k (sigma = 2.0 => |Psi| < 0.67 < 1 always!)
    sigma_d = 2.0
    gamma_max = 820.0
    n_freq = 768
    gammas = np.linspace(0.0, gamma_max, n_freq, dtype=np.float64)
    sig_win = 0.36 * gamma_max
    w_win = np.exp(-0.5 * ((gammas / sig_win) ** 2))
    w_win[0] *= 0.5  # half-weight at gamma=0 for cosine integral over [-Gamma, Gamma]
    w_win /= float(np.sum(w_win))

    decay_u = np.exp(-sigma_d * u_cav)  # a^{-2}
    grow_u = np.exp(sigma_d * u_cav)    # a^{+2}
    ph_u = np.outer(gammas, u_cav)      # (n_freq, 300)
    cos_ph = np.cos(ph_u)
    sin_ph = np.sin(ph_u)

    eta_cav = 0.125 * params.r_cav
    dt = 0.12

    def run_log_mode(mode_name: str) -> np.ndarray:
        kv = np.full(n_cav, 0.80, dtype=np.float64)
        for _ in range(320):
            for st in range(2):
                ks = kv if st == 0 else km
                ap = 1.0 - np.exp(-params.alpha_abs * np.maximum(ks, 0.0))
                # Emit into shared Dirichlet bus Psi(2 + i gamma) = sum_a (ap_a * q_car_a * e^{-2 u_a}) e^{-i gamma u_a}
                em_w = ap * q_car * decay_u
                psi_re = cos_ph @ em_w
                psi_im = -sin_ph @ em_w
                # Multi-bounce Fabry-Perot feedback E(s) = Psi(s)^2 / (1 - Psi(s))!
                psi2_re = psi_re * psi_re - psi_im * psi_im
                psi2_im = 2.0 * psi_re * psi_im
                d_re = 1.0 - psi_re
                d_im = -psi_im
                d_norm2 = np.maximum(d_re * d_re + d_im * d_im, 0.04)
                eb_re = (psi2_re * d_re + psi2_im * d_im) / d_norm2
                eb_im = (psi2_im * d_re - psi2_re * d_im) / d_norm2

                # Project multi-bounce composite echo back onto every unordered resonator u_a!
                echo_raw = grow_u * ((w_win * eb_re) @ cos_ph - (w_win * eb_im) @ sin_ph)
                echo_c = np.clip(echo_raw, 0.0, 1.5)
                cv = np.clip(c_pulse_raw - 1.35 * q_car * echo_c, -1.0, 1.0)
                pv = 0.5 * (1.0 + cv)

                if mode_name == "clr":
                    dk = eta_cav * (bessel_r0(ks + params.k_obs_seed) * cv - (2.0 * ks) / params.r_cav)
                elif mode_name == "simple_ac":
                    dk = (1.0 / params.tau_simple) * (params.tau_simple * np.maximum(cv, 0.0) - ks)
                else:
                    dk = (1.0 / params.tau_simple) * (params.tau_simple * pv - ks)
                if st == 0:
                    km = np.maximum(kv + 0.5 * dt * dk, 0.0)
                else:
                    kv = np.maximum(kv + dt * dk, 0.0)
        return kv

    k_log_clr = run_log_mode("clr")
    k_log_sac = run_log_mode("simple_ac")
    k_log_spos = run_log_mode("simple_pos")

    ev_log_clr = eval_waveguide_readout(
        tubes_u, k_log_clr, isp_u, tlab_u, w.prime_pulses, w.chard_pulses, w.cgen_pulses, w.cgen_ints, w.d_max, params
    )
    ev_log_sac = eval_waveguide_readout(
        tubes_u, k_log_sac, isp_u, tlab_u, w.prime_pulses, w.chard_pulses, w.cgen_pulses, w.cgen_ints, w.d_max, params
    )

    # 3. Emergent Euler-Product Zeta Transfer Fidelity along s = 1.25 + i * gamma (gamma in [0, 60])!
    # True truncated zeta_<=53(s) = prod_{p <= 53} (1 - p^{-s})^{-1}
    g_zeta = np.linspace(0.0, 60.0, 240, dtype=np.float64)
    s_zeta = 1.25 + 1j * g_zeta
    primes_53 = [p for p in range(2, 54) if is_prime(p)]
    zeta_true = np.ones_like(s_zeta, dtype=np.complex128)
    for p in primes_53:
        zeta_true /= (1.0 - (float(p) ** (-s_zeta)))

    def euler_rel_err(kv_eval: np.ndarray) -> float:
        ap_e = 1.0 - np.exp(-params.alpha_abs * np.maximum(kv_eval, 0.0))
        # Passive carrier-OFF Euler product across all 300 physical resonators using only ap_a and u_a = log(L_a / lam_est)!
        z_est = np.ones_like(s_zeta, dtype=np.complex128)
        for a in range(n_cav):
            if ap_e[a] > 1e-4:
                z_est /= (1.0 - ap_e[a] * np.exp(-s_zeta * u_cav[a]))
        return float(np.linalg.norm(z_est - zeta_true) / np.linalg.norm(zeta_true))

    # 4. Pure Collective Logarithmic Multi-Bounce Sieving of Unseen 4-Digit 53-Smooth Composites vs 4-Digit Primes (Carrier OFF!)
    ap_star = 1.0 - np.exp(-params.alpha_abs * np.maximum(k_log_clr, 0.0))
    # Use sigma = 1.35 + Gaussian window Gamma = 2400 for 4-digit log resolution (Delta u >= 1/2808 => Gamma * Delta u ~ 1.0..3.0)
    sig4 = 1.35
    g4 = np.linspace(0.0, 3200.0, 2048, dtype=np.float64)
    w4 = np.exp(-0.5 * ((g4 / (0.38 * 3200.0)) ** 2)); w4[0] *= 0.5; w4 /= float(np.sum(w4))
    # Normalizing factor so |Psi| <= 0.78 < 1 at sigma = 1.35
    em4 = ap_star * np.exp(-sig4 * u_cav)
    s_em4 = float(np.sum(em4))
    if s_em4 > 0.82:
        em4 = em4 * (0.82 / s_em4)
    ph4 = np.outer(g4, u_cav)
    p4_re = np.cos(ph4) @ em4
    p4_im = -np.sin(ph4) @ em4
    p4_2re = p4_re * p4_re - p4_im * p4_im
    p4_2im = 2.0 * p4_re * p4_im
    d4_re, d4_im = 1.0 - p4_re, -p4_im
    dn4 = np.maximum(d4_re * d4_re + d4_im * d4_im, 0.02)
    eb4_re = (p4_2re * d4_re + p4_2im * d4_im) / dn4
    eb4_im = (p4_2im * d4_re - p4_2re * d4_im) / dn4

    u_p4 = np.log(np.maximum(w.prime_pulses / lam_est, 2.0))
    # 53-smooth 4-digit composites in cgen_ints (where EVERY prime factor is <= 53, by construction of cgen_pool!)
    u_c4 = np.log(np.maximum(w.cgen_pulses / lam_est, 2.0))
    echo_p4 = np.exp(sig4 * u_p4) * ((w4 * eb4_re) @ np.cos(np.outer(g4, u_p4)) - (w4 * eb4_im) @ np.sin(np.outer(g4, u_p4)))
    echo_c4 = np.exp(sig4 * u_c4) * ((w4 * eb4_re) @ np.cos(np.outer(g4, u_c4)) - (w4 * eb4_im) @ np.sin(np.outer(g4, u_c4)))
    wins4 = sum(float(np.sum((-ep) > (-echo_c4))) + 0.5 * float(np.sum((-ep) == (-echo_c4))) for ep in echo_p4)
    auc_4digit_log_collective = float(wins4 / (len(echo_p4) * len(echo_c4)))

    return {
        "seed": seed,
        "shuf_spat_pur": ev_spat_shuf["ap_purity"],
        "shuf_spat_f1": ev_spat_shuf["basis_f1"],
        "log_clr_pur": ev_log_clr["ap_purity"],
        "log_clr_f1": ev_log_clr["basis_f1"],
        "log_sac_pur": ev_log_sac["ap_purity"],
        "log_sac_f1": ev_log_sac["basis_f1"],
        "zeta_err_log_clr": euler_rel_err(k_log_clr),
        "zeta_err_spat_shuf": euler_rel_err(k_spat_shuf),
        "zeta_err_log_spos": euler_rel_err(k_log_spos),
        "auc_4d_log_coll": auc_4digit_log_collective,
    }


def _door1_worker(seed: int) -> Dict[str, float]:
    # Harder W = 60, 30% planted shortcut lies (vs W=56, 25% lies in R-J6)!
    w = make_manybody_anonymous_world(seed, W=60, frac_lie=0.30, holdout_frac=0.06)
    r_cl, meta_cl = run_closed_loop_wave_crystal(w.W, w.M_op, w.obs_edges, seed + 101, True, "clr")
    r_ol, _ = run_closed_loop_wave_crystal(w.W, w.M_op, w.obs_edges, seed + 101, False, "clr")
    r_sac, _ = run_closed_loop_wave_crystal(w.W, w.M_op, w.obs_edges, seed + 101, True, "simple_ac")
    r_rep = solve_repelled_irls_oracle(w.W, w.M_op, w.obs_edges, seed + 101)

    ev_cl = eval_log_dirichlet_chi2_sieve(r_cl, w.perm, w.true_int)
    ev_ol = eval_log_dirichlet_chi2_sieve(r_ol, w.perm, w.true_int)
    ev_sac = eval_log_dirichlet_chi2_sieve(r_sac, w.perm, w.true_int)
    ev_rep = eval_log_dirichlet_chi2_sieve(r_rep, w.perm, w.true_int)
    return {
        "seed": seed,
        "cl_med_dr": ev_cl["med_dr"],
        "cl_max_dr": ev_cl["max_dr"],
        "cl_log_auc": ev_cl["log_prime_auroc"],
        "cl_lin_auc": ev_cl["lin_prime_auroc"],
        "cl_fac": ev_cl["log_factor_acc"],
        "cl_nmult": meta_cl["n_mult"],
        "ol_med_dr": ev_ol["med_dr"],
        "ol_log_auc": ev_ol["log_prime_auroc"],
        "sac_log_auc": ev_sac["log_prime_auroc"],
        "rep_med_dr": ev_rep["med_dr"],
        "rep_log_auc": ev_rep["log_prime_auroc"],
        "rep_fac": ev_rep["log_factor_acc"],
    }


def main() -> None:
    t0 = time.time()
    seeds = DEV_SEEDS[:8]
    with ProcessPoolExecutor(max_workers=8) as ex:
        d1 = list(ex.map(_door1_worker, seeds))
        d2 = list(ex.map(run_unordered_log_dirichlet_cavity, seeds))

    print("=== DOOR 1: CLOSED-LOOP WAVE <-> CRYSTAL (W=60, 30% LIES, ZERO SCHUR SOLVER, LOG CHI^2 SIEVE) ===")
    for r in d1:
        print(
            f"s={r['seed']} | CL: med_dr={r['cl_med_dr']:.5f} max_dr={r['cl_max_dr']:.4f} "
            f"logAUC={r['cl_log_auc']:.4f} linAUC={r['cl_lin_auc']:.4f} fac={r['cl_fac']:.3f} nM={int(r['cl_nmult'])} | "
            f"OpenLoop: med_dr={r['ol_med_dr']:.5f} logAUC={r['ol_log_auc']:.4f} | "
            f"SimpleAC: {r['sac_log_auc']:.4f} | RepIRLS: med_dr={r['rep_med_dr']:.4f} logAUC={r['rep_log_auc']:.4f} fac={r['rep_fac']:.3f}"
        )
    print(
        f"DOOR 1 MEANS -> CL logAUC={np.mean([r['cl_log_auc'] for r in d1]):.4f} "
        f"(med_dr med={np.median([r['cl_med_dr'] for r in d1]):.6f}), "
        f"OpenLoop logAUC={np.mean([r['ol_log_auc'] for r in d1]):.4f} "
        f"(med_dr med={np.median([r['ol_med_dr'] for r in d1]):.6f}), "
        f"RepIRLS logAUC={np.mean([r['rep_log_auc'] for r in d1]):.4f}"
    )

    print("\n=== DOOR 2: UNORDERED 300-CAVITY LOG-DIRICHLET MULTI-BOUNCE CAVITY & EULER-PRODUCT ZETA(1.25+ig) ===")
    for r in d2:
        print(
            f"s={r['seed']} | LogCLR(unord): pur={r['log_clr_pur']:.4f} F1={r['log_clr_f1']:.4f} "
            f"zetaErr={r['zeta_err_log_clr']:.4f} 4dCollLogAUC={r['auc_4d_log_coll']:.4f} | "
            f"SpatShuf(R-J6 unord): pur={r['shuf_spat_pur']:.4f} F1={r['shuf_spat_f1']:.4f} zetaErr={r['zeta_err_spat_shuf']:.4f} | "
            f"LogSAC: pur={r['log_sac_pur']:.4f} F1={r['log_sac_f1']:.4f}"
        )
    print(f"Elapsed: {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
