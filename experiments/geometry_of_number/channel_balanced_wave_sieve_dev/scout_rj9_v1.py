"""DEV-ONLY scout v1 for Experiment R-J9 (strictly DEV_SEEDS = 1200001..1200024; zero confirmatory seeds).

Tests the three physical refinements motivated by R-J8's post-run diagnostics:
  1. Channel-Balanced Coherence Capital (w_op = (mean(N_op) / N_op) ** cap_power in F_conf & F_wc)
     to protect sparse x3 (and x2) channels during Stage-1 coarse settling before Stage 2 begins.
  2. Quadratic Lever-Arm Warp-Capture Threshold Scaling (lam_cap(W) = lam_cap_0 * (56.0 / W) ** 2,
     with Stage-2 relaxation horizon scaled as (W / 56.0) ** 1.5) to eliminate upper-tail bow & +1 slips
     as crystals expand from W = 56 to W = 68.
  3. Wave-Train-Bracketed Resonator-Anchored Carrier Pull-In during abrupt medium shifts (lam1 -> 1.37*lam1):
     use Organ 1's incoming wave-train solely to select the active medium's coarse frequency bracket
     [(1 - delta_pull)*om_train, (1 + delta_pull)*om_train] (delta_pull = 0.04 << 0.37 shift), then lock
     the fine carrier directly onto Organ 2's unordered physical resonator bank `sw.tubes`.
"""
from __future__ import annotations

import os
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["VECLIB_MAXIMUM_THREADS"] = "1"
os.environ["NUMEXPR_NUM_THREADS"] = "1"

from concurrent.futures import ProcessPoolExecutor
import hashlib
import math
from pathlib import Path
import sys
import time
from typing import Any, Dict, Tuple
import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[3]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from experiments.geometry_of_number.warp_gated_wave_sieve.physics import (
    LogDirichletCavityParams,
    WarpGatedWaveCrystalParams,
    bessel_r0,
    cosine_cool,
    emit_crystal_overtone_wavetrain,
    eval_log_dirichlet_chi2_sieve,
    eval_unordered_euler_readout,
    evolve_log_dirichlet_cavity,
    filter_pulses_at_locked_carrier,
    init_conformal_batch,
    lock_carrier_wave,
    mu_gate,
    settle_warp_gated_wave_crystal,
    shifted_clr_cost,
    warp_capture_gate,
)
from experiments.geometry_of_number.warp_gated_wave_sieve.worlds import (
    DEV_SEEDS,
    make_e2e_medium_shift_world,
    make_manybody_anonymous_world,
)


def _sub_seed(seed: int, gate: str, tag: str) -> int:
    digest = hashlib.sha256(f"RJ9DEV:{gate}:{seed}:{tag}".encode("utf-8")).digest()
    return int.from_bytes(digest[:8], "little") % (2 ** 31 - 1)


def run_balanced_stage1_and_stage2(
    W: int,
    M_op: int,
    edges: np.ndarray,
    seed: int,
    cap_power: float = 0.85,
    lam_cap_0: float = 0.00038,
    lever_exp: float = 2.0,
    params: WarpGatedWaveCrystalParams = WarpGatedWaveCrystalParams(),
) -> Dict[str, Any]:
    """Test channel-balanced F_conf (cap_power) + lever-arm scaled lam_cap(W) = lam_cap_0 * (56/W)^lever_exp."""
    E = len(edges)
    src, dst, op = edges[:, 0], edges[:, 1], edges[:, 2]
    M_dst = np.zeros((E, W), dtype=np.float64); M_dst[np.arange(E), dst] = 1.0
    M_src = np.zeros((E, W), dtype=np.float64); M_src[np.arange(E), src] = 1.0
    M_op_m = np.zeros((E, M_op), dtype=np.float64); M_op_m[np.arange(E), op] = 1.0
    N_op = np.maximum(np.sum(M_op_m, axis=0), 1.0)

    # Channel-balanced potential weight w_op = (mean(N_op) / N_op) ** cap_power
    w_op = (np.mean(N_op) / N_op) ** cap_power
    w_edge = w_op[op]  # (E,) strictly positive time-independent graph constant!
    # Since gl, gb already get multiplied by w_op via w_edge, adjust mobility deg_scale so step size stays stable:
    mob_power = max(0.0, 1.0 - cap_power) * 0.5 + 0.15
    deg_scale = (np.mean(N_op) / N_op) ** mob_power

    sr = math.sqrt(899.0 / (float(W * W) - 1.0))
    sig_c = params.sigma_cold_factor * sr
    sig_f = params.sigma_fine_factor * sr
    beta_a = params.beta_base / (sr * sr)
    eta_u = params.eta_u_base * (30.0 / float(W))

    scale_w = float(W) / 56.0 if W > 56 else 1.0
    tau_c_w = params.tau_coarse * (scale_w ** 0.5)
    tau_f_w = params.tau_fine * (scale_w ** 0.5)
    r_batch = params.r_batch if W <= 56 else max(48, params.r_batch)
    t_cool1 = params.t_cool1 * (scale_w ** 1.5)
    t_k_start1 = params.t_k_start1 * (scale_w ** 1.5)
    t_k_span1 = params.t_k_span1 * scale_w
    steps_s1 = int(round(params.steps_stage1 * (scale_w ** 1.5)))

    rng = np.random.default_rng(seed)
    x, y, lam, bt = init_conformal_batch(rng, r_batch, W, M_op)
    K = np.full((r_batch, E), params.k0, dtype=np.float64)

    dt1 = params.dt_stage1
    gd1 = tau_c_w * beta_a
    w_edge_row = w_edge[None, :]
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
            wk = w_edge_row * Ks
            kfx, kfy = wk * fac * dx, wk * fac * dy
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

    # Evaluate channel-balanced Stage-1 Free Coherence Capital F_conf^bal
    s2 = sig_c * sig_c
    ep, em = np.exp(0.5 * lam)[:, op], np.exp(-0.5 * lam)[:, op]
    dx = em * x[:, dst] - ep * x[:, src] - bt[:, op]
    dy = em * y[:, dst] - ep * y[:, src]
    d2 = dx * dx + dy * dy
    c_e = (s2 - d2) / (s2 + d2)
    diffx = x[:, :, None] - x[:, None, :]
    diffy = y[:, :, None] - y[:, None, :]
    dist2 = diffx * diffx + diffy * diffy
    mx = np.max(-beta_a * dist2, axis=2, keepdims=True)
    sum_lse = np.sum(mx[:, :, 0] + np.log(np.mean(np.exp(-beta_a * dist2 - mx), axis=2)), axis=1)
    F1_bal = (
        np.sum(w_edge_row * (K * c_e - shifted_clr_cost(K, params.r_e, params.k_obs)), axis=1)
        - 0.5 * params.g1 * (np.sum(x, axis=1) ** 2)
        - 0.25 * params.gv * ((np.mean(x * x, axis=1) - 1.0) ** 2)
        - 0.5 * params.gy * np.sum(y * y, axis=1)
        - tau_c_w * sum_lse
    )
    best = int(np.argmax(F1_bal))
    xb, yb, lb, bb, Kb = x[best].copy(), y[best].copy(), lam[best].copy(), bt[best].copy(), K[best].copy()
    s1_n_mult = float(np.sum(np.exp(lb) > 1.35))

    # Stage 2: Self-Timed Warp-Gated Capture with Lever-Arm Scaled lam_cap(W)
    lam_cap_w = lam_cap_0 * ((56.0 / float(W)) ** lever_exp)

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

    Kw = np.full(W, params.kw_bond_init, dtype=np.float64)
    t_cool2 = params.t_cool2 * (scale_w ** 1.25)
    t_tot2 = (38.0 if W > 56 else 32.0) * (scale_w ** 1.5)
    steps_s2 = int(round(t_tot2 / params.dt_stage2))
    dt2 = params.dt_stage2
    t_ignite = -1.0
    g_cap_last = 1.0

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
            wk = w_edge * Ks
            kfx, kfy = wk * fac * dx, wk * fac * dy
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

            G_cap, _, dG_dl = warp_capture_gate(ls, params.lam_gate, lam_cap_w)
            g_cap_last = G_cap
            one_plus_m = 0.5 * (3.0 + cos_pw)
            cw_vec = G_cap * one_plus_m - 1.0
            sw_sum = float(np.sum(Kws * one_plus_m))
            kw_mean = float(np.mean(Kws))
            euw_t = params.eta_uw_init / (1.0 + params.eta_uw_damp * (kw_mean * kw_mean))

            gx += -0.5 * params.g_sw * G_cap * Kws * kws * sin_pw
            gl += (
                params.g_sw * sw_sum * dG_dl
                - dmu_v * (params.g_flat + params.g_step * w_loc * cos_kb)
                - 0.5 * params.g_orig * dmu_v * (delta0 * delta0)
                - params.g_orig * mu_v * delta0 * (dd_coeff * uws)
            )
            gb += params.g_step * (1.0 - mu_v) * (dw_loc * cos_kb - w_loc * kws * sin_kb) + params.g_orig * mu_v * delta0
            g_kw = -0.5 * params.g_sw * G_cap * float(np.sum(Kws * (xs - uws) * sin_pw)) - params.g_step * float(np.sum((1.0 - mu_v) * w_loc * bs * sin_kb))
            g_uw = 0.5 * params.g_sw * G_cap * float(np.sum(Kws * kws * sin_pw)) - params.g_orig * float(np.sum(mu_v * delta0 * d_coeff))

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
                if t_ignite < 0.0 and float(np.mean(Kw)) > 0.20:
                    t_ignite = tp

    r_wave = (kw * (xb - uw)) / (2.0 * math.pi)
    return {
        "r_wave": r_wave,
        "s1_n_mult": s1_n_mult,
        "n_mult": float(np.sum(np.exp(lb) > 1.35)),
        "G_cap_final": float(g_cap_last),
        "t_ignite": float(t_ignite),
    }


def lock_bracketed_resonator_carrier(
    pulses: np.ndarray,
    tubes: np.ndarray,
    delta_pull: float = 0.05,
    mode: str = "clr",
    params: LogDirichletCavityParams = LogDirichletCavityParams(),
) -> Tuple[float, np.ndarray]:
    """Refinement 3: Two-Stage Wave-Train-Bracketed Resonator-Anchored Carrier Pull-In.

    1. Listen to Organ 1's incoming wave-train `pulses` to locate the active medium's coarse carrier
       neighborhood `om_train` (error <= ~0.5-1.5%, whereas inactive medium sits 37% away).
    2. Refine and lock the final fine carrier `om_anchored` directly against Organ 2's unordered physical
       resonator bank `tubes` restricted to the local pull-in basin `[(1 - delta_pull)*om_train, (1 + delta_pull)*om_train]`.
    3. Filter `pulses` against `om_anchored` via `filter_pulses_at_locked_carrier`.
    """
    om_train, _ = lock_carrier_wave(pulses, mode=mode, params=params)
    w_lo_loc = max(1.0, om_train * (1.0 - delta_pull))
    w_hi_loc = om_train * (1.0 + delta_pull)

    m = len(tubes)
    harms = np.arange(1, params.n_harm + 1, dtype=np.float64)[:, None]
    short_t = np.sort(tubes)[: min(450, m)]
    omegas = np.linspace(w_lo_loc, w_hi_loc, 4000)
    c_mat = np.zeros((len(omegas), len(short_t)), dtype=np.float64)
    for h in range(1, params.n_harm + 1):
        c_mat += np.cos(np.outer(omegas * float(h), short_t))
    c_mat /= float(params.n_harm)
    coh = (c_mat > 0.65).astype(np.float64)
    ncoh = np.maximum(np.sum(coh, axis=1), 1.0)
    s2 = np.maximum(np.sum(coh * np.cos(np.outer(0.5 * omegas, short_t)), axis=1) / ncoh, 0.0)
    s3 = np.maximum(np.sum(coh * np.cos(np.outer((1.0 / 3.0) * omegas, short_t)), axis=1) / ncoh, 0.0)
    oct_pen = 0.25 * (s2 * s2 + s3 * s3)
    if mode in ("clr", "rational"):
        sc = np.mean(np.maximum(c_mat - 4.0 / params.r_carrier, 0.0), axis=1) - oct_pen
    else:
        sc = np.mean(c_mat, axis=1) - oct_pen

    omega = float(omegas[int(np.argmax(sc))])
    ks_cur = np.ones(m, dtype=np.float64)
    sx2 = float(np.mean(tubes ** 2) * ((params.n_harm + 1) * (2 * params.n_harm + 1) / 6.0))
    mob_w = 0.045 / max(sx2 * m, 1.0)
    dt = 0.035
    for _ in range(220):
        for st in range(2):
            ws = omega if st == 0 else wm
            ks = ks_cur if st == 0 else km
            ph = harms * ws * tubes[None, :]
            cj = np.mean(np.cos(ph), axis=0)
            dcdw = -np.mean(harms * tubes[None, :] * np.sin(ph), axis=0)
            dw = float(mob_w * np.sum(ks * dcdw))
            if mode == "simple":
                dk = 1.2 * (0.5 * (1.0 + cj)) - 0.40 * ks
            else:
                dk = 1.2 * (bessel_r0(ks) * cj - (2.0 * ks) / params.r_carrier)
            if st == 0:
                wm = omega + dt * dw
                km = np.maximum(ks_cur + dt * dk, 1e-30)
                dw1, dk1 = dw, dk
            else:
                omega += 0.5 * dt * (dw1 + dw)
                ks_cur = np.maximum(ks_cur + 0.5 * dt * (dk1 + dk), 1e-30)

    pk = filter_pulses_at_locked_carrier(pulses, omega, mode=mode, params=params)
    return float(omega), pk


def _worker(seed: int) -> Dict[str, Any]:
    w56 = make_manybody_anonymous_world(seed, W=56, frac_lie=0.25, holdout_frac=0.06)
    w68 = make_manybody_anonymous_world(seed + 10000, W=68, frac_lie=0.25, holdout_frac=0.06)
    c_params = WarpGatedWaveCrystalParams()
    cav_params = LogDirichletCavityParams()

    # Baseline R-J8 on W=56 and W=68
    rj8_56 = settle_warp_gated_wave_crystal(w56.W, w56.M_op, w56.obs_edges, "warp_gated_wave_clr", _sub_seed(seed, "S", "56"), c_params)
    sv_rj8_56 = eval_log_dirichlet_chi2_sieve(rj8_56["r_wave"], w56.perm, w56.true_int, n_start=25)

    rj8_68 = settle_warp_gated_wave_crystal(w68.W, w68.M_op, w68.obs_edges, "warp_gated_wave_clr", _sub_seed(seed, "S", "68"), c_params)
    sv_rj8_68 = eval_log_dirichlet_chi2_sieve(rj8_68["r_wave"], w68.perm, w68.true_int, n_start=35)

    # Upgraded R-J9 (Refinements 1 + 2) on W=56 and W=68
    rj9_56 = run_balanced_stage1_and_stage2(w56.W, w56.M_op, w56.obs_edges, _sub_seed(seed, "S", "56"), cap_power=0.85, lam_cap_0=0.00038)
    sv_rj9_56 = eval_log_dirichlet_chi2_sieve(rj9_56["r_wave"], w56.perm, w56.true_int, n_start=25)

    rj9_68 = run_balanced_stage1_and_stage2(w68.W, w68.M_op, w68.obs_edges, _sub_seed(seed, "S", "68"), cap_power=0.85, lam_cap_0=0.00038)
    sv_rj9_68 = eval_log_dirichlet_chi2_sieve(rj9_68["r_wave"], w68.perm, w68.true_int, n_start=35)

    # Refinement 3: Medium shift with BOTH R-J8 crystal (and a deliberately 0.6%-tilted stress crystal!)
    sw = make_e2e_medium_shift_world(seed, d_max=45)
    p1_live = emit_crystal_overtone_wavetrain(rj9_56["r_wave"], sw.lam1, sw.lam_rival1, _sub_seed(seed, "SH", "ep1"), r_horizon=3200.0)
    p2_live = emit_crystal_overtone_wavetrain(rj9_56["r_wave"], sw.lam2, sw.lam_rival2, _sub_seed(seed, "SH", "ep2"), r_horizon=3200.0)

    # Old R-J8 wave-train-only carrier lock
    om1_wt, pk1_wt = lock_carrier_wave(p1_live, mode="clr", params=cav_params)
    om2_wt, pk2_wt = lock_carrier_wave(p2_live, mode="clr", params=cav_params)
    k1_wt, _ = evolve_log_dirichlet_cavity(sw.tubes, p1_live, pk1_wt, om1_wt, "clr", True, None, cav_params, steps_override=cav_params.steps_shift_ep1)
    k2_wt, _ = evolve_log_dirichlet_cavity(sw.tubes, p2_live, pk2_wt, om2_wt, "clr", True, k1_wt, cav_params, steps_override=cav_params.steps_shift_ep2)
    ev_wt = eval_unordered_euler_readout(sw.tubes, k2_wt, om2_wt, sw.is_ep2_prime, sw.d_max, sw.prime_pulses, sw.smooth_comp_pulses, sw.hard_smooth_pulses, params=cav_params)

    # New R-J9 bracketed resonator-anchored carrier lock
    om1_br, pk1_br = lock_bracketed_resonator_carrier(p1_live, sw.tubes, delta_pull=0.05, mode="clr", params=cav_params)
    om2_br, pk2_br = lock_bracketed_resonator_carrier(p2_live, sw.tubes, delta_pull=0.05, mode="clr", params=cav_params)
    k1_br, _ = evolve_log_dirichlet_cavity(sw.tubes, p1_live, pk1_br, om1_br, "clr", True, None, cav_params, steps_override=cav_params.steps_shift_ep1)
    k2_br, _ = evolve_log_dirichlet_cavity(sw.tubes, p2_live, pk2_br, om2_br, "clr", True, k1_br, cav_params, steps_override=cav_params.steps_shift_ep2)
    ev_br = eval_unordered_euler_readout(sw.tubes, k2_br, om2_br, sw.is_ep2_prime, sw.d_max, sw.prime_pulses, sw.smooth_comp_pulses, sw.hard_smooth_pulses, params=cav_params)

    # Deliberate +0.6% scale-tilted crystal stress test (mimicking R-J8's 1500316/1500323 failure mode!)
    r_tilted = rj9_56["r_wave"] * 1.006
    p1_tilt = emit_crystal_overtone_wavetrain(r_tilted, sw.lam1, sw.lam_rival1, _sub_seed(seed, "SHT", "ep1"), r_horizon=3200.0)
    p2_tilt = emit_crystal_overtone_wavetrain(r_tilted, sw.lam2, sw.lam_rival2, _sub_seed(seed, "SHT", "ep2"), r_horizon=3200.0)

    om1_twt, pk1_twt = lock_carrier_wave(p1_tilt, mode="clr", params=cav_params)
    om2_twt, pk2_twt = lock_carrier_wave(p2_tilt, mode="clr", params=cav_params)
    k1_twt, _ = evolve_log_dirichlet_cavity(sw.tubes, p1_tilt, pk1_twt, om1_twt, "clr", True, None, cav_params, steps_override=cav_params.steps_shift_ep1)
    k2_twt, _ = evolve_log_dirichlet_cavity(sw.tubes, p2_tilt, pk2_twt, om2_twt, "clr", True, k1_twt, cav_params, steps_override=cav_params.steps_shift_ep2)
    ev_twt = eval_unordered_euler_readout(sw.tubes, k2_twt, om2_twt, sw.is_ep2_prime, sw.d_max, sw.prime_pulses, sw.smooth_comp_pulses, sw.hard_smooth_pulses, params=cav_params)

    om1_tbr, pk1_tbr = lock_bracketed_resonator_carrier(p1_tilt, sw.tubes, delta_pull=0.05, mode="clr", params=cav_params)
    om2_tbr, pk2_tbr = lock_bracketed_resonator_carrier(p2_tilt, sw.tubes, delta_pull=0.05, mode="clr", params=cav_params)
    k1_tbr, _ = evolve_log_dirichlet_cavity(sw.tubes, p1_tilt, pk1_tbr, om1_tbr, "clr", True, None, cav_params, steps_override=cav_params.steps_shift_ep1)
    k2_tbr, _ = evolve_log_dirichlet_cavity(sw.tubes, p2_tilt, pk2_tbr, om2_tbr, "clr", True, k1_tbr, cav_params, steps_override=cav_params.steps_shift_ep2)
    ev_tbr = eval_unordered_euler_readout(sw.tubes, k2_tbr, om2_tbr, sw.is_ep2_prime, sw.d_max, sw.prime_pulses, sw.smooth_comp_pulses, sw.hard_smooth_pulses, params=cav_params)

    return {
        "seed": seed,
        "rj8_56_mult": rj8_56["n_mult"],
        "rj8_56_auc": sv_rj8_56["log_prime_auroc"],
        "rj8_56_fac": sv_rj8_56["log_factor_acc"],
        "rj8_56_dr": sv_rj8_56["med_dr"],
        "rj9_56_mult": rj9_56["n_mult"],
        "rj9_56_auc": sv_rj9_56["log_prime_auroc"],
        "rj9_56_fac": sv_rj9_56["log_factor_acc"],
        "rj9_56_dr": sv_rj9_56["med_dr"],
        "rj8_68_mult": rj8_68["n_mult"],
        "rj8_68_auc": sv_rj8_68["log_prime_auroc"],
        "rj8_68_fac": sv_rj8_68["log_factor_acc"],
        "rj8_68_dr": sv_rj8_68["med_dr"],
        "rj8_68_maxdr": sv_rj8_68["max_dr"],
        "rj9_68_mult": rj9_68["n_mult"],
        "rj9_68_auc": sv_rj9_68["log_prime_auroc"],
        "rj9_68_fac": sv_rj9_68["log_factor_acc"],
        "rj9_68_dr": sv_rj9_68["med_dr"],
        "rj9_68_maxdr": sv_rj9_68["max_dr"],
        "wt_cerr": abs(om2_wt - sw.omega2_true) / sw.omega2_true,
        "wt_pur": ev_wt["ap_purity"],
        "wt_f1": ev_wt["basis_f1"],
        "wt_sm": ev_wt["euler_4d_smooth_auroc"],
        "br_cerr": abs(om2_br - sw.omega2_true) / sw.omega2_true,
        "br_pur": ev_br["ap_purity"],
        "br_f1": ev_br["basis_f1"],
        "br_sm": ev_br["euler_4d_smooth_auroc"],
        "twt_cerr": abs(om2_twt - sw.omega2_true) / sw.omega2_true,
        "twt_pur": ev_twt["ap_purity"],
        "twt_f1": ev_twt["basis_f1"],
        "twt_sm": ev_twt["euler_4d_smooth_auroc"],
        "tbr_cerr": abs(om2_tbr - sw.omega2_true) / sw.omega2_true,
        "tbr_pur": ev_tbr["ap_purity"],
        "tbr_f1": ev_tbr["basis_f1"],
        "tbr_sm": ev_tbr["euler_4d_smooth_auroc"],
    }


def main() -> None:
    t0 = time.time()
    with ProcessPoolExecutor(max_workers=8) as ex:
        rows = list(ex.map(_worker, DEV_SEEDS))

    def m(k: str) -> float:
        return float(np.mean([r[k] for r in rows]))

    def med(k: str) -> float:
        return float(np.median([r[k] for r in rows]))

    def frac2(k: str) -> float:
        return float(np.mean([r[k] >= 1.99 for r in rows]))

    def slips(k: str) -> int:
        return int(sum(1 for r in rows if r[k] > 0.20))

    print(f"DEV 24-world scout finished in {time.time() - t0:.1f}s")
    print(f"W=56 R-J8: mult2={frac2('rj8_56_mult'):.4f} auc={m('rj8_56_auc'):.4f} fac={m('rj8_56_fac'):.4f} med_dr={med('rj8_56_dr'):.5f} slips={slips('rj8_56_dr')}/24")
    print(f"W=56 R-J9: mult2={frac2('rj9_56_mult'):.4f} auc={m('rj9_56_auc'):.4f} fac={m('rj9_56_fac'):.4f} med_dr={med('rj9_56_dr'):.5f} slips={slips('rj9_56_dr')}/24")
    print(f"W=68 R-J8: mult2={frac2('rj8_68_mult'):.4f} auc={m('rj8_68_auc'):.4f} fac={m('rj8_68_fac'):.4f} med_dr={med('rj8_68_dr'):.5f} slips={slips('rj8_68_dr')}/24 tail(>2)={sum(1 for r in rows if r['rj8_68_maxdr']>2.0)}/24")
    print(f"W=68 R-J9: mult2={frac2('rj9_68_mult'):.4f} auc={m('rj9_68_auc'):.4f} fac={m('rj9_68_fac'):.4f} med_dr={med('rj9_68_dr'):.5f} slips={slips('rj9_68_dr')}/24 tail(>2)={sum(1 for r in rows if r['rj9_68_maxdr']>2.0)}/24")
    print(f"Shift Live  Wavetrain-Only (R-J8): max_cerr={max(r['wt_cerr'] for r in rows):.6f} pur={m('wt_pur'):.4f} f1={m('wt_f1'):.4f} sm={m('wt_sm'):.4f}")
    print(f"Shift Live  Resonator-Anch (R-J9): max_cerr={max(r['br_cerr'] for r in rows):.6f} pur={m('br_pur'):.4f} f1={m('br_f1'):.4f} sm={m('br_sm'):.4f}")
    print(f"Shift +0.6% Tilt Wavetrain (R-J8): max_cerr={max(r['twt_cerr'] for r in rows):.6f} pur={m('twt_pur'):.4f} f1={m('twt_f1'):.4f} sm={m('twt_sm'):.4f}")
    print(f"Shift +0.6% Tilt Resonator (R-J9): max_cerr={max(r['tbr_cerr'] for r in rows):.6f} pur={m('tbr_pur'):.4f} f1={m('tbr_f1'):.4f} sm={m('tbr_sm'):.4f}")


if __name__ == "__main__":
    main()
