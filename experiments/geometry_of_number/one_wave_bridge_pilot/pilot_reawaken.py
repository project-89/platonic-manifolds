"""Track 1 Exploratory Pilot (PRELIMINARY / EXPLORATORY):
One-Wave Bridge + Causal Spring Re-Awakening Pulse on the Wave-Straightened Ruler.

Tests the exact mechanistic prediction from pilot_v5_final:
  In pilot_v5_final, the One-Wave Bridge locked onto exact modular watch speeds
  (16/16 wins vs shuffled sham, p = 1.5e-5), enabled 85% zero-shot x <-> Q translation
  under ZERO shared clues, and straightened the open-line ruler 10.7x (slashing log p
  error on strongly locked worlds). However, open-line held-out accuracy (arch_held)
  did not rise because open-line CLR springs K_ar had ALREADY starved before the carrier
  wave turned on.

  Here we test two clean fixes with 5 matched causal arms:
    1. Scale-invariant local lock mobility (normalizing local inv_eta by w_scale so
       gentle w_scale = 0.015 locks as fast & reliably as w_scale = 0.025).
    2. A matched post-lock K_ar re-awakening pulse at t = T_reaw = 60.0:
          K_ar <- max(K_ar, k_reaw)  (k_reaw = 0.35),
       followed by 30.0 time units (3000 steps) of STRICTLY AUTONOMOUS zero-work
       Free Coherence Capital ascent (t in [60, 90], min_dF_post_reaw >= 0).

  5 Matched Causal Arms (identical seeds, initializations, and schedules):
    1. decoupled        : no wave, no re-awakening
    2. decoupled_reaw   : no wave + EXACT SAME K_ar re-awakening pulse at t=60
    3. one_wave_no_reaw : One-Wave Bridge (no re-awakening)
    4. one_wave_reaw    : One-Wave Bridge + K_ar re-awakening pulse at t=60 (MAIN HYPOTHESIS)
    5. shuffled_reaw    : Shuffled-Wave sham + K_ar re-awakening pulse at t=60 (CAUSAL CONTROL)

  Two Regimes (disjoint exploratory seeds 890001..890008 and 890101..890108):
    - Regime A: R-X14 Adelic World (25% lies, K_sh tie completely severed)
    - Regime B: ZERO Shared Clues World (35% open-line lies, 25% wraparound Z_30 lies)
"""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
import json
import math
import os
from pathlib import Path
import sys
import time
from typing import Any, Dict, List, Optional, Tuple
import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[3]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from experiments.geometry_of_number.one_wave_bridge_pilot.pilot_one_wave_bridge import (
    OneWaveParams,
    _smooth_step,
    demodulate_and_grad,
    eval_one_wave_F,
    skew_eigh_batch,
    universal_ell_short,
    verify_frechet_gradients,
)
from experiments.geometry_of_number.one_wave_bridge_pilot.run_pilot import (
    PILOT_SEEDS_A,
    PILOT_SEEDS_B,
    eval_crystal,
    make_disjoint_clues_world,
)
from experiments.geometry_of_number.prime_ladder_phase.physics import (
    AdelicEqParams,
    _compact_op_transport,
    _cosine_cool,
    bessel_r0,
    cayley_batch,
    degree_scaled_gd,
    init_conformal_state,
    random_so_batch,
)
from experiments.geometry_of_number.prime_ladder_phase.worlds import make_adelic_world


@dataclass(frozen=True)
class ReawakenParams:
    base: AdelicEqParams = AdelicEqParams(steps=9000, R_batch=8)
    T_k_fi_start: float = 15.0
    T_k_fi_span: float = 10.0
    T_k_ar_start: float = 20.0
    T_k_ar_span: float = 10.0
    w_scale: float = 0.018
    r_wave: float = 5.0
    k0_wave: float = 0.45
    eta_Om_global: float = 2.0
    # Normalized by w_scale so local lock speed is invariant to w_scale!
    # At w_scale=0.018 -> effective unit local mobility = 120 / 0.018 = 6667 (matches v5's fast lock!)
    local_mob_coeff: float = 120.0
    eta_k_wave: float = 1.20
    ell_mult: float = 0.95
    w_lock_gate: float = 0.05
    T_wave_on: float = 40.0
    T_lock_end: float = 48.0
    T_win_open_end: float = 54.0
    T_kw_start: float = 48.0
    T_kw_span: float = 6.0
    # Matched spring re-awakening pulse at t = 60.0 (after wave locks & straightens ruler!)
    T_reaw: float = 60.0
    k_reaw_floor: float = 0.35


def run_reawaken_crystal(
    W: int,
    ar_edges_all: np.ndarray,
    fi_edges_all: np.ndarray,
    rp: ReawakenParams,
    arm: str,
    seed: int = 0,
    record_audit: bool = False,
) -> Dict[str, np.ndarray]:
    if arm not in ("decoupled", "decoupled_reaw", "one_wave_no_reaw", "one_wave_reaw", "shuffled_reaw"):
        raise ValueError(f"Unsupported arm: {arm}")

    bp = rp.base
    rng = np.random.default_rng(seed)
    D = 8
    R_b = bp.R_batch
    E_ar = len(ar_edges_all)
    E_fi = len(fi_edges_all)
    gd_f = degree_scaled_gd(W, E_fi, bp.r, bp.alpha_eq)
    beta_f = bp.beta_f

    use_wave = arm in ("one_wave_no_reaw", "one_wave_reaw", "shuffled_reaw")
    do_reaw = arm in ("decoupled_reaw", "one_wave_reaw", "shuffled_reaw")
    is_shuffled = (arm == "shuffled_reaw")

    # Identical initializations across ALL 5 arms
    x, y, lam, bt = init_conformal_state(rng, R_b, W, 6)
    Q = rng.normal(0.0, 1.0, size=(R_b, W, D))
    Q /= np.linalg.norm(Q, axis=2, keepdims=True)
    R = random_so_batch(rng, R_b, 5, D, abelian=False)
    K_ar = np.full((R_b, E_ar), bp.k0, dtype=np.float64)
    K_fi = np.full((R_b, E_fi), bp.k0, dtype=np.float64)

    Om_raw = rng.normal(0.0, 0.3, size=(R_b, D, D))
    Omega = 0.5 * (Om_raw - np.swapaxes(Om_raw, -1, -2))
    K_wave = np.full((R_b, W, W), rp.k0_wave, dtype=np.float64)
    eye_mask = 1.0 - np.eye(W, dtype=np.float64)[None, :, :]

    perm_wave: Optional[np.ndarray] = None
    inv_perm_wave: Optional[np.ndarray] = None
    if is_shuffled:
        rng_shuf = np.random.default_rng(seed ^ 0x5A5A5A5A)
        perm_wave = rng_shuf.permutation(W).astype(np.int64)
        inv_perm_wave = np.argsort(perm_wave).astype(np.int64)

    ar_src, ar_dst, ar_op = ar_edges_all[:, 0], ar_edges_all[:, 1], ar_edges_all[:, 2]
    fi_src, fi_dst, fi_op = fi_edges_all[:, 0], fi_edges_all[:, 1], fi_edges_all[:, 2]

    M_ar_dst = np.zeros((E_ar, W), dtype=np.float64)
    M_ar_dst[np.arange(E_ar), ar_dst] = 1.0
    M_ar_src = np.zeros((E_ar, W), dtype=np.float64)
    M_ar_src[np.arange(E_ar), ar_src] = 1.0
    M_ar_op = np.zeros((E_ar, 6), dtype=np.float64)
    M_ar_op[np.arange(E_ar), ar_op] = 1.0

    M_fi_dst_T = np.zeros((W, E_fi), dtype=np.float64)
    M_fi_dst_T[fi_dst, np.arange(E_fi)] = 1.0
    M_fi_src_T = np.zeros((W, E_fi), dtype=np.float64)
    M_fi_src_T[fi_src, np.arange(E_fi)] = 1.0
    fi_op_masks = [fi_op == a for a in range(5)]

    gd_a = bp.tau_a * bp.beta_a
    ell_unit = universal_ell_short(W, rp.ell_mult)
    eta_Om_local_unit = rp.local_mob_coeff / max(1e-6, rp.w_scale)

    # Compatibility OneWaveParams for exact eval_one_wave_F
    wp_eval = OneWaveParams(
        base=bp,
        T_k_fi_start=rp.T_k_fi_start,
        T_k_fi_span=rp.T_k_fi_span,
        T_k_ar_start=rp.T_k_ar_start,
        T_k_ar_span=rp.T_k_ar_span,
        w_scale=rp.w_scale,
        r_wave=rp.r_wave,
        k0_wave=rp.k0_wave,
        eta_Om_global=rp.eta_Om_global,
        eta_Om_local_unit=eta_Om_local_unit,
        eta_k_wave=rp.eta_k_wave,
        ell_mult=rp.ell_mult,
        w_lock_gate=rp.w_lock_gate,
        T_wave_on=rp.T_wave_on,
        T_lock_end=rp.T_lock_end,
        T_win_open_end=rp.T_win_open_end,
        T_kw_start=rp.T_kw_start,
        T_kw_span=rp.T_kw_span,
    )

    def sched(t_phys: float) -> Tuple[float, float, float, float, float, float, float]:
        w_cool, _ = _cosine_cool(t_phys, bp.T_cool)
        sig_t = bp.sigma_cold + (bp.sigma_hot - bp.sigma_cold) * w_cool
        ramp_fi = 0.0 if t_phys < rp.T_k_fi_start else min(1.0, (t_phys - rp.T_k_fi_start) / max(1e-9, rp.T_k_fi_span))
        ek_fi = bp.eta_k * (0.002 + 0.998 * ramp_fi)
        ramp_ar = 0.0 if t_phys < rp.T_k_ar_start else min(1.0, (t_phys - rp.T_k_ar_start) / max(1e-9, rp.T_k_ar_span))
        ek_ar = bp.eta_k * (0.002 + 0.998 * ramp_ar)
        if not use_wave or t_phys < rp.T_wave_on:
            return sig_t, ek_ar, ek_fi, 0.0, 1.0, 0.0, 0.0
        open_frac, _ = _smooth_step(t_phys, rp.T_lock_end, rp.T_win_open_end)
        win_alpha = 1.0 - open_frac
        if t_phys < rp.T_wave_on + 1.0:
            r_in, _ = _smooth_step(t_phys, rp.T_wave_on, rp.T_wave_on + 1.0)
            w_gate = rp.w_lock_gate * r_in
        else:
            w_gate = rp.w_lock_gate + (1.0 - rp.w_lock_gate) * open_frac
        if w_gate > 0.0:
            inv_eta = w_gate * (win_alpha / eta_Om_local_unit + (1.0 - win_alpha) / rp.eta_Om_global)
            eta_om_t = 1.0 / max(1e-9, inv_eta)
        else:
            eta_om_t = 0.0
        ramp_kw = 0.0 if t_phys < rp.T_kw_start else min(1.0, (t_phys - rp.T_kw_start) / max(1e-9, rp.T_kw_span))
        ekw_t = rp.eta_k_wave * (0.002 + 0.998 * ramp_kw)
        return sig_t, ek_ar, ek_fi, w_gate, win_alpha, eta_om_t, ekw_t

    def derivs(x_, y_, lam_, bt_, Q_, R_, Om_, Kar_, Kfi_, Kw_, sig_t, ek_ar, ek_fi, w_gate, win_alpha, eta_om_t, ekw_t):
        s2 = sig_t * sig_t
        lam_abs = float(np.max(np.abs(lam_)))
        if not (lam_abs <= 20.0 and math.isfinite(lam_abs)):
            raise RuntimeError(f"Conformal scale overflow: max|lam|={lam_abs}")
        ep_e = np.exp(0.5 * lam_)[:, ar_op]
        em_e = np.exp(-0.5 * lam_)[:, ar_op]
        dx = em_e * x_[:, ar_dst] - ep_e * x_[:, ar_src] - bt_[:, ar_op]
        dy = em_e * y_[:, ar_dst] - ep_e * y_[:, ar_src]
        d2 = dx * dx + dy * dy
        denom = s2 + d2
        c_ar = (s2 - d2) / denom
        fac = -(4.0 * s2) / (denom * denom)
        k_fx = Kar_ * fac * dx
        k_fy = Kar_ * fac * dy
        gx = (k_fx * em_e) @ M_ar_dst - (k_fx * ep_e) @ M_ar_src
        gy_v = (k_fy * em_e) @ M_ar_dst - (k_fy * ep_e) @ M_ar_src
        gx -= bp.g1_a * np.sum(x_, axis=1, keepdims=True)
        gx -= (bp.gv_a / W) * (np.mean(x_ * x_, axis=1, keepdims=True) - 1.0) * x_
        gy_v -= bp.gy_a * y_
        diffx = x_[:, :, None] - x_[:, None, :]
        diffy = y_[:, :, None] - y_[:, None, :]
        dist2 = diffx * diffx + diffy * diffy
        logits = -bp.beta_a * dist2
        logits -= np.max(logits, axis=2, keepdims=True)
        ex = np.exp(logits)
        P = ex / np.sum(ex, axis=2, keepdims=True)
        P_sym = P + np.swapaxes(P, 1, 2)
        gx += 2.0 * gd_a * np.sum(P_sym * diffx, axis=2)
        gy_v += 2.0 * gd_a * np.sum(P_sym * diffy, axis=2)
        gl = (-0.5 * (
            k_fx * (em_e * x_[:, ar_dst] + ep_e * x_[:, ar_src])
            + k_fy * (em_e * y_[:, ar_dst] + ep_e * y_[:, ar_src])
        )) @ M_ar_op
        gb = (-k_fx) @ M_ar_op

        RQ_src, RtQ_dst, c_fi = _compact_op_transport(Q_, R_, fi_src, fi_dst, fi_op_masks)
        gQ = np.matmul(M_fi_dst_T, Kfi_[:, :, None] * RQ_src) + \
             np.matmul(M_fi_src_T, Kfi_[:, :, None] * RtQ_dst)
        gQ -= bp.g1_f * np.sum(Q_, axis=1, keepdims=True)
        G = np.matmul(Q_, np.swapaxes(Q_, 1, 2))
        gQ -= (bp.g2_f / W) * np.matmul(G, Q_)
        l_f = beta_f * G
        l_f -= np.max(l_f, axis=2, keepdims=True)
        ex_f = np.exp(l_f)
        P_f = ex_f / np.sum(ex_f, axis=2, keepdims=True)
        gQ -= gd_f * np.matmul(P_f + np.swapaxes(P_f, 1, 2), Q_)

        Omega_R = np.zeros_like(R_)
        for a, m in enumerate(fi_op_masks):
            if not np.any(m):
                continue
            Qd_w = Kfi_[:, m, None] * Q_[:, fi_dst[m], :]
            M_a = np.matmul(np.swapaxes(Qd_w, 1, 2), Q_[:, fi_src[m], :])
            MRt = np.matmul(M_a, np.swapaxes(R_[:, a, :, :], 1, 2))
            Omega_R[:, a, :, :] = 0.5 * (MRt - np.swapaxes(MRt, 1, 2))

        dOm = np.zeros_like(Om_)
        dKw = np.zeros_like(Kw_)
        if w_gate > 0.0:
            Q_eff = Q_ if perm_wave is None else Q_[:, perm_wave, :]
            if win_alpha > 0.0:
                sx = np.maximum(np.std(x_, axis=1, keepdims=True), 1e-3)
                ell_b = sx[:, :, None] * ell_unit
                gauss = np.exp(-0.5 * (diffx * diffx) / (ell_b * ell_b))
                env = (1.0 - win_alpha) + win_alpha * gauss
            else:
                gauss = None
                ell_b = None
                env = np.ones_like(diffx)

            coeff = rp.w_scale * w_gate
            W_pair = coeff * eye_mask * Kw_ * env
            _, c_wave, gQ_w_eff, gx_w_phase, gOm_raw = demodulate_and_grad(x_, Q_eff, Om_, W_pair)

            gx += gx_w_phase
            if win_alpha > 0.0 and gauss is not None and ell_b is not None:
                gx += np.sum(
                    (coeff * win_alpha / (ell_b * ell_b)) * eye_mask * Kw_ * gauss * c_wave * (-diffx),
                    axis=2,
                )
            if inv_perm_wave is None:
                gQ += gQ_w_eff
            else:
                gQ += gQ_w_eff[:, inv_perm_wave, :]

            if win_alpha > 0.0:
                sx_vec = np.maximum(np.std(x_, axis=1), 0.1)
                inv_eta_b = w_gate * (
                    win_alpha * (sx_vec * sx_vec) / eta_Om_local_unit
                    + (1.0 - win_alpha) * np.maximum(sx_vec * sx_vec, 0.25) / rp.eta_Om_global
                )
                dOm = (1.0 / np.maximum(1e-9, inv_eta_b))[:, None, None] * gOm_raw
            else:
                dOm = eta_om_t * gOm_raw

            dKw = ekw_t * w_gate * eye_mask * (bessel_r0(Kw_) * (env * c_wave) - 2.0 * Kw_ / rp.r_wave)

        vQ = gQ - np.sum(Q_ * gQ, axis=2, keepdims=True) * Q_
        dKar = ek_ar * (bessel_r0(Kar_) * c_ar - 2.0 * Kar_ / bp.r)
        dKfi = ek_fi * (bessel_r0(Kfi_) * c_fi - 2.0 * Kfi_ / bp.r)
        return gx, gy_v, gl, gb, vQ, Omega_R, dOm, dKar, dKfi, dKw

    dt = bp.dt
    reaw_step = int(round(rp.T_reaw / dt))
    T_auto = max(
        bp.T_cool,
        rp.T_k_fi_start + rp.T_k_fi_span,
        rp.T_k_ar_start + rp.T_k_ar_span,
        rp.T_win_open_end,
        rp.T_kw_start + rp.T_kw_span,
        rp.T_reaw if do_reaw else 0.0,
    )
    auto_step = int(round(T_auto / dt))
    min_dF_post = float("inf")
    F_prev = None
    reaw_frac_depleted = 0.0

    for step in range(bp.steps):
        # Exact instantaneous matched K_ar re-awakening pulse at t = T_reaw!
        if do_reaw and step == reaw_step:
            reaw_frac_depleted = float(np.mean(K_ar < rp.k_reaw_floor))
            K_ar = np.maximum(K_ar, rp.k_reaw_floor)
            F_prev = None  # reset post-reawakening Lyapunov tracking cleanly

        t1 = step * dt
        t2 = (step + 0.5) * dt
        t_end = (step + 1) * dt
        s1, eka1, ekf1, wg1, wa1, eom1, ekw1 = sched(t1)
        s2, eka2, ekf2, wg2, wa2, eom2, ekw2 = sched(t2)

        gx1, gy1, gl1, gb1, vQ1, OR1, dOm1, dKar1, dKfi1, dKw1 = derivs(
            x, y, lam, bt, Q, R, Omega, K_ar, K_fi, K_wave, s1, eka1, ekf1, wg1, wa1, eom1, ekw1
        )
        xm = x + 0.5 * dt * bp.eta_u * gx1
        ym = y + 0.5 * dt * bp.eta_u * gy1
        lm = lam + 0.5 * dt * bp.eta_l * gl1
        bm = bt + 0.5 * dt * bp.eta_b * gb1
        Qm = Q + 0.5 * dt * bp.eta_Q * vQ1
        Qm /= np.linalg.norm(Qm, axis=2, keepdims=True)
        Rm = cayley_batch(0.5 * dt * bp.eta_R * OR1, R)
        Omm = Omega + 0.5 * dt * dOm1
        Omm = 0.5 * (Omm - np.swapaxes(Omm, -1, -2))
        Karm = K_ar + 0.5 * dt * dKar1
        Kfim = K_fi + 0.5 * dt * dKfi1
        Kwm = K_wave + 0.5 * dt * dKw1
        if float(np.min(Karm)) <= 0.0 or float(np.min(Kfim)) <= 0.0 or float(np.min(Kwm)) <= 0.0:
            raise RuntimeError(f"Midpoint bond positivity violation at step {step}")

        gx2, gy2, gl2, gb2, vQ2, OR2, dOm2, dKar2, dKfi2, dKw2 = derivs(
            xm, ym, lm, bm, Qm, Rm, Omm, Karm, Kfim, Kwm, s2, eka2, ekf2, wg2, wa2, eom2, ekw2
        )
        x = x + dt * bp.eta_u * gx2
        y = y + dt * bp.eta_u * gy2
        lam = lam + dt * bp.eta_l * gl2
        bt = bt + dt * bp.eta_b * gb2
        Q = Q + dt * bp.eta_Q * vQ2
        Q /= np.linalg.norm(Q, axis=2, keepdims=True)
        R = cayley_batch(dt * bp.eta_R * OR2, R)
        Omega = Omega + dt * dOm2
        Omega = 0.5 * (Omega - np.swapaxes(Omega, -1, -2))
        K_ar = K_ar + dt * dKar2
        K_fi = K_fi + dt * dKfi2
        K_wave = K_wave + dt * dKw2
        if float(np.min(K_ar)) <= 0.0 or float(np.min(K_fi)) <= 0.0 or float(np.min(K_wave)) <= 0.0:
            raise RuntimeError(f"Full-step bond positivity violation at step {step}")

        if record_audit and step >= auto_step:
            se, _, _, wge, wae, _, _ = sched(t_end)
            F_now, _, _, _ = eval_one_wave_F(
                x, y, lam, bt, Q, R, Omega, K_ar, K_fi, K_wave,
                ar_edges_all, fi_edges_all, wp_eval, se, gd_f, beta_f, wge, wae, perm_wave,
            )
            if F_prev is not None:
                min_dF_post = min(min_dF_post, float(np.min(F_now - F_prev)))
            F_prev = F_now

    sf, _, _, wgf, waf, _, _ = sched(bp.steps * dt)
    F_tot, F_ar, F_fi, F_w = eval_one_wave_F(
        x, y, lam, bt, Q, R, Omega, K_ar, K_fi, K_wave,
        ar_edges_all, fi_edges_all, wp_eval, sf, gd_f, beta_f, wgf, waf, perm_wave,
    )
    best = int(np.argmax(F_tot))
    b_phys = np.exp(0.5 * lam[best]) * bt[best]
    Q_b = Q[best : best + 1]
    Q_b_eff = Q_b if perm_wave is None else Q_b[:, perm_wave, :]
    _, c_wave_b, _, _, _ = demodulate_and_grad(
        x[best : best + 1], Q_b_eff, Omega[best : best + 1], np.zeros((1, W, W))
    )
    off = ~np.eye(W, dtype=bool)
    return {
        "x": x[best],
        "y": y[best],
        "lam": lam[best],
        "bt": bt[best],
        "b": b_phys,
        "Q": Q[best],
        "R": R[best],
        "Omega": Omega[best],
        "K_ar": K_ar[best],
        "K_fi": K_fi[best],
        "K_wave": K_wave[best],
        "F": float(F_tot[best]),
        "F_ar": float(F_ar[best]),
        "F_fi": float(F_fi[best]),
        "F_wave": float(F_w[best]),
        "mean_c_wave": float(np.mean(c_wave_b[0][off])),
        "mean_K_wave": float(np.mean(K_wave[best][off])),
        "min_dF_post": min_dF_post,
        "reaw_frac_depleted": reaw_frac_depleted,
        "best_idx": best,
    }


def _worker_job(args: Tuple[str, int, str, ReawakenParams, float]) -> Tuple[str, int, str, float, Dict[str, Any]]:
    regime, seed, arm, rp, frac_lie_b = args
    t0 = time.time()
    s_init = seed + 10000
    if regime == "A":
        w = make_adelic_world(seed=seed, frac_lie=0.25)
        ar = np.concatenate([w.sh_edges, w.ar_edges], axis=0)
        fi = np.concatenate([w.sh_edges, w.fi_edges], axis=0)
        ar_h = np.concatenate([w.sh_held, w.ar_held], axis=0)
        fi_h = np.concatenate([w.sh_held, w.fi_held], axis=0)
        ar_l = np.concatenate([w.sh_is_lie, w.ar_is_lie], axis=0)
        fi_l = np.concatenate([w.sh_is_lie, w.fi_is_lie], axis=0)
        res = run_reawaken_crystal(w.W, ar, fi, rp, arm=arm, seed=s_init, record_audit=(arm == "one_wave_reaw" and seed == PILOT_SEEDS_A[0]))
        m = eval_crystal(w.W, w.perm, ar_h, fi_h, w.lam_targets, ar_l, fi_l, res)
    else:
        w = make_disjoint_clues_world(seed=seed, frac_lie_ar=frac_lie_b, frac_lie_fi=0.25)
        res = run_reawaken_crystal(w["W"], w["ar_edges"], w["fi_edges"], rp, arm=arm, seed=s_init, record_audit=(arm == "one_wave_reaw" and seed == PILOT_SEEDS_B[0]))
        m = eval_crystal(w["W"], w["perm"], w["ar_held"], w["fi_held"], w["lam_targets"], w["ar_is_lie"], w["fi_is_lie"], res)
    m["reaw_frac_depleted"] = float(res["reaw_frac_depleted"])
    return regime, seed, arm, time.time() - t0, m


def _exact_perm_p(a: np.ndarray, b: np.ndarray, higher_is_better: bool = True) -> Tuple[float, int, float]:
    diff = (a - b) if higher_is_better else (b - a)
    n = len(diff)
    obs = float(np.mean(diff))
    ge = 0
    for mask in range(1 << n):
        signs = np.array([1.0 if (mask & (1 << i)) else -1.0 for i in range(n)])
        if float(np.mean(diff * signs)) >= obs - 1e-15:
            ge += 1
    return obs, int(np.sum(diff > 0)), ge / (1 << n)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-seeds", type=int, default=6)
    ap.add_argument("--frac-lie-b", type=float, default=0.35)
    ap.add_argument("--workers", type=int, default=min(6, os.cpu_count() or 4))
    ap.add_argument("--steps", type=int, default=9000)
    ap.add_argument("--out-tag", type=str, default="pilot_v6_reawaken")
    ap.add_argument("--reaw-first-regb-only", action="store_true")
    args = ap.parse_args()

    errs = verify_frechet_gradients()
    assert max(errs.values()) < 1e-8
    print("Frechet gradients verified:", errs)

    if args.reaw_first_regb_only:
        rp = ReawakenParams(
            base=AdelicEqParams(steps=args.steps, R_batch=8),
            T_reaw=36.0,
            T_wave_on=54.0,
            T_lock_end=62.0,
            T_win_open_end=68.0,
            T_kw_start=62.0,
            T_kw_span=6.0,
        )
        arms = ("decoupled_reaw", "one_wave_reaw", "shuffled_reaw")
        seeds_a = ()
        seeds_b = PILOT_SEEDS_B[: args.n_seeds]
    else:
        rp = ReawakenParams(base=AdelicEqParams(steps=args.steps, R_batch=8))
        arms = ("decoupled", "decoupled_reaw", "one_wave_no_reaw", "one_wave_reaw", "shuffled_reaw")
        seeds_a = PILOT_SEEDS_A[: args.n_seeds]
        seeds_b = PILOT_SEEDS_B[: args.n_seeds]

    jobs = (
        [("A", s, a, rp, args.frac_lie_b) for s in seeds_a for a in arms]
        + [("B", s, a, rp, args.frac_lie_b) for s in seeds_b for a in arms]
    )
    t0 = time.time()
    with ProcessPoolExecutor(max_workers=args.workers) as ex:
        rows = list(ex.map(_worker_job, jobs))
    wall = time.time() - t0
    print(f"\n=== COMPLETED {len(jobs)} runs in {wall:.1f}s (n_seeds={args.n_seeds}/regime) ===")

    summary: Dict[str, Any] = {}
    for reg, label in (
        ("A", f"REGIME A (n={args.n_seeds}, R-X14 25% lies, K_sh severed)"),
        ("B", f"REGIME B (n={args.n_seeds}, ZERO shared clues, {int(round(args.frac_lie_b*100))}% open lies)"),
    ):
        reg_rows = [r for r in rows if r[0] == reg]
        if not reg_rows:
            continue
        print(f"\n--- {label} ---")
        summary[reg] = {}
        for arm in arms:
            sub = [m for _, _, a, _, m in reg_rows if a == arm]
            s_d = {
                k: float(np.mean([r[k] for r in sub]))
                for k in ("arch_held", "ord", "lam_err", "fin_held", "wr_ar", "mean_c_wave", "mean_K_wave", "x2q_acc", "q2x_acc")
            }
            summary[reg][arm] = s_d
            print(
                f"  {arm:17s}: arch={s_d['arch_held']:.4f} ord={s_d['ord']:.4f} lam={s_d['lam_err']:.4f} "
                f"fin={s_d['fin_held']:.4f} wr_ar={s_d['wr_ar']:.3f} | cw={s_d['mean_c_wave']:.3f} Kw={s_d['mean_K_wave']:.3f} "
                f"x2q={s_d['x2q_acc']:.3f} q2x={s_d['q2x_acc']:.3f}"
            )
        # Paired comparisons for one_wave_reaw vs controls
        print("  Paired exact permutation contrasts (one_wave_reaw vs controls):")
        for metric, ctrl, hib in (
            ("arch_held", "decoupled", True),
            ("arch_held", "decoupled_reaw", True),
            ("arch_held", "shuffled_reaw", True),
            ("lam_err", "decoupled_reaw", False),
            ("lam_err", "shuffled_reaw", False),
            ("x2q_acc", "shuffled_reaw", True),
            ("mean_K_wave", "shuffled_reaw", True),
        ):
            if ctrl not in arms:
                continue
            by_ow = {s: m[metric] for _, s, a, _, m in reg_rows if a == "one_wave_reaw"}
            by_ct = {s: m[metric] for _, s, a, _, m in reg_rows if a == ctrl}
            ss = sorted(by_ow)
            gain, wins, p = _exact_perm_p(np.array([by_ow[s] for s in ss]), np.array([by_ct[s] for s in ss]), hib)
            print(f"    {metric:12s} vs {ctrl:15s}: gain={gain:+.4f} wins={wins}/{len(ss)} p_exact={p:.5f}")

    print("\n--- Audit & Per-world Detail (one_wave_reaw) ---")
    for reg, s, a, dt, m in rows:
        if a == "one_wave_reaw":
            print(
                f"  [Reg {reg} s={s}] arch={m['arch_held']:.3f} ord={m['ord']:.3f} lam={m['lam_err']:.4f} "
                f"fin={m['fin_held']:.3f} cw={m['mean_c_wave']:.3f} Kw={m['mean_K_wave']:.3f} "
                f"x2q={m['x2q_acc']:.3f} q2x={m['q2x_acc']:.3f} angs={m['wave_angs_deg']} min_dF={m['min_dF_post']}"
            )

    out_dir = REPO_ROOT / "results" / "geometry_of_number" / "one_wave_bridge_pilot"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / f"{args.out_tag}.json"
    out_path.write_text(json.dumps({
        "epistemic_tier": "PRELIMINARY / EXPLORATORY",
        "out_tag": args.out_tag,
        "wall_seconds": wall,
        "gradient_check": errs,
        "params": {
            "n_seeds": args.n_seeds,
            "frac_lie_b": args.frac_lie_b,
            "steps": args.steps,
            "w_scale": rp.w_scale,
            "local_mob_coeff": rp.local_mob_coeff,
            "T_reaw": rp.T_reaw,
            "k_reaw_floor": rp.k_reaw_floor,
        },
        "summary": summary,
        "rows": [{"regime": reg, "seed": s, "arm": a, "wall_s": dt, **m} for reg, s, a, dt, m in rows],
    }, indent=2), encoding="utf-8")
    print(f"\nSaved receipt: {out_path.relative_to(REPO_ROOT)}")


if __name__ == "__main__":
    main()
