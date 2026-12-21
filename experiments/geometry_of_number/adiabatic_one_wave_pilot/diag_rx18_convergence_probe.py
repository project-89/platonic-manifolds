"""Exploratory DEV-only convergence probe (strictly DEV seeds 1090001..1090010):
  Probe A: Post-hoc wave-fit control on settled decoupled maps vs co-evolving R-X17 one_wave_reaw
           (Claude Opus 5.5 R-X17 Guardrail #10).
  Probe B: Blind unlabeled 50/50 Cross-Place Correspondence De-Mixing (Euler R-P18 x Riemann R-X17) —
           every training site has 2 unlabeled candidates {(x_i, Q_i), (x_i, Q_{pi(i)})} in random slot
           order; compares living K_wave CLR vs frozen K_wave vs Euler-style discrete_pool & live_pool!
"""
from __future__ import annotations

import os
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["VECLIB_MAXIMUM_THREADS"] = "1"
os.environ["NUMEXPR_NUM_THREADS"] = "1"

from concurrent.futures import ProcessPoolExecutor
import math
from pathlib import Path
import sys
import time
import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[3]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from experiments.geometry_of_number.adiabatic_one_wave.physics import (
    AdiabaticOneWaveParams,
    _smooth_step,
    demodulate_and_grad,
    make_init_bundle,
    run_adiabatic_one_wave,
    skew_eigh_batch,
    universal_ell_unit,
)
from experiments.geometry_of_number.adiabatic_one_wave.run import _eval_metrics, _eval_wave_translation, _sub_seed
from experiments.geometry_of_number.adiabatic_one_wave.worlds import (
    DEV_SEEDS,
    make_disjoint_z30_world,
    make_disjoint_z42_world,
)
from experiments.geometry_of_number.prime_ladder_phase.physics import bessel_r0, clr_cost_exact


def run_posthoc_wave_on_settled(
    x_fixed: np.ndarray,
    Q_fixed: np.ndarray,
    D: int,
    params: AdiabaticOneWaveParams,
    wave_site_mask: np.ndarray,
    init_Omega: np.ndarray,
    init_Kw: np.ndarray,
) -> dict:
    """Evolve ONLY Omega and K_wave on frozen settled decoupled (x_fixed, Q_fixed)
    using the exact R-X17 [54, 102] adiabatic RG + post-window CLR schedule."""
    R_b = init_Omega.shape[0]
    W = len(x_fixed)
    x = np.broadcast_to(x_fixed[None, :], (R_b, W)).copy()
    Q = np.broadcast_to(Q_fixed[None, :, :], (R_b, W, D)).copy()
    Omega = init_Omega.copy()
    Kw = init_Kw.copy()

    sm_bool = np.asarray(wave_site_mask, dtype=bool)
    sm = sm_bool.astype(np.float64)
    tr_idx = np.flatnonzero(sm_bool)
    pair_mask = (1.0 - np.eye(W, dtype=np.float64)[None, :, :]) * (sm[None, :, None] * sm[None, None, :])
    pair_bool = pair_mask[0] > 0.5
    ti, tj = np.triu_indices(W, k=1)
    act = pair_bool[ti, tj]
    triu_i, triu_j = ti[act], tj[act]

    diffx = x[:, :, None] - x[:, None, :]
    sx_raw = np.std(x[:, tr_idx], axis=1, keepdims=True)
    sx = np.maximum(sx_raw, 1e-3)
    sx_vec = np.maximum(sx_raw[:, 0], 0.1)
    sx2 = np.maximum(sx_vec * sx_vec, 0.25)

    w_s = params.w_scale_for(W)
    ell_unit = universal_ell_unit(W, params.ell_mult)
    eta_om_glob_eff = params.eta_om_global_for(W)
    eta_Om_local_unit = params.eta_om_local_unit_for(W)
    T_rg_end = params.T_lock_end + 0.75 * max(0.0, params.T_win_open_end - params.T_lock_end)

    dt = params.dt_for(W)
    t0 = params.T_wave_on
    n_steps = int(round((params.T_end - t0) / dt))

    def sched(t_phys: float):
        u_rg, _ = _smooth_step(t_phys, params.T_lock_end, T_rg_end)
        m_rg = float(W) ** u_rg
        bl_frac, _ = _smooth_step(t_phys, T_rg_end, params.T_win_open_end)
        win_alpha = 1.0 - bl_frac
        if t_phys < params.T_wave_on + 1.0:
            r_in, _ = _smooth_step(t_phys, params.T_wave_on, params.T_wave_on + 1.0)
            w_gate = params.w_lock_gate * r_in
        else:
            gate_open, _ = _smooth_step(t_phys, params.T_gate_open_start, params.T_gate_open_end)
            w_gate = params.w_lock_gate + (1.0 - params.w_lock_gate) * gate_open
        if w_gate > 0.0:
            f_glob = min(1.0, (m_rg * m_rg - 1.0) / max(1.0, float(W * W - 1)))
            inv_eta = w_gate * ((1.0 - f_glob) * (m_rg * m_rg) / eta_Om_local_unit + f_glob / eta_om_glob_eff)
            eta_om_t = 1.0 / max(1e-9, inv_eta)
        else:
            eta_om_t = 0.0
        if t_phys < params.T_kw_start:
            ekw_t = 0.0
        else:
            ramp_kw = min(1.0, (t_phys - params.T_kw_start) / max(1e-9, params.T_kw_span))
            ekw_t = params.eta_k_wave * (0.002 + 0.998 * ramp_kw)
        return w_gate, win_alpha, m_rg, eta_om_t, ekw_t

    def derivs_w(Om_, Kw_, w_gate, win_alpha, m_rg, eta_om_t, ekw_t):
        dOm = np.zeros_like(Om_)
        dKw = np.zeros_like(Kw_)
        if w_gate <= 0.0:
            return dOm, dKw
        if win_alpha > 0.0:
            ell_b = sx[:, :, None] * ell_unit * m_rg
            env = (1.0 - win_alpha) + win_alpha * np.exp(-0.5 * (diffx * diffx) / (ell_b * ell_b))
        else:
            env = np.ones_like(diffx)
        W_pair = (w_s * w_gate) * pair_mask * Kw_ * env
        _, c_wave, _, _, gOm_raw = demodulate_and_grad(x, Q, Om_, W_pair)
        if win_alpha > 0.0:
            f_glob = min(1.0, (m_rg * m_rg - 1.0) / max(1.0, float(W * W - 1)))
            inv_eta_b = w_gate * (
                (1.0 - f_glob) * (m_rg * m_rg) * (sx_vec * sx_vec) / eta_Om_local_unit
                + f_glob * sx2 / eta_om_glob_eff
            )
            dOm = (1.0 / np.maximum(1e-9, inv_eta_b))[:, None, None] * gOm_raw
        else:
            dOm = eta_om_t * gOm_raw
        if ekw_t > 0.0:
            kw_u = Kw_[:, triu_i, triu_j]
            cw_u = c_wave[:, triu_i, triu_j]
            dkw_u = ekw_t * (bessel_r0(kw_u) * cw_u - 2.0 * kw_u / params.r_wave)
            dKw[:, triu_i, triu_j] = dkw_u
            dKw[:, triu_j, triu_i] = dkw_u
        return dOm, dKw

    for step in range(n_steps):
        t1 = t0 + step * dt
        t2 = t1 + 0.5 * dt
        dOm1, dKw1 = derivs_w(Omega, Kw, *sched(t1))
        Omm = Omega + 0.5 * dt * dOm1
        Omm = 0.5 * (Omm - np.swapaxes(Omm, -1, -2))
        Kwm = Kw + 0.5 * dt * dKw1
        dOm2, dKw2 = derivs_w(Omm, Kwm, *sched(t2))
        Omega = Omega + dt * dOm2
        Omega = 0.5 * (Omega - np.swapaxes(Omega, -1, -2))
        Kw = Kw + dt * dKw2

    _, c_fin, _, _, _ = demodulate_and_grad(x, Q, Omega, np.zeros((R_b, W, W)))
    F_w = 0.5 * w_s * np.sum(pair_mask * (Kw * c_fin - clr_cost_exact(Kw, params.r_wave)), axis=(1, 2))
    best = int(np.argmax(F_w))
    return {
        "Omega": Omega[best],
        "K_wave": Kw[best],
        "mean_c_wave": float(np.mean(c_fin[best][pair_bool])),
        "mean_K_wave": float(np.mean(Kw[best][pair_bool])),
    }


def _worker_probe_a(args):
    kind, seed = args
    params = AdiabaticOneWaveParams()
    if kind == "g2":
        w = make_disjoint_z30_world(seed, 0.25, 0.25)
    elif kind == "g3":
        w = make_disjoint_z30_world(seed, 0.35, 0.25)
    else:
        w = make_disjoint_z42_world(seed, 0.25, 0.25)
    rng_init = np.random.default_rng(_sub_seed(seed, kind, "init"))
    ib = make_init_bundle(rng_init, params.R_batch, w.W, w.D_compact, w.M_ar, w.M_fi, len(w.ar_edges), len(w.fi_edges), params)
    r_dec = run_adiabatic_one_wave(w.W, w.D_compact, w.M_ar, w.M_fi, w.ar_edges, w.fi_edges, params, mode="decoupled_reaw", init_bundle=ib, wave_site_mask=w.wave_train_mask)
    r_ow = run_adiabatic_one_wave(w.W, w.D_compact, w.M_ar, w.M_fi, w.ar_edges, w.fi_edges, params, mode="one_wave_reaw", init_bundle=ib, wave_site_mask=w.wave_train_mask)
    m_dec = _eval_metrics(w.W, w.M_ar, w.perm, w.lam_targets, w.ar_held, w.fi_held, w.ar_is_lie, w.fi_is_lie, r_dec, w.wave_train_mask, w.wave_held_sites)
    m_ow = _eval_metrics(w.W, w.M_ar, w.perm, w.lam_targets, w.ar_held, w.fi_held, w.ar_is_lie, w.fi_is_lie, r_ow, w.wave_train_mask, w.wave_held_sites)

    ph = run_posthoc_wave_on_settled(r_dec["x"], r_dec["Q"], w.D_compact, params, w.wave_train_mask, ib["Omega"], ib["K_wave"])
    tr_ph = _eval_wave_translation(r_dec["x"], r_dec["Q"], ph["Omega"], w.wave_train_mask, w.wave_held_sites)
    return {
        "kind": kind, "seed": seed,
        "ow_cw": m_ow["c_wave"], "ph_cw": ph["mean_c_wave"],
        "ow_kw": m_ow["K_wave"], "ph_kw": ph["mean_K_wave"],
        "ow_ht": m_ow["held_trans"], "ph_ht": tr_ph["held_trans"],
        "ow_lam": m_ow["lam_err"], "dec_lam": m_dec["lam_err"],
        "ow_mae": m_ow["med_ae"], "dec_mae": m_dec["med_ae"],
    }


def _auroc(scores: np.ndarray, labels: np.ndarray) -> float:
    pos = scores[labels == 1]
    neg = scores[labels == 0]
    wins = 0.0
    for p in pos:
        wins += float(np.sum(p > neg)) + 0.5 * float(np.sum(p == neg))
    return wins / max(1, len(pos) * len(neg))


def _run_demix_episode(
    x_cand: np.ndarray,
    Q_cand: np.ndarray,
    D: int,
    W_orig: int,
    mode: str,
    rng: np.random.Generator,
    R_b: int = 8,
    n_rounds: int = 3,
    Kw_init_mat: np.ndarray | None = None,
) -> dict:
    """Blind 2*n_tr candidate cross-place de-mixing on settled maps!
    Candidates are UNLABELED pairs (x_cand[u], Q_cand[u]), half true, half scrambled decoy.
    Same-site pairs (u, v) representing alternative matches of the same site are masked out.
    Modes:
      - 'live_pool'     : continuous within-round living K_wave CLR + multi-round geometric/arith pooling
      - 'discrete_pool' : frozen K_wave within each round + passive CLR drift pooled between rounds
      - 'live_single'   : single-round living K_wave CLR (no consolidation rounds)
      - 'frozen'        : frozen K_wave === 0.45 throughout (static baseline)
    """
    M = len(x_cand)
    n_tr = M // 2
    x = np.broadcast_to(x_cand[None, :], (R_b, M)).copy()
    Q = np.broadcast_to(Q_cand[None, :, :], (R_b, M, D)).copy()

    # Mask out diagonal AND same-site conflicting candidates (2k, 2k+1) — purely observable since both share x_i!
    pair_mask = np.ones((M, M), dtype=np.float64) - np.eye(M, dtype=np.float64)
    for k in range(n_tr):
        pair_mask[2 * k, 2 * k + 1] = 0.0
        pair_mask[2 * k + 1, 2 * k] = 0.0
    pair_mask3 = pair_mask[None, :, :]
    ti, tj = np.triu_indices(M, k=1)
    act = pair_mask[ti, tj] > 0.5
    triu_i, triu_j = ti[act], tj[act]

    params = AdiabaticOneWaveParams()
    w_s = params.w_scale_for(W_orig) * 0.5  # keep per-site force budget matched with 2x candidates
    ell_unit = universal_ell_unit(W_orig, params.ell_mult)
    eta_om_glob_eff = params.eta_om_global_for(W_orig)
    eta_Om_local_unit = params.eta_om_local_unit_for(W_orig)
    diffx = x[:, :, None] - x[:, None, :]
    sx = np.maximum(np.std(x_cand[::2]), 1e-3)
    sx_vec = max(sx, 0.1)
    sx2 = max(sx_vec * sx_vec, 0.25)
    dt = 0.010

    Kw_pool = np.full((M, M), params.k0_wave, dtype=np.float64) if Kw_init_mat is None else Kw_init_mat.copy()
    rounds = 1 if mode in ("live_single", "frozen") else n_rounds

    best_Om = None
    best_Kw = None
    best_F = -1e18

    for rd in range(rounds):
        Om_raw = rng.normal(0.0, 0.3, size=(R_b, D, D))
        Omega = 0.5 * (Om_raw - np.swapaxes(Om_raw, -1, -2))
        Kw_phys = np.broadcast_to(Kw_pool[None, :, :], (R_b, M, M)).copy()
        Kw_rec = Kw_phys.copy()  # passive recorder for discrete_pool

        # Round 0: full adiabatic RG [54..102] (48 units -> 4800 steps? Use 2400 steps dt=0.015? No, exact dt=0.010, faster 24 units!)
        # Actually use exact R-X17 schedule duration for rd==0 (T=48 -> 4800 steps is ~1.5s for R_b=8, M=48!), and 16 units for rd>=1!
        t_start = 54.0 if rd == 0 else 72.0
        t_end = 102.0
        n_steps = int(round((t_end - t_start) / dt))
        T_rg_end = params.T_lock_end + 0.75 * (params.T_win_open_end - params.T_lock_end)

        def sched(t_phys: float):
            if rd > 0:
                # Subsequent consolidation rounds start with wider window -> global quickly
                u_rg, _ = _smooth_step(t_phys, 74.0, 82.0)
                m_rg = float(W_orig) ** (0.35 + 0.65 * u_rg)
                bl_frac, _ = _smooth_step(t_phys, 80.0, 86.0)
                win_alpha = 1.0 - bl_frac
                w_gate = 0.25 + 0.75 * _smooth_step(t_phys, 74.0, 84.0)[0]
                ekw_t = params.eta_k_wave if t_phys >= 86.0 else 0.0
            else:
                u_rg, _ = _smooth_step(t_phys, params.T_lock_end, T_rg_end)
                m_rg = float(W_orig) ** u_rg
                bl_frac, _ = _smooth_step(t_phys, T_rg_end, params.T_win_open_end)
                win_alpha = 1.0 - bl_frac
                if t_phys < params.T_wave_on + 1.0:
                    w_gate = params.w_lock_gate * _smooth_step(t_phys, params.T_wave_on, params.T_wave_on + 1.0)[0]
                else:
                    w_gate = params.w_lock_gate + (1.0 - params.w_lock_gate) * _smooth_step(t_phys, params.T_gate_open_start, params.T_gate_open_end)[0]
                if t_phys < params.T_kw_start:
                    ekw_t = 0.0
                else:
                    ramp_kw = min(1.0, (t_phys - params.T_kw_start) / max(1e-9, params.T_kw_span))
                    ekw_t = params.eta_k_wave * (0.002 + 0.998 * ramp_kw)
            f_glob = min(1.0, (m_rg * m_rg - 1.0) / max(1.0, float(W_orig * W_orig - 1)))
            inv_eta = max(1e-9, w_gate * ((1.0 - f_glob) * (m_rg * m_rg) / eta_Om_local_unit + f_glob / eta_om_glob_eff))
            eta_om_t = 1.0 / inv_eta if w_gate > 0.0 else 0.0
            return w_gate, win_alpha, m_rg, eta_om_t, ekw_t

        def derivs_m(Om_, Kw_p, Kw_r, w_gate, win_alpha, m_rg, eta_om_t, ekw_t):
            dOm = np.zeros_like(Om_)
            dKp = np.zeros_like(Kw_p)
            dKr = np.zeros_like(Kw_r)
            if w_gate <= 0.0:
                return dOm, dKp, dKr
            if win_alpha > 0.0:
                ell_b = sx * ell_unit * m_rg
                env = (1.0 - win_alpha) + win_alpha * np.exp(-0.5 * (diffx * diffx) / (ell_b * ell_b))
            else:
                env = np.ones_like(diffx)
            W_pair = (w_s * w_gate) * pair_mask3 * Kw_p * env
            _, c_wave, _, _, gOm_raw = demodulate_and_grad(x, Q, Om_, W_pair)
            if win_alpha > 0.0:
                f_glob = min(1.0, (m_rg * m_rg - 1.0) / max(1.0, float(W_orig * W_orig - 1)))
                inv_eta_b = w_gate * (
                    (1.0 - f_glob) * (m_rg * m_rg) * (sx_vec * sx_vec) / eta_Om_local_unit
                    + f_glob * sx2 / eta_om_glob_eff
                )
                dOm = (1.0 / max(1e-9, inv_eta_b)) * gOm_raw
            else:
                dOm = eta_om_t * gOm_raw
            if ekw_t > 0.0 and mode != "frozen":
                cw_u = c_wave[:, triu_i, triu_j]
                if mode in ("live_pool", "live_single"):
                    kw_u = Kw_p[:, triu_i, triu_j]
                    dk = ekw_t * (bessel_r0(kw_u) * cw_u - 2.0 * kw_u / params.r_wave)
                    dKp[:, triu_i, triu_j] = dk
                    dKp[:, triu_j, triu_i] = dk
                elif mode == "discrete_pool":
                    # Frozen Kw_p inside round; passive CLR recorded in Kw_r
                    kw_u = Kw_r[:, triu_i, triu_j]
                    dk = ekw_t * (bessel_r0(kw_u) * cw_u - 2.0 * kw_u / params.r_wave)
                    dKr[:, triu_i, triu_j] = dk
                    dKr[:, triu_j, triu_i] = dk
            return dOm, dKp, dKr

        for step in range(n_steps):
            t1 = t_start + step * dt
            t2 = t1 + 0.5 * dt
            dOm1, dKp1, dKr1 = derivs_m(Omega, Kw_phys, Kw_rec, *sched(t1))
            Omm = Omega + 0.5 * dt * dOm1
            Omm = 0.5 * (Omm - np.swapaxes(Omm, -1, -2))
            Kpm = Kw_phys + 0.5 * dt * dKp1
            Krm = Kw_rec + 0.5 * dt * dKr1
            dOm2, dKp2, dKr2 = derivs_m(Omm, Kpm, Krm, *sched(t2))
            Omega = Omega + dt * dOm2
            Omega = 0.5 * (Omega - np.swapaxes(Omega, -1, -2))
            Kw_phys = Kw_phys + dt * dKp2
            Kw_rec = Kw_rec + dt * dKr2

        Kw_eff = Kw_rec if mode == "discrete_pool" else Kw_phys
        _, c_fin, _, _, _ = demodulate_and_grad(x, Q, Omega, np.zeros((R_b, M, M)))
        F_w = 0.5 * w_s * np.sum(pair_mask3 * (Kw_eff * c_fin - clr_cost_exact(Kw_eff, params.r_wave)), axis=(1, 2))
        b_idx = int(np.argmax(F_w))
        best_F = float(F_w[b_idx])
        best_Om = Omega[b_idx].copy()
        best_Kw = Kw_eff[b_idx].copy()

        # Observable non-collapsed pooling for multi-round modes (Euler R-P18 style!):
        # pool replicates whose mean positive F_w exceeds median (or alive non-starved pool)
        alive = np.mean(Kw_eff * pair_mask3, axis=(1, 2)) > 0.05
        if np.any(alive):
            Kw_pool = np.mean(Kw_eff[alive], axis=0)
        else:
            Kw_pool = np.mean(Kw_eff, axis=0)

    # Blind per-candidate score: sum of surviving K_wave connections (or alignment sum for frozen)
    _, c_b, _, _, _ = demodulate_and_grad(x_cand[None, :], Q_cand[None, :, :], best_Om[None, :, :], np.zeros((1, M, M)))
    if mode == "frozen":
        cand_score = np.sum(pair_mask * c_b[0], axis=1)
    else:
        cand_score = np.sum(pair_mask * best_Kw, axis=1)
    return {"Omega": best_Om, "K_wave": best_Kw, "cand_score": cand_score, "F_w": best_F}


def _worker_probe_b(seed: int):
    params = AdiabaticOneWaveParams()
    w = make_disjoint_z30_world(seed, 0.25, 0.25)
    rng_init = np.random.default_rng(_sub_seed(seed, "g2", "init"))
    ib = make_init_bundle(rng_init, params.R_batch, w.W, w.D_compact, w.M_ar, w.M_fi, len(w.ar_edges), len(w.fi_edges), params)
    r_dec = run_adiabatic_one_wave(w.W, w.D_compact, w.M_ar, w.M_fi, w.ar_edges, w.fi_edges, params, mode="decoupled_reaw", init_bundle=ib, wave_site_mask=w.wave_train_mask)

    # Build 50/50 UNLABELED candidate mixture on training sites: true (x_i, Q_i) + scrambled (x_i, Q_{pi(i)})
    tr_idx = np.flatnonzero(w.wave_train_mask)
    rng_mix = np.random.default_rng(seed ^ 0xBEEF18)
    # Random derangement on tr_idx so decoy is strictly wrong on every site
    while True:
        pi_tr = rng_mix.permutation(tr_idx)
        if not np.any(pi_tr == tr_idx):
            break
    x_cand = np.zeros(2 * len(tr_idx), dtype=np.float64)
    Q_cand = np.zeros((2 * len(tr_idx), w.D_compact), dtype=np.float64)
    is_true = np.zeros(2 * len(tr_idx), dtype=np.int64)
    true_slot = np.zeros(len(tr_idx), dtype=np.int64)
    for k, site in enumerate(tr_idx):
        flip = int(rng_mix.integers(0, 2))
        true_slot[k] = flip
        dec_site = int(pi_tr[k])
        x_cand[2 * k] = r_dec["x"][site]
        x_cand[2 * k + 1] = r_dec["x"][site]
        if flip == 0:
            Q_cand[2 * k] = r_dec["Q"][site]
            Q_cand[2 * k + 1] = r_dec["Q"][dec_site]
            is_true[2 * k] = 1
        else:
            Q_cand[2 * k] = r_dec["Q"][dec_site]
            Q_cand[2 * k + 1] = r_dec["Q"][site]
            is_true[2 * k + 1] = 1

    out = {"seed": seed}
    for mode in ("live_pool", "discrete_pool", "live_single", "frozen"):
        res = _run_demix_episode(x_cand, Q_cand, w.D_compact, w.W, mode, np.random.default_rng(seed ^ 0x12345))
        sc = res["cand_score"]
        auc = _auroc(sc, is_true)
        # Blind per-site winner selection (pick higher-scoring candidate slot at each training site!)
        chosen_ok = 0
        chosen_Q = np.zeros((len(tr_idx), w.D_compact), dtype=np.float64)
        for k in range(len(tr_idx)):
            pick = 0 if sc[2 * k] >= sc[2 * k + 1] else 1
            if pick == true_slot[k]:
                chosen_ok += 1
            chosen_Q[k] = Q_cand[2 * k + pick]
        pair_acc = chosen_ok / len(tr_idx)

        # Strictly out-of-sample held-site translation using ONLY the blindly selected training pairs + Omega!
        ev, V = skew_eigh_batch(res["Omega"][None, :, :])
        ev, V = ev[0], V[0]
        Vh = V.conj().T
        x_tr = r_dec["x"][tr_idx]
        Qt_tr = chosen_Q @ V.conj()
        U_tr = ((np.exp(-1j * x_tr[:, None] * ev[None, :]) * Qt_tr) @ V.T).real
        q_sum = np.sum(U_tr, axis=0)
        nrm = float(np.linalg.norm(q_sum))
        ht = 0.0
        if nrm > 1e-12:
            q_beam = q_sum / nrm
            psi_all = ((np.exp(1j * r_dec["x"][:, None] * ev[None, :]) * (Vh @ q_beam)[None, :]) @ V.T).real
            x2q_ok = sum(1 for i in w.wave_held_sites if int(np.argmax(r_dec["Q"] @ psi_all[int(i)])) == int(i))
            q2x_ok = sum(1 for i in w.wave_held_sites if int(np.argmax(psi_all @ r_dec["Q"][int(i)])) == int(i))
            ht = 0.5 * (x2q_ok + q2x_ok) / len(w.wave_held_sites)
        out[mode] = {"auc": auc, "pair_acc": pair_acc, "held_trans": ht}
    return out


def main():
    t0 = time.time()
    print("=== PROBE A: Post-hoc wave-fit control vs Co-evolving R-X17 (DEV seeds 1090001..1090010) ===", flush=True)
    jobs_a = [(k, s) for k in ("g2", "g3", "g4") for s in DEV_SEEDS[:6]]
    with ProcessPoolExecutor(max_workers=8) as ex:
        rows_a = list(ex.map(_worker_probe_a, jobs_a))
    for k in ("g2", "g3", "g4"):
        sub = [r for r in rows_a if r["kind"] == k]
        ow_ht = np.mean([r["ow_ht"] for r in sub])
        ph_ht = np.mean([r["ph_ht"] for r in sub])
        ow_cw = np.mean([r["ow_cw"] for r in sub])
        ph_cw = np.mean([r["ph_cw"] for r in sub])
        ow_lam = np.median([r["ow_lam"] for r in sub])
        dec_lam = np.median([r["dec_lam"] for r in sub])
        lam_wins = sum(r["ow_lam"] < r["dec_lam"] for r in sub)
        ht_wins = sum(r["ow_ht"] > r["ph_ht"] for r in sub)
        ht_ties = sum(abs(r["ow_ht"] - r["ph_ht"]) < 1e-12 for r in sub)
        print(f"  {k} (n={len(sub)}): co-evol ht={ow_ht:.3f} vs posthoc ht={ph_ht:.3f} (W/T/L={ht_wins}/{ht_ties}/{len(sub)-ht_wins-ht_ties}) | cw={ow_cw:.3f} vs {ph_cw:.3f} | lam_med={ow_lam:.4f} vs dec/ph={dec_lam:.4f} ({lam_wins}/{len(sub)} wins)", flush=True)

    print("\n=== PROBE B: Blind Unlabeled 50/50 Cross-Place Correspondence De-Mixing (Z_30, DEV 1090001..1090006) ===", flush=True)
    with ProcessPoolExecutor(max_workers=6) as ex:
        rows_b = list(ex.map(_worker_probe_b, list(DEV_SEEDS[:6])))
    for mode in ("live_pool", "discrete_pool", "live_single", "frozen"):
        aucs = [r[mode]["auc"] for r in rows_b]
        pacc = [r[mode]["pair_acc"] for r in rows_b]
        hts = [r[mode]["held_trans"] for r in rows_b]
        exact = sum(r[mode]["pair_acc"] == 1.0 for r in rows_b)
        print(f"  {mode:14s}: AUROC={np.mean(aucs):.4f} | blind_pair_acc={np.mean(pacc):.3f} ({exact}/{len(rows_b)} exact 24/24) | blind_held_trans={np.mean(hts):.3f}", flush=True)
    for r in rows_b:
        print(f"    seed={r['seed']}: " + " | ".join(f"{m}: auc={r[m]['auc']:.3f} pa={r[m]['pair_acc']:.2f} ht={r[m]['held_trans']:.2f}" for m in ("live_pool", "discrete_pool", "live_single", "frozen")), flush=True)
    print(f"\nDone in {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
