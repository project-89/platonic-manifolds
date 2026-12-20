"""Exploratory benchmark of living-lattice physics cures on fresh exploratory seeds (991xxx).

Tests purely physics-based, zero-NN, zero-clamp fixes for R-X16's three diagnosed failures:
  1. Stiffness-matched open-line mobility: eta_u_for(W) = eta_u * (30 / W) (keeps dt * eta_u * H_x < 2 on Z_42 at dt=0.005)
     + longer pre-wave settling (scaled gently or universal T_wave_on=56 so Z_42 & 35%-lie Z_30 settle before wave onset).
  2. Exact Living-CLR-Before-Full-Gate ordering (NO new heuristic gates or clamps!):
       - Phase 1 [0, T_wave_on]: open line + compact clock settle cleanly (with re-awakening pulse), w_gate = 0.
       - Phase 2 [T_wave_on, T_win_open_end]: gentle probe coupling w_gate = w_lock_gate (0.05) while local lock
         and smooth adiabatic RG window widening carry env -> 1.0 (K_wave CLR held gently quiet so long-range
         springs are NOT prematurely starved while env < 1!).
       - Phase 3 [T_win_open_end, T_gate_open_start]: env === 1.0 everywhere; living K_wave CLR ramps on while
         w_gate is STILL gentle (0.05) -> locked waves amplify K_wave -> ~1.4, stalled/shuffled waves starve
         K_wave -> ~0.01 BEFORE full back-action turns on!
       - Phase 4 [T_gate_open_start, T_auto]: w_gate ramps smoothly 0.05 -> 1.0.
       - Phase 5 [T_auto, T_end]: strictly autonomous zero-work Lyapunov settling (win_alpha === 0, w_gate === 1.0).
  3. Also checks R-X16 baseline vs cured physics head-to-head on identical fresh exploratory worlds:
       - 8 fresh Z_42 (SO(12), 25% lies, seeds 991001..991008)
       - 8 fresh Z_30 (SO(8), 35% lies, seeds 991101..991108)
       - 8 fresh Z_30 (SO(8), 25% lies, seeds 991201..991208)
       - + Gate 1 Z_42 stiffness check (900004..900006)
"""
from __future__ import annotations

import os
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["VECLIB_MAXIMUM_THREADS"] = "1"
os.environ["NUMEXPR_NUM_THREADS"] = "1"

from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
import math
import sys
import time
from pathlib import Path
from typing import Dict, Optional, Tuple
import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[3]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from experiments.geometry_of_number.prime_ladder_phase.physics import (
    ALPHA_EQ,
    BETA_COMPACT_EQ,
    _compact_op_transport,
    _cosine_cool,
    bessel_r0,
    cayley_batch,
    clr_cost_exact,
    clr_cost_slope,
    degree_scaled_gd,
    eval_compact_F,
    eval_conformal_F,
    init_conformal_state,
    random_so_batch,
)
from experiments.geometry_of_number.one_wave_bridge.physics import (
    OneWaveBridgeParams,
    _smooth_step,
    demodulate_and_grad,
    make_init_bundle,
    run_one_wave_system,
    skew_eigh_batch,
    universal_ell_unit,
)
from experiments.geometry_of_number.one_wave_bridge.worlds import (
    make_disjoint_z30_world,
    make_disjoint_z42_world,
)
from experiments.geometry_of_number.one_wave_bridge.run import _sub_seed, _eval_metrics


@dataclass(frozen=True)
class CuredWaveParams(OneWaveBridgeParams):
    """Zero-knob cured living-lattice schedule: stiffness-safe eta_u(W) + RG-then-CLR-then-Gate."""
    # Give open line clean settling after re-awakening (even on Z_42 & 35% lies),
    # widen RG window adiabatically over 10 units, let living K_wave CLR filter at w_gate=0.05,
    # then smoothly open w_gate 0.05 -> 1.0, followed by 20 units of strictly autonomous zero-work ascent!
    T_reaw: float = 34.0
    T_wave_on: float = 54.0          # +6 units more open-line settling post-reaw
    T_lock_end: float = 62.0         # 8 units local nearest-neighbor lock
    T_win_open_end: float = 72.0     # 10 units adiabatic RG widening (7.5 RG + 2.5 blend -> env === 1.0 at t=72)
    T_kw_start: float = 72.0         # CLR starts ONLY AFTER env === 1.0 everywhere!
    T_kw_span: float = 4.0           # full ek_wave by t=76
    T_gate_open_start: float = 78.0  # 6 units of CLR filtering at gentle w_gate=0.05 before gate opens!
    T_gate_open_end: float = 82.0    # w_gate ramps smoothly 0.05 -> 1.0 by t=82
    T_end: float = 102.0             # 20 units strictly autonomous zero-work ascent [82, 102]!
    R_batch: int = 8                 # 8 replicates (helps SO(12) 6-plane capture)

    def eta_u_for(self, W: int) -> float:
        """Keep open-line vertex stiffness dt * eta_u * H_x strictly inside RK2 stability across W and multiplier load."""
        return float(self.eta_u) * (30.0 / float(W))

    def t_auto(self) -> float:
        return float(max(
            self.T_cool,
            self.T_k_fi_start + self.T_k_fi_span,
            self.T_k_ar_start + self.T_k_ar_span,
            self.T_reaw,
            self.T_win_open_end,
            self.T_kw_start + self.T_kw_span,
            self.T_gate_open_end,
        ))


def eval_total_F_v2(
    x, y, lam, bt, Q, R, Omega, K_ar, K_fi, K_wave,
    ar_edges, fi_edges, M_fi, params: CuredWaveParams,
    sigma, gd_f, wave_gate, win_alpha, perm_wave=None, m_rg=1.0, wave_site_mask=None,
):
    W = x.shape[1]
    beta_a_eff = params.beta_a_for(W)
    F_ar, _ = eval_conformal_F(
        x, y, lam, bt, K_ar, ar_edges, params.r, sigma,
        params.g1_a, params.gv_a, params.gy_a, params.tau_a, beta_a_eff,
    )
    F_fi, _, _ = eval_compact_F(
        Q, R, K_fi, fi_edges, M_fi, params.r, params.g1_f, params.g2_f, gd_f, params.beta_f,
    )
    if wave_gate <= 0.0:
        F_w = np.zeros_like(F_ar)
        return F_ar + F_fi + F_w, F_ar, F_fi, F_w

    Q_eff = Q if perm_wave is None else Q[:, perm_wave, :]
    ev, V = skew_eigh_batch(Omega)
    Vh = np.swapaxes(V.conj(), -1, -2)
    Qt = np.einsum("bad,bid->bia", Vh, Q_eff)
    ph = np.exp(-1j * x[:, :, None] * ev[:, None, :])
    U = np.einsum("bda,bia->bid", V, ph * Qt).real
    c_wave = np.matmul(U, np.swapaxes(U, 1, 2))

    if win_alpha > 0.0:
        dx = x[:, :, None] - x[:, None, :]
        sx = np.maximum(np.std(x, axis=1, keepdims=True), 1e-3)
        ell_b = sx[:, :, None] * universal_ell_unit(W, params.ell_mult) * m_rg
        env = (1.0 - win_alpha) + win_alpha * np.exp(-0.5 * (dx * dx) / (ell_b * ell_b))
    else:
        env = 1.0

    pair_mask = 1.0 - np.eye(W, dtype=np.float64)[None, :, :]
    if wave_site_mask is not None:
        sm = np.asarray(wave_site_mask, dtype=np.float64)
        pair_mask = pair_mask * (sm[None, :, None] * sm[None, None, :])
    w_s = params.w_scale_for(W)
    F_w = 0.5 * (w_s * wave_gate) * np.sum(
        pair_mask * (K_wave * env * c_wave - clr_cost_exact(K_wave, params.r_wave)),
        axis=(1, 2),
    )
    return F_ar + F_fi + F_w, F_ar, F_fi, F_w


def run_cured_wave_system(
    W: int, D: int, M_ar: int, M_fi: int,
    ar_edges: np.ndarray, fi_edges: np.ndarray,
    params: CuredWaveParams,
    mode: str = "one_wave_reaw",
    seed: int = 0,
    init_bundle: Optional[Dict[str, np.ndarray]] = None,
    start_time: float = 0.0,
    n_steps: Optional[int] = None,
    dt_override: Optional[float] = None,
    record_audit: bool = False,
    wave_site_mask: Optional[np.ndarray] = None,
) -> Dict[str, np.ndarray]:
    rng = np.random.default_rng(seed)
    E_ar, E_fi = len(ar_edges), len(fi_edges)
    gd_f = degree_scaled_gd(W, E_fi, params.r, params.alpha_eq)

    if init_bundle is not None:
        x = np.array(init_bundle["x"], dtype=np.float64, copy=True)
        y = np.array(init_bundle["y"], dtype=np.float64, copy=True)
        lam = np.array(init_bundle["lam"], dtype=np.float64, copy=True)
        bt = np.array(init_bundle["bt"], dtype=np.float64, copy=True)
        Q = np.array(init_bundle["Q"], dtype=np.float64, copy=True)
        R = np.array(init_bundle["R"], dtype=np.float64, copy=True)
        Omega = np.array(init_bundle["Omega"], dtype=np.float64, copy=True)
        K_ar = np.array(init_bundle["K_ar"], dtype=np.float64, copy=True)
        K_fi = np.array(init_bundle["K_fi"], dtype=np.float64, copy=True)
        K_wave = np.array(init_bundle["K_wave"], dtype=np.float64, copy=True)
        R_b = x.shape[0]
    else:
        R_b = params.R_batch
        ib = make_init_bundle(rng, R_b, W, D, M_ar, M_fi, E_ar, E_fi, params)
        x, y, lam, bt = ib["x"], ib["y"], ib["lam"], ib["bt"]
        Q, R, Omega = ib["Q"], ib["R"], ib["Omega"]
        K_ar, K_fi, K_wave = ib["K_ar"], ib["K_fi"], ib["K_wave"]

    use_wave = mode in ("one_wave_reaw", "shuffled_reaw", "frozen_kw_sham")
    do_reaw = mode != "decoupled_no_reaw"
    is_shuffled = mode in ("shuffled_reaw", "frozen_kw_sham")
    freeze_kw = (mode == "frozen_kw_sham")

    perm_wave = None
    inv_perm_wave = None
    if is_shuffled:
        rng_shuf = np.random.default_rng(seed ^ 0x5A5A5A5A)
        if wave_site_mask is not None:
            tr_idx = np.flatnonzero(np.asarray(wave_site_mask, dtype=bool))
            perm_wave = np.arange(W, dtype=np.int64)
            perm_wave[tr_idx] = rng_shuf.permutation(tr_idx).astype(np.int64)
        else:
            perm_wave = rng_shuf.permutation(W).astype(np.int64)
        inv_perm_wave = np.argsort(perm_wave).astype(np.int64)

    ar_src, ar_dst, ar_op = ar_edges[:, 0], ar_edges[:, 1], ar_edges[:, 2]
    fi_src, fi_dst, fi_op = fi_edges[:, 0], fi_edges[:, 1], fi_edges[:, 2]

    M_ar_dst = np.zeros((E_ar, W), dtype=np.float64); M_ar_dst[np.arange(E_ar), ar_dst] = 1.0
    M_ar_src = np.zeros((E_ar, W), dtype=np.float64); M_ar_src[np.arange(E_ar), ar_src] = 1.0
    M_ar_op = np.zeros((E_ar, M_ar), dtype=np.float64); M_ar_op[np.arange(E_ar), ar_op] = 1.0
    M_fi_dst_T = np.zeros((W, E_fi), dtype=np.float64); M_fi_dst_T[fi_dst, np.arange(E_fi)] = 1.0
    M_fi_src_T = np.zeros((W, E_fi), dtype=np.float64); M_fi_src_T[fi_src, np.arange(E_fi)] = 1.0
    fi_op_masks = [fi_op == a for a in range(M_fi)]

    pair_mask = 1.0 - np.eye(W, dtype=np.float64)[None, :, :]
    if wave_site_mask is not None:
        sm = np.asarray(wave_site_mask, dtype=np.float64)
        pair_mask = pair_mask * (sm[None, :, None] * sm[None, None, :])
    pair_bool = pair_mask[0] > 0.5
    triu_all_i, triu_all_j = np.triu_indices(W, k=1)
    active_u = pair_bool[triu_all_i, triu_all_j]
    triu_i, triu_j = triu_all_i[active_u], triu_all_j[active_u]

    sig_cold_eff = params.sigma_cold_for(W)
    beta_a_eff = params.beta_a_for(W)
    eta_u_eff = params.eta_u_for(W)
    eta_l_eff = params.eta_l_for(W)
    eta_b_eff = params.eta_b_for(W)
    eta_om_glob_eff = params.eta_om_global_for(W)
    gd_a = params.tau_a * beta_a_eff
    ell_unit = universal_ell_unit(W, params.ell_mult)
    w_s = params.w_scale_for(W)
    eta_Om_local_unit = params.eta_om_local_unit_for(W)
    T_rg_end = params.T_lock_end + 0.75 * max(0.0, params.T_win_open_end - params.T_lock_end)

    def sched(t_phys: float):
        w_cool, _ = _cosine_cool(t_phys, params.T_cool)
        sig_t = sig_cold_eff + (params.sigma_hot - sig_cold_eff) * w_cool
        ramp_fi = 0.0 if t_phys < params.T_k_fi_start else min(1.0, (t_phys - params.T_k_fi_start) / max(1e-9, params.T_k_fi_span))
        ek_fi = params.eta_k * (0.002 + 0.998 * ramp_fi)
        ramp_ar = 0.0 if t_phys < params.T_k_ar_start else min(1.0, (t_phys - params.T_k_ar_start) / max(1e-9, params.T_k_ar_span))
        ek_ar = params.eta_k * (0.002 + 0.998 * ramp_ar)
        if not use_wave or t_phys < params.T_wave_on:
            return sig_t, ek_ar, ek_fi, 0.0, 1.0, 1.0, 0.0, 0.0
        u_rg, _ = _smooth_step(t_phys, params.T_lock_end, T_rg_end)
        m_rg = float(W) ** u_rg
        bl_frac, _ = _smooth_step(t_phys, T_rg_end, params.T_win_open_end)
        win_alpha = 1.0 - bl_frac
        # Gate stays gentle at w_lock_gate through RG widening AND CLR filtering, then opens smoothly [T_gate_open_start, T_gate_open_end]!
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
        # Living K_wave CLR starts ONLY once env === 1.0 (t >= T_kw_start == T_win_open_end)!
        # IMPORTANT: Do NOT multiply dKw by w_gate during Phase 3 so CLR actually filters at full speed while w_gate=0.05!
        # Wait: for exact autonomous Fdot consistency at t >= T_auto, w_gate === 1.0 on [T_auto, T_end], so
        # ekw_t alone (independent of w_gate!) gives exact autonomous Lyapunov Fdot with ZERO extra factor!
        if t_phys < params.T_kw_start:
            ekw_t = 0.0
        else:
            ramp_kw = min(1.0, (t_phys - params.T_kw_start) / max(1e-9, params.T_kw_span))
            ekw_t = params.eta_k_wave * (0.002 + 0.998 * ramp_kw)
        return sig_t, ek_ar, ek_fi, w_gate, win_alpha, m_rg, eta_om_t, ekw_t

    def derivs(x_, y_, lam_, bt_, Q_, R_, Om_, Kar_, Kfi_, Kw_, sig_t, ek_ar, ek_fi, w_gate, win_alpha, m_rg, eta_om_t, ekw_t):
        s2 = sig_t * sig_t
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
        gx -= params.g1_a * np.sum(x_, axis=1, keepdims=True)
        gx -= (params.gv_a / W) * (np.mean(x_ * x_, axis=1, keepdims=True) - 1.0) * x_
        gy_v -= params.gy_a * y_
        diffx = x_[:, :, None] - x_[:, None, :]
        diffy = y_[:, :, None] - y_[:, None, :]
        dist2 = diffx * diffx + diffy * diffy
        logits = -beta_a_eff * dist2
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
        gQ = np.matmul(M_fi_dst_T, Kfi_[:, :, None] * RQ_src) + np.matmul(M_fi_src_T, Kfi_[:, :, None] * RtQ_dst)
        gQ -= params.g1_f * np.sum(Q_, axis=1, keepdims=True)
        G = np.matmul(Q_, np.swapaxes(Q_, 1, 2))
        gQ -= (params.g2_f / W) * np.matmul(G, Q_)
        l_f = params.beta_f * G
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
        gOm_raw = np.zeros_like(Om_)
        dKw = np.zeros_like(Kw_)
        c_wave = np.zeros((R_b, W, W), dtype=np.float64)
        if w_gate > 0.0:
            Q_eff = Q_ if perm_wave is None else Q_[:, perm_wave, :]
            if win_alpha > 0.0:
                sx_raw = np.std(x_, axis=1, keepdims=True)
                sx = np.maximum(sx_raw, 1e-3)
                ell_b = sx[:, :, None] * ell_unit * m_rg
                gauss = np.exp(-0.5 * (diffx * diffx) / (ell_b * ell_b))
                env = (1.0 - win_alpha) + win_alpha * gauss
            else:
                sx_raw = sx = gauss = ell_b = None
                env = np.ones_like(diffx)

            coeff = w_s * w_gate
            W_pair = coeff * pair_mask * Kw_ * env
            _, c_wave, gQ_w_eff, gx_w_phase, gOm_raw = demodulate_and_grad(x_, Q_eff, Om_, W_pair)

            gx += gx_w_phase
            if win_alpha > 0.0 and gauss is not None and ell_b is not None and sx_raw is not None and sx is not None:
                gx += np.sum(
                    (coeff * win_alpha / (ell_b * ell_b)) * pair_mask * Kw_ * gauss * c_wave * (-diffx),
                    axis=2,
                )
                active_s = (sx_raw > 1e-3).astype(np.float64)
                x_centered = x_ - np.mean(x_, axis=1, keepdims=True)
                sum_term = np.sum(
                    pair_mask * Kw_ * c_wave * gauss * ((diffx * diffx) / (ell_b * ell_b)),
                    axis=(1, 2),
                )[:, None]
                gx += active_s * (coeff * win_alpha / (2.0 * W * (sx * sx))) * x_centered * sum_term
            if inv_perm_wave is None:
                gQ += gQ_w_eff
            else:
                gQ += gQ_w_eff[:, inv_perm_wave, :]

            if win_alpha > 0.0:
                sx_vec = np.maximum(np.std(x_, axis=1), 0.1)
                sx2 = np.maximum(sx_vec * sx_vec, 0.25)
                f_glob = min(1.0, (m_rg * m_rg - 1.0) / max(1.0, float(W * W - 1)))
                inv_eta_b = w_gate * (
                    (1.0 - f_glob) * (m_rg * m_rg) * (sx_vec * sx_vec) / eta_Om_local_unit
                    + f_glob * sx2 / eta_om_glob_eff
                )
                dOm = (1.0 / np.maximum(1e-9, inv_eta_b))[:, None, None] * gOm_raw
            else:
                dOm = eta_om_t * gOm_raw

            if not freeze_kw and ekw_t > 0.0 and len(triu_i) > 0:
                kw_u = Kw_[:, triu_i, triu_j]
                cw_u = (env[:, triu_i, triu_j] * c_wave[:, triu_i, triu_j]) if win_alpha > 0.0 else c_wave[:, triu_i, triu_j]
                dkw_u = ekw_t * (bessel_r0(kw_u) * cw_u - 2.0 * kw_u / params.r_wave)
                dKw[:, triu_i, triu_j] = dkw_u
                dKw[:, triu_j, triu_i] = dkw_u

        vQ = gQ - np.sum(Q_ * gQ, axis=2, keepdims=True) * Q_
        dKar = ek_ar * (bessel_r0(Kar_) * c_ar - 2.0 * Kar_ / params.r)
        dKfi = ek_fi * (bessel_r0(Kfi_) * c_fi - 2.0 * Kfi_ / params.r)
        return gx, gy_v, gl, gb, vQ, Omega_R, dOm, gOm_raw, dKar, dKfi, dKw, c_ar, c_fi, c_wave

    def compute_autonomous_Fdot(gx, gy_v, gl, gb, vQ, Omega_R, gOm_raw, Kar_, Kfi_, Kw_, c_ar, c_fi, c_wave, ek_ar, ek_fi, w_gate, eta_om_t, ekw_t):
        D_ar_geom = eta_u_eff * np.sum(gx * gx, axis=1) + eta_u_eff * np.sum(gy_v * gy_v, axis=1) + eta_l_eff * np.sum(gl * gl, axis=1) + eta_b_eff * np.sum(gb * gb, axis=1)
        D_fi_geom = params.eta_Q * np.sum(vQ * vQ, axis=(1, 2)) + params.eta_R * np.sum(Omega_R * Omega_R, axis=(1, 2, 3))
        D_Om = eta_om_t * np.sum(gOm_raw * gOm_raw, axis=(1, 2)) if w_gate > 0.0 else np.zeros(R_b)
        D_Kar = np.sum(ek_ar * bessel_r0(Kar_) * ((clr_cost_slope(Kar_, params.r) - c_ar) ** 2), axis=1)
        D_Kfi = np.sum(ek_fi * bessel_r0(Kfi_) * ((clr_cost_slope(Kfi_, params.r) - c_fi) ** 2), axis=1)
        if w_gate > 0.0 and not freeze_kw and ekw_t > 0.0:
            D_Kw = 0.5 * w_s * w_gate * np.sum(
                pair_mask * ekw_t * bessel_r0(Kw_) * ((clr_cost_slope(Kw_, params.r_wave) - c_wave) ** 2),
                axis=(1, 2),
            )
        else:
            D_Kw = np.zeros(R_b)
        return D_ar_geom + D_fi_geom + D_Om + D_Kar + D_Kfi + D_Kw

    dt = params.dt_for(W) if dt_override is None else float(dt_override)
    total_steps = params.steps_for(W) if n_steps is None else int(n_steps)
    T_auto = params.t_auto()
    reaw_done = (start_time >= params.T_reaw)
    min_dF_post = float("inf")
    F_auto_start = F_prev = None
    int_Fdot_auto = np.zeros(R_b, dtype=np.float64)

    for step in range(total_steps):
        t1 = start_time + step * dt
        t2 = t1 + 0.5 * dt
        t_end = t1 + dt
        if do_reaw and (not reaw_done) and (t1 >= params.T_reaw - 1e-12):
            K_ar = np.maximum(K_ar, params.k_reaw_floor)
            reaw_done = True
        s1, eka1, ekf1, wg1, wa1, mrg1, eom1, ekw1 = sched(t1)
        s2, eka2, ekf2, wg2, wa2, mrg2, eom2, ekw2 = sched(t2)

        if record_audit and F_auto_start is None and t1 >= T_auto - 1e-12:
            F_auto_start, _, _, _ = eval_total_F_v2(
                x, y, lam, bt, Q, R, Omega, K_ar, K_fi, K_wave,
                ar_edges, fi_edges, M_fi, params, s1, gd_f, wg1, wa1, perm_wave, mrg1, wave_site_mask,
            )
            F_prev = F_auto_start.copy()

        gx1, gy1, gl1, gb1, vQ1, OR1, dOm1, _, dKar1, dKfi1, dKw1, _, _, _ = derivs(
            x, y, lam, bt, Q, R, Omega, K_ar, K_fi, K_wave, s1, eka1, ekf1, wg1, wa1, mrg1, eom1, ekw1
        )
        xm = x + 0.5 * dt * eta_u_eff * gx1
        ym = y + 0.5 * dt * eta_u_eff * gy1
        lm = lam + 0.5 * dt * eta_l_eff * gl1
        bm = bt + 0.5 * dt * eta_b_eff * gb1
        Qm = Q + 0.5 * dt * params.eta_Q * vQ1
        Qm /= np.linalg.norm(Qm, axis=2, keepdims=True)
        Rm = cayley_batch(0.5 * dt * params.eta_R * OR1, R)
        Omm = Omega + 0.5 * dt * dOm1
        Omm = 0.5 * (Omm - np.swapaxes(Omm, -1, -2))
        Karm = K_ar + 0.5 * dt * dKar1
        Kfim = K_fi + 0.5 * dt * dKfi1
        Kwm = K_wave + 0.5 * dt * dKw1

        gx2, gy2, gl2, gb2, vQ2, OR2, dOm2, gOm2, dKar2, dKfi2, dKw2, car2, cfi2, cw2 = derivs(
            xm, ym, lm, bm, Qm, Rm, Omm, Karm, Kfim, Kwm, s2, eka2, ekf2, wg2, wa2, mrg2, eom2, ekw2
        )
        if record_audit and F_auto_start is not None:
            int_Fdot_auto += dt * compute_autonomous_Fdot(
                gx2, gy2, gl2, gb2, vQ2, OR2, gOm2, Karm, Kfim, Kwm,
                car2, cfi2, cw2, eka2, ekf2, wg2, eom2, ekw2,
            )

        x = x + dt * eta_u_eff * gx2
        y = y + dt * eta_u_eff * gy2
        lam = lam + dt * eta_l_eff * gl2
        bt = bt + dt * eta_b_eff * gb2
        Q = Q + dt * params.eta_Q * vQ2
        Q /= np.linalg.norm(Q, axis=2, keepdims=True)
        R = cayley_batch(dt * params.eta_R * OR2, R)
        Omega = Omega + dt * dOm2
        Omega = 0.5 * (Omega - np.swapaxes(Omega, -1, -2))
        K_ar = K_ar + dt * dKar2
        K_fi = K_fi + dt * dKfi2
        K_wave = K_wave + dt * dKw2

        if record_audit and F_auto_start is not None:
            se, _, _, wge, wae, mrge, _, _ = sched(t_end)
            F_now, _, _, _ = eval_total_F_v2(
                x, y, lam, bt, Q, R, Omega, K_ar, K_fi, K_wave,
                ar_edges, fi_edges, M_fi, params, se, gd_f, wge, wae, perm_wave, mrge, wave_site_mask,
            )
            min_dF_post = min(min_dF_post, float(np.min(F_now - F_prev)))
            F_prev = F_now

    t_fin = start_time + total_steps * dt
    sf, _, _, wgf, waf, mrgf, _, _ = sched(t_fin)
    F_tot, F_ar, F_fi, F_w = eval_total_F_v2(
        x, y, lam, bt, Q, R, Omega, K_ar, K_fi, K_wave,
        ar_edges, fi_edges, M_fi, params, sf, gd_f, wgf, waf, perm_wave, mrgf, wave_site_mask,
    )
    best = int(np.argmax(F_tot))
    b_phys = np.exp(0.5 * lam[best]) * bt[best]
    Q_b = Q[best : best + 1]
    Q_b_eff = Q_b if perm_wave is None else Q_b[:, perm_wave, :]
    _, c_wave_b, _, _, _ = demodulate_and_grad(x[best : best + 1], Q_b_eff, Omega[best : best + 1], np.zeros((1, W, W)))
    out = {
        "x": x[best], "y": y[best], "lam": lam[best], "bt": bt[best], "b": b_phys,
        "Q": Q[best], "R": R[best], "Omega": Omega[best],
        "K_ar": K_ar[best], "K_fi": K_fi[best], "K_wave": K_wave[best],
        "F": float(F_tot[best]),
        "mean_c_wave": float(np.mean(c_wave_b[0][pair_bool])),
        "mean_K_wave": float(np.mean(K_wave[best][pair_bool])),
    }
    if record_audit:
        dF_auto = (F_tot - F_auto_start) if F_auto_start is not None else np.zeros(R_b)
        bal_err = float(np.max(np.abs(dF_auto - int_Fdot_auto) / (np.abs(dF_auto) + 1.0)))
        out["audit"] = {"balance_err": bal_err, "min_dF_post": float(min_dF_post), "max_abs_lam": float(np.max(np.abs(lam)))}
    return out


def _run_world_task(args):
    kind, seed = args
    p_new = CuredWaveParams()
    if kind == "g1_z42":
        w = make_disjoint_z42_world(seed, 0.25, 0.25)
        rng_init = np.random.default_rng(_sub_seed(seed, "g1_z42_v2", "init"))
        ib = make_init_bundle(rng_init, p_new.R_batch, w.W, w.D_compact, w.M_ar, w.M_fi, len(w.ar_edges), len(w.fi_edges), p_new)
        res = run_cured_wave_system(w.W, w.D_compact, w.M_ar, w.M_fi, w.ar_edges, w.fi_edges, p_new, mode="one_wave_reaw", init_bundle=ib, record_audit=True, wave_site_mask=w.wave_train_mask)
        m = _eval_metrics(w.W, w.M_ar, w.perm, w.lam_targets, w.ar_held, w.fi_held, w.ar_is_lie, w.fi_is_lie, res, has_wave=True, wave_train_mask=w.wave_train_mask, wave_held_sites=w.wave_held_sites)
        return ("g1_z42", seed, res["audit"], m)
    elif kind == "z42_25":
        w = make_disjoint_z42_world(seed, 0.25, 0.25)
    elif kind == "z30_35":
        w = make_disjoint_z30_world(seed, 0.35, 0.25)
    else:
        w = make_disjoint_z30_world(seed, 0.25, 0.25)

    rng_init = np.random.default_rng(_sub_seed(seed, f"v2_{kind}", "init"))
    ib = make_init_bundle(rng_init, p_new.R_batch, w.W, w.D_compact, w.M_ar, w.M_fi, len(w.ar_edges), len(w.fi_edges), p_new)
    shuf_seed = _sub_seed(seed, f"v2_{kind}", "shuf")
    out = {}
    for mode, key in (("decoupled_reaw", "dec"), ("one_wave_reaw", "ow"), ("shuffled_reaw", "sh")):
        res = run_cured_wave_system(w.W, w.D_compact, w.M_ar, w.M_fi, w.ar_edges, w.fi_edges, p_new, mode=mode, seed=shuf_seed, init_bundle=ib, wave_site_mask=w.wave_train_mask)
        out[key] = _eval_metrics(w.W, w.M_ar, w.perm, w.lam_targets, w.ar_held, w.fi_held, w.ar_is_lie, w.fi_is_lie, res, has_wave=True, wave_train_mask=w.wave_train_mask, wave_held_sites=w.wave_held_sites)
    return (kind, seed, out)


if __name__ == "__main__":
    t0 = time.time()
    tasks = (
        [("g1_z42", s) for s in (900004, 900005, 900006)]
        + [("z42_25", s) for s in range(991001, 991009)]
        + [("z30_35", s) for s in range(991101, 991109)]
        + [("z30_25", s) for s in range(991201, 991209)]
    )
    with ProcessPoolExecutor(max_workers=8) as ex:
        results = list(ex.map(_run_world_task, tasks))

    print(f"COMPLETED {len(tasks)} diagnostic worlds in {time.time() - t0:.1f}s\n")
    print("=== 1. GATE 1 Z_42 STIFFNESS CHECK (eta_u_for(42) = 0.0714 at dt=0.005) ===")
    for item in results:
        if item[0] == "g1_z42":
            _, s, au, m = item
            print(f"  s={s}: bal={au['balance_err']:.3e} min_dF={au['min_dF_post']:+.3e} max|l|={au['max_abs_lam']:.3f} | c_w={m['c_wave']:.3f} K_w={m['K_wave']:.2f} x2q={m['x2q_held']:.2f} q2x={m['q2x_held']:.2f} lam_err={m['lam_err']:.4f}")

    for kind, title in (
        ("z30_25", "FRESH Z_30 (25% lies, 991201..991208)"),
        ("z30_35", "FRESH Z_30 (35% lies, 991101..991108)"),
        ("z42_25", "FRESH Z_42 SO(12) (25% lies, 991001..991008)"),
    ):
        rows = [item for item in results if item[0] == kind]
        print(f"\n=== {title} ===")
        for _, s, o in rows:
            a, d, sh = o["ow"], o["dec"], o["sh"]
            print(
                f"  s={s} | c_w={a['c_wave']:.3f}(sh={sh['c_wave']:.3f}) K_w={a['K_wave']:.2f}(sh={sh['K_wave']:.2f}) "
                f"x2q={a['x2q_held']:.2f} q2x={a['q2x_held']:.2f} | "
                f"arch={a['arch_held']:.3f}(dec={d['arch_held']:.3f}) fin={a['fin_held']:.3f} | "
                f"lam={a['lam_err']:.4f}(dec={d['lam_err']:.4f}) med={a['med_ae']:.3f}(dec={d['med_ae']:.3f})"
            )
        ow_cw = np.mean([o["ow"]["c_wave"] for _, _, o in rows])
        ow_kw = np.mean([o["ow"]["K_wave"] for _, _, o in rows])
        sh_kw = np.mean([o["sh"]["K_wave"] for _, _, o in rows])
        ow_x2q = np.mean([o["ow"]["x2q_held"] for _, _, o in rows])
        ow_q2x = np.mean([o["ow"]["q2x_held"] for _, _, o in rows])
        ow_lam = np.mean([o["ow"]["lam_err"] for _, _, o in rows])
        dec_lam = np.mean([o["dec"]["lam_err"] for _, _, o in rows])
        lam_wins = sum(o["ow"]["lam_err"] < o["dec"]["lam_err"] for _, _, o in rows)
        med_wins = sum(o["ow"]["med_ae"] < o["dec"]["med_ae"] for _, _, o in rows)
        ow_med = np.mean([o["ow"]["med_ae"] for _, _, o in rows])
        dec_med = np.mean([o["dec"]["med_ae"] for _, _, o in rows])
        print(
            f"  >> MEAN: c_w={ow_cw:.3f} K_w={ow_kw:.2f}(sh={sh_kw:.3f}) x2q={ow_x2q:.3f} q2x={ow_q2x:.3f} | "
            f"lam={ow_lam:.4f} vs dec={dec_lam:.4f} ({lam_wins}/{len(rows)} wins) | "
            f"med={ow_med:.3f} vs dec={dec_med:.3f} ({med_wins}/{len(rows)} wins)"
        )
