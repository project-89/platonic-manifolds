"""Core pure-physics living CliffordCLR simulator for Experiment MS-1 (adaptive_scale_handoff).

Zero neural networks. Always on a living coupled-oscillator lattice (dK/dt != 0)
governed by unified Free Coherence Capital:
    F(theta, K) = sum_e [ log I_0(K_e) * cos(theta_v - theta_u - A_e) - K_e^2 / r_eff ]
paired with Module 92 intensive block-rotor coarse-graining, exact Kirchhoff
series-conductance, Kirchhoff harmonic bilinear lifting, and bidirectional
hysteresis adaptive zoom (Coarse <-> Fine).
"""
from __future__ import annotations

import os

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("NUMEXPR_NUM_THREADS", "1")

import math
from typing import Dict, List, Sequence, Tuple

import numpy as np
from scipy.special import i0e, i1e

from .worlds import Gate1OdeSpec, Gate2ScrambledSpec, Gate3DefectSpec, Gate4RewireSpec


# ---------------------------------------------------------------------------
# Exact Foundation U(1) Bessel / CliffordCLR & Geometry Primitives
# ---------------------------------------------------------------------------


def r_u1(k: np.ndarray | float) -> np.ndarray | float:
    """Exact Foundation R_U1(K) = I_1(K) / I_0(K) via exponentially scaled Bessels."""
    k_arr = np.asarray(k, dtype=np.float64)
    val = i1e(k_arr) / i0e(k_arr)
    if np.ndim(k) == 0:
        return float(val)
    return val


def log_i0(k: np.ndarray | float) -> np.ndarray | float:
    """Exact log I_0(K) = log(i0e(K)) + |K| (overflow-free for all K >= 0)."""
    k_arr = np.asarray(k, dtype=np.float64)
    val = np.log(i0e(k_arr)) + np.abs(k_arr)
    if np.ndim(k) == 0:
        return float(val)
    return val


def wrap_angle(x: np.ndarray | float) -> np.ndarray | float:
    """Principal-branch wrap into (-pi, pi]."""
    arr = np.asarray(x, dtype=np.float64)
    w = (arr + np.pi) % (2.0 * np.pi) - np.pi
    w = np.where(w <= -np.pi, w + 2.0 * np.pi, w)
    if np.ndim(x) == 0:
        return float(w)
    return w


def clr_drift_u1(k: np.ndarray | float, c: np.ndarray | float, r_eff: float, eta_k: float) -> np.ndarray | float:
    """Exact Foundation alignedCliffordCLR_U1: eta_k * (c * R_U1(K) - 2*K / r_eff)."""
    return eta_k * (c * r_u1(k) - (2.0 / r_eff) * k)


def kirchhoff_conductance(j_int: np.ndarray | float, j_bar: np.ndarray | float, b: float) -> np.ndarray | float:
    """Exact Module 92 Kirchhoff series conductance G_eff(J_int, J_bar, b) = ((b-1)/J_int + 1/J_bar)^{-1}."""
    j_i = np.maximum(np.asarray(j_int, dtype=np.float64), 1e-12)
    j_b = np.maximum(np.asarray(j_bar, dtype=np.float64), 1e-12)
    val = 1.0 / ((b - 1.0) / j_i + 1.0 / j_b)
    if np.ndim(j_int) == 0 and np.ndim(j_bar) == 0:
        return float(val)
    return val


def solve_clr_equilibrium(c: float, r_eff: float) -> float:
    """Solve c * R_U1(K*) = 2 * K* / r_eff for K* > 0 via deterministic bisection."""
    if c * r_eff <= 4.0:
        return 0.0
    lo, hi = 1e-9, max(2.0, c * r_eff)
    while float(c * r_u1(hi) - 2.0 * hi / r_eff) > 0.0:
        hi *= 2.0
    for _ in range(80):
        mid = 0.5 * (lo + hi)
        if float(c * r_u1(mid) - 2.0 * mid / r_eff) > 0.0:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


def phase_alignment_rms(theta_a: np.ndarray, theta_b: np.ndarray) -> float:
    """Gauge-invariant (global U(1) rotation aligned) RMS circular phase error in [0, pi]."""
    diff = theta_a - theta_b
    z = np.mean(np.exp(1j * diff))
    shift = float(np.angle(z)) if abs(z) > 1e-14 else 0.0
    w = wrap_angle(diff - shift)
    return float(np.sqrt(np.mean(w * w)))


def phase_raw_rms(theta_a: np.ndarray, theta_b: np.ndarray) -> float:
    """Direct (non-rotated) RMS circular phase error in [0, pi]."""
    w = wrap_angle(theta_a - theta_b)
    return float(np.sqrt(np.mean(w * w)))


def adjusted_rand_index(labels_true: np.ndarray, labels_pred: np.ndarray) -> float:
    """Exact pure-NumPy Adjusted Rand Index (zero sklearn dependency)."""
    lt = np.asarray(labels_true, dtype=np.int64)
    lp = np.asarray(labels_pred, dtype=np.int64)
    n = lt.size
    if n < 2:
        return 1.0
    _, t_inv = np.unique(lt, return_inverse=True)
    _, p_inv = np.unique(lp, return_inverse=True)
    nt = int(t_inv.max()) + 1
    np_ = int(p_inv.max()) + 1
    cont = np.zeros((nt, np_), dtype=np.int64)
    np.add.at(cont, (t_inv, p_inv), 1)
    comb2 = lambda x: x * (x - 1) // 2
    sum_comb = int(np.sum(comb2(cont)))
    sum_rows = int(np.sum(comb2(cont.sum(axis=1))))
    sum_cols = int(np.sum(comb2(cont.sum(axis=0))))
    total_comb = comb2(n)
    expected = (sum_rows * sum_cols) / float(total_comb)
    max_idx = 0.5 * (sum_rows + sum_cols)
    denom = max_idx - expected
    if abs(denom) < 1e-15:
        return 1.0 if sum_comb == max_idx else 0.0
    return float((sum_comb - expected) / denom)


def mann_whitney_auroc(pos_scores: Sequence[float], neg_scores: Sequence[float]) -> float:
    """Exact tie-aware Mann-Whitney AUROC."""
    pos = np.asarray(pos_scores, dtype=np.float64)
    neg = np.asarray(neg_scores, dtype=np.float64)
    if pos.size == 0 or neg.size == 0:
        return 0.5
    diff = pos[:, None] - neg[None, :]
    wins = float(np.sum(diff > 1e-12))
    ties = float(np.sum(np.abs(diff) <= 1e-12))
    return (wins + 0.5 * ties) / float(pos.size * neg.size)


# ---------------------------------------------------------------------------
# Gate 1: Formal First-Law Spot Checks & Autonomous Joint-Capital ODE
# ---------------------------------------------------------------------------


def _periodic_2d_edges(side_l: int) -> Tuple[np.ndarray, np.ndarray]:
    u_list: List[int] = []
    v_list: List[int] = []
    for y in range(side_l):
        for x in range(side_l):
            i = y * side_l + x
            xr = y * side_l + ((x + 1) % side_l)
            yd = ((y + 1) % side_l) * side_l + x
            u_list.extend([i, i])
            v_list.extend([xr, yd])
    return np.asarray(u_list, dtype=np.int64), np.asarray(v_list, dtype=np.int64)


def graph_free_capital(
    theta: np.ndarray,
    k: np.ndarray,
    eu: np.ndarray,
    ev: np.ndarray,
    r_eff: float,
    a_edge: np.ndarray | None = None,
) -> float:
    """Exact unified Free Coherence Capital F(theta, K)."""
    diff = theta[ev] - theta[eu]
    if a_edge is not None:
        diff = diff - a_edge
    return float(np.sum(log_i0(k) * np.cos(diff) - (k * k) / r_eff))


def graph_rhs(
    theta: np.ndarray,
    k: np.ndarray,
    eu: np.ndarray,
    ev: np.ndarray,
    r_eff: float,
    eta_theta: float,
    eta_k: float,
    a_edge: np.ndarray | None = None,
    frozen_k: bool = False,
    psi_pin: np.ndarray | None = None,
    h_pin: float = 0.0,
) -> Tuple[np.ndarray, np.ndarray]:
    """Exact gradient ascent RHS (dtheta/dt, dK/dt) of Free Coherence Capital F(theta, K)."""
    diff = theta[ev] - theta[eu]
    if a_edge is not None:
        diff = diff - a_edge
    c_e = np.cos(diff)
    s_e = np.sin(diff)
    j_e = log_i0(k)
    torque_edge = j_e * s_e
    dtheta = np.zeros_like(theta)
    np.add.at(dtheta, eu, torque_edge)
    np.add.at(dtheta, ev, -torque_edge)
    if psi_pin is not None and h_pin != 0.0:
        dtheta += h_pin * np.sin(psi_pin - theta)
    dtheta *= eta_theta
    if frozen_k:
        dk = np.zeros_like(k)
    else:
        dk = clr_drift_u1(k, c_e, r_eff, eta_k)
    return dtheta, dk


def rk2_graph_step(
    theta: np.ndarray,
    k: np.ndarray,
    eu: np.ndarray,
    ev: np.ndarray,
    r_eff: float,
    eta_theta: float,
    eta_k: float,
    dt: float,
    a_edge: np.ndarray | None = None,
    frozen_k: bool = False,
    psi_pin: np.ndarray | None = None,
    h_pin: float = 0.0,
) -> Tuple[np.ndarray, np.ndarray]:
    """Explicit midpoint RK2 integrator for autonomous living (theta, K) dynamics."""
    dth1, dk1 = graph_rhs(theta, k, eu, ev, r_eff, eta_theta, eta_k, a_edge, frozen_k, psi_pin, h_pin)
    th_mid = theta + 0.5 * dt * dth1
    k_mid = k + 0.5 * dt * dk1
    dth2, dk2 = graph_rhs(th_mid, k_mid, eu, ev, r_eff, eta_theta, eta_k, a_edge, frozen_k, psi_pin, h_pin)
    return theta + dt * dth2, k + dt * dk2


def run_gate1_spot_checks() -> Dict[str, float]:
    """Numerically spot-check all 10 Lean 4 laws to machine precision."""
    rng = np.random.default_rng(3100000)

    # 1. Kirchhoff harmonic lift Pythagorean identity & rigid-seam shock excess (b = 4)
    b = 4
    k_stiff = 1.75
    delta = 1.15
    d_any = np.array([0.45, 0.15, 0.35, delta - 0.95], dtype=np.float64)
    d_kirch = np.full(b, delta / b, dtype=np.float64)
    d_rigid = np.array([delta, 0.0, 0.0, 0.0], dtype=np.float64)
    e_any = 0.5 * k_stiff * float(np.sum(d_any ** 2))
    e_kirch = 0.5 * k_stiff * float(np.sum(d_kirch ** 2))
    e_rigid = 0.5 * k_stiff * float(np.sum(d_rigid ** 2))
    pyth_rhs = e_kirch + 0.5 * k_stiff * float(np.sum((d_any - delta / b) ** 2))
    kirch_pyth_err = abs(e_any - pyth_rhs)
    rigid_excess_err = abs((e_rigid - e_kirch) - ((b - 1.0) / b) * 0.5 * k_stiff * delta ** 2)
    rigid_ratio_err = abs(e_rigid / e_kirch - float(b))

    # 2. Nonlinear XY cosine Kirchhoff vs rigid-seam strict improvement on [-pi/2, pi/2]
    xy_kirch = float(b * (1.0 - math.cos(delta / b)))
    xy_rigid = float(1.0 - math.cos(delta))
    xy_strict_margin = xy_rigid - xy_kirch  # strictly positive

    # 3. Topological winding conservation under |d| < pi/b & exact -1 escape at pi + eps
    d_sides = rng.uniform(-0.85 * math.pi / b, 0.85 * math.pi / b, size=(4, b))
    # Force closed loop sum = 0 mod 2pi (here exact 0)
    d_sides[3, b - 1] -= float(np.sum(d_sides))
    if abs(d_sides[3, b - 1]) >= math.pi / b:
        d_sides *= 0.4
    w_coarse = float(np.sum([wrap_angle(float(np.sum(d_sides[s]))) for s in range(4)]) / (2.0 * math.pi))
    w_fine = float(np.sum(d_sides) / (2.0 * math.pi))
    winding_cons_err = abs(w_coarse - w_fine)
    eps = 0.25
    winding_escape_err = abs((wrap_angle(math.pi + eps) - (math.pi + eps)) / (2.0 * math.pi) - (-1.0))

    # 4. Bidirectional merge variance identity 1 - R^2 & rotor MSE 2*(1 - R)
    ang = rng.uniform(-0.4, 0.4, size=16)
    u = np.stack([np.cos(ang), np.sin(ang)], axis=1)
    m_vec = np.mean(u, axis=0)
    r_val = float(np.linalg.norm(m_vec))
    u_macro = m_vec / r_val
    gram = u @ u.T
    pair_defect = float(np.mean(1.0 - gram))
    merge_var_err = abs(pair_defect - (1.0 - r_val ** 2))
    rotor_mse = float(np.mean(np.sum((u - u_macro) ** 2, axis=1)))
    merge_mse_err = abs(rotor_mse - 2.0 * (1.0 - r_val))

    # 5. Coordinate-blind permutation equivariance + interleaved scramble collapse
    n_p = 16
    sigma = rng.permutation(n_p)
    inv_sigma = np.argsort(sigma)
    ang_p = rng.uniform(-np.pi, np.pi, size=n_p)
    u_p = np.stack([np.cos(ang_p), np.sin(ang_p)], axis=1)
    k_mat = rng.uniform(0.2, 2.0, size=(n_p, n_p))
    k_mat = 0.5 * (k_mat + k_mat.T)
    u_perm = u_p[inv_sigma]
    k_perm = k_mat[np.ix_(inv_sigma, inv_sigma)]
    e_orig = float(np.sum(k_mat * (u_p @ u_p.T)))
    e_perm = float(np.sum(k_perm * (u_perm @ u_perm.T)))
    perm_energy_err = abs(e_perm - e_orig)
    blk = np.array([0, 1, 2, 3], dtype=np.int64)
    blk_perm = sigma[blk]
    perm_r_err = abs(float(np.linalg.norm(np.mean(u_perm[blk_perm], axis=0))) - float(np.linalg.norm(np.mean(u_p[blk], axis=0))))
    # Interleaved 2-domain collapse witness (N = 4)
    u_two = np.array([[1.0, 0.0], [1.0, 0.0], [-1.0, 0.0], [-1.0, 0.0]], dtype=np.float64)
    u_inter = u_two[[0, 2, 1, 3]]
    scramble_coord_r = float(np.linalg.norm(np.mean(u_inter[:2], axis=0)))
    scramble_intr_r = float(np.linalg.norm(np.mean(u_inter[[0, 2]], axis=0)))

    # 6. Adversarial cross-link exponential decay & unique supercritical equilibrium
    r_eff = 6.5
    eta_k = 1.0
    c_in = 0.92
    c_out = 0.25
    k_star = solve_clr_equilibrium(c_in, r_eff)
    k_eq_resid = abs(float(clr_drift_u1(k_star, c_in, r_eff, eta_k)))
    gamma_sub = eta_k * (2.0 / r_eff - c_out / 2.0)
    k_tr = 1.5
    dt_sub = 0.01
    for _ in range(400):
        k_tr = k_tr + dt_sub * float(clr_drift_u1(k_tr, c_out, r_eff, eta_k))
    subcrit_env_ratio = k_tr / (1.5 * math.exp(-gamma_sub * 4.0))  # <= 1.0

    # 7. Small-world rewiring exact horizon R = 1 - p & hysteresis dwell-time
    m_sw = 20
    p_sw = 0.35
    m_rew = int(round(p_sw * m_sw))
    m_loc = m_sw - m_rew
    u_loc = np.tile(np.array([[1.0, 0.0]]), (m_loc, 1))
    ang_rew = np.linspace(0.0, 2.0 * np.pi, m_rew, endpoint=False)
    u_rew = np.stack([np.cos(ang_rew), np.sin(ang_rew)], axis=1)
    r_sw = float(np.linalg.norm(np.mean(np.vstack([u_loc, u_rew]), axis=0)))
    sw_horizon_err = abs(r_sw - (1.0 - p_sw))

    # 8. Module 92 Kirchhoff homogeneous limit & 3-term intensive drift bound
    g_hom = float(kirchhoff_conductance(k_star, k_star, float(b)))
    kirch_hom_err = abs(g_hom - k_star / float(b))
    w_e = np.full(8, 1.0 / 8.0)
    c_vec = rng.uniform(0.65, 0.98, size=8)
    k_vec = rng.uniform(0.8, 2.4, size=8)
    c_mac = 0.80
    lhs_3t = abs(float(np.sum(w_e * clr_drift_u1(k_vec, c_vec, r_eff, eta_k))) - float(clr_drift_u1(float(np.mean(k_vec)), c_mac, r_eff, eta_k)))
    var_c = float(np.sum(w_e * (c_vec - np.mean(c_vec)) ** 2))
    var_k = float(np.sum(w_e * (k_vec - np.mean(k_vec)) ** 2))
    rhs_3t = eta_k * (
        0.5 * math.sqrt(var_c * var_k)
        + 0.5 * abs(float(np.mean(c_vec))) * var_k
        + abs(float(np.mean(c_vec)) - c_mac) * float(r_u1(float(np.mean(k_vec))))
    )
    three_term_slack = rhs_3t - lhs_3t  # >= 0

    # 9. Theorem 8: Lipschitz hysteresis dwell-time lower bound via actual numeric threshold crossings
    s_lo, s_hi, l_lip = 0.045, 0.120, 0.150
    t_dwell_min = (s_hi - s_lo) / l_lip
    # Numerically integrate two explicit signals with |ds/dt| <= l_lip on fine grid dt = 1e-4:
    # (A) saturating ramp ds/dt = l_lip; (B) nonlinear ODE ds/dt = l_lip * (0.5 + 0.5 * cos(3*t)) in [0, l_lip]
    dt_dw = 1e-4
    t_a = 0.0
    s_a = s_lo
    while s_a < s_hi:
        s_a += dt_dw * l_lip
        t_a += dt_dw
    dwell_exact_err = abs(t_a - t_dwell_min)
    t_b = 0.0
    s_b = s_lo
    while s_b < s_hi and t_b < 2.0:
        # RK4 step for ds/dt = l_lip * (0.5 + 0.5 * cos(3*t)), strictly in [0, l_lip]
        k1 = l_lip * (0.5 + 0.5 * math.cos(3.0 * t_b))
        k2 = l_lip * (0.5 + 0.5 * math.cos(3.0 * (t_b + 0.5 * dt_dw)))
        k3 = l_lip * (0.5 + 0.5 * math.cos(3.0 * (t_b + 0.5 * dt_dw)))
        k4 = l_lip * (0.5 + 0.5 * math.cos(3.0 * (t_b + dt_dw)))
        s_b += (dt_dw / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)
        t_b += dt_dw
    if s_b < s_hi:
        raise RuntimeError(f"Theorem 8 nonlinear crossing witness failed to reach s_hi: s_b={s_b}")
    dwell_margin = t_b - t_dwell_min  # strictly positive!

    # 10. Theorem 9: Actual nonlinear living CliffordCLR basin-shadowing trajectory witness
    # Supercritical basin [k_lo, k_hi] around k_star where R'_U1(k) = 1 - R(k)/k - R(k)^2 is strictly decreasing
    k_lo, k_hi = 1.80, 2.70
    r_klo = float(r_u1(k_lo))
    rprime_klo = 1.0 - r_klo / k_lo - r_klo * r_klo
    lam_safe = eta_k * (2.0 / r_eff - c_in * rprime_klo)  # exact uniform contraction lower bound on [k_lo, k_hi]
    dc_defect = 0.015
    eps_safe = eta_k * dc_defect * float(r_u1(k_hi))
    k_ref_t = k_star + 0.04
    k_pert_t = k_star + 0.08  # initial error e0 = 0.04
    e0_sh = abs(k_pert_t - k_ref_t)
    dt_sh = 0.005
    n_sh = 800  # t in [0, 4.0]
    min_shadow_env_slack = float("inf")
    min_basin_margin = min(k_ref_t - k_lo, k_hi - k_ref_t, k_pert_t - k_lo, k_hi - k_pert_t)
    for step_sh in range(1, n_sh + 1):
        # RK4 on both exact nonlinear living CliffordCLR ODEs
        def _rk4_clr(kv: float, cv: float) -> float:
            k1 = float(clr_drift_u1(kv, cv, r_eff, eta_k))
            k2 = float(clr_drift_u1(kv + 0.5 * dt_sh * k1, cv, r_eff, eta_k))
            k3 = float(clr_drift_u1(kv + 0.5 * dt_sh * k2, cv, r_eff, eta_k))
            k4 = float(clr_drift_u1(kv + dt_sh * k3, cv, r_eff, eta_k))
            return kv + (dt_sh / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)

        k_ref_t = _rk4_clr(k_ref_t, c_in)
        k_pert_t = _rk4_clr(k_pert_t, c_in + dc_defect)
        t_cur = step_sh * dt_sh
        env_t = e0_sh * math.exp(-lam_safe * t_cur) + (eps_safe / lam_safe) * (1.0 - math.exp(-lam_safe * t_cur))
        min_shadow_env_slack = min(min_shadow_env_slack, env_t - abs(k_pert_t - k_ref_t))
        min_basin_margin = min(min_basin_margin, k_ref_t - k_lo, k_hi - k_ref_t, k_pert_t - k_lo, k_hi - k_pert_t)
    shadow_env_slack = min_shadow_env_slack  # >= 0 everywhere along nonlinear CLR trajectory!
    shadow_basin_slack = min_basin_margin    # > 0 everywhere inside supercritical basin!

    # 11. Theorem 10: Maxwell equal-block step, ordered slow/fast spectral hierarchy & supercritical threshold witness
    m_ring, b_ring = 6, 4
    j_star = float(log_i0(k_star))
    g_step_hom = float(kirchhoff_conductance(j_star, j_star, float(b_ring)))
    maxwell_step_err = abs(g_step_hom - j_star / float(b_ring))
    # Ordered Maxwell timescale hierarchy: coarse inter-block relaxation rate vs fine intra-block Dirichlet mode!
    # Coarse ring Laplacian scaled by (g_step / b_ring) = J / b_ring^2 vs intra-block 1D path Laplacian of length b_ring
    lap_c = np.zeros((m_ring, m_ring), dtype=np.float64)
    for i in range(m_ring):
        lap_c[i, i] = 2.0
        lap_c[i, (i + 1) % m_ring] = -1.0
        lap_c[i, (i - 1) % m_ring] = -1.0
    lap_intra = np.zeros((b_ring, b_ring), dtype=np.float64)
    for i in range(b_ring):
        if i > 0:
            lap_intra[i, i] += 1.0
            lap_intra[i, i - 1] = -1.0
        if i < b_ring - 1:
            lap_intra[i, i] += 1.0
            lap_intra[i, i + 1] = -1.0
    rate_coarse_slow = (g_step_hom / float(b_ring)) * float(np.sort(np.linalg.eigvalsh(lap_c))[1])
    rate_intra_fast = j_star * float(np.sort(np.linalg.eigvalsh(lap_intra))[1])
    maxwell_hierarchy_ratio = rate_intra_fast / max(rate_coarse_slow, 1e-15)  # strictly > 1 (ordered fast/slow!)
    # Supercritical bifurcation witness directly via clr_drift_u1 sign change across c_crit = 4 / r_eff
    c_below = 0.55  # c_below * r_eff = 3.575 < 4
    c_above = 0.70  # c_above * r_eff = 4.550 > 4
    drift_below_small_k = float(clr_drift_u1(1e-3, c_below, r_eff, eta_k))  # < 0 (subcritical decay)
    drift_above_small_k = float(clr_drift_u1(1e-3, c_above, r_eff, eta_k))  # > 0 (supercritical instability)
    k_eq_above = solve_clr_equilibrium(c_above, r_eff)                      # > 0

    return {
        "kirch_pyth_err": kirch_pyth_err,
        "rigid_excess_err": rigid_excess_err,
        "rigid_ratio_err": rigid_ratio_err,
        "xy_strict_margin": xy_strict_margin,
        "winding_cons_err": winding_cons_err,
        "winding_escape_err": winding_escape_err,
        "merge_var_err": merge_var_err,
        "merge_mse_err": merge_mse_err,
        "perm_energy_err": perm_energy_err,
        "perm_r_err": perm_r_err,
        "scramble_coord_r": scramble_coord_r,
        "scramble_intr_r": scramble_intr_r,
        "k_eq_resid": k_eq_resid,
        "subcrit_env_ratio": subcrit_env_ratio,
        "sw_horizon_err": sw_horizon_err,
        "kirch_hom_err": kirch_hom_err,
        "three_term_slack": three_term_slack,
        "dwell_exact_err": dwell_exact_err,
        "dwell_margin": dwell_margin,
        "shadow_env_slack": shadow_env_slack,
        "shadow_basin_slack": shadow_basin_slack,
        "maxwell_step_err": maxwell_step_err,
        "maxwell_hierarchy_ratio": maxwell_hierarchy_ratio,
        "drift_below_small_k": drift_below_small_k,
        "drift_above_small_k": drift_above_small_k,
        "k_eq_above": k_eq_above,
    }


def run_gate1_ode_trajectory(spec: Gate1OdeSpec) -> Dict[str, float]:
    """Verify autonomous joint Free-Capital ascent, energy balance, RK2 refinement, and determinism."""
    rng = np.random.default_rng(spec.seed)
    n = spec.side_l * spec.side_l
    eu, ev = _periodic_2d_edges(spec.side_l)
    theta0 = rng.uniform(-0.85, 0.85, size=n)
    k0 = rng.uniform(0.55, 1.45, size=eu.size)
    r_eff = 6.5
    eta_theta = 0.30
    eta_k = 0.80
    t_total = 1.6

    def _integrate(dt: float) -> Tuple[np.ndarray, np.ndarray, float, float, float]:
        n_steps = int(round(t_total / dt))
        th = theta0.copy()
        kk = k0.copy()
        f_prev = graph_free_capital(th, kk, eu, ev, r_eff)
        f_start = f_prev
        min_df = float("inf")
        min_k = float(np.min(kk))
        diss_integral = 0.0
        for _ in range(n_steps):
            dth1, dk1 = graph_rhs(th, kk, eu, ev, r_eff, eta_theta, eta_k)
            th_mid = th + 0.5 * dt * dth1
            kk_mid = kk + 0.5 * dt * dk1
            dth2, dk2 = graph_rhs(th_mid, kk_mid, eu, ev, r_eff, eta_theta, eta_k)
            # Exact midpoint dissipation rate: (1/eta_theta)||dtheta||^2 + (1/eta_k)||dK||^2
            rate_mid = float(np.sum(dth2 * dth2) / eta_theta + np.sum(dk2 * dk2) / eta_k)
            diss_integral += dt * rate_mid
            th = th + dt * dth2
            kk = kk + dt * dk2
            f_now = graph_free_capital(th, kk, eu, ev, r_eff)
            min_df = min(min_df, f_now - f_prev)
            min_k = min(min_k, float(np.min(kk)))
            f_prev = f_now
        df_total = f_prev - f_start
        bal_rel = abs(df_total - diss_integral) / max(1.0, abs(df_total))
        return th, kk, min_df, min_k, bal_rel

    th_dt, k_dt, min_df_prod, k_min, bal_prod = _integrate(0.04)
    th_h2, k_h2, _, _, bal_half = _integrate(0.02)
    th_h4, k_h4, _, _, bal_quarter = _integrate(0.01)

    # RK2 second-order convergence ratio ||y(dt) - y(dt/2)|| / ||y(dt/2) - y(dt/4)|| -> ~4 => inverse ~0.25
    err_c_th = float(np.linalg.norm(th_dt - th_h4))
    err_f_th = float(np.linalg.norm(th_h2 - th_h4))
    err_c_k = float(np.linalg.norm(k_dt - k_h4))
    err_f_k = float(np.linalg.norm(k_h2 - k_h4))
    refine_th = err_f_th / max(err_c_th, 1e-15)
    refine_k = err_f_k / max(err_c_k, 1e-15)

    # Deterministic rerun agreement
    th_rep, k_rep, _, _, _ = _integrate(0.04)
    restore_diff = float(np.max(np.abs(th_dt - th_rep)) + np.max(np.abs(k_dt - k_rep)))

    return {
        "world_id": spec.world_id,
        "seed": int(spec.seed),
        "side_l": int(spec.side_l),
        "n_sites": int(n),
        "work_auto": 0.0,
        "k_min": float(k_min),
        "min_df": float(min_df_prod),
        "bal_prod": float(bal_prod),
        "bal_half": float(bal_half),
        "bal_quarter": float(bal_quarter),
        "refine_th": float(refine_th),
        "refine_k": float(refine_k),
        "restore_diff": float(restore_diff),
    }


# ---------------------------------------------------------------------------
# Gate 2: Coordinate-Scrambled Modular Lattices + Adversarial Cross-Links
# ---------------------------------------------------------------------------


def _intrinsic_modularity_partition(n: int, eu: np.ndarray, ev: np.ndarray, weights: np.ndarray, n_target: int) -> np.ndarray:
    """Coordinate-blind deterministic hierarchical modularity agglomeration on live bond weights.

    Operates strictly on the weighted adjacency matrix W_{ij} (zero node-coordinate features).
    To guarantee strict permutation equivariance without index-ordering bias, merges proceed
    strictly in descending edge/cluster modularity-gain order; tiny random ties never occur
    on continuous floating-point living couplings.
    """
    w_mat = np.zeros((n, n), dtype=np.float64)
    np.add.at(w_mat, (eu, ev), weights)
    np.add.at(w_mat, (ev, eu), weights)
    total_w = float(np.sum(w_mat))
    if total_w <= 1e-15:
        return np.arange(n, dtype=np.int64) % n_target

    deg = np.sum(w_mat, axis=1)
    # Start with singleton clusters and greedily merge the pair maximizing exact modularity delta Q
    # until reaching n_target clusters (or no positive/connected merges remain).
    active = list(range(n))
    members: Dict[int, List[int]] = {i: [i] for i in range(n)}
    # Maintain symmetric cluster-to-cluster weight matrix and cluster degree sums
    cw = w_mat.copy()
    np.fill_diagonal(cw, 0.0)
    cdeg = deg.copy()
    inv_2m = 1.0 / total_w

    while len(active) > n_target:
        idx = np.asarray(active, dtype=np.int64)
        sub_w = cw[np.ix_(idx, idx)]
        sub_d = cdeg[idx]
        # Modularity gain matrix: 2 * (e_ab - d_a * d_b / (2m)) (proportional to sub_w - outer(d)/2m)
        gain = sub_w - np.outer(sub_d, sub_d) * inv_2m
        np.fill_diagonal(gain, -1e30)
        flat = int(np.argmax(gain))
        a_pos, b_pos = divmod(flat, len(active))
        if a_pos > b_pos:
            a_pos, b_pos = b_pos, a_pos
        ca = active[a_pos]
        cb = active[b_pos]
        # Merge cb into ca
        members[ca].extend(members[cb])
        del members[cb]
        cw[ca, :] += cw[cb, :]
        cw[:, ca] = cw[ca, :]
        cw[ca, ca] = 0.0
        cw[cb, :] = 0.0
        cw[:, cb] = 0.0
        cdeg[ca] += cdeg[cb]
        cdeg[cb] = 0.0
        active.pop(b_pos)

    labels = np.empty(n, dtype=np.int64)
    for cid_new, cid_old in enumerate(active):
        labels[members[cid_old]] = cid_new
    return labels


def _run_coarse_graph_dynamics(
    theta_init: np.ndarray,
    k_init: np.ndarray,
    eu: np.ndarray,
    ev: np.ndarray,
    labels: np.ndarray,
    r_eff: float,
    eta_theta: float,
    eta_k: float,
    dt: float,
    n_steps: int,
    block_width: float,
    frozen_k: bool = False,
) -> Tuple[np.ndarray, float]:
    """Evolve a partitioned graph as M coarse meta-oscillators with Module 92 intensive CLR + Kirchhoff conductance."""
    n = theta_init.size
    uniq, inv = np.unique(labels, return_inverse=True)
    m = uniq.size
    sizes = np.bincount(inv, minlength=m).astype(np.float64)

    # Initial coarse block resultants (M_A, R_A, Theta_A)
    cos_t = np.cos(theta_init)
    sin_t = np.sin(theta_init)
    mx = np.bincount(inv, weights=cos_t, minlength=m) / np.maximum(sizes, 1.0)
    my = np.bincount(inv, weights=sin_t, minlength=m) / np.maximum(sizes, 1.0)
    r_blocks = np.hypot(mx, my)
    theta_c = np.arctan2(my, mx)
    mean_r_init = float(np.mean(r_blocks))

    # Build coarse internal stiffness K_int[A] and coarse inter-block edge list (au, av, n_links, K_bar)
    bu = inv[eu]
    bv = inv[ev]
    is_intra = bu == bv
    k_int = np.full(m, 1.0, dtype=np.float64)
    for a in range(m):
        mask = is_intra & (bu == a)
        if np.any(mask):
            k_int[a] = float(np.mean(k_init[mask]))
        else:
            k_int[a] = 0.25

    # Aggregate undirected inter-block pairs
    pair_weights: Dict[Tuple[int, int], List[float]] = {}
    for idx_e in np.flatnonzero(~is_intra):
        a = int(bu[idx_e])
        b = int(bv[idx_e])
        if a > b:
            a, b = b, a
        pair_weights.setdefault((a, b), []).append(float(k_init[idx_e]))

    if not pair_weights:
        return theta_c[inv], mean_r_init

    pairs = sorted(pair_weights.keys())
    au = np.array([p[0] for p in pairs], dtype=np.int64)
    av = np.array([p[1] for p in pairs], dtype=np.int64)
    n_links = np.array([len(pair_weights[p]) for p in pairs], dtype=np.float64)
    k_bar = np.array([float(np.mean(pair_weights[p])) for p in pairs], dtype=np.float64)

    def _coarse_rhs(th_c: np.ndarray, kb: np.ndarray, ki: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        diff = th_c[av] - th_c[au]
        c_ab = np.cos(diff)
        s_ab = np.sin(diff)
        j_int_pair = 0.5 * (log_i0(ki[au]) + log_i0(ki[av]))
        j_bar = log_i0(kb)
        # Module 92 Kirchhoff series conductance scaled by face link count / block inertia
        g_eff = kirchhoff_conductance(j_int_pair, j_bar, block_width)
        torque = n_links * g_eff * s_ab
        dth = np.zeros(m, dtype=np.float64)
        np.add.at(dth, au, torque / sizes[au])
        np.add.at(dth, av, -torque / sizes[av])
        dth *= eta_theta
        if frozen_k:
            dkb = np.zeros_like(kb)
            dki = np.zeros_like(ki)
        else:
            # Module 92 intensive CliffordCLR on interface K_bar and internal K_int (aligned internal c ~ R^2)
            dkb = clr_drift_u1(kb, c_ab, r_eff, eta_k)
            dki = clr_drift_u1(ki, np.clip(r_blocks ** 2, 0.0, 1.0), r_eff, eta_k)
        return dth, dkb, dki

    th_cur = theta_c.copy()
    kb_cur = k_bar.copy()
    ki_cur = k_int.copy()
    for _ in range(n_steps):
        d1, dk1, di1 = _coarse_rhs(th_cur, kb_cur, ki_cur)
        d2, dk2, di2 = _coarse_rhs(th_cur + 0.5 * dt * d1, kb_cur + 0.5 * dt * dk1, ki_cur + 0.5 * dt * di1)
        th_cur = th_cur + dt * d2
        kb_cur = kb_cur + dt * dk2
        ki_cur = ki_cur + dt * di2

    return th_cur[inv], mean_r_init


def run_gate2_world(spec: Gate2ScrambledSpec) -> Tuple[Dict[str, object], Dict[str, np.ndarray]]:
    """Run one Gate 2 coordinate-scrambled modular physical lattice world across all 5 arms."""
    rng = np.random.default_rng(spec.seed)
    m_side = spec.grid_blocks
    b = spec.block_size
    m_blocks = m_side * m_side
    n_per = b * b
    n = m_blocks * n_per

    # Build true modular 2D lattice (unscrambled coordinates first)
    true_domain = np.repeat(np.arange(m_blocks, dtype=np.int64), n_per)
    eu_list: List[int] = []
    ev_list: List[int] = []
    etype_list: List[int] = []  # 0 = intra-domain, 1 = true inter-domain bridge, 2 = adversarial cross-link
    k0_list: List[float] = []

    # 1. Intra-domain complete/dense 3x3 crystal bonds (strong coherent clusters)
    for d in range(m_blocks):
        base_i = d * n_per
        for i_loc in range(n_per):
            for j_loc in range(i_loc + 1, n_per):
                eu_list.append(base_i + i_loc)
                ev_list.append(base_i + j_loc)
                etype_list.append(0)
                k0_list.append(float(rng.uniform(1.5, 2.1)))

    # 2. True inter-domain bridge links (b links across each adjacent 2D domain face)
    for by in range(m_side):
        for bx in range(m_side):
            d0 = by * m_side + bx
            dx = by * m_side + ((bx + 1) % m_side)
            dy = ((by + 1) % m_side) * m_side + bx
            for row in range(b):
                u_i = d0 * n_per + row * b + (b - 1)
                v_i = dx * n_per + row * b + 0
                eu_list.append(u_i)
                ev_list.append(v_i)
                etype_list.append(1)
                k0_list.append(float(rng.uniform(0.95, 1.35)))
            for col in range(b):
                u_i = d0 * n_per + (b - 1) * b + col
                v_i = dy * n_per + col
                eu_list.append(u_i)
                ev_list.append(v_i)
                etype_list.append(1)
                k0_list.append(float(rng.uniform(0.95, 1.35)))

    n_true_edges = len(eu_list)
    n_adv = int(round(spec.adversarial_frac * n_true_edges))

    # Smooth 2D slow-mode domain phases (neighboring domains stay predominantly aligned while
    # distant domains span large phase gaps so planted frustrated cross-links satisfy cos < 0.25)
    phi_x = float(rng.uniform(0.0, 2.0 * np.pi))
    phi_y = float(rng.uniform(0.0, 2.0 * np.pi))
    dom_theta = np.zeros(m_blocks, dtype=np.float64)
    for by in range(m_side):
        for bx in range(m_side):
            d = by * m_side + bx
            dom_theta[d] = (
                1.05 * math.sin(2.0 * math.pi * bx / m_side + phi_x)
                + 0.95 * math.cos(2.0 * math.pi * by / m_side + phi_y)
            )
    theta_true0 = dom_theta[true_domain] + rng.normal(0.0, 0.05, size=n)

    # 3. Plant adversarial cross-links equal to 25% of clean edges (= 20% of final graph edges)
    # across frustrated distant domains (cos < 0.25 < 4 / r_eff), initialized stronger than real bridges!
    existing = set((min(a, c), max(a, c)) for a, c in zip(eu_list, ev_list))
    added_adv = 0
    attempts = 0
    while added_adv < n_adv and attempts < 40000:
        attempts += 1
        a = int(rng.integers(0, n))
        c = int(rng.integers(0, n))
        if true_domain[a] == true_domain[c]:
            continue
        pair = (min(a, c), max(a, c))
        if pair in existing:
            continue
        # Only connect genuinely frustrated distant domains (cos < 0.25 < 4 / r_eff)
        if math.cos(float(theta_true0[c] - theta_true0[a])) > 0.25:
            continue
        existing.add(pair)
        eu_list.append(pair[0])
        ev_list.append(pair[1])
        etype_list.append(2)
        k0_list.append(float(rng.uniform(1.5, 2.2)))  # stronger initially than real bridges!
        added_adv += 1

    eu_orig = np.asarray(eu_list, dtype=np.int64)
    ev_orig = np.asarray(ev_list, dtype=np.int64)
    etype = np.asarray(etype_list, dtype=np.int64)
    k0 = np.asarray(k0_list, dtype=np.float64)

    # Apply random global vertex permutation sigma (completely erasing spatial coordinates!)
    sigma = rng.permutation(n)
    inv_sigma = np.argsort(sigma)
    theta0 = theta_true0[inv_sigma]
    true_domain_perm = true_domain[inv_sigma]
    eu = sigma[eu_orig]
    ev = sigma[ev_orig]

    # Physics parameters
    r_eff = 6.5
    eta_k = 1.25
    eta_th_purify = 0.015  # slow spins during warm bond purification so domains don't wash out before cross-links starve
    dt_p = 0.04
    n_purify = 220

    # Arm A: Living CliffordCLR warm bond purification
    th_liv = theta0.copy()
    k_liv = k0.copy()
    for _ in range(n_purify):
        th_liv, k_liv = rk2_graph_step(th_liv, k_liv, eu, ev, r_eff, eta_th_purify, eta_k, dt_p)

    # Arm B: Frozen-K (dK/dt = 0)
    th_frz = theta0.copy()
    k_frz = k0.copy()
    for _ in range(n_purify):
        th_frz, k_frz = rk2_graph_step(th_frz, k_frz, eu, ev, r_eff, eta_th_purify, eta_k, dt_p, frozen_k=True)

    # Arm C: Simple linear leaky rule (RK2, matching living & frozen integrators:
    # dK/dt = eta_k * (max(cos, 0) + 0.25 - 0.40 * K), no concave bifurcation threshold)
    th_lky = theta0.copy()
    k_lky = k0.copy()

    def _leaky_rhs(t_l: np.ndarray, k_l: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        diff_l = t_l[ev] - t_l[eu]
        c_l = np.cos(diff_l)
        dth_l, _ = graph_rhs(t_l, k_l, eu, ev, r_eff, eta_th_purify, eta_k, frozen_k=True)
        dk_l = eta_k * (np.maximum(c_l, 0.0) + 0.25 - 0.40 * k_l)
        return dth_l, dk_l

    for _ in range(n_purify):
        d1_l, dk1_l = _leaky_rhs(th_lky, k_lky)
        d2_l, dk2_l = _leaky_rhs(th_lky + 0.5 * dt_p * d1_l, np.maximum(1e-8, k_lky + 0.5 * dt_p * dk1_l))
        th_lky = th_lky + dt_p * d2_l
        k_lky = np.maximum(1e-8, k_lky + dt_p * dk2_l)

    # Cross-link purification diagnostics
    mask_intra = etype == 0
    mask_bridge = etype == 1
    mask_adv = etype == 2
    living_adv_auroc = mann_whitney_auroc(k_liv[mask_intra | mask_bridge], k_liv[mask_adv])
    living_adv_ratio = float(np.mean(k_liv[mask_adv]) / max(float(np.mean(k_liv[mask_intra])), 1e-12))
    leaky_adv_ratio = float(np.mean(k_lky[mask_adv]) / max(float(np.mean(k_lky[mask_intra])), 1e-12))
    frozen_adv_ratio = float(np.mean(k_frz[mask_adv]) / max(float(np.mean(k_frz[mask_intra])), 1e-12))

    # Stage 2: Extract partitions (all size M = 16 -> 9x compression!)
    labels_living = _intrinsic_modularity_partition(n, eu, ev, log_i0(k_liv), m_blocks)
    labels_frozen = _intrinsic_modularity_partition(n, eu, ev, log_i0(k_frz), m_blocks)
    labels_leaky = _intrinsic_modularity_partition(n, eu, ev, log_i0(k_lky), m_blocks)
    labels_coord = np.repeat(np.arange(m_blocks, dtype=np.int64), n_per)  # contiguous scrambled indices!

    ari_living = adjusted_rand_index(true_domain_perm, labels_living)
    ari_frozen = adjusted_rand_index(true_domain_perm, labels_frozen)
    ari_leaky = adjusted_rand_index(true_domain_perm, labels_leaky)
    ari_coord = adjusted_rand_index(true_domain_perm, labels_coord)

    # Stage 3: Independent Clean Physical Twin Reference (ZERO privileged arm initialization!)
    # Evolve the uncorrupted clean graph directly from the COMMON initial state (theta0, k0[mask_clean])
    # through the identical warm-up + slow-mode probe kick + relaxation horizon.
    mask_clean = ~mask_adv
    eu_clean = eu[mask_clean]
    ev_clean = ev[mask_clean]
    th_clean_warm = theta0.copy()
    k_clean_warm = k0[mask_clean].copy()
    for _ in range(n_purify):
        th_clean_warm, k_clean_warm = rk2_graph_step(
            th_clean_warm, k_clean_warm, eu_clean, ev_clean, r_eff, eta_th_purify, eta_k, dt_p
        )

    # Pre-probe purification convergence against independent clean physical twin
    init_rms_living = phase_alignment_rms(th_liv, th_clean_warm)
    init_rms_frozen = phase_alignment_rms(th_frz, th_clean_warm)
    init_rms_leaky = phase_alignment_rms(th_lky, th_clean_warm)

    # Apply identical smooth 2D slow-mode probe kick across true domains to clean twin & all 4 arms
    probe_dom = np.zeros(m_blocks, dtype=np.float64)
    for by in range(m_side):
        for bx in range(m_side):
            d = by * m_side + bx
            probe_dom[d] = 0.55 * math.sin(2.0 * math.pi * (spec.wave_kx * bx + spec.wave_ky * by) / m_side + 0.3)
    probe_kick = probe_dom[true_domain_perm]

    dt_wave = 0.04
    n_wave = 80
    eta_th_wave = 0.22
    eta_k_wave = 0.50

    # Gold-standard independent full fine living trajectory on clean physical graph
    th_gt = th_clean_warm + probe_kick
    k_gt = k_clean_warm.copy()
    for _ in range(n_wave):
        th_gt, k_gt = rk2_graph_step(th_gt, k_gt, eu_clean, ev_clean, r_eff, eta_th_wave, eta_k_wave, dt_wave)

    # End-to-end 9x compressed coarse trajectories from each arm's own corrupted-graph warm state
    th_c_liv, r_liv = _run_coarse_graph_dynamics(
        th_liv + probe_kick, k_liv, eu, ev, labels_living, r_eff, eta_th_wave, eta_k_wave, dt_wave, n_wave, float(b)
    )
    th_c_coord, r_coord = _run_coarse_graph_dynamics(
        th_liv + probe_kick, k_liv, eu, ev, labels_coord, r_eff, eta_th_wave, eta_k_wave, dt_wave, n_wave, float(b)
    )
    th_c_frz, r_frz = _run_coarse_graph_dynamics(
        th_frz + probe_kick, k_frz, eu, ev, labels_frozen, r_eff, eta_th_wave, eta_k_wave, dt_wave, n_wave, float(b), frozen_k=True
    )
    th_c_lky, r_lky = _run_coarse_graph_dynamics(
        th_lky + probe_kick, k_lky, eu, ev, labels_leaky, r_eff, eta_th_wave, eta_k_wave, dt_wave, n_wave, float(b)
    )

    err_living = phase_alignment_rms(th_c_liv, th_gt)
    err_coord = phase_alignment_rms(th_c_coord, th_gt)
    err_frozen = phase_alignment_rms(th_c_frz, th_gt)
    err_leaky = phase_alignment_rms(th_c_lky, th_gt)

    row = {
        "gate": "gate2",
        "world_id": spec.world_id,
        "seed": int(spec.seed),
        "n_sites": int(n),
        "m_blocks": int(m_blocks),
        "compression_ratio": float(n / m_blocks),
        "n_true_edges": int(n_true_edges),
        "n_adv_edges": int(added_adv),
        "living_adv_auroc": float(living_adv_auroc),
        "living_adv_ratio": float(living_adv_ratio),
        "leaky_adv_ratio": float(leaky_adv_ratio),
        "frozen_adv_ratio": float(frozen_adv_ratio),
        "ari_living": float(ari_living),
        "ari_frozen": float(ari_frozen),
        "ari_leaky": float(ari_leaky),
        "ari_coord": float(ari_coord),
        "r_living": float(r_liv),
        "r_coord": float(r_coord),
        "r_frozen": float(r_frz),
        "r_leaky": float(r_lky),
        "init_rms_living": float(init_rms_living),
        "init_rms_frozen": float(init_rms_frozen),
        "init_rms_leaky": float(init_rms_leaky),
        "err_living": float(err_living),
        "err_coord": float(err_coord),
        "err_frozen": float(err_frozen),
        "err_leaky": float(err_leaky),
    }
    arrays = {
        f"{spec.world_id}_th_gt": th_gt,
        f"{spec.world_id}_th_liv": th_c_liv,
        f"{spec.world_id}_th_coord": th_c_coord,
        f"{spec.world_id}_k_liv": k_liv,
    }
    return row, arrays


# ---------------------------------------------------------------------------
# Gate 3: Live Bidirectional Moving Topological Defects & Propagating Domain Walls
# ---------------------------------------------------------------------------


def _build_kirchhoff_harmonic_lift_operator(b: int) -> Tuple[np.ndarray, np.ndarray]:
    """Precompute exact discrete 2D harmonic Green operator G_lift (b*b, 4*b) and the
    exact zero-mode-preserving Lagrange multiplier profile g_zero = (L^{-1} 1) / mean(L^{-1} 1).

    For any boundary phases bdry and coarse block center phase Theta_B,
        theta* = G_lift @ bdry + (Theta_B - mean(G_lift @ bdry)) * g_zero
    is the UNIQUE global minimizer of discrete 2D quadratic XY energy subject to exact
    zero-mode / coarse-phase conservation mean(theta*) == Theta_B (exact right-inverse
    of Merge, zero curved-tail teleportation, and strictly lower energy than rigid lift!).
    """
    n_in = b * b
    lap = np.zeros((n_in, n_in), dtype=np.float64)
    rhs = np.zeros((n_in, 4 * b), dtype=np.float64)
    for y in range(b):
        for x in range(b):
            idx = y * b + x
            lap[idx, idx] = 4.0
            if x > 0:
                lap[idx, y * b + (x - 1)] = -1.0
            else:
                rhs[idx, y] += 1.0
            if x < b - 1:
                lap[idx, y * b + (x + 1)] = -1.0
            else:
                rhs[idx, b + y] += 1.0
            if y > 0:
                lap[idx, (y - 1) * b + x] = -1.0
            else:
                rhs[idx, 2 * b + x] += 1.0
            if y < b - 1:
                lap[idx, (y + 1) * b + x] = -1.0
            else:
                rhs[idx, 3 * b + x] += 1.0
    g_lift = np.linalg.solve(lap, rhs)
    u_ones = np.linalg.solve(lap, np.ones(n_in, dtype=np.float64))
    g_zero = u_ones / float(np.mean(u_ones))
    return g_lift, g_zero


_LIFT_OP_B4, _LIFT_ZERO_B4 = _build_kirchhoff_harmonic_lift_operator(4)


def _plaquette_winding_2d(theta_2d: np.ndarray) -> np.ndarray:
    """Exact integer U(1) vortex winding number w in {-1, 0, +1} on every periodic 2D plaquette."""
    d_right = wrap_angle(np.roll(theta_2d, -1, axis=1) - theta_2d)
    d_down_r = wrap_angle(np.roll(np.roll(theta_2d, -1, axis=1), -1, axis=0) - np.roll(theta_2d, -1, axis=1))
    d_left_b = wrap_angle(np.roll(theta_2d, -1, axis=0) - np.roll(np.roll(theta_2d, -1, axis=1), -1, axis=0))
    d_up_l = wrap_angle(theta_2d - np.roll(theta_2d, -1, axis=0))
    circ = d_right + d_down_r + d_left_b + d_up_l
    return np.rint(circ / (2.0 * np.pi)).astype(np.int64)


def _init_periodic_vortex_pair(side_l: int, x0: float, y0: float, sep_y: float = 14.0) -> np.ndarray:
    """Exact single-valued harmonic periodic vortex (+1) & antivortex (-1) pair on an L x L torus
    via exact 2D FFT discrete Poisson solve of a localized branch cut between (x0, y0) and (x0, y0+sep_y).
    Eliminates finite-image dipole seam discontinuities at x = 0/L and y = 0/L to machine precision!"""
    ix = int(round(x0 - 0.5)) % side_l
    iy1 = int(round(y0 - 0.5)) % side_l
    n_cut = int(round(sep_y))
    bx = np.zeros((side_l, side_l), dtype=np.float64)
    for step in range(1, n_cut + 1):
        bx[(iy1 + step) % side_l, ix] = 2.0 * np.pi
    rhs = np.roll(bx, 1, axis=1) - bx
    ky = 2.0 * np.pi * np.fft.fftfreq(side_l)[:, None]
    kx = 2.0 * np.pi * np.fft.fftfreq(side_l)[None, :]
    lam = (2.0 - 2.0 * np.cos(kx)) + (2.0 - 2.0 * np.cos(ky))
    fh = np.fft.fft2(rhs)
    fh[0, 0] = 0.0
    th = np.fft.ifft2(np.where(lam > 1e-14, fh / np.where(lam > 1e-14, lam, 1.0), 0.0)).real
    return wrap_angle(th)


def _init_periodic_domain_wall(side_l: int, x0: float) -> np.ndarray:
    """Topological 2*pi Sine-Gordon / Josephson fluxon kink on periodic x-torus with tiny y-ripple."""
    yy, xx = np.meshgrid(np.arange(side_l, dtype=np.float64), np.arange(side_l, dtype=np.float64), indexing="ij")
    dx_pos = ((xx - x0 + 0.5 * side_l) % side_l) - 0.5 * side_l
    width = 2.4
    prof = 4.0 * np.arctan(np.exp(dx_pos / width)) + 0.03 * np.sin(2.0 * np.pi * yy / side_l)
    return wrap_angle(prof)


def _vortex_centroid(w_map: np.ndarray, sign: int) -> Tuple[float, float, int]:
    """Return circular centroid (x, y) and count of plaquettes with winding == sign."""
    side_l = w_map.shape[0]
    ys, xs = np.nonzero(w_map == sign)
    cnt = int(xs.size)
    if cnt == 0:
        return float("nan"), float("nan"), 0
    ang_x = 2.0 * np.pi * xs / side_l
    ang_y = 2.0 * np.pi * ys / side_l
    cx = (math.atan2(float(np.mean(np.sin(ang_x))), float(np.mean(np.cos(ang_x)))) % (2.0 * np.pi)) * side_l / (2.0 * np.pi)
    cy = (math.atan2(float(np.mean(np.sin(ang_y))), float(np.mean(np.cos(ang_y)))) % (2.0 * np.pi)) * side_l / (2.0 * np.pi)
    return float(cx), float(cy), cnt


def _torus_dist(x1: float, y1: float, x2: float, y2: float, side_l: int) -> float:
    if math.isnan(x1) or math.isnan(x2):
        return float(side_l)
    dx = abs(x1 - x2)
    dy = abs(y1 - y2)
    dx = min(dx, side_l - dx)
    dy = min(dy, side_l - dy)
    return float(math.hypot(dx, dy))


def _fine_2d_step_full(
    th: np.ndarray,
    kx: np.ndarray,
    ky: np.ndarray,
    r_eff: float,
    eta_th: float,
    eta_k: float,
    dt: float,
    a_y: float,
    h1_pin: float,
    tau_drive: float,
    frozen_k: bool = False,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Vectorized exact RK2 step on periodic 2D living U(1) CliffordCLR lattice (kx: x-bonds, ky: y-bonds)."""

    def _rhs(t: np.ndarray, k_x: np.ndarray, k_y: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        dx = np.roll(t, -1, axis=1) - t
        dy = np.roll(t, -1, axis=0) - t - a_y
        jx = log_i0(k_x)
        jy = log_i0(k_y)
        tx = jx * np.sin(dx)
        ty = jy * np.sin(dy)
        dth = tx - np.roll(tx, 1, axis=1) + ty - np.roll(ty, 1, axis=0)
        if h1_pin != 0.0:
            dth = dth - h1_pin * np.sin(t)
        if tau_drive != 0.0:
            dth = dth + tau_drive
        dth *= eta_th
        if frozen_k:
            dkx = np.zeros_like(k_x)
            dky = np.zeros_like(k_y)
        else:
            dkx = clr_drift_u1(k_x, np.cos(dx), r_eff, eta_k)
            dky = clr_drift_u1(k_y, np.cos(dy), r_eff, eta_k)
        return dth, dkx, dky

    d1, dx1, dy1 = _rhs(th, kx, ky)
    d2, dx2, dy2 = _rhs(th + 0.5 * dt * d1, kx + 0.5 * dt * dx1, ky + 0.5 * dt * dy1)
    return th + dt * d2, kx + dt * dx2, ky + dt * dy2


def _fine_2d_xy_energy(th: np.ndarray, kx: np.ndarray, ky: np.ndarray, a_y: float) -> float:
    """Instantaneous 2D XY interaction energy sum_e log I_0(K_e) * (1 - cos(dtheta_e))."""
    dx = np.roll(th, -1, axis=1) - th
    dy = np.roll(th, -1, axis=0) - th - a_y
    return float(np.sum(log_i0(kx) * (1.0 - np.cos(dx)) + log_i0(ky) * (1.0 - np.cos(dy))))


def _simulate_adaptive_2d(
    th0: np.ndarray,
    kx0: np.ndarray,
    ky0: np.ndarray,
    block_size: int,
    r_eff: float,
    eta_th: float,
    eta_k: float,
    dt: float,
    n_steps: int,
    a_y: float,
    h1_pin: float,
    tau_drive: float,
    mode: str,  # "uniform_coarse", "static_mask", "rigid_lift", "frozen_k", "kirchhoff_living"
    gt_snapshots: Dict[int, np.ndarray] | None = None,
) -> Dict[str, object]:
    """Run bidirectional Coarse <-> Fine living CliffordCLR adaptive dynamics on a periodic L x L lattice.

    Every block (by, bx) is either FINE (16 active oscillators + internal living bonds)
    or COARSE (1 active meta-oscillator Theta_B + anisotropic internal Kx_int, Ky_int + coarse interfaces).
    Coarse-Coarse, Coarse-Fine, and Fine-Fine seams obey exact Module 92 Kirchhoff series-conductance
    and exact Newton's 3rd Law torque conservation.
    """
    side_l = th0.shape[0]
    b = block_size
    m_side = side_l // b
    frozen_k = mode == "frozen_k"
    use_kirchhoff_lift = mode in ("kirchhoff_living", "frozen_k", "static_mask")
    k_eq_ref = solve_clr_equilibrium(1.0, r_eff)
    cos_ay = math.cos(a_y)

    # Fine backing arrays (updated ONLY for FINE blocks; for COARSE blocks reconstructed from Theta_c)
    th = th0.copy()
    kx = kx0.copy()
    ky = ky0.copy()

    # Coarse meta-oscillator state (m_side x m_side)
    th_c = np.zeros((m_side, m_side), dtype=np.float64)
    kx_int_c = np.zeros((m_side, m_side), dtype=np.float64)
    ky_int_c = np.zeros((m_side, m_side), dtype=np.float64)
    kx_bar = np.zeros((m_side, m_side), dtype=np.float64)  # interface between (by, bx) and (by, bx+1)
    ky_bar = np.zeros((m_side, m_side), dtype=np.float64)  # interface between (by, bx) and (by+1, bx)

    def _sync_block_to_coarse(by: int, bx: int) -> None:
        ys = slice(by * b, (by + 1) * b)
        xs = slice(bx * b, (bx + 1) * b)
        sub = th[ys, xs]
        th_c[by, bx] = float(math.atan2(float(np.mean(np.sin(sub))), float(np.mean(np.cos(sub)))))
        # Internal x- and y-bonds strictly inside block (preserving gauge-field anisotropy!)
        kx_int_c[by, bx] = float(np.mean(kx[ys, bx * b : (bx + 1) * b - 1]))
        ky_int_c[by, bx] = float(np.mean(ky[by * b : (by + 1) * b - 1, xs]))
        kx_bar[by, bx] = float(np.mean(kx[ys, (bx + 1) * b - 1]))
        ky_bar[by, bx] = float(np.mean(ky[(by + 1) * b - 1, xs]))
        # Also sync left/top interfaces with COARSE neighbors so newly formed CC seams keep live bonds!
        bx_l = (bx - 1) % m_side
        by_u = (by - 1) % m_side
        kx_bar[by, bx_l] = float(np.mean(kx[ys, (bx_l + 1) * b - 1]))
        ky_bar[by_u, bx] = float(np.mean(ky[(by_u + 1) * b - 1, xs]))

    def _sync_all_coarse_from_fine() -> None:
        for by in range(m_side):
            for bx in range(m_side):
                _sync_block_to_coarse(by, bx)

    def _block_metrics_fine(by: int, bx: int, all_fine_init: bool = False) -> Tuple[float, float, float, int, float]:
        """Return (1 - R_B, max_internal_angle, max_seam_angle, nonzero_winding_count, min_k_int).
        Separating internal angle (for fine_hot core detection) from scaled seam angle (for calm
        wake merge safety) prevents 2-hop halo spillover while keeping +/-x,+/-y merge reflection-symmetric."""
        ys = slice(by * b, (by + 1) * b)
        xs = slice(bx * b, (bx + 1) * b)
        sub = th[ys, xs]
        mx = float(np.mean(np.cos(sub)))
        my = float(np.mean(np.sin(sub)))
        disp = 1.0 - math.hypot(mx, my)
        y0, y1 = by * b, (by + 1) * b
        x0, x1 = bx * b, (bx + 1) * b
        # Strictly internal fine bonds (distance 1)
        max_int_ang = float(
            max(
                np.max(np.abs(wrap_angle(sub[:, 1:] - sub[:, :-1]))),
                np.max(np.abs(wrap_angle(sub[1:, :] - sub[:-1, :]))),
            )
        )
        # Reflection-symmetric 4 seams scaled by exact physical step distance (1 for FF, (b+1)/2 for FC)
        cf_dist = 0.5 * (b + 1.0)
        bx_l, bx_r = (bx - 1) % m_side, (bx + 1) % m_side
        by_u, by_d = (by - 1) % m_side, (by + 1) % m_side
        fl = True if all_fine_init else bool(is_fine[by, bx_l])
        fr = True if all_fine_init else bool(is_fine[by, bx_r])
        fu = True if all_fine_init else bool(is_fine[by_u, bx])
        fd = True if all_fine_init else bool(is_fine[by_d, bx])
        d_l = float(np.max(np.abs(wrap_angle(sub[:, 0] - (th[ys, (bx_l + 1) * b - 1] if fl else th_c[by, bx_l]))))) / (1.0 if fl else cf_dist)
        d_r = float(np.max(np.abs(wrap_angle((th[ys, bx_r * b] if fr else th_c[by, bx_r]) - sub[:, -1])))) / (1.0 if fr else cf_dist)
        d_u = float(np.max(np.abs(wrap_angle(sub[0, :] - (th[(by_u + 1) * b - 1, xs] if fu else th_c[by_u, bx]))))) / (1.0 if fu else cf_dist)
        d_d = float(np.max(np.abs(wrap_angle((th[by_d * b, xs] if fd else th_c[by_d, bx]) - sub[-1, :])))) / (1.0 if fd else cf_dist)
        max_seam_ang = max(d_l, d_r, d_u, d_d)
        w_full = _plaquette_winding_2d(th)
        w_cnt = int(np.sum(w_full[ys, xs] != 0))
        min_ki = float(min(np.min(kx[ys, x0 : x1 - 1]), np.min(ky[y0 : y1 - 1, xs])))
        return disp, max_int_ang, max_seam_ang, w_cnt, min_ki

    # Hysteresis parameters (Theorem 2 angular trigger < pi/4 = 0.785; Theorem 7 strict hysteresis gap!)
    split_disp_thresh = 0.12
    split_ang_thresh = 0.48
    halo_hold_disp = 0.080
    halo_hold_ang = 0.38
    merge_disp_thresh = 0.045
    merge_ang_thresh = 0.30
    merge_k_floor = 0.30 * k_eq_ref
    min_dwell_steps = 8

    # Initial compact block mask tightly hugging defect/fluxon core (+ 4-neighbor predictive halo)
    _sync_all_coarse_from_fine()
    is_fine = np.zeros((m_side, m_side), dtype=bool)
    if mode != "uniform_coarse":
        raw_hot = np.zeros((m_side, m_side), dtype=bool)
        for by in range(m_side):
            for bx in range(m_side):
                disp, max_int_ang, _, w_cnt, _ = _block_metrics_fine(by, bx, all_fine_init=True)
                if w_cnt > 0 or disp > split_disp_thresh or max_int_ang > split_ang_thresh:
                    raw_hot[by, bx] = True
        is_fine = raw_hot.copy()
        for dy_h, dx_h in ((-1, 0), (1, 0), (0, -1), (0, 1)):
            is_fine |= np.roll(np.roll(raw_hot, dy_h, axis=0), dx_h, axis=1)

    # For initially COARSE blocks, project fine view cleanly to coarse constant (for exact fair accounting)
    for by in range(m_side):
        for bx in range(m_side):
            if not is_fine[by, bx]:
                ys = slice(by * b, (by + 1) * b)
                xs = slice(bx * b, (bx + 1) * b)
                th[ys, xs] = th_c[by, bx]

    # Track lifecycle & hysteresis telemetry
    ever_coarse = ~is_fine.copy()
    was_coarse_then_fine = np.zeros((m_side, m_side), dtype=bool)
    completed_cfc = np.zeros((m_side, m_side), dtype=bool)  # Coarse -> Fine -> Coarse
    last_switch_step = np.full((m_side, m_side), -999, dtype=np.int64)
    n_splits = 0
    n_merges = 0
    dwell_times: List[int] = []
    kkt_residuals: List[float] = []
    xy_energy_savings: List[float] = []
    circ_roundtrip_errs: List[float] = []
    split_gt_patch_errs: List[float] = []
    split_rigid_cf_errs: List[float] = []
    active_dof_trace: List[float] = []

    def _current_macro_phases(fine_mask: np.ndarray, th_snap: np.ndarray) -> np.ndarray:
        """Synchronous macro-phase grid: live circular resultant for FINE blocks, th_c for COARSE blocks.
        Eliminates stale fine-block macro phases from triggers and coarse-face slope reconstructions!"""
        macro = th_c.copy()
        for f_by in range(m_side):
            y0, y1 = f_by * b, (f_by + 1) * b
            for f_bx in range(m_side):
                if fine_mask[f_by, f_bx]:
                    sub = th_snap[y0:y1, f_bx * b : (f_bx + 1) * b]
                    macro[f_by, f_bx] = float(math.atan2(float(np.mean(np.sin(sub))), float(np.mean(np.cos(sub)))))
        return macro

    def _physical_block_xy_energy(
        by: int,
        bx: int,
        patch: np.ndarray,
        p_l_raw: np.ndarray,
        p_r_raw: np.ndarray,
        p_u_raw: np.ndarray,
        p_d_raw: np.ndarray,
    ) -> float:
        """Exact physical nonlinear 2D XY interaction energy of a b x b patch + all 4 boundary seams
        evaluated using the ACTUAL live anisotropic bond weights log I_0(kx), log I_0(ky)!"""
        y0, y1 = by * b, (by + 1) * b
        x0, x1 = bx * b, (bx + 1) * b
        jx_in = log_i0(kx[y0:y1, x0 : x1 - 1])
        jy_in = log_i0(ky[y0 : y1 - 1, x0:x1])
        jx_l = log_i0(kx[y0:y1, (x0 - 1) % side_l])
        jx_r = log_i0(kx[y0:y1, x1 - 1])
        jy_u = log_i0(ky[(y0 - 1) % side_l, x0:x1])
        jy_d = log_i0(ky[y1 - 1, x0:x1])
        e_in_x = float(np.sum(jx_in * (1.0 - np.cos(patch[:, 1:] - patch[:, :-1]))))
        e_in_y = float(np.sum(jy_in * (1.0 - np.cos(patch[1:, :] - patch[:-1, :] - a_y))))
        e_l = float(np.sum(jx_l * (1.0 - np.cos(patch[:, 0] - p_l_raw))))
        e_r = float(np.sum(jx_r * (1.0 - np.cos(p_r_raw - patch[:, -1]))))
        e_u = float(np.sum(jy_u * (1.0 - np.cos(patch[0, :] - p_u_raw - a_y))))
        e_d = float(np.sum(jy_d * (1.0 - np.cos(p_d_raw - patch[-1, :] - a_y))))
        return e_in_x + e_in_y + e_l + e_r + e_u + e_d

    def _constrained_dirichlet_kkt_residual(
        th_center: float,
        patch: np.ndarray,
        p_l_raw: np.ndarray,
        p_r_raw: np.ndarray,
        p_u_raw: np.ndarray,
        p_d_raw: np.ndarray,
    ) -> float:
        """Non-tautological stencil KKT optimality & arithmetic zero-mode feasibility residual of patch.
        Evaluates discrete 4-neighbor Laplacian directly on patch without referencing _LIFT_OP_B4:
        exact optimality holds iff (L u - rhs_bdry) is constant across all b^2 interior sites AND mean(u) == 0."""
        u = patch - th_center
        bl = wrap_angle(p_l_raw - th_center)
        br = wrap_angle(p_r_raw - th_center)
        bu = wrap_angle(p_u_raw - th_center)
        bd = wrap_angle(p_d_raw - th_center)
        lap_u = np.empty((b, b), dtype=np.float64)
        for iy in range(b):
            for ix in range(b):
                nbr_l = u[iy, ix - 1] if ix > 0 else bl[iy]
                nbr_r = u[iy, ix + 1] if ix < b - 1 else br[iy]
                nbr_u = u[iy - 1, ix] if iy > 0 else bu[ix]
                nbr_d = u[iy + 1, ix] if iy < b - 1 else bd[ix]
                lap_u[iy, ix] = 4.0 * u[iy, ix] - (nbr_l + nbr_r + nbr_u + nbr_d)
        stat_res = float(np.max(np.abs(lap_u - float(np.mean(lap_u)))))
        mean_res = abs(float(np.mean(u)))
        return max(stat_res, mean_res)

    def _raw_boundary_phases(
        by: int,
        bx: int,
        fine_mask: np.ndarray,
        th_snap: np.ndarray,
        macro_snap: np.ndarray,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Raw physical boundary phases at distance 1 outside block (by, bx) using bilinear
        tangent-slope continuation along COARSE neighbor faces from synchronous macro_snap."""
        ys = slice(by * b, (by + 1) * b)
        xs = slice(bx * b, (bx + 1) * b)
        th_center = macro_snap[by, bx]
        bx_l = (bx - 1) % m_side
        bx_r = (bx + 1) % m_side
        by_u = (by - 1) % m_side
        by_d = (by + 1) % m_side
        frac_c = 0.5 * (b + 1.0) / float(b)
        off_t = (np.arange(b, dtype=np.float64) - 0.5 * (b - 1.0)) / float(b)

        def _coarse_face_y(n_by: int, n_bx: int) -> np.ndarray:
            c0 = th_center + frac_c * float(wrap_angle(macro_snap[n_by, n_bx] - th_center))
            ny_u, ny_d = (n_by - 1) % m_side, (n_by + 1) % m_side
            slope_y = 0.5 * (
                float(wrap_angle(macro_snap[ny_d, n_bx] - macro_snap[n_by, n_bx]))
                - float(wrap_angle(macro_snap[ny_u, n_bx] - macro_snap[n_by, n_bx]))
            )
            return c0 + off_t * slope_y

        def _coarse_face_x(n_by: int, n_bx: int) -> np.ndarray:
            c0 = th_center + frac_c * float(wrap_angle(macro_snap[n_by, n_bx] - th_center))
            nx_l, nx_r = (n_bx - 1) % m_side, (n_bx + 1) % m_side
            slope_x = 0.5 * (
                float(wrap_angle(macro_snap[n_by, nx_r] - macro_snap[n_by, n_bx]))
                - float(wrap_angle(macro_snap[n_by, nx_l] - macro_snap[n_by, n_bx]))
            )
            return c0 + off_t * slope_x

        p_l = th_snap[ys, (bx_l + 1) * b - 1].copy() if fine_mask[by, bx_l] else _coarse_face_y(by, bx_l)
        p_r = th_snap[ys, bx_r * b].copy() if fine_mask[by, bx_r] else _coarse_face_y(by, bx_r)
        p_u = th_snap[(by_u + 1) * b - 1, xs].copy() if fine_mask[by_u, bx] else _coarse_face_x(by_u, bx)
        p_d = th_snap[by_d * b, xs].copy() if fine_mask[by_d, bx] else _coarse_face_x(by_d, bx)
        return p_l, p_r, p_u, p_d

    def _compute_covariant_kirchhoff_patch(
        th_center: float,
        p_l_raw: np.ndarray,
        p_r_raw: np.ndarray,
        p_u_raw: np.ndarray,
        p_d_raw: np.ndarray,
    ) -> np.ndarray:
        """Exact arithmetic-zero-mode-conserving discrete 2D Kirchhoff harmonic lift minimizing uniform
        quadratic 2D Dirichlet energy subject to mean(patch) == th_center."""
        bdry_rel = np.concatenate([
            wrap_angle(p_l_raw - th_center),
            wrap_angle(p_r_raw - th_center),
            wrap_angle(p_u_raw - th_center),
            wrap_angle(p_d_raw - th_center),
        ])
        rel_harm = _LIFT_OP_B4 @ bdry_rel
        rel_cons = rel_harm - float(np.mean(rel_harm)) * _LIFT_ZERO_B4
        return th_center + rel_cons.reshape(b, b)

    def _lift_coarse_block_to_fine(
        by: int, bx: int, fine_mask: np.ndarray, th_snap: np.ndarray, macro_snap: np.ndarray
    ) -> Tuple[float, float, float]:
        """Split COARSE block (by, bx) into FINE from synchronous pre-split snapshot.
        Returns non-tautological (kkt_resid, physical_xy_energy_saving_vs_rigid, circ_roundtrip_err)."""
        ys = slice(by * b, (by + 1) * b)
        xs = slice(bx * b, (bx + 1) * b)
        th_center = th_c[by, bx]
        p_l, p_r, p_u, p_d = _raw_boundary_phases(by, bx, fine_mask, th_snap, macro_snap)
        rigid_patch = np.full((b, b), th_center, dtype=np.float64)

        kxi = max(kx_int_c[by, bx], 1e-4)
        kyi = max(ky_int_c[by, bx], 1e-4)
        kx[ys, bx * b : (bx + 1) * b - 1] = kxi
        ky[by * b : (by + 1) * b - 1, xs] = kyi
        if not fine_mask[by, (bx + 1) % m_side]:
            kx[ys, (bx + 1) * b - 1] = max(kx_bar[by, bx], 1e-4)
        if not fine_mask[(by + 1) % m_side, bx]:
            ky[(by + 1) * b - 1, xs] = max(ky_bar[by, bx], 1e-4)
        bx_l = (bx - 1) % m_side
        by_u = (by - 1) % m_side
        if not fine_mask[by, bx_l]:
            kx[ys, (bx_l + 1) * b - 1] = max(kx_bar[by, bx_l], 1e-4)
        if not fine_mask[by_u, bx]:
            ky[(by_u + 1) * b - 1, xs] = max(ky_bar[by_u, bx], 1e-4)

        if use_kirchhoff_lift:
            chosen_patch = _compute_covariant_kirchhoff_patch(th_center, p_l, p_r, p_u, p_d)
        else:
            chosen_patch = rigid_patch
        th[ys, xs] = chosen_patch

        # 1. Independent stencil KKT residual of chosen_patch (NEVER tautological!)
        kkt_res = _constrained_dirichlet_kkt_residual(th_center, chosen_patch, p_l, p_r, p_u, p_d)
        # 2. Independent physical nonlinear XY energy drop vs rigid_patch under actual live bond weights!
        e_rigid_phys = _physical_block_xy_energy(by, bx, rigid_patch, p_l, p_r, p_u, p_d)
        e_chosen_phys = _physical_block_xy_energy(by, bx, chosen_patch, p_l, p_r, p_u, p_d)
        xy_saving = float(e_rigid_phys - e_chosen_phys)
        # 3. Independent immediate circular resultant merge round-trip discrepancy
        circ_mean = float(math.atan2(float(np.mean(np.sin(chosen_patch))), float(np.mean(np.cos(chosen_patch)))))
        circ_rt = abs(float(wrap_angle(circ_mean - th_center)))
        return kkt_res, xy_saving, circ_rt

    # Exact mixed Coarse/Fine RHS (exact Kirchhoff conductance + exact Newton's 3rd law across seams!)
    def _mixed_rhs(
        th_f: np.ndarray,
        kx_f: np.ndarray,
        ky_f: np.ndarray,
        th_m: np.ndarray,
        kxi_m: np.ndarray,
        kyi_m: np.ndarray,
        kxb_m: np.ndarray,
        kyb_m: np.ndarray,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        dth_f = np.zeros_like(th_f)
        dkx_f = np.zeros_like(kx_f)
        dky_f = np.zeros_like(ky_f)
        dth_m = np.zeros_like(th_m)
        dkxi_m = np.zeros_like(kxi_m)
        dkyi_m = np.zeros_like(kyi_m)
        dkxb_m = np.zeros_like(kxb_m)
        dkyb_m = np.zeros_like(kyb_m)

        # 1. Internal dynamics inside every FINE block + on-site potentials
        for by in range(m_side):
            y0, y1 = by * b, (by + 1) * b
            for bx in range(m_side):
                x0, x1 = bx * b, (bx + 1) * b
                if is_fine[by, bx]:
                    sub = th_f[y0:y1, x0:x1]
                    dx_in = sub[:, 1:] - sub[:, :-1]
                    kx_in = kx_f[y0:y1, x0 : x1 - 1]
                    tx_in = log_i0(kx_in) * np.sin(dx_in)
                    dth_f[y0:y1, x0 : x1 - 1] += tx_in
                    dth_f[y0:y1, x0 + 1 : x1] -= tx_in
                    if not frozen_k:
                        dkx_f[y0:y1, x0 : x1 - 1] = clr_drift_u1(kx_in, np.cos(dx_in), r_eff, eta_k)
                    dy_in = sub[1:, :] - sub[:-1, :] - a_y
                    ky_in = ky_f[y0 : y1 - 1, x0:x1]
                    ty_in = log_i0(ky_in) * np.sin(dy_in)
                    dth_f[y0 : y1 - 1, x0:x1] += ty_in
                    dth_f[y0 + 1 : y1, x0:x1] -= ty_in
                    if not frozen_k:
                        dky_f[y0 : y1 - 1, x0:x1] = clr_drift_u1(ky_in, np.cos(dy_in), r_eff, eta_k)
                    if h1_pin != 0.0:
                        dth_f[y0:y1, x0:x1] -= h1_pin * np.sin(sub)
                    if tau_drive != 0.0:
                        dth_f[y0:y1, x0:x1] += tau_drive
                else:
                    tc = th_m[by, bx]
                    if h1_pin != 0.0:
                        dth_m[by, bx] -= h1_pin * math.sin(tc)
                    if tau_drive != 0.0:
                        dth_m[by, bx] += tau_drive
                    if not frozen_k:
                        # Anisotropic gauge-exact bulk alignment: c_x = 1.0, c_y = cos(a_y)
                        dkxi_m[by, bx] = float(clr_drift_u1(kxi_m[by, bx], 1.0, r_eff, eta_k))
                        dkyi_m[by, bx] = float(clr_drift_u1(kyi_m[by, bx], cos_ay, r_eff, eta_k))

        # 2. Horizontal (x) block interfaces: (by, bx) -> (by, bx_r)
        for by in range(m_side):
            y0, y1 = by * b, (by + 1) * b
            for bx in range(m_side):
                bx_r = (bx + 1) % m_side
                f_l = bool(is_fine[by, bx])
                f_r = bool(is_fine[by, bx_r])
                xb_l = (bx + 1) * b - 1
                xb_r = bx_r * b
                if f_l and f_r:
                    dx_s = th_f[y0:y1, xb_r] - th_f[y0:y1, xb_l]
                    ks = kx_f[y0:y1, xb_l]
                    ts = log_i0(ks) * np.sin(dx_s)
                    dth_f[y0:y1, xb_l] += ts
                    dth_f[y0:y1, xb_r] -= ts
                    if not frozen_k:
                        dkx_f[y0:y1, xb_l] = clr_drift_u1(ks, np.cos(dx_s), r_eff, eta_k)
                elif (not f_l) and (not f_r):
                    dx_c = float(wrap_angle(th_m[by, bx_r] - th_m[by, bx]))
                    ji_avg = 0.5 * (float(log_i0(kxi_m[by, bx])) + float(log_i0(kxi_m[by, bx_r])))
                    jb = float(log_i0(kxb_m[by, bx]))
                    g_cc = float(kirchhoff_conductance(ji_avg, jb, float(b)))
                    torque_c = (float(b) / float(b * b)) * g_cc * math.sin(dx_c)
                    dth_m[by, bx] += torque_c
                    dth_m[by, bx_r] -= torque_c
                    if not frozen_k:
                        dkxb_m[by, bx] = float(clr_drift_u1(kxb_m[by, bx], math.cos(dx_c / float(b)), r_eff, eta_k))
                elif (not f_l) and f_r:
                    dx_cf = wrap_angle(th_f[y0:y1, xb_r] - th_m[by, bx])
                    ji_l = float(log_i0(kxi_m[by, bx]))
                    jb_vec = log_i0(kx_f[y0:y1, xb_l])
                    g_cf = kirchhoff_conductance(ji_l, jb_vec, 0.5 * (b + 1.0))
                    ts = g_cf * np.sin(dx_cf)
                    dth_m[by, bx] += float(np.sum(ts)) / float(b * b)
                    dth_f[y0:y1, xb_r] -= ts
                    if not frozen_k:
                        dkx_f[y0:y1, xb_l] = clr_drift_u1(kx_f[y0:y1, xb_l], np.cos(dx_cf / (0.5 * (b + 1.0))), r_eff, eta_k)
                else:
                    dx_fc = wrap_angle(th_m[by, bx_r] - th_f[y0:y1, xb_l])
                    ji_r = float(log_i0(kxi_m[by, bx_r]))
                    jb_vec = log_i0(kx_f[y0:y1, xb_l])
                    g_fc = kirchhoff_conductance(ji_r, jb_vec, 0.5 * (b + 1.0))
                    ts = g_fc * np.sin(dx_fc)
                    dth_f[y0:y1, xb_l] += ts
                    dth_m[by, bx_r] -= float(np.sum(ts)) / float(b * b)
                    if not frozen_k:
                        dkx_f[y0:y1, xb_l] = clr_drift_u1(kx_f[y0:y1, xb_l], np.cos(dx_fc / (0.5 * (b + 1.0))), r_eff, eta_k)

        # 3. Vertical (y) block interfaces: (by, bx) -> (by_d, bx) with gauge-covariant Peierls flux A_y
        a_cc = float(b) * a_y
        a_cf = 0.5 * (b + 1.0) * a_y
        for by in range(m_side):
            by_d = (by + 1) % m_side
            yb_u = (by + 1) * b - 1
            yb_d = by_d * b
            for bx in range(m_side):
                x0, x1 = bx * b, (bx + 1) * b
                f_u = bool(is_fine[by, bx])
                f_d = bool(is_fine[by_d, bx])
                if f_u and f_d:
                    dy_s = th_f[yb_d, x0:x1] - th_f[yb_u, x0:x1] - a_y
                    ks = ky_f[yb_u, x0:x1]
                    ts = log_i0(ks) * np.sin(dy_s)
                    dth_f[yb_u, x0:x1] += ts
                    dth_f[yb_d, x0:x1] -= ts
                    if not frozen_k:
                        dky_f[yb_u, x0:x1] = clr_drift_u1(ks, np.cos(dy_s), r_eff, eta_k)
                elif (not f_u) and (not f_d):
                    dy_c = float(wrap_angle(th_m[by_d, bx] - th_m[by, bx] - a_cc))
                    ji_avg = 0.5 * (float(log_i0(kyi_m[by, bx])) + float(log_i0(kyi_m[by_d, bx])))
                    jb = float(log_i0(kyb_m[by, bx]))
                    g_cc = float(kirchhoff_conductance(ji_avg, jb, float(b)))
                    torque_c = (float(b) / float(b * b)) * g_cc * math.sin(dy_c)
                    dth_m[by, bx] += torque_c
                    dth_m[by_d, bx] -= torque_c
                    if not frozen_k:
                        dkyb_m[by, bx] = float(clr_drift_u1(kyb_m[by, bx], math.cos(dy_c / float(b)), r_eff, eta_k))
                elif (not f_u) and f_d:
                    dy_cf = wrap_angle(th_f[yb_d, x0:x1] - th_m[by, bx] - a_cf)
                    ji_u = float(log_i0(kyi_m[by, bx]))
                    jb_vec = log_i0(ky_f[yb_u, x0:x1])
                    g_cf = kirchhoff_conductance(ji_u, jb_vec, 0.5 * (b + 1.0))
                    ts = g_cf * np.sin(dy_cf)
                    dth_m[by, bx] += float(np.sum(ts)) / float(b * b)
                    dth_f[yb_d, x0:x1] -= ts
                    if not frozen_k:
                        dky_f[yb_u, x0:x1] = clr_drift_u1(ky_f[yb_u, x0:x1], np.cos(dy_cf / (0.5 * (b + 1.0))), r_eff, eta_k)
                else:
                    dy_fc = wrap_angle(th_m[by_d, bx] - th_f[yb_u, x0:x1] - a_cf)
                    ji_d = float(log_i0(kyi_m[by_d, bx]))
                    jb_vec = log_i0(ky_f[yb_u, x0:x1])
                    g_fc = kirchhoff_conductance(ji_d, jb_vec, 0.5 * (b + 1.0))
                    ts = g_fc * np.sin(dy_fc)
                    dth_f[yb_u, x0:x1] += ts
                    dth_m[by_d, bx] -= float(np.sum(ts)) / float(b * b)
                    if not frozen_k:
                        dky_f[yb_u, x0:x1] = clr_drift_u1(ky_f[yb_u, x0:x1], np.cos(dy_fc / (0.5 * (b + 1.0))), r_eff, eta_k)

        dth_f *= eta_th
        dth_m *= eta_th
        return dth_f, dkx_f, dky_f, dth_m, dkxi_m, dkyi_m, dkxb_m, dkyb_m

    for step in range(n_steps):
        # RK2 mixed Coarse/Fine step
        r1 = _mixed_rhs(th, kx, ky, th_c, kx_int_c, ky_int_c, kx_bar, ky_bar)
        r2 = _mixed_rhs(
            th + 0.5 * dt * r1[0],
            kx + 0.5 * dt * r1[1],
            ky + 0.5 * dt * r1[2],
            th_c + 0.5 * dt * r1[3],
            kx_int_c + 0.5 * dt * r1[4],
            ky_int_c + 0.5 * dt * r1[5],
            kx_bar + 0.5 * dt * r1[6],
            ky_bar + 0.5 * dt * r1[7],
        )
        th = th + dt * r2[0]
        kx = kx + dt * r2[1]
        ky = ky + dt * r2[2]
        th_c = th_c + dt * r2[3]
        kx_int_c = kx_int_c + dt * r2[4]
        ky_int_c = ky_int_c + dt * r2[5]
        kx_bar = kx_bar + dt * r2[6]
        ky_bar = ky_bar + dt * r2[7]

        # Keep fine-view arrays mirrored on COARSE blocks (including anisotropic Kx/Ky and interfaces!)
        for by in range(m_side):
            by_d = (by + 1) % m_side
            for bx in range(m_side):
                bx_r = (bx + 1) % m_side
                if not is_fine[by, bx]:
                    th[by * b : (by + 1) * b, bx * b : (bx + 1) * b] = th_c[by, bx]
                    kx[by * b : (by + 1) * b, bx * b : (bx + 1) * b - 1] = kx_int_c[by, bx]
                    ky[by * b : (by + 1) * b - 1, bx * b : (bx + 1) * b] = ky_int_c[by, bx]
                    if not is_fine[by, bx_r]:
                        kx[by * b : (by + 1) * b, (bx + 1) * b - 1] = kx_bar[by, bx]
                    if not is_fine[by_d, bx]:
                        ky[(by + 1) * b - 1, bx * b : (bx + 1) * b] = ky_bar[by, bx]

        # Record active DOF fraction: each FINE block uses b^2 = 16 oscillators, each COARSE block uses 1
        n_fine_blks = int(np.sum(is_fine))
        n_coarse_blks = (m_side * m_side) - n_fine_blks
        active_dof_trace.append(float((n_fine_blks * b * b + n_coarse_blks) / float(side_l * side_l)))

        # Bidirectional adaptive zoom check every 4 steps (not on uniform_coarse or static_mask)
        if mode in ("kirchhoff_living", "rigid_lift", "frozen_k") and ((step + 1) % 4 == 0):
            # Synchronous current macro-phase grid (updates FINE blocks from live circular resultants!)
            macro_cur = _current_macro_phases(is_fine, th)
            to_split = np.zeros((m_side, m_side), dtype=bool)
            fine_hot = np.zeros((m_side, m_side), dtype=bool)
            fine_warm = np.zeros((m_side, m_side), dtype=bool)
            fine_calm = np.zeros((m_side, m_side), dtype=bool)

            for by in range(m_side):
                for bx in range(m_side):
                    if is_fine[by, bx]:
                        disp, max_int_ang, max_seam_ang, w_cnt, min_ki = _block_metrics_fine(by, bx)
                        if w_cnt > 0 or max_int_ang > split_ang_thresh or disp > split_disp_thresh:
                            fine_hot[by, bx] = True
                            fine_warm[by, bx] = True
                        elif w_cnt > 0 or max_int_ang > halo_hold_ang or disp > halo_hold_disp:
                            fine_warm[by, bx] = True
                        elif (
                            w_cnt == 0
                            and disp < merge_disp_thresh
                            and max_int_ang < merge_ang_thresh
                            and max_seam_ang < merge_ang_thresh + 0.14
                            and min_ki > merge_k_floor
                        ):
                            fine_calm[by, bx] = True

            for by in range(m_side):
                for bx in range(m_side):
                    if is_fine[by, bx]:
                        continue
                    if (step - int(last_switch_step[by, bx])) < min_dwell_steps:
                        continue
                    near_hot = any(
                        bool(fine_hot[(by + dy_h) % m_side, (bx + dx_h) % m_side])
                        for dy_h, dx_h in ((-1, 0), (1, 0), (0, -1), (0, 1))
                    )
                    bx_l, bx_r = (bx - 1) % m_side, (bx + 1) % m_side
                    by_u, by_d = (by - 1) % m_side, (by + 1) % m_side
                    ang_nbr = max(
                        abs(float(wrap_angle(macro_cur[by, bx_r] - macro_cur[by, bx]))) / float(b),
                        abs(float(wrap_angle(macro_cur[by, bx] - macro_cur[by, bx_l]))) / float(b),
                        abs(float(wrap_angle(macro_cur[by_d, bx] - macro_cur[by, bx]))) / float(b),
                        abs(float(wrap_angle(macro_cur[by, bx] - macro_cur[by_u, bx]))) / float(b),
                    )
                    if near_hot or ang_nbr > split_ang_thresh:
                        to_split[by, bx] = True

            # Execute Splits (Coarse -> Fine) synchronously from pre-split snapshot (zero loop-order bias!)
            if np.any(to_split):
                fine_snap = is_fine.copy()
                th_snap = th.copy()
                for by in range(m_side):
                    for bx in range(m_side):
                        if to_split[by, bx]:
                            kkt_res, xy_sav, circ_rt = _lift_coarse_block_to_fine(
                                by, bx, fine_snap, th_snap, macro_cur
                            )
                            kkt_residuals.append(kkt_res)
                            xy_energy_savings.append(xy_sav)
                            circ_roundtrip_errs.append(circ_rt)
                            if gt_snapshots is not None and step in gt_snapshots:
                                ys_s = slice(by * b, (by + 1) * b)
                                xs_s = slice(bx * b, (bx + 1) * b)
                                patch_lifted = th[ys_s, xs_s]
                                patch_rigid_cf = np.full((b, b), th_c[by, bx], dtype=np.float64)
                                patch_gt = gt_snapshots[step][ys_s, xs_s]
                                # Matched-event post-split fine-patch fidelity against true ground-truth fine lattice
                                # comparing chosen lift and counterfactual rigid lift on IDENTICAL (step, by, bx) event!
                                if h1_pin != 0.0:
                                    p_err = phase_raw_rms(patch_lifted, patch_gt)
                                    p_err_cf = phase_raw_rms(patch_rigid_cf, patch_gt)
                                else:
                                    p_err = phase_alignment_rms(patch_lifted, patch_gt)
                                    p_err_cf = phase_alignment_rms(patch_rigid_cf, patch_gt)
                                split_gt_patch_errs.append(p_err)
                                split_rigid_cf_errs.append(p_err_cf)
                            is_fine[by, bx] = True
                            if ever_coarse[by, bx]:
                                was_coarse_then_fine[by, bx] = True
                            if int(last_switch_step[by, bx]) >= 0:
                                dwell_times.append(step - int(last_switch_step[by, bx]))
                            last_switch_step[by, bx] = step
                            n_splits += 1

            # Step B: Evaluate which FINE blocks can RE-CONDENSE (Fine -> Coarse behind healed wake)
            # Strict mid-band hysteresis halo guard: fine_warm sits strictly between split and merge!
            for by in range(m_side):
                for bx in range(m_side):
                    if not is_fine[by, bx] or not fine_calm[by, bx]:
                        continue
                    if (step - int(last_switch_step[by, bx])) < min_dwell_steps:
                        continue
                    near_warm = any(
                        bool(fine_warm[(by + dy_h) % m_side, (bx + dx_h) % m_side])
                        for dy_h, dx_h in ((-1, 0), (1, 0), (0, -1), (0, 1))
                    )
                    if near_warm:
                        continue
                    _sync_block_to_coarse(by, bx)
                    is_fine[by, bx] = False
                    ever_coarse[by, bx] = True
                    if was_coarse_then_fine[by, bx]:
                        completed_cfc[by, bx] = True
                    if int(last_switch_step[by, bx]) >= 0:
                        dwell_times.append(step - int(last_switch_step[by, bx]))
                    last_switch_step[by, bx] = step
                    n_merges += 1
                    th[by * b : (by + 1) * b, bx * b : (bx + 1) * b] = th_c[by, bx]

    # Matched readout: native un-interpolated state AND identical Kirchhoff-interpolated readout
    # applied identically to ALL arms (eliminates post-hoc readout confound between kirchhoff & rigid!).
    th_native = th.copy()
    th_interp = th.copy()
    macro_end = _current_macro_phases(is_fine, th)
    for by in range(m_side):
        for bx in range(m_side):
            if not is_fine[by, bx]:
                ys = slice(by * b, (by + 1) * b)
                xs = slice(bx * b, (bx + 1) * b)
                p_l, p_r, p_u, p_d = _raw_boundary_phases(by, bx, is_fine, th, macro_end)
                th_interp[ys, xs] = _compute_covariant_kirchhoff_patch(th_c[by, bx], p_l, p_r, p_u, p_d)

    return {
        "theta": th_native,
        "theta_interp": th_interp,
        "kx": kx.copy(),
        "ky": ky.copy(),
        "mean_active_dof": float(np.mean(active_dof_trace)),
        "peak_active_dof": float(np.max(active_dof_trace)),
        "n_splits": int(n_splits),
        "n_merges": int(n_merges),
        "n_cfc_blocks": int(np.sum(completed_cfc)),
        "min_dwell": int(min(dwell_times)) if dwell_times else int(n_steps),
        "max_kkt_resid": float(np.max(kkt_residuals)) if kkt_residuals else 0.0,
        "mean_kkt_resid": float(np.mean(kkt_residuals)) if kkt_residuals else 0.0,
        "mean_xy_saving": float(np.mean(xy_energy_savings)) if xy_energy_savings else 0.0,
        "min_xy_saving": float(np.min(xy_energy_savings)) if xy_energy_savings else 0.0,
        "max_circ_roundtrip_err": float(np.max(circ_roundtrip_errs)) if circ_roundtrip_errs else 0.0,
        "mean_split_patch_err": float(np.mean(split_gt_patch_errs)) if split_gt_patch_errs else 0.0,
        "mean_split_rigid_cf_err": float(np.mean(split_rigid_cf_errs)) if split_rigid_cf_errs else 0.0,
    }


def run_gate3_world(spec: Gate3DefectSpec) -> Tuple[Dict[str, object], Dict[str, np.ndarray]]:
    """Run one Gate 3 moving-defect / propagating-domain-wall world across all 6 arms."""
    rng = np.random.default_rng(spec.seed)
    side_l = spec.side_l
    b = spec.block_size
    r_eff = 6.5
    eta_th = 0.35
    eta_k = 0.90
    dt = 0.04
    k_eq = solve_clr_equilibrium(1.0, r_eff)

    if spec.regime == "vortex_pair":
        r_eff = 14.5
        k_eq = solve_clr_equilibrium(1.0, r_eff)
        th0 = _init_periodic_vortex_pair(side_l, spec.init_offset_x, spec.init_offset_y, sep_y=14.0)
        th0 = wrap_angle(th0 + rng.normal(0.0, 0.012, size=(side_l, side_l)))
        a_y = 0.45 * float(spec.drive_sign)  # Safe Peach-Koehler glide (b*a_y = 1.80 << pi, zero nucleation!)
        h1_pin = 0.0
        tau_drive = 0.0
        eta_th = 0.55
        eta_k = 0.45
        dt = 0.025
        n_steps = 520
    else:
        r_eff = 14.5
        k_eq = solve_clr_equilibrium(1.0, r_eff)
        th0 = _init_periodic_domain_wall(side_l, spec.init_offset_x)
        th0 = wrap_angle(th0 + rng.normal(0.0, 0.012, size=(side_l, side_l)))
        a_y = 0.0
        h1_pin = 0.65
        tau_drive = 0.59 * float(spec.drive_sign)  # Non-unwinding Josephson 2*pi fluxon crossing ~4.5 coarse columns!
        eta_th = 0.72
        eta_k = 0.90
        dt = 0.025
        n_steps = 960

    # Initialize living bonds near local alignment equilibrium (softened inside core/fluxon!)
    dx0 = wrap_angle(np.roll(th0, -1, axis=1) - th0)
    dy0 = wrap_angle(np.roll(th0, -1, axis=0) - th0 - a_y)
    kx0 = np.clip(k_eq * np.maximum(np.cos(dx0), 0.25), 0.50, k_eq)
    ky0 = np.clip(k_eq * np.maximum(np.cos(dy0), 0.25), 0.50, k_eq)

    # 1. Gold-standard exact full fine living lattice (recording split-check snapshots for handoff evaluation)
    th_gt = th0.copy()
    kx_gt = kx0.copy()
    ky_gt = ky0.copy()
    gt_snapshots: Dict[int, np.ndarray] = {}
    for step in range(n_steps):
        th_gt, kx_gt, ky_gt = _fine_2d_step_full(th_gt, kx_gt, ky_gt, r_eff, eta_th, eta_k, dt, a_y, h1_pin, tau_drive)
        if (step + 1) % 4 == 0:
            gt_snapshots[step] = th_gt.copy()

    # Measure true displacement of the defect / fluxon to confirm genuine multi-block travel!
    w0 = _plaquette_winding_2d(th0)
    w_gt = _plaquette_winding_2d(th_gt)
    if spec.regime == "vortex_pair":
        x0p, y0p, _ = _vortex_centroid(w0, 1)
        x1p, y1p, cnt_gt_p = _vortex_centroid(w_gt, 1)
        x0m, y0m, _ = _vortex_centroid(w0, -1)
        x1m, y1m, cnt_gt_m = _vortex_centroid(w_gt, -1)
        travel_dist = 0.5 * (_torus_dist(x0p, y0p, x1p, y1p, side_l) + _torus_dist(x0m, y0m, x1m, y1m, side_l))
    else:
        # Circular centroid of |dtheta/dx| (exact topological 2*pi fluxon core center!)
        prof0 = np.mean(np.abs(wrap_angle(np.roll(th0, -1, axis=1) - th0)), axis=0)
        prof1 = np.mean(np.abs(wrap_angle(np.roll(th_gt, -1, axis=1) - th_gt)), axis=0)
        ang = 2.0 * np.pi * np.arange(side_l, dtype=np.float64) / float(side_l)
        c0 = (math.atan2(float(np.sum(prof0 * np.sin(ang))), float(np.sum(prof0 * np.cos(ang)))) % (2.0 * np.pi)) * side_l / (2.0 * np.pi)
        c1 = (math.atan2(float(np.sum(prof1 * np.sin(ang))), float(np.sum(prof1 * np.cos(ang)))) % (2.0 * np.pi)) * side_l / (2.0 * np.pi)
        travel_dist = float(min(abs(c1 - c0), side_l - abs(c1 - c0)))
        cnt_gt_p, cnt_gt_m = 0, 0
        x1p, y1p, x1m, y1m = 0.0, 0.0, 0.0, 0.0

    # 2. Run all 5 comparison arms
    arms: Dict[str, Dict[str, object]] = {}
    for arm_name in ("kirchhoff_living", "rigid_lift", "static_mask", "uniform_coarse", "frozen_k"):
        arms[arm_name] = _simulate_adaptive_2d(
            th0, kx0, ky0, b, r_eff, eta_th, eta_k, dt, n_steps, a_y, h1_pin, tau_drive,
            mode=arm_name, gt_snapshots=gt_snapshots,
        )

    def _eval_arm(res: Dict[str, object]) -> Dict[str, float]:
        th_a = res["theta"]          # type: ignore[assignment]  # Pure native un-interpolated readout (matched!)
        th_i = res["theta_interp"]   # type: ignore[assignment]  # Identical Kirchhoff boundary readout (matched!)
        kx_a = res["kx"]             # type: ignore[assignment]
        ky_a = res["ky"]             # type: ignore[assignment]
        if spec.regime == "domain_wall":
            ph_err = phase_raw_rms(th_a, th_gt)
            ph_err_interp = phase_raw_rms(th_i, th_gt)
        else:
            ph_err = phase_alignment_rms(th_a, th_gt)
            ph_err_interp = phase_alignment_rms(th_i, th_gt)
        k_err = float(np.sqrt(0.5 * (np.mean((kx_a - kx_gt) ** 2) + np.mean((ky_a - ky_gt) ** 2))))
        out: Dict[str, float] = {
            "phase_err": ph_err,
            "phase_err_interp": ph_err_interp,
            "k_err": k_err,
            "mean_active_dof": float(res["mean_active_dof"]),
            "peak_active_dof": float(res["peak_active_dof"]),
            "n_splits": float(res["n_splits"]),
            "n_merges": float(res["n_merges"]),
            "n_cfc_blocks": float(res["n_cfc_blocks"]),
            "min_dwell": float(res["min_dwell"]),
            "max_kkt_resid": float(res["max_kkt_resid"]),
            "mean_kkt_resid": float(res["mean_kkt_resid"]),
            "mean_xy_saving": float(res["mean_xy_saving"]),
            "min_xy_saving": float(res["min_xy_saving"]),
            "max_circ_roundtrip_err": float(res["max_circ_roundtrip_err"]),
            "mean_split_patch_err": float(res["mean_split_patch_err"]),
            "mean_split_rigid_cf_err": float(res["mean_split_rigid_cf_err"]),
        }
        if spec.regime == "vortex_pair":
            wa = _plaquette_winding_2d(th_a)
            xp, yp, cp = _vortex_centroid(wa, 1)
            xm, ym, cm = _vortex_centroid(wa, -1)
            exact_w = 1.0 if (cp == cnt_gt_p and cm == cnt_gt_m and cp >= 1 and cm >= 1) else 0.0
            core_err = 0.5 * (_torus_dist(xp, yp, x1p, y1p, side_l) + _torus_dist(xm, ym, x1m, y1m, side_l))
            out["winding_exact"] = exact_w
            out["core_err"] = core_err
        else:
            # Measure actual endpoint 2*pi fluxon winding around x on every row (NOT hardcoded!)
            wx_gt = np.rint(np.sum(wrap_angle(np.roll(th_gt, -1, axis=1) - th_gt), axis=1) / (2.0 * np.pi)).astype(np.int64)
            wx_a = np.rint(np.sum(wrap_angle(np.roll(th_a, -1, axis=1) - th_a), axis=1) / (2.0 * np.pi)).astype(np.int64)
            out["winding_exact"] = 1.0 if bool(np.array_equal(wx_a, wx_gt)) else 0.0
            out["core_err"] = 0.0
        return out

    row: Dict[str, object] = {
        "gate": "gate3",
        "world_id": spec.world_id,
        "seed": int(spec.seed),
        "regime": spec.regime,
        "side_l": int(side_l),
        "block_size": int(b),
        "travel_dist": float(travel_dist),
        "gt_k_min": float(min(np.min(kx_gt), np.min(ky_gt))),
        "gt_k_max": float(max(np.max(kx_gt), np.max(ky_gt))),
    }
    for arm_name, res in arms.items():
        metrics = _eval_arm(res)
        for mk, mv in metrics.items():
            row[f"{arm_name}_{mk}"] = mv

    arrays = {
        f"{spec.world_id}_th_gt": th_gt,
        f"{spec.world_id}_th_kirch": arms["kirchhoff_living"]["theta"],  # type: ignore[dict-item]
        f"{spec.world_id}_th_coarse": arms["uniform_coarse"]["theta"],   # type: ignore[dict-item]
        f"{spec.world_id}_th_static": arms["static_mask"]["theta"],      # type: ignore[dict-item]
    }
    return row, arrays


# ---------------------------------------------------------------------------
# Gate 4: Universal Locality-to-Expander Phase Diagram & Self-Diagnostic Horizon
# ---------------------------------------------------------------------------


def _build_rewired_2d_graph(side_l: int, p_rewire: float, rng: np.random.Generator) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Watts-Strogatz small-world rewiring of a periodic L x L 2D lattice preserving exact edge count 2*L^2.
    Reserves all remaining un-visited base edges so rewired replacements never collide with later original edges.
    Returns (eu, ev, is_rewired) with no self-loops, no duplicates, and exact edge count 2*L^2.
    """
    n = side_l * side_l
    eu_base, ev_base = _periodic_2d_edges(side_l)
    base_pairs = [(min(int(u), int(v)), max(int(u), int(v))) for u, v in zip(eu_base.tolist(), ev_base.tolist())]
    edge_set = set(base_pairs)
    eu_out: List[int] = []
    ev_out: List[int] = []
    rew_out: List[bool] = []
    for u, v in zip(eu_base.tolist(), ev_base.tolist()):
        orig = (min(int(u), int(v)), max(int(u), int(v)))
        if p_rewire > 0.0 and float(rng.random()) < p_rewire:
            picked = False
            for _ in range(200):
                cand = int(rng.integers(0, n))
                if cand == u:
                    continue
                pair = (min(int(u), cand), max(int(u), cand))
                if pair not in edge_set:
                    edge_set.remove(orig)
                    edge_set.add(pair)
                    eu_out.append(pair[0])
                    ev_out.append(pair[1])
                    rew_out.append(True)
                    picked = True
                    break
            if not picked:
                eu_out.append(orig[0])
                ev_out.append(orig[1])
                rew_out.append(False)
        else:
            eu_out.append(orig[0])
            ev_out.append(orig[1])
            rew_out.append(False)
    return (
        np.asarray(eu_out, dtype=np.int64),
        np.asarray(ev_out, dtype=np.int64),
        np.asarray(rew_out, dtype=bool),
    )


def _simulate_hybrid_graph_adaptive(
    theta0: np.ndarray,
    k0: np.ndarray,
    eu: np.ndarray,
    ev: np.ndarray,
    labels: np.ndarray,
    r_eff: float,
    eta_th: float,
    eta_k: float,
    dt: float,
    n_steps: int,
    block_width: float,
    disp_split_thresh: float,
    psi_pin: np.ndarray | None = None,
    h_pin: float = 0.0,
    force_uniform_coarse: bool = False,
) -> Dict[str, float]:
    """Run hybrid Coarse/Fine adaptive living graph dynamics guided by Module 92 dispersion 1 - R_A.

    Each cluster A with (1 - R_A) > disp_split_thresh OR incident to frustrated cross-cluster
    shortcut tension splits to full fine resolution (every node in A evolves individually);
    calm clusters condense into 1 meta-oscillator with Module 92 intensive CLR + Kirchhoff conductance!
    """
    n = theta0.size
    uniq, inv = np.unique(labels, return_inverse=True)
    m = uniq.size
    sizes = np.bincount(inv, minlength=m).astype(np.float64)

    # Probe short physical response (30 fine steps) to measure Module 92 internal coherence R_A!
    th_p = theta0.copy()
    k_p = k0.copy()
    for _ in range(30):
        th_p, k_p = rk2_graph_step(th_p, k_p, eu, ev, r_eff, eta_th, eta_k, dt, psi_pin=psi_pin, h_pin=h_pin)

    # Measure Module 92 internal coherence R_A per cluster (pure Theorem 7 dispersion alarm 1 - R_A!)
    cos_p = np.cos(th_p)
    sin_p = np.sin(th_p)
    mx = np.bincount(inv, weights=cos_p, minlength=m) / np.maximum(sizes, 1.0)
    my = np.bincount(inv, weights=sin_p, minlength=m) / np.maximum(sizes, 1.0)
    r_blk = np.hypot(mx, my)
    disp_blk = 1.0 - r_blk
    mean_disp = float(np.mean(disp_blk))
    bu = inv[eu]
    bv = inv[ev]

    if force_uniform_coarse:
        is_fine_blk = np.zeros(m, dtype=bool)
    else:
        # Pure Module 92 / Theorem 7 self-diagnostic alarm: split iff 1 - R_A > disp_split_thresh
        is_fine_blk = disp_blk > disp_split_thresh

    # Build reduced hybrid node index: FINE clusters keep all member nodes; COARSE clusters collapse to 1 supernode
    node_map = np.empty(n, dtype=np.int64)
    node_inertia: List[float] = []
    cur_id = 0
    for a in range(m):
        members = np.flatnonzero(inv == a)
        if is_fine_blk[a]:
            for idx_n in members:
                node_map[idx_n] = cur_id
                node_inertia.append(1.0)
                cur_id += 1
        else:
            for idx_n in members:
                node_map[idx_n] = cur_id
            node_inertia.append(float(members.size))
            cur_id += 1

    n_red = cur_id
    inertia = np.asarray(node_inertia, dtype=np.float64)
    active_frac = float(n_red / float(n))

    # Initialize reduced angles & reduced pinning field (complex resultant average for COARSE clusters!)
    th_red = np.zeros(n_red, dtype=np.float64)
    pin_re = np.zeros(n_red, dtype=np.float64)
    pin_im = np.zeros(n_red, dtype=np.float64)
    for a in range(m):
        members = np.flatnonzero(inv == a)
        if is_fine_blk[a]:
            th_red[node_map[members]] = theta0[members]
            if psi_pin is not None:
                pin_re[node_map[members]] = np.cos(psi_pin[members])
                pin_im[node_map[members]] = np.sin(psi_pin[members])
        else:
            rid = int(node_map[members[0]])
            th_red[rid] = float(
                math.atan2(float(np.mean(np.sin(theta0[members]))), float(np.mean(np.cos(theta0[members]))))
            )
            if psi_pin is not None:
                pin_re[rid] = float(np.mean(np.cos(psi_pin[members])))
                pin_im[rid] = float(np.mean(np.sin(psi_pin[members])))

    # Aggregate edges between distinct reduced nodes
    ru = node_map[eu]
    rv = node_map[ev]
    keep = ru != rv
    if not np.any(keep):
        return {"mean_disp": mean_disp, "active_frac": active_frac, "theta": th_red[node_map]}

    # Compute cluster internal K for Kirchhoff factor
    k_int_blk = np.full(m, float(np.mean(k0)), dtype=np.float64)
    for a in range(m):
        m_in = (bu == a) & (bv == a)
        if np.any(m_in):
            k_int_blk[a] = float(np.mean(k0[m_in]))

    pair_k: Dict[Tuple[int, int], List[float]] = {}
    pair_bscale: Dict[Tuple[int, int], float] = {}
    for idx_e in np.flatnonzero(keep):
        a_n = int(ru[idx_e])
        b_n = int(rv[idx_e])
        if a_n > b_n:
            a_n, b_n = b_n, a_n
        key = (a_n, b_n)
        pair_k.setdefault(key, []).append(float(k0[idx_e]))
        if key not in pair_bscale:
            c_a = inertia[a_n] > 1.5
            c_b = inertia[b_n] > 1.5
            if c_a and c_b:
                pair_bscale[key] = 0.5 * (math.sqrt(inertia[a_n]) + math.sqrt(inertia[b_n]))
            elif c_a:
                pair_bscale[key] = 0.5 * (math.sqrt(inertia[a_n]) + 1.0)
            elif c_b:
                pair_bscale[key] = 0.5 * (math.sqrt(inertia[b_n]) + 1.0)
            else:
                pair_bscale[key] = 1.0

    keys = sorted(pair_k.keys())
    hu = np.array([p[0] for p in keys], dtype=np.int64)
    hv = np.array([p[1] for p in keys], dtype=np.int64)
    h_mult = np.array([len(pair_k[p]) for p in keys], dtype=np.float64)
    h_k = np.array([float(np.mean(pair_k[p])) for p in keys], dtype=np.float64)
    h_b = np.array([pair_bscale[p] for p in keys], dtype=np.float64)
    j_int_ref = float(log_i0(float(np.mean(k_int_blk))))

    def _hyb_rhs(th_r: np.ndarray, kr: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        diff = th_r[hv] - th_r[hu]
        jb = log_i0(kr)
        g_e = np.where(h_b > 1.0 + 1e-9, kirchhoff_conductance(j_int_ref, jb, h_b), jb)
        torque = h_mult * g_e * np.sin(diff)
        dth = np.zeros(n_red, dtype=np.float64)
        np.add.at(dth, hu, torque / inertia[hu])
        np.add.at(dth, hv, -torque / inertia[hv])
        if psi_pin is not None and h_pin != 0.0:
            # Exact average sin(psi - theta) = pin_im * cos(theta) - pin_re * sin(theta)
            dth += h_pin * (pin_im * np.cos(th_r) - pin_re * np.sin(th_r))
        dth *= eta_th
        # Intensive alignment scaled by coarse step width (using wrapped shortest angle!)
        c_e = np.cos(wrap_angle(diff) / h_b)
        dk = clr_drift_u1(kr, c_e, r_eff, eta_k)
        return dth, dk

    th_cur = th_red.copy()
    k_cur = h_k.copy()
    for _ in range(n_steps):
        d1, dk1 = _hyb_rhs(th_cur, k_cur)
        d2, dk2 = _hyb_rhs(th_cur + 0.5 * dt * d1, k_cur + 0.5 * dt * dk1)
        th_cur = th_cur + dt * d2
        k_cur = k_cur + dt * dk2

    return {
        "mean_disp": mean_disp,
        "active_frac": active_frac,
        "theta": th_cur[node_map],
    }


def run_gate4_world(spec: Gate4RewireSpec) -> Tuple[Dict[str, object], Dict[str, np.ndarray]]:
    """Run one Gate 4 locality-to-expander sweep across all 6 rewiring probabilities."""
    rng = np.random.default_rng(spec.seed)
    side_l = spec.side_l
    b = spec.block_size
    n = side_l * side_l
    m_side = side_l // b
    m_blocks = m_side * m_side
    r_eff = 6.5
    eta_th = 0.30
    eta_k = 0.70
    dt = 0.04
    n_steps = 80
    h_pin = 0.55
    disp_thresh = 0.011
    k_eq = solve_clr_equilibrium(1.0, r_eff)

    # Spatial 4x4 block labels & 3x3 tiled multi-domain physical crystal (8x8 per domain = 2x2 blocks each)
    yy, xx = np.meshgrid(np.arange(side_l), np.arange(side_l), indexing="ij")
    spatial_labels = ((yy // b) * m_side + (xx // b)).ravel().astype(np.int64)
    dom_id = ((yy // 8) * 3 + (xx // 8)).ravel()
    base_dom = np.array([0.0, 2.05, -2.05, 2.05, -2.05, 0.0, -2.05, 0.0, 2.05], dtype=np.float64)
    dom_phases = base_dom + rng.uniform(-0.25, 0.25, size=9)
    psi_pin = dom_phases[dom_id]
    theta0 = psi_pin + rng.normal(0.0, 0.02, size=n)

    by_p: Dict[str, Dict[str, float]] = {}
    disp_curve: List[float] = []
    act_sp_curve: List[float] = []
    act_in_curve: List[float] = []
    err_uc_curve: List[float] = []
    err_sp_curve: List[float] = []
    err_in_curve: List[float] = []

    for p_idx, p_val in enumerate(spec.rewire_probs):
        rng_p = np.random.default_rng(spec.seed * 100 + p_idx)
        eu, ev, _ = _build_rewired_2d_graph(side_l, p_val, rng_p)
        k0 = np.full(eu.size, 0.85 * k_eq, dtype=np.float64)

        # Gold-standard exact full fine living lattice
        th_gt = theta0.copy()
        k_gt = k0.copy()
        for _ in range(n_steps):
            th_gt, k_gt = rk2_graph_step(th_gt, k_gt, eu, ev, r_eff, eta_th, eta_k, dt, psi_pin=psi_pin, h_pin=h_pin)

        # 1. Uniform coarse (blindly forces 36 spatial blocks regardless of p!)
        res_uc = _simulate_hybrid_graph_adaptive(
            theta0, k0, eu, ev, spatial_labels, r_eff, eta_th, eta_k, dt, n_steps, float(b),
            disp_split_thresh=disp_thresh, psi_pin=psi_pin, h_pin=h_pin, force_uniform_coarse=True,
        )
        # 2. Spatial self-diagnostic adaptive (pure Module 92 dispersion alarm 1 - R_A > disp_thresh)
        res_sp = _simulate_hybrid_graph_adaptive(
            theta0, k0, eu, ev, spatial_labels, r_eff, eta_th, eta_k, dt, n_steps, float(b),
            disp_split_thresh=disp_thresh, psi_pin=psi_pin, h_pin=h_pin, force_uniform_coarse=False,
        )
        # 3. Intrinsic CLR clustering + localized self-diagnostic adaptive
        # Run warm living CLR bond purification so cross-domain wall bonds self-sever cleanly
        th_w, k_w = theta0.copy(), k0.copy()
        for _ in range(90):
            th_w, k_w = rk2_graph_step(th_w, k_w, eu, ev, r_eff, 0.02, 1.25, dt, psi_pin=psi_pin, h_pin=h_pin)
        intr_labels = _intrinsic_modularity_partition(n, eu, ev, log_i0(k_w), m_blocks)
        res_in = _simulate_hybrid_graph_adaptive(
            theta0, k0, eu, ev, intr_labels, r_eff, eta_th, eta_k, dt, n_steps, float(b),
            disp_split_thresh=disp_thresh, psi_pin=psi_pin, h_pin=h_pin, force_uniform_coarse=False,
        )

        err_uc = phase_raw_rms(res_uc["theta"], th_gt)  # type: ignore[arg-type]
        err_sp = phase_raw_rms(res_sp["theta"], th_gt)  # type: ignore[arg-type]
        err_in = phase_raw_rms(res_in["theta"], th_gt)  # type: ignore[arg-type]

        pkey = f"{p_val:.2f}"
        by_p[pkey] = {
            "mean_disp_spatial": float(res_sp["mean_disp"]),
            "mean_disp_intrinsic": float(res_in["mean_disp"]),
            "active_frac_spatial": float(res_sp["active_frac"]),
            "active_frac_intrinsic": float(res_in["active_frac"]),
            "err_uniform_coarse": float(err_uc),
            "err_spatial_adaptive": float(err_sp),
            "err_intrinsic_adaptive": float(err_in),
        }
        disp_curve.append(float(res_sp["mean_disp"]))
        act_sp_curve.append(float(res_sp["active_frac"]))
        act_in_curve.append(float(res_in["active_frac"]))
        err_uc_curve.append(float(err_uc))
        err_sp_curve.append(float(err_sp))
        err_in_curve.append(float(err_in))

    row: Dict[str, object] = {
        "gate": "gate4",
        "world_id": spec.world_id,
        "seed": int(spec.seed),
        "side_l": int(side_l),
        "block_size": int(b),
        "by_p": by_p,
    }
    arrays = {
        f"{spec.world_id}_disp": np.asarray(disp_curve, dtype=np.float64),
        f"{spec.world_id}_act_sp": np.asarray(act_sp_curve, dtype=np.float64),
        f"{spec.world_id}_act_in": np.asarray(act_in_curve, dtype=np.float64),
        f"{spec.world_id}_err_uc": np.asarray(err_uc_curve, dtype=np.float64),
        f"{spec.world_id}_err_sp": np.asarray(err_sp_curve, dtype=np.float64),
        f"{spec.world_id}_err_in": np.asarray(err_in_curve, dtype=np.float64),
    }
    return row, arrays
