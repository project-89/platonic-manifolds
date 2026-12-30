"""Pure-physics inertial living CliffordCLR multiscale wave & handoff engine for Experiment MS-2.

Zero neural networks, zero backpropagation, zero trained weights. All dynamics evolve strictly
under the second-order inertial U(1) lattice + unified alignment-coupled CliffordCLR law:
    d(theta)/dt = v
    m * d(v)/dt + gamma * v = F_el(theta, K) - h1 * sin(theta) + tau_drive
    d(K_e)/dt = eta_k * (c_e * R_1(K_e) - 2 * K_e / r_eff)
integrated via a 2nd-order exponential-damping Velocity-Verlet Strang + midpoint CLR scheme
(exact symplectic and time-reversible in the undamped frozen Hamiltonian limit)
with exact Newton's 3rd law momentum conservation across all mixed Coarse/Fine Kirchhoff seams.
"""
from __future__ import annotations

import math
from typing import Any, Dict, List, Optional, Tuple
import numpy as np
from scipy.special import i0e, i1e

from experiments.multiscale_living_coupling.inertial_wave_handoff.worlds import (
    DOMAIN_GATE2B_ISO,
    DOMAIN_SIM_INIT,
    rng_stream,
)

# ---------------------------------------------------------------------------
# 1. Exact CliffordCLR & Discrete 2D Lagrange-Kirchhoff Primitives
# ---------------------------------------------------------------------------


def wrap_angle(x: Any) -> Any:
    """Principal-branch angle wrap into (-pi, pi]."""
    return (x + math.pi) % (2.0 * math.pi) - math.pi


def log_i0(k: Any) -> Any:
    """Exact log I_0(k) using exponentially scaled Bessel i0e for overflow-free precision."""
    arr = np.asarray(k, dtype=np.float64)
    ak = np.abs(arr)
    out = np.log(np.maximum(i0e(ak), 1e-300)) + ak
    if np.ndim(k) == 0:
        return float(out)
    return out


def bessel_r1(k: Any) -> Any:
    """Exact U(1) Bessel alignment function R_1(k) = I_1(k) / I_0(k)."""
    arr = np.asarray(k, dtype=np.float64)
    ak = np.abs(arr)
    out = np.sign(arr) * (i1e(ak) / np.maximum(i0e(ak), 1e-300))
    if np.ndim(k) == 0:
        return float(out)
    return out


def clr_drift_u1(k: Any, c: Any, r_eff: float, eta_k: float) -> Any:
    """Unified alignment-coupled CliffordCLR drift: eta_k * (c * R_1(k) - 2 * k / r_eff)."""
    return eta_k * (c * bessel_r1(k) - (2.0 / r_eff) * k)


def find_u1_clr_equilibrium(r_eff: float, c: float = 1.0) -> float:
    """Unique positive equilibrium K_* > 0 solving c * R_1(K_*) = 2 * K_* / r_eff (for c*r_eff > 4)."""
    if c * r_eff <= 4.0:
        return 0.0
    lo, hi = 1e-6, max(1.0, 0.5 * c * r_eff + 2.0)
    while c * bessel_r1(hi) > 2.0 * hi / r_eff:
        hi *= 2.0
    for _ in range(90):
        mid = 0.5 * (lo + hi)
        if c * bessel_r1(mid) > 2.0 * mid / r_eff:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


def kirchhoff_conductance(j_int: Any, j_bar: Any, b_eff: float) -> Any:
    """Module 92 Kirchhoff series conductance: 1 / ((b_eff - 1) / j_int + 1 / j_bar)."""
    ji = np.maximum(j_int, 1e-12)
    jb = np.maximum(j_bar, 1e-12)
    return 1.0 / ((b_eff - 1.0) / ji + 1.0 / jb)


def _build_kirchhoff_2d_lift_operator(b: int) -> Tuple[np.ndarray, np.ndarray]:
    """Precompute exact arithmetic-zero-mode-conserving 2D discrete Dirichlet harmonic lift.

    For an interior b x b patch with 4*b raw boundary values (left, right, up, down):
    minimizes quadratic Dirichlet energy subject to mean(u) == 0 via exact KKT linear system.
    """
    n = b * b
    A = np.zeros((n, n), dtype=np.float64)
    B = np.zeros((n, 4 * b), dtype=np.float64)
    for iy in range(b):
        for ix in range(b):
            idx = iy * b + ix
            A[idx, idx] = 4.0
            if ix > 0:
                A[idx, iy * b + (ix - 1)] = -1.0
            else:
                B[idx, iy] += 1.0
            if ix < b - 1:
                A[idx, iy * b + (ix + 1)] = -1.0
            else:
                B[idx, b + iy] += 1.0
            if iy > 0:
                A[idx, (iy - 1) * b + ix] = -1.0
            else:
                B[idx, 2 * b + ix] += 1.0
            if iy < b - 1:
                A[idx, (iy + 1) * b + ix] = -1.0
            else:
                B[idx, 3 * b + ix] += 1.0
    a_inv = np.linalg.inv(A)
    lift_op = a_inv @ B
    ones = np.ones(n, dtype=np.float64)
    z_raw = a_inv @ ones
    zero_mode = z_raw / float(np.mean(z_raw))
    return lift_op, zero_mode


_LIFT_OP_B4, _LIFT_ZERO_B4 = _build_kirchhoff_2d_lift_operator(4)


def _exp_damp_coeffs(gamma: float, mass: float, h: float) -> Tuple[float, float]:
    """Exact exponential half-kick coefficients for m dv/dt + gamma v = F over interval h."""
    if gamma <= 0.0:
        return 1.0, h / mass
    x = (gamma / mass) * h
    c1 = math.exp(-x)
    c2 = -math.expm1(-x) / gamma
    return c1, c2


def _plaquette_winding_2d(th: np.ndarray, a_y: float = 0.0) -> np.ndarray:
    """Gauge-covariant discrete plaquette winding numbers (integer in {-1, 0, +1}) on L x L torus."""
    th_rx = np.roll(th, -1, axis=1)
    th_dy = np.roll(th, -1, axis=0)
    th_dr = np.roll(th_dy, -1, axis=1)
    d1 = wrap_angle(th_rx - th)
    d2 = wrap_angle(th_dr - th_rx - a_y)
    d3 = wrap_angle(th_dy - th_dr)
    d4 = wrap_angle(th - th_dy + a_y)
    s = d1 + d2 + d3 + d4
    return np.rint(s / (2.0 * math.pi)).astype(np.int64)


def _highk_fft_energy(
    e_th: np.ndarray, e_v: np.ndarray, j_ref: float, mass: float, block_b: int
) -> float:
    """Parseval-normalized high-wavenumber (sub-block Nyquist band max(|kx|,|ky|) > pi/b)
    mechanical ripple energy of the difference field (e_th, e_v) on the L x L periodic torus."""
    side_l = e_th.shape[0]
    n_tot = float(side_l * side_l)
    ft_th = np.fft.fft2(e_th)
    ft_v = np.fft.fft2(e_v)
    freqs = 2.0 * math.pi * np.fft.fftfreq(side_l)
    ky_g, kx_g = np.meshgrid(freqs, freqs, indexing="ij")
    k_cut = math.pi / float(block_b)
    mask = (np.abs(kx_g) > k_cut + 1e-12) | (np.abs(ky_g) > k_cut + 1e-12)
    eig_lap = (2.0 - 2.0 * np.cos(kx_g)) + (2.0 - 2.0 * np.cos(ky_g))
    e_kin_hk = 0.5 * mass * float(np.sum(np.abs(ft_v[mask]) ** 2)) / n_tot
    e_pot_hk = 0.5 * j_ref * float(np.sum(eig_lap[mask] * (np.abs(ft_th[mask]) ** 2))) / n_tot
    return e_kin_hk + e_pot_hk


def _total_diff_wave_energy(
    e_th: np.ndarray,
    e_v: np.ndarray,
    kx_gt: np.ndarray,
    ky_gt: np.ndarray,
    mass: float,
) -> float:
    """Exact mechanical Hamiltonian wave energy of difference field (e_th, e_v) on live GT bonds."""
    e_kin = 0.5 * mass * float(np.sum(e_v * e_v))
    dx = wrap_angle(np.roll(e_th, -1, axis=1) - e_th)
    dy = wrap_angle(np.roll(e_th, -1, axis=0) - e_th)
    jx = log_i0(kx_gt)
    jy = log_i0(ky_gt)
    e_pot = 0.5 * float(np.sum(jx * dx * dx) + np.sum(jy * dy * dy))
    return e_kin + e_pot


def _far_field_mask_from_center(side_l: int, cy: float, cx: float, radius: float) -> np.ndarray:
    """Boolean mask of quiet far-field sites at periodic Euclidean distance >= radius from (cy, cx)."""
    yy, xx = np.meshgrid(np.arange(side_l, dtype=np.float64), np.arange(side_l, dtype=np.float64), indexing="ij")
    dy = (yy - cy + 0.5 * side_l) % side_l - 0.5 * side_l
    dx = (xx - cx + 0.5 * side_l) % side_l - 0.5 * side_l
    return (dx * dx + dy * dy) >= (radius * radius)


def _far_field_mask_x(side_l: int, x_center: float, radius: float) -> np.ndarray:
    """Boolean mask of quiet far-field sites at periodic |x - x_center| >= radius (for fluxon stripes)."""
    xx = np.arange(side_l, dtype=np.float64)[None, :]
    dx = np.abs((xx - x_center + 0.5 * side_l) % side_l - 0.5 * side_l)
    return np.broadcast_to(dx >= radius, (side_l, side_l)).copy()


# ---------------------------------------------------------------------------
# 2. Gate 1: Formal Spot Witnesses (All 10 Lean Laws) + Autonomous Inertial Living ODE
# ---------------------------------------------------------------------------


def run_gate1_spot_panel() -> Dict[str, Any]:
    """Numerical witnesses for all 10 machine-checked Lean 4 theorems in InertialWaveHandoff.lean."""
    # Law 1: Exact inertial living free-capital Lyapunov balance (elastic cancellation)
    rng = np.random.default_rng(4100999)
    n = 12
    th = rng.uniform(-math.pi, math.pi, size=n)
    v = rng.normal(0.0, 0.7, size=n)
    k = rng.uniform(0.8, 3.2, size=n)
    m, gamma, eta, r_eff = 1.3, 0.35, 0.40, 12.0
    dth = np.roll(th, -1) - th
    j = log_i0(k)
    r1 = bessel_r1(k)
    f_el = j * np.sin(dth) - np.roll(j * np.sin(dth), 1)
    dv = (f_el - gamma * v) / m
    g_clr = r1 * np.cos(dth) - 2.0 * k / r_eff
    dk = eta * g_clr
    # 4th-order central finite-difference check of dL/dt vs exact Lyapunov formula (~1e-12 precision)
    eps = 1e-4

    def _L_val(s: float) -> float:
        th_ = th + s * v
        v_ = v + s * dv
        k_ = k + s * dk
        d_ = np.roll(th_, -1) - th_
        F_ = float(np.sum(log_i0(k_) * np.cos(d_) - (k_ * k_) / r_eff))
        T_ = 0.5 * m * float(np.sum(v_ * v_))
        return F_ - T_

    dL_fd = (-_L_val(2.0 * eps) + 8.0 * _L_val(eps) - 8.0 * _L_val(-eps) + _L_val(-2.0 * eps)) / (12.0 * eps)
    dL_exact = gamma * float(np.sum(v * v)) + eta * float(np.sum(g_clr * g_clr))
    law1_lyap_err = abs(dL_fd - dL_exact)

    # Law 2: Exact block momentum conservation & orthogonal kinetic Pythagorean split
    v_blk = np.array([0.4, -0.3, 1.1, 0.6, -0.2, 0.8, 0.1, -0.5], dtype=np.float64)
    v_mean = float(np.mean(v_blk))
    law2_mom_err = abs(float(np.sum(m * v_blk)) - (len(v_blk) * m) * v_mean)
    law2_pyth_err = abs(
        0.5 * m * float(np.sum(v_blk * v_blk))
        - (0.5 * len(v_blk) * m * v_mean * v_mean + 0.5 * m * float(np.sum((v_blk - v_mean) ** 2)))
    )

    # Law 3: Real 2D Kirchhoff harmonic BVP reconstruction on a linear travelling-wave ramp
    b = 4
    K_stiff, m_r, gx_sl, gy_sl, sx_sl, sy_sl = 2.5, 1.0, 0.25, -0.15, -0.30, 0.18
    Th0, V0 = 0.42, -0.27
    x_c = np.arange(b, dtype=np.float64) - 0.5 * (b - 1.0)
    sum_sq_err = abs(float(np.sum(x_c * x_c)) - b * (b * b - 1.0) / 12.0)
    yy_r, xx_r = np.meshgrid(x_c, x_c, indexing="ij")
    th_true_2d = Th0 + gx_sl * xx_r + gy_sl * yy_r
    v_true_2d = V0 + sx_sl * xx_r + sy_sl * yy_r
    # Supply ONLY coarse mean (Th0, V0) + exterior 4-face boundary samples at distance +/- (b+1)/2
    off_e = 0.5 * (b + 1.0)
    bdry_th = np.concatenate([
        wrap_angle((Th0 - gx_sl * off_e + gy_sl * x_c) - Th0),
        wrap_angle((Th0 + gx_sl * off_e + gy_sl * x_c) - Th0),
        wrap_angle((Th0 + gx_sl * x_c - gy_sl * off_e) - Th0),
        wrap_angle((Th0 + gx_sl * x_c + gy_sl * off_e) - Th0),
    ])
    bdry_v = np.concatenate([
        (V0 - sx_sl * off_e + sy_sl * x_c) - V0,
        (V0 + sx_sl * off_e + sy_sl * x_c) - V0,
        (V0 + sx_sl * x_c - sy_sl * off_e) - V0,
        (V0 + sx_sl * x_c + sy_sl * off_e) - V0,
    ])
    rh_th = _LIFT_OP_B4 @ bdry_th
    rec_th = Th0 + (rh_th - float(np.mean(rh_th)) * _LIFT_ZERO_B4).reshape(b, b)
    rh_v = _LIFT_OP_B4 @ bdry_v
    rec_v = V0 + (rh_v - float(np.mean(rh_v)) * _LIFT_ZERO_B4).reshape(b, b)
    rig_th = np.full((b, b), Th0, dtype=np.float64)
    rig_v = np.full((b, b), V0, dtype=np.float64)

    def _ramp_err_energy(p_th: np.ndarray, p_v: np.ndarray) -> float:
        et = p_th - th_true_2d
        ev = p_v - v_true_2d
        ex = 0.5 * K_stiff * float(np.sum((et[:, 1:] - et[:, :-1]) ** 2) + np.sum((et[1:, :] - et[:-1, :]) ** 2))
        ek = 0.5 * m_r * float(np.sum(ev * ev))
        return ex + ek

    e_kirch_full = _ramp_err_energy(rec_th, rec_v)
    e_kirch_kn = _ramp_err_energy(rec_th, rig_v)
    e_rigid = _ramp_err_energy(rig_th, rig_v)
    law3_rec_max_err = float(max(np.max(np.abs(rec_th - th_true_2d)), np.max(np.abs(rec_v - v_true_2d))))
    law3_hierarchy_ok = (e_kirch_full <= 1e-26) and (e_kirch_full < e_kirch_kn < e_rigid)

    # Law 4: Exact underdamped solution, energy balance & kappa-independent half-period envelope
    m4, kap4, gam4, q0 = 1.0, 4.0, 0.16, 1.25
    alpha4 = gam4 / (2.0 * m4)
    omega4 = math.sqrt(kap4 / m4 - alpha4 * alpha4)
    t_3 = 3.0 * math.pi / omega4
    q_t3 = math.exp(-alpha4 * t_3) * (q0 * math.cos(omega4 * t_3) + (alpha4 * q0 / omega4) * math.sin(omega4 * t_3))
    law4_env_err = abs(abs(q_t3) - math.exp(-alpha4 * t_3) * abs(q0))

    # Law 5: Non-tautological dynamical integration comparing parabolic high-k erasure vs underdamped persistence
    kap_slow, kap_stair, gam5, t5 = 1.0, 9.0, 0.20, 1.5
    n_dyn = 1500
    dt5 = t5 / float(n_dyn)
    # 5a. Parabolic dynamics dq/dt = -(kap / gam) q integrated by 4th-order Runge-Kutta
    def _rk4_para(kap: float) -> float:
        q = 1.0
        lam = -kap / gam5
        for _ in range(n_dyn):
            k1 = lam * q
            k2 = lam * (q + 0.5 * dt5 * k1)
            k3 = lam * (q + 0.5 * dt5 * k2)
            k4 = lam * (q + dt5 * k3)
            q += (dt5 / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)
        return abs(q)

    # 5b. Underdamped inertial dynamics m q'' + gam q' + kap q = 0 integrated by exponential Strang
    # Measure instantaneous energy-equivalent amplitude sqrt(q^2 + (v/omega_0)^2) at t = t5
    def _strang_under_env(kap: float) -> float:
        q, v = 1.0, 0.0
        c1_5, c2_5 = _exp_damp_coeffs(gam5, m4, 0.5 * dt5)
        w0 = math.sqrt(kap / m4)
        for _ in range(n_dyn):
            vh = c1_5 * v + c2_5 * (-kap * q)
            q = q + dt5 * vh
            v = c1_5 * vh + c2_5 * (-kap * q)
        return math.hypot(q, v / w0)

    law5_para_erasure = _rk4_para(kap_stair) / max(_rk4_para(kap_slow), 1e-300)
    law5_under_ratio = _strang_under_env(kap_stair) / max(_strang_under_env(kap_slow), 1e-300)

    # Law 6: Living CliffordCLR ripple bond-bruising law (strict quadratic lower bound vs frozen 0)
    k_star = find_u1_clr_equilibrium(14.5, c=1.0)
    delta6 = 0.35
    drift_living = clr_drift_u1(k_star, math.cos(delta6), 14.5, 0.28)
    drift_bound = -(2.0 * 0.28 / (math.pi ** 2)) * (delta6 ** 2) * bessel_r1(k_star)
    drift_frozen = clr_drift_u1(k_star, math.cos(delta6), 14.5, 0.0)
    law6_bruising_margin = float(drift_bound - drift_living)  # >= 0 since drift_living <= drift_bound < 0

    # Law 7: Symplectic Coarse/Fine interface Newton's 3rd law momentum conservation
    f_if = np.array([0.31, -0.18, 0.44, -0.09], dtype=np.float64)
    mc = m4 * (b * b)
    dVc = float(np.sum(f_if)) / mc
    dvf = -f_if / m4
    law7_mom_balance_err = abs(mc * dVc + float(np.sum(m4 * dvf)))

    # Law 8: Inertial joint phase-and-velocity merge defect
    u_rot = np.stack([np.cos(np.array([0.1, 0.1, 0.1, 0.1])), np.sin(np.array([0.1, 0.1, 0.1, 0.1]))], axis=1)
    R_eq = float(np.linalg.norm(np.mean(u_rot, axis=0)))
    v_nonunif = np.array([0.5, -0.5, 0.5, -0.5], dtype=np.float64)
    D_pure_vel = K_stiff * (1.0 - R_eq) + 0.5 * m4 * float(np.var(v_nonunif))
    law8_pure_vel_defect = D_pure_vel  # strictly > 0 even when R_S == 1!

    # Law 9: Kirchhoff strict quadratic & nonlinear XY radiation reservoir gap
    Delta9 = 1.1
    quad_gap = (K_stiff / 2.0) * (Delta9 ** 2) - (K_stiff / (2.0 * b)) * (Delta9 ** 2)
    quad_exact = ((b - 1.0) / b) * (K_stiff / 2.0) * (Delta9 ** 2)
    xy_gap = (1.0 - math.cos(Delta9)) - b * (1.0 - math.cos(Delta9 / b))
    law9_quad_err = abs(quad_gap - quad_exact)

    # Law 10: Module 92 Kirchhoff conductance + Maxwell timescale ordering
    g_mod92 = float(kirchhoff_conductance(2.4, 2.4, float(b)))
    law10_kirch_err = abs(g_mod92 - 2.4 / float(b))
    # Maxwell hierarchy parameters matching Lean Theorem 10 hypotheses
    Kblk, Mblk, r_m, T_s, alpha_m, eta_m = 4, 8, 12.0, 0.12, 1.0, 0.05
    ks_m = find_u1_clr_equilibrium(r_m, c=1.0)
    r0_ks = bessel_r1(ks_m)
    r0p = 1.0 - r0_ks * r0_ks - r0_ks / ks_m
    lam_bond = eta_m * (2.0 / r_m - r0p)
    lam_wall = 2.0 * eta_m / r_m
    lam_angle = 8.0 * alpha_m * T_s / float(Kblk * Mblk)
    lam_in_u = alpha_m * (float(Mblk) * ks_m - 4.0 * T_s / float(Kblk * Mblk))
    lam_in_s = alpha_m * (float(Mblk) * ks_m)
    law10_maxwell_ordered = (0.0 < lam_bond < lam_wall < lam_angle < lam_in_u < lam_in_s)

    return {
        "world_id": "g1_spot_panel",
        "gate": "gate1_spot",
        "law1_lyap_err": float(law1_lyap_err),
        "law2_mom_err": float(law2_mom_err),
        "law2_pyth_err": float(law2_pyth_err),
        "law3_sum_sq_err": float(sum_sq_err),
        "law3_rec_max_err": float(law3_rec_max_err),
        "law3_hierarchy_ok": bool(law3_hierarchy_ok),
        "law3_e_kirch_full": float(e_kirch_full),
        "law3_e_kirch_kn": float(e_kirch_kn),
        "law3_e_rigid": float(e_rigid),
        "law4_env_err": float(law4_env_err),
        "law5_para_erasure": float(law5_para_erasure),
        "law5_under_ratio": float(law5_under_ratio),
        "law6_drift_living": float(drift_living),
        "law6_bruising_margin": float(law6_bruising_margin),
        "law6_drift_frozen": float(drift_frozen),
        "law7_mom_balance_err": float(law7_mom_balance_err),
        "law8_pure_vel_defect": float(law8_pure_vel_defect),
        "law9_quad_err": float(law9_quad_err),
        "law9_xy_gap": float(xy_gap),
        "law10_kirch_err": float(law10_kirch_err),
        "law10_maxwell_ordered": bool(law10_maxwell_ordered),
    }


def _run_ring_inertial_ode(
    th0: np.ndarray,
    v0: np.ndarray,
    k0: np.ndarray,
    mass: float,
    gamma: float,
    eta_k: float,
    r_eff: float,
    dt: float,
    n_steps: int,
) -> Dict[str, Any]:
    """Autonomous 1D ring inertial living CliffordCLR ODE integrated by 2nd-order exponential Strang."""
    th = th0.copy()
    v = v0.copy()
    k = k0.copy()
    c1, c2 = _exp_damp_coeffs(gamma, mass, 0.5 * dt)

    def _force(th_: np.ndarray, k_: np.ndarray) -> np.ndarray:
        d = np.roll(th_, -1) - th_
        t = log_i0(k_) * np.sin(d)
        return t - np.roll(t, 1)

    def _L_and_F(th_: np.ndarray, v_: np.ndarray, k_: np.ndarray) -> Tuple[float, float, float]:
        d = np.roll(th_, -1) - th_
        F = float(np.sum(log_i0(k_) * np.cos(d) - (k_ * k_) / r_eff))
        T = 0.5 * mass * float(np.sum(v_ * v_))
        return F - T, F, T

    def _diss_rate(th_: np.ndarray, v_: np.ndarray, k_: np.ndarray) -> float:
        d = np.roll(th_, -1) - th_
        g = bessel_r1(k_) * np.cos(d) - (2.0 / r_eff) * k_
        return gamma * float(np.sum(v_ * v_)) + eta_k * float(np.sum(g * g))

    L_prev, F_prev, _ = _L_and_F(th, v, k)
    L0 = L_prev
    mom0 = mass * float(np.sum(v))
    max_mom_drift = 0.0
    max_ham_drift = 0.0
    min_dL = float("inf")
    k_min = float(np.min(k))
    f_neg_steps = 0
    f_pos_steps = 0
    diss_int = 0.0
    d_prev = _diss_rate(th, v, k)
    f_cur = _force(th, k)

    for _ in range(n_steps):
        v_half = c1 * v + c2 * f_cur
        th_new = th + dt * v_half
        if eta_k > 0.0:
            th_mid = 0.5 * (th + th_new)
            d_mid = np.roll(th_mid, -1) - th_mid
            c_mid = np.cos(d_mid)
            k_mid = k + 0.5 * dt * clr_drift_u1(k, c_mid, r_eff, eta_k)
            k_new = k + dt * clr_drift_u1(k_mid, c_mid, r_eff, eta_k)
        else:
            k_new = k
        f_new = _force(th_new, k_new)
        v_new = c1 * v_half + c2 * f_new
        th, v, k, f_cur = th_new, v_new, k_new, f_new

        L_cur, F_cur, _ = _L_and_F(th, v, k)
        dL = L_cur - L_prev
        dF = F_cur - F_prev
        if dL < min_dL:
            min_dL = dL
        if dF < -1e-9:
            f_neg_steps += 1
        elif dF > 1e-9:
            f_pos_steps += 1
        d_cur = _diss_rate(th, v, k)
        diss_int += 0.5 * dt * (d_prev + d_cur)
        d_prev = d_cur
        L_prev, F_prev = L_cur, F_cur
        k_min = min(k_min, float(np.min(k)))
        max_mom_drift = max(max_mom_drift, abs(mass * float(np.sum(v)) - mom0))
        max_ham_drift = max(max_ham_drift, abs(L_cur - L0))

    bal_err = abs((L_prev - L0) - diss_int)
    return {
        "th": th,
        "v": v,
        "k": k,
        "min_dL": float(min_dL),
        "k_min": float(k_min),
        "bal_err": float(bal_err),
        "max_mom_drift": float(max_mom_drift),
        "max_ham_drift": float(max_ham_drift),
        "f_neg_steps": int(f_neg_steps),
        "f_pos_steps": int(f_pos_steps),
        "dL_total": float(L_prev - L0),
    }


def run_gate1_ode_world(world: Dict[str, Any]) -> Dict[str, Any]:
    """Autonomous inertial living ODE checks: symplectic Hamiltonian limit + living Lyapunov ascent."""
    rng = rng_stream(int(world["seed"]), DOMAIN_SIM_INIT)
    n = int(world["n_osc"])
    mass = float(world["mass"])
    gamma = float(world["gamma"])
    eta_k = float(world["eta_k"])
    r_eff = float(world["r_eff"])
    dt = float(world["dt"])
    n_steps = int(world["n_steps"])

    th0 = rng.uniform(-0.9, 0.9, size=n)
    v0 = rng.normal(0.0, 0.75, size=n)
    v0 -= float(np.mean(v0))
    k0 = rng.uniform(1.0, 2.8, size=n)

    # 1. Undamped frozen symplectic limit (gamma = 0, eta_k = 0)
    symp_1 = _run_ring_inertial_ode(th0, v0, k0, mass, 0.0, 0.0, r_eff, dt, n_steps)
    symp_2 = _run_ring_inertial_ode(th0, v0, k0, mass, 0.0, 0.0, r_eff, 0.5 * dt, 2 * n_steps)
    symp_4 = _run_ring_inertial_ode(th0, v0, k0, mass, 0.0, 0.0, r_eff, 0.25 * dt, 4 * n_steps)
    e12_s = float(np.sqrt(np.mean((symp_1["th"] - symp_2["th"]) ** 2 + (symp_1["v"] - symp_2["v"]) ** 2)))
    e24_s = float(np.sqrt(np.mean((symp_2["th"] - symp_4["th"]) ** 2 + (symp_2["v"] - symp_4["v"]) ** 2)))
    symp_refine_ratio = e24_s / max(e12_s, 1e-15)

    # 2. Damped living CliffordCLR ascent (gamma > 0, eta_k > 0) + refinement + exact replay
    liv_1 = _run_ring_inertial_ode(th0, v0, k0, mass, gamma, eta_k, r_eff, dt, n_steps)
    liv_2 = _run_ring_inertial_ode(th0, v0, k0, mass, gamma, eta_k, r_eff, 0.5 * dt, 2 * n_steps)
    liv_4 = _run_ring_inertial_ode(th0, v0, k0, mass, gamma, eta_k, r_eff, 0.25 * dt, 4 * n_steps)
    liv_re = _run_ring_inertial_ode(th0, v0, k0, mass, gamma, eta_k, r_eff, dt, n_steps)
    e12_l = float(
        np.sqrt(
            np.mean(
                (liv_1["th"] - liv_2["th"]) ** 2
                + (liv_1["v"] - liv_2["v"]) ** 2
                + (liv_1["k"] - liv_2["k"]) ** 2
            )
        )
    )
    e24_l = float(
        np.sqrt(
            np.mean(
                (liv_2["th"] - liv_4["th"]) ** 2
                + (liv_2["v"] - liv_4["v"]) ** 2
                + (liv_2["k"] - liv_4["k"]) ** 2
            )
        )
    )
    liv_refine_ratio = e24_l / max(e12_l, 1e-15)
    restore_diff = float(
        max(
            np.max(np.abs(liv_1["th"] - liv_re["th"])),
            np.max(np.abs(liv_1["v"] - liv_re["v"])),
            np.max(np.abs(liv_1["k"] - liv_re["k"])),
        )
    )

    return {
        "world_id": world["world_id"],
        "gate": "gate1_ode",
        "n_osc": n,
        "work_auto": 0.0,
        "symp_max_ham_drift": symp_1["max_ham_drift"],
        "symp_max_mom_drift": symp_1["max_mom_drift"],
        "symp_refine_ratio": float(symp_refine_ratio),
        "liv_min_dL": liv_1["min_dL"],
        "liv_dL_total": liv_1["dL_total"],
        "liv_k_min": liv_1["k_min"],
        "liv_bal_prod": liv_1["bal_err"],
        "liv_bal_quarter": liv_4["bal_err"],
        "liv_refine_ratio": float(liv_refine_ratio),
        "liv_f_neg_steps": liv_1["f_neg_steps"],
        "liv_f_pos_steps": liv_1["f_pos_steps"],
        "restore_diff": float(restore_diff),
    }


# ---------------------------------------------------------------------------
# 3. Exact 2D Periodic Initializers (Fluxon, Vortex-Antivortex Pair, Unidirectional Wave Packet)
# ---------------------------------------------------------------------------


def _init_fluxon_periodic(
    side_l: int,
    x0: float,
    sign: int,
    y_mod_amp: float,
    y_mod_phase: float,
    j_eq: float,
    h1_pin: float,
    mass: float,
    gamma: float,
    tau_drive: float,
) -> Tuple[np.ndarray, np.ndarray]:
    """Smooth periodic 2pi Josephson fluxon with exact tilted vacuum equilibrium theta_vac = asin(tau_eff / h1)
    and matched McLaughlin-Scott relativistic velocity (eliminating t=0 vacuum plasma ringing)."""
    c_w = math.sqrt(j_eq / mass)
    tau_eff = -float(sign) * tau_drive
    theta_vac = math.asin(max(-0.98, min(0.98, tau_eff / h1_pin)))
    h1_eff = h1_pin * math.cos(theta_vac)
    w_kink = math.sqrt(j_eq / max(h1_eff, 1e-6))
    ratio = (4.0 * gamma * math.sqrt(h1_pin)) / max(math.pi * tau_drive, 1e-12)
    u_mag = c_w / math.sqrt(1.0 + ratio * ratio)
    beta = min(u_mag / c_w, 0.72)
    w_eff = max(1.35, w_kink * math.sqrt(1.0 - beta * beta))
    u_vel = float(sign) * u_mag

    yy, xx = np.meshgrid(np.arange(side_l, dtype=np.float64), np.arange(side_l, dtype=np.float64), indexing="ij")
    x_center_y = x0 + y_mod_amp * np.sin(2.0 * math.pi * yy / float(side_l) + y_mod_phase)
    dx = (xx - x_center_y + 0.5 * side_l) % side_l - 0.5 * side_l
    raw = 4.0 * np.arctan(np.exp(dx / w_eff))
    edge_lo = 4.0 * math.atan(math.exp(-0.5 * side_l / w_eff))
    edge_hi = 4.0 * math.atan(math.exp(+0.5 * side_l / w_eff))
    th0 = theta_vac + (raw - edge_lo) * (2.0 * math.pi / (edge_hi - edge_lo))
    dth_dx = (2.0 / w_eff) / np.cosh(dx / w_eff) * (2.0 * math.pi / (edge_hi - edge_lo))
    v0 = -u_vel * dth_dx
    return th0, v0


def _init_vortex_pair_periodic(
    side_l: int, cx: float, cy: float, sep: float, v_kick_x: float
) -> Tuple[np.ndarray, np.ndarray]:
    """Exact single-valued harmonic periodic vortex (+1) & antivortex (-1) pair on an L x L torus
    via exact 2D FFT discrete Poisson solve of a localized branch cut (zero torus seam error)."""
    ix = int(round(cx - 0.5)) % side_l
    iy1 = int(round(cy - 0.5 * sep - 0.5)) % side_l
    n_cut = int(round(sep))
    bx = np.zeros((side_l, side_l), dtype=np.float64)
    for step in range(1, n_cut + 1):
        bx[(iy1 + step) % side_l, ix] = 2.0 * math.pi
    rhs = np.roll(bx, 1, axis=1) - bx
    ky = 2.0 * math.pi * np.fft.fftfreq(side_l)[:, None]
    kx = 2.0 * math.pi * np.fft.fftfreq(side_l)[None, :]
    lam = (2.0 - 2.0 * np.cos(kx)) + (2.0 - 2.0 * np.cos(ky))
    fh = np.fft.fft2(rhs)
    fh[0, 0] = 0.0
    th0 = wrap_angle(np.fft.ifft2(np.where(lam > 1e-14, fh / np.where(lam > 1e-14, lam, 1.0), 0.0)).real)
    # Gentle opposite-sign translational velocity matching Peach-Koehler direction on +1/-1 cores
    gx = 0.5 * (wrap_angle(np.roll(th0, -1, axis=1) - th0) + wrap_angle(th0 - np.roll(th0, 1, axis=1)))
    yy = np.arange(side_l, dtype=np.float64)[:, None]
    y_pos = (cy - 0.5 * sep) % side_l
    y_neg = (cy + 0.5 * sep) % side_l
    dp = np.abs((yy - y_pos + 0.5 * side_l) % side_l - 0.5 * side_l)
    dn = np.abs((yy - y_neg + 0.5 * side_l) % side_l - 0.5 * side_l)
    sgn_y = np.where(dp <= dn, 1.0, -1.0)
    v0 = -v_kick_x * sgn_y * np.tanh(gx / 0.75) * 0.75
    v0 -= float(np.mean(v0))
    return th0, v0


def _init_sg_pulse_unidirectional(
    side_l: int,
    x0: float,
    y0: float,
    amp: float,
    sigma_x: float,
    sigma_y: float,
    kx0: float,
    ky0: float,
    j_eq: float,
    h1_pin: float,
    mass: float,
) -> Tuple[np.ndarray, np.ndarray]:
    """Exact 2D FFT unidirectional localized Sine-Gordon soliton/breather pulse moving in +x."""
    yy, xx = np.meshgrid(np.arange(side_l, dtype=np.float64), np.arange(side_l, dtype=np.float64), indexing="ij")
    dx = (xx - x0 + 0.5 * side_l) % side_l - 0.5 * side_l
    dy = (yy - y0 + 0.5 * side_l) % side_l - 0.5 * side_l
    env = amp * np.exp(-0.5 * ((dx / sigma_x) ** 2 + (dy / sigma_y) ** 2))
    th0 = env * np.cos(kx0 * dx + ky0 * dy)
    ft_th = np.fft.fft2(th0)
    freqs = 2.0 * math.pi * np.fft.fftfreq(side_l)
    ky_g, kx_g = np.meshgrid(freqs, freqs, indexing="ij")
    omega_sg = np.sqrt(np.maximum(h1_pin + j_eq * ((2.0 - 2.0 * np.cos(kx_g)) + (2.0 - 2.0 * np.cos(ky_g))), 0.0) / mass)
    sgn_x = np.where(kx_g > 1e-12, 1.0, np.where(kx_g < -1e-12, -1.0, 0.0))
    v0 = np.real(np.fft.ifft2(-1j * sgn_x * omega_sg * ft_th))
    return th0, v0


def _init_wave_packet_unidirectional(
    side_l: int,
    x0: float,
    y0: float,
    amp: float,
    sigma_x: float,
    sigma_y: float,
    kx0: float,
    ky0: float,
    j_eq: float,
    mass: float,
) -> Tuple[np.ndarray, np.ndarray]:
    """Exact 2D FFT unidirectional dispersive travelling wave-packet moving strictly in +x."""
    yy, xx = np.meshgrid(np.arange(side_l, dtype=np.float64), np.arange(side_l, dtype=np.float64), indexing="ij")
    dx = (xx - x0 + 0.5 * side_l) % side_l - 0.5 * side_l
    dy = (yy - y0 + 0.5 * side_l) % side_l - 0.5 * side_l
    env = amp * np.exp(-0.5 * ((dx / sigma_x) ** 2 + (dy / sigma_y) ** 2))
    th0 = env * np.cos(kx0 * dx + ky0 * dy)
    th0 -= float(np.mean(th0))
    ft_th = np.fft.fft2(th0)
    freqs = 2.0 * math.pi * np.fft.fftfreq(side_l)
    ky_g, kx_g = np.meshgrid(freqs, freqs, indexing="ij")
    omega_lat = np.sqrt(np.maximum(j_eq * ((2.0 - 2.0 * np.cos(kx_g)) + (2.0 - 2.0 * np.cos(ky_g))) / mass, 0.0))
    sgn_x = np.where(kx_g > 1e-12, 1.0, np.where(kx_g < -1e-12, -1.0, 0.0))
    ft_v = -1j * sgn_x * omega_lat * ft_th
    v0 = np.real(np.fft.ifft2(ft_v))
    v0 -= float(np.mean(v0))
    return th0, v0


def _estimate_fluxon_x(th: np.ndarray) -> float:
    """Circular-energy-weighted x-centroid of the 2pi Josephson fluxon."""
    side_l = th.shape[0]
    w_x = np.mean(1.0 - np.cos(th), axis=0)
    angles = 2.0 * math.pi * np.arange(side_l, dtype=np.float64) / float(side_l)
    sx = float(np.sum(w_x * np.sin(angles)))
    cx = float(np.sum(w_x * np.cos(angles)))
    ang = math.atan2(sx, cx) % (2.0 * math.pi)
    return ang * float(side_l) / (2.0 * math.pi)


def _estimate_packet_center(th: np.ndarray, v: np.ndarray, j_eq: float, mass: float) -> Tuple[float, float]:
    """Energy-density circular centroid (cy, cx) of a localized wave packet on the L x L torus."""
    side_l = th.shape[0]
    dx = wrap_angle(np.roll(th, -1, axis=1) - th)
    dy = wrap_angle(np.roll(th, -1, axis=0) - th)
    ed = 0.5 * mass * (v * v) + 0.5 * j_eq * (dx * dx + dy * dy)
    ang = 2.0 * math.pi * np.arange(side_l, dtype=np.float64) / float(side_l)
    wx = np.sum(ed, axis=0)
    wy = np.sum(ed, axis=1)
    cx = (math.atan2(float(np.sum(wx * np.sin(ang))), float(np.sum(wx * np.cos(ang)))) % (2.0 * math.pi)) * side_l / (2.0 * math.pi)
    cy = (math.atan2(float(np.sum(wy * np.sin(ang))), float(np.sum(wy * np.cos(ang)))) % (2.0 * math.pi)) * side_l / (2.0 * math.pi)
    return cy, cx


def _estimate_vortex_centers(th: np.ndarray, a_y: float) -> Tuple[Optional[Tuple[float, float]], Optional[Tuple[float, float]], int, int]:
    """Return (+1 vortex centroid, -1 antivortex centroid, count_+1, count_-1)."""
    w = _plaquette_winding_2d(th, a_y)
    side_l = th.shape[0]
    pos_pts = np.argwhere(w > 0)
    neg_pts = np.argwhere(w < 0)

    def _circ_mean(pts: np.ndarray) -> Optional[Tuple[float, float]]:
        if len(pts) == 0:
            return None
        ay = 2.0 * math.pi * pts[:, 0] / float(side_l)
        ax = 2.0 * math.pi * pts[:, 1] / float(side_l)
        cy = (math.atan2(float(np.mean(np.sin(ay))), float(np.mean(np.cos(ay)))) % (2.0 * math.pi)) * side_l / (2.0 * math.pi)
        cx = (math.atan2(float(np.mean(np.sin(ax))), float(np.mean(np.cos(ax)))) % (2.0 * math.pi)) * side_l / (2.0 * math.pi)
        return (cy, cx)

    return _circ_mean(pos_pts), _circ_mean(neg_pts), int(len(pos_pts)), int(len(neg_pts))


def _torus_dist(p1: Tuple[float, float], p2: Tuple[float, float], side_l: int) -> float:
    dy = abs((p1[0] - p2[0] + 0.5 * side_l) % side_l - 0.5 * side_l)
    dx = abs((p1[1] - p2[1] + 0.5 * side_l) % side_l - 0.5 * side_l)
    return math.hypot(dy, dx)


def _fluxon_winding_count(th: np.ndarray) -> int:
    """Mean integer horizontal winding around the periodic x-torus."""
    dx = wrap_angle(np.roll(th, -1, axis=1) - th)
    row_w = np.rint(np.sum(dx, axis=1) / (2.0 * math.pi)).astype(np.int64)
    return int(np.rint(float(np.mean(row_w))))


# ---------------------------------------------------------------------------
# 4. Core 2D Inertial Living Mixed Coarse/Fine Simulator
# ---------------------------------------------------------------------------


def run_inertial_hybrid_2d(
    th0: np.ndarray,
    v0: np.ndarray,
    kx0: np.ndarray,
    ky0: np.ndarray,
    block_b: int,
    mass: float,
    gamma: float,
    r_eff: float,
    eta_k: float,
    h1_pin: float,
    tau_drive: float,
    a_y: float,
    dt: float,
    n_steps: int,
    mode: str,
    gt_snapshots: Optional[Dict[int, Tuple[np.ndarray, np.ndarray]]] = None,
    record_snapshots: bool = False,
    split_interval: int = 2,
    is_wave_packet: bool = False,
    record_mask_trace: bool = False,
    forced_mask_trace: Optional[Dict[int, np.ndarray]] = None,
) -> Dict[str, Any]:
    """Run exact fine ground truth or mixed Coarse/Fine inertial living CliffordCLR trajectory.

    Supported modes:
        - 'fine_gt': full microscopic resolution everywhere (reference ground truth)
        - 'kirchhoff_kinetic_neutral': adaptive zoom + harmonic theta lift + momentum-conserving
          flat v = V_c (strictly kinetic-neutral Delta T_kin == 0 with lower fine-patch XY energy
          than rigid_lift; note coarse->fine mixed-topology elastic jump is measured explicitly)
        - 'kirchhoff_full': adaptive zoom + harmonic theta lift + harmonic v lift (living K)
        - 'kirchhoff_full_matched_mask': kirchhoff_full replaying an externally supplied exact
          is_fine(t) trace (isolating velocity-lift kinetic injection from schedule drift)
        - 'rigid_lift': adaptive zoom + flat theta = Th_c + flat v = V_c (living K)
        - 'rigid_matched_mask': rigid_lift replaying an externally supplied exact is_fine(t) trace
          for strictly equal-DOF matched-mask counterfactual comparison (living K)
        - 'frozen_k': adaptive zoom + kinetic-neutral Kirchhoff lift with FROZEN K (dK/dt = 0)
        - 'static_mask': fixed initial fine mask (living K, zero splits/merges)
        - 'uniform_coarse': all blocks permanently coarse (living K)
    """
    side_l = th0.shape[0]
    assert side_l % block_b == 0 and block_b == 4
    m_side = side_l // block_b
    b = block_b
    b2 = float(b * b)
    c1, c2 = _exp_damp_coeffs(gamma, mass, 0.5 * dt)
    cos_ay = math.cos(a_y)
    k_eq_ref = find_u1_clr_equilibrium(r_eff, c=1.0)
    frozen_k = (mode == "frozen_k")
    use_kirch_th = mode in ("kirchhoff_kinetic_neutral", "kirchhoff_full", "kirchhoff_full_matched_mask", "frozen_k")
    use_kirch_v = mode in ("kirchhoff_full", "kirchhoff_full_matched_mask")

    # Fast full-resolution microscopic fine path
    if mode == "fine_gt":
        th = th0.copy()
        v = v0.copy()
        kx = kx0.copy()
        ky = ky0.copy()
        snaps: Dict[int, Tuple[np.ndarray, np.ndarray]] = {}

        def _fine_force(th_: np.ndarray, kx_: np.ndarray, ky_: np.ndarray) -> np.ndarray:
            dx = np.roll(th_, -1, axis=1) - th_
            dy = np.roll(th_, -1, axis=0) - th_ - a_y
            tx = log_i0(kx_) * np.sin(dx)
            ty = log_i0(ky_) * np.sin(dy)
            f = (tx - np.roll(tx, 1, axis=1)) + (ty - np.roll(ty, 1, axis=0))
            if h1_pin != 0.0:
                f = f - h1_pin * np.sin(th_)
            if tau_drive != 0.0:
                f = f + tau_drive
            return f

        f_cur = _fine_force(th, kx, ky)
        for step in range(n_steps):
            v_half = c1 * v + c2 * f_cur
            th_new = th + dt * v_half
            th_mid = 0.5 * (th + th_new)
            cx_m = np.cos(np.roll(th_mid, -1, axis=1) - th_mid)
            cy_m = np.cos(np.roll(th_mid, -1, axis=0) - th_mid - a_y)
            kx_mid = kx + 0.5 * dt * clr_drift_u1(kx, cx_m, r_eff, eta_k)
            ky_mid = ky + 0.5 * dt * clr_drift_u1(ky, cy_m, r_eff, eta_k)
            kx_new = kx + dt * clr_drift_u1(kx_mid, cx_m, r_eff, eta_k)
            ky_new = ky + dt * clr_drift_u1(ky_mid, cy_m, r_eff, eta_k)
            f_new = _fine_force(th_new, kx_new, ky_new)
            v_new = c1 * v_half + c2 * f_new
            th, v, kx, ky, f_cur = th_new, v_new, kx_new, ky_new, f_new
            if record_snapshots and ((step + 1) % split_interval == 0):
                snaps[step] = (th.copy(), v.copy())
        return {
            "th": th,
            "v": v,
            "kx": kx,
            "ky": ky,
            "snapshots": snaps,
        }

    # Mixed Coarse/Fine living state
    th = th0.copy()
    v = v0.copy()
    kx = kx0.copy()
    ky = ky0.copy()
    th_c = np.zeros((m_side, m_side), dtype=np.float64)
    v_c = np.zeros((m_side, m_side), dtype=np.float64)
    kx_int_c = np.zeros((m_side, m_side), dtype=np.float64)
    ky_int_c = np.zeros((m_side, m_side), dtype=np.float64)
    kx_bar = np.zeros((m_side, m_side), dtype=np.float64)
    ky_bar = np.zeros((m_side, m_side), dtype=np.float64)

    def _sync_block_to_coarse(by: int, bx: int) -> None:
        ys = slice(by * b, (by + 1) * b)
        xs = slice(bx * b, (bx + 1) * b)
        sub_th = th[ys, xs]
        sub_v = v[ys, xs]
        th_c[by, bx] = float(math.atan2(float(np.mean(np.sin(sub_th))), float(np.mean(np.cos(sub_th)))))
        v_c[by, bx] = float(np.mean(sub_v))  # Exact momentum conservation!
        kx_int_c[by, bx] = float(np.mean(kx[ys, bx * b : (bx + 1) * b - 1]))
        ky_int_c[by, bx] = float(np.mean(ky[by * b : (by + 1) * b - 1, xs]))
        kx_bar[by, bx] = float(np.mean(kx[ys, (bx + 1) * b - 1]))
        ky_bar[by, bx] = float(np.mean(ky[(by + 1) * b - 1, xs]))
        bx_l = (bx - 1) % m_side
        by_u = (by - 1) % m_side
        kx_bar[by, bx_l] = float(np.mean(kx[ys, (bx_l + 1) * b - 1]))
        ky_bar[by_u, bx] = float(np.mean(ky[(by_u + 1) * b - 1, xs]))

    for by in range(m_side):
        for bx in range(m_side):
            _sync_block_to_coarse(by, bx)

    # Joint phase + velocity hysteresis thresholds (Lean Theorem 8)
    if is_wave_packet:
        split_disp_thresh = 0.040
        split_ang_thresh = 0.24
        split_vstd_thresh = 0.14
        split_dv_thresh = 0.18
        halo_hold_disp = 0.022
        halo_hold_ang = 0.16
        halo_hold_vstd = 0.09
        merge_disp_thresh = 0.012
        merge_ang_thresh = 0.11
        merge_vstd_thresh = 0.055
    else:
        split_disp_thresh = 0.10
        split_ang_thresh = 0.42
        split_vstd_thresh = 0.26
        split_dv_thresh = 0.30
        halo_hold_disp = 0.065
        halo_hold_ang = 0.32
        halo_hold_vstd = 0.18
        merge_disp_thresh = 0.038
        merge_ang_thresh = 0.24
        merge_vstd_thresh = 0.12
    merge_k_floor = 0.30 * k_eq_ref
    min_dwell_steps = 8

    is_fine = np.zeros((m_side, m_side), dtype=bool)

    def _all_block_metrics_fine(
        w_full: Optional[np.ndarray], all_fine_init: bool = False
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Vectorized per-block metrics across all (m_side, m_side) blocks in one NumPy pass."""
        th4 = th.reshape(m_side, b, m_side, b)
        v4 = v.reshape(m_side, b, m_side, b)
        kx4 = kx.reshape(m_side, b, m_side, b)
        ky4 = ky.reshape(m_side, b, m_side, b)
        disp = 1.0 - np.hypot(np.mean(np.cos(th4), axis=(1, 3)), np.mean(np.sin(th4), axis=(1, 3)))
        v_std = np.std(v4, axis=(1, 3))
        max_ix = np.max(np.abs(wrap_angle(th4[:, :, :, 1:] - th4[:, :, :, :-1])), axis=(1, 3))
        max_iy = np.max(np.abs(wrap_angle(th4[:, 1:, :, :] - th4[:, :-1, :, :] - a_y)), axis=(1, 3))
        max_int_ang = np.maximum(max_ix, max_iy)

        cf_dist_m = 0.5 * (b + 1.0)
        fm = np.ones((m_side, m_side), dtype=bool) if all_fine_init else is_fine
        fl = np.roll(fm, 1, axis=1)
        fr = np.roll(fm, -1, axis=1)
        fu = np.roll(fm, 1, axis=0)
        fd = np.roll(fm, -1, axis=0)

        nbr_l = np.where(fl[:, None, :], np.roll(th4[:, :, :, b - 1], 1, axis=2), np.roll(th_c, 1, axis=1)[:, None, :])
        nbr_r = np.where(fr[:, None, :], np.roll(th4[:, :, :, 0], -1, axis=2), np.roll(th_c, -1, axis=1)[:, None, :])
        nbr_u = np.where(fu[:, :, None], np.roll(th4[:, b - 1, :, :], 1, axis=0), np.roll(th_c, 1, axis=0)[:, :, None])
        nbr_d = np.where(fd[:, :, None], np.roll(th4[:, 0, :, :], -1, axis=0), np.roll(th_c, -1, axis=0)[:, :, None])

        d_l = np.max(np.abs(wrap_angle(th4[:, :, :, 0] - nbr_l)), axis=1) / np.where(fl, 1.0, cf_dist_m)
        d_r = np.max(np.abs(wrap_angle(nbr_r - th4[:, :, :, b - 1])), axis=1) / np.where(fr, 1.0, cf_dist_m)
        au = np.where(fu, a_y, cf_dist_m * a_y)[:, :, None]
        ad = np.where(fd, a_y, cf_dist_m * a_y)[:, :, None]
        d_u = np.max(np.abs(wrap_angle(th4[:, 0, :, :] - nbr_u - au)), axis=2) / np.where(fu, 1.0, cf_dist_m)
        d_d = np.max(np.abs(wrap_angle(nbr_d - th4[:, b - 1, :, :] - ad)), axis=2) / np.where(fd, 1.0, cf_dist_m)
        max_seam_ang = np.maximum(np.maximum(d_l, d_r), np.maximum(d_u, d_d))

        if w_full is not None:
            w_cnt = np.sum(w_full.reshape(m_side, b, m_side, b) != 0, axis=(1, 3))
        else:
            w_cnt = np.zeros((m_side, m_side), dtype=np.int64)
        min_ki = np.minimum(np.min(kx4[:, :, :, :-1], axis=(1, 3)), np.min(ky4[:, :-1, :, :], axis=(1, 3)))
        return disp, max_int_ang, max_seam_ang, v_std, w_cnt, min_ki

    if forced_mask_trace is not None and (-1 in forced_mask_trace):
        is_fine = forced_mask_trace[-1].copy()
    elif mode != "uniform_coarse":
        w_init = None if is_wave_packet else _plaquette_winding_2d(th, a_y)
        disp0, mia0, _, vstd0, wcnt0, _ = _all_block_metrics_fine(w_init, all_fine_init=True)
        raw_hot = (wcnt0 > 0) | (disp0 > split_disp_thresh) | (mia0 > split_ang_thresh) | (vstd0 > split_vstd_thresh)
        is_fine = raw_hot.copy()
        for dy_h, dx_h in ((-1, 0), (1, 0), (0, -1), (0, 1)):
            is_fine |= np.roll(np.roll(raw_hot, dy_h, axis=0), dx_h, axis=1)
    mask_trace: Dict[int, np.ndarray] = {}
    if record_mask_trace:
        mask_trace[-1] = is_fine.copy()

    for by in range(m_side):
        for bx in range(m_side):
            if not is_fine[by, bx]:
                ys = slice(by * b, (by + 1) * b)
                xs = slice(bx * b, (bx + 1) * b)
                th[ys, xs] = th_c[by, bx]
                v[ys, xs] = v_c[by, bx]

    # Telemetry (exact trace-consistent CFC history & enforced initial dwell >= min_dwell_steps)
    ever_coarse = ~is_fine.copy()
    was_coarse_then_fine = np.zeros((m_side, m_side), dtype=bool)
    completed_cfc = np.zeros((m_side, m_side), dtype=bool)
    last_switch_step = np.full((m_side, m_side), -1, dtype=np.int64)
    n_splits = 0
    n_merges = 0
    dwell_times: List[int] = []
    kkt_th_resids: List[float] = []
    kkt_v_resids: List[float] = []
    mom_lift_resids: List[float] = []
    xy_savings: List[float] = []
    split_pot_jumps: List[float] = []
    split_kin_jumps: List[float] = []
    split_cf_full_th: List[float] = []
    split_cf_pos_th: List[float] = []
    split_cf_rig_th: List[float] = []
    split_cf_full_v: List[float] = []
    split_cf_pos_v: List[float] = []
    split_cf_rig_v: List[float] = []
    split_cf_full_e: List[float] = []
    split_cf_pos_e: List[float] = []
    split_cf_rig_e: List[float] = []
    active_dof_trace: List[float] = []

    def _current_macro_state(
        fine_mask: np.ndarray, th_snap: np.ndarray, v_snap: np.ndarray
    ) -> Tuple[np.ndarray, np.ndarray]:
        th4 = th_snap.reshape(m_side, b, m_side, b)
        v4 = v_snap.reshape(m_side, b, m_side, b)
        th_live = np.arctan2(np.mean(np.sin(th4), axis=(1, 3)), np.mean(np.cos(th4), axis=(1, 3)))
        v_live = np.mean(v4, axis=(1, 3))
        return np.where(fine_mask, th_live, th_c), np.where(fine_mask, v_live, v_c)

    def _raw_boundary_fields(
        by: int,
        bx: int,
        fine_mask: np.ndarray,
        th_snap: np.ndarray,
        v_snap: np.ndarray,
        macro_th: np.ndarray,
        macro_v: np.ndarray,
    ) -> Tuple[Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray], Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]]:
        ys = slice(by * b, (by + 1) * b)
        xs = slice(bx * b, (bx + 1) * b)
        tc = macro_th[by, bx]
        vc = macro_v[by, bx]
        bx_l, bx_r = (bx - 1) % m_side, (bx + 1) % m_side
        by_u, by_d = (by - 1) % m_side, (by + 1) % m_side
        frac_c = 0.5 * (b + 1.0) / float(b)
        off_t = (np.arange(b, dtype=np.float64) - 0.5 * (b - 1.0)) / float(b)

        def _c_th_y(n_by: int, n_bx: int) -> np.ndarray:
            c0 = tc + frac_c * float(wrap_angle(macro_th[n_by, n_bx] - tc))
            ny_u, ny_d = (n_by - 1) % m_side, (n_by + 1) % m_side
            sy = 0.5 * (
                float(wrap_angle(macro_th[ny_d, n_bx] - macro_th[n_by, n_bx]))
                - float(wrap_angle(macro_th[ny_u, n_bx] - macro_th[n_by, n_bx]))
            )
            return c0 + off_t * sy

        def _c_th_x(n_by: int, n_bx: int) -> np.ndarray:
            c0 = tc + frac_c * float(wrap_angle(macro_th[n_by, n_bx] - tc))
            nx_l, nx_r = (n_bx - 1) % m_side, (n_bx + 1) % m_side
            sx = 0.5 * (
                float(wrap_angle(macro_th[n_by, nx_r] - macro_th[n_by, n_bx]))
                - float(wrap_angle(macro_th[n_by, nx_l] - macro_th[n_by, n_bx]))
            )
            return c0 + off_t * sx

        def _c_v_y(n_by: int, n_bx: int) -> np.ndarray:
            c0 = vc + frac_c * float(macro_v[n_by, n_bx] - vc)
            ny_u, ny_d = (n_by - 1) % m_side, (n_by + 1) % m_side
            sy = 0.5 * float(macro_v[ny_d, n_bx] - macro_v[ny_u, n_bx])
            return c0 + off_t * sy

        def _c_v_x(n_by: int, n_bx: int) -> np.ndarray:
            c0 = vc + frac_c * float(macro_v[n_by, n_bx] - vc)
            nx_l, nx_r = (n_bx - 1) % m_side, (n_bx + 1) % m_side
            sx = 0.5 * float(macro_v[n_by, nx_r] - macro_v[n_by, nx_l])
            return c0 + off_t * sx

        pl = th_snap[ys, (bx_l + 1) * b - 1].copy() if fine_mask[by, bx_l] else _c_th_y(by, bx_l)
        pr = th_snap[ys, bx_r * b].copy() if fine_mask[by, bx_r] else _c_th_y(by, bx_r)
        pu = th_snap[(by_u + 1) * b - 1, xs].copy() if fine_mask[by_u, bx] else _c_th_x(by_u, bx)
        pd = th_snap[by_d * b, xs].copy() if fine_mask[by_d, bx] else _c_th_x(by_d, bx)

        wl = v_snap[ys, (bx_l + 1) * b - 1].copy() if fine_mask[by, bx_l] else _c_v_y(by, bx_l)
        wr = v_snap[ys, bx_r * b].copy() if fine_mask[by, bx_r] else _c_v_y(by, bx_r)
        wu = v_snap[(by_u + 1) * b - 1, xs].copy() if fine_mask[by_u, bx] else _c_v_x(by_u, bx)
        wd = v_snap[by_d * b, xs].copy() if fine_mask[by_d, bx] else _c_v_x(by_d, bx)
        return (pl, pr, pu, pd), (wl, wr, wu, wd)

    def _kirchhoff_lift_patch(
        center: float,
        bl: np.ndarray,
        br: np.ndarray,
        bu: np.ndarray,
        bd: np.ndarray,
        is_angle: bool,
    ) -> np.ndarray:
        """Exact arithmetic-zero-mode-conserving 2D discrete Dirichlet harmonic lift.
        Note: for uniform Peierls vector potential A = (0, a_y), div(A) == 0 so the exact
        covariant quadratic minimizer satisfies discrete Laplace(u) = const with zero A_y term."""
        if is_angle:
            bdry_rel = np.concatenate([
                wrap_angle(bl - center),
                wrap_angle(br - center),
                wrap_angle(bu - center),
                wrap_angle(bd - center),
            ])
        else:
            bdry_rel = np.concatenate([bl - center, br - center, bu - center, bd - center])
        rel_h = _LIFT_OP_B4 @ bdry_rel
        rel_c = rel_h - float(np.mean(rel_h)) * _LIFT_ZERO_B4
        return center + rel_c.reshape(b, b)

    def _stencil_kkt_residual(
        center: float,
        patch: np.ndarray,
        bl_raw: np.ndarray,
        br_raw: np.ndarray,
        bu_raw: np.ndarray,
        bd_raw: np.ndarray,
        is_angle: bool,
    ) -> float:
        u = patch - center
        bl = wrap_angle(bl_raw - center) if is_angle else (bl_raw - center)
        br = wrap_angle(br_raw - center) if is_angle else (br_raw - center)
        bu = wrap_angle(bu_raw - center) if is_angle else (bu_raw - center)
        bd = wrap_angle(bd_raw - center) if is_angle else (bd_raw - center)
        lap_u = np.empty((b, b), dtype=np.float64)
        for iy in range(b):
            for ix in range(b):
                nl = u[iy, ix - 1] if ix > 0 else bl[iy]
                nr = u[iy, ix + 1] if ix < b - 1 else br[iy]
                nu = u[iy - 1, ix] if iy > 0 else bu[ix]
                nd = u[iy + 1, ix] if iy < b - 1 else bd[ix]
                lap_u[iy, ix] = 4.0 * u[iy, ix] - (nl + nr + nu + nd)
        return max(float(np.max(np.abs(lap_u - float(np.mean(lap_u))))), abs(float(np.mean(u))))

    def _physical_xy_energy(
        by: int,
        bx: int,
        patch: np.ndarray,
        pl: np.ndarray,
        pr: np.ndarray,
        pu: np.ndarray,
        pd: np.ndarray,
    ) -> float:
        y0, y1 = by * b, (by + 1) * b
        x0, x1 = bx * b, (bx + 1) * b
        jx_in = log_i0(kx[y0:y1, x0 : x1 - 1])
        jy_in = log_i0(ky[y0 : y1 - 1, x0:x1])
        jx_l = log_i0(kx[y0:y1, (x0 - 1) % side_l])
        jx_r = log_i0(kx[y0:y1, x1 - 1])
        jy_u = log_i0(ky[(y0 - 1) % side_l, x0:x1])
        jy_d = log_i0(ky[y1 - 1, x0:x1])
        return (
            float(np.sum(jx_in * (1.0 - np.cos(patch[:, 1:] - patch[:, :-1]))))
            + float(np.sum(jy_in * (1.0 - np.cos(patch[1:, :] - patch[:-1, :] - a_y))))
            + float(np.sum(jx_l * (1.0 - np.cos(patch[:, 0] - pl))))
            + float(np.sum(jx_r * (1.0 - np.cos(pr - patch[:, -1]))))
            + float(np.sum(jy_u * (1.0 - np.cos(patch[0, :] - pu - a_y))))
            + float(np.sum(jy_d * (1.0 - np.cos(pd - patch[-1, :] - a_y))))
        )

    def _lift_block(
        step_idx: int,
        by: int,
        bx: int,
        fine_mask: np.ndarray,
        th_snap: np.ndarray,
        v_snap: np.ndarray,
        macro_th: np.ndarray,
        macro_v: np.ndarray,
    ) -> None:
        ys = slice(by * b, (by + 1) * b)
        xs = slice(bx * b, (bx + 1) * b)
        tc = th_c[by, bx]
        vc = v_c[by, bx]
        (pl, pr, pu, pd), (wl, wr, wu, wd) = _raw_boundary_fields(
            by, bx, fine_mask, th_snap, v_snap, macro_th, macro_v
        )
        # Initialize fine bonds inside and around the newly fine block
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

        rig_th = np.full((b, b), tc, dtype=np.float64)
        rig_v = np.full((b, b), vc, dtype=np.float64)
        kir_th = _kirchhoff_lift_patch(tc, pl, pr, pu, pd, is_angle=True)
        kir_v = _kirchhoff_lift_patch(vc, wl, wr, wu, wd, is_angle=False)

        chosen_th = kir_th if use_kirch_th else rig_th
        chosen_v = kir_v if use_kirch_v else rig_v
        th[ys, xs] = chosen_th
        v[ys, xs] = chosen_v

        kkt_th_resids.append(_stencil_kkt_residual(tc, chosen_th, pl, pr, pu, pd, is_angle=True))
        kkt_v_resids.append(_stencil_kkt_residual(vc, chosen_v, wl, wr, wu, wd, is_angle=False))
        mom_lift_resids.append(abs(float(np.mean(chosen_v)) - vc))
        xy_savings.append(
            _physical_xy_energy(by, bx, rig_th, pl, pr, pu, pd)
            - _physical_xy_energy(by, bx, chosen_th, pl, pr, pu, pd)
        )

        # Matched-event 3-way counterfactual evaluation against fine ground truth at exact t_split!
        if gt_snapshots is not None and step_idx in gt_snapshots:
            gt_th_s, gt_v_s = gt_snapshots[step_idx]
            gt_th_p = gt_th_s[ys, xs]
            gt_v_p = gt_v_s[ys, xs]
            jx_in = log_i0(kx[ys, bx * b : (bx + 1) * b - 1])
            jy_in = log_i0(ky[by * b : (by + 1) * b - 1, xs])

            def _patch_rad_e(p_th: np.ndarray, p_v: np.ndarray) -> float:
                eth = wrap_angle(p_th - gt_th_p)
                ev = p_v - gt_v_p
                ek = 0.5 * mass * float(np.sum(ev * ev))
                ex = 0.5 * float(np.sum(jx_in * (eth[:, 1:] - eth[:, :-1]) ** 2))
                ey = 0.5 * float(np.sum(jy_in * (eth[1:, :] - eth[:-1, :]) ** 2))
                return ek + ex + ey

            split_cf_full_th.append(float(np.sqrt(np.mean(wrap_angle(kir_th - gt_th_p) ** 2))))
            split_cf_pos_th.append(float(np.sqrt(np.mean(wrap_angle(kir_th - gt_th_p) ** 2))))
            split_cf_rig_th.append(float(np.sqrt(np.mean(wrap_angle(rig_th - gt_th_p) ** 2))))
            split_cf_full_v.append(float(np.sqrt(np.mean((kir_v - gt_v_p) ** 2))))
            split_cf_pos_v.append(float(np.sqrt(np.mean((rig_v - gt_v_p) ** 2))))
            split_cf_rig_v.append(float(np.sqrt(np.mean((rig_v - gt_v_p) ** 2))))
            split_cf_full_e.append(_patch_rad_e(kir_th, kir_v))
            split_cf_pos_e.append(_patch_rad_e(kir_th, rig_v))
            split_cf_rig_e.append(_patch_rad_e(rig_th, rig_v))

    # Vectorized exact mixed Coarse/Fine force + Newton's 3rd law momentum-conserving acceleration
    inv_b2 = 1.0 / b2
    b_f = float(b)
    cf_dist = 0.5 * (b + 1.0)
    a_cc = b_f * a_y
    a_cf = cf_dist * a_y

    def _mixed_forces(
        th_f: np.ndarray,
        kx_f: np.ndarray,
        ky_f: np.ndarray,
        th_m: np.ndarray,
        kxi_m: np.ndarray,
        kyi_m: np.ndarray,
        kxb_m: np.ndarray,
        kyb_m: np.ndarray,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Vectorized exact mixed Coarse/Fine forces with exact Newton's 3rd law across all seams."""
        ff4 = np.zeros((m_side, b, m_side, b), dtype=np.float64)
        fc = np.zeros((m_side, m_side), dtype=np.float64)
        th4 = th_f.reshape(m_side, b, m_side, b)
        # Single-pass log_i0 evaluations (eliminates redundant scipy.special.i0e calls)
        jx4 = log_i0(kx_f).reshape(m_side, b, m_side, b)
        jy4 = log_i0(ky_f).reshape(m_side, b, m_side, b)
        jxi = log_i0(kxi_m)
        jyi = log_i0(kyi_m)
        jxb = log_i0(kxb_m)
        jyb = log_i0(kyb_m)
        fmask4 = is_fine[:, None, :, None]

        # 1. Internal forces inside FINE blocks + on-site pinning & drive
        tx_in = np.where(
            fmask4, jx4[:, :, :, :-1] * np.sin(th4[:, :, :, 1:] - th4[:, :, :, :-1]), 0.0
        )
        ff4[:, :, :, :-1] += tx_in
        ff4[:, :, :, 1:] -= tx_in
        ty_in = np.where(
            fmask4, jy4[:, :-1, :, :] * np.sin(th4[:, 1:, :, :] - th4[:, :-1, :, :] - a_y), 0.0
        )
        ff4[:, :-1, :, :] += ty_in
        ff4[:, 1:, :, :] -= ty_in
        if h1_pin != 0.0:
            ff4 -= np.where(fmask4, h1_pin * np.sin(th4), 0.0)
            fc -= np.where(~is_fine, h1_pin * np.sin(th_m), 0.0)
        if tau_drive != 0.0:
            ff4 += np.where(fmask4, tau_drive, 0.0)
            fc += np.where(~is_fine, tau_drive, 0.0)

        # 2. Horizontal (x) block seams: (by, bx) -> (by, bx_r)
        fl = is_fine
        fr = np.roll(is_fine, -1, axis=1)
        m_ff = fl & fr
        m_cc = (~fl) & (~fr)
        m_cf = (~fl) & fr
        m_fc = fl & (~fr)
        th_l = th4[:, :, :, b - 1]
        th_r = np.roll(th4[:, :, :, 0], -1, axis=2)
        jx_s = jx4[:, :, :, b - 1]
        th_mr = np.roll(th_m, -1, axis=1)
        jxi_r = np.roll(jxi, -1, axis=1)

        if np.any(m_ff):
            ts_ff = np.where(m_ff[:, None, :], jx_s * np.sin(th_r - th_l), 0.0)
            ff4[:, :, :, b - 1] += ts_ff
            ff4[:, :, :, 0] -= np.roll(ts_ff, 1, axis=2)
        if np.any(m_cc):
            dx_c = wrap_angle(th_mr - th_m)
            g_cc = kirchhoff_conductance(0.5 * (jxi + jxi_r), jxb, b_f)
            tc_f = np.where(m_cc, (b_f * inv_b2) * g_cc * np.sin(dx_c), 0.0)
            fc += tc_f
            fc -= np.roll(tc_f, 1, axis=1)
        if np.any(m_cf):
            dx_cf = wrap_angle(th_r - th_m[:, None, :])
            g_cf = kirchhoff_conductance(jxi[:, None, :], jx_s, cf_dist)
            ts_cf = np.where(m_cf[:, None, :], g_cf * np.sin(dx_cf), 0.0)
            fc += np.sum(ts_cf, axis=1) * inv_b2
            ff4[:, :, :, 0] -= np.roll(ts_cf, 1, axis=2)
        if np.any(m_fc):
            dx_fc = wrap_angle(th_mr[:, None, :] - th_l)
            g_fc = kirchhoff_conductance(jxi_r[:, None, :], jx_s, cf_dist)
            ts_fc = np.where(m_fc[:, None, :], g_fc * np.sin(dx_fc), 0.0)
            ff4[:, :, :, b - 1] += ts_fc
            fc -= np.roll(np.sum(ts_fc, axis=1) * inv_b2, 1, axis=1)

        # 3. Vertical (y) block seams: (by, bx) -> (by_d, bx) with gauge-covariant Peierls flux A_y
        fu = is_fine
        fd = np.roll(is_fine, -1, axis=0)
        v_ff = fu & fd
        v_cc = (~fu) & (~fd)
        v_cf = (~fu) & fd
        v_fc = fu & (~fd)
        th_u = th4[:, b - 1, :, :]
        th_d = np.roll(th4[:, 0, :, :], -1, axis=0)
        jy_s = jy4[:, b - 1, :, :]
        th_md = np.roll(th_m, -1, axis=0)
        jyi_d = np.roll(jyi, -1, axis=0)

        if np.any(v_ff):
            ts_ff = np.where(v_ff[:, :, None], jy_s * np.sin(th_d - th_u - a_y), 0.0)
            ff4[:, b - 1, :, :] += ts_ff
            ff4[:, 0, :, :] -= np.roll(ts_ff, 1, axis=0)
        if np.any(v_cc):
            dy_c = wrap_angle(th_md - th_m - a_cc)
            g_cc = kirchhoff_conductance(0.5 * (jyi + jyi_d), jyb, b_f)
            tc_f = np.where(v_cc, (b_f * inv_b2) * g_cc * np.sin(dy_c), 0.0)
            fc += tc_f
            fc -= np.roll(tc_f, 1, axis=0)
        if np.any(v_cf):
            dy_cf = wrap_angle(th_d - th_m[:, :, None] - a_cf)
            g_cf = kirchhoff_conductance(jyi[:, :, None], jy_s, cf_dist)
            ts_cf = np.where(v_cf[:, :, None], g_cf * np.sin(dy_cf), 0.0)
            fc += np.sum(ts_cf, axis=2) * inv_b2
            ff4[:, 0, :, :] -= np.roll(ts_cf, 1, axis=0)
        if np.any(v_fc):
            dy_fc = wrap_angle(th_md[:, :, None] - th_u - a_cf)
            g_fc = kirchhoff_conductance(jyi_d[:, :, None], jy_s, cf_dist)
            ts_fc = np.where(v_fc[:, :, None], g_fc * np.sin(dy_fc), 0.0)
            ff4[:, b - 1, :, :] += ts_fc
            fc -= np.roll(np.sum(ts_fc, axis=2) * inv_b2, 1, axis=0)

        return ff4.reshape(side_l, side_l), fc

    def _mixed_clr_drifts(
        th_f: np.ndarray,
        th_m: np.ndarray,
        kx_f: np.ndarray,
        ky_f: np.ndarray,
        kxi_m: np.ndarray,
        kyi_m: np.ndarray,
        kxb_m: np.ndarray,
        kyb_m: np.ndarray,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        dkx4 = np.zeros((m_side, b, m_side, b), dtype=np.float64)
        dky4 = np.zeros((m_side, b, m_side, b), dtype=np.float64)
        dkxi_m = np.zeros((m_side, m_side), dtype=np.float64)
        dkyi_m = np.zeros((m_side, m_side), dtype=np.float64)
        dkxb_m = np.zeros((m_side, m_side), dtype=np.float64)
        dkyb_m = np.zeros((m_side, m_side), dtype=np.float64)
        if frozen_k:
            return dkx4.reshape(side_l, side_l), dky4.reshape(side_l, side_l), dkxi_m, dkyi_m, dkxb_m, dkyb_m

        th4 = th_f.reshape(m_side, b, m_side, b)
        kx4 = kx_f.reshape(m_side, b, m_side, b)
        ky4 = ky_f.reshape(m_side, b, m_side, b)
        # Single-pass bessel_r1 evaluation across fine + coarse arrays (5x speedup!)
        r1x4 = bessel_r1(kx_f).reshape(m_side, b, m_side, b)
        r1y4 = bessel_r1(ky_f).reshape(m_side, b, m_side, b)
        two_over_r = 2.0 / r_eff
        fmask4 = is_fine[:, None, :, None]

        # 1. Internal bond drifts
        dkx4[:, :, :, :-1] = np.where(
            fmask4,
            eta_k * (np.cos(th4[:, :, :, 1:] - th4[:, :, :, :-1]) * r1x4[:, :, :, :-1] - two_over_r * kx4[:, :, :, :-1]),
            0.0,
        )
        dky4[:, :-1, :, :] = np.where(
            fmask4,
            eta_k * (np.cos(th4[:, 1:, :, :] - th4[:, :-1, :, :] - a_y) * r1y4[:, :-1, :, :] - two_over_r * ky4[:, :-1, :, :]),
            0.0,
        )
        dkxi_m = np.where(~is_fine, clr_drift_u1(kxi_m, 1.0, r_eff, eta_k), 0.0)
        dkyi_m = np.where(~is_fine, clr_drift_u1(kyi_m, cos_ay, r_eff, eta_k), 0.0)

        # 2. Horizontal seams
        fl = is_fine
        fr = np.roll(is_fine, -1, axis=1)
        m_ff = fl & fr
        m_cc = (~fl) & (~fr)
        m_cf = (~fl) & fr
        m_fc = fl & (~fr)
        th_l = th4[:, :, :, b - 1]
        th_r = np.roll(th4[:, :, :, 0], -1, axis=2)
        kx_s = kx4[:, :, :, b - 1]
        r1x_s = r1x4[:, :, :, b - 1]
        th_mr = np.roll(th_m, -1, axis=1)
        cx_s = np.zeros_like(kx_s)
        has_x_fine = m_ff | m_cf | m_fc
        if np.any(m_ff):
            cx_s = np.where(m_ff[:, None, :], np.cos(th_r - th_l), cx_s)
        if np.any(m_cf):
            cx_s = np.where(m_cf[:, None, :], np.cos(wrap_angle(th_r - th_m[:, None, :]) / cf_dist), cx_s)
        if np.any(m_fc):
            cx_s = np.where(m_fc[:, None, :], np.cos(wrap_angle(th_mr[:, None, :] - th_l) / cf_dist), cx_s)
        dkx4[:, :, :, b - 1] = np.where(has_x_fine[:, None, :], eta_k * (cx_s * r1x_s - two_over_r * kx_s), 0.0)
        if np.any(m_cc):
            dx_c = wrap_angle(th_mr - th_m)
            dkxb_m = np.where(m_cc, clr_drift_u1(kxb_m, np.cos(dx_c / b_f), r_eff, eta_k), 0.0)

        # 3. Vertical seams
        fu = is_fine
        fd = np.roll(is_fine, -1, axis=0)
        v_ff = fu & fd
        v_cc = (~fu) & (~fd)
        v_cf = (~fu) & fd
        v_fc = fu & (~fd)
        th_u = th4[:, b - 1, :, :]
        th_d = np.roll(th4[:, 0, :, :], -1, axis=0)
        ky_s = ky4[:, b - 1, :, :]
        r1y_s = r1y4[:, b - 1, :, :]
        th_md = np.roll(th_m, -1, axis=0)
        cy_s = np.zeros_like(ky_s)
        has_y_fine = v_ff | v_cf | v_fc
        if np.any(v_ff):
            cy_s = np.where(v_ff[:, :, None], np.cos(th_d - th_u - a_y), cy_s)
        if np.any(v_cf):
            cy_s = np.where(v_cf[:, :, None], np.cos(wrap_angle(th_d - th_m[:, :, None] - a_cf) / cf_dist), cy_s)
        if np.any(v_fc):
            cy_s = np.where(v_fc[:, :, None], np.cos(wrap_angle(th_md[:, :, None] - th_u - a_cf) / cf_dist), cy_s)
        dky4[:, b - 1, :, :] = np.where(has_y_fine[:, :, None], eta_k * (cy_s * r1y_s - two_over_r * ky_s), 0.0)
        if np.any(v_cc):
            dy_c = wrap_angle(th_md - th_m - a_cc)
            dkyb_m = np.where(v_cc, clr_drift_u1(kyb_m, np.cos(dy_c / b_f), r_eff, eta_k), 0.0)

        return dkx4.reshape(side_l, side_l), dky4.reshape(side_l, side_l), dkxi_m, dkyi_m, dkxb_m, dkyb_m

    def _mixed_mechanical_energy(
        th_f: np.ndarray,
        v_f: np.ndarray,
        kx_f: np.ndarray,
        ky_f: np.ndarray,
        th_m: np.ndarray,
        v_m: np.ndarray,
        kxi_m: np.ndarray,
        kyi_m: np.ndarray,
        kxb_m: np.ndarray,
        kyb_m: np.ndarray,
        fine_mask: np.ndarray,
    ) -> Tuple[float, float]:
        """Exact force-consistent mixed-interface elastic potential (zero at alignment, excluding
        on-site pinning) + exact total mechanical kinetic energy across all FF, CC, CF, FC seams."""
        th4 = th_f.reshape(m_side, b, m_side, b)
        v4 = v_f.reshape(m_side, b, m_side, b)
        jx4 = log_i0(kx_f).reshape(m_side, b, m_side, b)
        jy4 = log_i0(ky_f).reshape(m_side, b, m_side, b)
        jxi = log_i0(kxi_m)
        jyi = log_i0(kyi_m)
        jxb = log_i0(kxb_m)
        jyb = log_i0(kyb_m)
        fm4 = fine_mask[:, None, :, None]
        # Kinetic energy: fine sites + coarse blocks (mass = m * b^2)
        e_kin = 0.5 * mass * (
            float(np.sum(np.where(fm4, v4 * v4, 0.0))) + b2 * float(np.sum(np.where(~fine_mask, v_m * v_m, 0.0)))
        )
        # Elastic potential inside FINE blocks
        e_pot = float(np.sum(np.where(fm4, jx4[:, :, :, :-1] * (1.0 - np.cos(th4[:, :, :, 1:] - th4[:, :, :, :-1])), 0.0)))
        e_pot += float(np.sum(np.where(fm4, jy4[:, :-1, :, :] * (1.0 - np.cos(th4[:, 1:, :, :] - th4[:, :-1, :, :] - a_y)), 0.0)))
        # Horizontal seams
        fl, fr = fine_mask, np.roll(fine_mask, -1, axis=1)
        m_ff, m_cc, m_cf, m_fc = fl & fr, (~fl) & (~fr), (~fl) & fr, fl & (~fr)
        th_l = th4[:, :, :, b - 1]
        th_r = np.roll(th4[:, :, :, 0], -1, axis=2)
        jx_s = jx4[:, :, :, b - 1]
        th_mr = np.roll(th_m, -1, axis=1)
        jxi_r = np.roll(jxi, -1, axis=1)
        if np.any(m_ff):
            e_pot += float(np.sum(np.where(m_ff[:, None, :], jx_s * (1.0 - np.cos(th_r - th_l)), 0.0)))
        if np.any(m_cc):
            g_cc = kirchhoff_conductance(0.5 * (jxi + jxi_r), jxb, b_f)
            e_pot += float(np.sum(np.where(m_cc, b_f * g_cc * (1.0 - np.cos(wrap_angle(th_mr - th_m))), 0.0)))
        if np.any(m_cf):
            g_cf = kirchhoff_conductance(jxi[:, None, :], jx_s, cf_dist)
            e_pot += float(np.sum(np.where(m_cf[:, None, :], g_cf * (1.0 - np.cos(wrap_angle(th_r - th_m[:, None, :]))), 0.0)))
        if np.any(m_fc):
            g_fc = kirchhoff_conductance(jxi_r[:, None, :], jx_s, cf_dist)
            e_pot += float(np.sum(np.where(m_fc[:, None, :], g_fc * (1.0 - np.cos(wrap_angle(th_mr[:, None, :] - th_l))), 0.0)))
        # Vertical seams
        fu, fd = fine_mask, np.roll(fine_mask, -1, axis=0)
        v_ff, v_cc, v_cf, v_fc = fu & fd, (~fu) & (~fd), (~fu) & fd, fu & (~fd)
        th_u = th4[:, b - 1, :, :]
        th_d = np.roll(th4[:, 0, :, :], -1, axis=0)
        jy_s = jy4[:, b - 1, :, :]
        th_md = np.roll(th_m, -1, axis=0)
        jyi_d = np.roll(jyi, -1, axis=0)
        if np.any(v_ff):
            e_pot += float(np.sum(np.where(v_ff[:, :, None], jy_s * (1.0 - np.cos(th_d - th_u - a_y)), 0.0)))
        if np.any(v_cc):
            g_cc = kirchhoff_conductance(0.5 * (jyi + jyi_d), jyb, b_f)
            e_pot += float(np.sum(np.where(v_cc, b_f * g_cc * (1.0 - np.cos(wrap_angle(th_md - th_m - a_cc))), 0.0)))
        if np.any(v_cf):
            g_cf = kirchhoff_conductance(jyi[:, :, None], jy_s, cf_dist)
            e_pot += float(np.sum(np.where(v_cf[:, :, None], g_cf * (1.0 - np.cos(wrap_angle(th_d - th_m[:, :, None] - a_cf))), 0.0)))
        if np.any(v_fc):
            g_fc = kirchhoff_conductance(jyi_d[:, :, None], jy_s, cf_dist)
            e_pot += float(np.sum(np.where(v_fc[:, :, None], g_fc * (1.0 - np.cos(wrap_angle(th_md[:, :, None] - th_u - a_cf))), 0.0)))
        return e_pot, e_kin

    def _project_coarse_state_to_fine() -> None:
        """Mirror coarse phase, velocity, interior bonds, and coarse-coarse seam bonds onto fine arrays."""
        cmask4 = (~is_fine)[:, None, :, None]
        th4_v = th.reshape(m_side, b, m_side, b)
        v4_v = v.reshape(m_side, b, m_side, b)
        kx4_v = kx.reshape(m_side, b, m_side, b)
        ky4_v = ky.reshape(m_side, b, m_side, b)
        th4_v[:] = np.where(cmask4, th_c[:, None, :, None], th4_v)
        v4_v[:] = np.where(cmask4, v_c[:, None, :, None], v4_v)
        kx4_v[:, :, :, :-1] = np.where(cmask4, kx_int_c[:, None, :, None], kx4_v[:, :, :, :-1])
        ky4_v[:, :-1, :, :] = np.where(cmask4, ky_int_c[:, None, :, None], ky4_v[:, :-1, :, :])
        cc_x = ((~is_fine) & (~np.roll(is_fine, -1, axis=1)))[:, None, :]
        cc_y = ((~is_fine) & (~np.roll(is_fine, -1, axis=0)))[:, :, None]
        kx4_v[:, :, :, b - 1] = np.where(cc_x, kx_bar[:, None, :], kx4_v[:, :, :, b - 1])
        ky4_v[:, b - 1, :, :] = np.where(cc_y, ky_bar[:, :, None], ky4_v[:, b - 1, :, :])

    ff_cur, fc_cur = _mixed_forces(th, kx, ky, th_c, kx_int_c, ky_int_c, kx_bar, ky_bar)
    adaptive_mode = mode in (
        "kirchhoff_kinetic_neutral",
        "kirchhoff_full",
        "kirchhoff_full_matched_mask",
        "rigid_lift",
        "rigid_matched_mask",
        "frozen_k",
    )

    for step in range(n_steps):
        # 2nd-order exponential-damping Velocity-Verlet Strang step
        vf_half = c1 * v + c2 * ff_cur
        vc_half = c1 * v_c + c2 * fc_cur
        th_new = th + dt * vf_half
        th_c_new = th_c + dt * vc_half
        if not frozen_k:
            th_mid = 0.5 * (th + th_new)
            th_c_mid = 0.5 * (th_c + th_c_new)
            d1 = _mixed_clr_drifts(th_mid, th_c_mid, kx, ky, kx_int_c, ky_int_c, kx_bar, ky_bar)
            d2 = _mixed_clr_drifts(
                th_mid,
                th_c_mid,
                kx + 0.5 * dt * d1[0],
                ky + 0.5 * dt * d1[1],
                kx_int_c + 0.5 * dt * d1[2],
                ky_int_c + 0.5 * dt * d1[3],
                kx_bar + 0.5 * dt * d1[4],
                ky_bar + 0.5 * dt * d1[5],
            )
            kx = kx + dt * d2[0]
            ky = ky + dt * d2[1]
            kx_int_c = kx_int_c + dt * d2[2]
            ky_int_c = ky_int_c + dt * d2[3]
            kx_bar = kx_bar + dt * d2[4]
            ky_bar = ky_bar + dt * d2[5]
        th, th_c = th_new, th_c_new
        ff_new, fc_new = _mixed_forces(th, kx, ky, th_c, kx_int_c, ky_int_c, kx_bar, ky_bar)
        v = c1 * vf_half + c2 * ff_new
        v_c = c1 * vc_half + c2 * fc_new
        ff_cur, fc_cur = ff_new, fc_new

        # Vectorized mirror of coarse blocks onto fine-view arrays for exact native readout
        _project_coarse_state_to_fine()

        n_fine_blks = int(np.sum(is_fine))
        n_coarse_blks = (m_side * m_side) - n_fine_blks
        active_dof_trace.append(float((n_fine_blks * b * b + n_coarse_blks) / float(side_l * side_l)))

        # Bidirectional adaptive zoom check (or exact matched-mask replay for equal-DOF counterfactual)
        if adaptive_mode and ((step + 1) % split_interval == 0):
            macro_th, macro_v = _current_macro_state(is_fine, th, v)
            if forced_mask_trace is not None and (step in forced_mask_trace):
                target_mask = forced_mask_trace[step]
                to_split = (~is_fine) & target_mask
                to_merge = is_fine & (~target_mask)
            else:
                w_cur = None if is_wave_packet else _plaquette_winding_2d(th, a_y)
                disp_m, mia_m, msa_m, vstd_m, wcnt_m, mki_m = _all_block_metrics_fine(w_cur)
                fine_hot = is_fine & ((wcnt_m > 0) | (mia_m > split_ang_thresh) | (disp_m > split_disp_thresh) | (vstd_m > split_vstd_thresh))
                fine_warm = fine_hot | (is_fine & ((mia_m > halo_hold_ang) | (disp_m > halo_hold_disp) | (vstd_m > halo_hold_vstd)))
                fine_calm = (
                    is_fine
                    & (~fine_warm)
                    & (wcnt_m == 0)
                    & (disp_m < merge_disp_thresh)
                    & (mia_m < merge_ang_thresh)
                    & (msa_m < merge_ang_thresh + 0.14)
                    & (vstd_m < merge_vstd_thresh)
                    & (mki_m > merge_k_floor)
                )
                adj_hot_m = (
                    np.roll(fine_hot, 1, axis=0)
                    | np.roll(fine_hot, -1, axis=0)
                    | np.roll(fine_hot, 1, axis=1)
                    | np.roll(fine_hot, -1, axis=1)
                )
                g_l = np.abs(wrap_angle(np.roll(macro_th, 1, axis=1) - macro_th)) / b_f
                g_r = np.abs(wrap_angle(np.roll(macro_th, -1, axis=1) - macro_th)) / b_f
                g_u = np.abs(wrap_angle(np.roll(macro_th, 1, axis=0) - macro_th + a_cc)) / b_f
                g_d = np.abs(wrap_angle(np.roll(macro_th, -1, axis=0) - macro_th - a_cc)) / b_f
                max_grad_m = np.maximum(np.maximum(g_l, g_r), np.maximum(g_u, g_d))
                dv_l = np.abs(np.roll(macro_v, 1, axis=1) - macro_v) / b_f
                dv_r = np.abs(np.roll(macro_v, -1, axis=1) - macro_v) / b_f
                dv_u = np.abs(np.roll(macro_v, 1, axis=0) - macro_v) / b_f
                dv_d = np.abs(np.roll(macro_v, -1, axis=0) - macro_v) / b_f
                max_dv_m = np.maximum(np.maximum(dv_l, dv_r), np.maximum(dv_u, dv_d))
                to_split = (
                    (~is_fine)
                    & ((step - last_switch_step) >= min_dwell_steps)
                    & (adj_hot_m | (max_grad_m > split_ang_thresh) | (max_dv_m > split_dv_thresh))
                )
                hold_mask = fine_warm.copy()
                for dy_h, dx_h in ((-1, 0), (1, 0), (0, -1), (0, 1)):
                    hold_mask |= np.roll(np.roll(fine_warm, dy_h, axis=0), dx_h, axis=1)
                to_merge = is_fine & fine_calm & (~hold_mask) & ((step - last_switch_step) >= min_dwell_steps)

            # Execute splits simultaneously from synchronous pre-split snapshot (measuring exact mixed-topology energy jump!)
            any_topology_change = False
            if np.any(to_split):
                e_pot_before, e_kin_before = _mixed_mechanical_energy(
                    th, v, kx, ky, th_c, v_c, kx_int_c, ky_int_c, kx_bar, ky_bar, is_fine
                )
                th_snap = th.copy()
                v_snap = v.copy()
                old_fine = is_fine.copy()
                n_batch_splits = 0
                for by in range(m_side):
                    for bx in range(m_side):
                        if to_split[by, bx]:
                            _lift_block(step, by, bx, old_fine, th_snap, v_snap, macro_th, macro_v)
                            is_fine[by, bx] = True
                            dwell_times.append(int(step - last_switch_step[by, bx]))
                            last_switch_step[by, bx] = step
                            n_splits += 1
                            n_batch_splits += 1
                            any_topology_change = True
                            if ever_coarse[by, bx]:
                                was_coarse_then_fine[by, bx] = True
                e_pot_after, e_kin_after = _mixed_mechanical_energy(
                    th, v, kx, ky, th_c, v_c, kx_int_c, ky_int_c, kx_bar, ky_bar, is_fine
                )
                split_pot_jumps.append((e_pot_after - e_pot_before) / float(n_batch_splits))
                split_kin_jumps.append((e_kin_after - e_kin_before) / float(n_batch_splits))

            # Execute calm-wake merges (updating ever_coarse on EVERY merge so F->C->F->C is tracked!)
            if np.any(to_merge):
                for by in range(m_side):
                    for bx in range(m_side):
                        if to_merge[by, bx]:
                            _sync_block_to_coarse(by, bx)
                            ys = slice(by * b, (by + 1) * b)
                            xs = slice(bx * b, (bx + 1) * b)
                            th[ys, xs] = th_c[by, bx]
                            v[ys, xs] = v_c[by, bx]
                            is_fine[by, bx] = False
                            ever_coarse[by, bx] = True
                            dwell_times.append(int(step - last_switch_step[by, bx]))
                            last_switch_step[by, bx] = step
                            n_merges += 1
                            any_topology_change = True
                            if was_coarse_then_fine[by, bx]:
                                completed_cfc[by, bx] = True

            if record_mask_trace:
                mask_trace[step] = is_fine.copy()

            if any_topology_change:
                ff_cur, fc_cur = _mixed_forces(th, kx, ky, th_c, kx_int_c, ky_int_c, kx_bar, ky_bar)

    # Project final post-transition coarse state (including interior & coarse-coarse seam bonds)
    # so returned kx/ky and final_active_dof reflect any final-step splits or merges exactly.
    _project_coarse_state_to_fine()
    n_fine_final = int(np.sum(is_fine))
    n_coarse_final = (m_side * m_side) - n_fine_final
    final_active_dof = float((n_fine_final * b * b + n_coarse_final) / float(side_l * side_l))

    return {
        "th": th,
        "v": v,
        "kx": kx,
        "ky": ky,
        "is_fine": is_fine,
        "mask_trace": mask_trace,
        "n_splits": int(n_splits),
        "n_merges": int(n_merges),
        "cfc_blocks": int(np.sum(completed_cfc)),
        "min_dwell": int(min(dwell_times)) if dwell_times else int(n_steps),
        "mean_active_dof": float(np.mean(active_dof_trace)),
        "peak_active_dof": float(np.max(active_dof_trace)),
        "final_active_dof": final_active_dof,
        "max_kkt_th": float(max(kkt_th_resids)) if kkt_th_resids else 0.0,
        "max_kkt_v": float(max(kkt_v_resids)) if kkt_v_resids else 0.0,
        "max_mom_lift": float(max(mom_lift_resids)) if mom_lift_resids else 0.0,
        "min_xy_saving": float(min(xy_savings)) if xy_savings else 0.0,
        "mean_xy_saving": float(np.mean(xy_savings)) if xy_savings else 0.0,
        "mean_split_pot_jump": float(np.mean(split_pot_jumps)) if split_pot_jumps else 0.0,
        "max_split_kin_jump": float(max(abs(x) for x in split_kin_jumps)) if split_kin_jumps else 0.0,
        "mean_split_kin_jump": float(np.mean(split_kin_jumps)) if split_kin_jumps else 0.0,
        "split_cf_full_th": float(np.mean(split_cf_full_th)) if split_cf_full_th else 0.0,
        "split_cf_pos_th": float(np.mean(split_cf_pos_th)) if split_cf_pos_th else 0.0,
        "split_cf_rig_th": float(np.mean(split_cf_rig_th)) if split_cf_rig_th else 0.0,
        "split_cf_full_v": float(np.mean(split_cf_full_v)) if split_cf_full_v else 0.0,
        "split_cf_pos_v": float(np.mean(split_cf_pos_v)) if split_cf_pos_v else 0.0,
        "split_cf_rig_v": float(np.mean(split_cf_rig_v)) if split_cf_rig_v else 0.0,
        "split_cf_full_e": float(np.mean(split_cf_full_e)) if split_cf_full_e else 0.0,
        "split_cf_pos_e": float(np.mean(split_cf_pos_e)) if split_cf_pos_e else 0.0,
        "split_cf_rig_e": float(np.mean(split_cf_rig_e)) if split_cf_rig_e else 0.0,
    }


def _evaluate_against_gt(
    res: Dict[str, Any],
    gt: Dict[str, Any],
    far_mask: np.ndarray,
    j_eq: float,
    mass: float,
    block_b: int,
) -> Dict[str, float]:
    """Compute matched native endpoint errors and radiated ripple diagnostics against fine GT."""
    e_th = wrap_angle(res["th"] - gt["th"])
    e_v = res["v"] - gt["v"]
    ekx = res["kx"] - gt["kx"]
    eky = res["ky"] - gt["ky"]

    th_rms = float(np.sqrt(np.mean(e_th * e_th)))
    v_rms = float(np.sqrt(np.mean(e_v * e_v)))
    k_rms = float(np.sqrt(0.5 * (np.mean(ekx * ekx) + np.mean(eky * eky))))
    e_rad = _total_diff_wave_energy(e_th, e_v, gt["kx"], gt["ky"], mass)
    e_highk = _highk_fft_energy(e_th, e_v, j_eq, mass, block_b)

    # Far-field quiet-zone ripple energy & living bond bruising
    e_kin_far = 0.5 * mass * float(np.sum((e_v * e_v)[far_mask]))
    dx = wrap_angle(np.roll(e_th, -1, axis=1) - e_th)
    dy = wrap_angle(np.roll(e_th, -1, axis=0) - e_th)
    jx = log_i0(gt["kx"])
    jy = log_i0(gt["ky"])
    e_pot_far = 0.5 * float(np.sum((jx * dx * dx)[far_mask]) + np.sum((jy * dy * dy)[far_mask]))
    e_far = e_kin_far + e_pot_far
    k_far_rms = float(np.sqrt(0.5 * (np.mean((ekx * ekx)[far_mask]) + np.mean((eky * eky)[far_mask]))))
    return {
        "th_rms": th_rms,
        "v_rms": v_rms,
        "k_rms": k_rms,
        "e_rad": e_rad,
        "e_highk": e_highk,
        "e_far": e_far,
        "k_far_rms": k_far_rms,
    }


# ---------------------------------------------------------------------------
# 5. Gate 2, Gate 3, Gate 4 World Runners
# ---------------------------------------------------------------------------


def _init_living_bonds(
    rng: np.random.Generator, th0: np.ndarray, a_y: float, r_eff: float, k_pert: float
) -> Tuple[np.ndarray, np.ndarray]:
    """Initialize living bonds cleanly near local alignment-adjusted equilibrium."""
    k_eq = find_u1_clr_equilibrium(r_eff, c=1.0)
    cx = np.cos(np.roll(th0, -1, axis=1) - th0)
    cy = np.cos(np.roll(th0, -1, axis=0) - th0 - a_y)
    # Smooth local equilibrium seed (strictly positive) + small deterministic heterogeneity
    kx0 = np.clip(k_eq * (0.45 + 0.55 * np.maximum(cx, 0.0)) + rng.normal(0.0, k_pert, size=th0.shape), 0.35, None)
    ky0 = np.clip(k_eq * (0.45 + 0.55 * np.maximum(cy, 0.0)) + rng.normal(0.0, k_pert, size=th0.shape), 0.35, None)
    return kx0, ky0


def run_gate2_world(world: Dict[str, Any]) -> Tuple[Dict[str, Any], Dict[str, np.ndarray]]:
    """Gate 2: Driven fluxon operating-regime sweep (2A) + isolated pure-damping intervention (2B)."""
    side_l = int(world["side_l"])
    block_b = int(world["block_b"])
    mass = float(world["mass"])
    r_eff = float(world["r_eff"])
    eta_k = float(world["eta_k"])
    h1_pin = float(world["h1_pin"])
    k_eq = find_u1_clr_equilibrium(r_eff, c=1.0)
    j_eq = log_i0(k_eq)

    # --- Gate 2A: Four driven 2pi Josephson fluxon operating regimes (uniform dt = 0.05) ---
    reg_out: Dict[str, Dict[str, Any]] = {}
    arrays: Dict[str, np.ndarray] = {}
    for reg in world["regimes"]:
        lbl = reg["label"]
        gamma = float(reg["gamma"])
        tau_mag = float(reg["tau_drive"])
        dt = float(reg["dt"])
        n_steps = int(reg["n_steps"])
        sign = int(world["sign"])
        tau_eff = -float(sign) * tau_mag

        rng = rng_stream(int(world["seed"]), DOMAIN_SIM_INIT)
        th0, v0 = _init_fluxon_periodic(
            side_l,
            float(world["x0"]),
            sign,
            float(world["y_mod_amp"]),
            float(world["y_mod_phase"]),
            j_eq,
            h1_pin,
            mass,
            gamma,
            tau_mag,
        )
        kx0, ky0 = _init_living_bonds(rng, th0, 0.0, r_eff, float(world["k_pert"]))

        gt = run_inertial_hybrid_2d(
            th0, v0, kx0, ky0, block_b, mass, gamma, r_eff, eta_k, h1_pin, tau_eff, 0.0,
            dt, n_steps, "fine_gt", record_snapshots=True
        )
        x_start = _estimate_fluxon_x(th0)
        x_end = _estimate_fluxon_x(gt["th"])
        travel = abs((x_end - x_start + 0.5 * side_l) % side_l - 0.5 * side_l)
        far_mask = _far_field_mask_x(side_l, x_end, radius=6.0)

        kn = run_inertial_hybrid_2d(
            th0, v0, kx0, ky0, block_b, mass, gamma, r_eff, eta_k, h1_pin, tau_eff, 0.0,
            dt, n_steps, "kirchhoff_kinetic_neutral", gt_snapshots=gt["snapshots"], record_mask_trace=True
        )
        kf = run_inertial_hybrid_2d(
            th0, v0, kx0, ky0, block_b, mass, gamma, r_eff, eta_k, h1_pin, tau_eff, 0.0,
            dt, n_steps, "kirchhoff_full"
        )
        rl = run_inertial_hybrid_2d(
            th0, v0, kx0, ky0, block_b, mass, gamma, r_eff, eta_k, h1_pin, tau_eff, 0.0,
            dt, n_steps, "rigid_lift"
        )
        rm = run_inertial_hybrid_2d(
            th0, v0, kx0, ky0, block_b, mass, gamma, r_eff, eta_k, h1_pin, tau_eff, 0.0,
            dt, n_steps, "rigid_matched_mask", forced_mask_trace=kn["mask_trace"]
        )
        ekn = _evaluate_against_gt(kn, gt, far_mask, j_eq, mass, block_b)
        ef = _evaluate_against_gt(kf, gt, far_mask, j_eq, mass, block_b)
        er = _evaluate_against_gt(rl, gt, far_mask, j_eq, mass, block_b)
        em = _evaluate_against_gt(rm, gt, far_mask, j_eq, mass, block_b)
        w_gt = _fluxon_winding_count(gt["th"])
        reg_out[lbl] = {
            "gamma": gamma,
            "travel": float(travel),
            "gt_winding": int(w_gt),
            "kn_winding_ok": int(_fluxon_winding_count(kn["th"]) == w_gt),
            "kf_winding_ok": int(_fluxon_winding_count(kf["th"]) == w_gt),
            "rl_winding_ok": int(_fluxon_winding_count(rl["th"]) == w_gt),
            "kn_n_splits": kn["n_splits"],
            "kn_n_merges": kn["n_merges"],
            "kn_mean_dof": kn["mean_active_dof"],
            "rl_mean_dof": rl["mean_active_dof"],
            "rm_mean_dof": rm["mean_active_dof"],
            "split_cf_full_e": kn["split_cf_full_e"],
            "split_cf_kn_e": kn["split_cf_pos_e"],
            "split_cf_rig_e": kn["split_cf_rig_e"],
            "kn_max_split_kin_jump": kn["max_split_kin_jump"],
            "kn_mean_split_pot_jump": kn["mean_split_pot_jump"],
            "kn_th_rms": ekn["th_rms"],
            "kf_th_rms": ef["th_rms"],
            "rl_th_rms": er["th_rms"],
            "rm_th_rms": em["th_rms"],
            "kn_v_rms": ekn["v_rms"],
            "kf_v_rms": ef["v_rms"],
            "rl_v_rms": er["v_rms"],
            "rm_v_rms": em["v_rms"],
            "kn_e_rad": ekn["e_rad"],
            "kf_e_rad": ef["e_rad"],
            "rl_e_rad": er["e_rad"],
            "rm_e_rad": em["e_rad"],
            "kn_e_highk": ekn["e_highk"],
            "kf_e_highk": ef["e_highk"],
            "rl_e_highk": er["e_highk"],
            "rm_e_highk": em["e_highk"],
            "kn_e_far": ekn["e_far"],
            "rl_e_far": er["e_far"],
            "rm_e_far": em["e_far"],
            "kn_k_rms": ekn["k_rms"],
            "rl_k_rms": er["k_rms"],
            "rm_k_rms": em["k_rms"],
        }
        if lbl in ("g0p05", "g0p20", "g4p00"):
            arrays[f"{world['world_id']}_{lbl}_gt_th"] = gt["th"]
            arrays[f"{world['world_id']}_{lbl}_kn_th"] = kn["th"]
            arrays[f"{world['world_id']}_{lbl}_rl_th"] = rl["th"]
            arrays[f"{world['world_id']}_{lbl}_kn_v"] = kn["v"]
            arrays[f"{world['world_id']}_{lbl}_rl_v"] = rl["v"]

    # --- Gate 2B: Isolated single-parameter pure-damping intervention (ONLY gamma varies!) ---
    # Identical (th0, v0, kx0, ky0), h1 = 0, tau = 0, dt = 0.05, n_steps = 160, and identical shared
    # split mask (recorded at gamma = 0.02) replayed across gamma in {0.02, 0.25, 2.0, 14.0}.
    rng_iso = rng_stream(int(world["seed"]), DOMAIN_GATE2B_ISO)
    th0_i, v0_i = _init_wave_packet_unidirectional(
        side_l,
        float(world["iso_x0"]),
        float(world["iso_y0"]),
        float(world["iso_amp"]),
        float(world["iso_sx"]),
        float(world["iso_sy"]),
        float(world["iso_kx0"]),
        float(world["iso_ky0"]),
        j_eq,
        mass,
    )
    kx0_i, ky0_i = _init_living_bonds(rng_iso, th0_i, 0.0, r_eff, float(world["k_pert"]))
    iso_dt = float(world["iso_dt"])
    iso_steps = int(world["iso_n_steps"])
    # Record shared split schedule once at lightly damped gamma = 0.02
    ref_iso = run_inertial_hybrid_2d(
        th0_i, v0_i, kx0_i, ky0_i, block_b, mass, 0.02, r_eff, 0.30, 0.0, 0.0, 0.0,
        iso_dt, iso_steps, "kirchhoff_kinetic_neutral", is_wave_packet=True, record_mask_trace=True
    )
    shared_mask = ref_iso["mask_trace"]
    iso_out: Dict[str, Dict[str, Any]] = {}
    far_all = np.ones((side_l, side_l), dtype=bool)
    for iso_lbl, iso_gam in world["iso_gammas"]:
        gt_i = run_inertial_hybrid_2d(
            th0_i, v0_i, kx0_i, ky0_i, block_b, mass, float(iso_gam), r_eff, 0.30, 0.0, 0.0, 0.0,
            iso_dt, iso_steps, "fine_gt", is_wave_packet=True
        )
        kn_i = run_inertial_hybrid_2d(
            th0_i, v0_i, kx0_i, ky0_i, block_b, mass, float(iso_gam), r_eff, 0.30, 0.0, 0.0, 0.0,
            iso_dt, iso_steps, "kirchhoff_kinetic_neutral", is_wave_packet=True, forced_mask_trace=shared_mask
        )
        rm_i = run_inertial_hybrid_2d(
            th0_i, v0_i, kx0_i, ky0_i, block_b, mass, float(iso_gam), r_eff, 0.30, 0.0, 0.0, 0.0,
            iso_dt, iso_steps, "rigid_matched_mask", is_wave_packet=True, forced_mask_trace=shared_mask
        )
        ekn_i = _evaluate_against_gt(kn_i, gt_i, far_all, j_eq, mass, block_b)
        erm_i = _evaluate_against_gt(rm_i, gt_i, far_all, j_eq, mass, block_b)
        iso_out[iso_lbl] = {
            "gamma": float(iso_gam),
            "shared_n_splits": int(kn_i["n_splits"]),
            "shared_mean_dof": float(kn_i["mean_active_dof"]),
            "kn_th_rms": ekn_i["th_rms"],
            "rm_th_rms": erm_i["th_rms"],
            "kn_v_rms": ekn_i["v_rms"],
            "rm_v_rms": erm_i["v_rms"],
            "kn_e_rad": ekn_i["e_rad"],
            "rm_e_rad": erm_i["e_rad"],
            "kn_e_highk": ekn_i["e_highk"],
            "rm_e_highk": erm_i["e_highk"],
        }

    rec = {
        "world_id": world["world_id"],
        "gate": "gate2_damping_crossover",
        "seed": int(world["seed"]),
        "regimes": reg_out,
        "isolated_damping": iso_out,
    }
    return rec, arrays


def run_gate3_world(world: Dict[str, Any]) -> Tuple[Dict[str, Any], Dict[str, np.ndarray]]:
    """Gate 3: Lightly damped living topological & soliton zoo (driven fluxons + 2D Sine-Gordon pulses)."""
    side_l = int(world["side_l"])
    block_b = int(world["block_b"])
    mass = float(world["mass"])
    gamma = float(world["gamma"])
    r_eff = float(world["r_eff"])
    eta_k = float(world["eta_k"])
    h1_pin = float(world["h1_pin"])
    a_y = float(world["a_y"])
    dt = float(world["dt"])
    n_steps = int(world["n_steps"])
    subtype = str(world["subtype"])
    is_pulse = (subtype == "sg_pulse")
    k_eq = find_u1_clr_equilibrium(r_eff, c=1.0)
    j_eq = log_i0(k_eq)
    rng = rng_stream(int(world["seed"]), DOMAIN_SIM_INIT)

    if is_pulse:
        tau_eff = 0.0
        th0, v0 = _init_sg_pulse_unidirectional(
            side_l,
            float(world["x0"]),
            float(world["y0"]),
            float(world["amp"]),
            float(world["sigma_x"]),
            float(world["sigma_y"]),
            float(world["kx0"]),
            float(world["ky0"]),
            j_eq,
            h1_pin,
            mass,
        )
    else:
        sign = int(world["sign"])
        tau_mag = float(world["tau_drive"])
        tau_eff = -float(sign) * tau_mag
        th0, v0 = _init_fluxon_periodic(
            side_l,
            float(world["x0"]),
            sign,
            float(world["y_mod_amp"]),
            float(world["y_mod_phase"]),
            j_eq,
            h1_pin,
            mass,
            gamma,
            tau_mag,
        )
    kx0, ky0 = _init_living_bonds(rng, th0, a_y, r_eff, float(world["k_pert"]))

    gt = run_inertial_hybrid_2d(
        th0, v0, kx0, ky0, block_b, mass, gamma, r_eff, eta_k, h1_pin, tau_eff, a_y,
        dt, n_steps, "fine_gt", record_snapshots=True, is_wave_packet=is_pulse
    )

    if is_pulse:
        c0 = _estimate_packet_center(th0, v0, j_eq, mass)
        c1 = _estimate_packet_center(gt["th"], gt["v"], j_eq, mass)
        travel = _torus_dist(c0, c1, side_l)
        far_mask = _far_field_mask_from_center(side_l, c1[0], c1[1], 7.0)
        gt_wind_ref = 0
    else:
        x_start = _estimate_fluxon_x(th0)
        x_end = _estimate_fluxon_x(gt["th"])
        travel = abs((x_end - x_start + 0.5 * side_l) % side_l - 0.5 * side_l)
        far_mask = _far_field_mask_x(side_l, x_end, radius=6.0)
        gt_wind_ref = _fluxon_winding_count(gt["th"])

    # Run kirchhoff_kinetic_neutral first to record exact equal-DOF mask trace for rigid_matched_mask!
    modes = (
        "kirchhoff_kinetic_neutral",
        "kirchhoff_full",
        "rigid_lift",
        "rigid_matched_mask",
        "frozen_k",
        "static_mask",
        "uniform_coarse",
    )
    m_res: Dict[str, Dict[str, Any]] = {}
    saved_arrays: Dict[str, np.ndarray] = {
        f"{world['world_id']}_gt_th": gt["th"],
        f"{world['world_id']}_gt_v": gt["v"],
    }
    kn_mask_trace: Optional[Dict[int, np.ndarray]] = None
    for m_name in modes:
        snaps = gt["snapshots"] if m_name == "kirchhoff_kinetic_neutral" else None
        f_trace = kn_mask_trace if m_name == "rigid_matched_mask" else None
        out = run_inertial_hybrid_2d(
            th0, v0, kx0, ky0, block_b, mass, gamma, r_eff, eta_k, h1_pin, tau_eff, a_y,
            dt, n_steps, m_name,
            gt_snapshots=snaps,
            is_wave_packet=is_pulse,
            record_mask_trace=(m_name == "kirchhoff_kinetic_neutral"),
            forced_mask_trace=f_trace,
        )
        if m_name == "kirchhoff_kinetic_neutral":
            kn_mask_trace = out["mask_trace"]
        ev = _evaluate_against_gt(out, gt, far_mask, j_eq, mass, block_b)
        if is_pulse:
            w_ok = 1
            cm = _estimate_packet_center(out["th"], out["v"], j_eq, mass)
            core_err = _torus_dist(cm, c1, side_l)
        else:
            w_ok = int(_fluxon_winding_count(out["th"]) == gt_wind_ref)
            core_err = abs((_estimate_fluxon_x(out["th"]) - x_end + 0.5 * side_l) % side_l - 0.5 * side_l)
        m_res[m_name] = {
            **ev,
            "winding_ok": w_ok,
            "core_err": float(core_err),
            "n_splits": out["n_splits"],
            "n_merges": out["n_merges"],
            "cfc_blocks": out["cfc_blocks"],
            "min_dwell": out["min_dwell"],
            "mean_active_dof": out["mean_active_dof"],
            "peak_active_dof": out["peak_active_dof"],
            "final_active_dof": out["final_active_dof"],
            "max_kkt_th": out["max_kkt_th"],
            "max_kkt_v": out["max_kkt_v"],
            "max_mom_lift": out["max_mom_lift"],
            "min_xy_saving": out["min_xy_saving"],
            "mean_xy_saving": out["mean_xy_saving"],
            "mean_split_pot_jump": out["mean_split_pot_jump"],
            "max_split_kin_jump": out["max_split_kin_jump"],
            "mean_split_kin_jump": out["mean_split_kin_jump"],
            "split_cf_full_th": out["split_cf_full_th"],
            "split_cf_kn_th": out["split_cf_pos_th"],
            "split_cf_rig_th": out["split_cf_rig_th"],
            "split_cf_full_v": out["split_cf_full_v"],
            "split_cf_kn_v": out["split_cf_pos_v"],
            "split_cf_rig_v": out["split_cf_rig_v"],
            "split_cf_full_e": out["split_cf_full_e"],
            "split_cf_kn_e": out["split_cf_pos_e"],
            "split_cf_rig_e": out["split_cf_rig_e"],
        }
        if m_name in ("kirchhoff_kinetic_neutral", "kirchhoff_full", "rigid_lift"):
            saved_arrays[f"{world['world_id']}_{m_name}_th"] = out["th"]
            saved_arrays[f"{world['world_id']}_{m_name}_v"] = out["v"]

    rec = {
        "world_id": world["world_id"],
        "gate": "gate3_inertial_zoo",
        "subtype": subtype,
        "seed": int(world["seed"]),
        "travel": float(travel),
        "modes": m_res,
    }
    return rec, saved_arrays


def run_gate4_world(world: Dict[str, Any]) -> Tuple[Dict[str, Any], Dict[str, np.ndarray]]:
    """Gate 4: Ultra-low-damping unidirectional wave-packet echo chamber & passivity / equal-DOF audit."""
    side_l = int(world["side_l"])
    block_b = int(world["block_b"])
    mass = float(world["mass"])
    gamma = float(world["gamma"])
    r_eff = float(world["r_eff"])
    eta_k = float(world["eta_k"])
    dt = float(world["dt"])
    n_steps = int(world["n_steps"])
    k_eq = find_u1_clr_equilibrium(r_eff, c=1.0)
    j_eq = log_i0(k_eq)
    rng = rng_stream(int(world["seed"]), DOMAIN_SIM_INIT)

    th0, v0 = _init_wave_packet_unidirectional(
        side_l,
        float(world["x0"]),
        float(world["y0"]),
        float(world["amp"]),
        float(world["sigma_x"]),
        float(world["sigma_y"]),
        float(world["kx0"]),
        float(world["ky0"]),
        j_eq,
        mass,
    )
    kx0, ky0 = _init_living_bonds(rng, th0, 0.0, r_eff, float(world["k_pert"]))

    gt = run_inertial_hybrid_2d(
        th0, v0, kx0, ky0, block_b, mass, gamma, r_eff, eta_k, 0.0, 0.0, 0.0,
        dt, n_steps, "fine_gt", record_snapshots=True, is_wave_packet=True
    )
    c0 = _estimate_packet_center(th0, v0, j_eq, mass)
    c1 = _estimate_packet_center(gt["th"], gt["v"], j_eq, mass)
    travel = _torus_dist(c0, c1, side_l)
    far_mask = _far_field_mask_from_center(side_l, c1[0], c1[1], 7.0)

    modes = (
        "kirchhoff_kinetic_neutral",
        "kirchhoff_full",
        "kirchhoff_full_matched_mask",
        "rigid_lift",
        "rigid_matched_mask",
        "frozen_k",
        "uniform_coarse",
    )
    m_res: Dict[str, Dict[str, Any]] = {}
    saved_arrays: Dict[str, np.ndarray] = {
        f"{world['world_id']}_gt_th": gt["th"],
        f"{world['world_id']}_gt_v": gt["v"],
    }
    kn_mask_trace: Optional[Dict[int, np.ndarray]] = None
    for m_name in modes:
        snaps = gt["snapshots"] if m_name == "kirchhoff_kinetic_neutral" else None
        f_trace = kn_mask_trace if m_name in ("rigid_matched_mask", "kirchhoff_full_matched_mask") else None
        out = run_inertial_hybrid_2d(
            th0, v0, kx0, ky0, block_b, mass, gamma, r_eff, eta_k, 0.0, 0.0, 0.0,
            dt, n_steps, m_name,
            gt_snapshots=snaps,
            is_wave_packet=True,
            record_mask_trace=(m_name == "kirchhoff_kinetic_neutral"),
            forced_mask_trace=f_trace,
        )
        if m_name == "kirchhoff_kinetic_neutral":
            kn_mask_trace = out["mask_trace"]
        ev = _evaluate_against_gt(out, gt, far_mask, j_eq, mass, block_b)
        m_res[m_name] = {
            **ev,
            "n_splits": out["n_splits"],
            "n_merges": out["n_merges"],
            "cfc_blocks": out["cfc_blocks"],
            "min_dwell": out["min_dwell"],
            "mean_active_dof": out["mean_active_dof"],
            "peak_active_dof": out["peak_active_dof"],
            "final_active_dof": out["final_active_dof"],
            "max_kkt_th": out["max_kkt_th"],
            "max_kkt_v": out["max_kkt_v"],
            "max_mom_lift": out["max_mom_lift"],
            "min_xy_saving": out["min_xy_saving"],
            "mean_xy_saving": out["mean_xy_saving"],
            "mean_split_pot_jump": out["mean_split_pot_jump"],
            "max_split_kin_jump": out["max_split_kin_jump"],
            "mean_split_kin_jump": out["mean_split_kin_jump"],
            "split_cf_full_e": out["split_cf_full_e"],
            "split_cf_kn_e": out["split_cf_pos_e"],
            "split_cf_rig_e": out["split_cf_rig_e"],
            "split_cf_full_th": out["split_cf_full_th"],
            "split_cf_rig_th": out["split_cf_rig_th"],
            "split_cf_full_v": out["split_cf_full_v"],
            "split_cf_rig_v": out["split_cf_rig_v"],
        }
        if m_name in ("kirchhoff_kinetic_neutral", "kirchhoff_full", "rigid_lift"):
            saved_arrays[f"{world['world_id']}_{m_name}_th"] = out["th"]
            saved_arrays[f"{world['world_id']}_{m_name}_v"] = out["v"]

    rec = {
        "world_id": world["world_id"],
        "gate": "gate4_wave_packet",
        "seed": int(world["seed"]),
        "travel": float(travel),
        "modes": m_res,
    }
    return rec, saved_arrays
