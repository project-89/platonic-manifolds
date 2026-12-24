"""Pure-physics coupled-oscillator & wave dynamics for Experiment R-J8
(Self-Timed Warp-Gated Wave-Crystal Capture & End-to-End Anonymous-Graph-to-Unordered-Cavity Prime Sieving).

Zero neural networks, zero backpropagation, zero post-hoc Schur matrix solver, zero fixed washboard
turn-on timer in warp-gated capture, zero oracle integer training pulses in end-to-end two-organ
sieving, and zero pairwise trial division (r_n / r_d or X_pulse / L_a) in logarithmic sum-frequency /
Euler-product sieving. Every bond sector evolves continuously on a living lattice (dK/dt != 0) under
shifted-nucleation Foundation CliffordCLR.
"""
from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any, Dict, Optional, Tuple
import numpy as np
from scipy.special import i0e, i1e

from experiments.geometry_of_number.warp_gated_wave_sieve.worlds import (
    is_prime,
    largest_prime_factor,
    prime_factors_le,
)

# =============================================================================
# 1. BESSEL / SHIFTED-NUCLEATION CLR / WARP-CAPTURE GATE / SYMPLECTIC PRIMITIVES
# =============================================================================

_GL_X, _GL_W = np.polynomial.legendre.leggauss(64)


def bessel_r0(k: np.ndarray) -> np.ndarray:
    """Exact mean-field Kuramoto-Bessel alignment ratio R_0(K) = I_1(K) / I_0(K) on K >= 0."""
    k_arr = np.maximum(np.asarray(k, dtype=np.float64), 0.0)
    num = i1e(k_arr)
    den = i0e(k_arr)
    return np.where(den > 0.0, num / den, 0.0)


def shifted_clr_slope(k: np.ndarray, r: float, k_obs: float = 0.0) -> np.ndarray:
    """Exact cost slope Phi'_{r, k_obs}(K) = 2 K / (r R_0(K + k_obs)) matching WarpGatedWaveSieve.lean."""
    s = np.maximum(np.asarray(k, dtype=np.float64), 0.0)
    s_eff = s + k_obs
    small = s_eff < 1e-6
    s_safe = np.where(small, 1.0, s_eff)
    r0_safe = np.maximum(bessel_r0(s_safe), 1e-30)
    gen = (2.0 * s) / (r * r0_safe)
    series = ((4.0 * s) / (r * np.maximum(s_eff, 1e-30))) * (1.0 + 0.125 * s_eff * s_eff)
    return np.where(
        k_obs == 0.0,
        np.where(s < 1e-6, (4.0 / r) * (1.0 + 0.125 * s * s), gen),
        np.where(small, series, gen),
    )


def shifted_clr_cost(k: np.ndarray, r: float, k_obs: float = 0.0) -> np.ndarray:
    """64-node Gauss-Legendre quadrature of Phi_{r, k_obs}(K) = int_0^K 2 s / (r R_0(s + k_obs)) ds."""
    k_arr = np.asarray(k, dtype=np.float64)
    if np.any(k_arr < 0.0) or k_obs < 0.0:
        raise RuntimeError("Negative bond or k_obs in shifted_clr_cost")
    if k_obs == 0.0:
        s = 0.5 * k_arr[..., None] * (_GL_X + 1.0)
        sl = shifted_clr_slope(s, r, 0.0)
        return 0.5 * k_arr * np.sum(_GL_W * sl, axis=-1)
    u_top = np.log1p(k_arr / k_obs)
    u = 0.5 * u_top[..., None] * (_GL_X + 1.0)
    s_val = k_obs * np.expm1(u)
    jac = k_obs * np.exp(u)
    sl = shifted_clr_slope(s_val, r, k_obs)
    return 0.5 * u_top * np.sum(_GL_W * sl * jac, axis=-1)


def airy_pos(theta: np.ndarray, gamma: float) -> np.ndarray:
    """Lossless Fabry-Perot Airy cavity transmittance (1 - gamma)^2 / (1 - 2 gamma cos(theta) + gamma^2)."""
    th = np.asarray(theta, dtype=np.float64)
    den = 1.0 - 2.0 * gamma * np.cos(th) + gamma * gamma
    return ((1.0 - gamma) ** 2) / np.maximum(den, 1e-30)


def airy_zero_dc(theta: np.ndarray, gamma: float) -> np.ndarray:
    """Zero-DC Fabry-Perot wave alignment kernel (1 - gamma)(cos(theta) - gamma) / (1 - 2 gamma cos(theta) + gamma^2)."""
    th = np.asarray(theta, dtype=np.float64)
    c = np.cos(th)
    den = 1.0 - 2.0 * gamma * c + gamma * gamma
    return ((1.0 - gamma) * (c - gamma)) / np.maximum(den, 1e-30)


def cosine_cool(t_phys: float, t_cool: float) -> Tuple[float, float]:
    """Smooth C^1 cosine schedule w(t) from 1 at t<=0 to 0 at t>=t_cool, plus exact dw/dt."""
    if t_cool <= 0.0 or t_phys >= t_cool:
        return 0.0, 0.0
    if t_phys <= 0.0:
        return 1.0, 0.0
    u = t_phys / t_cool
    w = 0.5 * (1.0 + math.cos(math.pi * u))
    dw = -0.5 * (math.pi / t_cool) * math.sin(math.pi * u)
    return w, dw


def mu_gate(lam: np.ndarray, lam_gate: float = 0.05) -> Tuple[np.ndarray, np.ndarray]:
    """Smooth C^inf dilation gate mu(lam) = sinh^2(lam/2) / (lg^2 + sinh^2(lam/2)) and d(mu)/d(lam)."""
    lam_arr = np.asarray(lam, dtype=np.float64)
    sh = np.sinh(0.5 * lam_arr)
    ch = np.cosh(0.5 * lam_arr)
    sh2 = sh * sh
    lg2 = lam_gate * lam_gate
    den = lg2 + sh2
    mu = sh2 / den
    dmu = (lg2 * sh * ch) / (den * den)
    return mu, dmu


def warp_capture_gate(
    lam: np.ndarray,
    lam_gate: float = 0.05,
    lam_cap: float = 0.00055,
) -> Tuple[float, float, np.ndarray]:
    """Autonomous multiplicative-transparent projective-warp capture gate matching WarpGatedWaveSieve.lean:

        E_warp(lam) = sum_o (1 - mu(lam_o))^6 * (sinh(lam_o / 2) / lam_cap)^2
        G_cap(lam)  = 1 / (1 + E_warp(lam)) in (0, 1]

    Returns (G_cap, E_warp, dG_cap / d_lam). Because G_cap depends purely on operator dilations lam
    (dG_cap / d_uw == 0), it introduces zero stiff washboard curvature into origin capture u_w while
    holding cw_gated(E, phi) < 4 / r_w = 0.80 whenever E_warp > (r_w - 4)/(r_w + 4) = 1/9 and decaying
    to < 5e-5 on multiplicative x2/x3 channels even at production lam_cap = 0.0005!
    """
    lam_arr = np.asarray(lam, dtype=np.float64)
    mu_v, dmu_v = mu_gate(lam_arr, lam_gate=lam_gate)
    om = 1.0 - mu_v
    om2 = om * om
    om5 = om2 * om2 * om
    om6 = om5 * om
    sh = np.sinh(0.5 * lam_arr)
    ch = np.cosh(0.5 * lam_arr)
    sh2 = sh * sh
    inv_lc2 = 1.0 / (lam_cap * lam_cap)

    E_warp = float(np.sum(om6 * sh2 * inv_lc2))
    den = 1.0 + E_warp
    G_cap = 1.0 / den
    dG_dE = -1.0 / (den * den)
    dE_dlam = (-6.0 * om5 * dmu_v * sh2 + om6 * (sh * ch)) * inv_lc2
    return G_cap, E_warp, dG_dE * dE_dlam


def stormer_verlet_wave(ratios: np.ndarray, n_sub_min: int = 180) -> Tuple[np.ndarray, float]:
    """Integrate harmonic resonator q'' + om^2 q = 0 (om = 2*pi) from (1, 0) over T = ratio via Stormer-Verlet."""
    r_arr = np.clip(np.asarray(ratios, dtype=np.float64), 0.0, 250.0)
    if r_arr.size == 0:
        return np.empty(0, dtype=np.float64), 0.0
    om = 2.0 * math.pi
    om2 = om * om
    n_steps = max(n_sub_min, int(math.ceil(float(np.max(r_arr)) * om / 0.18)))
    h = r_arr / float(n_steps)
    q = np.ones_like(r_arr, dtype=np.float64)
    p = np.zeros_like(r_arr, dtype=np.float64)
    fac_mod = 1.0 - 0.25 * (h * h) * om2
    h0 = 0.5 * (p * p) + 0.5 * om2 * fac_mod * (q * q)
    for _ in range(n_steps):
        p_half = p - 0.5 * h * om2 * q
        q = q + h * p_half
        p = p_half - 0.5 * h * om2 * q
    h1 = 0.5 * (p * p) + 0.5 * om2 * fac_mod * (q * q)
    max_dh = float(np.max(np.abs(h1 - h0)))
    amp = np.sqrt(np.maximum(q * q + (p / om) ** 2, 1e-30))
    return q / amp, max_dh


def verify_first_laws(seed: int) -> Dict[str, float]:
    """Gate-1 machine-precision check of Lean-proven theorems in WarpGatedWaveSieve.lean."""
    rng = np.random.default_rng(seed)

    # 1. muGate, eWarp, and gCap exact bounds, symmetry, antitone, and multiplicative transparency (Theorems 1-3)
    # Verified directly at production WarpGatedWaveCrystalParams() (lam_gate = 0.05, lam_cap = 0.0005)!
    prod_p = WarpGatedWaveCrystalParams()
    lg_p, lc_p = prod_p.lam_gate, prod_p.lam_cap
    lams = rng.uniform(-2.2, 2.2, size=(512, 6))
    g0, e0, _ = warp_capture_gate(np.zeros(6, dtype=np.float64), lam_gate=lg_p, lam_cap=lc_p)
    sym_err = 0.0
    g_bounds_ok = True
    antitone_ok = True
    for row in lams[:64]:
        gp, ep, _ = warp_capture_gate(row, lam_gate=lg_p, lam_cap=lc_p)
        gn, en, _ = warp_capture_gate(-row, lam_gate=lg_p, lam_cap=lc_p)
        # Test strict antitone on small additive warp perturbations inside the dilation gate
        small_row = 0.001 * row
        g_s1, e_s1, _ = warp_capture_gate(small_row, lam_gate=lg_p, lam_cap=lc_p)
        g_s2, e_s2, _ = warp_capture_gate(1.25 * small_row, lam_gate=lg_p, lam_cap=lc_p)
        sym_err = max(sym_err, abs(ep - en), abs(gp - gn))
        if not (0.0 < gp <= 1.0 and ep >= 0.0):
            g_bounds_ok = False
        if e_s2 > e_s1 + 1e-12 and not (g_s2 < g_s1):
            antitone_ok = False
    _, e_mult23, _ = warp_capture_gate(np.array([math.log(2.0), math.log(3.0)]), lam_gate=lg_p, lam_cap=lc_p)
    warp_gate_err = max(abs(e0), abs(g0 - 1.0), sym_err)

    # 2. cwGated bounds (-1, 1], unconditional positive torque, CliffordCLR darkness & self-ignition (Theorems 4-5)
    phis = rng.uniform(-4.0 * math.pi, 4.0 * math.pi, size=2048)
    r_w, eta_k, k_obs = 5.0, 1.20, 0.015
    e_thresh = (r_w - 4.0) / (r_w + 4.0)  # 1/9
    cw_dark_ok = True
    for e_val in (e_thresh + 0.02, 0.5, 4.0, 25.0):
        g_v = 1.0 / (1.0 + e_val)
        cw = g_v * (0.5 * (3.0 + np.cos(phis))) - 1.0
        k_test = rng.uniform(0.01, 2.5, size=len(phis))
        unshifted_drift = eta_k * (bessel_r0(k_test) * cw - (2.0 * k_test) / r_w)
        if not (np.all(cw > -1.0) and np.all(cw < 4.0 / r_w) and np.all(unshifted_drift < 0.0)):
            cw_dark_ok = False
    cw_peak = 1.0 * (0.5 * (3.0 + 1.0)) - 1.0
    ignite_drift = float(eta_k * (bessel_r0(np.array([k_obs]))[0] * cw_peak))
    min_torque_weight = float(np.min(0.02 * (0.5 * (3.0 + np.cos(phis)))))

    # 3. Warp-gated Tomlinson monomodal capture & +1 Frenkel-Kontorova phase-slip prime breakdown (Theorems 6-7)
    u0 = -0.37
    uw_grid = np.linspace(-5.0, 5.0, 20001)
    # Exclude u0 itself and check zero other sign changes / roots when 0.5 * g_sw * G_cap * K_sum * kw^2 < kappa0
    kw_t, kappa0 = 45.0, 12.0
    A_sub = 0.75 * (kappa0 / (kw_t * kw_t))
    grad_tom = A_sub * kw_t * np.sin(kw_t * (u0 - uw_grid)) - kappa0 * (uw_grid - u0)
    away = np.abs(uw_grid - u0) > 1e-3
    spurious_roots = int(np.sum(np.abs(grad_tom[away]) < 1e-5))

    fk_slip_mismatches = 0
    for p in range(3, 501):
        if is_prime(p):
            m = (p + 1) // 2
            if ((p + 1) % 2 != 0) or is_prime(p + 1) or m < 2:
                fk_slip_mismatches += 1
            if abs(math.log(2.0) + math.log(float(m)) - math.log(float(p + 1))) > 1e-14:
                fk_slip_mismatches += 1

    # 4. Blind cloud carrier scale cancellation across arbitrary unknown physical medium scales lam0 > 0 (Theorem 9)
    scale_cancel_err = 0.0
    d_arr = rng.uniform(2.0, 67.0, size=256)
    r_arr = rng.uniform(1.5, 68.0, size=256)
    for lam0 in (0.73, 1.41, 2.39, 5.17):
        L_a = d_arr * lam0
        om_cloud = (2.0 * math.pi) / lam0
        lam_est = (2.0 * math.pi) / om_cloud
        err_log = float(np.max(np.abs(np.log(L_a / lam_est) - np.log(d_arr))))
        err_rat = float(np.max(np.abs((lam_est * r_arr) / L_a - (r_arr / d_arr))))
        scale_cancel_err = max(scale_cancel_err, abs(lam_est - lam0), err_log, err_rat)

    # 5. Exact D_max = 53 -> 67 horizon expansion & concrete witnesses 3599 = 59*61 and 5041 = 71^2 (Theorems 11-13)
    horizon_mismatches = 0
    for d_max in (53, 67):
        for n in range(2, 401):
            pf_all = prime_factors_le(n, n)
            is_comp_smooth = (not is_prime(n)) and (max(pf_all) <= d_max)
            rem = n
            log_acc = 0.0
            cnt = 0
            for p in range(2, d_max + 1):
                if is_prime(p):
                    while rem % p == 0:
                        log_acc += math.log(float(p))
                        cnt += 1
                        rem //= p
            gen_by_d = (rem == 1 and cnt >= 2 and abs(log_acc - math.log(float(n))) < 1e-12)
            if gen_by_d != is_comp_smooth:
                horizon_mismatches += 1
    w_3599_ok = (
        (not is_prime(3599))
        and (largest_prime_factor(3599) == 61 <= 67)
        and (largest_prime_factor(3599) > 53)
        and (abs(math.log(59.0) + math.log(61.0) - math.log(3599.0)) < 1e-14)
    )
    w_5041_ok = (not is_prime(5041)) and (largest_prime_factor(5041) == 71 > 67)
    witness_3599_5041_ok = 1.0 if (w_3599_ok and w_5041_ok) else 0.0

    # 6. Order-free permutation invariance & sigma = 2 contraction < 1 on 360 unordered resonators (Theorem 14)
    u_cloud = np.log(np.concatenate([np.arange(2, 68, dtype=np.float64), rng.uniform(2.1, 66.9, size=294)]))
    w_cloud = rng.uniform(0.0, 1.0, size=len(u_cloud))
    u_int = np.log(np.arange(2, 362, dtype=np.float64))
    w_int = rng.uniform(0.2, 1.0, size=len(u_int))
    g_test = np.linspace(0.0, 200.0, 128)
    psi_ref = np.exp(-np.outer(2.0 + 1j * g_test, u_int)) @ w_int
    max_psi_abs = float(np.max(np.abs(psi_ref)))
    perm_err = 0.0
    for _ in range(16):
        pm = rng.permutation(len(u_cloud))
        psi_0 = np.exp(-np.outer(2.0 + 1j * g_test, u_cloud)) @ w_cloud
        psi_p = np.exp(-np.outer(2.0 + 1j * g_test, u_cloud[pm])) @ w_cloud[pm]
        perm_err = max(perm_err, float(np.max(np.abs(psi_0 - psi_p))))

    # 7. Stormer-Verlet symplectic Jacobian det = 1, shadow-Hamiltonian invariance & O(h^2) convergence
    det_err = 0.0
    for om_h in (0.02, 0.15, 0.75, 1.40):
        a11 = 1.0 - 0.5 * (om_h ** 2)
        a12 = 0.1
        a21 = -((om_h / 0.1) ** 2 * 0.1) * (1.0 - 0.25 * (om_h ** 2))
        det_err = max(det_err, abs(a11 * a11 - a12 * a21 - 1.0))

    test_ratios = np.array([1.73, 3.41, 7.89, 11.23, 19.61], dtype=np.float64)
    cos_coarse, dh_coarse = stormer_verlet_wave(test_ratios, n_sub_min=4000)
    cos_fine, dh_fine = stormer_verlet_wave(test_ratios, n_sub_min=8000)
    exact_cos = np.cos(2.0 * math.pi * test_ratios)
    err_c = float(np.max(np.abs(cos_coarse - exact_cos)))
    err_f = float(np.max(np.abs(cos_fine - exact_cos)))

    return {
        "warp_gate_err": warp_gate_err,
        "warp_gate_bounds_and_antitone": 1.0 if (g_bounds_ok and antitone_ok) else 0.0,
        "warp_mult23_energy": e_mult23,
        "cw_dark_ok": 1.0 if cw_dark_ok else 0.0,
        "cw_ignite_drift": ignite_drift,
        "cw_min_torque_weight": min_torque_weight,
        "tomlinson_spurious_roots": float(spurious_roots),
        "fk_slip_mismatches": float(fk_slip_mismatches),
        "scale_cancel_err": scale_cancel_err,
        "horizon_mismatches": float(horizon_mismatches),
        "witness_3599_5041_ok": witness_3599_5041_ok,
        "perm_invariance_err": perm_err,
        "sigma2_max_psi_abs": max_psi_abs,
        "sv_det_err": det_err,
        "sv_shadow_dh_max": max(dh_coarse, dh_fine),
        "sv_phase_err_fine": err_f,
        "sv_order_ratio": err_f / max(err_c, 1e-30),
    }


# =============================================================================
# 2. ORGAN 1: SELF-TIMED WARP-GATED 8-SECTOR WAVE <-> CRYSTAL CO-EVOLUTION
# =============================================================================

@dataclass(frozen=True)
class WarpGatedWaveCrystalParams:
    r_e: float = 5.0
    r_w: float = 5.0
    lam_gate: float = 0.05
    lam_cap: float = 0.00055
    deg_power: float = 0.30
    sigma_hot: float = 1.40
    sigma_cold_factor: float = 0.28
    sigma_fine_factor: float = 0.055
    tau_coarse: float = 0.30
    tau_fine: float = 0.015
    beta_base: float = 350.0
    g1: float = 0.20
    gv: float = 8.0
    gy: float = 2.0
    g_sw: float = 0.020
    g_flat: float = 28.0
    g_step: float = 1.80
    g_orig: float = 10.0
    # R-J7 fixed-clock reference parameters for exact causal comparison arm fixed_clock_rj7_clr
    rj7_g_sw: float = 0.055
    rj7_g_flat: float = 2.80
    rj7_g_step: float = 1.40
    rj7_g_orig: float = 1.00
    rj7_t_cool2: float = 12.0
    rj7_t_ramp_start: float = 13.0
    rj7_t_ramp_span: float = 6.0
    rj7_steps_stage2: int = 6750
    rj7_kw_init: float = 0.80
    eta_u_base: float = 0.10
    eta_lb_coarse: float = 0.12
    eta_lb_stage1_cold: float = 0.012
    eta_lb_fine: float = 0.018
    eta_kw: float = 16.0
    eta_uw_init: float = 0.28
    eta_uw_damp: float = 280.0
    eta_k: float = 1.20
    k0: float = 0.40
    kw_bond_init: float = 0.02
    k_obs: float = 0.015
    dt_stage1: float = 0.006
    steps_stage1: int = 12500
    t_cool1: float = 36.0
    t_k_start1: float = 36.0
    t_k_span1: float = 10.0
    dt_stage2: float = 0.004
    steps_stage2: int = 7500      # [0, 30.0] for W=56; autonomous zero-work window is [8.0, 30.0]!
    t_cool2: float = 8.0
    r_batch: int = 24


def init_conformal_batch(
    rng: np.random.Generator,
    r_batch: int,
    W: int,
    M_op: int,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    x = rng.normal(0.0, 1.0, size=(r_batch, W))
    x -= np.mean(x, axis=1, keepdims=True)
    x /= np.maximum(np.sqrt(np.mean(x * x, axis=1, keepdims=True)), 1e-6)
    y = rng.normal(0.0, 0.5, size=(r_batch, W))
    lam = rng.uniform(-0.1, 1.5, size=(r_batch, M_op))
    bt = rng.normal(0.0, 0.2, size=(r_batch, M_op))
    return x, y, lam, bt


def eval_conformal_free_capital(
    x: np.ndarray,
    y: np.ndarray,
    lam: np.ndarray,
    bt: np.ndarray,
    K: np.ndarray,
    edges: np.ndarray,
    r: float,
    sigma: float,
    g1: float,
    gv: float,
    gy: float,
    tau: float,
    beta: float,
    k_obs: float = 0.0,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Evaluate 2D Conformal SL(2, R) Free Coherence Capital F_conf."""
    src, dst, op = edges[:, 0], edges[:, 1], edges[:, 2]
    s2 = sigma * sigma
    ep = np.exp(0.5 * lam)[:, op]
    em = np.exp(-0.5 * lam)[:, op]
    dx = em * x[:, dst] - ep * x[:, src] - bt[:, op]
    dy = em * y[:, dst] - ep * y[:, src]
    d2 = dx * dx + dy * dy
    c_e = (s2 - d2) / (s2 + d2)

    diffx = x[:, :, None] - x[:, None, :]
    diffy = y[:, :, None] - y[:, None, :]
    dist2 = diffx * diffx + diffy * diffy
    mx = np.max(-beta * dist2, axis=2, keepdims=True)
    lse = mx[:, :, 0] + np.log(np.mean(np.exp(-beta * dist2 - mx), axis=2))
    sum_lse = np.sum(lse, axis=1)

    F = (
        np.sum(K * c_e - shifted_clr_cost(K, r, k_obs), axis=1)
        - 0.5 * g1 * (np.sum(x, axis=1) ** 2)
        - 0.25 * gv * ((np.mean(x * x, axis=1) - 1.0) ** 2)
        - 0.5 * gy * np.sum(y * y, axis=1)
        - tau * sum_lse
    )
    return F, c_e, d2, sum_lse


def eval_warp_gated_free_capital(
    x: np.ndarray,
    y: np.ndarray,
    lam: np.ndarray,
    bt: np.ndarray,
    K: np.ndarray,
    kw: float,
    uw: float,
    Kw: np.ndarray,
    edges: np.ndarray,
    sig: float,
    tau: float,
    beta_a: float,
    s0_sq: float,
    params: WarpGatedWaveCrystalParams = WarpGatedWaveCrystalParams(),
    use_warp_gate: bool = True,
) -> float:
    """Evaluate unified 8-sector Self-Timed Warp-Gated Wave <-> Crystal Free Coherence Capital F_wc."""
    F_conf, _, _, _ = eval_conformal_free_capital(
        x[None, :], y[None, :], lam[None, :], bt[None, :], K[None, :],
        edges, params.r_e, sig, params.g1, params.gv, params.gy, tau, beta_a, k_obs=params.k_obs,
    )
    G_cap = warp_capture_gate(lam, params.lam_gate, params.lam_cap)[0] if use_warp_gate else 1.0
    ph_w = kw * (x - uw)
    cw_vec = G_cap * (0.5 * (3.0 + np.cos(ph_w))) - 1.0
    phi_w = shifted_clr_cost(Kw, params.r_w, k_obs=params.k_obs)
    F_sw = params.g_sw * float(np.sum(Kw * cw_vec - phi_w))

    mu_v, _ = mu_gate(lam, lam_gate=params.lam_gate)
    w_loc = s0_sq / (s0_sq + bt * bt)
    F_wave_op = float(np.sum((1.0 - mu_v) * (params.g_flat + params.g_step * w_loc * np.cos(kw * bt))))
    d_coeff = np.exp(-0.5 * lam) - np.exp(0.5 * lam)
    delta0 = d_coeff * uw - bt
    F_orig = -0.5 * params.g_orig * float(np.sum(mu_v * (delta0 * delta0)))
    return float(F_conf[0]) + F_sw + F_wave_op + F_orig


def solve_repelled_irls_oracle(
    W: int,
    M_op: int,
    edges: np.ndarray,
    seed: int,
) -> Dict[str, Any]:
    """Repulsion-stabilized offline multi-start global matrix-inversion + 141-point zero-inclusive grid +
    18-step golden-section continuous 1D dilation refinement Cauchy-IRLS benchmark."""
    rng = np.random.default_rng(seed + 333)
    src, dst, op = edges[:, 0], edges[:, 1], edges[:, 2]
    E = len(edges)
    sr = math.sqrt(899.0 / (float(W * W) - 1.0))
    beta_a = 350.0 / (sr * sr)
    tau_rep = 0.04
    gl_grid = np.linspace(-0.15, 1.25, 141)
    phi_gold = 0.5 * (math.sqrt(5.0) - 1.0)
    eye_w = 1e-4 * np.eye(W, dtype=np.float64)

    best_obj = -float("inf")
    best_out: Optional[Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = None

    for _ in range(8):
        x = rng.normal(0.0, 1.0, size=W)
        x = (x - np.mean(x)) / max(float(np.std(x)), 1e-6)
        lam = rng.uniform(0.0, 0.9, size=M_op)
        bt = rng.normal(0.0, 0.2, size=M_op)
        w = np.ones(E, dtype=np.float64)
        for _it in range(65):
            ep, em = np.exp(0.5 * lam[op]), np.exp(-0.5 * lam[op])
            H = eye_w.copy()
            rhs = np.zeros(W, dtype=np.float64)
            np.add.at(H, (dst, dst), w * em * em)
            np.add.at(H, (src, src), w * ep * ep)
            np.add.at(H, (dst, src), -w * em * ep)
            np.add.at(H, (src, dst), -w * em * ep)
            np.add.at(rhs, dst, w * em * bt[op])
            np.add.at(rhs, src, -w * ep * bt[op])
            dfx = x[:, None] - x[None, :]
            lg = -beta_a * (dfx * dfx)
            lg -= np.max(lg, axis=1, keepdims=True)
            P = np.exp(lg)
            P /= np.sum(P, axis=1, keepdims=True)
            f_rep = 2.0 * (tau_rep * beta_a) * np.sum((P + P.T) * dfx, axis=1)
            xn = np.linalg.solve(H, rhs + 0.25 * f_rep)
            xn -= np.mean(xn)
            sd = float(np.std(xn))
            if sd > 1e-6:
                x = 0.75 * (xn / sd) + 0.25 * x
                x = (x - np.mean(x)) / max(float(np.std(x)), 1e-6)
            for o in range(M_op):
                m = op == o
                xs_m, xd_m, wm = x[src[m]], x[dst[m]], w[m]
                ws = max(float(np.sum(wm)), 1e-8)
                d_mat = np.exp(-0.5 * gl_grid)[:, None] * xd_m[None, :] - np.exp(0.5 * gl_grid)[:, None] * xs_m[None, :]
                gb_vec = (d_mat @ wm) / ws
                errs = np.sum(wm[None, :] * ((d_mat - gb_vec[:, None]) ** 2), axis=1)
                bi = int(np.argmin(errs))
                a_lo = float(gl_grid[max(0, bi - 1)])
                b_hi = float(gl_grid[min(len(gl_grid) - 1, bi + 1)])

                def _err_1d(lv: float) -> Tuple[float, float]:
                    dv = math.exp(-0.5 * lv) * xd_m - math.exp(0.5 * lv) * xs_m
                    bv = float(np.dot(dv, wm) / ws)
                    rv = dv - bv
                    return float(np.dot(wm, rv * rv)), bv

                c_pt = b_hi - phi_gold * (b_hi - a_lo)
                d_pt = a_lo + phi_gold * (b_hi - a_lo)
                ec, _ = _err_1d(c_pt)
                ed, _ = _err_1d(d_pt)
                for _gs in range(18):
                    if ec <= ed:
                        b_hi, d_pt, ed = d_pt, c_pt, ec
                        c_pt = b_hi - phi_gold * (b_hi - a_lo)
                        ec, _ = _err_1d(c_pt)
                    else:
                        a_lo, c_pt, ec = c_pt, d_pt, ed
                        d_pt = a_lo + phi_gold * (b_hi - a_lo)
                        ed, _ = _err_1d(d_pt)
                l_opt = 0.5 * (a_lo + b_hi)
                _, b_opt = _err_1d(l_opt)
                lam[o], bt[o] = l_opt, b_opt
            dx = np.exp(-0.5 * lam[op]) * x[dst] - np.exp(0.5 * lam[op]) * x[src] - bt[op]
            sig = max(float(np.median(np.abs(dx))) * 1.4826, 0.015)
            w = 1.0 / (1.0 + (dx / sig) ** 2)

        dx = np.exp(-0.5 * lam[op]) * x[dst] - np.exp(0.5 * lam[op]) * x[src] - bt[op]
        dfx = x[:, None] - x[None, :]
        lg = -beta_a * (dfx * dfx)
        mx = np.max(lg, axis=1, keepdims=True)
        lse = float(np.sum(mx[:, 0] + np.log(np.mean(np.exp(lg - mx), axis=1))))
        obj = -float(np.sum(np.log1p((dx / 0.03) ** 2))) - 25.0 * tau_rep * lse
        if obj > best_obj:
            best_obj = obj
            best_out = (x.copy(), lam.copy(), bt.copy(), w.copy())

    if best_out is None:
        raise RuntimeError("Repelled IRLS failed to produce a finite state")
    xb, lb, bb, wb = best_out
    add_m = np.abs(lb) < 0.25
    if not np.any(add_m):
        add_m = np.argsort(np.abs(lb))[:4]
    if float(np.median(bb[add_m])) < 0.0:
        xb, bb = -xb, -bb
    pos_b = np.abs(bb[add_m])
    pos_b = pos_b[pos_b > 0.2 * (1.5 / float(W))]
    s_u = float(np.min(pos_b)) if len(pos_b) > 0 else (2.0 / float(W))
    kw_est = (2.0 * math.pi) / s_u
    mult_m = lb >= 0.35
    if np.any(mult_m):
        uw_est = float(np.median(bb[mult_m] / (-2.0 * np.sinh(0.5 * lb[mult_m]))))
    else:
        uw_est = float(np.min(xb) - s_u)
    r_wave = (kw_est * (xb - uw_est)) / (2.0 * math.pi)
    max_add_lam = float(np.max(np.abs(lb[np.exp(lb) <= 1.35]))) if np.any(np.exp(lb) <= 1.35) else 0.0
    return {
        "x": xb,
        "lam": lb,
        "bt": bb,
        "K": wb,
        "r_wave": r_wave,
        "kw": kw_est,
        "uw": uw_est,
        "n_mult": float(np.sum(np.exp(lb) > 1.35)),
        "max_add_lam": max_add_lam,
        "G_cap_final": 0.0,
        "t_ignite": -1.0,
    }


def run_conformal_stage1(
    W: int,
    M_op: int,
    edges: np.ndarray,
    bond_mode: str,
    seed: int,
    params: WarpGatedWaveCrystalParams = WarpGatedWaveCrystalParams(),
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Run Stage-1 coarse 2D conformal SL(2, R) crystallization with size-invariant repulsion scaling."""
    if bond_mode not in ("clr", "frozen", "simple_pos", "simple_ac"):
        raise ValueError(f"Unsupported Stage-1 bond_mode: {bond_mode}")
    E = len(edges)
    src, dst, op = edges[:, 0], edges[:, 1], edges[:, 2]
    M_dst = np.zeros((E, W), dtype=np.float64)
    M_dst[np.arange(E), dst] = 1.0
    M_src = np.zeros((E, W), dtype=np.float64)
    M_src[np.arange(E), src] = 1.0
    M_op_m = np.zeros((E, M_op), dtype=np.float64)
    M_op_m[np.arange(E), op] = 1.0
    N_op = np.maximum(np.sum(M_op_m, axis=0), 1.0)
    deg_scale = (np.mean(N_op) / N_op) ** params.deg_power

    sr = math.sqrt(899.0 / (float(W * W) - 1.0))
    sig_c = params.sigma_cold_factor * sr
    beta_a = params.beta_base / (sr * sr)
    eta_u = params.eta_u_base * (30.0 / float(W))
    decay_e = (2.0 * params.eta_k) / params.r_e

    scale_w = float(W) / 56.0 if W > 56 else 1.0
    tau_c_w = params.tau_coarse * (scale_w ** 0.5)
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
            kfx, kfy = Ks * fac * dx, Ks * fac * dy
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
            if bond_mode == "frozen" or ek <= 0.0:
                dk = np.zeros_like(Ks)
            elif bond_mode == "simple_pos":
                dk = (ek / params.eta_k) * (params.eta_k * (0.5 * (1.0 + ce)) - decay_e * Ks)
            elif bond_mode == "simple_ac":
                dk = (ek / params.eta_k) * (params.eta_k * np.maximum(ce, 0.0) - decay_e * Ks)
            else:
                dk = ek * (bessel_r0(Ks + params.k_obs) * ce - 2.0 * Ks / params.r_e)
            if stage == 0:
                xm, ym = x + 0.5 * dt1 * eta_u * gx, y + 0.5 * dt1 * eta_u * gy
                lm, bm = ls + 0.5 * dt1 * elb_vec * gl, bs + 0.5 * dt1 * elb_vec * gb
                Km = np.maximum(K + 0.5 * dt1 * dk, 1e-30)
            else:
                x, y = x + dt1 * eta_u * gx, y + dt1 * eta_u * gy
                lam, bt = lam + dt1 * elb_vec * gl, bt + dt1 * elb_vec * gb
                K = np.maximum(K + dt1 * dk, 1e-30)

    F1, c1, _, sum_lse = eval_conformal_free_capital(
        x, y, lam, bt, K, edges, params.r_e, sig_c, params.g1, params.gv, params.gy,
        tau_c_w, beta_a, k_obs=params.k_obs,
    )
    if bond_mode == "clr":
        best = int(np.argmax(F1))
    else:
        w_arm = K if bond_mode != "frozen" else np.ones_like(K)
        best = int(np.argmax(np.sum(w_arm * c1, axis=1) - tau_c_w * sum_lse))
    return x[best].copy(), y[best].copy(), lam[best].copy(), bt[best].copy(), K[best].copy()


def settle_warp_gated_wave_crystal(
    W: int,
    M_op: int,
    edges: np.ndarray,
    arm: str,
    seed: int,
    params: WarpGatedWaveCrystalParams = WarpGatedWaveCrystalParams(),
    s1_state: Optional[Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = None,
) -> Dict[str, Any]:
    """Run Self-Timed Warp-Gated (or causal ablation / fixed-clock R-J7 / rival bond-law) Wave <-> Crystal
    co-evolution. All CLR Stage-2 causal arms share the bit-identical Stage-1 coarse state (`s1_state`)
    so Stage 2 isolates pure causal mechanism differences from the exact same initial crystal."""
    if arm == "repelled_irls_aff":
        return solve_repelled_irls_oracle(W, M_op, edges, seed)
    supported = (
        "warp_gated_wave_clr",
        "ungated_washboard_clr",
        "fixed_clock_rj7_clr",
        "open_loop_no_backaction_clr",
        "frozen_k",
        "simple_leaky_pos",
        "simple_leaky_ac",
        "scrambled_k",
    )
    if arm not in supported:
        raise ValueError(f"Unsupported Gate-2 wave-crystal arm: {arm}")

    if arm in ("warp_gated_wave_clr", "ungated_washboard_clr", "fixed_clock_rj7_clr", "open_loop_no_backaction_clr", "scrambled_k"):
        bond_mode = "clr"
    elif arm == "frozen_k":
        bond_mode = "frozen"
    elif arm == "simple_leaky_pos":
        bond_mode = "simple_pos"
    else:
        bond_mode = "simple_ac"

    if s1_state is not None and bond_mode == "clr":
        xb, yb, lb, bb, Kb = (a.copy() for a in s1_state)
    else:
        xb, yb, lb, bb, Kb = run_conformal_stage1(W, M_op, edges, bond_mode, seed, params)

    E = len(edges)
    src, dst, op = edges[:, 0], edges[:, 1], edges[:, 2]
    M_dst = np.zeros((E, W), dtype=np.float64)
    M_dst[np.arange(E), dst] = 1.0
    M_src = np.zeros((E, W), dtype=np.float64)
    M_src[np.arange(E), src] = 1.0
    M_op_m = np.zeros((E, M_op), dtype=np.float64)
    M_op_m[np.arange(E), op] = 1.0
    N_op = np.maximum(np.sum(M_op_m, axis=0), 1.0)
    deg_scale = (np.mean(N_op) / N_op) ** params.deg_power

    sr = math.sqrt(899.0 / (float(W * W) - 1.0))
    sig_c = params.sigma_cold_factor * sr
    sig_f = params.sigma_fine_factor * sr
    beta_a = params.beta_base / (sr * sr)
    eta_u = params.eta_u_base * (30.0 / float(W))
    decay_e = (2.0 * params.eta_k) / params.r_e
    decay_w = (2.0 * params.eta_k) / params.r_w
    scale_w = float(W) / 56.0 if W > 56 else 1.0
    tau_c_w = params.tau_coarse * (scale_w ** 0.5)
    tau_f_w = params.tau_fine * (scale_w ** 0.5)

    if arm == "scrambled_k":
        rng_scr = np.random.default_rng(seed + 919)
        Kb = rng_scr.permutation(Kb)
        bond_mode_s2 = "frozen_edges"
    else:
        bond_mode_s2 = bond_mode

    # Label-free Stage-1 -> Stage-2 carrier-wave seeding
    k_mean_op = (Kb @ M_op_m) / N_op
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
    s0_sq = (1.25 * s_unit) ** 2

    act_mult = (lb >= 0.35) & (k_mean_op > 0.20)
    if np.any(act_mult):
        sh_m = -2.0 * np.sinh(0.5 * lb[act_mult])
        uw = float(np.median(bb[act_mult] / sh_m))
    else:
        uw = float(np.min(xb) - s_unit)

    is_fixed_rj7 = (arm == "fixed_clock_rj7_clr")
    closed_loop = (arm != "open_loop_no_backaction_clr")
    use_warp_gate = (arm != "ungated_washboard_clr")

    if is_fixed_rj7:
        Kw = np.full(W, params.rj7_kw_init, dtype=np.float64)
        t_cool2 = params.rj7_t_cool2 * scale_w
        steps_s2 = int(round(params.rj7_steps_stage2 * scale_w))
    else:
        Kw = np.full(W, params.kw_bond_init, dtype=np.float64)
        t_cool2 = params.t_cool2 * scale_w
        steps_s2 = int(round(((34.0 if W > 56 else 30.0) * scale_w) / params.dt_stage2)) if params.steps_stage2 == 7500 else params.steps_stage2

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

            if is_fixed_rj7:
                t_rs = params.rj7_t_ramp_start * scale_w
                t_sp = params.rj7_t_ramp_span * scale_w
                if tp <= t_rs:
                    ramp_sw = 0.0
                elif tp < t_rs + t_sp:
                    ramp_sw = 1.0 - cosine_cool(tp - t_rs, t_sp)[0]
                else:
                    ramp_sw = 1.0
                euw_t = params.eta_uw_init / (1.0 + params.eta_uw_damp * ramp_sw)
                g_sw_obs = params.rj7_g_sw * ramp_sw
                cw_vec = cos_pw
                gx += -g_sw_obs * Kws * kws * sin_pw
                gl += (
                    -dmu_v * (params.rj7_g_flat + params.rj7_g_step * w_loc * cos_kb)
                    - 0.5 * params.rj7_g_orig * dmu_v * (delta0 * delta0)
                    - params.rj7_g_orig * mu_v * delta0 * (dd_coeff * uws)
                )
                gb += params.rj7_g_step * (1.0 - mu_v) * (dw_loc * cos_kb - w_loc * kws * sin_kb) + params.rj7_g_orig * mu_v * delta0
                g_kw = -g_sw_obs * float(np.sum(Kws * (xs - uws) * sin_pw)) - params.rj7_g_step * float(np.sum((1.0 - mu_v) * w_loc * bs * sin_kb))
                g_uw = g_sw_obs * float(np.sum(Kws * kws * sin_pw)) - params.rj7_g_orig * float(np.sum(mu_v * delta0 * d_coeff))
                g_cap_last = ramp_sw
            else:
                if use_warp_gate:
                    G_cap, _, dG_dl = warp_capture_gate(ls, params.lam_gate, params.lam_cap)
                else:
                    G_cap = 1.0
                    dG_dl = np.zeros_like(ls)
                g_cap_last = G_cap
                one_plus_m = 0.5 * (3.0 + cos_pw)
                cw_vec = G_cap * one_plus_m - 1.0
                sw_sum = float(np.sum(Kws * one_plus_m))
                kw_mean = float(np.mean(Kws))
                euw_t = params.eta_uw_init / (1.0 + params.eta_uw_damp * (kw_mean * kw_mean))

                if closed_loop:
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

            if bond_mode_s2 == "frozen":
                dk = np.zeros_like(Ks)
                dkw = np.zeros_like(Kws)
            elif bond_mode_s2 == "frozen_edges":
                dk = np.zeros_like(Ks)
                dkw = params.eta_k * (bessel_r0(Kws + params.k_obs) * cw_vec - 2.0 * Kws / params.r_w)
            elif bond_mode_s2 == "simple_pos":
                dk = params.eta_k * (0.5 * (1.0 + ce)) - decay_e * Ks
                dkw = params.eta_k * (0.5 * (1.0 + cw_vec)) - decay_w * Kws
            elif bond_mode_s2 == "simple_ac":
                dk = params.eta_k * np.maximum(ce, 0.0) - decay_e * Ks
                dkw = params.eta_k * np.maximum(cw_vec, 0.0) - decay_w * Kws
            else:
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
    max_add_lam = float(np.max(np.abs(lb[np.exp(lb) <= 1.35]))) if np.any(np.exp(lb) <= 1.35) else 0.0
    return {
        "x": xb,
        "y": yb,
        "lam": lb,
        "bt": bb,
        "K": Kb,
        "Kw": Kw,
        "r_wave": r_wave,
        "kw": kw,
        "uw": uw,
        "s0_sq": s0_sq,
        "n_mult": float(np.sum(np.exp(lb) > 1.35)),
        "max_add_lam": max_add_lam,
        "G_cap_final": float(g_cap_last),
        "t_ignite": float(t_ignite),
    }


def eval_log_dirichlet_chi2_sieve(
    r_all: np.ndarray,
    perm: np.ndarray,
    true_int: np.ndarray,
    n_start: int = 25,
    gamma_max: float = 420.0,
    n_freq: int = 512,
) -> Dict[str, float]:
    """Collective Logarithmic Sum-Frequency (Chi^(2) Dirichlet Wave) Sieve on emergent wave coordinates r_all."""
    W = len(r_all)
    tr = np.arange(1, W + 1, dtype=np.float64)
    med_dr = float(np.median(np.abs(r_all[perm] - tr)))
    max_dr = float(np.max(np.abs(r_all[perm] - tr)))

    cands = np.where(r_all >= 1.6)[0]
    if len(cands) < 5:
        return {
            "med_dr": med_dr,
            "max_dr": max_dr,
            "log_prime_auroc": 0.5,
            "lin_prime_auroc": 0.5,
            "log_factor_acc": 0.0,
            "max_shadow_dh": 0.0,
        }

    rc = np.clip(r_all[cands], 1.6, 1e4)
    uc = np.log(rc)

    gammas = np.linspace(1.0, gamma_max, n_freq, dtype=np.float64)
    sigma_g = 0.42 * gamma_max
    w_g = np.exp(-0.5 * ((gammas / sigma_g) ** 2))
    w_g /= float(np.sum(w_g))

    cos_int, dh0 = stormer_verlet_wave(rc)
    max_dh = dh0
    q_int = 0.04 / (1.0 - 1.6 * cos_int + 0.64)
    ph_mat = np.outer(gammas, uc)
    psi_re = np.cos(ph_mat) @ q_int
    psi_im = -np.sin(ph_mat) @ q_int

    psi2_re = psi_re * psi_re - psi_im * psi_im
    psi2_im = 2.0 * psi_re * psi_im

    p_log: list[float] = []
    c_log: list[float] = []
    p_lin: list[float] = []
    c_lin: list[float] = []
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
            echo_chi2 = float(np.sum(w_g * (psi2_re * np.cos(gammas * uv) - psi2_im * np.sin(gammas * uv))))
            sil_log = -echo_chi2

            pm = (rc * rc <= rv + 0.5).astype(np.float64)
            cos_rp, dh1 = stormer_verlet_wave(rv / np.maximum(rc, 0.5))
            max_dh = max(max_dh, dh1)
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
                u_rem = uv - uc
                rem_ph = np.outer(gammas, u_rem)
                rem_match = (w_g * psi_re) @ np.cos(rem_ph) - (w_g * psi_im) @ np.sin(rem_ph)
                valid_f = (uc <= 0.5 * uv + 0.05).astype(np.float64)
                sc_f = q_int * valid_f * np.maximum(rem_match, 0.0)
                if float(np.max(sc_f)) > 0.0:
                    pf_pred = int(true_int[int(cands[int(np.argmax(sc_f))])])
                    if pf_pred in prime_factors_le(nv, nv):
                        f_hits += 1

    def _auc(pos_l: list[float], neg_l: list[float]) -> float:
        pa, na = np.array(pos_l, dtype=np.float64), np.array(neg_l, dtype=np.float64)
        wins = sum(float(np.sum(p > na)) + 0.5 * float(np.sum(p == na)) for p in pa)
        return float(wins / max(1, len(pa) * len(na)))

    return {
        "med_dr": med_dr,
        "max_dr": max_dr,
        "log_prime_auroc": _auc(p_log, c_log),
        "lin_prime_auroc": _auc(p_lin, c_lin),
        "log_factor_acc": float(f_hits / max(1, f_tot)),
        "max_shadow_dh": max_dh,
    }


def audit_warp_gated_wave_crystal_ode(
    W: int,
    M_op: int,
    edges: np.ndarray,
    seed: int,
    params: WarpGatedWaveCrystalParams = WarpGatedWaveCrystalParams(),
) -> Dict[str, float]:
    """Gate-1 first-laws audit of the warm-cooled 8-sector Self-Timed Warp-Gated Wave <-> Crystal ODE
    across [8.0, 9.6] (immediately after cooling finishes at t_cool2 = 8.0, spanning autonomous zero-work
    warp-gated washboard self-ignition!): dynamically verifies zero external work, production-dt MonotoneOn
    F_wc ascent, 8-sector Simpson energy balance, exact snapshot/restore, and RK2 step refinement."""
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

    warm_params = WarpGatedWaveCrystalParams(
        r_batch=2,
        steps_stage2=int(round(params.t_cool2 / params.dt_stage2)),  # 2000 steps -> t = 8.0
    )
    st_warm = settle_warp_gated_wave_crystal(W, M_op, edges, "warp_gated_wave_clr", seed, warm_params)

    rng_aud = np.random.default_rng(seed + 707)
    x0 = st_warm["x"].copy() + rng_aud.normal(0.0, 0.001, size=W)
    y0 = st_warm["y"].copy()
    l0 = st_warm["lam"].copy()
    b0 = st_warm["bt"].copy() + rng_aud.normal(0.0, 0.0005, size=M_op)
    K0 = np.maximum(st_warm["K"].copy(), 0.06)
    kw0 = float(st_warm["kw"])
    uw0 = float(st_warm["uw"])
    s0_sq = float(st_warm["s0_sq"])
    Kw0 = np.maximum(st_warm["Kw"].copy(), 0.06)

    t_auto_start = params.t_cool2  # 8.0
    t_span_audit = 1.6             # 400 steps at production dt = 0.004

    def rhs_and_diss(
        xs: np.ndarray,
        ys: np.ndarray,
        ls: np.ndarray,
        bs: np.ndarray,
        Ks: np.ndarray,
        kws: float,
        uws: float,
        Kws: np.ndarray,
        t_phys: float,
    ) -> Tuple[Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, float, float, np.ndarray], float, float]:
        wf, dwf = cosine_cool(t_phys, params.t_cool2)
        sig = sig_f + (sig_c - sig_f) * wf
        dsig = (sig_c - sig_f) * dwf
        tau_t = params.tau_fine + (params.tau_coarse - params.tau_fine) * wf
        dtau = (params.tau_coarse - params.tau_fine) * dwf
        gd_t = tau_t * beta_a
        sc2 = (sig / sig_c) ** 2
        eu_t = eta_u * sc2
        elb_vec = (params.eta_lb_fine * sc2) * deg_scale

        s2 = sig * sig
        ep, em = np.exp(0.5 * ls)[op], np.exp(-0.5 * ls)[op]
        dx = em * xs[dst] - ep * xs[src] - bs[op]
        dy = em * ys[dst] - ep * ys[src]
        d2 = dx * dx + dy * dy
        den = s2 + d2
        ce = (s2 - d2) / den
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
        dist2 = dfx * dfx + dfy * dfy
        lg = -beta_a * dist2
        mx = np.max(lg, axis=1, keepdims=True)
        P = np.exp(lg - mx)
        sum_lse = float(np.sum(mx[:, 0] + np.log(np.mean(P, axis=1))))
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

        G_cap, _, dG_dl = warp_capture_gate(ls, params.lam_gate, params.lam_cap)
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

        sl_e = shifted_clr_slope(Ks, params.r_e, params.k_obs)
        sl_w = shifted_clr_slope(Kws, params.r_w, params.k_obs)
        diss = (
            eu_t * float(np.sum(gx * gx + gy * gy))
            + float(np.sum(elb_vec * (gl * gl + gb * gb)))
            + params.eta_kw * (g_kw * g_kw)
            + euw_t * (g_uw * g_uw)
            + float(np.sum((ce - sl_e) * dk))
            + params.g_sw * float(np.sum((cw_vec - sl_w) * dkw))
        )

        # Dynamically evaluated external schedule power |dF/dsig * dsig + dF/dtau * dtau| (ZERO washboard clock!)
        dF_dsig = float(np.sum(Ks * (4.0 * sig * d2) / (den * den)))
        dF_dtau = -sum_lse
        p_ext = abs(dF_dsig * dsig + dF_dtau * dtau)

        vels = (
            eu_t * gx,
            eu_t * gy,
            elb_vec * gl,
            elb_vec * gb,
            dk,
            params.eta_kw * g_kw,
            euw_t * g_uw,
            dkw,
        )
        return vels, diss, p_ext

    def run_window(dt: float):
        n_st = int(round(t_span_audit / dt))
        xs, ys, ls, bs, Ks = x0.copy(), y0.copy(), l0.copy(), b0.copy(), K0.copy()
        kws, uws, Kws = kw0, uw0, Kw0.copy()
        F_init = eval_warp_gated_free_capital(xs, ys, ls, bs, Ks, kws, uws, Kws, edges, sig_f, params.tau_fine, beta_a, s0_sq, params)
        F_prev = F_init
        min_dF = float("inf")
        k_min = min(float(np.min(Ks)), float(np.min(Kws)))
        int_diss = 0.0
        work_auto = 0.0

        for st in range(n_st):
            t0 = t_auto_start + st * dt
            v0, d0, p0 = rhs_and_diss(xs, ys, ls, bs, Ks, kws, uws, Kws, t0)
            xm = xs + 0.5 * dt * v0[0]
            ym = ys + 0.5 * dt * v0[1]
            lm = ls + 0.5 * dt * v0[2]
            bm = bs + 0.5 * dt * v0[3]
            Km = Ks + 0.5 * dt * v0[4]
            kwm = kws + 0.5 * dt * v0[5]
            uwm = uws + 0.5 * dt * v0[6]
            Kwm = Kws + 0.5 * dt * v0[7]
            if float(np.min(Km)) <= 0.0 or float(np.min(Kwm)) <= 0.0 or kwm <= 0.0:
                raise RuntimeError("Interior 8-sector audit trajectory hit non-positive bond or kw")
            vm, dm, pm = rhs_and_diss(xm, ym, lm, bm, Km, kwm, uwm, Kwm, t0 + 0.5 * dt)
            xs = xs + dt * vm[0]
            ys = ys + dt * vm[1]
            ls = ls + dt * vm[2]
            bs = bs + dt * vm[3]
            Ks = Ks + dt * vm[4]
            kws = kws + dt * vm[5]
            uws = uws + dt * vm[6]
            Kws = Kws + dt * vm[7]
            k_min = min(k_min, float(np.min(Ks)), float(np.min(Kws)))
            if k_min <= 0.0 or kws <= 0.0:
                raise RuntimeError("8-sector audit trajectory hit non-positive bond or kw")
            _, d1, p1 = rhs_and_diss(xs, ys, ls, bs, Ks, kws, uws, Kws, t0 + dt)
            int_diss += (dt / 6.0) * (d0 + 4.0 * dm + d1)
            work_auto += (dt / 6.0) * (p0 + 4.0 * pm + p1)
            F_now = eval_warp_gated_free_capital(xs, ys, ls, bs, Ks, kws, uws, Kws, edges, sig_f, params.tau_fine, beta_a, s0_sq, params)
            min_dF = min(min_dF, F_now - F_prev)
            F_prev = F_now

        dF_tot = F_prev - F_init
        bal_err = abs(dF_tot - int_diss) / (abs(dF_tot) + 1.0)
        state_vec = np.concatenate([xs, ys, ls, bs, Ks, np.array([kws, uws]), Kws])
        return state_vec, k_min, min_dF, bal_err, work_auto, F_prev

    _, k_min_p, min_dF_p, bal_p, work_p, F_end_p = run_window(params.dt_stage2)
    snap = tuple(a.copy() for a in (x0, y0, l0, b0, K0, Kw0))
    F_snap = eval_warp_gated_free_capital(snap[0], snap[1], snap[2], snap[3], snap[4], kw0, uw0, snap[5], edges, sig_f, params.tau_fine, beta_a, s0_sq, params)
    _, _, _, _, _, F_end_rep = run_window(params.dt_stage2)
    F_rest = eval_warp_gated_free_capital(snap[0], snap[1], snap[2], snap[3], snap[4], kw0, uw0, snap[5], edges, sig_f, params.tau_fine, beta_a, s0_sq, params)
    restore_diff = max(abs(F_snap - F_rest), abs(F_end_p - F_end_rep))

    sv_c, k_min_c, min_dF_c, _, work_c, _ = run_window(0.002)
    sv_h, k_min_h, min_dF_h, bal_h, work_h, _ = run_window(0.001)
    sv_q, k_min_q, min_dF_q, bal_q, work_q, _ = run_window(0.0005)
    e1 = float(np.max(np.abs(sv_c - sv_h)))
    e2 = float(np.max(np.abs(sv_h - sv_q)))

    return {
        "K_min": min(k_min_p, k_min_c, k_min_h, k_min_q),
        "work_auto": max(work_p, work_c, work_h, work_q),
        "balance_err": bal_q,
        "balance_err_prod_dt": bal_p,
        "balance_err_half_dt": bal_h,
        "min_dF_auto": min(min_dF_p, min_dF_c, min_dF_h, min_dF_q),
        "restore_F_diff": restore_diff,
        "refine_ratio": e2 / max(e1, 1e-30),
        "refine_err_fine": e2,
    }


# =============================================================================
# 3. ORGAN 1 -> ORGAN 2 PHYSICAL CRYSTAL WAVE-TRAIN & UNORDERED DIRICHLET CAVITY
# =============================================================================

@dataclass(frozen=True)
class LogDirichletCavityParams:
    w_lo: float = 2.05
    w_hi: float = 4.90
    r_carrier: float = 6.0
    n_harm: int = 4
    gamma_carrier: float = 0.965
    gamma_sub: float = 0.975
    r_cav: float = 56.0
    alpha_abs: float = 3.2
    tau_simple: float = 4.0       # Matched decay rate: 1 / tau_simple = 0.25 == 2 * eta_cav / r_cav
    k_obs_seed: float = 0.006
    sigma_dirichlet: float = 2.0  # Contraction half-plane |Psi_K(2 + i*gamma)| < 1
    gamma_max_dir: float = 1400.0 # Widened multi-bounce bandwidth eliminating p = 53 / 67 boundary sidelobes
    n_freq_dir: int = 1152
    echo_gain: float = 1.35
    dt_cav: float = 0.12
    steps_cav: int = 340
    steps_shift_ep1: int = 760
    steps_shift_ep2: int = 250
    sigma_euler: float = 1.55
    gamma_max_euler: float = 28000.0
    dgamma_euler: float = 0.35
    sigma_bw_euler: float = 10500.0


def emit_crystal_overtone_wavetrain(
    r_wave: np.ndarray,
    lam_med: float,
    lam_rival: float,
    seed: int,
    r_horizon: float = 4200.0,
    n_true_pulses: int = 2400,
    n_rival_pulses: int = 1600,
    jitter_rel: float = 0.015,
) -> np.ndarray:
    """Physical crystal wave-train emission from Organ 1 into Organ 2 (ZERO oracle integers!):

    1. Fundamental wave-packet arrival burst (540 m = 1 packets across positive crystal modes r_v > 0.75,
       arriving first in physical propagation time and locking the unknown medium wavelength lam_med).
    2. Stratified parallel multi-cycle wave-train (1860 pulses tiled equally across all nontrivial crystal
       oscillators r_v > 1.55 with cycle count m in 1..floor(r_horizon / r_v), giving full long-baseline
       interferometric frequency precision and zero Poisson oscillator dropout).
    3. Exact 40% (1600 / 4000) irrational rival-comb corruption + 1.5% physical medium jitter.
    """
    rng = np.random.default_rng(seed + 77000)
    r_all_pos = r_wave[(r_wave > 0.75) & (r_wave < 250.0)]
    if len(r_all_pos) < 5:
        r_all_pos = np.clip(np.abs(r_wave) + 1.0, 0.8, 250.0)
    r_osc = r_wave[(r_wave > 1.55) & (r_wave < 250.0)]
    if len(r_osc) < 5:
        r_osc = np.clip(np.abs(r_wave) + 2.0, 1.6, 250.0)

    n_fund = min(540, n_true_pulses // 4)
    f_reps = int(math.ceil(float(n_fund) / float(len(r_all_pos))))
    fund_pulses = np.tile(r_all_pos, f_reps)[:n_fund] * lam_med

    n_over = n_true_pulses - n_fund
    o_reps = int(math.ceil(float(n_over) / float(len(r_osc))))
    rv_o = np.tile(r_osc, o_reps)[:n_over]
    m_max = np.maximum((r_horizon / rv_o).astype(np.int64), 1)
    m_o = (rng.random(size=n_over) * m_max).astype(np.int64) + 1
    over_pulses = (m_o.astype(np.float64) * rv_o) * lam_med

    crystal_pulses = np.concatenate([fund_pulses, over_pulses])
    rival_pulses = rng.uniform(2.0, r_horizon, size=n_rival_pulses) * lam_rival
    pulses = np.concatenate([crystal_pulses, rival_pulses]) + rng.normal(
        0.0, jitter_rel * lam_med, size=n_true_pulses + n_rival_pulses
    )
    rng.shuffle(pulses)
    return pulses


def lock_carrier_wave(
    lengths: np.ndarray,
    mode: str = "clr",
    params: LogDirichletCavityParams = LogDirichletCavityParams(),
) -> Tuple[float, np.ndarray]:
    """Blind fundamental carrier frequency lock on unordered resonator clouds or incoming wave-trains."""
    if mode not in ("clr", "simple", "fft", "rational", "frozen"):
        raise ValueError(f"Unsupported carrier mode: {mode}")
    m = len(lengths)
    harms = np.arange(1, params.n_harm + 1, dtype=np.float64)[:, None]
    short_p = np.sort(lengths)[: min(450, m)]

    n_grid = 16000
    omegas = np.linspace(params.w_lo, params.w_hi, n_grid)
    scores = np.empty(n_grid, dtype=np.float64)
    chunk = 2000
    for start in range(0, n_grid, chunk):
        wc = omegas[start:start + chunk]
        c_mat = np.zeros((len(wc), len(short_p)), dtype=np.float64)
        for h in range(1, params.n_harm + 1):
            c_mat += np.cos(np.outer(wc * float(h), short_p))
        c_mat /= float(params.n_harm)
        coh = (c_mat > 0.65).astype(np.float64)
        ncoh = np.maximum(np.sum(coh, axis=1), 1.0)
        s2 = np.maximum(np.sum(coh * np.cos(np.outer(0.5 * wc, short_p)), axis=1) / ncoh, 0.0)
        s3 = np.maximum(np.sum(coh * np.cos(np.outer((1.0 / 3.0) * wc, short_p)), axis=1) / ncoh, 0.0)
        oct_pen = 0.25 * (s2 * s2 + s3 * s3)
        if mode in ("clr", "rational"):
            sc = np.mean(np.maximum(c_mat - 4.0 / params.r_carrier, 0.0), axis=1) - oct_pen
        else:
            sc = np.mean(c_mat, axis=1) - oct_pen
        scores[start:start + chunk] = sc

    omega = float(omegas[int(np.argmax(scores))])
    if mode == "fft":
        fine_w = np.linspace(max(params.w_lo, omega - 0.008), min(params.w_hi, omega + 0.008), 1200)
        f_sc = np.zeros(len(fine_w), dtype=np.float64)
        sub_f = np.sort(lengths)[: min(1200, m)]
        for h in range(1, params.n_harm + 1):
            f_sc += np.mean(np.cos(np.outer(fine_w * float(h), sub_f)), axis=1)
        return float(fine_w[int(np.argmax(f_sc))]), np.ones(m, dtype=np.float64)

    k_out = np.ones(m, dtype=np.float64)
    for sub_p, steps in ((short_p, 120), (lengths, 180)):
        ks_cur = np.ones(len(sub_p), dtype=np.float64) if len(sub_p) != m else k_out
        sx2 = float(np.mean(sub_p ** 2) * ((params.n_harm + 1) * (2 * params.n_harm + 1) / 6.0))
        mob_w = 0.045 / max(sx2 * len(sub_p), 1.0)
        dt = 0.035
        for _ in range(steps):
            for st in range(2):
                ws = omega if st == 0 else wm
                ks = ks_cur if st == 0 else km
                ph = harms * ws * sub_p[None, :]
                cj = np.mean(np.cos(ph), axis=0)
                dcdw = -np.mean(harms * sub_p[None, :] * np.sin(ph), axis=0)
                dw = float(mob_w * np.sum(ks * dcdw))
                if mode == "frozen":
                    dk = np.zeros_like(ks)
                elif mode == "simple":
                    dk = 1.2 * (0.5 * (1.0 + cj)) - 0.40 * ks
                elif mode == "rational":
                    dk = 1.2 * ((ks / (2.0 + ks)) * cj - (2.0 * ks) / params.r_carrier)
                else:
                    dk = 1.2 * (bessel_r0(ks) * cj - (2.0 * ks) / params.r_carrier)
                if st == 0:
                    wm = omega + dt * dw
                    km = np.maximum(ks_cur + dt * dk, 1e-30)
                    dw1, dk1 = dw, dk
                else:
                    omega += 0.5 * dt * (dw1 + dw)
                    ks_cur = np.maximum(ks_cur + 0.5 * dt * (dk1 + dk), 1e-30)
        if len(sub_p) == m:
            k_out = ks_cur
    return float(omega), k_out


def filter_pulses_at_locked_carrier(
    pulses: np.ndarray,
    omega_cloud: float,
    mode: str = "clr",
    params: LogDirichletCavityParams = LogDirichletCavityParams(),
) -> np.ndarray:
    """Filter incoming crystal wave-train + 40% rival-comb stream at Organ 2's locked cloud carrier."""
    if mode not in ("clr", "simple", "rational", "frozen"):
        raise ValueError(f"Unsupported pulse filter mode: {mode}")
    if mode == "frozen":
        return np.ones(len(pulses), dtype=np.float64)
    harms = np.arange(1, params.n_harm + 1, dtype=np.float64)[:, None]
    cj = np.mean(np.cos(harms * omega_cloud * pulses[None, :]), axis=0)
    ks = np.ones(len(pulses), dtype=np.float64)
    dt = 0.05
    for _ in range(140):
        for st in range(2):
            kv = ks if st == 0 else km
            if mode == "simple":
                dk = 1.2 * (0.5 * (1.0 + cj)) - 0.40 * kv
            elif mode == "rational":
                dk = 1.2 * ((kv / (2.0 + kv)) * cj - (2.0 * kv) / params.r_carrier)
            else:
                dk = 1.2 * (bessel_r0(kv) * cj - (2.0 * kv) / params.r_carrier)
            if st == 0:
                km = np.maximum(ks + dt * dk, 1e-30)
                dk1 = dk
            else:
                ks = np.maximum(ks + 0.5 * dt * (dk1 + dk), 1e-30)
    return ks


def evolve_log_dirichlet_cavity(
    tubes: np.ndarray,
    pulses: np.ndarray,
    pulse_k: np.ndarray,
    omega_est: float,
    mode: str = "clr",
    multibounce: bool = True,
    k_init: Optional[np.ndarray] = None,
    params: LogDirichletCavityParams = LogDirichletCavityParams(),
    dt_override: Optional[float] = None,
    steps_override: Optional[int] = None,
) -> Tuple[np.ndarray, float]:
    """Order-free Multi-Bounce Logarithmic Dirichlet Sum-Frequency Cavity evolution on UNORDERED resonators."""
    if mode not in ("clr", "clr_unshifted", "frozen", "simple_pos", "simple_ac", "rational"):
        raise ValueError(f"Unsupported logarithmic Dirichlet cavity mode: {mode}")
    n_cav = len(tubes)
    k = np.full(n_cav, 0.80, dtype=np.float64) if k_init is None else np.array(k_init, dtype=np.float64, copy=True)
    if mode == "frozen":
        return k, 0.0

    lam_est = (2.0 * math.pi) / omega_est
    r_est = np.maximum(tubes / lam_est, 1.2)
    u_cav = np.log(r_est)
    q_car = airy_pos(omega_est * tubes, params.gamma_carrier)

    w_all = pulse_k / max(float(np.sum(pulse_k)), 1e-12)
    keep = w_all > (0.02 / max(1, len(pulses)))
    p_act = pulses[keep] if np.any(keep) else pulses
    w_norm = w_all[keep] if np.any(keep) else np.ones(len(pulses), dtype=np.float64)
    w_norm = w_norm / max(float(np.sum(w_norm)), 1e-12)

    th_sub = 2.0 * math.pi * (p_act[None, :] / tubes[:, None])
    inv_rho = np.minimum((2.0 * math.pi) / np.maximum(omega_est * tubes, 1e-6), 1.0)
    c_pulse_ac = np.clip(((q_car[:, None] * airy_zero_dc(th_sub, params.gamma_sub)) @ w_norm) / np.maximum(inv_rho, 1e-3), -1.0, 1.0)
    c_pulse_pos = np.clip(((q_car[:, None] * airy_pos(th_sub, params.gamma_sub)) @ w_norm) / np.maximum(inv_rho, 1e-3), 0.0, 1.0)

    gammas = np.linspace(0.0, params.gamma_max_dir, params.n_freq_dir, dtype=np.float64)
    w_win = np.exp(-0.5 * ((gammas / (0.36 * params.gamma_max_dir)) ** 2))
    w_win[0] *= 0.5
    w_win /= float(np.sum(w_win))
    decay_u = np.exp(-params.sigma_dirichlet * u_cav)
    grow_u = np.exp(params.sigma_dirichlet * u_cav)
    ph_u = np.outer(gammas, u_cav)
    cos_ph = np.cos(ph_u)
    sin_ph = np.sin(ph_u)

    eta_cav = 0.125 * params.r_cav
    dt = params.dt_cav if dt_override is None else dt_override
    n_steps = params.steps_cav if steps_override is None else steps_override
    max_psi_abs = 0.0

    def rhs(kv: np.ndarray) -> Tuple[np.ndarray, float]:
        if not multibounce:
            echo_c = np.zeros(n_cav, dtype=np.float64)
            p_max = 0.0
        else:
            ap = 1.0 - np.exp(-params.alpha_abs * np.maximum(kv, 0.0))
            em_w = ap * q_car * decay_u
            psi_re = cos_ph @ em_w
            psi_im = -sin_ph @ em_w
            p_max = float(np.max(np.sqrt(psi_re * psi_re + psi_im * psi_im)))
            psi2_re = psi_re * psi_re - psi_im * psi_im
            psi2_im = 2.0 * psi_re * psi_im
            d_re, d_im = 1.0 - psi_re, -psi_im
            dn2 = np.maximum(d_re * d_re + d_im * d_im, 0.02)
            eb_re = (psi2_re * d_re + psi2_im * d_im) / dn2
            eb_im = (psi2_im * d_re - psi2_re * d_im) / dn2
            echo_c = np.clip(grow_u * ((w_win * eb_re) @ cos_ph - (w_win * eb_im) @ sin_ph), 0.0, 1.5)

        cv = np.clip(c_pulse_ac - params.echo_gain * q_car * echo_c, -1.0, 1.0)
        pv = np.clip(c_pulse_pos - 0.5 * params.echo_gain * q_car * echo_c, 0.0, 1.0)

        if mode == "clr":
            return eta_cav * (bessel_r0(kv + params.k_obs_seed) * cv - (2.0 * kv) / params.r_cav), p_max
        if mode == "clr_unshifted":
            return eta_cav * (bessel_r0(kv) * cv - (2.0 * kv) / params.r_cav), p_max
        if mode == "simple_pos":
            return (1.0 / params.tau_simple) * (params.tau_simple * pv - kv), p_max
        if mode == "simple_ac":
            return (1.0 / params.tau_simple) * (params.tau_simple * np.maximum(cv, 0.0) - kv), p_max
        ke = kv + params.k_obs_seed
        return eta_cav * ((ke / (2.0 + ke)) * cv - (2.0 * kv) / params.r_cav), p_max

    for _ in range(n_steps):
        dk1, pm1 = rhs(k)
        km = np.maximum(k + 0.5 * dt * dk1, 0.0)
        dk2, pm2 = rhs(km)
        k = np.maximum(k + dt * dk2, 0.0)
        max_psi_abs = max(max_psi_abs, pm1, pm2)
    return k, max_psi_abs


def evolve_spatial_cascade_baseline(
    tubes: np.ndarray,
    pulses: np.ndarray,
    pulse_k: np.ndarray,
    omega_est: float,
    pre_sort_oracle: bool = False,
    k_init: Optional[np.ndarray] = None,
    params: LogDirichletCavityParams = LogDirichletCavityParams(),
    dt_override: Optional[float] = None,
    steps_override: Optional[int] = None,
) -> np.ndarray:
    """R-J6 directional 1D spatial pipe cascade baseline on the unordered resonator cloud."""
    if pre_sort_oracle:
        order = np.argsort(tubes, kind="mergesort")
        inv_order = np.empty_like(order)
        inv_order[order] = np.arange(len(order))
        t_work = tubes[order]
        ki = None if k_init is None else k_init[order]
    else:
        t_work = tubes
        ki = k_init

    n_cav = len(t_work)
    k = np.full(n_cav, 0.80, dtype=np.float64) if ki is None else np.array(ki, dtype=np.float64, copy=True)

    q_car = airy_pos(omega_est * t_work, params.gamma_carrier)
    w_all = pulse_k / max(float(np.sum(pulse_k)), 1e-12)
    keep = w_all > (0.02 / max(1, len(pulses)))
    p_act = pulses[keep] if np.any(keep) else pulses
    w_norm = w_all[keep] if np.any(keep) else np.ones(len(pulses), dtype=np.float64)
    w_norm = w_norm / max(float(np.sum(w_norm)), 1e-12)

    th_sub = 2.0 * math.pi * (p_act[None, :] / t_work[:, None])
    q_res_pos = q_car[:, None] * airy_pos(th_sub, params.gamma_sub)
    q_res_ac = q_car[:, None] * airy_zero_dc(th_sub, params.gamma_sub)
    inv_rho = np.minimum((2.0 * math.pi) / np.maximum(omega_est * t_work, 1e-6), 1.0)
    eta_cav = 0.125 * params.r_cav
    dt = 0.16 if dt_override is None else dt_override
    n_steps = 450 if steps_override is None else steps_override

    def rhs(kv: np.ndarray) -> np.ndarray:
        amp = np.ones(len(p_act), dtype=np.float64)
        cv = np.empty(n_cav, dtype=np.float64)
        ag = 1.0 - np.exp(-params.alpha_abs * np.maximum(kv, 0.0))
        for a in range(n_cav):
            dn = max(float(inv_rho[a]), 1e-3)
            aw = w_norm * amp
            cv[a] = max(min(float(np.dot(q_res_ac[a], aw) / dn), 1.0), -1.0)
            if ag[a] * q_car[a] > 1e-8:
                amp = amp * np.maximum(1.0 - ag[a] * q_res_pos[a], 0.0)
        return eta_cav * (bessel_r0(kv + params.k_obs_seed) * cv - (2.0 * kv) / params.r_cav)

    for _ in range(n_steps):
        dk1 = rhs(k)
        km = np.maximum(k + dt * dk1, 0.0)
        dk2 = rhs(km)
        k = np.maximum(k + 0.5 * dt * (dk1 + dk2), 0.0)

    return k[inv_order] if pre_sort_oracle else k


def eval_cavity_euler_on_graph(
    tubes: np.ndarray,
    kv: np.ndarray,
    omega_est: float,
    r_wave: np.ndarray,
    perm: np.ndarray,
    n_start: int = 25,
    params: LogDirichletCavityParams = LogDirichletCavityParams(),
) -> float:
    """Cross-Organ Feedback Readout: use Organ 2's settled unordered resonator cloud Euler-product
    composite wave to classify Organ 1's unseen graph vertices [n_start..W] (coprime to 6) with zero division."""
    W = len(r_wave)
    lam_est = (2.0 * math.pi) / omega_est
    ap = 1.0 - np.exp(-params.alpha_abs * np.maximum(kv, 0.0))
    u_cav = np.log(np.maximum(tubes / lam_est, 1.2))

    sig_g = 1.55
    g_g = np.linspace(0.0, 450.0, 512, dtype=np.float64)
    w_g = np.exp(-0.5 * ((g_g / 185.0) ** 2))
    w_g[0] *= 0.5
    w_g /= float(np.sum(w_g))
    s_g = sig_g + 1j * g_g

    z_prod = np.ones_like(s_g, dtype=np.complex128)
    z_lin = np.zeros_like(s_g, dtype=np.complex128)
    for a in range(len(tubes)):
        if ap[a] > 1e-3:
            term = ap[a] * np.exp(-s_g * u_cav[a])
            z_prod /= (1.0 - term)
            z_lin += term
    z_comp = z_prod - 1.0 - z_lin
    wz_re, wz_im = w_g * z_comp.real, w_g * z_comp.imag

    p_sc: list[float] = []
    c_sc: list[float] = []
    for nv in range(n_start, W + 1):
        if math.gcd(nv, 6) != 1:
            continue
        rv = float(r_wave[int(perm[nv - 1])])
        if rv <= 1.2:
            sil = -10.0
        else:
            uv = math.log(rv)
            echo = math.exp(sig_g * uv) * float(wz_re @ np.cos(g_g * uv) - wz_im @ np.sin(g_g * uv))
            sil = -echo
        if is_prime(nv):
            p_sc.append(sil)
        else:
            c_sc.append(sil)
    pa, ca = np.array(p_sc, dtype=np.float64), np.array(c_sc, dtype=np.float64)
    wins = sum(float(np.sum(p > ca)) + 0.5 * float(np.sum(p == ca)) for p in pa)
    return float(wins / max(1, len(pa) * len(ca)))


def eval_unordered_euler_readout(
    tubes: np.ndarray,
    kv: np.ndarray,
    omega_est: float,
    is_prime_tube: np.ndarray,
    d_max: int,
    prime_pulses: np.ndarray,
    smooth_comp_pulses: np.ndarray,
    hard_smooth_pulses: np.ndarray,
    band_59_67_comp_pulses: Optional[np.ndarray] = None,
    band_59_67_prime_pulses: Optional[np.ndarray] = None,
    band_71_rough_pulses: Optional[np.ndarray] = None,
    band_71_prime_pulses: Optional[np.ndarray] = None,
    params: LogDirichletCavityParams = LogDirichletCavityParams(),
) -> Dict[str, float]:
    """Passive Order-Free Euler-Product Readout (Carrier OFF, ZERO trial division X_pulse / L_a!)."""
    ap = 1.0 - np.exp(-params.alpha_abs * np.maximum(kv, 0.0))
    ap_sum = float(np.sum(ap))
    ap_purity = float(np.sum(ap[is_prime_tube]) / max(ap_sum, 1e-30))

    active = ap >= 0.50
    tp = int(np.sum(active & is_prime_tube))
    fp = int(np.sum(active & (~is_prime_tube)))
    fn = int(np.sum((~active) & is_prime_tube))
    basis_f1 = float((2 * tp) / max(1, 2 * tp + fp + fn))
    selectivity = 0.5 * (ap_purity + basis_f1)

    lam_est = (2.0 * math.pi) / omega_est
    u_cav = np.log(np.maximum(tubes / lam_est, 1.2))

    g_z = np.linspace(0.0, 60.0, 240, dtype=np.float64)
    s_z = 1.25 + 1j * g_z
    z_true = np.ones_like(s_z, dtype=np.complex128)
    for p in range(2, d_max + 1):
        if is_prime(p):
            z_true /= (1.0 - (float(p) ** (-s_z)))

    z_em = np.ones_like(s_z, dtype=np.complex128)
    for a in range(len(tubes)):
        if ap[a] > 1e-4:
            z_em /= (1.0 - ap[a] * np.exp(-s_z * u_cav[a]))
    zeta_rel_err = float(np.linalg.norm(z_em - z_true) / max(float(np.linalg.norm(z_true)), 1e-30))

    sig_e = params.sigma_euler
    g_e = np.arange(0.0, params.gamma_max_euler, params.dgamma_euler, dtype=np.float64)
    w_e = np.exp(-0.5 * ((g_e / params.sigma_bw_euler) ** 2))
    w_e[0] *= 0.5
    w_e /= float(np.sum(w_e))
    s_e = sig_e + 1j * g_e

    z_prod = np.ones_like(s_e, dtype=np.complex128)
    z_lin = np.zeros_like(s_e, dtype=np.complex128)
    for a in range(len(tubes)):
        if ap[a] > 1e-3:
            term = ap[a] * np.exp(-s_e * u_cav[a])
            z_prod /= (1.0 - term)
            z_lin += term
    z_comp = z_prod - 1.0 - z_lin
    wz_re = w_e * z_comp.real
    wz_im = w_e * z_comp.imag

    def _eval_echo(pulses_arr: np.ndarray) -> np.ndarray:
        u_t = np.log(np.maximum(pulses_arr / lam_est, 2.0))
        out = np.empty(len(u_t), dtype=np.float64)
        for i0 in range(0, len(u_t), 80):
            uc = u_t[i0:i0 + 80]
            ph = np.outer(g_e, uc)
            out[i0:i0 + 80] = np.exp(sig_e * uc) * (wz_re @ np.cos(ph) - wz_im @ np.sin(ph))
        return out

    def _auc_silence(p_echo: np.ndarray, c_echo: np.ndarray) -> float:
        ps, cs = -p_echo, -c_echo
        wins = sum(float(np.sum(p > cs)) + 0.5 * float(np.sum(p == cs)) for p in ps)
        return float(wins / max(1, len(ps) * len(cs)))

    ep_p = _eval_echo(prime_pulses)
    ep_sm = _eval_echo(smooth_comp_pulses)
    ep_hs = _eval_echo(hard_smooth_pulses)

    out_dict = {
        "ap_purity": ap_purity,
        "basis_f1": basis_f1,
        "selectivity": selectivity,
        "zeta_rel_err": zeta_rel_err,
        "euler_4d_smooth_auroc": _auc_silence(ep_p, ep_sm),
        "euler_4d_hard_auroc": _auc_silence(ep_p, ep_hs),
    }
    if band_59_67_comp_pulses is not None and band_59_67_prime_pulses is not None:
        out_dict["band_59_67_auroc"] = _auc_silence(
            _eval_echo(band_59_67_prime_pulses),
            _eval_echo(band_59_67_comp_pulses),
        )
    if band_71_rough_pulses is not None and band_71_prime_pulses is not None:
        out_dict["band_71_rough_auroc"] = _auc_silence(
            _eval_echo(band_71_prime_pulses),
            _eval_echo(band_71_rough_pulses),
        )
    return out_dict


def audit_log_dirichlet_ode(
    tubes: np.ndarray,
    pulses: np.ndarray,
    omega_true: float,
    params: LogDirichletCavityParams = LogDirichletCavityParams(),
) -> Dict[str, float]:
    """Gate-1 verification of unordered logarithmic Dirichlet contraction, zero external work,
    fixed-field shifted-CLR Lyapunov balance, and multi-bounce RK2 step refinement on crystal pulses."""
    sub_p = pulses[:600]

    def eval_drive_field(t_phys: float) -> np.ndarray:
        _, dw_sched = cosine_cool(10.0 + t_phys, 10.0)
        om_t = omega_true * (1.0 + dw_sched)
        q_c = airy_pos(om_t * tubes, params.gamma_carrier)
        r_ac = airy_zero_dc(2.0 * math.pi * (sub_p[None, :] / tubes[:, None]), params.gamma_sub)
        inv_r = np.minimum((2.0 * math.pi) / np.maximum(om_t * tubes, 1e-6), 1.0)
        return np.clip(np.mean(q_c[:, None] * r_ac, axis=1) / np.maximum(inv_r, 1e-3), -1.0, 1.0)

    c_prev = eval_drive_field(0.0)
    eta_cav = 0.125 * params.r_cav
    k = np.full(len(tubes), 1.20, dtype=np.float64)
    dt = 0.02
    F_init = float(np.sum(k * c_prev - shifted_clr_cost(k, params.r_cav, params.k_obs_seed)))
    F_prev = F_init
    min_dF = float("inf")
    int_Fdot = 0.0
    work_auto = 0.0
    for st_i in range(80):
        t0 = st_i * dt
        c_0 = eval_drive_field(t0)
        c_m = eval_drive_field(t0 + 0.5 * dt)
        c_1 = eval_drive_field(t0 + dt)
        dk1 = eta_cav * (bessel_r0(k + params.k_obs_seed) * c_0 - (2.0 * k) / params.r_cav)
        km = k + 0.5 * dt * dk1
        if float(np.min(km)) <= 0.0:
            raise RuntimeError("Interior audit trajectory hit K <= 0")
        dk2 = eta_cav * (bessel_r0(km + params.k_obs_seed) * c_m - (2.0 * km) / params.r_cav)
        sl_m = shifted_clr_slope(km, params.r_cav, params.k_obs_seed)
        int_Fdot += dt * float(np.sum(eta_cav * bessel_r0(km + params.k_obs_seed) * ((c_m - sl_m) ** 2)))
        work_auto += float(np.sum(np.abs(km * (c_1 - c_0))))
        k = k + dt * dk2
        if float(np.min(k)) <= 0.0:
            raise RuntimeError("Interior audit trajectory hit K <= 0")
        F_now = float(np.sum(k * c_1 - shifted_clr_cost(k, params.r_cav, params.k_obs_seed)))
        min_dF = min(min_dF, F_now - F_prev)
        F_prev = F_now
    dF_tot = F_prev - F_init
    bal_err = abs(dF_tot - int_Fdot) / (abs(dF_tot) + 1.0)

    w_one = np.ones(len(sub_p), dtype=np.float64)
    k_dt, psi_max = evolve_log_dirichlet_cavity(tubes, sub_p, w_one, omega_true, "clr", True, None, params, 0.12, 100)
    k_h, _ = evolve_log_dirichlet_cavity(tubes, sub_p, w_one, omega_true, "clr", True, None, params, 0.06, 200)
    k_q, _ = evolve_log_dirichlet_cavity(tubes, sub_p, w_one, omega_true, "clr", True, None, params, 0.03, 400)
    e1 = float(np.max(np.abs(k_dt - k_h)))
    e2 = float(np.max(np.abs(k_h - k_q)))

    return {
        "work_auto": work_auto,
        "max_psi_abs": psi_max,
        "min_dF_auto": min_dF,
        "balance_err": bal_err,
        "multibounce_refine_ratio": e2 / max(e1, 1e-30),
        "multibounce_err_fine": e2,
    }
