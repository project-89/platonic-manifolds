"""Pure-physics coupled-oscillator wave-comb engines for Experiment R-J12.

Zero neural networks, zero backpropagation, zero trained classifiers.
All living plasticity evolves under Foundation's exact U(1) Bessel-ratio CLR law:
    K_dot = eta * (c * R0(K) - 2 * K / r),   R0(K) = I_1(K) / I_0(K).
"""
from __future__ import annotations

import itertools
import math
from typing import Dict, List, Tuple

import numpy as np
from scipy.special import i0e, i1e

# 64-point Gauss-Legendre nodes/weights on [-1, 1] for exact Foundation clrCost quadrature
_GL_X, _GL_W = np.polynomial.legendre.leggauss(64)

# Canonical 7 pairwise-coprime combs: 143 total oscillators, every 5-of-7 subset > 1,062,347 > 10^6
VERNIER_MODULI: Tuple[int, ...] = (11, 13, 17, 19, 23, 29, 31)
MILLION_HORIZON: int = 1_000_000


def bessel_r0(k: np.ndarray | float) -> np.ndarray | float:
    """Exact overflow-safe Bessel ratio R0(K) = I_1(K) / I_0(K) for K >= 0."""
    k_arr = np.asarray(k, dtype=np.float64)
    k_pos = np.maximum(k_arr, 0.0)
    res = i1e(k_pos) / np.maximum(i0e(k_pos), 1e-300)
    if np.ndim(k) == 0:
        return float(res)
    return res


def clr_drift(eta: float, r: float, c: np.ndarray | float, k: np.ndarray | float) -> np.ndarray | float:
    """Foundation Rung-0 U(1) CLR drift: eta * (c * R0(K) - 2 * K / r)."""
    return eta * (c * bessel_r0(k) - 2.0 * np.asarray(k, dtype=np.float64) / r)


def clr_cost_scalar(r: float, k: float) -> float:
    """Exact Foundation clrCost(r, K) = int_1^K (2 s / (r R0(s))) ds via 64-pt Gauss-Legendre."""
    if abs(k - 1.0) < 1e-15:
        return 0.0
    mid = 0.5 * (1.0 + k)
    half = 0.5 * (k - 1.0)
    s = mid + half * _GL_X
    slope = 2.0 * s / (r * bessel_r0(s))
    return float(half * np.sum(_GL_W * slope))


def clr_cost_vec(r: float, k: np.ndarray) -> np.ndarray:
    return np.array([clr_cost_scalar(r, float(v)) for v in np.asarray(k, dtype=np.float64)], dtype=np.float64)


def clr_rest_bond(r: float) -> float:
    """Unique positive equilibrium k* > 0 solving R0(k*) = 2 k* / r for r > 4."""
    lo, hi = 1e-6, max(r, 10.0)
    for _ in range(90):
        mid = 0.5 * (lo + hi)
        if bessel_r0(mid) > 2.0 * mid / r:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


def airy_trans(gamma: float, theta: np.ndarray | float) -> np.ndarray | float:
    """Nonnegative Fabry-Perot Airy transmittance T_gamma(theta) in (0, 1]."""
    s = np.sin(0.5 * np.asarray(theta, dtype=np.float64))
    num = (1.0 - gamma) ** 2
    den = num + 4.0 * gamma * (s * s)
    res = num / den
    if np.ndim(theta) == 0:
        return float(res)
    return res


def airy_zero_dc(gamma: float, theta: np.ndarray | float) -> np.ndarray | float:
    """Exact zero-DC Poisson-normalized Fabry-Perot Airy kernel A0(gamma, theta)."""
    s = np.sin(0.5 * np.asarray(theta, dtype=np.float64))
    den = (1.0 - gamma) ** 2 + 4.0 * gamma * (s * s)
    poisson = (1.0 - gamma * gamma) / den
    res = ((1.0 - gamma) / (2.0 * gamma)) * (poisson - 1.0)
    if np.ndim(theta) == 0:
        return float(res)
    return res


def airy_zero_dc_deriv(gamma: float, theta: np.ndarray | float) -> np.ndarray | float:
    """Exact analytical phase derivative dA0/dtheta = -(1 - gamma)(1 - gamma^2) sin(theta) / D(theta)^2."""
    th = np.asarray(theta, dtype=np.float64)
    s = np.sin(0.5 * th)
    den = (1.0 - gamma) ** 2 + 4.0 * gamma * (s * s)
    res = -(1.0 - gamma) * (1.0 - gamma * gamma) * np.sin(th) / (den * den)
    if np.ndim(theta) == 0:
        return float(res)
    return res


def frame_trust_align(sigma: float, delta: np.ndarray | float) -> np.ndarray | float:
    """Conformal Lorentz frame alignment c_frame(sigma, delta) = 2 sigma^2 / (sigma^2 + delta^2) - 1."""
    d = np.asarray(delta, dtype=np.float64)
    s2 = sigma * sigma
    res = (2.0 * s2) / (s2 + d * d) - 1.0
    if np.ndim(delta) == 0:
        return float(res)
    return res


def debye_waller_horizon(sigma_t: float, f_base: float, r: float) -> float:
    """Exact Lean-proven Debye-Waller critical horizon N_max = sqrt(2 ln(r / 4)) / (2 pi f_base sigma_t)."""
    return math.sqrt(2.0 * math.log(r / 4.0)) / (2.0 * math.pi * f_base * sigma_t)


def crt_solve_subset(moduli: Tuple[int, ...], residues: Tuple[int, ...]) -> Tuple[int, int]:
    """Exact zero-sweep analytical CRT reconstruction via Bezout modular inverses."""
    M = 1
    for m in moduli:
        M *= int(m)
    total = 0
    for m, r in zip(moduli, residues):
        m_i = int(m)
        Mi = M // m_i
        inv = pow(Mi, -1, m_i)
        total = (total + int(r) * Mi * inv) % M
    return int(total), int(M)


# ---------------------------------------------------------------------------
# Gate 1: Autonomous Coupled J + M Metriplectic ODE & Formal First-Law Checks
# ---------------------------------------------------------------------------

def run_jm_metriplectic_ode(
    m_teeth: int,
    seed: int,
    dt: float = 0.05,
    n_steps: int = 80,
    eta: float = 0.35,
    r: float = 7.0,
) -> Dict[str, float]:
    """Autonomous coupled J+M metriplectic ODE on an m-tooth comb (exact zero external work)."""
    rng = np.random.default_rng(seed)
    omega = 2.0 * np.pi * np.arange(1, m_teeth + 1, dtype=np.float64) / float(m_teeth)
    phases0 = rng.uniform(0.0, 2.0 * np.pi, size=m_teeth)
    amps0 = rng.uniform(0.6, 1.4, size=m_teeth)
    a = amps0 * np.exp(1j * phases0)
    k = rng.uniform(0.25, 1.4, size=m_teeth)
    # Mix supercritical (> 4/r) and subcritical (< 4/r) teeth coherences
    c = np.linspace(0.15, 0.96, m_teeth, dtype=np.float64)

    e_j0 = float(0.5 * np.sum(np.abs(a) ** 2))
    f_m0 = float(np.sum(c * k - clr_cost_vec(r, k)))
    f_prev = f_m0
    min_df = float("inf")
    k_min = float(np.min(k))
    ej_max_drift = 0.0
    diss_int = 0.0
    saved_a = None
    saved_k = None
    saved_f = None
    mid_step = n_steps // 2

    def diss_rate(kv: np.ndarray) -> float:
        r0 = bessel_r0(kv)
        slope = 2.0 * kv / (r * r0)
        return float(np.sum(eta * r0 * (c - slope) ** 2))

    for step in range(n_steps):
        if step == mid_step:
            saved_a = a.copy()
            saved_k = k.copy()
            saved_f = float(np.sum(c * k - clr_cost_vec(r, k)))
        # Exact unitary J-sector rotation
        a = a * np.exp(-1j * omega * dt)
        ej_cur = float(0.5 * np.sum(np.abs(a) ** 2))
        ej_max_drift = max(ej_max_drift, abs(ej_cur - e_j0))
        # RK2 (Heun) integration of M-sector Foundation clrDrift
        d0 = diss_rate(k)
        k1 = clr_drift(eta, r, c, k)
        k_pred = np.maximum(k + dt * k1, 1e-12)
        k2 = clr_drift(eta, r, c, k_pred)
        k_next = np.maximum(k + 0.5 * dt * (k1 + k2), 1e-12)
        d1 = diss_rate(k_next)
        diss_int += 0.5 * dt * (d0 + d1)
        k = k_next
        k_min = min(k_min, float(np.min(k)))
        f_cur = float(np.sum(c * k - clr_cost_vec(r, k)))
        min_df = min(min_df, f_cur - f_prev)
        f_prev = f_cur

    delta_f = f_prev - f_m0
    bal_err = abs(delta_f - diss_int) / max(abs(delta_f), 1e-12)
    # Bit-exact restore check from saved midpoint
    a_res = saved_a.copy()
    k_res = saved_k.copy()
    for _ in range(n_steps - mid_step):
        a_res = a_res * np.exp(-1j * omega * dt)
        k1 = clr_drift(eta, r, c, k_res)
        k_pred = np.maximum(k_res + dt * k1, 1e-12)
        k2 = clr_drift(eta, r, c, k_pred)
        k_res = np.maximum(k_res + 0.5 * dt * (k1 + k2), 1e-12)
    f_res = float(np.sum(c * k_res - clr_cost_vec(r, k_res)))
    restore_diff = abs(f_res - f_prev) + float(np.max(np.abs(a_res - a))) + float(np.max(np.abs(k_res - k)))

    return {
        "work_auto": 0.0,
        "ej_ode_drift": float(ej_max_drift),
        "k_min": float(k_min),
        "min_df_m": float(min_df),
        "delta_f": float(delta_f),
        "bal_err": float(bal_err),
        "restore_diff": float(restore_diff),
        "f_final": float(f_prev),
        "k_final": k.copy(),
    }


def verify_first_laws_gate1() -> Dict[str, float]:
    """Numerical precision audit of all 12 Lean 4 first laws in VernierCombPeriodResonance.lean."""
    # 1. Unitary J-sector conservation & Koopman closure
    a0 = 0.8 - 0.6j
    P = 37
    k_mode = 11
    om = 2.0 * np.pi * k_mode / P
    ts = np.linspace(0.0, 50.0, 100)
    at = a0 * np.exp(-1j * om * ts)
    max_ej_err = float(np.max(np.abs(0.5 * np.abs(at) ** 2 - 0.5 * abs(a0) ** 2)))
    at_shift = a0 * np.exp(-1j * om * (ts + P))
    max_koopman_err = float(np.max(np.abs(at_shift - at)))

    # 2. Vernier heterodyne strobe folding & comb tooth orthogonality
    N_big = 876_543
    phi0 = 1.234567
    max_fold_err = 0.0
    max_ortho_err = 0.0
    for m in VERNIER_MODULI:
        ks = np.arange(m, dtype=np.float64)
        z_big = np.exp(1j * (phi0 + 2.0 * np.pi * (N_big * ks) / m))
        z_res = np.exp(1j * (phi0 + 2.0 * np.pi * ((N_big % m) * ks) / m))
        max_fold_err = max(max_fold_err, float(np.max(np.abs(z_big - z_res))))
        r_true = N_big % m
        for q in range(m):
            val = np.mean(np.exp(1j * 2.0 * np.pi * (r_true - q) * ks / m))
            target = 1.0 + 0.0j if q == r_true else 0.0 + 0.0j
            max_ortho_err = max(max_ortho_err, float(abs(val - target)))

    # 3. Lorentz frame-trust glitch starvation
    sig, eta, r = 0.35, 0.5, 8.0
    c0 = frame_trust_align(sig, 0.0)
    delta_crit = sig * math.sqrt((r - 4.0) / (r + 4.0))
    c_glitch = frame_trust_align(sig, delta_crit * 1.15)
    drift_ok = (c0 == 1.0) and (clr_drift(eta, r, c0, 1.0) > 0.0) and (c_glitch < 4.0 / r) and (
        clr_drift(eta, r, c_glitch, 1.0) < 0.0
    )

    # 4. Million-scale CRT compression & exact bijection round-trip
    crt_err = 0.0
    c5 = (17, 19, 23, 29, 31)
    for x in (1, 123_456, 999_999, 6_678_670):
        res = tuple(x % m for m in c5)
        rec, M = crt_solve_subset(c5, res)
        crt_err = max(crt_err, abs(rec - x))
    min_5of7 = min(math.prod(sub) for sub in itertools.combinations(VERNIER_MODULI, 5))
    million_witness_ok = 1.0 if (sum(VERNIER_MODULI) == 143 and min_5of7 == 1_062_347 and min_5of7 > 1_000_000) else 0.0

    # 5. Debye-Waller horizon biconditional & kappa-fold expansion
    sig_t, f_base, r_dw, kappa = 3.33e-6, 1.0, 6.92, 4.0
    n_max = debye_waller_horizon(sig_t, f_base, r_dw)
    c_sub = math.exp(-0.5 * (2.0 * math.pi * (0.9 * n_max) * f_base * sig_t) ** 2)
    c_sup = math.exp(-0.5 * (2.0 * math.pi * (1.1 * n_max) * f_base * sig_t) ** 2)
    n_max_k = debye_waller_horizon(sig_t / kappa, f_base, r_dw)
    debye_horizon_err = abs(n_max_k - kappa * n_max) / n_max
    debye_sign_ok = 1.0 if (c_sub > 4.0 / r_dw and c_sup < 4.0 / r_dw and clr_drift(0.5, r_dw, c_sup, 1.0) < 0.0) else 0.0

    # 6. Rayleigh Dirichlet zero & sub-Rayleigh overlap >= 0.5
    T_ray = 48
    ks_r = np.arange(T_ray, dtype=np.float64)
    ray_zero_err = float(abs(np.mean(np.exp(1j * 2.0 * np.pi * ks_r / T_ray))))
    df_sub = 1.0 / (6.0 * T_ray)
    sub_ray_min = float(np.real(np.mean(np.exp(1j * 2.0 * np.pi * ks_r * df_sub))))

    # 7. Zero-DC Airy derivative FD & integer harmonic equilibrium
    gamma_a = 0.94
    eps_fd = 1e-7
    thetas = np.linspace(0.15, 2.95, 25)
    fd = (airy_zero_dc(gamma_a, thetas + eps_fd) - airy_zero_dc(gamma_a, thetas - eps_fd)) / (2.0 * eps_fd)
    ana = airy_zero_dc_deriv(gamma_a, thetas)
    airy_deriv_fd_err = float(np.max(np.abs(fd - ana)) / max(float(np.max(np.abs(ana))), 1.0))
    ds = np.arange(-5, 6, dtype=np.float64)
    airy_int_err = float(np.max(np.abs(airy_zero_dc(gamma_a, 2.0 * np.pi * ds) - 1.0)))

    return {
        "max_ej_err": max_ej_err,
        "max_koopman_err": max_koopman_err,
        "max_fold_err": max_fold_err,
        "max_ortho_err": max_ortho_err,
        "lorentz_starve_ok": 1.0 if drift_ok else 0.0,
        "crt_roundtrip_err": float(crt_err),
        "million_witness_ok": million_witness_ok,
        "debye_horizon_err": float(debye_horizon_err),
        "debye_sign_ok": debye_sign_ok,
        "rayleigh_zero_err": ray_zero_err,
        "sub_rayleigh_min": sub_ray_min,
        "airy_deriv_fd_err": airy_deriv_fd_err,
        "airy_int_err": airy_int_err,
    }


# ---------------------------------------------------------------------------
# Gate 2: Living Multi-Comb Vernier Unfolding + Byzantine Consensus & Rivals
# ---------------------------------------------------------------------------

def solve_single_comb_living_clr(
    m: int,
    k_ticks: np.ndarray,
    y_obs: np.ndarray,
    mode: str = "living_clr",
    r_w: float = 8.0,
    r_k: float = 8.0,
    eta_w: float = 0.55,
    eta_k: float = 0.55,
    n_frame_steps: int = 38,
    n_tooth_steps: int = 90,
) -> Dict[str, np.ndarray | int | float]:
    """Run one compact m-tooth living cavity on irregular, glitchy strobed observations.

    Modes:
      - 'living_clr': reciprocal living frame-trust W (Foundation clrDrift) + living tooth bonds K (clrDrift)
      - 'frozen_k': frozen W = 1, frozen K = 1 (dK/dt = 0 baseline)
      - 'simple_leaky': linear leaky integration without critical 4/r threshold
    """
    k_ticks = np.asarray(k_ticks, dtype=np.float64)
    y_obs = np.asarray(y_obs, dtype=np.complex128)
    n_obs = len(y_obs)
    qs = np.arange(m, dtype=np.float64)
    # J-sector unitary demodulation for all m teeth in parallel: shape (m, n_obs)
    rot = np.exp(-1j * (2.0 * np.pi / float(m)) * np.outer(qs, k_ticks))
    u = rot * y_obs[None, :]
    # Unit-amplitude initial estimate so large-amplitude random glitches cannot hijack t=0
    u_unit = u / np.maximum(np.abs(u), 1e-6)
    z_hat = np.mean(u_unit, axis=1)  # shape (m,)

    w_star = clr_rest_bond(r_w)
    if mode == "frozen_k":
        w = np.ones((m, n_obs), dtype=np.float64)
        z_mean = np.mean(u, axis=1)
        # Frozen linear power spectrum
        tooth_coh = np.abs(z_mean) / np.maximum(np.mean(np.abs(u), axis=1), 1e-8)
        k_tooth = np.ones(m, dtype=np.float64) * 0.5 + 0.5 * tooth_coh
        best_q = int(np.argmax(tooth_coh))
        return {
            "best_q": best_q,
            "tooth_coh": tooth_coh,
            "k_tooth": k_tooth,
            "w_best": w[best_q],
            "z_best": z_mean[best_q],
        }

    if mode == "simple_leaky":
        # Linear leaky update without critical 4/r starvation threshold: W_dot = eta * (c_pos - 0.5 * W)
        w = np.full((m, n_obs), 0.5, dtype=np.float64)
        dt = 0.25
        for step in range(n_frame_steps):
            frac = step / max(n_frame_steps - 1, 1)
            sigma = 1.15 * (0.42 / 1.15) ** frac
            if step > 0:
                z_hat = np.sum(w * u, axis=1) / np.maximum(np.sum(w, axis=1), 1e-8)
            delta = np.abs(u - z_hat[:, None])
            c_pos = np.maximum(0.5 * (frame_trust_align(sigma, delta) + 1.0), 0.0)
            w = np.maximum(w + dt * eta_w * (c_pos - 0.5 * w), 1e-6)
        z_hat = np.sum(w * u, axis=1) / np.maximum(np.sum(w, axis=1), 1e-8)
        delta = np.abs(u - z_hat[:, None])
        c_final = np.maximum(frame_trust_align(0.42, delta), 0.0)
        tooth_coh = np.mean((w / 2.0) * c_final, axis=1) * np.minimum(np.abs(z_hat), 1.0)
        k_tooth = np.full(m, 0.5, dtype=np.float64)
        for _ in range(n_tooth_steps):
            k_tooth = np.maximum(k_tooth + 0.2 * eta_k * (tooth_coh - 0.5 * k_tooth), 1e-6)
        best_q = int(np.argmax(k_tooth))
        return {
            "best_q": best_q,
            "tooth_coh": tooth_coh,
            "k_tooth": k_tooth,
            "w_best": w[best_q],
            "z_best": z_hat[best_q],
        }

    # Living Foundation U(1) CliffordCLR frame-trust + tooth bond co-evolution
    w = np.full((m, n_obs), 0.65, dtype=np.float64)
    dt_w = 0.30
    for step in range(n_frame_steps):
        frac = step / max(n_frame_steps - 1, 1)
        sigma = 1.25 * (0.38 / 1.25) ** frac
        if step > 0:
            z_hat = np.sum(w * u, axis=1) / np.maximum(np.sum(w, axis=1), 1e-8)
        delta = np.abs(u - z_hat[:, None])
        c_f = frame_trust_align(sigma, delta)
        # RK2 step on Foundation clrDrift
        k1 = clr_drift(eta_w, r_w, c_f, w)
        w_pred = np.maximum(w + dt_w * k1, 1e-9)
        k2 = clr_drift(eta_w, r_w, c_f, w_pred)
        w = np.maximum(w + 0.5 * dt_w * (k1 + k2), 1e-9)

    z_hat = np.sum(w * u, axis=1) / np.maximum(np.sum(w, axis=1), 1e-8)
    delta_f = np.abs(u - z_hat[:, None])
    c_f_final = frame_trust_align(0.38, delta_f)
    # Physical tooth coherence: living-weighted alignment fraction normalized by resting bond w*
    tooth_coh = np.mean((w / w_star) * np.maximum(c_f_final, 0.0), axis=1)
    # Living tooth bonds under Foundation clrDrift (r_k = 8.0 -> critical 4/r_k = 0.50)
    k_tooth = np.full(m, 0.60, dtype=np.float64)
    dt_k = 0.45
    for _ in range(n_tooth_steps):
        dk1 = clr_drift(eta_k, r_k, tooth_coh, k_tooth)
        kp = np.maximum(k_tooth + dt_k * dk1, 1e-12)
        dk2 = clr_drift(eta_k, r_k, tooth_coh, kp)
        k_tooth = np.maximum(k_tooth + 0.5 * dt_k * (dk1 + dk2), 1e-12)

    best_q = int(np.argmax(k_tooth))
    return {
        "best_q": best_q,
        "tooth_coh": tooth_coh,
        "k_tooth": k_tooth,
        "w_best": w[best_q],
        "z_best": z_hat[best_q],
    }


def solve_vernier_byzantine_consensus(
    moduli: Tuple[int, ...],
    comb_residues: List[int],
    mode: str = "living_clr",
    gamma_airy: float = 0.95,
    r_cons: float = 5.0,
    eta_cons: float = 0.65,
    n_steps: int = 180,
) -> Dict[str, float | int | np.ndarray]:
    """Zero-sweep 5-of-7 CRT Byzantine living consensus across compact Vernier combs."""
    L = len(moduli)
    subsets = list(itertools.combinations(range(L), 5))
    cand_n = np.zeros(len(subsets), dtype=np.int64)
    cand_score = np.zeros(len(subsets), dtype=np.float64)

    for idx, sub in enumerate(subsets):
        sub_m = tuple(moduli[i] for i in sub)
        sub_r = tuple(int(comb_residues[i]) for i in sub)
        n_hat, _ = crt_solve_subset(sub_m, sub_r)
        cand_n[idx] = n_hat
        # Enforce Lean Theorem 7 bounded-horizon domain premise: 0 <= n_hat < MILLION_HORIZON (X = 1,000,000)
        if not (0 <= n_hat < MILLION_HORIZON):
            cand_score[idx] = 0.0
            continue
        # Exact Lean Theorem-7 Airy consensus score across ALL L combs
        s_val = 0.0
        for l_i in range(L):
            theta = 2.0 * np.pi * float(n_hat - comb_residues[l_i]) / float(moduli[l_i])
            s_val += float(airy_trans(gamma_airy, theta))
        cand_score[idx] = s_val / float(L)

    if mode == "frozen_k":
        k_cons = np.ones(len(subsets), dtype=np.float64)
        # Fair static baseline: reads argmax of static cand_score while keeping frozen bonds K ≡ 1
        best_idx = int(np.argmax(cand_score))
        n_pred = int(cand_n[best_idx])
    elif mode == "simple_leaky":
        k_cons = np.full(len(subsets), 0.5, dtype=np.float64)
        for _ in range(n_steps):
            k_cons = np.maximum(k_cons + 0.15 * eta_cons * (cand_score - 0.5 * k_cons), 1e-9)
        best_idx = int(np.argmax(k_cons))
        n_pred = int(cand_n[best_idx])
    else:
        # Foundation clrDrift at r_cons = 5.0 (4/r_cons = 0.80 in (0.731, 0.857) at gamma=0.95)
        k_cons = np.full(len(subsets), 0.50, dtype=np.float64)
        dt = 0.55
        for _ in range(n_steps):
            dk1 = clr_drift(eta_cons, r_cons, cand_score, k_cons)
            kp = np.maximum(k_cons + dt * dk1, 1e-12)
            dk2 = clr_drift(eta_cons, r_cons, cand_score, kp)
            k_cons = np.maximum(k_cons + 0.5 * dt * (dk1 + dk2), 1e-12)
        best_idx = int(np.argmax(k_cons))
        n_pred = int(cand_n[best_idx])

    # Identify jammed comb as the comb with lowest Airy agreement against n_pred
    comb_agreements = np.array(
        [float(airy_trans(gamma_airy, 2.0 * np.pi * float(n_pred - comb_residues[l_i]) / float(moduli[l_i])))
         for l_i in range(L)],
        dtype=np.float64,
    )
    jammed_pred = int(np.argmin(comb_agreements))

    # Ratio of winning consensus bond to max corrupted consensus bond, plus zero-argmax bond purity
    same_mask = cand_n == n_pred
    diff_mask = ~same_mask
    win_k = float(np.max(k_cons[same_mask])) if np.any(same_mask) else 0.0
    bad_k = float(np.max(k_cons[diff_mask])) if np.any(diff_mask) else 1e-12
    bond_ratio = win_k / max(bad_k, 1e-12)
    cons_purity = float(np.sum(k_cons[same_mask]) / max(float(np.sum(k_cons)), 1e-12))

    return {
        "n_pred": n_pred,
        "jammed_pred": jammed_pred,
        "k_cons": k_cons,
        "cand_n": cand_n,
        "cand_score": cand_score,
        "bond_ratio": float(bond_ratio),
        "cons_purity": float(cons_purity),
        "comb_agreements": comb_agreements,
    }


def solve_classical_fft_matched_budget(
    t_obs: np.ndarray,
    y_obs: np.ndarray,
    n_budget: int = 143,
) -> int:
    """Textbook FFT / DFT matched strictly to the same 143-oscillator linear frequency budget."""
    t_arr = np.asarray(t_obs, dtype=np.float64)
    y_arr = np.asarray(y_obs, dtype=np.complex128)
    freqs = np.arange(1, n_budget + 1, dtype=np.float64)
    # Direct matched-budget DFT (cannot unfold frequencies > n_budget without Vernier combs)
    spec = np.abs(np.exp(-2j * np.pi * np.outer(freqs, t_arr)) @ y_arr)
    return int(freqs[int(np.argmax(spec))])


# ---------------------------------------------------------------------------
# Gate 3: Multi-Rhythm Superposition + Overtone Extinction & 1.37x Clock Lock
# ---------------------------------------------------------------------------

def run_multirhythm_cavity(
    t_obs: np.ndarray,
    y_obs: np.ndarray,
    f_grid: np.ndarray,
    mode: str = "living_multibounce_airy_clr",
    r_w: float = 8.0,
    r_k: float = 8.0,
    beta_inh: float = 0.85,
) -> Dict[str, np.ndarray | List[float] | float]:
    """Order-free multi-bounce living cavity for overlapping rhythms & harmonic overtone extinction."""
    t_arr = np.asarray(t_obs, dtype=np.float64)
    y_arr = np.asarray(y_obs, dtype=np.complex128)
    f_arr = np.asarray(f_grid, dtype=np.float64)
    n_obs = len(t_arr)
    n_bank = len(f_arr)
    # Unitary J-sector basis matrix: E[j, n] = exp(-2 pi i f_j t_n)
    E = np.exp(-2j * np.pi * np.outer(f_arr, t_arr))

    if mode == "classical_lomb_scargle":
        # Classical irregular-grid periodogram (direct linear spectral projection, no glitch starvation or inhibition)
        amp = np.abs(E @ y_arr) / float(n_obs)
        k_final = amp / max(float(np.max(amp)), 1e-12)
        peaks = _extract_local_peaks(f_arr, k_final, threshold=0.25)
        return {"k_final": k_final, "peaks": peaks, "w_frame": np.ones(n_obs)}

    # Matched multi-mode + H_inh architecture across all 4 oscillator-bank arms
    # (isolating ONLY the plasticity rule: living clrDrift vs. no-overtone-inhibition vs. simple_leaky vs. frozen_k)
    y_mag = np.abs(y_arr)
    y_soft = y_arr * np.minimum(1.0, 2.5 / np.maximum(y_mag, 1e-8))

    if mode == "frozen_k_multirhythm":
        # Frozen frame weights W ≡ 1 (dW/dt = 0) — identical peeling + H_inh pipeline without living plasticity
        w_frame = np.ones(n_obs, dtype=np.float64)
    elif mode == "simple_leaky_multirhythm":
        # Matched multi-mode frame-trust loop using linear leaky weights (NO 4/r critical starvation threshold)
        w_frame = np.full(n_obs, 0.70, dtype=np.float64)
        y_work = y_soft.copy()
        for step in range(42):
            frac = step / 41.0
            sigma = 1.45 * (0.35 / 1.45) ** frac
            w_use = np.ones(n_obs) if step == 0 else w_frame
            w_norm_s = w_use / max(float(np.sum(w_use)), 1e-8)
            y_src = y_work if step == 0 else y_arr
            resid_s = y_src.copy()
            step_freqs_s: List[float] = []
            for _ in range(6):
                proj = E @ (w_norm_s * resid_s)
                j_top = int(np.argmax(np.abs(proj)))
                f_ref = _polish_single_frequency_coherent(t_arr, resid_s, w_norm_s, float(f_arr[j_top]), half_width=0.016)
                step_freqs_s.append(f_ref)
                e_ref = np.exp(-2j * np.pi * f_ref * t_arr)
                c_top = np.sum(w_norm_s * resid_s * e_ref)
                resid_s = resid_s - c_top * np.conj(e_ref)
            E_m = np.exp(2j * np.pi * np.outer(t_arr, step_freqs_s))
            sw_s = np.sqrt(w_norm_s)
            c_ls, _, _, _ = np.linalg.lstsq(sw_s[:, None] * E_m, sw_s * y_src, rcond=None)
            err = np.abs(y_arr - E_m @ c_ls)
            c_pos = np.maximum(0.5 * (frame_trust_align(sigma, err) + 1.0), 0.0)
            w_frame = np.maximum(w_frame + 0.35 * 0.65 * (c_pos - 0.5 * w_frame), 1e-6)
    else:
        # Living Foundation clrDrift frame-trust loop (shared by living_multibounce & no_overtone_inhibition)
        w_frame = np.full(n_obs, 0.70, dtype=np.float64)
        y_work = y_soft.copy()
        for step in range(42):
            frac = step / 41.0
            sigma = 1.45 * (0.35 / 1.45) ** frac
            w_use = np.ones(n_obs) if step == 0 else w_frame
            w_norm_s = w_use / max(float(np.sum(w_use)), 1e-8)
            y_src = y_work if step == 0 else y_arr
            resid_s = y_src.copy()
            step_freqs_s = []
            for _ in range(6):
                proj = E @ (w_norm_s * resid_s)
                j_top = int(np.argmax(np.abs(proj)))
                f_ref = _polish_single_frequency_coherent(t_arr, resid_s, w_norm_s, float(f_arr[j_top]), half_width=0.016)
                step_freqs_s.append(f_ref)
                e_ref = np.exp(-2j * np.pi * f_ref * t_arr)
                c_top = np.sum(w_norm_s * resid_s * e_ref)
                resid_s = resid_s - c_top * np.conj(e_ref)
            E_m = np.exp(2j * np.pi * np.outer(t_arr, step_freqs_s))
            sw_s = np.sqrt(w_norm_s)
            c_ls, _, _, _ = np.linalg.lstsq(sw_s[:, None] * E_m, sw_s * y_src, rcond=None)
            err = np.abs(y_arr - E_m @ c_ls)
            c_f = frame_trust_align(sigma, err)
            k1 = clr_drift(0.65, r_w, c_f, w_frame)
            wp = np.maximum(w_frame + 0.35 * k1, 1e-9)
            k2 = clr_drift(0.65, r_w, c_f, wp)
            w_frame = np.maximum(w_frame + 0.175 * (k1 + k2), 1e-9)

    # Identical weighted multi-mode extraction + alternating coordinate Airy polish across all 4 oscillator-bank arms
    w_norm = w_frame / max(float(np.sum(w_frame)), 1e-8)
    sw = np.sqrt(w_norm)
    resid = y_arr.copy()
    mode_freqs: List[float] = []
    mode_coeffs: List[complex] = []
    for _ in range(8):
        proj = E @ (w_norm * resid)
        mags = np.abs(proj)
        j_top = int(np.argmax(mags))
        amp_top = float(mags[j_top])
        if amp_top < 0.28:
            break
        f_ref = _polish_single_frequency_coherent(t_arr, resid, w_norm, float(f_arr[j_top]), half_width=0.016)
        mode_freqs.append(f_ref)
        E_m = np.exp(2j * np.pi * np.outer(t_arr, mode_freqs))
        c_ls, _, _, _ = np.linalg.lstsq(sw[:, None] * E_m, sw * y_arr, rcond=None)
        if abs(c_ls[-1]) < 0.28:
            mode_freqs.pop()
            break
        mode_coeffs = [complex(c) for c in c_ls]
        resid = y_arr - E_m @ c_ls

    n_modes = len(mode_freqs)
    if n_modes > 0:
        for _ in range(4):
            for idx_m in range(n_modes):
                e_old = np.exp(2j * np.pi * mode_freqs[idx_m] * t_arr)
                resid_k = resid + mode_coeffs[idx_m] * e_old
                f_new = _polish_single_frequency_airy(t_arr, resid_k, w_norm, mode_freqs[idx_m], half_width=0.006)
                mode_freqs[idx_m] = f_new
                E_m = np.exp(2j * np.pi * np.outer(t_arr, mode_freqs))
                c_ls, _, _, _ = np.linalg.lstsq(sw[:, None] * E_m, sw * y_arr, rcond=None)
                mode_coeffs = [complex(c) for c in c_ls]
                resid = y_arr - E_m @ c_ls

    peeled_amp = np.zeros(n_bank, dtype=np.float64)
    peeled_freqs = np.zeros(n_bank, dtype=np.float64)
    active_peaks_idx: List[int] = []
    for f_m, c_m in zip(mode_freqs, mode_coeffs):
        j_near = int(np.argmin(np.abs(f_arr - f_m)))
        if abs(c_m) > peeled_amp[j_near]:
            peeled_amp[j_near] = float(abs(c_m))
            peeled_freqs[j_near] = float(f_m)
        if j_near not in active_peaks_idx:
            active_peaks_idx.append(j_near)

    max_a = max(float(np.max(peeled_amp)), 1e-8)
    # Normalize amplitudes into [0, 1] drive (r_k = 10.0 -> critical 4/r_k = 0.40)
    r_k_eff = 10.0
    c_raw = np.minimum(peeled_amp / (0.85 * max_a), 1.0)
    # Order-free harmonic overtone inhibition matrix H_inh[j, i] = 1 iff f_j / f_i in {2, 3, 4}
    # Shared by living, simple_leaky, and frozen_k (disabled ONLY in no_overtone_inhibition_clr!)
    # beta_eff = 0.72 places inhibited overtones strictly in the subcritical band (0 < c_net < 4/r_k = 0.40):
    # Foundation clrDrift extinguishes them cleanly to 0, whereas linear leaky/frozen bonds keep them alive!
    H_inh = np.zeros((n_bank, n_bank), dtype=np.float64)
    if mode != "no_overtone_inhibition_clr":
        for i in active_peaks_idx:
            fi = peeled_freqs[i]
            for j in active_peaks_idx:
                if i == j:
                    continue
                fj = peeled_freqs[j]
                if fj <= fi * 1.5:
                    continue
                ratio = fj / fi
                h_near = round(ratio)
                if 2 <= h_near <= 4 and abs(ratio - h_near) < 0.025:
                    H_inh[j, i] = 1.0

    beta_eff = 0.72
    if mode == "frozen_k_multirhythm":
        # Frozen linear response with matched inhibition (dK/dt = 0, ZERO artificial floor)
        inh_f = beta_eff * (H_inh @ c_raw)
        k_bank = c_raw * (1.0 - np.minimum(inh_f, 0.99))
        k_ref = max(float(np.max(k_bank)), 1e-12)
        lit_peaks = [float(peeled_freqs[j]) for j in sorted(set(active_peaks_idx)) if k_bank[j] > 0.25 * k_ref]
        lit_peaks.sort()
        return {"k_final": k_bank, "peaks": lit_peaks, "w_frame": w_frame}

    if mode == "simple_leaky_multirhythm":
        # Linear leaky bond update with matched H_inh (NO 4/r critical threshold -> subcritical overtones survive!)
        k_bank = np.where(c_raw > 0.15, 0.55, 0.01).astype(np.float64)
        k_star_l = 2.0
        for _ in range(180):
            inh_l = beta_eff * (H_inh @ (k_bank / k_star_l))
            c_net_l = c_raw * (1.0 - np.minimum(inh_l, 0.99))
            k_bank = np.maximum(k_bank + 0.45 * 0.60 * (c_net_l - 0.5 * k_bank), 1e-12)
        k_ref = max(float(np.max(k_bank)), 1e-12)
        lit_peaks = [float(peeled_freqs[j]) for j in sorted(set(active_peaks_idx)) if k_bank[j] > 0.25 * k_ref]
        lit_peaks.sort()
        return {"k_final": k_bank, "peaks": lit_peaks, "w_frame": w_frame}

    # Living comb tooth bonds K_bank under Foundation clrDrift + multi-bounce overtone inhibition
    k_star = clr_rest_bond(r_k_eff)
    k_bank = np.where(c_raw > 0.15, 0.55, 0.01).astype(np.float64)
    dt_b = 0.45
    for _ in range(180):
        inh1 = beta_eff * (H_inh @ (k_bank / k_star))
        c_net1 = c_raw * (1.0 - np.minimum(inh1, 0.99))
        dk1 = clr_drift(0.60, r_k_eff, c_net1, k_bank)
        kp = np.maximum(k_bank + dt_b * dk1, 1e-12)
        inh2 = beta_eff * (H_inh @ (kp / k_star))
        c_net2 = c_raw * (1.0 - np.minimum(inh2, 0.99))
        dk2 = clr_drift(0.60, r_k_eff, c_net2, kp)
        k_bank = np.maximum(k_bank + 0.5 * dt_b * (dk1 + dk2), 1e-12)

    lit_peaks = []
    for j in sorted(set(active_peaks_idx)):
        if k_bank[j] > 0.25 * k_star:
            lit_peaks.append(float(peeled_freqs[j]))
    lit_peaks.sort()
    return {"k_final": k_bank, "peaks": lit_peaks, "w_frame": w_frame}


def _polish_single_frequency_coherent(
    t_arr: np.ndarray,
    resid: np.ndarray,
    w_norm: np.ndarray,
    f0: float,
    half_width: float = 0.016,
) -> float:
    """Weighted coherent-power golden-section refinement around f0 (safe on multi-mode residuals)."""
    grid = np.linspace(max(1e-4, f0 - half_width), f0 + half_width, 19)
    best_f = f0
    best_val = -1.0
    for f_cand in grid:
        v = float(abs(np.sum(w_norm * resid * np.exp(-2j * np.pi * f_cand * t_arr))))
        if v > best_val:
            best_val = v
            best_f = float(f_cand)
    lo = max(1e-4, best_f - half_width / 7.0)
    hi = best_f + half_width / 7.0
    phi_g = (math.sqrt(5.0) - 1.0) / 2.0
    for _ in range(26):
        m1 = hi - phi_g * (hi - lo)
        m2 = lo + phi_g * (hi - lo)
        v1 = float(abs(np.sum(w_norm * resid * np.exp(-2j * np.pi * m1 * t_arr))))
        v2 = float(abs(np.sum(w_norm * resid * np.exp(-2j * np.pi * m2 * t_arr))))
        if v1 > v2:
            hi = m2
        else:
            lo = m1
    return float(0.5 * (lo + hi))


def _polish_single_frequency_airy(
    t_arr: np.ndarray,
    resid: np.ndarray,
    w_norm: np.ndarray,
    f0: float,
    half_width: float = 0.015,
    gamma: float = 0.90,
) -> float:
    """Centered zero-DC Airy phase-lock continuous frequency refinement on an isolated single-rhythm residual."""
    f_est = _polish_single_frequency_coherent(t_arr, resid, w_norm, f0, half_width=half_width)
    ang_r = np.angle(resid)
    w_eff = w_norm * np.minimum(np.abs(resid), 2.5)
    w_eff = w_eff / max(float(np.sum(w_eff)), 1e-12)
    t_bar = float(np.sum(w_eff * t_arr))
    t_c = t_arr - t_bar
    t_var = max(float(np.sum(w_eff * t_c * t_c)), 1.0)
    curv = (1.0 - gamma) * (1.0 + gamma) / ((1.0 - gamma) ** 3)  # |airy_zero_dc''(0)|
    for _ in range(10):
        c_est = np.sum(w_eff * resid * np.exp(-2j * np.pi * f_est * t_c))
        phi_c = float(np.angle(c_est))
        th = ang_r - phi_c - 2.0 * np.pi * f_est * t_c
        grad_th = airy_zero_dc_deriv(gamma, th)
        g_f = float(np.sum(w_eff * (-2.0 * np.pi * t_c) * grad_th))
        step_f = 0.25 * g_f / (4.0 * np.pi * np.pi * t_var * curv)
        f_est = max(1e-4, f_est + float(np.clip(step_f, -1e-4, 1e-4)))
    return float(f_est)


def estimate_pilot_timing_error(
    y_pilot: np.ndarray,
    f_pilot_ref: float,
) -> np.ndarray:
    """Blind closed-loop optical/clock pilot timing-jitter estimator (zero access to signal frequency N)."""
    phi_err = np.angle(np.asarray(y_pilot, dtype=np.complex128))
    return phi_err / (2.0 * np.pi * float(f_pilot_ref))


def _extract_local_peaks(f_arr: np.ndarray, spec: np.ndarray, threshold: float = 0.25) -> List[float]:
    peaks: List[float] = []
    n = len(spec)
    for i in range(n):
        if spec[i] < threshold:
            continue
        left = spec[i - 1] if i > 0 else -1.0
        right = spec[i + 1] if i + 1 < n else -1.0
        if spec[i] >= left and spec[i] >= right:
            peaks.append(float(f_arr[i]))
    return peaks


def track_clock_stretch_airy(
    t_pilot: np.ndarray,
    y_pilot: np.ndarray,
    f_pilot_nom: float = 1.0,
    gamma: float = 0.94,
) -> float:
    """Blind continuous zero-DC Airy phase-lock clock recovery under unknown medium stretch s in [0.6, 2.0]."""
    t_arr = np.asarray(t_pilot, dtype=np.float64)
    y_arr = np.asarray(y_pilot, dtype=np.complex128)
    # Step 1: Living frame-trust glitch rejection on coarse bracket sweep over stretch s
    s_grid = np.linspace(0.65, 1.95, 261)
    y_unit = y_arr / np.maximum(np.abs(y_arr), 1e-6)
    best_s = 1.0
    best_v = -1.0
    for s_c in s_grid:
        c = np.mean(y_unit * np.exp(-2j * np.pi * (f_pilot_nom / s_c) * t_arr))
        v = float(abs(c))
        if v > best_v:
            best_v = v
            best_s = float(s_c)
    # Living frame-trust refinement at best_s to starve outlier pulses in the pilot stream
    u = y_arr * np.exp(-2j * np.pi * (f_pilot_nom / best_s) * t_arr)
    w = np.full(len(y_arr), 0.70, dtype=np.float64)
    z_hat = np.mean(u / np.maximum(np.abs(u), 1e-6))
    for step in range(20):
        frac = step / 19.0
        sig = 1.2 * (0.35 / 1.2) ** frac
        if step > 0:
            z_hat = np.sum(w * u) / max(float(np.sum(w)), 1e-8)
        c_f = frame_trust_align(sig, np.abs(u - z_hat))
        k1 = clr_drift(0.55, 8.0, c_f, w)
        wp = np.maximum(w + 0.30 * k1, 1e-9)
        k2 = clr_drift(0.55, 8.0, c_f, wp)
        w = np.maximum(w + 0.15 * (k1 + k2), 1e-9)
    w_norm = w / max(float(np.sum(w)), 1e-8)
    # Step 2: Continuous zero-DC Airy phase-lock gradient polish on stretched frequency f_eff = f_pilot_nom / s
    f_eff = _polish_single_frequency_airy(t_arr, y_arr, w_norm, f_pilot_nom / best_s, half_width=0.015, gamma=gamma)
    return float(f_pilot_nom / max(f_eff, 1e-8))


# ---------------------------------------------------------------------------
# Gate 4: Hierarchical Coarse-to-Fine Comb Zooming (Rayleigh Wall & Zoom)
# ---------------------------------------------------------------------------

def run_hierarchical_comb_zoom(
    t_obs: np.ndarray,
    y_obs: np.ndarray,
    f_lo: float = 0.20,
    f_hi: float = 2.00,
    n_coarse: int = 32,
    n_fine: int = 32,
    do_zoom: bool = True,
) -> Dict[str, List[float] | int]:
    """Coarse-to-fine living comb zoom using at most 32+32=64 oscillators (vs ~480 flat oscillators)."""
    t_arr = np.asarray(t_obs, dtype=np.float64)
    y_arr = np.asarray(y_obs, dtype=np.complex128)
    f_coarse = np.linspace(f_lo, f_hi, n_coarse)
    Ec = np.exp(-2j * np.pi * np.outer(f_coarse, t_arr))
    w_norm = np.ones(len(t_arr), dtype=np.float64) / float(len(t_arr))
    spec_c = np.abs(Ec @ (w_norm * y_arr))
    idx_c = int(np.argmax(spec_c))
    f_center = float(f_coarse[idx_c])

    if not do_zoom:
        # Coarse-only unzoomed comb (32 oscillators): extracts coarse peaks only
        norm_s = spec_c / max(float(np.max(spec_c)), 1e-8)
        peaks = _extract_local_peaks(f_coarse, norm_s, threshold=0.35)
        return {"peaks": sorted(peaks), "n_osc": n_coarse}

    # Zoom second compact 32-oscillator comb tightly onto [f_center - 0.06, f_center + 0.06]
    half_win = 0.065
    f_fine = np.linspace(max(f_lo, f_center - half_win), min(f_hi, f_center + half_win), n_fine)
    Ef = np.exp(-2j * np.pi * np.outer(f_fine, t_arr))
    # Iterative living orthogonal peeling + clrDrift tooth locking on fine comb
    resid = y_arr.copy()
    found_peaks: List[float] = []
    k_star = clr_rest_bond(8.0)
    for _ in range(3):
        proj = Ef @ (w_norm * resid)
        mags = np.abs(proj)
        j_top = int(np.argmax(mags))
        amp_top = float(mags[j_top])
        if amp_top < 0.30:
            break
        f_pol = _polish_single_frequency_airy(t_arr, resid, w_norm, float(f_fine[j_top]), half_width=0.005)
        e_pol = np.exp(-2j * np.pi * f_pol * t_arr)
        c_pol = np.sum(w_norm * resid * e_pol)
        # Verify supercritical clrDrift lock on fine tooth
        c_coh = min(float(abs(c_pol)) / max(float(np.sqrt(np.mean(np.abs(y_arr) ** 2))) * 0.65, 1e-6), 1.0)
        k_t = 0.5
        for _ in range(30):
            k_t = max(k_t + 0.3 * float(clr_drift(0.55, 8.0, c_coh, k_t)), 1e-12)
        if k_t > 0.30 * k_star:
            found_peaks.append(f_pol)
            resid = resid - c_pol * np.conj(e_pol)
        else:
            break
    found_peaks.sort()
    return {"peaks": found_peaks, "n_osc": n_coarse + n_fine}
