"""Continuous-time coupled-oscillator, waveguide cascade, and symplectic wave-sieve physics for Experiment R-J6.

All mechanisms are pure physics, mathematics, and geometry (zero neural networks, zero backpropagation,
zero trained probes), corresponding 1-to-1 with the machine-checked theorems in
`experiments/geometry_of_number/living_wave_sieve_proof/LivingWaveSieve.lean`.
"""
from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any, Dict, Optional, Tuple
import numpy as np
from scipy.special import i0e, i1e

from experiments.geometry_of_number.living_wave_sieve.worlds import (
    is_prime,
    prime_factors_le,
    smallest_prime_factor,
)

_GL_X, _GL_W = np.polynomial.legendre.leggauss(32)


# =============================================================================
# 1. BESSEL RESPONSE, SHIFTED-NUCLEATION CLR COST, & FABRY-PEROT AIRY KERNELS
# =============================================================================

def bessel_r0(k: np.ndarray) -> np.ndarray:
    """Modified Bessel ratio R_0(K) = I_1(K) / I_0(K) for K >= 0 (exact small-K series, zero floor)."""
    k_arr = np.asarray(k, dtype=np.float64)
    if np.any(k_arr < 0.0):
        raise RuntimeError(f"Negative argument in bessel_r0: min={float(np.min(k_arr))}")
    small = k_arr < 1e-4
    k_safe = np.where(small, 1.0, k_arr)
    taylor = 0.5 * k_arr * (1.0 - (k_arr * k_arr) / 8.0 + (k_arr ** 4) / 48.0)
    exact = i1e(k_safe) / i0e(k_safe)
    return np.where(small, taylor, exact)


def shifted_clr_slope(k: np.ndarray, r: float, k_obs: float = 0.0) -> np.ndarray:
    """Shifted-nucleation CLR cost slope 2 K / (r R_0(K + k_obs)), reducing to exact Foundation CLR at k_obs = 0."""
    k_arr = np.asarray(k, dtype=np.float64)
    if np.any(k_arr < 0.0) or k_obs < 0.0:
        raise RuntimeError("Negative bond or k_obs in shifted_clr_slope")
    tot = k_arr + k_obs
    if k_obs == 0.0:
        small = k_arr < 1e-4
        k_safe = np.where(small, 1.0, k_arr)
        taylor = (4.0 / r) * (1.0 + (k_arr * k_arr) / 8.0 - (k_arr ** 4) / 192.0)
        exact = (2.0 * k_safe) / (r * (i1e(k_safe) / i0e(k_safe)))
        return np.where(small, taylor, exact)
    r0 = bessel_r0(tot)
    return (2.0 * k_arr) / np.maximum(r * r0, 1e-300)


def shifted_clr_cost(k: np.ndarray, r: float, k_obs: float = 0.0) -> np.ndarray:
    """Exact 32-point Gauss-Legendre integral Phi_{r, k_obs}(K) = int_0^K [2 s / (r R_0(s + k_obs))] ds.

    For k_obs > 0, uses the exact pole-canceling change of variables s = k_obs * (exp(u) - 1) on
    u in [0, log(1 + K / k_obs)] so ds = k_obs * exp(u) du cancels R_0(k_obs * exp(u)) ~ (1/2) k_obs exp(u)
    analytically to machine precision (~1e-15) across all k_obs > 0.
    """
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
    """Smooth C^1 cosine schedule w(t) from 1 at t=0 to 0 at t>=t_cool, plus exact dw/dt."""
    if t_cool <= 0.0 or t_phys >= t_cool:
        return 0.0, 0.0
    if t_phys <= 0.0:
        return 1.0, 0.0
    u = t_phys / t_cool
    w = 0.5 * (1.0 + math.cos(math.pi * u))
    dw = -0.5 * (math.pi / t_cool) * math.sin(math.pi * u)
    return w, dw


# =============================================================================
# 2. EXACT STORMER-VERLET (LEAPFROG) SYMPLECTIC WAVE INTEGRATOR
# =============================================================================

def stormer_verlet_wave(ratios: np.ndarray, n_sub_min: int = 180) -> Tuple[np.ndarray, float]:
    """Integrate harmonic resonator q'' + om^2 q = 0 (om = 2*pi) from (q_0, p_0) = (1, 0) over T = ratio
    via symplectic Stormer-Verlet steps; return (normalized standing-wave cosine, max shadow-Hamiltonian drift)."""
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


def verify_first_laws(seed: int = 1300000) -> Dict[str, float]:
    """Gate-1 verification of exact Airy, subharmonic prime-silence, octave-break, and Stormer-Verlet laws."""
    rng = np.random.default_rng(seed)
    thetas = rng.uniform(-4.0 * math.pi, 4.0 * math.pi, size=2048)

    # 1. airyZeroDC(0, theta) == cos(theta)
    zero_cos_err = float(np.max(np.abs(airy_zero_dc(thetas, 0.0) - np.cos(thetas))))

    # 2. Affine bridge (1 + gamma) * airyPos - (1 - gamma) == 2 * gamma * airyZeroDC & zero circle integral
    bridge_err = 0.0
    dc_int_err = 0.0
    grid = np.linspace(0.0, 2.0 * math.pi, 4096, endpoint=False)
    for gam in (0.25, 0.65, 0.88, 0.975):
        ap = airy_pos(thetas, gam)
        az = airy_zero_dc(thetas, gam)
        bridge_err = max(bridge_err, float(np.max(np.abs((1.0 + gam) * ap - (1.0 - gam) - 2.0 * gam * az))))
        dc_int_err = max(dc_int_err, abs(float(np.mean(airy_zero_dc(grid, gam)))))

    # 3. Subharmonic sqrt-cone primality equivalence on n in 2..200
    cone_mismatches = 0
    for n in range(2, 201):
        ds = np.arange(2, int(math.isqrt(n)) + 1, dtype=np.float64)
        strict_silent = True if ds.size == 0 else bool(np.max(airy_zero_dc((2.0 * math.pi * n) / ds, 0.85)) < 1.0 - 1e-12)
        if strict_silent != is_prime(n):
            cone_mismatches += 1

    # 4. Subharmonic octave-aliasing break at false octave 2*omega_0 vs true omega_0
    lam0 = 1.93
    w0 = (2.0 * math.pi) / lam0
    ms = np.arange(1, 40, dtype=np.float64)
    odds = 2.0 * ms + 1.0
    false_oct_err = max(
        float(np.max(np.abs(np.cos((2.0 * w0) * (ms * lam0)) - 1.0))),
        float(np.max(np.abs(np.cos((0.5 * (2.0 * w0)) * (ms * lam0)) - 1.0))),
    )
    true_odd_err = max(
        float(np.max(np.abs(np.cos(w0 * (odds * lam0)) - 1.0))),
        float(np.max(np.abs(np.cos((0.5 * w0) * (odds * lam0)) + 1.0))),
    )

    # 5. Stormer-Verlet symplectic Jacobian det = 1, shadow-Hamiltonian drift, and O(h^2) phase convergence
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
    sv_order_ratio = err_f / max(err_c, 1e-30)

    return {
        "airy_zero_cos_err": zero_cos_err,
        "airy_bridge_err": bridge_err,
        "airy_dc_integral_err": dc_int_err,
        "sqrt_cone_mismatches": float(cone_mismatches),
        "octave_break_err": max(false_oct_err, true_odd_err),
        "sv_det_err": det_err,
        "sv_shadow_dh_max": max(dh_coarse, dh_fine),
        "sv_phase_err_fine": err_f,
        "sv_order_ratio": sv_order_ratio,
    }


# =============================================================================
# 3. GATE 2: MANY-BODY 2D CONFORMAL SL(2, R) LIVING CRYSTAL + SYMPLECTIC SIEVE
# =============================================================================

@dataclass(frozen=True)
class ManyBodyConformalParams:
    r: float = 5.0
    sigma_hot: float = 1.40
    sigma_cold_factor: float = 0.28
    sigma_fine_factor: float = 0.055
    tau_coarse: float = 0.30
    tau_fine: float = 0.04
    beta_base: float = 350.0
    g1: float = 0.20
    gv: float = 8.0
    gy: float = 2.0
    eta_u_base: float = 0.10
    eta_lb_coarse: float = 0.12
    eta_lb_stage1_cold: float = 0.012
    eta_lb_fine: float = 0.008
    eta_k: float = 1.20
    k0: float = 0.40
    k_obs_stage1: float = 0.015
    dt_stage1: float = 0.006
    steps_stage1: int = 11000
    t_cool1: float = 32.0
    t_k_start1: float = 32.0
    t_k_span1: float = 10.0
    dt_stage2: float = 0.005
    steps_stage2: int = 7000
    t_cool2: float = 16.0
    r_batch: int = 10
    gamma_sieve: float = 0.80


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
    """Evaluate exact 2D Conformal SL(2, R) Free Coherence Capital F, alignments c_e, d2, and sum_i log P_i."""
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


def solve_schur_hookean_collective_mode(
    W: int,
    M_op: int,
    edges: np.ndarray,
    x_settled: np.ndarray,
    lam_settled: np.ndarray,
    K_raw: np.ndarray,
    n_iter: int = 400,
) -> np.ndarray:
    """Zero-threshold, zero-rounding 4x4 Schur-complement collective Hookean crystal mode.

    Minimizes 1/2 sum_{e in add} K_e (x_dst - x_src - d_a)^2 + 1/2 sum_{e in mult} K_e (x_dst - m_o x_src)^2
    over (x, d_add, m_mult) subject to ||d_add||^2 = 1 using ALL raw continuous bond stiffnesses K_raw >= 0,
    then normalizes units by the smallest positive emergent additive translation quantum min_a |d_a| = 1.
    """
    src, dst, op = edges[:, 0], edges[:, 1], edges[:, 2]
    w_e = np.maximum(np.asarray(K_raw, dtype=np.float64), 0.0)

    mult_ops = [o for o in range(M_op) if abs(math.exp(float(lam_settled[o])) - 1.0) > 0.35]
    add_ops = [o for o in range(M_op) if o not in mult_ops]
    if not add_ops or not mult_ops:
        s_step = max(float(np.median(np.diff(np.sort(x_settled)))), 1e-6)
        return (x_settled - float(np.min(x_settled))) / s_step + 1.0

    m_sl: Dict[int, float] = {o: max(math.exp(float(lam_settled[o])), 1.05) for o in mult_ops}
    n_add = len(add_ops)
    add_idx = {o: i for i, o in enumerate(add_ops)}
    dim = W + n_add
    H_add = np.zeros((dim, dim), dtype=np.float64)
    for e_i in range(len(edges)):
        ke = float(w_e[e_i])
        if ke <= 0.0:
            continue
        u, v, o = int(src[e_i]), int(dst[e_i]), int(op[e_i])
        if o in add_idx:
            ai = W + add_idx[o]
            H_add[v, v] += ke
            H_add[u, u] += ke
            H_add[ai, ai] += ke
            H_add[v, u] -= ke
            H_add[u, v] -= ke
            H_add[v, ai] -= ke
            H_add[ai, v] -= ke
            H_add[u, ai] += ke
            H_add[ai, u] += ke

    xe = np.ones(W, dtype=np.float64)
    d = np.ones(n_add, dtype=np.float64)
    eye_w = 1e-8 * np.eye(W, dtype=np.float64)
    for _ in range(n_iter):
        H = H_add.copy()
        for o in mult_ops:
            mo = m_sl[o]
            m = op == o
            us, vs_i, kms = src[m], dst[m], w_e[m]
            np.add.at(H, (vs_i, vs_i), kms)
            np.add.at(H, (us, us), kms * (mo * mo))
            np.add.at(H, (vs_i, us), -kms * mo)
            np.add.at(H, (us, vs_i), -kms * mo)
        Hxx = H[:W, :W] + eye_w
        Hxd = H[:W, W:]
        Hdd = H[W:, W:]
        A = np.linalg.solve(Hxx, Hxd)
        S = 0.5 * ((Hdd - Hxd.T @ A) + (Hdd - Hxd.T @ A).T)
        _, Vd = np.linalg.eigh(S)
        d = Vd[:, 0]
        xe = -A @ d
        if float(np.median(xe)) < 0.0:
            xe, d = -xe, -d
        for o in mult_ops:
            m = op == o
            wm = w_e[m]
            xs_m, xd_m = xe[src[m]], xe[dst[m]]
            den_m = float(np.sum(wm * xs_m * xs_m))
            if den_m > 1e-12:
                m_sl[o] = max(float(np.sum(wm * xs_m * xd_m) / den_m), 1.05)

    d_abs = np.abs(d)
    pos_d = d_abs[d_abs > 1e-7]
    unit_d = float(np.min(pos_d)) if len(pos_d) > 0 else 1.0
    return xe / unit_d


def _solve_offline_irls_oracle(
    W: int,
    M_op: int,
    edges: np.ndarray,
    seed: int,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Offline multi-start global matrix-inversion + 61-point grid-search Cauchy IRLS benchmark."""
    rng = np.random.default_rng(seed + 333)
    src, dst, op = edges[:, 0], edges[:, 1], edges[:, 2]
    E = len(edges)
    best_loss = float("inf")
    best_out: Optional[Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = None
    gl_grid = np.linspace(-0.2, 1.3, 61)
    eye_w = 1e-4 * np.eye(W, dtype=np.float64)

    for _ in range(6):
        x = rng.normal(0.0, 1.0, size=W)
        x = (x - np.mean(x)) / max(float(np.std(x)), 1e-6)
        lam = rng.uniform(0.0, 0.8, size=M_op)
        bt = rng.normal(0.0, 0.2, size=M_op)
        w = np.ones(E, dtype=np.float64)
        for _it in range(60):
            ep, em = np.exp(0.5 * lam[op]), np.exp(-0.5 * lam[op])
            H = eye_w.copy()
            rhs = np.zeros(W, dtype=np.float64)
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
            sig = max(float(np.median(np.abs(dx))) * 1.4826, 0.015)
            w = 1.0 / (1.0 + (dx / sig) ** 2)
        dx = np.exp(-0.5 * lam[op]) * x[dst] - np.exp(0.5 * lam[op]) * x[src] - bt[op]
        loss = float(np.sum(np.log1p((dx / 0.03) ** 2)))
        if loss < best_loss:
            best_loss = loss
            best_out = (x.copy(), lam.copy(), bt.copy(), w.copy())

    if best_out is None:
        raise RuntimeError("Offline IRLS failed to produce a finite state")
    return best_out


def eval_symplectic_sieve_on_ruler(
    r_all: np.ndarray,
    perm: np.ndarray,
    true_int: np.ndarray,
    gamma: float = 0.80,
) -> Dict[str, float]:
    """Run multi-step Stormer-Verlet Symplectic Wave-Sieve on emergent anonymous coordinates r_all.

    Evaluates strictly on unseen coprime-to-6 integers n in [25..W] (zero x5, x7, x11 edges exist in the graph).
    """
    W = len(r_all)
    tr = np.arange(1, W + 1, dtype=np.float64)
    med_dr = float(np.median(np.abs(r_all[perm] - tr)))
    corr = float(np.corrcoef(r_all[perm], tr)[0, 1]) if float(np.std(r_all)) > 1e-9 else 0.0

    cands = np.where(r_all >= 1.6)[0]
    cands = cands[np.argsort(r_all[cands], kind="mergesort")]
    rc = np.minimum(r_all[cands], 1e4)
    if len(rc) < 5:
        return {
            "med_dr": med_dr,
            "corr": corr,
            "prime_auroc": 0.5,
            "factor_acc": 0.0,
            "max_shadow_dh": 0.0,
        }

    cos_qu, dh0 = stormer_verlet_wave(rc)
    max_dh = dh0
    qu = ((1.0 - gamma) ** 2) / (1.0 - 2.0 * gamma * cos_qu + gamma * gamma)

    p_scores: list[float] = []
    c_scores: list[float] = []
    f_hits = 0
    f_tot = 0
    for n_val in range(25, W + 1):
        if math.gcd(n_val, 6) != 1:
            continue
        vid = int(perm[n_val - 1])
        rv = float(r_all[vid])
        # Exact Lean-proven wave-train coherence cone (LivingWaveSieve.prime_subharmonic_sqrt_cone_iff)
        pm = (rc * rc <= rv + 0.5).astype(np.float64)
        cos_rp, dh1 = stormer_verlet_wave(rv / np.maximum(rc, 0.5))
        max_dh = max(max_dh, dh1)
        rp = ((1.0 - gamma) ** 2) / (1.0 - 2.0 * gamma * cos_rp + gamma * gamma)
        wv = qu * pm * rp
        sil = -float(np.max(wv)) if np.any(pm > 0.0) else -1.0
        if is_prime(n_val):
            p_scores.append(sil)
        else:
            c_scores.append(sil)
            f_tot += 1
            if float(np.max(wv)) > 0.0:
                pred_factor = int(true_int[int(cands[int(np.argmax(wv))])])
                if pred_factor in prime_factors_le(n_val, n_val):
                    f_hits += 1

    pos = np.array(p_scores, dtype=np.float64)
    neg = np.array(c_scores, dtype=np.float64)
    wins = sum(float(np.sum(p > neg)) + 0.5 * float(np.sum(p == neg)) for p in pos)
    p_auc = float(wins / max(1, len(pos) * len(neg)))

    return {
        "med_dr": med_dr,
        "corr": corr,
        "prime_auroc": p_auc,
        "factor_acc": float(f_hits / max(1, f_tot)),
        "max_shadow_dh": max_dh,
    }


def settle_manybody_arm(
    W: int,
    M_op: int,
    edges: np.ndarray,
    arm: str,
    seed: int,
    params: ManyBodyConformalParams,
) -> Dict[str, np.ndarray]:
    """Run two-stage coupled 2D Conformal SL(2, R) ODE (or offline IRLS oracle) under matched schedules."""
    if arm == "irls_aff":
        xb, lb, btb, kb = _solve_offline_irls_oracle(W, M_op, edges, seed)
        return {"x": xb, "lam": lb, "bt": btb, "K": kb}
    if arm not in ("living_clr", "frozen_k", "simple_leaky_pos", "simple_leaky_ac", "huber_flow"):
        raise ValueError(f"Unsupported many-body arm: {arm}")

    E = len(edges)
    src, dst, op = edges[:, 0], edges[:, 1], edges[:, 2]
    M_dst = np.zeros((E, W), dtype=np.float64)
    M_dst[np.arange(E), dst] = 1.0
    M_src = np.zeros((E, W), dtype=np.float64)
    M_src[np.arange(E), src] = 1.0
    M_op_m = np.zeros((E, M_op), dtype=np.float64)
    M_op_m[np.arange(E), op] = 1.0

    sr = math.sqrt(899.0 / (float(W * W) - 1.0))
    sig_c = params.sigma_cold_factor * sr
    sig_f = params.sigma_fine_factor * sr
    beta_a = params.beta_base / (sr * sr)
    eta_u = params.eta_u_base * (30.0 / float(W))
    decay_matched = (2.0 * params.eta_k) / params.r  # 0.48 matched across living_clr & leaky rivals!

    rng = np.random.default_rng(seed)
    x, y, lam, bt = init_conformal_batch(rng, params.r_batch, W, M_op)
    K = np.full((params.r_batch, E), params.k0, dtype=np.float64)

    dt1 = params.dt_stage1
    gd1 = params.tau_coarse * beta_a
    for st in range(params.steps_stage1):
        for stage in range(2):
            tp = (st + 0.5 * stage) * dt1
            wc, _ = cosine_cool(tp, params.t_cool1)
            sig = sig_c + (params.sigma_hot - sig_c) * wc
            elb1 = min(params.eta_lb_coarse, params.eta_lb_stage1_cold * ((sig / sig_c) ** 2))
            ek = 0.0 if tp < params.t_k_start1 else params.eta_k * min(1.0, (tp - params.t_k_start1) / params.t_k_span1)
            xs, ys, ls, bs, Ks = (x, y, lam, bt, K) if stage == 0 else (xm, ym, lm, bm, Km)
            s2 = sig * sig
            ep, em = np.exp(0.5 * ls)[:, op], np.exp(-0.5 * ls)[:, op]
            dx = em * xs[:, dst] - ep * xs[:, src] - bs[:, op]
            dy = em * ys[:, dst] - ep * ys[:, src]
            den = s2 + dx * dx + dy * dy
            ce = (s2 - (dx * dx + dy * dy)) / den
            fac = -2.0 / (sig * np.sqrt(den)) if arm == "huber_flow" else -(4.0 * s2) / (den * den)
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
            if arm in ("frozen_k", "huber_flow") or ek <= 0.0:
                dk = np.zeros_like(Ks)
            elif arm == "simple_leaky_pos":
                dk = (ek / params.eta_k) * (params.eta_k * (0.5 * (1.0 + ce)) - decay_matched * Ks)
            elif arm == "simple_leaky_ac":
                dk = (ek / params.eta_k) * (params.eta_k * np.maximum(ce, 0.0) - decay_matched * Ks)
            else:
                dk = ek * (bessel_r0(Ks + params.k_obs_stage1) * ce - 2.0 * Ks / params.r)
            if stage == 0:
                xm = x + 0.5 * dt1 * eta_u * gx
                ym = y + 0.5 * dt1 * eta_u * gy
                lm = ls + 0.5 * dt1 * elb1 * gl
                bm = bs + 0.5 * dt1 * elb1 * gb
                Km = np.maximum(K + 0.5 * dt1 * dk, 1e-30)
            else:
                x = x + dt1 * eta_u * gx
                y = y + dt1 * eta_u * gy
                lam = lam + dt1 * elb1 * gl
                bt = bt + dt1 * elb1 * gb
                K = np.maximum(K + dt1 * dk, 1e-30)

    F1, c1, _, sum_lse = eval_conformal_free_capital(
        x, y, lam, bt, K, edges, params.r, sig_c, params.g1, params.gv, params.gy,
        params.tau_coarse, beta_a, k_obs=params.k_obs_stage1,
    )
    if arm == "living_clr":
        best = int(np.argmax(F1))
    else:
        w_arm = K if arm not in ("frozen_k", "huber_flow") else np.ones_like(K)
        best = int(np.argmax(np.sum(w_arm * c1, axis=1) - params.tau_coarse * sum_lse))

    x1 = x[best:best + 1].copy()
    y1 = y[best:best + 1].copy()
    l1 = lam[best:best + 1].copy()
    b1 = bt[best:best + 1].copy()
    K1 = K[best:best + 1].copy()

    # Stage 2: CFL-invariant fine resolution cooling + autonomous post-cooling window
    dt2 = params.dt_stage2
    for st in range(params.steps_stage2):
        for stage in range(2):
            tp = (st + 0.5 * stage) * dt2
            wf, _ = cosine_cool(tp, params.t_cool2)
            sig = sig_f + (sig_c - sig_f) * wf
            tau_t = params.tau_fine + (params.tau_coarse - params.tau_fine) * wf
            gd_t = tau_t * beta_a
            scale2 = (sig / sig_c) ** 2
            eu_t = eta_u * scale2
            elb_t = params.eta_lb_fine * scale2
            xs, ys, ls, bs, Ks = (x1, y1, l1, b1, K1) if stage == 0 else (xm, ym, lm, bm, Km)
            s2 = sig * sig
            ep, em = np.exp(0.5 * ls)[:, op], np.exp(-0.5 * ls)[:, op]
            dx = em * xs[:, dst] - ep * xs[:, src] - bs[:, op]
            dy = em * ys[:, dst] - ep * ys[:, src]
            den = s2 + dx * dx + dy * dy
            ce = (s2 - (dx * dx + dy * dy)) / den
            fac = -2.0 / (sig * np.sqrt(den)) if arm == "huber_flow" else -(4.0 * s2) / (den * den)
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
            gx += 2.0 * gd_t * np.sum(Ps * dfx, axis=2)
            gy += 2.0 * gd_t * np.sum(Ps * dfy, axis=2)
            gl = (-0.5 * (kfx * (em * xs[:, dst] + ep * xs[:, src]) + kfy * (em * ys[:, dst] + ep * ys[:, src]))) @ M_op_m
            gb = (-kfx) @ M_op_m
            if arm in ("frozen_k", "huber_flow"):
                dk = np.zeros_like(Ks)
            elif arm == "simple_leaky_pos":
                dk = params.eta_k * (0.5 * (1.0 + ce)) - decay_matched * Ks
            elif arm == "simple_leaky_ac":
                dk = params.eta_k * np.maximum(ce, 0.0) - decay_matched * Ks
            else:
                dk = params.eta_k * (bessel_r0(Ks + params.k_obs_stage1) * ce - 2.0 * Ks / params.r)
            if stage == 0:
                xm = x1 + 0.5 * dt2 * eu_t * gx
                ym = y1 + 0.5 * dt2 * eu_t * gy
                lm = ls + 0.5 * dt2 * elb_t * gl
                bm = bs + 0.5 * dt2 * elb_t * gb
                Km = np.maximum(K1 + 0.5 * dt2 * dk, 1e-30)
            else:
                x1 = x1 + dt2 * eu_t * gx
                y1 = y1 + dt2 * eu_t * gy
                l1 = l1 + dt2 * elb_t * gl
                b1 = b1 + dt2 * elb_t * gb
                K1 = np.maximum(K1 + dt2 * dk, 1e-30)

    xb, yb, lb, btb, kb = x1[0], y1[0], l1[0], b1[0], K1[0]
    if arm == "huber_flow":
        dx_h = np.exp(-0.5 * lb)[op] * xb[dst] - np.exp(0.5 * lb)[op] * xb[src] - btb[op]
        k_eff = 1.0 / np.sqrt(sig_f * sig_f + dx_h * dx_h)
    else:
        k_eff = kb
    return {"x": xb, "y": yb, "lam": lb, "bt": btb, "K": k_eff, "K_state": kb}


def audit_manybody_autonomous_and_rk2(
    W: int,
    M_op: int,
    edges: np.ndarray,
    seed: int,
    params: ManyBodyConformalParams,
) -> Dict[str, float]:
    """Gate-1 first-laws audit on the Stage-2 autonomous window [t_cool2, T2]:
    checks zero external work, continuous-time energy balance, step-by-step MonotoneOn F ascent,
    exact state snapshot/restore, and full-window RK2 step refinement (dt vs dt/2)."""
    E = len(edges)
    src, dst, op = edges[:, 0], edges[:, 1], edges[:, 2]
    M_dst = np.zeros((E, W), dtype=np.float64)
    M_dst[np.arange(E), dst] = 1.0
    M_src = np.zeros((E, W), dtype=np.float64)
    M_src[np.arange(E), src] = 1.0
    M_op_m = np.zeros((E, M_op), dtype=np.float64)
    M_op_m[np.arange(E), op] = 1.0

    sr = math.sqrt(899.0 / (float(W * W) - 1.0))
    sig_c = params.sigma_cold_factor * sr
    sig_f = params.sigma_fine_factor * sr
    beta_a = params.beta_base / (sr * sr)
    scale_f = (sig_f / sig_c) ** 2
    eta_u_base_w = params.eta_u_base * (30.0 / float(W))
    eta_u_f = eta_u_base_w * scale_f
    eta_lb_f = params.eta_lb_fine * scale_f
    tau_f = params.tau_fine
    gd_f = tau_f * beta_a
    k_obs_a = params.k_obs_stage1

    # Warm-cool a 2-start anonymous batch to t = t_cool2 so Gate 1 audits the actual stiff
    # near-crystallized Stage-2 operating regime (dx_true << sig_f, K_true ~ 1.48) rather than O(1) noise.
    rng = np.random.default_rng(seed)
    x0, y0, l0, b0 = init_conformal_batch(rng, 2, W, M_op)
    K0 = np.full((2, E), params.k0, dtype=np.float64)
    dt1_w = params.dt_stage1
    gd1_w = params.tau_coarse * beta_a
    for st in range(params.steps_stage1):
        for stage in range(2):
            tp = (st + 0.5 * stage) * dt1_w
            wc, _ = cosine_cool(tp, params.t_cool1)
            sig = sig_c + (params.sigma_hot - sig_c) * wc
            elb1 = min(params.eta_lb_coarse, params.eta_lb_stage1_cold * ((sig / sig_c) ** 2))
            ek = 0.0 if tp < params.t_k_start1 else params.eta_k * min(1.0, (tp - params.t_k_start1) / params.t_k_span1)
            xs, ys, ls, bs, Ks = (x0, y0, l0, b0, K0) if stage == 0 else (xmw, ymw, lmw, bmw, Kmw)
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
            gx += 2.0 * gd1_w * np.sum(Ps * dfx, axis=2)
            gy += 2.0 * gd1_w * np.sum(Ps * dfy, axis=2)
            gl = (-0.5 * (kfx * (em * xs[:, dst] + ep * xs[:, src]) + kfy * (em * ys[:, dst] + ep * ys[:, src]))) @ M_op_m
            gb = (-kfx) @ M_op_m
            dk = np.zeros_like(Ks) if ek <= 0.0 else ek * (bessel_r0(Ks + k_obs_a) * ce - 2.0 * Ks / params.r)
            if stage == 0:
                xmw = x0 + 0.5 * dt1_w * eta_u_base_w * gx
                ymw = y0 + 0.5 * dt1_w * eta_u_base_w * gy
                lmw = ls + 0.5 * dt1_w * elb1 * gl
                bmw = bs + 0.5 * dt1_w * elb1 * gb
                Kmw = np.maximum(K0 + 0.5 * dt1_w * dk, 1e-30)
            else:
                x0 = x0 + dt1_w * eta_u_base_w * gx
                y0 = y0 + dt1_w * eta_u_base_w * gy
                l0 = l0 + dt1_w * elb1 * gl
                b0 = b0 + dt1_w * elb1 * gb
                K0 = np.maximum(K0 + dt1_w * dk, 1e-30)

    dt2_w = params.dt_stage2
    n_cool2_steps = int(math.ceil(params.t_cool2 / dt2_w))
    for st in range(n_cool2_steps):
        for stage in range(2):
            tp = (st + 0.5 * stage) * dt2_w
            wf, _ = cosine_cool(tp, params.t_cool2)
            sig = sig_f + (sig_c - sig_f) * wf
            tau_t = params.tau_fine + (params.tau_coarse - params.tau_fine) * wf
            gd_t = tau_t * beta_a
            sc2 = (sig / sig_c) ** 2
            eu_t = eta_u_base_w * sc2
            elb_t = params.eta_lb_fine * sc2
            xs, ys, ls, bs, Ks = (x0, y0, l0, b0, K0) if stage == 0 else (xmw, ymw, lmw, bmw, Kmw)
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
            gx += 2.0 * gd_t * np.sum(Ps * dfx, axis=2)
            gy += 2.0 * gd_t * np.sum(Ps * dfy, axis=2)
            gl = (-0.5 * (kfx * (em * xs[:, dst] + ep * xs[:, src]) + kfy * (em * ys[:, dst] + ep * ys[:, src]))) @ M_op_m
            gb = (-kfx) @ M_op_m
            dk = params.eta_k * (bessel_r0(Ks + k_obs_a) * ce - 2.0 * Ks / params.r)
            if stage == 0:
                xmw = x0 + 0.5 * dt2_w * eu_t * gx
                ymw = y0 + 0.5 * dt2_w * eu_t * gy
                lmw = ls + 0.5 * dt2_w * elb_t * gl
                bmw = bs + 0.5 * dt2_w * elb_t * gb
                Kmw = np.maximum(K0 + 0.5 * dt2_w * dk, 1e-30)
            else:
                x0 = x0 + dt2_w * eu_t * gx
                y0 = y0 + dt2_w * eu_t * gy
                l0 = l0 + dt2_w * elb_t * gl
                b0 = b0 + dt2_w * elb_t * gb
                K0 = np.maximum(K0 + dt2_w * dk, 1e-30)

    # Strictly interior positive bonds (K >= 0.05) + slight perturbation around the crystallized state
    # so autonomous ascent & energy balance experience full crystallized Hessian stiffness with zero floor clamps.
    x0 = x0 + rng.normal(0.0, 0.004, size=x0.shape)
    b0 = b0 + rng.normal(0.0, 0.002, size=b0.shape)
    K0 = np.maximum(K0, 0.05)

    def run_auto_window(dt_val: float, n_st: int, init_tup):
        x, y, lam, bt, K = (np.array(a, dtype=np.float64, copy=True) for a in init_tup)
        F_init, _, _, _ = eval_conformal_free_capital(
            x, y, lam, bt, K, edges, params.r, sig_f, params.g1, params.gv, params.gy, tau_f, beta_a, k_obs_a
        )
        F_prev = F_init.copy()
        min_dF = float("inf")
        int_Fdot = np.zeros(x.shape[0], dtype=np.float64)
        work_auto = 0.0
        k_min = float(np.min(K))

        def rhs(xs, ys, ls, bs, Ks, t_auto_offset: float):
            wf, dwf = cosine_cool(params.t_cool2 + t_auto_offset, params.t_cool2)
            sig_cur = sig_f + (sig_c - sig_f) * wf
            tau_cur = tau_f + (params.tau_coarse - tau_f) * wf
            dsig_dt = (sig_c - sig_f) * dwf
            dtau_dt = (params.tau_coarse - tau_f) * dwf
            s2_cur = sig_cur * sig_cur
            gd_cur = tau_cur * beta_a
            ep, em = np.exp(0.5 * ls)[:, op], np.exp(-0.5 * ls)[:, op]
            dx = em * xs[:, dst] - ep * xs[:, src] - bs[:, op]
            dy = em * ys[:, dst] - ep * ys[:, src]
            d2 = dx * dx + dy * dy
            den = s2_cur + d2
            ce = (s2_cur - d2) / den
            fac = -(4.0 * s2_cur) / (den * den)
            kfx, kfy = Ks * fac * dx, Ks * fac * dy
            gx = (
                (kfx * em) @ M_dst
                - (kfx * ep) @ M_src
                - params.g1 * np.sum(xs, axis=1, keepdims=True)
                - (params.gv / float(W)) * (np.mean(xs * xs, axis=1, keepdims=True) - 1.0) * xs
            )
            gy = (kfy * em) @ M_dst - (kfy * ep) @ M_src - params.gy * ys
            dfx, dfy = xs[:, :, None] - xs[:, None, :], ys[:, :, None] - ys[:, None, :]
            dist2 = dfx * dfx + dfy * dfy
            lg = -beta_a * dist2
            mx = np.max(lg, axis=2, keepdims=True)
            lg_shift = lg - mx
            P = np.exp(lg_shift)
            sum_lse_cur = np.sum(mx[:, :, 0] + np.log(np.mean(P, axis=2)), axis=1)
            P /= np.sum(P, axis=2, keepdims=True)
            Ps = P + np.swapaxes(P, 1, 2)
            gx += 2.0 * gd_cur * np.sum(Ps * dfx, axis=2)
            gy += 2.0 * gd_cur * np.sum(Ps * dfy, axis=2)
            gl = (-0.5 * (kfx * (em * xs[:, dst] + ep * xs[:, src]) + kfy * (em * ys[:, dst] + ep * ys[:, src]))) @ M_op_m
            gb = (-kfx) @ M_op_m
            dk = params.eta_k * (bessel_r0(Ks + k_obs_a) * ce - 2.0 * Ks / params.r)
            fdot = (
                eta_u_f * np.sum(gx * gx + gy * gy, axis=1)
                + eta_lb_f * np.sum(gl * gl + gb * gb, axis=1)
                + np.sum(params.eta_k * bessel_r0(Ks + k_obs_a) * ((shifted_clr_slope(Ks, params.r, k_obs_a) - ce) ** 2), axis=1)
            )
            dF_dsig = np.sum(Ks * (4.0 * sig_cur * d2) / (den * den), axis=1)
            dF_dtau = -sum_lse_cur
            p_ext = dF_dsig * dsig_dt + dF_dtau * dtau_dt
            return gx, gy, gl, gb, dk, fdot, p_ext

        for st_i in range(n_st):
            t0 = st_i * dt_val
            gx1, gy1, gl1, gb1, dk1, fd_0, p1 = rhs(x, y, lam, bt, K, t0)
            xm = x + 0.5 * dt_val * eta_u_f * gx1
            ym = y + 0.5 * dt_val * eta_u_f * gy1
            lm = lam + 0.5 * dt_val * eta_lb_f * gl1
            bm = bt + 0.5 * dt_val * eta_lb_f * gb1
            Km = K + 0.5 * dt_val * dk1
            if float(np.min(Km)) <= 0.0:
                raise RuntimeError("Midpoint bond positivity violation in conformal audit")
            gx2, gy2, gl2, gb2, dk2, fd_m, pm = rhs(xm, ym, lm, bm, Km, t0 + 0.5 * dt_val)
            work_auto += dt_val * max(float(np.max(np.abs(p1))), float(np.max(np.abs(pm))))
            x = x + dt_val * eta_u_f * gx2
            y = y + dt_val * eta_u_f * gy2
            lam = lam + dt_val * eta_lb_f * gl2
            bt = bt + dt_val * eta_lb_f * gb2
            K = K + dt_val * dk2
            if float(np.min(K)) <= 0.0:
                raise RuntimeError("Full-step bond positivity violation in conformal audit")
            _, _, _, _, _, fd_1, _ = rhs(x, y, lam, bt, K, t0 + dt_val)
            int_Fdot += (dt_val / 6.0) * (fd_0 + 4.0 * fd_m + fd_1)
            k_min = min(k_min, float(np.min(Km)), float(np.min(K)))
            F_now, _, _, _ = eval_conformal_free_capital(
                x, y, lam, bt, K, edges, params.r, sig_f, params.g1, params.gv, params.gy, tau_f, beta_a, k_obs_a
            )
            min_dF = min(min_dF, float(np.min(F_now - F_prev)))
            F_prev = F_now

        dF_tot = F_prev - F_init
        bal_err = float(np.max(np.abs(dF_tot - int_Fdot) / (np.abs(dF_tot) + 1.0)))
        return (x, y, lam, bt, K), F_prev, min_dF, bal_err, k_min, work_auto

    init_0 = (x0, y0, l0, b0, K0)
    # Audit step-by-step autonomous F ascent directly at the production Stage-2 step size dt_stage2 = 0.005,
    # alongside the 3-level RK2 refinement & chain-rule energy-balance ladder (0.002 -> 0.001 -> 0.0005).
    n_prod = int(round(1.6 / params.dt_stage2))
    _st_p, F_prod, min_dF_p, _bal_p, k_min_p, work_p = run_auto_window(params.dt_stage2, n_prod, init_0)
    st_dt, _F_dt, min_dF_c, _bal_c, k_min_c, work_c = run_auto_window(0.002, 800, init_0)
    st_h, _F_h, min_dF_h, _bal_h, k_min_h, work_h = run_auto_window(0.001, 1600, init_0)
    st_q, _F_q, min_dF_q, bal_err, k_min_q, work_q = run_auto_window(0.0005, 3200, init_0)
    F_dt = F_prod
    min_dF = min(min_dF_p, min_dF_c, min_dF_h, min_dF_q)
    k_min = min(k_min_p, k_min_c, k_min_h, k_min_q)
    work_auto = max(work_p, work_c, work_h, work_q)

    err_1 = max(float(np.max(np.abs(a - b))) for a, b in zip(st_dt, st_h))
    err_2 = max(float(np.max(np.abs(a - b))) for a, b in zip(st_h, st_q))
    refine_ratio = err_2 / max(err_1, 1e-30)

    # Exact snapshot / restore check
    snap = tuple(a.copy() for a in st_h)
    F_restore, _, _, _ = eval_conformal_free_capital(
        snap[0], snap[1], snap[2], snap[3], snap[4],
        edges, params.r, sig_f, params.g1, params.gv, params.gy, tau_f, beta_a, k_obs_a
    )
    restore_F_diff = float(np.max(np.abs(F_restore - _F_h)))

    return {
        "work_auto": work_auto,
        "min_dF_auto": min_dF,
        "balance_err": bal_err,
        "K_min": k_min,
        "refine_ratio": refine_ratio,
        "restore_F_diff": restore_F_diff,
        "F_gain": float(np.mean(F_dt)),
    }


# =============================================================================
# 4. GATES 3 & 4: PHYSICAL FABRY-PEROT WAVEGUIDE CASCADE + SHIFTED CLR SIEVE
# =============================================================================

@dataclass(frozen=True)
class WaveguideSieveParams:
    w_lo: float = 1.80
    w_hi: float = 5.50
    r_carrier: float = 6.0
    n_harm: int = 4
    gamma_carrier: float = 0.965
    gamma_sub: float = 0.975
    r_cav: float = 46.0
    alpha_abs: float = 3.2
    tau_simple: float = 4.0      # Exact matched decay rate: 1 / tau_simple = 0.25 == 2 * eta_cav / r_cav!
    k_obs_seed: float = 0.006
    dt_cav: float = 0.16
    steps_cav: int = 450
    steps_shift_ep1: int = 650   # T_ep1 = 104.0 (26.0 decay lifetimes to establish deep Epoch-1 quiescence)
    steps_shift_ep2: int = 125   # T_ep2 = 20.0 (5.0 characteristic decay lifetimes post-medium-shift window)


def lock_carrier_wave(
    pulses: np.ndarray,
    mode: str = "clr",
    params: WaveguideSieveParams = WaveguideSieveParams(),
) -> Tuple[float, np.ndarray]:
    """Blind fundamental carrier frequency lock with subharmonic F/2, F/3 octave-aliasing resolution
    and two-stage continuous-time RK2 joint (omega, K_pulse) co-evolution."""
    if mode not in ("clr", "simple", "fft", "rational", "frozen"):
        raise ValueError(f"Unsupported carrier mode: {mode}")
    m = len(pulses)
    harms = np.arange(1, params.n_harm + 1, dtype=np.float64)[:, None]
    short_p = np.sort(pulses)[: min(450, m)]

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
        sub_f = np.sort(pulses)[: min(1200, m)]
        for h in range(1, params.n_harm + 1):
            f_sc += np.mean(np.cos(np.outer(fine_w * float(h), sub_f)), axis=1)
        return float(fine_w[int(np.argmax(f_sc))]), np.ones(m, dtype=np.float64)

    k_out = np.ones(m, dtype=np.float64)
    for sub_p, steps in ((short_p, 120), (pulses, 180)):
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


def evolve_waveguide_irises(
    tubes: np.ndarray,
    pulses: np.ndarray,
    pulse_k: np.ndarray,
    omega_est: float,
    mode: str = "clr",
    cascade: bool = True,
    k_init: Optional[np.ndarray] = None,
    params: WaveguideSieveParams = WaveguideSieveParams(),
    dt_override: Optional[float] = None,
    steps_override: Optional[int] = None,
) -> np.ndarray:
    """Evolve unlabeled physical cavity iris couplings K_a under upstream waveguide absorption shadowing."""
    if mode not in ("clr", "clr_unshifted", "frozen", "simple_pos", "simple_ac", "rational"):
        raise ValueError(f"Unsupported cavity iris mode: {mode}")
    n_cav = len(tubes)
    k = np.full(n_cav, 0.80, dtype=np.float64) if k_init is None else np.array(k_init, dtype=np.float64, copy=True)
    if mode == "frozen":
        return k

    q_car = airy_pos(omega_est * tubes, params.gamma_carrier)
    w_all = pulse_k / max(float(np.sum(pulse_k)), 1e-12)
    keep = w_all > (0.02 / max(1, len(pulses)))
    p_act = pulses[keep]
    w_norm = w_all[keep]
    w_norm = w_norm / max(float(np.sum(w_norm)), 1e-12)

    th_sub = 2.0 * math.pi * (p_act[None, :] / tubes[:, None])
    res_pos = airy_pos(th_sub, params.gamma_sub)
    res_ac = airy_zero_dc(th_sub, params.gamma_sub)
    q_res_pos = q_car[:, None] * res_pos
    q_res_ac = q_car[:, None] * res_ac
    inv_rho = np.minimum((2.0 * math.pi) / np.maximum(omega_est * tubes, 1e-6), 1.0)

    eta_cav = 0.125 * params.r_cav  # Exact matched decay rate: 2 * eta_cav / r_cav = 0.25 == 1 / tau_simple!
    dt = params.dt_cav if dt_override is None else dt_override
    n_steps = params.steps_cav if steps_override is None else steps_override

    def get_cp(kv: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        if not cascade:
            cr = (q_res_ac @ w_norm) / np.maximum(inv_rho, 1e-3)
            pr = (q_res_pos @ w_norm) / np.maximum(inv_rho, 1e-3)
            return np.clip(cr, -1.0, 1.0), np.clip(pr, 0.0, 1.0)
        amp = np.ones(len(p_act), dtype=np.float64)
        cv = np.empty(n_cav, dtype=np.float64)
        pv = np.empty(n_cav, dtype=np.float64)
        ag = 1.0 - np.exp(-params.alpha_abs * kv)
        for a in range(n_cav):
            dn = max(float(inv_rho[a]), 1e-3)
            aw = w_norm * amp
            cv[a] = max(min(float(np.dot(q_res_ac[a], aw) / dn), 1.0), -1.0)
            pv[a] = min(float(np.dot(q_res_pos[a], aw) / dn), 1.0)
            if ag[a] * q_car[a] > 1e-8:
                amp = amp * np.maximum(1.0 - ag[a] * q_res_pos[a], 0.0)
        return cv, pv

    def rhs(kv: np.ndarray) -> np.ndarray:
        cv, pv = get_cp(kv)
        if mode == "clr":
            return eta_cav * (bessel_r0(kv + params.k_obs_seed) * cv - (2.0 * kv) / params.r_cav)
        if mode == "clr_unshifted":
            return eta_cav * (bessel_r0(kv) * cv - (2.0 * kv) / params.r_cav)
        if mode == "simple_pos":
            return (1.0 / params.tau_simple) * (params.tau_simple * pv - kv)
        if mode == "simple_ac":
            return (1.0 / params.tau_simple) * (params.tau_simple * np.maximum(cv, 0.0) - kv)
        ke = kv + params.k_obs_seed
        return eta_cav * ((ke / (2.0 + ke)) * cv - (2.0 * kv) / params.r_cav)

    # Note: floor = 0.0 across ALL modes (including clr_unshifted!) so K = 0 zero-trapping is tested honestly
    for _ in range(n_steps):
        dk1 = rhs(k)
        km = np.maximum(k + dt * dk1, 0.0)
        dk2 = rhs(km)
        k = np.maximum(k + 0.5 * dt * (dk1 + dk2), 0.0)
    return k


def eval_waveguide_readout(
    tubes: np.ndarray,
    kv: np.ndarray,
    is_prime_tube: np.ndarray,
    tube_int_label: np.ndarray,
    prime_pulses: np.ndarray,
    chard_pulses: np.ndarray,
    cgen_pulses: np.ndarray,
    cgen_ints: np.ndarray,
    d_max: int,
    params: WaveguideSieveParams = WaveguideSieveParams(),
) -> Dict[str, float]:
    """Passive hardware waveguide readout (Carrier OFF — zero q_car multiplier at readout!).

    Uses the exact same physical iris absorptance alpha(K_a) = 1 - exp(-alpha_abs * K_a) in [0, 1]
    that governs the training waveguide cascade.
    """
    ap = 1.0 - np.exp(-params.alpha_abs * np.maximum(kv, 0.0))
    ap_sum = float(np.sum(ap))
    ap_purity = float(np.sum(ap[is_prime_tube]) / max(ap_sum, 1e-30))

    active = ap >= 0.50
    tp = int(np.sum(active & is_prime_tube))
    fp = int(np.sum(active & (~is_prime_tube)))
    fn = int(np.sum((~active) & is_prime_tube))
    basis_f1 = float((2 * tp) / max(1, 2 * tp + fp + fn))

    rp_p = ap[:, None] * airy_pos(2.0 * math.pi * (prime_pulses[None, :] / tubes[:, None]), params.gamma_sub)
    rp_ch = ap[:, None] * airy_pos(2.0 * math.pi * (chard_pulses[None, :] / tubes[:, None]), params.gamma_sub)
    trans_p = np.prod(np.maximum(1.0 - rp_p, 0.0), axis=0)
    trans_ch = np.prod(np.maximum(1.0 - rp_ch, 0.0), axis=0)

    wins_t = sum(float(np.sum(p > trans_ch)) + 0.5 * float(np.sum(p == trans_ch)) for p in trans_p)
    trans_auroc = float(wins_t / max(1, len(trans_p) * len(trans_ch)))

    rp_cg = ap[:, None] * airy_pos(2.0 * math.pi * (cgen_pulses[None, :] / tubes[:, None]), params.gamma_sub)
    ring = rp_cg >= 0.20
    spf_hits = 0
    exact_pf = 0
    jacc_sum = 0.0
    n_cg = len(cgen_ints)
    for j, nv in enumerate(cgen_ints):
        r_idx = np.where(ring[:, j])[0]
        if len(r_idx) > 0 and int(tube_int_label[int(r_idx[0])]) == smallest_prime_factor(int(nv)):
            spf_hits += 1
        true_pf = prime_factors_le(int(nv), d_max)
        pred_pf = set(
            int(tube_int_label[int(a)]) if int(tube_int_label[int(a)]) > 0 else -(int(a) + 1)
            for a in r_idx
        )
        jacc_sum += len(true_pf & pred_pf) / max(1, len(true_pf | pred_pf))
        if pred_pf == true_pf:
            exact_pf += 1

    return {
        "ap_purity": ap_purity,
        "basis_f1": basis_f1,
        "trans_auroc": trans_auroc,
        "spf_acc": float(spf_hits / max(1, n_cg)),
        "pf_jacc": float(jacc_sum / max(1, n_cg)),
        "pf_exact": float(exact_pf / max(1, n_cg)),
    }


def audit_waveguide_ode(
    tubes: np.ndarray,
    pulses: np.ndarray,
    omega_true: float,
    params: WaveguideSieveParams = WaveguideSieveParams(),
) -> Dict[str, float]:
    """Gate-1 verification of shifted-nucleation CLR autonomous free-capital ascent & cascade RK2 convergence."""
    # 1. Fixed-field shifted-nucleation CLR Lyapunov ascent & energy balance (matching Theorem 13)
    sub_p = pulses[:600]

    def eval_drive_field(t_phys: float) -> np.ndarray:
        # Stationary post-lock carrier omega(t) == omega_true across autonomous window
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
        c_prev = c_1
    dF_tot = F_prev - F_init
    bal_err = abs(dF_tot - int_Fdot) / (abs(dF_tot) + 1.0)

    # 2. Full cascade RK2 step refinement (dt vs dt/2 vs dt/4 over physical horizon T = 16.0)
    k_dt = evolve_waveguide_irises(tubes, sub_p, np.ones(len(sub_p)), omega_true, "clr", True, None, params, 0.16, 100)
    k_h = evolve_waveguide_irises(tubes, sub_p, np.ones(len(sub_p)), omega_true, "clr", True, None, params, 0.08, 200)
    k_q = evolve_waveguide_irises(tubes, sub_p, np.ones(len(sub_p)), omega_true, "clr", True, None, params, 0.04, 400)
    e1 = float(np.max(np.abs(k_dt - k_h)))
    e2 = float(np.max(np.abs(k_h - k_q)))

    return {
        "work_auto": work_auto,
        "min_dF_auto": min_dF,
        "balance_err": bal_err,
        "cascade_refine_ratio": e2 / max(e1, 1e-30),
        "cascade_err_fine": e2,
    }
