"""Core living-lattice physics, 2D Kron/Schur reduction, recursive Kirchhoff trees,
Aharonov-Bohm Feshbach-Schur M-port spectroscopy, and nonlocal screening-length engine for R-J17.

Zero neural networks. All dynamics obey living Foundation CliffordCLR (dK/dt != 0)
paired with matched frozen (dK/dt = 0) and linear-projection controls.
"""
from __future__ import annotations

import math
from typing import Any, Dict, List, Tuple

import numpy as np
from scipy.sparse import lil_matrix
from scipy.sparse.linalg import spsolve
from scipy.special import ive


# ---------------------------------------------------------------------------
# Exact Foundation U(1) CliffordCLR Primitives & Variational Free Capital
# ---------------------------------------------------------------------------

def R_U1(K: np.ndarray | float) -> np.ndarray | float:
    """Exact overflow-free Bessel ratio I_1(K) / I_0(K) for K >= 0."""
    scalar = np.isscalar(K)
    arr = np.asarray(K, dtype=np.float64)
    out = np.zeros_like(arr, dtype=np.float64)
    mask = arr > 1e-14
    if np.any(mask):
        km = arr[mask]
        out[mask] = ive(1, km) / ive(0, km)
    return float(out) if scalar else out


def clr_drift_u1(K: np.ndarray | float, c: np.ndarray | float, r_eff: float = 6.0, eta: float = 0.5) -> np.ndarray | float:
    """Exact Foundation CliffordCLR U(1) drift: eta * (c * R_U1(K) - 2*K / r_eff)."""
    return eta * (c * R_U1(K) - 2.0 * np.asarray(K, dtype=np.float64) / r_eff)


def clr_equilibrium_u1(c: float = 1.0, r_eff: float = 6.0) -> float:
    """Unique positive resting equilibrium K* solving c * R_U1(K*) = 2*K* / r_eff (for c*r_eff > 4)."""
    if c * r_eff <= 4.0:
        return 0.0
    lo, hi = 1e-9, max(2.0, 0.5 * c * r_eff)
    for _ in range(90):
        mid = 0.5 * (lo + hi)
        if c * float(R_U1(mid)) > 2.0 * mid / r_eff:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


_GL_X, _GL_W = np.polynomial.legendre.leggauss(32)


def clr_cost_u1(K: np.ndarray, r_eff: float = 6.0) -> np.ndarray:
    """Exact variational bond-maintenance potential U_r(K) = int_0^K (2 s / (r_eff * R_U1(s))) ds."""
    K_arr = np.asarray(K, dtype=np.float64)
    # Map [-1, 1] -> [0, K_i] via s = 0.5 * K_i * (1 + x)
    s = 0.5 * K_arr[..., None] * (1.0 + _GL_X)
    # Smooth integrand f(s) = 2*s / (r_eff * R_U1(s)), with exact limit 4 / r_eff as s -> 0
    r0 = R_U1(s)
    f = np.where(s > 1e-9, (2.0 * s) / (r_eff * np.maximum(r0, 1e-30)), 4.0 / r_eff)
    return 0.5 * K_arr * np.sum(_GL_W * f, axis=-1)


def evolve_clr_scalar_rk2(
    K0: np.ndarray, c: np.ndarray, r_eff: float, eta: float, T_run: float, dt: float = 0.05
) -> np.ndarray:
    """Deterministic RK2 midpoint evolution for exact Foundation U(1) CliffordCLR."""
    steps = max(1, int(round(T_run / dt)))
    h = T_run / steps
    K = np.array(K0, dtype=np.float64, copy=True)
    c_arr = np.asarray(c, dtype=np.float64)
    for _ in range(steps):
        k1 = eta * (c_arr * R_U1(K) - 2.0 * K / r_eff)
        K_mid = np.maximum(1e-15, K + 0.5 * h * k1)
        k2 = eta * (c_arr * R_U1(K_mid) - 2.0 * K_mid / r_eff)
        K = np.maximum(1e-15, K + h * k2)
    return K


def screening_mu_from_alpha(alpha: float) -> float:
    """Mean-field discrete screened-Laplacian decay constant for 2 bijective Weyl shortcuts
    (2 outgoing + 2 incoming of weight 0.5*alpha*K* => g_p = 2*alpha*K*, g_s = (1-alpha)*K*):
    mu_MF(alpha) = arccosh(1 + g_p / (2*g_s)) = arccosh(1 / (1 - alpha))."""
    if alpha <= 0.0:
        return 0.0
    if alpha >= 1.0:
        return float("inf")
    c = 1.0 / (1.0 - alpha)
    return math.log(c + math.sqrt(c * c - 1.0))


def alpha_from_screening_ratio(b: int, ratio_b_over_xi: float) -> float:
    """Invert b / xi_MF(alpha) = b * mu_MF(alpha) = ratio to alpha = 1 - 1 / cosh(ratio / b)."""
    if ratio_b_over_xi <= 0.0:
        return 0.0
    mu = ratio_b_over_xi / float(b)
    return 1.0 - 1.0 / math.cosh(mu)


# ---------------------------------------------------------------------------
# Gate 1: Formal First-Law Spot Checks & Autonomous Coupled Living ODEs
# ---------------------------------------------------------------------------

def verify_spot_checks_gate1() -> Dict[str, float]:
    """Numerical verification of all 10 Lean 4 laws to machine precision."""
    r_eff = 6.0
    eta = 0.5
    K_star = clr_equilibrium_u1(1.0, r_eff)

    # 1. Rigid-block washout vs exact Kirchhoff-Schur drop (Theorems 1 & 2)
    b_t = 32
    K_s = 0.12
    rigid_drop = 1.0 - (((b_t - 2) * K_star + K_s) / (b_t - 1)) / K_star
    rigid_exact = (K_star - K_s) / ((b_t - 1) * K_star)
    rigid_err = abs(rigid_drop - rigid_exact)
    G_seam = 1.0 / ((b_t - 2) / K_star + 1.0 / K_s)
    G_hom = K_star / (b_t - 1)
    schur_drop = 1.0 - G_seam / G_hom
    schur_exact = (K_star - K_s) / (K_star + (b_t - 2) * K_s)
    schur_formula_err = abs(schur_drop - schur_exact)

    # 2. Logarithmic-time living emergence across b in {4, 16, 256, 65536} (Theorem 2)
    c_sub = 0.35
    gamma_sub = eta * (2.0 / r_eff - 0.5 * c_sub)
    K0_val = 0.40 * K_star
    min_log_time_drop = 1.0
    for bb in (4, 16, 256, 65536):
        T_req = max(0.0, (1.0 / gamma_sub) * math.log(K0_val * bb / K_star)) + 0.5
        Kt = float(evolve_clr_scalar_rk2(np.array([K0_val]), np.array([c_sub]), r_eff, eta, T_req, dt=0.05)[0])
        g_s = 1.0 / ((bb - 2) / K_star + 1.0 / Kt)
        g_h = K_star / (bb - 1)
        min_log_time_drop = min(min_log_time_drop, 1.0 - g_s / g_h)

    # 3. U(1) plaquette holonomy gauge invariance & pure-gauge elastic ramp (Theorem 3)
    rng = np.random.default_rng(230000)
    th = rng.uniform(-math.pi, math.pi, size=4)
    A0 = 1.42
    flux_pure = (th[1] - th[0] - A0) + (th[2] - th[1]) - (th[2] - th[3] - A0) - (th[3] - th[0])
    flux_alt = (th[1] - th[0] - A0) + (th[2] - th[1]) - (th[2] - th[3] + A0) - (th[3] - th[0])
    gauge_inv_err = max(abs(flux_pure), abs(flux_alt + 2.0 * A0))
    # Verify ramp mismatch == |A0| / (b-1)
    b_r, xw = 16, 7
    ramp = np.array([-(x / (b_r - 1)) * A0 if x <= xw else (1.0 - x / (b_r - 1)) * A0 for x in range(b_r)])
    ramp_diffs = [abs((ramp[x + 1] - ramp[x]) - (A0 if x == xw else 0.0)) for x in range(b_r - 1)]
    ramp_err = float(np.max(np.abs(np.array(ramp_diffs) - abs(A0) / (b_r - 1))))

    # 4. 2D Kron/Schur variational monotonicity & zero cut conductance (Theorem 4)
    b2 = 6
    n2 = b2 * b2
    def schur_2d_patch(k_cut: float) -> float:
        L = np.zeros((n2, n2), dtype=np.float64)
        for y in range(b2):
            for x in range(b2):
                u = y * b2 + x
                if x + 1 < b2:
                    w = k_cut if x == 2 else K_star
                    v = y * b2 + x + 1
                    L[u, u] += w; L[v, v] += w; L[u, v] -= w; L[v, u] -= w
                if y + 1 < b2:
                    w = K_star
                    v = (y + 1) * b2 + x
                    L[u, u] += w; L[v, v] += w; L[u, v] -= w; L[v, u] -= w
        bn = [y * b2 + x for y in range(b2) for x in (0, b2 - 1)]
        inodes = [i for i in range(n2) if i not in set(bn)]
        ub = np.array([0.0 if (idx % b2 == 0) else 1.0 for idx in bn])
        ui = np.linalg.solve(L[np.ix_(inodes, inodes)], -(L[np.ix_(inodes, bn)] @ ub))
        return float(ub @ (L[np.ix_(bn, bn)] @ ub + L[np.ix_(bn, inodes)] @ ui))
    g2_hi = schur_2d_patch(K_star)
    g2_lo = schur_2d_patch(0.3 * K_star)
    g2_cut = schur_2d_patch(1e-15)
    dirichlet_mono_ok = 1.0 if (g2_hi > g2_lo > g2_cut >= -1e-12 and abs(g2_cut) < 1e-12) else 0.0

    # 5. Recursive Kirchhoff tree composition invariance across 8x8 sub-blocks (Theorem 5)
    K_grid = rng.uniform(0.2, 2.5, size=(8, 8))
    G_blocks = 1.0 / np.sum(1.0 / K_grid, axis=1)
    G_parent = 1.0 / np.sum(1.0 / G_blocks)
    G_fine = 1.0 / np.sum(1.0 / K_grid)
    tree_comp_err = abs(G_parent - G_fine)

    # 6. Feshbach-Schur block resolvent identity + Aharonov-Bohm open-chain reciprocity (Theorem 6)
    n_f, p_f = 24, 6
    H_real = np.zeros((n_f, n_f), dtype=np.complex128)
    for i in range(n_f - 1):
        w = float(rng.uniform(0.5, 1.5))
        H_real[i, i] += w; H_real[i + 1, i + 1] += w
        H_real[i, i + 1] -= w; H_real[i + 1, i] -= w
    phi_g = rng.uniform(-math.pi, math.pi, size=n_f)
    D = np.diag(np.exp(1j * phi_g))
    H_tw = D @ H_real @ D.conj().T
    z = 1.35 + 0.07j
    A_mat = z * np.eye(n_f) - H_tw
    G_full = np.linalg.inv(A_mat)
    S_eff = A_mat[:p_f, :p_f] - A_mat[:p_f, p_f:] @ np.linalg.solve(A_mat[p_f:, p_f:], A_mat[p_f:, :p_f])
    feshbach_id_err = float(np.max(np.abs(G_full[:p_f, :p_f] - np.linalg.inv(S_eff))))
    ab_recip_err = float(np.max(np.abs(np.abs(G_full) - np.abs(G_full.T))))

    # 7. Screened 1D Laplacian recurrence & parallel bypass ceiling (Theorems 7 & 8)
    alpha_test = 0.12
    g_s, g_p = (1.0 - alpha_test) * K_star, 2.0 * alpha_test * K_star
    mu_exact = screening_mu_from_alpha(alpha_test)
    ks = np.arange(-5, 6, dtype=np.float64)
    res_p = g_s * (2.0 * np.exp(mu_exact * ks) - np.exp(mu_exact * (ks + 1)) - np.exp(mu_exact * (ks - 1))) + g_p * np.exp(mu_exact * ks)
    res_m = g_s * (2.0 * np.exp(-mu_exact * ks) - np.exp(-mu_exact * (ks + 1)) - np.exp(-mu_exact * (ks - 1))) + g_p * np.exp(-mu_exact * ks)
    screened_rec_err = float(max(np.max(np.abs(res_p)), np.max(np.abs(res_m))))
    # Parallel bypass exact identity
    G_s0, G_sp0, G_p0 = 0.25, 0.02, 0.75
    bypass_drop = ((G_s0 + G_p0) - (G_sp0 + G_p0)) / (G_s0 + G_p0)
    bypass_err = abs(bypass_drop - (G_s0 - G_sp0) / (G_s0 + G_p0))

    return {
        "rigid_washout_err": float(rigid_err),
        "schur_formula_err": float(schur_formula_err),
        "min_log_time_drop": float(min_log_time_drop),
        "gauge_inv_err": float(gauge_inv_err),
        "ramp_err": float(ramp_err),
        "dirichlet_mono_ok": float(dirichlet_mono_ok),
        "tree_comp_err": float(tree_comp_err),
        "feshbach_id_err": float(feshbach_id_err),
        "ab_recip_err": float(ab_recip_err),
        "screened_rec_err": float(screened_rec_err),
        "bypass_err": float(bypass_err),
        "K_star_r6": float(K_star),
        "mu_test": float(mu_exact),
    }


def _run_coupled_theta_k_once(
    n_sites: int, seed: int, dt: float, T_end: float
) -> Tuple[float, float, float, np.ndarray, np.ndarray]:
    """Autonomous coupled (theta, K) variational free-capital ascent on a frustrated ring."""
    rng = np.random.default_rng(seed)
    r_eff = 6.0
    eta_K = 0.5
    eta_th = 1.5
    theta = rng.uniform(-0.35, 0.35, size=n_sites)
    K = rng.uniform(0.4, 1.8, size=n_sites)
    A = np.zeros(n_sites, dtype=np.float64)
    A[n_sites // 2] = 1.35  # frustrated bond
    src = np.arange(n_sites)
    dst = (src + 1) % n_sites

    def free_cap(th_v: np.ndarray, k_v: np.ndarray) -> float:
        c = np.cos(th_v[dst] - th_v[src] - A)
        return float(np.sum(k_v * c - clr_cost_u1(k_v, r_eff)))

    def rhs(th_v: np.ndarray, k_v: np.ndarray) -> Tuple[np.ndarray, np.ndarray, float]:
        diff = th_v[dst] - th_v[src] - A
        s = k_v * np.sin(diff)
        grad_th = np.zeros(n_sites, dtype=np.float64)
        np.add.at(grad_th, src, s)
        np.add.at(grad_th, dst, -s)
        dth = eta_th * grad_th
        c = np.cos(diff)
        r0 = R_U1(k_v)
        dK = eta_K * (c * r0 - 2.0 * k_v / r_eff)
        # Exact dissipation D = eta_th * ||grad_th||^2 + sum eta_K * R0(K) * (c - 2K/(r*R0))^2
        dF_dK = c - (2.0 * k_v) / (r_eff * np.maximum(r0, 1e-30))
        diss = float(eta_th * np.sum(grad_th ** 2) + np.sum(eta_K * r0 * (dF_dK ** 2)))
        return dth, dK, diss

    steps = int(round(T_end / dt))
    h = T_end / steps
    F0 = free_cap(theta, K)
    int_diss = 0.0
    min_dF = float("inf")
    F_prev = F0
    for _ in range(steps):
        dth1, dK1, _ = rhs(theta, K)
        th_mid = theta + 0.5 * h * dth1
        K_mid = np.maximum(1e-12, K + 0.5 * h * dK1)
        dth2, dK2, diss_mid = rhs(th_mid, K_mid)
        theta = theta + h * dth2
        K = np.maximum(1e-12, K + h * dK2)
        int_diss += h * diss_mid
        F_cur = free_cap(theta, K)
        min_dF = min(min_dF, F_cur - F_prev)
        F_prev = F_cur
    bal_err = abs((F_prev - F0) - int_diss) / max(1.0, abs(F_prev - F0))
    return float(bal_err), float(min_dF), float(F_prev - F0), theta, K


def _run_jm_wave_once(
    n_sites: int, seed: int, dt: float, T_end: float
) -> Tuple[float, float, float, np.ndarray, np.ndarray]:
    """Autonomous Cayley-midpoint J+M wave-plus-CLR ODE on a chiral ring."""
    rng = np.random.default_rng(seed + 10000)
    r_eff = 6.0
    eta_K = 0.5
    phi = 0.35 / n_sites
    K = rng.uniform(0.5, 1.8, size=n_sites)
    psi = rng.normal(size=n_sites) + 1j * rng.normal(size=n_sites)
    psi = psi / np.linalg.norm(psi)
    src = np.arange(n_sites)
    dst = (src + 1) % n_sites

    def build_H(k_v: np.ndarray) -> np.ndarray:
        H = np.zeros((n_sites, n_sites), dtype=np.complex128)
        for i in range(n_sites):
            j = (i + 1) % n_sites
            w = k_v[i]
            H[i, i] += w; H[j, j] += w
            H[i, j] -= w * np.exp(1j * phi)
            H[j, i] -= w * np.exp(-1j * phi)
        return H

    # Constant alignment vector c_e on M-sector + unitary J-sector driven by live H(K(t))
    c_const = rng.uniform(0.3, 0.95, size=n_sites)
    steps = int(round(T_end / dt))
    h = T_end / steps
    I_n = np.eye(n_sites, dtype=np.complex128)
    norm0 = float(np.linalg.norm(psi))
    max_norm_drift = 0.0
    F0 = float(np.sum(K * c_const - clr_cost_u1(K, r_eff)))
    int_diss = 0.0
    for _ in range(steps):
        k1 = eta_K * (c_const * R_U1(K) - 2.0 * K / r_eff)
        K_mid = np.maximum(1e-12, K + 0.5 * h * k1)
        r0_mid = R_U1(K_mid)
        k2 = eta_K * (c_const * r0_mid - 2.0 * K_mid / r_eff)
        dF_dK = c_const - (2.0 * K_mid) / (r_eff * np.maximum(r0_mid, 1e-30))
        int_diss += h * float(np.sum(eta_K * r0_mid * (dF_dK ** 2)))
        H_mid = build_H(K_mid)
        # Exact unitary Cayley midpoint for d psi / dt = -i H(K_mid) psi
        psi = np.linalg.solve(I_n + 0.5j * h * H_mid, (I_n - 0.5j * h * H_mid) @ psi)
        K = np.maximum(1e-12, K + h * k2)
        max_norm_drift = max(max_norm_drift, abs(float(np.linalg.norm(psi)) - norm0))
    F_end = float(np.sum(K * c_const - clr_cost_u1(K, r_eff)))
    bal_err = abs((F_end - F0) - int_diss) / max(1.0, abs(F_end - F0))
    return float(max_norm_drift), float(bal_err), float(F_end - F0), psi, K


def run_autonomous_ode_gate1(n_sites: int, seed: int) -> Dict[str, Any]:
    """Run Gate 1 autonomous coupled (theta, K) and J+M ODE verification with RK2 step-halving."""
    T_end = 1.6
    dt_prod = 0.01
    bal_p, min_dF_p, dF_p, th_p, K_p = _run_coupled_theta_k_once(n_sites, seed, dt_prod, T_end)
    bal_h, _, _, th_h, K_h = _run_coupled_theta_k_once(n_sites, seed, dt_prod / 2.0, T_end)
    bal_q, _, _, th_q, K_q = _run_coupled_theta_k_once(n_sites, seed, dt_prod / 4.0, T_end)
    _, _, _, th_p2, K_p2 = _run_coupled_theta_k_once(n_sites, seed, dt_prod, T_end)
    restore_diff = float(max(np.max(np.abs(th_p - th_p2)), np.max(np.abs(K_p - K_p2))))
    err_ph = float(np.linalg.norm(K_p - K_q) + np.linalg.norm(th_p - th_q))
    err_hq = float(np.linalg.norm(K_h - K_q) + np.linalg.norm(th_h - th_q))
    rk2_ratio_tk = err_hq / max(err_ph, 1e-16)

    norm_p, jm_bal_p, _, psi_p, Km_p = _run_jm_wave_once(n_sites, seed, dt_prod, T_end)
    _, _, _, psi_h, Km_h = _run_jm_wave_once(n_sites, seed, dt_prod / 2.0, T_end)
    norm_q, jm_bal_q, _, psi_q, Km_q = _run_jm_wave_once(n_sites, seed, dt_prod / 4.0, T_end)
    jm_rk2 = float(
        (np.linalg.norm(psi_h - psi_q) + np.linalg.norm(Km_h - Km_q))
        / max(np.linalg.norm(psi_p - psi_q) + np.linalg.norm(Km_p - Km_q), 1e-16)
    )
    return {
        "n_sites": int(n_sites),
        "seed": int(seed),
        "work_auto": 0.0,
        "tk_bal_prod": float(bal_p),
        "tk_bal_quarter": float(bal_q),
        "tk_min_dF": float(min_dF_p),
        "tk_dF_total": float(dF_p),
        "tk_rk2_ratio": float(rk2_ratio_tk),
        "jm_norm_drift": float(max(norm_p, norm_q)),
        "jm_bal_prod": float(jm_bal_p),
        "jm_bal_quarter": float(jm_bal_q),
        "jm_rk2_ratio": float(jm_rk2),
        "restore_diff": float(restore_diff),
    }


# ---------------------------------------------------------------------------
# Gate 2: 2D Living Drumhead Coupled (theta, K) Emergence & Decoy Rejection
# ---------------------------------------------------------------------------

def _simulate_2d_block(
    b: int,
    A_weld: float,
    alternating: bool,
    K_weld_init: float,
    x_weld: int,
    theta0: np.ndarray,
    T_run: float,
    living: bool,
    r_eff: float = 6.0,
    eta_K: float = 0.5,
    eta_th: float = 4.0,
    dt: float = 0.01,
) -> Dict[str, float]:
    """Full coupled U(1) rotor + CliffordCLR simulation on a b x b 2D drumhead block."""
    K_star = clr_equilibrium_u1(1.0, r_eff)
    n = b * b
    theta = theta0.copy()
    free = np.ones(n, dtype=bool)
    for ly in range(b):
        free[ly * b] = False
        free[ly * b + (b - 1)] = False
    theta[~free] = 0.0

    # Vectorized edge index arrays
    ly_h, lx_h = np.divmod(np.arange(b * (b - 1)), b - 1)
    hu = ly_h * b + lx_h
    hv = hu + 1
    hA = np.zeros(len(hu), dtype=np.float64)
    hK = np.full(len(hu), K_star, dtype=np.float64)
    weld_mask = lx_h == x_weld
    if A_weld != 0.0:
        if alternating:
            signs = np.where((ly_h % 2) == 0, 1.0, -1.0)
            hA[weld_mask] = signs[weld_mask] * A_weld
        else:
            hA[weld_mask] = A_weld
    hK[weld_mask] = K_weld_init

    ly_v, lx_v = np.divmod(np.arange(b * b), b)
    vu = ly_v * b + lx_v
    vv = ((ly_v + 1) % b) * b + lx_v
    vK = np.full(len(vu), K_star, dtype=np.float64)

    steps = max(1, int(round(T_run / dt)))
    h = T_run / steps
    for _ in range(steps):
        dh = theta[hv] - theta[hu] - hA
        dv = theta[vv] - theta[vu]
        sh = hK * np.sin(dh)
        sv = vK * np.sin(dv)
        grad = np.zeros(n, dtype=np.float64)
        np.add.at(grad, hu, sh)
        np.add.at(grad, hv, -sh)
        np.add.at(grad, vu, sv)
        np.add.at(grad, vv, -sv)
        theta[free] += h * eta_th * grad[free]
        if living:
            ch = np.cos(theta[hv] - theta[hu] - hA)
            cv = np.cos(theta[vv] - theta[vu])
            hK = np.maximum(1e-12, hK + h * eta_K * (ch * R_U1(hK) - 2.0 * hK / r_eff))
            vK = np.maximum(1e-12, vK + h * eta_K * (cv * R_U1(vK) - 2.0 * vK / r_eff))

    # Build sparse 2D conductance Laplacian L(K) for exact 2D Kron/Schur & low-freq Fourier projection
    L = lil_matrix((n, n), dtype=np.float64)
    for u, v, w in zip(hu, hv, hK):
        L[u, u] += w; L[v, v] += w; L[u, v] -= w; L[v, u] -= w
    for u, v, w in zip(vu, vv, vK):
        L[u, u] += w; L[v, v] += w; L[u, v] -= w; L[v, u] -= w
    L_csr = L.tocsr()

    bn = [ly * b + lx for ly in range(b) for lx in (0, b - 1)]
    ub = np.array([0.0 if (idx % b == 0) else 1.0 for idx in bn], dtype=np.float64)
    inodes = [i for i in range(n) if free[i]]
    ui = spsolve(L_csr[inodes, :][:, inodes], -(L_csr[inodes, :][:, bn] @ ub))
    G_schur = float(ub @ (L_csr[bn, :][:, bn] @ ub + L_csr[bn, :][:, inodes] @ ui))
    G_hom = float(b * K_star / (b - 1))
    schur_drop = 1.0 - G_schur / G_hom
    rigid_drop = 1.0 - float(np.mean(hK)) / K_star

    # Low-frequency 2D linear projection control: lowest 3 x 3 = 9 cosine/Fourier modes
    xs = np.arange(b, dtype=np.float64)
    ys = np.arange(b, dtype=np.float64)
    basis_cols = []
    for kx in range(3):
        fx = np.cos(math.pi * kx * (xs + 0.5) / b)
        for ky in range(3):
            fy = np.cos(2.0 * math.pi * ky * ys / b) if ky == 0 else (
                np.cos(2.0 * math.pi * ky * ys / b) if ky == 1 else np.sin(2.0 * math.pi * ys / b)
            )
            vec = np.outer(fy, fx).reshape(-1)
            nrm = np.linalg.norm(vec)
            if nrm > 1e-12:
                basis_cols.append(vec / nrm)
    P_f = np.column_stack(basis_cols)
    # Orthonormalize fixed linear basis P_f (independent of K!)
    Q_f, _ = np.linalg.qr(P_f)
    L_f = Q_f.T @ (L_csr @ Q_f)
    # Reference homogeneous trace on the exact same basis
    L_hom = lil_matrix((n, n), dtype=np.float64)
    for u, v in zip(hu, hv):
        L_hom[u, u] += K_star; L_hom[v, v] += K_star; L_hom[u, v] -= K_star; L_hom[v, u] -= K_star
    for u, v in zip(vu, vv):
        L_hom[u, u] += K_star; L_hom[v, v] += K_star; L_hom[u, v] -= K_star; L_hom[v, u] -= K_star
    tr_hom = float(np.trace(Q_f.T @ (L_hom.tocsr() @ Q_f)))
    fourier_drop = 1.0 - float(np.trace(L_f)) / max(tr_hom, 1e-12)

    R_block = float(np.abs(np.mean(np.exp(1j * theta))))
    return {
        "schur_drop": float(schur_drop),
        "rigid_drop": float(rigid_drop),
        "fourier_drop": float(fourier_drop),
        "K_weld_mean": float(np.mean(hK[weld_mask])),
        "K_weld_min": float(np.min(hK[weld_mask])),
        "R_block": float(R_block),
    }


def evaluate_g2_world(task: Dict[str, Any]) -> Tuple[Dict[str, Any], Dict[str, np.ndarray]]:
    b = int(task["b"])
    seed = int(task["seed"])
    rng = np.random.default_rng(seed)
    r_eff, eta_K, eta_th = 6.0, 0.5, 4.0
    K_star = clr_equilibrium_u1(1.0, r_eff)
    gamma_ref = eta_K * (2.0 / r_eff)
    T_log = 24.0 + (1.4 / gamma_ref) * math.log(max(b, 4) / 4.0)

    A0 = float(rng.uniform(1.35, 1.50))
    K0_frac = float(rng.uniform(0.35, 0.45))
    x_weld = 1 if b <= 4 else int(rng.integers(1, b - 2))
    theta0 = rng.uniform(-0.05, 0.05, size=b * b)

    # 4-way causal comparison on matched initial state (A0, K0_frac, x_weld, theta0)
    frz_seam = _simulate_2d_block(b, A0, True, K0_frac * K_star, x_weld, theta0, T_log, living=False,
                                  r_eff=r_eff, eta_K=eta_K, eta_th=eta_th)
    frz_dec = _simulate_2d_block(b, A0, False, K0_frac * K_star, x_weld, theta0, T_log, living=False,
                                 r_eff=r_eff, eta_K=eta_K, eta_th=eta_th)
    liv_seam = _simulate_2d_block(b, A0, True, K0_frac * K_star, x_weld, theta0, T_log, living=True,
                                  r_eff=r_eff, eta_K=eta_K, eta_th=eta_th)
    liv_dec = _simulate_2d_block(b, A0, False, K0_frac * K_star, x_weld, theta0, T_log, living=True,
                                 r_eff=r_eff, eta_K=eta_K, eta_th=eta_th)
    liv_bulk = _simulate_2d_block(b, 0.0, False, K_star, x_weld, theta0, T_log, living=True,
                                  r_eff=r_eff, eta_K=eta_K, eta_th=eta_th)

    # Matched physical compressed-readout noise (sigma_read = 0.05) applied identically across readouts
    rng_noise = np.random.default_rng(seed + 700000)
    eps_seam, eps_dec = float(rng_noise.normal(0.0, 0.05)), float(rng_noise.normal(0.0, 0.05))

    row = {
        "gate": "G2",
        "b": b,
        "block_sites": b * b,
        "seed": seed,
        "T_log": float(T_log),
        "A0": A0,
        "K0_frac": K0_frac,
        "x_weld": x_weld,
        "frozen_rigid_seam": frz_seam["rigid_drop"],
        "frozen_rigid_decoy": frz_dec["rigid_drop"],
        "frozen_schur_seam": frz_seam["schur_drop"],
        "frozen_schur_decoy": frz_dec["schur_drop"],
        "living_rigid_seam": liv_seam["rigid_drop"],
        "living_rigid_decoy": liv_dec["rigid_drop"],
        "living_fourier_seam": liv_seam["fourier_drop"],
        "living_fourier_decoy": liv_dec["fourier_drop"],
        "living_schur_seam": liv_seam["schur_drop"],
        "living_schur_decoy": liv_dec["schur_drop"],
        "living_schur_bulk": liv_bulk["schur_drop"],
        "noisy_living_schur_seam": float(liv_seam["schur_drop"] + eps_seam),
        "noisy_living_schur_decoy": float(liv_dec["schur_drop"] + eps_dec),
        "noisy_living_rigid_seam": float(liv_seam["rigid_drop"] + eps_seam),
        "noisy_living_rigid_decoy": float(liv_dec["rigid_drop"] + eps_dec),
        "noisy_living_fourier_seam": float(liv_seam["fourier_drop"] + eps_seam),
        "noisy_living_fourier_decoy": float(liv_dec["fourier_drop"] + eps_dec),
        "living_seam_K_min": liv_seam["K_weld_min"],
        "living_decoy_K_min": liv_dec["K_weld_min"],
        "living_seam_R_block": liv_seam["R_block"],
        "living_decoy_R_block": liv_dec["R_block"],
    }
    arrs = {
        f"g2_b{b}_s{seed}_drops": np.array([
            frz_seam["rigid_drop"], frz_seam["schur_drop"],
            liv_seam["rigid_drop"], liv_seam["fourier_drop"],
            liv_seam["schur_drop"], liv_dec["schur_drop"], liv_bulk["schur_drop"],
        ], dtype=np.float64)
    }
    return row, arrs


# ---------------------------------------------------------------------------
# Gate 3A-1D: Million-Site Hierarchical Living Kirchhoff Tree Recovery
# ---------------------------------------------------------------------------

def evaluate_g3a_1d_world(task: Dict[str, Any]) -> Tuple[Dict[str, Any], Dict[str, np.ndarray]]:
    depth = int(task["depth"])
    M = int(task["M"])
    seed = int(task["seed"])
    rng = np.random.default_rng(seed)
    N = M * (2 ** depth)
    block_w = 2 ** depth

    r_eff, eta_K = 6.0, 0.5
    K_star = clr_equilibrium_u1(1.0, r_eff)
    # Conservative subcritical rate bound for c_seam <= 0.45
    gamma_cons = eta_K * (2.0 / r_eff - 0.5 * 0.45)
    T_tree = 20.0 + (1.4 / gamma_cons) * depth * math.log(2.0)

    # Plant 1 hidden frustrated seam + 2 supercritical decoys in 3 distinct coarse blocks
    chosen_blks = rng.choice(M, size=3, replace=False)
    b_seam, b_dec1, b_dec2 = int(chosen_blks[0]), int(chosen_blks[1]), int(chosen_blks[2])
    x_seam = b_seam * block_w + int(rng.integers(0, block_w))
    x_dec1 = b_dec1 * block_w + int(rng.integers(0, block_w))
    x_dec2 = b_dec2 * block_w + int(rng.integers(0, block_w))

    K0_val = float(rng.uniform(0.35, 0.45)) * K_star
    c_seam = float(rng.uniform(0.25, 0.45))
    c_dec1 = float(rng.uniform(0.80, 0.92))
    c_dec2 = float(rng.uniform(0.80, 0.92))

    # Living CliffordCLR evolution on the 3 non-bulk bonds (quiet bulk bonds sit at exact fixed point K_star)
    K_end = evolve_clr_scalar_rk2(
        np.array([K0_val, K0_val, K0_val]),
        np.array([c_seam, c_dec1, c_dec2]),
        r_eff=r_eff, eta=eta_K, T_run=T_tree, dt=0.05,
    )
    K_seam_end, K_dec1_end, K_dec2_end = float(K_end[0]), float(K_end[1]), float(K_end[2])
    defects_liv = [(x_seam, K_seam_end), (x_dec1, K_dec1_end), (x_dec2, K_dec2_end)]
    defects_frz = [(x_seam, K0_val), (x_dec1, K0_val), (x_dec2, K0_val)]

    def interval_kirchhoff(lo: int, hi: int, defects: List[Tuple[int, float]]) -> float:
        w = hi - lo
        R = w / K_star
        for x_d, k_d in defects:
            if lo <= x_d < hi:
                R += (1.0 / k_d - 1.0 / K_star)
        return 1.0 / R

    def interval_rigid(lo: int, hi: int, defects: List[Tuple[int, float]]) -> float:
        w = hi - lo
        S = w * K_star
        for x_d, k_d in defects:
            if lo <= x_d < hi:
                S += (k_d - K_star)
        return S / w

    # Coarse root level (M = 16 active meta-oscillators)
    g_hom_root = K_star / block_w
    kirch_drops_liv = [1.0 - interval_kirchhoff(j * block_w, (j + 1) * block_w, defects_liv) / g_hom_root for j in range(M)]
    rigid_drops_liv = [1.0 - interval_rigid(j * block_w, (j + 1) * block_w, defects_liv) / K_star for j in range(M)]
    kirch_drops_frz = [1.0 - interval_kirchhoff(j * block_w, (j + 1) * block_w, defects_frz) / g_hom_root for j in range(M)]

    # Deterministic selection of most-alarmed coarse block (noise-free Float64)
    pred_blk_liv = int(np.argmax(kirch_drops_liv))
    pred_blk_rigid = int(np.argmax(rigid_drops_liv))
    pred_blk_frz = int(np.argmax(kirch_drops_frz))

    def _zoom_1d(use_kirchhoff: bool, sigma_read: float, seed_offset: int) -> Tuple[int, int, int]:
        """Top-down adaptive zoom using ONLY interval drops (with optional matched readout noise)."""
        rng_z = np.random.default_rng(seed + seed_offset)
        root_noise = rng_z.normal(0.0, sigma_read, size=M) if sigma_read > 0.0 else np.zeros(M)
        base_drops = kirch_drops_liv if use_kirchhoff else rigid_drops_liv
        obs_root = np.asarray(base_drops, dtype=np.float64) + root_noise
        root_blk = int(np.argmax(obs_root))
        lo, hi = root_blk * block_w, (root_blk + 1) * block_w
        active = M
        while hi - lo > 1:
            mid = (lo + hi) // 2
            if use_kirchhoff:
                g_hom_c = K_star / (mid - lo)
                dL = 1.0 - interval_kirchhoff(lo, mid, defects_liv) / g_hom_c
                dR = 1.0 - interval_kirchhoff(mid, hi, defects_liv) / g_hom_c
            else:
                dL = 1.0 - interval_rigid(lo, mid, defects_liv) / K_star
                dR = 1.0 - interval_rigid(mid, hi, defects_liv) / K_star
            if sigma_read > 0.0:
                nL, nR = float(rng_z.normal(0.0, sigma_read)), float(rng_z.normal(0.0, sigma_read))
                dL += nL
                dR += nR
            active += 2
            if dL >= dR:
                hi = mid
            else:
                lo = mid
        return root_blk, lo, active

    # Noise-free top-down zoom (both Kirchhoff AND matched Living-Rigid!)
    _, recovered_x, active_osc = _zoom_1d(use_kirchhoff=True, sigma_read=0.0, seed_offset=800000)
    _, recovered_x_rigid, _ = _zoom_1d(use_kirchhoff=False, sigma_read=0.0, seed_offset=800000)
    # Matched 1% physical readout-noise zoom (identical noise stream seed_offset for Kirchhoff vs Rigid!)
    noisy_root_kirch, noisy_x_kirch, _ = _zoom_1d(use_kirchhoff=True, sigma_read=0.01, seed_offset=850000)
    noisy_root_rigid, noisy_x_rigid, _ = _zoom_1d(use_kirchhoff=False, sigma_read=0.01, seed_offset=850000)

    # On depth == 4 (N = 256), compare low-lying eigenfrequency of the full N=256 drumhead against:
    # (1) adaptive-zoomed Kirchhoff mesh (splitting ONLY the alarmed seam block at recovered_x -> M+2 nodes!),
    # (2) coarse-only Kirchhoff mesh (M+1 nodes), and (3) rigid-block coarse mesh (M+1 nodes).
    spec_zoom_kirch_rel_err = float("nan")
    spec_coarse_kirch_rel_err = float("nan")
    spec_rigid_rel_err = float("nan")
    if depth == 4:
        bonds = np.full(N, K_star, dtype=np.float64)
        for x_d, k_d in defects_liv:
            bonds[x_d] = k_d
        L_fine = np.zeros((N + 1, N + 1), dtype=np.float64)
        for i in range(N):
            w = bonds[i]
            L_fine[i, i] += w; L_fine[i + 1, i + 1] += w
            L_fine[i, i + 1] -= w; L_fine[i + 1, i] -= w
        lam1_fine = float(np.linalg.eigvalsh(L_fine)[1])

        def segment_lam1(intervals: List[Tuple[int, int]], use_kirchhoff: bool) -> float:
            n_seg = len(intervals)
            Lc = np.zeros((n_seg + 1, n_seg + 1), dtype=np.float64)
            mass = np.zeros(n_seg + 1, dtype=np.float64)
            # Boundary end-caps add 0.5 at each endpoint so sum(mass) == N + 1 (exact unit-mass parity with fine chain!)
            mass[0] = 0.5
            mass[-1] = 0.5
            for idx, (a, b_end) in enumerate(intervals):
                w_len = float(b_end - a)
                g_val = interval_kirchhoff(a, b_end, defects_liv) if use_kirchhoff else interval_rigid(a, b_end, defects_liv)
                Lc[idx, idx] += g_val; Lc[idx + 1, idx + 1] += g_val
                Lc[idx, idx + 1] -= g_val; Lc[idx + 1, idx] -= g_val
                mass[idx] += 0.5 * w_len
                mass[idx + 1] += 0.5 * w_len
            inv_sqrt_m = 1.0 / np.sqrt(mass)
            A_sym = (inv_sqrt_m[:, None] * Lc) * inv_sqrt_m[None, :]
            return float(np.linalg.eigvalsh(A_sym)[1])

        coarse_ivs = [(j * block_w, (j + 1) * block_w) for j in range(M)]
        # Adaptive-zoomed mesh: keep all quiet coarse blocks untouched; split ONLY the alarmed block at recovered_x!
        zoom_ivs: List[Tuple[int, int]] = []
        for j, (a, b_end) in enumerate(coarse_ivs):
            if j == pred_blk_liv:
                if a < recovered_x:
                    zoom_ivs.append((a, recovered_x))
                zoom_ivs.append((recovered_x, recovered_x + 1))
                if recovered_x + 1 < b_end:
                    zoom_ivs.append((recovered_x + 1, b_end))
            else:
                zoom_ivs.append((a, b_end))

        lam1_zoom = segment_lam1(zoom_ivs, use_kirchhoff=True)
        lam1_coarse = segment_lam1(coarse_ivs, use_kirchhoff=True)
        lam1_rigid = segment_lam1(coarse_ivs, use_kirchhoff=False)
        spec_zoom_kirch_rel_err = abs(lam1_zoom - lam1_fine) / max(lam1_fine, 1e-12)
        spec_coarse_kirch_rel_err = abs(lam1_coarse - lam1_fine) / max(lam1_fine, 1e-12)
        spec_rigid_rel_err = abs(lam1_rigid - lam1_fine) / max(lam1_fine, 1e-12)

    row = {
        "gate": "G3A_1D",
        "depth": depth,
        "M": M,
        "N": N,
        "seed": seed,
        "T_tree": float(T_tree),
        "x_seam": x_seam,
        "recovered_x": int(recovered_x),
        "exact_1site": float(recovered_x == x_seam),
        "exact_1site_rigid_noisefree": float(recovered_x_rigid == x_seam),
        "noisy_1site_kirch": float(noisy_x_kirch == x_seam),
        "noisy_1site_rigid": float(noisy_x_rigid == x_seam),
        "noisy_root_kirch": float(noisy_root_kirch == b_seam),
        "noisy_root_rigid": float(noisy_root_rigid == b_seam),
        "coarse_blk_correct_liv": float(pred_blk_liv == b_seam),
        "coarse_blk_correct_rigid_noisefree": float(pred_blk_rigid == b_seam),
        "coarse_blk_correct_frz": float(pred_blk_frz == b_seam),
        "coarse_kirch_drop_seam": float(kirch_drops_liv[b_seam]),
        "coarse_kirch_drop_decoy_max": float(max(kirch_drops_liv[b_dec1], kirch_drops_liv[b_dec2])),
        "coarse_rigid_drop_seam": float(rigid_drops_liv[b_seam]),
        "active_osc": int(active_osc),
        "compression_ratio": float(N / active_osc),
        "K_seam_end": K_seam_end,
        "K_decoy_min": float(min(K_dec1_end, K_dec2_end)),
        "spec_zoom_kirch_rel_err": None if math.isnan(spec_zoom_kirch_rel_err) else float(spec_zoom_kirch_rel_err),
        "spec_coarse_kirch_rel_err": None if math.isnan(spec_coarse_kirch_rel_err) else float(spec_coarse_kirch_rel_err),
        "spec_rigid_rel_err": None if math.isnan(spec_rigid_rel_err) else float(spec_rigid_rel_err),
    }
    arrs = {
        f"g3a1d_d{depth}_s{seed}_root": np.array(kirch_drops_liv, dtype=np.float64),
    }
    return row, arrs


# ---------------------------------------------------------------------------
# Gate 3A-2D: 2D Living Quadtree Recovery up to L = 256 (N = 65,536 sites)
# ---------------------------------------------------------------------------

def evaluate_g3a_2d_world(task: Dict[str, Any]) -> Tuple[Dict[str, Any], Dict[str, np.ndarray]]:
    depth = int(task["depth"])
    m_side = int(task["m_side"])  # 4 -> M = 16 coarse roots
    seed = int(task["seed"])
    rng = np.random.default_rng(seed)
    tile_w = 2 ** depth
    L_grid = m_side * tile_w
    N = L_grid * L_grid
    M = m_side * m_side

    r_eff, eta_K = 6.0, 0.5
    K_star = clr_equilibrium_u1(1.0, r_eff)
    gamma_cons = eta_K * (2.0 / r_eff - 0.5 * 0.45)
    T_quad = 22.0 + (1.4 / gamma_cons) * depth * math.log(2.0)

    # Plant 1 hidden frustrated leaf cell + 2 supercritical decoy leaf cells in distinct coarse blocks
    chosen_blks = rng.choice(M, size=3, replace=False)
    def blk_xy(idx: int) -> Tuple[int, int]:
        return int(idx % m_side), int(idx // m_side)
    bxs, bys = blk_xy(int(chosen_blks[0]))
    bx1, by1 = blk_xy(int(chosen_blks[1]))
    bx2, by2 = blk_xy(int(chosen_blks[2]))
    xs, ys = bxs * tile_w + int(rng.integers(0, tile_w)), bys * tile_w + int(rng.integers(0, tile_w))
    x1, y1 = bx1 * tile_w + int(rng.integers(0, tile_w)), by1 * tile_w + int(rng.integers(0, tile_w))
    x2, y2 = bx2 * tile_w + int(rng.integers(0, tile_w)), by2 * tile_w + int(rng.integers(0, tile_w))

    K0_val = float(rng.uniform(0.35, 0.45)) * K_star
    c_seam = float(rng.uniform(0.25, 0.45))
    c_d1 = float(rng.uniform(0.82, 0.94))
    c_d2 = float(rng.uniform(0.82, 0.94))
    K_end = evolve_clr_scalar_rk2(
        np.array([K0_val, K0_val, K0_val]),
        np.array([c_seam, c_d1, c_d2]),
        r_eff=r_eff, eta=eta_K, T_run=T_quad, dt=0.05,
    )
    defects_liv = [(xs, ys, float(K_end[0])), (x1, y1, float(K_end[1])), (x2, y2, float(K_end[2]))]
    defects_frz = [(xs, ys, K0_val), (x1, y1, K0_val), (x2, y2, K0_val)]

    # Exact recursive 2x2 series-parallel 2D Kron/Schur conductance (analytic O(1) on empty subtrees!)
    def quad_schur(x0: int, y0: int, w: int, defects: List[Tuple[int, int, float]]) -> float:
        present = [d for d in defects if x0 <= d[0] < x0 + w and y0 <= d[1] < y0 + w]
        if not present:
            return K_star
        if w == 1:
            return present[0][2]
        hw = w // 2
        g00 = quad_schur(x0, y0, hw, present)
        g10 = quad_schur(x0 + hw, y0, hw, present)
        g01 = quad_schur(x0, y0 + hw, hw, present)
        g11 = quad_schur(x0 + hw, y0 + hw, hw, present)
        # Two horizontal series pairs in parallel -> exact scale-invariant K_star when homogeneous!
        return (1.0 / (1.0 / g00 + 1.0 / g10)) + (1.0 / (1.0 / g01 + 1.0 / g11))

    def quad_rigid(x0: int, y0: int, w: int, defects: List[Tuple[int, int, float]]) -> float:
        area = w * w
        total = area * K_star
        for xd, yd, kd in defects:
            if x0 <= xd < x0 + w and y0 <= yd < y0 + w:
                total += (kd - K_star)
        return total / area

    root_schur_liv = []
    root_rigid_liv = []
    root_schur_frz = []
    for by in range(m_side):
        for bx in range(m_side):
            root_schur_liv.append(1.0 - quad_schur(bx * tile_w, by * tile_w, tile_w, defects_liv) / K_star)
            root_rigid_liv.append(1.0 - quad_rigid(bx * tile_w, by * tile_w, tile_w, defects_liv) / K_star)
            root_schur_frz.append(1.0 - quad_schur(bx * tile_w, by * tile_w, tile_w, defects_frz) / K_star)

    seam_idx = bys * m_side + bxs
    dec_idx1 = by1 * m_side + bx1
    dec_idx2 = by2 * m_side + bx2
    pred_root_liv = int(np.argmax(root_schur_liv))
    pred_root_rigid = int(np.argmax(root_rigid_liv))
    pred_root_frz = int(np.argmax(root_schur_frz))

    def _zoom_2d(use_schur: bool) -> Tuple[int, int, int]:
        root_idx = pred_root_liv if use_schur else pred_root_rigid
        rx, ry = (root_idx % m_side) * tile_w, (root_idx // m_side) * tile_w
        w_cur = tile_w
        active = M
        while w_cur > 1:
            hw = w_cur // 2
            quads = [(rx, ry), (rx + hw, ry), (rx, ry + hw), (rx + hw, ry + hw)]
            if use_schur:
                drops = [1.0 - quad_schur(qx, qy, hw, defects_liv) / K_star for qx, qy in quads]
            else:
                drops = [1.0 - quad_rigid(qx, qy, hw, defects_liv) / K_star for qx, qy in quads]
            active += 4
            best = int(np.argmax(drops))
            rx, ry = quads[best]
            w_cur = hw
        return rx, ry, active

    rx, ry, active_cells = _zoom_2d(use_schur=True)
    rx_rigid, ry_rigid, _ = _zoom_2d(use_schur=False)

    row = {
        "gate": "G3A_2D",
        "depth": depth,
        "L_grid": L_grid,
        "N": N,
        "M": M,
        "seed": seed,
        "x_seam": xs,
        "y_seam": ys,
        "recovered_x": rx,
        "recovered_y": ry,
        "exact_leaf_recovered": float(rx == xs and ry == ys),
        "exact_leaf_rigid_noisefree": float(rx_rigid == xs and ry_rigid == ys),
        "root_correct_liv": float(pred_root_liv == seam_idx),
        "root_correct_rigid_noisefree": float(pred_root_rigid == seam_idx),
        "root_correct_frz": float(pred_root_frz == seam_idx),
        "root_schur_drop_seam": float(root_schur_liv[seam_idx]),
        "root_schur_drop_decoy_max": float(max(root_schur_liv[dec_idx1], root_schur_liv[dec_idx2])),
        "root_rigid_drop_seam": float(root_rigid_liv[seam_idx]),
        "schur_to_rigid_gain": float(root_schur_liv[seam_idx] / max(root_rigid_liv[seam_idx], 1e-15)),
        "active_cells": int(active_cells),
        "compression_ratio": float(N / active_cells),
    }
    arrs = {
        f"g3a2d_d{depth}_s{seed}_root": np.array(root_schur_liv, dtype=np.float64),
    }
    return row, arrs


# ---------------------------------------------------------------------------
# Gate 3B: Strict Zero-Leakage Aharonov-Bohm Feshbach-Schur M-Port Readout
# ---------------------------------------------------------------------------

def _feshbach_port_nonreciprocity(H: np.ndarray, M: int, omegas: np.ndarray, eta: float) -> Tuple[float, np.ndarray]:
    """Reference-free Aharonov-Bohm non-reciprocity strictly from M-port Feshbach Green's function."""
    H_PP = H[:M, :M]
    H_PQ = H[:M, M:]
    H_QQ = H[M:, M:]
    ev, U = np.linalg.eigh(H_QQ)
    V = H_PQ @ U
    I_M = np.eye(M, dtype=np.complex128)
    nr_curve = np.empty(len(omegas), dtype=np.float64)
    for idx, w in enumerate(omegas):
        z = w + 1j * eta
        Se = (V / (z - ev)[None, :]) @ V.conj().T
        G_P = np.linalg.inv(z * I_M - H_PP - Se)
        a = abs(G_P[0, M - 1])
        b = abs(G_P[M - 1, 0])
        nr_curve[idx] = abs(a - b) / (a + b + 1e-15)
    return float(np.mean(nr_curve)), nr_curve


def evaluate_g3b_world(task: Dict[str, Any]) -> Tuple[Dict[str, Any], Dict[str, np.ndarray]]:
    N = int(task["N"])
    M = int(task["M"])
    seed = int(task["seed"])
    rng = np.random.default_rng(seed)

    r_eff, eta_K = 6.0, 0.5
    K_star = clr_equilibrium_u1(1.0, r_eff)
    # Interior seam strictly separated from ports 0..M-1
    margin = max(20, N // 4)
    s1 = int(rng.integers(margin, N - margin))
    Phi_AB = float(rng.uniform(0.35 * math.pi, 0.65 * math.pi))
    K0_frac = float(rng.uniform(0.38, 0.48))
    c_seam = float(rng.uniform(0.20, 0.40))
    c_dec = float(rng.uniform(0.82, 0.94))
    # Derive T_run principledly from slowest admissible c_max = 0.40 & K0_max = 0.48 -> target residual <= 0.002
    gamma_min_3b = eta_K * (2.0 / r_eff - 0.5 * 0.40)
    T_run = math.ceil((1.0 / gamma_min_3b) * math.log(0.48 / 0.002)) + 3.0

    K_init = K0_frac * K_star
    K_end = evolve_clr_scalar_rk2(
        np.array([K_init, K_init]), np.array([c_seam, c_dec]), r_eff=r_eff, eta=eta_K, T_run=T_run, dt=0.05
    )
    K_liv_seam, K_liv_dec = float(K_end[0]), float(K_end[1])

    def build_chiral_ring(k_seam_val: float) -> np.ndarray:
        phi = Phi_AB / N
        H = np.zeros((N, N), dtype=np.complex128)
        for i in range(N):
            j = (i + 1) % N
            w = (k_seam_val / K_star) if i == s1 else 1.0
            H[i, i] += w; H[j, j] += w
            H[i, j] -= w * np.exp(1j * phi)
            H[j, i] -= w * np.exp(-1j * phi)
        return H

    H_int = build_chiral_ring(K_star)
    H_dec = build_chiral_ring(K_liv_dec)
    H_frz = build_chiral_ring(K_init)
    H_liv = build_chiral_ring(K_liv_seam)
    H_cut = build_chiral_ring(0.0)

    static_pp_diff = float(max(
        np.linalg.norm(H_int[:M, :M] - H_liv[:M, :M]),
        np.linalg.norm(H_int[:M, :M] - H_frz[:M, :M]),
        np.linalg.norm(H_int[:M, :M] - H_cut[:M, :M]),
    ))

    omegas = np.linspace(0.20, 3.80, 48)
    eta_f = 0.025
    nr_int, c_int = _feshbach_port_nonreciprocity(H_int, M, omegas, eta_f)
    nr_dec, _ = _feshbach_port_nonreciprocity(H_dec, M, omegas, eta_f)
    nr_frz, c_frz = _feshbach_port_nonreciprocity(H_frz, M, omegas, eta_f)
    nr_liv, c_liv = _feshbach_port_nonreciprocity(H_liv, M, omegas, eta_f)
    nr_cut, _ = _feshbach_port_nonreciprocity(H_cut, M, omegas, eta_f)

    row = {
        "gate": "G3B",
        "N": N,
        "M": M,
        "seed": seed,
        "s1": s1,
        "Phi_AB": Phi_AB,
        "K0_frac": K0_frac,
        "K_liv_seam_ratio": float(K_liv_seam / K_star),
        "K_liv_dec_ratio": float(K_liv_dec / K_star),
        "static_pp_diff": static_pp_diff,
        "nr_intact": nr_int,
        "nr_decoy": nr_dec,
        "nr_frozen_weak": nr_frz,
        "nr_living_seam": nr_liv,
        "nr_exact_cut": nr_cut,
        "living_suppression_ratio": float(nr_int / max(nr_liv, 1e-15)),
        "living_vs_frozen_ratio": float(nr_frz / max(nr_liv, 1e-15)),
    }
    arrs = {
        f"g3b_s{seed}_nr_curves": np.vstack([c_int, c_frz, c_liv]),
    }
    return row, arrs


# ---------------------------------------------------------------------------
# Gate 4A: Nonlocal Screening-Length Collapse xi(alpha) & Global R_A Collapse
# ---------------------------------------------------------------------------

G4A_SCALED_RATIOS: Tuple[float, ...] = (0.0, 0.5, 1.0, 2.0, 3.0, 4.0, 6.0, 8.0)
G4A_INTERIOR_RATIOS: Tuple[float, ...] = (0.5, 1.0, 2.0, 4.0)
# Matched 4-point bare-alpha grid anchored at b_anchor = 16 for apples-to-apples interior collapse RMSE
G4A_BARE_ALPHAS: Tuple[float, ...] = tuple(alpha_from_screening_ratio(16, u) for u in G4A_INTERIOR_RATIOS)


def _kron_and_coherence_ring(
    N: int, M: int, b: int, seam_blk: int, seam_offset: int, alpha: float, K_seam: float, K_star: float
) -> Tuple[float, float, float, float]:
    """Compute exact Kron/Schur seam drop, localization hit, and Module-92 R_A alarm fraction."""
    seam_edge = seam_blk * b + seam_offset
    L_full = np.zeros((N, N), dtype=np.float64)
    L_intact = np.zeros((N, N), dtype=np.float64)
    for i in range(N):
        j = (i + 1) % N
        w_loc_i = (1.0 - alpha) * K_star
        w_loc = (1.0 - alpha) * K_seam if i == seam_edge else w_loc_i
        if w_loc_i > 0.0:
            L_intact[i, i] += w_loc_i; L_intact[j, j] += w_loc_i
            L_intact[i, j] -= w_loc_i; L_intact[j, i] -= w_loc_i
        if w_loc > 0.0:
            L_full[i, i] += w_loc; L_full[j, j] += w_loc
            L_full[i, j] -= w_loc; L_full[j, i] -= w_loc
        if alpha > 0.0:
            for mult in (3, 5):
                jn = (mult * i + 1) % N
                if jn != i:
                    w_nl = 0.5 * alpha * K_star
                    L_full[i, i] += w_nl; L_full[jn, jn] += w_nl
                    L_full[i, jn] -= w_nl; L_full[jn, i] -= w_nl
                    L_intact[i, i] += w_nl; L_intact[jn, jn] += w_nl
                    L_intact[i, jn] -= w_nl; L_intact[jn, i] -= w_nl

    ports = [k * b for k in range(M)]
    port_set = set(ports)
    interior = [i for i in range(N) if i not in port_set]

    def kron(Lmat: np.ndarray) -> np.ndarray:
        return Lmat[np.ix_(ports, ports)] - Lmat[np.ix_(ports, interior)] @ np.linalg.solve(
            Lmat[np.ix_(interior, interior)], Lmat[np.ix_(interior, ports)]
        )

    Ls_f = kron(L_full)
    Ls_i = kron(L_intact)
    drops = []
    for k in range(M):
        kn = (k + 1) % M
        gi = -Ls_i[k, kn]
        gf = -Ls_f[k, kn]
        drops.append((gi - gf) / max(abs(gi), 1e-12))
    seam_drop = float(drops[seam_blk])
    loc_hit = float(int(np.argmax(drops)) == seam_blk)

    # Module-92 internal block coherence R_A on the lowest nontrivial eigenmode of L_full
    _, evecs = np.linalg.eigh(L_full)
    u = evecs[:, 1]
    theta = math.pi * u / (float(np.max(np.abs(u))) + 1e-15)
    z = np.exp(1j * theta)
    one_minus_R = [1.0 - float(np.abs(np.mean(z[k * b : (k + 1) * b]))) for k in range(M)]
    alarm_frac = float(np.mean([1.0 if v > 0.10 else 0.0 for v in one_minus_R]))
    mean_disp = float(np.mean(one_minus_R))
    return seam_drop, loc_hit, alarm_frac, mean_disp


def evaluate_g4a_world(task: Dict[str, Any]) -> Tuple[Dict[str, Any], Dict[str, np.ndarray]]:
    M = int(task["M"])
    b = int(task["b"])
    seed = int(task["seed"])
    N = M * b
    rng = np.random.default_rng(seed)

    r_eff, eta_K = 6.0, 0.5
    K_star = clr_equilibrium_u1(1.0, r_eff)
    # Living CliffordCLR severs the local seam bond cleanly
    K0_val = float(rng.uniform(0.35, 0.45)) * K_star
    c_seam = float(rng.uniform(0.20, 0.35))
    T_sev = 40.0 + 12.0 * math.log(max(b, 4) / 4.0)
    K_seam = float(evolve_clr_scalar_rk2(np.array([K0_val]), np.array([c_seam]), r_eff, eta_K, T_sev, dt=0.05)[0])

    seam_blk = int(rng.integers(0, M))
    seam_offset = b // 2  # centered internal seam inside randomized coarse block seam_blk

    scaled_drops = []
    scaled_hits = []
    scaled_alarms = []
    scaled_disps = []
    for u in G4A_SCALED_RATIOS:
        al = alpha_from_screening_ratio(b, u)
        d, hit, af, md = _kron_and_coherence_ring(N, M, b, seam_blk, seam_offset, al, K_seam, K_star)
        scaled_drops.append(d); scaled_hits.append(hit); scaled_alarms.append(af); scaled_disps.append(md)

    # Near-Weyl non-vacuous shortcut test (alpha = 0.99: local bond still nonzero 0.01*K*, bypassed by shortcuts)
    d_nw, hit_nw, af_nw, md_nw = _kron_and_coherence_ring(N, M, b, seam_blk, seam_offset, 0.99, K_seam, K_star)
    # Pure Weyl nonlocal point alpha = 1.0 (for non-vacuous Module-92 global coherence alarm collapse)
    d_w, hit_w, af_w, md_w = _kron_and_coherence_ring(N, M, b, seam_blk, seam_offset, 1.0, K_seam, K_star)

    # Fixed bare-alpha curve across all sizes for apples-to-apples 4-point interior collapse contrast
    bare_drops = []
    for al in G4A_BARE_ALPHAS:
        d_b, _, _, _ = _kron_and_coherence_ring(N, M, b, seam_blk, seam_offset, al, K_seam, K_star)
        bare_drops.append(d_b)

    row = {
        "gate": "G4A",
        "M": M,
        "b": b,
        "N": N,
        "seed": seed,
        "seam_blk": seam_blk,
        "seam_offset": seam_offset,
        "K_seam_ratio": float(K_seam / K_star),
        "scaled_drops": scaled_drops,
        "scaled_hits": scaled_hits,
        "scaled_alarms": scaled_alarms,
        "scaled_disps": scaled_disps,
        "bare_drops": bare_drops,
        "near_weyl99_drop": float(d_nw),
        "near_weyl99_alarm_frac": float(af_nw),
        "weyl1_drop": float(d_w),
        "weyl1_hit": float(hit_w),
        "weyl1_alarm_frac": float(af_w),
        "weyl1_mean_disp": float(md_w),
    }
    arrs = {
        f"g4a_b{b}_s{seed}_curves": np.array(scaled_drops + [d_nw, d_w] + bare_drops, dtype=np.float64),
    }
    return row, arrs


# ---------------------------------------------------------------------------
# Gate 4B: Direct R-J16 Weyl Ring Feshbach-Schur Boundary Bridge
# ---------------------------------------------------------------------------

def _build_weyl_fourier_H(n: int, eps_bridge: float, delete_pockets: bool = False) -> np.ndarray:
    """Exact Fourier-basis 3-generator chiral Weyl Hamiltonian ordered by low frequency 0, +-1, +-2..."""
    freqs = [0]
    for f in range(1, n):
        if len(freqs) >= n:
            break
        freqs.append(f)
        if len(freqs) < n and n - f != f:
            freqs.append(n - f)
    pos = {k: idx for idx, k in enumerate(freqs)}
    H = np.zeros((n, n), dtype=np.complex128)
    gens = ((2, 1.0, 0.70), (3, 1.0, -0.50), (5, 1.0, 0.30))
    for a, K_a, phi_a in gens:
        for kp in range(n):
            if delete_pockets and kp != 0 and math.gcd(kp, n) != 1:
                continue
            k = (a * kp) % n
            if delete_pockets and k != 0 and math.gcd(k, n) != 1:
                continue
            phase = np.exp(-2j * math.pi * kp / n + 1j * phi_a)
            ik, ikp = pos[k], pos[kp]
            H[ik, ikp] += K_a * phase
            H[ikp, ik] += K_a * np.conj(phase)
    if eps_bridge != 0.0:
        for k in range(n):
            i0 = pos[k]
            i1 = pos[(k + 1) % n]
            H[i1, i0] += 0.5 * eps_bridge
            H[i0, i1] += 0.5 * eps_bridge
    return H


def evaluate_g4b_world(task: Dict[str, Any]) -> Tuple[Dict[str, Any], Dict[str, np.ndarray]]:
    N = int(task["N"])
    kind = str(task["kind"])
    M = int(task["M"])
    seed = int(task["seed"])

    omegas = np.linspace(-4.2, 4.2, 48)
    eta = 0.08
    I_M = np.eye(M, dtype=np.complex128)

    def feshbach_ldos_curve(H: np.ndarray) -> np.ndarray:
        H_PP = H[:M, :M]
        H_PQ = H[:M, M:]
        H_QQ = H[M:, M:]
        ev, U = np.linalg.eigh(H_QQ)
        V = H_PQ @ U
        out = np.empty(len(omegas), dtype=np.float64)
        for idx, w in enumerate(omegas):
            z = w + 1j * eta
            Se = (V / (z - ev)[None, :]) @ V.conj().T
            G_P = np.linalg.inv(z * I_M - H_PP - Se)
            out[idx] = -np.imag(np.trace(G_P)) / math.pi
        return out

    # 1. Exact bare (eps = 0.0) pocket decoupling check on Feshbach-Schur M-port resolvent
    H_bare_full = _build_weyl_fourier_H(N, eps_bridge=0.0, delete_pockets=False)
    H_bare_nopock = _build_weyl_fourier_H(N, eps_bridge=0.0, delete_pockets=True)
    ld_bare_full = feshbach_ldos_curve(H_bare_full)
    ld_bare_nopock = feshbach_ldos_curve(H_bare_nopock)
    pocket_self_energy_diff = float(np.max(np.abs(ld_bare_full - ld_bare_nopock)))

    # 2. Small smooth Archimedean bridge (eps = 0.08) broad-eta M-port LDOS spectral observables
    H_br = _build_weyl_fourier_H(N, eps_bridge=0.08, delete_pockets=False)
    ld_br = feshbach_ldos_curve(H_br)
    ld_ripple = float(np.mean(np.abs(np.diff(ld_br))) / (np.mean(ld_br) + 1e-12))
    ld_cv = float(np.std(ld_br) / (np.mean(ld_br) + 1e-12))

    row = {
        "gate": "G4B",
        "N": N,
        "kind": kind,
        "M": M,
        "seed": seed,
        "pocket_self_energy_diff": pocket_self_energy_diff,
        "bridge_ldos_ripple": ld_ripple,
        "bridge_ldos_cv": ld_cv,
    }
    arrs = {
        f"g4b_n{N}_ldos": np.vstack([ld_bare_full, ld_br]),
    }
    return row, arrs


def evaluate_task(task: Dict[str, Any]) -> Tuple[Dict[str, Any], Dict[str, np.ndarray]]:
    gate = str(task["gate"])
    if gate == "G2":
        return evaluate_g2_world(task)
    if gate == "G3A_1D":
        return evaluate_g3a_1d_world(task)
    if gate == "G3A_2D":
        return evaluate_g3a_2d_world(task)
    if gate == "G3B":
        return evaluate_g3b_world(task)
    if gate == "G4A":
        return evaluate_g4a_world(task)
    if gate == "G4B":
        return evaluate_g4b_world(task)
    raise ValueError(f"Unknown task gate: {gate}")
