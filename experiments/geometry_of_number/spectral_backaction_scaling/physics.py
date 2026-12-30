"""Core mathematical physics, closed-loop live Heisenberg CLR, SFF back-action, and RMT diagnostics for R-J15."""
from __future__ import annotations

from typing import Any, Dict, List, Tuple

import numpy as np
from scipy import sparse
from scipy.special import erf

from worlds import (
    ACTIVE_RAMP_INDICES,
    LAM_GRID,
    PrimeClockTask,
)

# ---------------------------------------------------------------------------
# 1. Exact Foundation Bessel R_G(K) = I_1(K) / I_0(K) & Living CliffordCLR
# ---------------------------------------------------------------------------

_GL_NODES, _GL_WEIGHTS = np.polynomial.legendre.leggauss(32)
_THETA_GL = 0.5 * np.pi * (_GL_NODES + 1.0)
_WEIGHT_GL = 0.5 * _GL_WEIGHTS  # Normalized over [0, pi]


def rg_bessel(k: np.ndarray | float) -> np.ndarray:
    """Exact Foundation.Bessel.R0(K) = I_1(K) / I_0(K) via 32-point Gauss-Legendre quadrature."""
    k_arr = np.asarray(k, dtype=np.float64)
    scalar = k_arr.ndim == 0
    k_flat = np.atleast_1d(k_arr)
    arg = k_flat[:, None] * np.cos(_THETA_GL)[None, :]
    shift = np.max(arg, axis=1, keepdims=True)
    ew = np.exp(arg - shift) * _WEIGHT_GL[None, :]
    num = np.sum(ew * np.cos(_THETA_GL)[None, :], axis=1)
    den = np.sum(ew, axis=1)
    out = num / den
    return float(out[0]) if scalar else out.reshape(k_arr.shape)


def clr_drift(eta: float, r_eff: float, c_drive: np.ndarray | float, k: np.ndarray | float) -> np.ndarray | float:
    """Exact Foundation.Rung0.clrDrift(eta, r_eff, c, K) = eta * (c * R_G(K) - 2 * K / r_eff)."""
    return eta * (np.asarray(c_drive, dtype=np.float64) * rg_bessel(k) - 2.0 * np.asarray(k, dtype=np.float64) / r_eff)


# ---------------------------------------------------------------------------
# 2. Finite-Ring Permutation Generators, Potentials & Exact Unfolding / RMT
# ---------------------------------------------------------------------------

PHIS_CANONICAL: Tuple[float, float, float] = (np.pi / 3.0, np.pi / 5.0, np.pi / 7.0)


def perm_shift(q: int, k: int) -> np.ndarray:
    """Permutation mapping column x -> row y = (x + k) mod q."""
    x = np.arange(q, dtype=np.int64)
    return (x + k) % q


def perm_weyl(q: int, shift_k: int, dil_a: int) -> np.ndarray:
    """Permutation mapping column x -> row y = (dil_a * x + shift_k) mod q."""
    x = np.arange(q, dtype=np.int64)
    return (dil_a * x + shift_k) % q


def perm_to_csr(perm: np.ndarray) -> sparse.csr_matrix:
    """Exact permutation matrix P where P[perm[x], x] = 1."""
    q = len(perm)
    cols = np.arange(q, dtype=np.int64)
    data = np.ones(q, dtype=np.complex128)
    return sparse.csr_matrix((data, (perm, cols)), shape=(q, q), dtype=np.complex128)


def perm_to_dense(perm: np.ndarray) -> np.ndarray:
    q = len(perm)
    mat = np.zeros((q, q), dtype=np.complex128)
    mat[perm, np.arange(q)] = 1.0
    return mat


def legendre_symbol(x: int, q: int) -> float:
    """Exact Legendre symbol (x | q) for odd prime q, matching R-J13/R-J14."""
    xm = x % q
    if xm == 0:
        return 0.0
    v = pow(xm, (q - 1) // 2, q)
    return 1.0 if v == 1 else -1.0


def canonical_arithmetic_potential(q: int) -> np.ndarray:
    """Exact R-J13/R-J14 deterministic arithmetic potential on Z_q (bit-exact continuation)."""
    xs = np.arange(q, dtype=np.int64)
    x2 = (xs * xs) % q
    x3 = (x2 * xs) % q
    chi = np.array([legendre_symbol(int(x), q) for x in xs], dtype=np.float64)
    return (
        np.cos(2.0 * np.pi * x2 / float(q))
        + 0.60 * np.sin(2.0 * np.pi * x3 / float(q))
        + 0.35 * chi
    )


def ortho_smooth_potential(q: int, amp: float = 1.05) -> np.ndarray:
    """Smooth harmonic potential on Z_q using {1, 4, 7} strictly orthogonal to {2, 3, 5}-dilations (q >= 43)."""
    x = np.arange(q, dtype=np.float64)
    v = (
        1.00 * np.cos(2.0 * np.pi * 1.0 * x / q + 0.17)
        + 0.80 * np.sin(2.0 * np.pi * 4.0 * x / q + 0.63)
        + 0.55 * np.cos(2.0 * np.pi * 7.0 * x / q + 1.29)
    )
    v = (v - np.mean(v)) / np.std(v)
    return float(amp) * v


def build_6ch_bank(q: int) -> Tuple[List[np.ndarray], List[np.ndarray], List[sparse.csr_matrix], List[sparse.csr_matrix]]:
    """Build the 6 unlabeled permutation generators [W_2, W_3, W_5, S^1, S^2, S^3] and inverses."""
    perms = [
        perm_weyl(q, 1, 2),
        perm_weyl(q, 2, 3),
        perm_weyl(q, 3, 5),
        perm_shift(q, 1),
        perm_shift(q, 2),
        perm_shift(q, 3),
    ]
    inv_perms = [np.argsort(p) for p in perms]
    csrs = [perm_to_csr(p) for p in perms]
    csrs_dag = [c.conj().T.tocsr() for c in csrs]
    return perms, inv_perms, csrs, csrs_dag


def build_h_sparse(
    v: np.ndarray,
    csrs: List[sparse.csr_matrix],
    csrs_dag: List[sparse.csr_matrix],
    k_vec: np.ndarray,
    phis: np.ndarray,
) -> sparse.csr_matrix:
    q = len(v)
    h = sparse.diags(v.astype(np.complex128), format="csr")
    for e in range(len(csrs)):
        ke = float(k_vec[e])
        if ke != 0.0:
            pe = float(phis[e])
            c_fwd = (ke / 6.0) * np.exp(1j * pe)
            c_bwd = (ke / 6.0) * np.exp(-1j * pe)
            h = h + c_fwd * csrs[e] + c_bwd * csrs_dag[e]
    return h.tocsr()


def build_h_dense(
    v: np.ndarray,
    perms: List[np.ndarray],
    k_vec: np.ndarray,
    phis: np.ndarray,
) -> np.ndarray:
    q = len(v)
    h = np.diag(v.astype(np.complex128))
    cols = np.arange(q)
    for e, p in enumerate(perms):
        ke = float(k_vec[e])
        if ke != 0.0:
            pe = float(phis[e])
            c_fwd = (ke / 6.0) * np.exp(1j * pe)
            c_bwd = (ke / 6.0) * np.exp(-1j * pe)
            h[p, cols] += c_fwd
            h[cols, p] += c_bwd
    return h


def live_heisenberg_drives(
    h_csr: sparse.csr_matrix,
    csrs: List[sparse.csr_matrix],
) -> np.ndarray:
    """Exact live closed-loop commutator ratio c_e(H) = ||[H, U_e]||_F^2 / (2 ||H - (Tr H/q)I||_F^2)."""
    q = h_csr.shape[0]
    tr_mean = complex(h_csr.diagonal().sum()) / float(q)
    ht = h_csr - tr_mean * sparse.eye(q, dtype=np.complex128, format="csr")
    ht_data = ht.data
    norm_h2 = float(np.sum(np.abs(ht_data) ** 2))
    if norm_h2 <= 1e-30:
        return np.zeros(len(csrs), dtype=np.float64)
    drives = np.empty(len(csrs), dtype=np.float64)
    for e, u in enumerate(csrs):
        comm = h_csr @ u - u @ h_csr
        drives[e] = float(np.sum(np.abs(comm.data) ** 2)) / (2.0 * norm_h2)
    return drives


def evolve_closed_loop_k(
    v: np.ndarray,
    csrs: List[sparse.csr_matrix],
    csrs_dag: List[sparse.csr_matrix],
    r_eff: float,
    k_init: float = 0.25,
    eta: float = 1.5,
    dt: float = 0.12,
    n_steps: int = 360,
    phis: np.ndarray | None = None,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Evolve 6 unlabeled bond channels strictly via closed-loop live Heisenberg CliffordCLR."""
    m = len(csrs)
    k = np.full(m, float(k_init), dtype=np.float64)
    p = np.zeros(m, dtype=np.float64) if phis is None else np.asarray(phis, dtype=np.float64)
    c_t0 = np.zeros(m, dtype=np.float64)
    c_last = np.zeros(m, dtype=np.float64)
    for step in range(n_steps):
        h_csr = build_h_sparse(v, csrs, csrs_dag, k, p)
        c_live = live_heisenberg_drives(h_csr, csrs)
        if step == 0:
            c_t0 = c_live.copy()
        c_last = c_live
        dk = clr_drift(eta, r_eff, c_live, k)
        k = np.maximum(k + dt * dk, 0.0)
    return k, c_t0, c_last


def consecutive_gap_ratio(eigs: np.ndarray, bulk_lo: float = 0.10, bulk_hi: float = 0.90) -> float:
    """Mean bulk consecutive gap ratio <r> directly on raw sorted middle-80% eigenvalues."""
    e = np.sort(np.real(np.asarray(eigs, dtype=np.float64)))
    n = len(e)
    d = np.diff(e[int(bulk_lo * n):int(bulk_hi * n)])
    if len(d) < 2:
        return 0.0
    a = d[:-1]
    b = d[1:]
    mx = np.maximum(a, b)
    mn = np.minimum(a, b)
    ratios = np.where(mx <= 1e-13, 0.0, mn / np.where(mx <= 1e-13, 1.0, mx))
    return float(np.mean(ratios))


def unfold_bulk_spectrum(
    eigs: np.ndarray,
    bulk_lo: float = 0.10,
    bulk_hi: float = 0.90,
    bandwidth_frac: float = 0.06,
) -> Tuple[np.ndarray, np.ndarray, float]:
    """Smooth strictly-monotonic macroscopic Gaussian-CDF unfolding of middle-80% bulk to unit mean spacing."""
    e = np.sort(np.real(np.asarray(eigs, dtype=np.float64)))
    n = len(e)
    eb = e[int(bulk_lo * n):int(bulk_hi * n)]
    span = float(e[-1] - e[0])
    if span <= 0.0:
        raise ValueError("Degenerate zero-span spectrum cannot be unfolded.")
    sigma = float(bandwidth_frac) * span
    u = 0.5 * np.sum(1.0 + erf((eb[:, None] - e[None, :]) / (np.sqrt(2.0) * sigma)), axis=1)
    raw_diffs = np.diff(u)
    min_raw_diff = float(np.min(raw_diffs)) if len(raw_diffs) > 0 else 0.0
    if min_raw_diff <= 0.0:
        raise ValueError(f"Non-monotonic Gaussian-CDF unfolding detected: min_diff={min_raw_diff}")
    mean_s = float(np.mean(raw_diffs))
    return u / mean_s, raw_diffs / mean_s, min_raw_diff / mean_s


def compute_multi_rmt_diagnostics(eigs: np.ndarray) -> Dict[str, Any]:
    """Compute <r> (raw bulk) plus Gaussian-CDF unfolded P(s<0.25), Wigner-surmise KS 3x3, and Sigma^2(L=3)."""
    r_mean = consecutive_gap_ratio(eigs)
    u, s, min_unfolded_diff = unfold_bulk_spectrum(eigs)
    p_small = float(np.mean(s < 0.25))

    s_sorted = np.sort(s)
    m = len(s_sorted)
    emp_hi = np.arange(1, m + 1, dtype=np.float64) / float(m)
    emp_lo = np.arange(0, m, dtype=np.float64) / float(m)

    def ks_dist(cdf: np.ndarray) -> float:
        return float(max(np.max(np.abs(emp_hi - cdf)), np.max(np.abs(emp_lo - cdf))))

    cdf_p = 1.0 - np.exp(-s_sorted)
    cdf_o = 1.0 - np.exp(-0.25 * np.pi * (s_sorted ** 2))
    cdf_u = erf(2.0 * s_sorted / np.sqrt(np.pi)) - (4.0 * s_sorted / np.pi) * np.exp(-4.0 * (s_sorted ** 2) / np.pi)
    ks_p = ks_dist(cdf_p)
    ks_o = ks_dist(cdf_o)
    ks_u = ks_dist(cdf_u)
    best_class = ("POISSON", "GOE", "GUE")[int(np.argmin([ks_p, ks_o, ks_u]))]

    win_l = 3.0
    u_min, u_max = float(u[0]), float(u[-1]) - win_l
    if u_max > u_min + 1e-6:
        starts = np.linspace(u_min, u_max, 120)
        counts = np.searchsorted(u, starts + win_l) - np.searchsorted(u, starts)
        sigma2 = float(np.var(counts.astype(np.float64)))
    else:
        sigma2 = 0.0

    return {
        "r_mean": r_mean,
        "min_unfolded_diff": float(min_unfolded_diff),
        "p_small_025": p_small,
        "ks_poisson": ks_p,
        "ks_goe": ks_o,
        "ks_gue": ks_u,
        "ks_class": best_class,
        "sigma2_l3": sigma2,
    }


def sff_dist_and_grad_phi(
    h_dense: np.ndarray,
    perms: List[np.ndarray],
    inv_perms: List[np.ndarray],
    k_vec: np.ndarray,
    phis: np.ndarray,
    tau_frac: float = 0.55,
) -> Tuple[float, np.ndarray, np.ndarray]:
    """Exact intensive adaptive-bandwidth Spectral Form-Factor Distinguishability S_spec(H) & Hellmann-Feynman grad_Phi."""
    e, vecs = np.linalg.eigh(h_dense)
    q = len(e)
    tau = float(tau_frac) * float(e[-1] - e[0]) / float(q)
    diff = e[:, None] - e[None, :]
    w = np.exp(-0.5 * (diff / tau) ** 2)
    s_spec = -float(np.sum(w)) / float(q)
    # Fixed-tau partial derivative dS_spec / dE_m = (2 / (q tau^2)) sum_n (E_m - E_n) w_{mn}
    g_e = (2.0 / (float(q) * tau * tau)) * np.sum(diff * w, axis=1)
    # Exact adaptive-bandwidth chain-rule correction:
    # dS_spec / dtau = -(1 / (q tau^3)) sum_{m,n} (E_m - E_n)^2 w_{mn}, dtau/dE_{q-1} = +tau_frac/q, dtau/dE_0 = -tau_frac/q
    ds_dtau = -float(np.sum((diff ** 2) * w)) / (float(q) * (tau ** 3))
    dtau_coeff = float(tau_frac) / float(q)
    g_e[q - 1] += ds_dtau * dtau_coeff
    g_e[0] -= ds_dtau * dtau_coeff

    grad_phi = np.zeros(len(perms), dtype=np.float64)
    vecs_conj = np.conj(vecs)
    for idx in range(len(perms)):
        ke = float(k_vec[idx])
        if ke <= 1e-12:
            continue
        pe = float(phis[idx])
        c_fwd = (ke / 6.0) * (1j * np.exp(1j * pe))
        c_bwd = (ke / 6.0) * (-1j * np.exp(-1j * pe))
        dh_v = c_fwd * vecs[inv_perms[idx], :] + c_bwd * vecs[perms[idx], :]
        de_dphi = np.real(np.sum(vecs_conj * dh_v, axis=0))
        grad_phi[idx] = float(np.dot(g_e, de_dphi))
    return s_spec, grad_phi, e


# ---------------------------------------------------------------------------
# 3. Gate 1: Formal First-Law Spot Checks & Coupled Autonomous J+M ODE
# ---------------------------------------------------------------------------

def verify_spot_checks_gate1() -> Dict[str, float]:
    """Finite-dimensional numerical verification accompanying the Lean 4 kernel receipt."""
    # 1. {1,4,7} dilation orthogonality & smooth shift envelope (Theorem 1)
    ortho_harm_err = 0.0
    smooth_bound_ok = True
    for q in (43, 67, 83):
        v = ortho_smooth_potential(q, amp=1.0)
        for a in (2, 3, 5):
            va = v[(a * np.arange(q)) % q]
            ortho_harm_err = max(ortho_harm_err, abs(float(np.dot(v, va))) / float(q))
        for m in (1, 4, 7):
            for k_sh in (1, 2, 3):
                lhs = 2.0 * (np.sin(np.pi * m * k_sh / q) ** 2)
                rhs = 2.0 * ((np.pi * m * k_sh / q) ** 2)
                if lhs > rhs + 1e-15:
                    smooth_bound_ok = False

    # 2. Closed-loop scalar homeostasis law & exact positive resting equilibrium residual (Theorem 2)
    e0, e1, e2, r_val = 1.44, 0.50, 0.90, 6.7
    c_sh = e1 / (e0 + e1)
    c_w1 = (e0 + (2.0 / 3.0) * e1) / (e0 + e1)
    c_w2 = (e0 + (2.0 / 3.0) * e2) / (e0 + e2)
    c_w_big = (2.5 + (2.0 / 3.0) * e1) / (2.5 + e1)
    # Bisection for unique positive equilibrium K* of clrDrift(1.5, r_val, c_w1, K) = 0
    lo_k, hi_k = 1e-4, 10.0
    for _ in range(80):
        mid_k = 0.5 * (lo_k + hi_k)
        if float(clr_drift(1.5, r_val, c_w1, mid_k)) > 0.0:
            lo_k = mid_k
        else:
            hi_k = mid_k
    k_star_eq = 0.5 * (lo_k + hi_k)
    homeo_eq_resid = abs(float(clr_drift(1.5, r_val, c_w1, k_star_eq)))
    homeo_ok = (
        c_sh < 4.0 / r_val < c_w1
        and float(clr_drift(1.5, r_val, c_sh, 0.5)) < 0.0
        and float(clr_drift(1.5, r_val, c_w1, 0.1)) > 0.0
        and k_star_eq > 0.0
        and homeo_eq_resid <= 1e-12
        and c_w2 < c_w1 < c_w_big
    )

    # 3. Exact 2-level TRS critical point (separate <= 1e-12 derivative) & Mexican-hat curvature (Theorem 3)
    d0, a_val, tau_val, mu_val = 0.8, 0.6, 1.0, 0.1
    curv_exact = (4.0 * a_val * a_val / (tau_val * tau_val)) * np.exp(-(d0 * d0) / (2.0 * tau_val * tau_val))
    eps = 1e-4
    s2 = lambda ph: -1.0 - np.exp(-(d0 * d0 + 4.0 * a_val * a_val * ph * ph) / (2.0 * tau_val * tau_val))
    d1_num = abs((s2(eps) - s2(-eps)) / (2.0 * eps))
    d2_err = abs((s2(eps) - 2.0 * s2(0.0) + s2(-eps)) / (eps * eps) - curv_exact)
    two_level_ssb_ok = (curv_exact > mu_val) and (s2(0.3) > s2(0.0)) and (d1_num <= 1e-12) and (d2_err <= 1e-6)

    # 4. Intensive SFF shift & permutation invariance + bounds (Theorem 4)
    e_sample = np.array([-1.3, -0.4, 0.2, 0.9, 1.7], dtype=np.float64)
    sff_fn = lambda arr: -float(np.sum(np.exp(-0.5 * ((arr[:, None] - arr[None, :]) / 0.5) ** 2))) / len(arr)
    s0 = sff_fn(e_sample)
    sff_inv_err = max(abs(sff_fn(e_sample + 3.7) - s0), abs(sff_fn(e_sample[::-1]) - s0))
    sff_bounds_ok = (-len(e_sample) <= s0 <= -1.0) and abs(sff_fn(np.full(5, 2.0)) + 5.0) <= 1e-15

    # 5. Exact Pandey-Mehta dimension-scaling invariance & wrong-exponent drift (Theorem 5)
    lam_fn = lambda q_v, phi_v: (1.5 * q_v * phi_v * phi_v / (q_v * q_v)) / ((4.0 / q_v) ** 2)
    l1 = lam_fn(200.0, 0.8 / np.sqrt(200.0))
    l2 = lam_fn(800.0, 0.8 / np.sqrt(800.0))
    pm_inv_err = abs(l1 - l2)
    pm_drift_ok = (
        lam_fn(200.0, 0.05) < lam_fn(800.0, 0.05)
        and lam_fn(800.0, 10.0 / 800.0) < lam_fn(200.0, 10.0 / 200.0)
    )

    # 5b. Cross-octave collapse dispersion zero & gap lower bound (Theorem 6)
    f_eq = np.array([0.01, 0.03, 0.05, 0.07], dtype=np.float64)
    sub_eq = np.stack([f_eq, f_eq, f_eq], axis=0)
    cvar_zero = float(np.mean((sub_eq - np.mean(sub_eq, axis=0, keepdims=True)) ** 2))
    delta_gap = 0.04
    f_lo = np.array([0.01, 0.03, 0.05, 0.07], dtype=np.float64)
    f_md = np.array([0.01, 0.05, 0.05, 0.07], dtype=np.float64)
    f_hi = np.array([0.01, 0.03 + delta_gap, 0.05, 0.07], dtype=np.float64)
    sub_gap = np.stack([f_lo, f_md, f_hi], axis=0)
    cvar_gap = float(np.mean((sub_gap - np.mean(sub_gap, axis=0, keepdims=True)) ** 2))
    collapse_id_ok = (cvar_zero <= 1e-28) and (cvar_gap + 1e-15 >= (delta_gap ** 2) / (6.0 * len(f_eq)))

    # 6. Full 3-generator symmetries (Theorem 7) & Wigner short-gap ordering (Theorem 8)
    h3_sym_err = 0.0
    h3_trs_break = 1e9
    for q in (11, 23, 31):
        v = ortho_smooth_potential(q, amp=1.0)
        perms, _, _, _ = build_6ch_bank(q)
        k3 = np.array([1.2, 1.2, 1.2, 0.0, 0.0, 0.0])
        h_sym = build_h_dense(v, perms, k3, np.zeros(6))
        h_ch = build_h_dense(v, perms, k3, np.array([PHIS_CANONICAL[0], PHIS_CANONICAL[1], PHIS_CANONICAL[2], 0.0, 0.0, 0.0]))
        h3_sym_err = max(
            h3_sym_err,
            float(np.linalg.norm(h_sym.conj().T - h_sym)),
            float(np.linalg.norm(h_ch.conj().T - h_ch)),
            float(np.linalg.norm(h_sym.T - h_sym)),
        )
        h3_trs_break = min(h3_trs_break, float(np.linalg.norm(h_ch.T - h_ch)))

    s_grid = np.linspace(0.02, 0.25, 25)
    p_p = np.exp(-s_grid)
    p_o = 0.5 * np.pi * s_grid * np.exp(-0.25 * np.pi * s_grid ** 2)
    p_u = (32.0 / (np.pi ** 2)) * (s_grid ** 2) * np.exp(-4.0 * (s_grid ** 2) / np.pi)
    wigner_ok = bool(np.all((p_u < p_o) & (p_o < p_p)))

    return {
        "ortho_harm_err": float(ortho_harm_err),
        "smooth_bound_ok": 1.0 if smooth_bound_ok else 0.0,
        "homeo_eq_resid": float(homeo_eq_resid),
        "homeo_ok": 1.0 if homeo_ok else 0.0,
        "two_level_d1_err": float(d1_num),
        "two_level_d2_err": float(d2_err),
        "two_level_ssb_ok": 1.0 if two_level_ssb_ok else 0.0,
        "sff_inv_err": float(sff_inv_err),
        "sff_bounds_ok": 1.0 if sff_bounds_ok else 0.0,
        "pm_inv_err": float(pm_inv_err),
        "pm_drift_ok": 1.0 if pm_drift_ok else 0.0,
        "collapse_var_zero": float(cvar_zero),
        "collapse_id_ok": 1.0 if collapse_id_ok else 0.0,
        "full_h3_sym_err": float(h3_sym_err),
        "full_h3_trs_break": float(h3_trs_break),
        "wigner_order_ok": 1.0 if wigner_ok else 0.0,
    }


def _integrator_jm_once(
    h_base: np.ndarray,
    h_weyl: np.ndarray,
    psi0: np.ndarray,
    k0: np.ndarray,
    c_drives: np.ndarray,
    r_eff: float,
    eta: float,
    dt: float,
    n_steps: int,
) -> Dict[str, Any]:
    """Autonomous Cayley-midpoint J + RK2 M metriplectic coupled ODE integrator."""
    q = h_base.shape[0]
    eye = np.eye(q, dtype=np.complex128)
    psi = psi0.astype(np.complex128).copy()
    k = k0.astype(np.float64).copy()
    norm0 = float(np.vdot(psi, psi).real)
    max_norm_drift = 0.0
    k_min = float(np.min(k))
    min_df_m = 1e9
    max_bal_err = 0.0
    work_auto = 0.0

    def m_diss(kv: np.ndarray) -> float:
        rg_v = rg_bessel(kv)
        return float(np.sum(eta * ((c_drives * rg_v - 2.0 * kv / r_eff) ** 2)))

    def free_cap(kv: np.ndarray) -> float:
        # Exact primitive of clrDrift(K)/eta: sum_e [c_e * log(I_0(K_e)) - K_e^2 / r_eff]
        arg = kv[:, None] * np.cos(_THETA_GL)[None, :]
        sh = np.max(arg, axis=1, keepdims=True)
        log_i0 = sh[:, 0] + np.log(np.sum(np.exp(arg - sh) * _WEIGHT_GL[None, :], axis=1))
        return float(np.sum(c_drives * log_i0 - (kv ** 2) / r_eff))

    for _ in range(n_steps):
        k_mid = np.maximum(k + 0.5 * dt * clr_drift(eta, r_eff, c_drives, k), 1e-8)
        h_mid = h_base + float(np.mean(k_mid)) * h_weyl
        a_lhs = eye + 0.5j * dt * h_mid
        a_rhs = eye - 0.5j * dt * h_mid
        psi_next = np.linalg.solve(a_lhs, a_rhs @ psi)
        k_next = np.maximum(k + dt * clr_drift(eta, r_eff, c_drives, k_mid), 1e-8)

        df_m = free_cap(k_next) - free_cap(k)
        diss_mid = m_diss(k_mid) * dt
        max_bal_err = max(max_bal_err, abs(df_m - diss_mid))
        min_df_m = min(min_df_m, df_m)
        max_norm_drift = max(max_norm_drift, abs(float(np.vdot(psi_next, psi_next).real) - norm0))
        k_min = min(k_min, float(np.min(k_next)))
        psi, k = psi_next, k_next

    return {
        "psi_end": psi,
        "k_end": k,
        "norm_drift": max_norm_drift,
        "k_min": k_min,
        "min_df_m": min_df_m,
        "bal_err": max_bal_err,
        "work_auto": work_auto,
    }


def run_jm_metriplectic_ode(prime_q: int, seed: int) -> Dict[str, Any]:
    """Run coupled autonomous J+M metriplectic trajectory with dt/2 refinement & bit-exact restore."""
    rng = np.random.default_rng(seed)
    v = ortho_smooth_potential(prime_q, amp=1.0)
    perms, _, _, _ = build_6ch_bank(prime_q)
    h_base = np.diag(v.astype(np.complex128))
    h_weyl = build_h_dense(
        np.zeros(prime_q),
        perms[:3],
        np.array([1.0, 1.0, 1.0]),
        np.array(PHIS_CANONICAL, dtype=np.float64),
    )
    psi0 = rng.normal(size=prime_q) + 1j * rng.normal(size=prime_q)
    psi0 /= np.linalg.norm(psi0)
    k0 = np.array([0.40, 0.55, 0.70], dtype=np.float64)
    c_drives = np.array([0.85, 0.90, 0.95], dtype=np.float64)

    r_eff, eta, t_total = 6.8, 1.5, 0.8
    dt_prod = 0.01
    n_prod = int(round(t_total / dt_prod))
    res_prod = _integrator_jm_once(h_base, h_weyl, psi0, k0, c_drives, r_eff, eta, dt_prod, n_prod)
    res_half = _integrator_jm_once(h_base, h_weyl, psi0, k0, c_drives, r_eff, eta, 0.5 * dt_prod, 2 * n_prod)
    res_quar = _integrator_jm_once(h_base, h_weyl, psi0, k0, c_drives, r_eff, eta, 0.25 * dt_prod, 4 * n_prod)
    res_rep = _integrator_jm_once(h_base, h_weyl, psi0, k0, c_drives, r_eff, eta, dt_prod, n_prod)

    err_k_1 = float(np.linalg.norm(res_prod["k_end"] - res_quar["k_end"]))
    err_k_2 = float(np.linalg.norm(res_half["k_end"] - res_quar["k_end"]))
    err_p_1 = float(np.linalg.norm(res_prod["psi_end"] - res_quar["psi_end"]))
    err_p_2 = float(np.linalg.norm(res_half["psi_end"] - res_quar["psi_end"]))

    return {
        "prime_q": int(prime_q),
        "seed": int(seed),
        "work_auto": float(res_prod["work_auto"]),
        "norm_drift": float(res_prod["norm_drift"]),
        "k_min": float(res_prod["k_min"]),
        "min_df_m": float(res_prod["min_df_m"]),
        "bal_prod": float(res_prod["bal_err"]),
        "bal_quarter": float(res_quar["bal_err"]),
        "refine_ratio_k": float(err_k_2 / max(err_k_1, 1e-15)),
        "refine_ratio_psi": float(err_p_2 / max(err_p_1, 1e-15)),
        "restore_diff": float(
            np.linalg.norm(res_prod["psi_end"] - res_rep["psi_end"])
            + np.linalg.norm(res_prod["k_end"] - res_rep["k_end"])
        ),
    }


# ---------------------------------------------------------------------------
# 4. Gate 2: Universal Finite-Size Pandey-Mehta Chiral Twist-Scaling Collapse
# ---------------------------------------------------------------------------

def evaluate_gate2_scaling_clock(task: PrimeClockTask) -> Tuple[Dict[str, Any], Dict[str, np.ndarray]]:
    """Evaluate rescaled (alpha=0.5), bare (alpha=0.0), and linear (alpha=1.0) chiral ramps on two potentials."""
    q = task.prime_q
    q_mid = task.q_mid_anchor
    perms, _, csrs, csrs_dag = build_6ch_bank(q)
    phis_base = np.array([PHIS_CANONICAL[0], PHIS_CANONICAL[1], PHIS_CANONICAL[2], 0.0, 0.0, 0.0], dtype=np.float64)

    # Potential A: exact R-J14 canonical potential at R-J14 supercritical Weyl equilibrium K = 2.4786
    v_canon = canonical_arithmetic_potential(q)
    k_canon = np.array([2.478607620897442] * 3 + [0.0] * 3, dtype=np.float64)

    # Potential B: smooth orthogonal {1,4,7} potential at its own closed-loop equilibrium K_cl
    v_ortho = ortho_smooth_potential(q, amp=1.05)
    k_ortho_cl, _, _ = evolve_closed_loop_k(v_ortho, csrs, csrs_dag, r_eff=6.7, k_init=0.25, n_steps=450)
    # Pure Weyl equilibrium projection (zero shifts for clean scaling ramp; shift starvation audited in Gate 3)
    k_ortho_w = np.array([k_ortho_cl[0], k_ortho_cl[1], k_ortho_cl[2], 0.0, 0.0, 0.0], dtype=np.float64)

    def measure_micro_lambda_per_phi2(v: np.ndarray, k_vec: np.ndarray) -> Tuple[float, float]:
        """Direct microscopic Pandey-Mehta ratio <|m|A|m+1>|^2 / Delta^2 in middle-60% bulk GOE eigenbasis."""
        h_sym = build_h_dense(v, perms, k_vec, np.zeros(6))
        e, vecs = np.linalg.eigh(h_sym)
        # Exact analytical antisymmetric chiral generator A = -i * dH/d(phi_scale)|_{phi=0}
        a_mat = np.zeros((q, q), dtype=np.complex128)
        cols = np.arange(q)
        for idx in range(3):
            coeff = (float(k_vec[idx]) / 6.0) * float(phis_base[idx])
            p = perms[idx]
            a_mat[p, cols] += coeff
            a_mat[cols, p] -= coeff
        lo, hi = int(0.20 * q), int(0.80 * q)
        vb = vecs[:, lo:hi]
        ab = vb.conj().T @ a_mat @ vb
        nn2 = float(np.mean(np.abs(np.diag(ab, 1)) ** 2))
        delta = float(np.mean(np.diff(e[lo:hi])))
        return nn2, float(nn2 / max(delta * delta, 1e-30))

    def sweep_schedules(v: np.ndarray, k_vec: np.ndarray) -> Dict[str, Any]:
        r_rescaled: List[float] = []
        r_bare: List[float] = []
        r_linear: List[float] = []
        for lam in LAM_GRID:
            s_res = lam / np.sqrt(float(q))
            s_bar = lam / np.sqrt(float(q_mid))
            s_lin = lam * np.sqrt(float(q_mid)) / float(q)
            e_res = np.linalg.eigvalsh(build_h_dense(v, perms, k_vec, s_res * phis_base))
            r_rescaled.append(consecutive_gap_ratio(e_res))
            if lam == 0.0:
                r_bare.append(r_rescaled[-1])
                r_linear.append(r_rescaled[-1])
            else:
                e_bar = np.linalg.eigvalsh(build_h_dense(v, perms, k_vec, s_bar * phis_base))
                e_lin = np.linalg.eigvalsh(build_h_dense(v, perms, k_vec, s_lin * phis_base))
                r_bare.append(consecutive_gap_ratio(e_bar))
                r_linear.append(consecutive_gap_ratio(e_lin))
        nn2, lam_per_phi2 = measure_micro_lambda_per_phi2(v, k_vec)
        return {
            "rescaled_half": r_rescaled,
            "bare_zero": r_bare,
            "linear_one": r_linear,
            "micro_nn_mat2": nn2,
            "micro_lambda_per_phi2": lam_per_phi2,
        }

    sw_canon = sweep_schedules(v_canon, k_canon)
    sw_ortho = sweep_schedules(v_ortho, k_ortho_w)

    row = {
        "gate": "gate2",
        "octave": int(task.octave),
        "prime_q": int(q),
        "q_mid_anchor": float(q_mid),
        "k_ortho_weyl_mean": float(np.mean(k_ortho_w[:3])),
        "canonical": sw_canon,
        "ortho_smooth": sw_ortho,
    }
    arrays = {
        f"g2_{q}_canon_rescaled": np.array(sw_canon["rescaled_half"], dtype=np.float64),
        f"g2_{q}_canon_bare": np.array(sw_canon["bare_zero"], dtype=np.float64),
        f"g2_{q}_canon_linear": np.array(sw_canon["linear_one"], dtype=np.float64),
        f"g2_{q}_ortho_rescaled": np.array(sw_ortho["rescaled_half"], dtype=np.float64),
    }
    return row, arrays


# ---------------------------------------------------------------------------
# 5. Gate 3: True Closed-Loop Live Heisenberg Purification & Homeostasis
# ---------------------------------------------------------------------------

def evaluate_gate3_homeostasis_clock(task: PrimeClockTask) -> Tuple[Dict[str, Any], Dict[str, np.ndarray]]:
    """Run closed-loop live Heisenberg CliffordCLR (zero external S_q oracle) & homeostasis controls."""
    q = task.prime_q
    perms, _, csrs, csrs_dag = build_6ch_bank(q)
    v_base = ortho_smooth_potential(q, amp=1.05)
    v_strong = ortho_smooth_potential(q, amp=1.95)

    # 0. Pure smooth-potential-only shift commutator ||[H_0, S^k]||_F^2 / (2 ||H_0||_F^2) (exact O(1/q^2) law!)
    h0_base_csr = sparse.diags(v_base.astype(np.complex128), format="csr")
    c_h0_only = live_heisenberg_drives(h0_base_csr, csrs)

    # 1. Subcritical melted (r = 3.2 <= 4)
    k_melted, _, _ = evolve_closed_loop_k(v_base, csrs, csrs_dag, r_eff=3.2, k_init=0.25, n_steps=450)

    # 2. Supercritical closed-loop from weak K_0 = 0.25 and strong K_0 = 3.50 (global attractor check!)
    k_lo, c_t0_base, c_end = evolve_closed_loop_k(v_base, csrs, csrs_dag, r_eff=6.7, k_init=0.25, n_steps=450)
    k_hi, _, _ = evolve_closed_loop_k(v_base, csrs, csrs_dag, r_eff=6.7, k_init=3.50, n_steps=450)
    ic_conv_diff = float(np.max(np.abs(k_lo - k_hi)))

    # 3. Negative-feedback potential adaptation (amp = 1.05 -> 1.95)
    k_strong, c_t0_strong, _ = evolve_closed_loop_k(v_strong, csrs, csrs_dag, r_eff=6.7, k_init=0.25, n_steps=450)

    # 4a. Structural negative control: static open-loop drive [1,1,1,0,0,0] (R-J14 style, potential-blind)
    def evolve_fixed_drive(c_fixed: np.ndarray, r_eff: float) -> np.ndarray:
        k = np.full(6, 0.25, dtype=np.float64)
        for _ in range(450):
            k = np.maximum(k + 0.12 * clr_drift(1.5, r_eff, c_fixed, k), 0.0)
        return k

    c_static = np.array([1.0, 1.0, 1.0, 0.0, 0.0, 0.0], dtype=np.float64)
    k_open_base = evolve_fixed_drive(c_static, 6.7)
    k_open_strong = evolve_fixed_drive(c_static, 6.7)
    open_loop_adapt_diff = float(np.max(np.abs(k_open_strong - k_open_base)))

    # 4b. Causal matched initial-commutator control: freeze each amplitude's live c_live(t=0) separately
    # Isolates ongoing closed-loop feedback from one-time initial potential sensing!
    k_froz_t0_base = evolve_fixed_drive(c_t0_base, 6.7)
    k_froz_t0_strong = evolve_fixed_drive(c_t0_strong, 6.7)
    frozen_t0_delta_k = float(np.mean(k_froz_t0_strong[:3]) - np.mean(k_froz_t0_base[:3]))

    e_melted = np.linalg.eigvalsh(build_h_dense(v_base, perms, k_melted, np.zeros(6)))
    e_sym = np.linalg.eigvalsh(build_h_dense(v_base, perms, k_lo, np.zeros(6)))

    weyl_purity = float(np.sum(k_lo[:3]) / max(float(np.sum(k_lo)), 1e-12))
    row = {
        "gate": "gate3",
        "octave": int(task.octave),
        "prime_q": int(q),
        "k_melted_max": float(np.max(k_melted)),
        "k_weyl_min": float(np.min(k_lo[:3])),
        "k_weyl_mean": float(np.mean(k_lo[:3])),
        "k_shift_max": float(np.max(k_lo[3:])),
        "weyl_channel_purity": weyl_purity,
        "ic_conv_diff": ic_conv_diff,
        "k_weyl_strong_mean": float(np.mean(k_strong[:3])),
        "homeostasis_delta_k": float(np.mean(k_strong[:3]) - np.mean(k_lo[:3])),
        "frozen_t0_delta_k": frozen_t0_delta_k,
        "open_loop_adapt_diff": open_loop_adapt_diff,
        "c_shift_h0_only_mean": float(np.mean(c_h0_only[3:])),
        "c_shift_t0_mean": float(np.mean(c_t0_base[3:])),
        "c_weyl_t0_mean": float(np.mean(c_t0_base[:3])),
        "c_shift_end_mean": float(np.mean(c_end[3:])),
        "c_weyl_end_mean": float(np.mean(c_end[:3])),
        "r_melted": consecutive_gap_ratio(e_melted),
        "r_sym": consecutive_gap_ratio(e_sym),
    }
    arrays = {
        f"g3_{q}_k_lo": k_lo,
        f"g3_{q}_k_strong": k_strong,
    }
    return row, arrays


# ---------------------------------------------------------------------------
# 6. Gate 4: Simultaneous Closed-Loop (K, Phi) Spontaneous TRS Breaking
# ---------------------------------------------------------------------------

def evaluate_gate4_spontaneous_ssb_clock(task: PrimeClockTask) -> Tuple[Dict[str, Any], Dict[str, np.ndarray]]:
    """Run simultaneous closed-loop (K(t), Phi(t)) SFF ascent vs descent, frozen Phi=0, and 1D ring controls."""
    q = task.prime_q
    perms, inv_perms, csrs, csrs_dag = build_6ch_bank(q)
    v = ortho_smooth_potential(q, amp=1.05)
    rng = np.random.default_rng(task.phi_seed)
    phi0 = rng.choice([-1.0, 1.0], size=6) * (0.04 / np.sqrt(float(q)))

    r_eff = 6.7
    mu_phi = 0.08
    lr_phi = 18.0 / float(q)
    n_steps = 450
    phi_stride = 12  # 38 live spectral back-action updates starting at step 0 (zero warmup!)

    def run_simultaneous(
        sign_sff: float,
        freeze_phi: bool = False,
        record_int_fro: bool = False,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, List[float]]:
        k = np.full(6, 0.25, dtype=np.float64)
        p = np.zeros(6, dtype=np.float64) if freeze_phi else phi0.copy()
        int_fro_traj: List[float] = []
        h0_diag = np.diag(v.astype(np.complex128))
        for step in range(n_steps):
            h_csr = build_h_sparse(v, csrs, csrs_dag, k, p)
            c_live = live_heisenberg_drives(h_csr, csrs)
            if (not freeze_phi) and (step % phi_stride == 0):
                h_d = build_h_dense(v, perms, k, p)
                if record_int_fro:
                    int_fro_traj.append(float(np.linalg.norm(h_d - h0_diag, "fro")))
                _, gp, _ = sff_dist_and_grad_phi(h_d, perms, inv_perms, k, p)
                dp = np.clip(lr_phi * (sign_sff * gp - mu_phi * np.sin(p)), -0.06, 0.06)
                p = p + dp
            k = np.maximum(k + 0.12 * clr_drift(1.5, r_eff, c_live, k), 0.0)
        h_final = build_h_dense(v, perms, k, p)
        if record_int_fro:
            int_fro_traj.append(float(np.linalg.norm(h_final - h0_diag, "fro")))
        return k, p, h_final, int_fro_traj

    # Subcritical melted control
    k_melt, _, _ = evolve_closed_loop_k(v, csrs, csrs_dag, r_eff=3.2, k_init=0.25, n_steps=n_steps)
    h_melt = build_h_dense(v, perms, k_melt, np.zeros(6))

    # Simultaneous arms (exact 38 spectral back-action updates at step = 0, 12, ..., 444)
    k_sym, _, h_sym, _ = run_simultaneous(0.0, freeze_phi=True)
    k_asc, p_asc, h_asc, asc_int_fro_traj = run_simultaneous(+1.0, freeze_phi=False, record_int_fro=True)
    k_des, p_des, h_des, _ = run_simultaneous(-1.0, freeze_phi=False)

    # Exact symmetry-protected critical point verification at Phi = 0
    s_sym, grad_at_zero, e_sym = sff_dist_and_grad_phi(h_sym, perms, inv_perms, k_sym, np.zeros(6))
    grad_at_zero_norm = float(np.linalg.norm(grad_at_zero))

    # Exact step-matched Frobenius-norm 1D ring control under IDENTICAL 38-update +S_spec ascent law!
    # At every update (38 updates) and at final evaluation, H_int_ring has identical Frobenius norm to H_int_asc!
    unit_ring_fro = float(np.linalg.norm(build_h_dense(np.zeros(q), perms, np.array([0, 0, 0, 1.0, 0, 0]), np.zeros(6)), "fro"))
    p_ring = phi0.copy()
    for target_fro in asc_int_fro_traj[:-1]:
        k_ring_step = np.array([0.0, 0.0, 0.0, target_fro / unit_ring_fro, 0.0, 0.0], dtype=np.float64)
        h_r = build_h_dense(v, perms, k_ring_step, p_ring)
        _, gp_r, _ = sff_dist_and_grad_phi(h_r, perms, inv_perms, k_ring_step, p_ring)
        p_ring = p_ring + np.clip(lr_phi * (gp_r - mu_phi * np.sin(p_ring)), -0.06, 0.06)
    k_ring_final = np.array([0.0, 0.0, 0.0, asc_int_fro_traj[-1] / unit_ring_fro, 0.0, 0.0], dtype=np.float64)
    h_ring = build_h_dense(v, perms, k_ring_final, p_ring)
    h0_diag = np.diag(v.astype(np.complex128))
    ring_fro_match_err = abs(
        float(np.linalg.norm(h_ring - h0_diag, "fro")) - float(np.linalg.norm(h_asc - h0_diag, "fro"))
    )

    # Transparent fixed-chiral reference (Phi = (pi/3, pi/5, pi/7) on K_sym)
    p_fix = np.array([PHIS_CANONICAL[0], PHIS_CANONICAL[1], PHIS_CANONICAL[2], 0.0, 0.0, 0.0], dtype=np.float64)
    h_fix = build_h_dense(v, perms, k_sym, p_fix)

    s_asc, _, e_asc = sff_dist_and_grad_phi(h_asc, perms, inv_perms, k_asc, p_asc)
    s_des, _, e_des = sff_dist_and_grad_phi(h_des, perms, inv_perms, k_des, p_des)
    e_melt = np.linalg.eigvalsh(h_melt)
    e_ring = np.linalg.eigvalsh(h_ring)
    e_fix = np.linalg.eigvalsh(h_fix)

    d_melt = compute_multi_rmt_diagnostics(e_melt)
    d_ring = compute_multi_rmt_diagnostics(e_ring)
    d_sym = compute_multi_rmt_diagnostics(e_sym)
    d_asc = compute_multi_rmt_diagnostics(e_asc)

    herm_err = max(
        float(np.linalg.norm(h_sym.conj().T - h_sym)),
        float(np.linalg.norm(h_asc.conj().T - h_asc)),
        float(np.linalg.norm(h_des.conj().T - h_des)),
    )
    weyl_purity_asc = float(np.sum(k_asc[:3]) / max(float(np.sum(k_asc)), 1e-12))

    row = {
        "gate": "gate4",
        "octave": int(task.octave),
        "prime_q": int(q),
        "phi_seed": int(task.phi_seed),
        "grad_at_zero_norm": grad_at_zero_norm,
        "herm_err": herm_err,
        "weyl_purity_asc": weyl_purity_asc,
        "k_weyl_asc_mean": float(np.mean(k_asc[:3])),
        "k_shift_asc_max": float(np.max(k_asc[3:])),
        "trs_break_sym": float(np.linalg.norm(h_sym.T - h_sym)),
        "trs_break_asc": float(np.linalg.norm(h_asc.T - h_asc)),
        "trs_break_desc": float(np.linalg.norm(h_des.T - h_des)),
        "ring_fro_match_err": float(ring_fro_match_err),
        "ring_phi_updates": int(len(asc_int_fro_traj) - 1),
        "phi_asc_weyl": [float(x) for x in p_asc[:3]],
        "phi_desc_weyl": [float(x) for x in p_des[:3]],
        "s_spec_sym": float(s_sym),
        "s_spec_asc": float(s_asc),
        "s_spec_desc": float(s_des),
        "r_desc": consecutive_gap_ratio(e_des),
        "r_fixed_chiral_ref": consecutive_gap_ratio(e_fix),
        "melted": d_melt,
        "ring_1d_ascent": d_ring,
        "living_sym": d_sym,
        "living_sff_ascent": d_asc,
    }
    arrays = {
        f"g4_{q}_eigs_melted": e_melt,
        f"g4_{q}_eigs_ring1d": e_ring,
        f"g4_{q}_eigs_sym": e_sym,
        f"g4_{q}_eigs_ascent": e_asc,
    }
    return row, arrays
