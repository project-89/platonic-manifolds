"""Pure-physics coupled-oscillator engines for Experiment R-J20 (The Opposite World).

Zero neural networks, zero backpropagation, zero training:
  1. Exact 18-stage Gauss continued fraction for R_U1(K) = I_1(K)/I_0(K) and exact Foundation
     clrCost(r, K) quadrature for Free Coherence Capital auditing.
  2. Autonomous Degree-Balanced U(1) CliffordCLR (Theorems 2-4): first-order split-step Euler
     for production runs plus independent unsplit RK2 (Heun) integrator for Gate 1 verification.
  3. Autonomous Riemannian SO(D) CliffordMotherPrimitive + CliffordCLR (Theorems 5-9): Cayley-
     retracted tangent-projected SO(D) flow + CLR for production runs plus independent unsplit
     Cayley-RK2 integrator for Gate 1 Free-Capital ascent & convergence verification.
  4. Exact DC effective conductance solver, active triangle/degree analyzer, static spectral
     Connection Laplacian synchronization baseline, threshold-free AUROC & oracle-best F1.
"""
from __future__ import annotations

import itertools
import math
import numpy as np
from scipy import sparse
from scipy.sparse.linalg import eigsh, spsolve
from scipy.special import ive

from .worlds import (
    K_FLOOR,
    R_EFF,
    rand_so_batch,
)


# ==============================================================================
# 1. Exact Bessel R_U1, Equilibrium K*, and Foundation clrCost Free Capital
# ==============================================================================

def R_u1_cf(K: np.ndarray | float) -> np.ndarray | float:
    """18-stage Gauss continued fraction for R_U1(K) = I_1(K) / I_0(K) on K >= 0."""
    scalar = np.ndim(K) == 0
    x = np.asarray(K, dtype=np.float64)
    # Use continued fraction for small/moderate K, exact ratio for large K
    out = np.zeros_like(x)
    pos = x > 0.0
    if np.any(pos):
        xp = x[pos]
        # I_1(x)/I_0(x) = x / (2 + x^2 / (4 + x^2 / (6 + ...)))
        # Exact bottom-up 18-stage Gauss CF (accurate to <= 1e-15 on [0, 6])
        cf = np.zeros_like(xp)
        x2 = xp * xp
        for n in range(18, 0, -1):
            cf = x2 / (2.0 * n + 2.0 + cf)
        val = xp / (2.0 + cf)
        # Switch smoothly for very large K > 6 where scipy ive ratio is exact to 1e-16
        big = xp > 6.0
        if np.any(big):
            xb = xp[big]
            val[big] = ive(1, xb) / np.maximum(ive(0, xb), 1e-300)
        out[pos] = val
    return float(out) if scalar else out


def solve_K_star(r_eff: float = R_EFF) -> float:
    """Unique positive equilibrium K* solving R_U1(K*) = 2 K* / r_eff (r_eff > 4)."""
    lo, hi = 1e-4, 10.0
    for _ in range(120):
        mid = 0.5 * (lo + hi)
        if R_u1_cf(mid) - 2.0 * mid / r_eff > 0.0:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


K_STAR = solve_K_star(R_EFF)

# 24-point Gauss-Legendre nodes/weights on [-1, 1] for exact clrCost(r, k) = integral_1^k 2s/(r R_0(s)) ds
_GL_X, _GL_W = np.polynomial.legendre.leggauss(24)


def clr_cost(K: np.ndarray | float, r_eff: float = R_EFF) -> np.ndarray | float:
    """Exact Foundation structure cost U(k) = integral_1^k 2s / (r * R_0(s)) ds for k > 0."""
    scalar = np.ndim(K) == 0
    k = np.maximum(np.asarray(K, dtype=np.float64), K_FLOOR)
    # Split integral on log-scale s = exp(u) from u=0 to u=ln(k): ds = s du -> integrand 2 s^2 / (r R_0(s))
    # Smooth everywhere including tiny k ~ 1e-12 since s / R_0(s) -> 2 smoothly!
    ln_k = np.log(k)
    half = 0.5 * ln_k[..., None]
    u = half * (_GL_X + 1.0)
    s = np.exp(u)
    # slope(s) * s = (2 s / (r R_0(s))) * s = (2 / r) * s * (s / R_0(s))
    # For tiny s < 1e-6, s / R_0(s) = 2 + s^2 / 4 - s^4 / 96 (exact Taylor avoiding 0/0)
    r0 = R_u1_cf(s)
    ratio = np.where(s < 1e-6, 2.0 + 0.25 * s * s, s / np.maximum(r0, 1e-300))
    integrand = (2.0 / r_eff) * s * ratio
    res = np.sum(integrand * _GL_W, axis=-1) * (0.5 * ln_k)
    return float(res) if scalar else res


def clr_drift(K: np.ndarray, c: np.ndarray, eta_K: float, r_eff: float = R_EFF) -> np.ndarray:
    """Foundation.CLR bond drift: K_dot = eta_K * (c * R_U1(K) - 2 K / r_eff)."""
    return eta_K * (c * R_u1_cf(K) - 2.0 * K / r_eff)


# ==============================================================================
# 2. Degree-Balanced U(1) CliffordCLR (Theorems 2-4)
# ==============================================================================

def deg_balanced_free_capital(
    src: np.ndarray,
    dst: np.ndarray,
    d: np.ndarray,
    gamma: float,
    phi: np.ndarray,
    K: np.ndarray,
    r_eff: float = R_EFF,
) -> float:
    """Exact Degree-Balanced Free Coherence Capital F_bal(phi, K) from Theorem 2."""
    c_e = np.cos(phi[src] - phi[dst])
    f_base = float(np.sum(K * c_e - clr_cost(K, r_eff)))
    if gamma == 0.0:
        return f_base
    vol = float(np.sum(d))
    sx = float(np.dot(d, np.cos(phi)))
    sy = float(np.dot(d, np.sin(phi)))
    return f_base - (gamma / (2.0 * vol)) * (sx * sx + sy * sy)


def deg_balanced_rhs(
    src: np.ndarray,
    dst: np.ndarray,
    d: np.ndarray,
    gamma: float,
    phi: np.ndarray,
    K: np.ndarray,
    eta_th: float,
    eta_K: float,
    r_eff: float = R_EFF,
) -> tuple[np.ndarray, np.ndarray, float]:
    """Exact autonomous ODE RHS (dphi/dt, dK/dt, exact instantaneous dF_bal/dt)."""
    N = len(phi)
    dphi = phi[src] - phi[dst]
    s = K * np.sin(dphi)
    grad = np.zeros(N, dtype=np.float64)
    np.add.at(grad, src, s)
    np.add.at(grad, dst, -s)
    if gamma != 0.0:
        vol = float(np.sum(d))
        cp = np.cos(phi)
        sp = np.sin(phi)
        sx = float(np.dot(d, cp))
        sy = float(np.dot(d, sp))
        grad += (gamma / vol) * d * (cp * sy - sp * sx)
    phi_dot = -eta_th * grad
    c_e = np.cos(dphi)
    r0 = R_u1_cf(K)
    k_dot = eta_K * (c_e * r0 - 2.0 * K / r_eff)
    # Exact dissipation rate from Theorem 2:
    # dF/dt = eta_th * ||grad||^2 + sum_e eta_K * R0(K_e) * (2 K_e / (r R0(K_e)) - c_e)^2
    slope = np.where(K < 1e-6, (4.0 / r_eff) + K * K / (2.0 * r_eff), 2.0 * K / (r_eff * np.maximum(r0, 1e-300)))
    dF_dt = float(eta_th * np.sum(grad * grad) + np.sum(eta_K * r0 * (slope - c_e) ** 2))
    return phi_dot, k_dot, dF_dt


def evolve_deg_balanced_rk2(
    src: np.ndarray,
    dst: np.ndarray,
    N: int,
    phi0: np.ndarray,
    K0: np.ndarray,
    gamma: float,
    T: float,
    dt: float,
    eta_th: float,
    eta_K: float,
    r_eff: float = R_EFF,
) -> dict:
    """Unsplit 2nd-order Heun RK2 integrator for Gate 1 exact Free-Capital balance & order check."""
    d = np.bincount(np.concatenate([src, dst]), minlength=N).astype(np.float64)
    phi = phi0.astype(np.float64).copy()
    K = K0.astype(np.float64).copy()
    n_steps = int(round(T / dt))
    F_prev = deg_balanced_free_capital(src, dst, d, gamma, phi, K, r_eff)
    F0 = F_prev
    int_dF = 0.0
    mono_viol = 0

    for _ in range(n_steps):
        p1, k1, r1 = deg_balanced_rhs(src, dst, d, gamma, phi, K, eta_th, eta_K, r_eff)
        phi_mid = phi + dt * p1
        K_mid = np.maximum(K + dt * k1, K_FLOOR)
        p2, k2, r2 = deg_balanced_rhs(src, dst, d, gamma, phi_mid, K_mid, eta_th, eta_K, r_eff)
        phi = phi + 0.5 * dt * (p1 + p2)
        K = np.maximum(K + 0.5 * dt * (k1 + k2), K_FLOOR)
        int_dF += 0.5 * dt * (r1 + r2)
        F_now = deg_balanced_free_capital(src, dst, d, gamma, phi, K, r_eff)
        if F_now < F_prev - 1e-11:
            mono_viol += 1
        F_prev = F_now

    dF_actual = F_prev - F0
    bal_err = abs(dF_actual - int_dF) / max(abs(dF_actual), 1.0)
    return {
        "phi": phi,
        "K": K,
        "F0": F0,
        "F1": F_prev,
        "dF": dF_actual,
        "int_dF": int_dF,
        "bal_err": float(bal_err),
        "mono_violations": int(mono_viol),
    }


def evolve_deg_balanced_split_euler(
    src: np.ndarray,
    dst: np.ndarray,
    N: int,
    phi0: np.ndarray,
    K0: np.ndarray,
    gamma: float,
    living: bool,
    T: float,
    dt: float,
    eta_th: float,
    eta_K: float,
    substeps: int = 4,
    r_eff: float = R_EFF,
) -> dict:
    """First-order split-step Euler integrator for Gate 2 production runs."""
    d = np.bincount(np.concatenate([src, dst]), minlength=N).astype(np.float64)
    vol = float(np.sum(d))
    phi = phi0.astype(np.float64).copy()
    K = K0.astype(np.float64).copy()
    F0 = deg_balanced_free_capital(src, dst, d, gamma, phi, K, r_eff)

    n_steps = int(round(T / dt))
    dt_sub = dt / substeps
    for _ in range(n_steps):
        for _s in range(substeps):
            dphi = phi[src] - phi[dst]
            s = K * np.sin(dphi)
            grad = np.zeros(N, dtype=np.float64)
            np.add.at(grad, src, s)
            np.add.at(grad, dst, -s)
            if gamma != 0.0:
                cp = np.cos(phi)
                sp = np.sin(phi)
                sx = float(np.dot(d, cp))
                sy = float(np.dot(d, sp))
                grad += (gamma / vol) * d * (cp * sy - sp * sx)
            phi -= eta_th * dt_sub * grad
        if living:
            c_e = np.cos(phi[src] - phi[dst])
            K = np.maximum(K + dt * clr_drift(K, c_e, eta_K, r_eff), K_FLOOR)

    F1 = deg_balanced_free_capital(src, dst, d, gamma, phi, K, r_eff)
    mag = float(math.hypot(float(np.dot(d, np.cos(phi))), float(np.dot(d, np.sin(phi)))) / vol)
    return {"phi": phi, "K": K, "F0": F0, "F1": F1, "dF": F1 - F0, "mag": mag}


# ==============================================================================
# 3. Non-Abelian SO(D) CliffordMotherPrimitive + CliffordCLR (Theorems 5-9)
# ==============================================================================

def mat_alignments(src: np.ndarray, dst: np.ndarray, R: np.ndarray, U: np.ndarray) -> np.ndarray:
    """Normalized Mother-Primitive alignment c_e = (1/D) Tr(U_src^T R_e U_dst)."""
    D = U.shape[1]
    RU_dst = R @ U[dst]
    return (1.0 / D) * np.einsum("eab,eab->e", U[src], RU_dst)


def mat_free_capital(
    src: np.ndarray,
    dst: np.ndarray,
    R: np.ndarray,
    U: np.ndarray,
    K: np.ndarray,
    r_eff: float = R_EFF,
) -> float:
    """Exact real SO(D) Mother-Primitive Free Coherence Capital from Theorem 5."""
    c_e = mat_alignments(src, dst, R, U)
    return float(np.sum(K * c_e - clr_cost(K, r_eff)))


def mat_rhs_and_dissipation(
    src: np.ndarray,
    dst: np.ndarray,
    R: np.ndarray,
    R_T: np.ndarray,
    U: np.ndarray,
    K: np.ndarray,
    eta_U: float,
    eta_K: float,
    r_eff: float = R_EFF,
) -> tuple[np.ndarray, np.ndarray, float]:
    """Exact skew velocity Omega_i = skew(U_i^T G_i), bond drift dK/dt, and Theorem-5 dF/dt."""
    N, D, _ = U.shape
    inv_D = 1.0 / D
    RU_dst = R @ U[dst]
    RtU_src = R_T @ U[src]
    G = np.zeros((N, D, D), dtype=np.float64)
    np.add.at(G, src, (K * inv_D)[:, None, None] * RU_dst)
    np.add.at(G, dst, (K * inv_D)[:, None, None] * RtU_src)

    M_mat = np.swapaxes(U, 1, 2) @ G
    Omega = 0.5 * (M_mat - np.swapaxes(M_mat, 1, 2))
    c_e = inv_D * np.einsum("eab,eab->e", U[src], RU_dst)
    r0 = R_u1_cf(K)
    k_dot = eta_K * (c_e * r0 - 2.0 * K / r_eff)
    slope = np.where(K < 1e-6, (4.0 / r_eff) + K * K / (2.0 * r_eff), 2.0 * K / (r_eff * np.maximum(r0, 1e-300)))
    dF_dt = float(eta_U * np.sum(Omega * Omega) + np.sum(eta_K * r0 * (slope - c_e) ** 2))
    return Omega, k_dot, dF_dt


def cayley_step_batch(U: np.ndarray, Omega: np.ndarray, h: float, I_D: np.ndarray) -> np.ndarray:
    """Exact SO(D)-preserving Cayley retraction U_new = U @ (I - (h/2) Omega)^{-1} (I + (h/2) Omega)."""
    Q = np.linalg.solve(I_D - 0.5 * h * Omega, I_D + 0.5 * h * Omega)
    return U @ Q


def evolve_so_rk2(
    src: np.ndarray,
    dst: np.ndarray,
    R: np.ndarray,
    U0: np.ndarray,
    K0: np.ndarray,
    T: float,
    dt: float,
    eta_U: float,
    eta_K: float,
    r_eff: float = R_EFF,
) -> dict:
    """Unsplit 2nd-order Cayley-RK2 integrator on SO(D) x R_+^M for Gate 1 exact ascent verification."""
    D = U0.shape[1]
    I_D = np.eye(D, dtype=np.float64)[None, :, :]
    R_T = np.swapaxes(R, 1, 2)
    U = U0.astype(np.float64).copy()
    K = K0.astype(np.float64).copy()
    n_steps = int(round(T / dt))

    F_prev = mat_free_capital(src, dst, R, U, K, r_eff)
    F0 = F_prev
    int_dF = 0.0
    mono_viol = 0
    max_orth_err = 0.0

    for _ in range(n_steps):
        Om1, k1, r1 = mat_rhs_and_dissipation(src, dst, R, R_T, U, K, eta_U, eta_K, r_eff)
        U_mid = cayley_step_batch(U, Om1, dt * eta_U, I_D)
        K_mid = np.maximum(K + dt * k1, K_FLOOR)
        Om2, k2, r2 = mat_rhs_and_dissipation(src, dst, R, R_T, U_mid, K_mid, eta_U, eta_K, r_eff)
        # Lie-group Heun midpoint velocity 0.5*(Om1 + Om2)
        U = cayley_step_batch(U, 0.5 * (Om1 + Om2), dt * eta_U, I_D)
        K = np.maximum(K + 0.5 * dt * (k1 + k2), K_FLOOR)
        int_dF += 0.5 * dt * (r1 + r2)
        F_now = mat_free_capital(src, dst, R, U, K, r_eff)
        if F_now < F_prev - 1e-11:
            mono_viol += 1
        F_prev = F_now
        orth_err = float(np.max(np.abs(np.swapaxes(U, 1, 2) @ U - I_D)))
        if orth_err > max_orth_err:
            max_orth_err = orth_err

    dF_actual = F_prev - F0
    bal_err = abs(dF_actual - int_dF) / max(abs(dF_actual), 1.0)
    return {
        "U": U,
        "K": K,
        "F0": F0,
        "F1": F_prev,
        "dF": dF_actual,
        "int_dF": int_dF,
        "bal_err": float(bal_err),
        "mono_violations": int(mono_viol),
        "max_orth_err": float(max_orth_err),
    }


def evolve_so_cayley_euler(
    src: np.ndarray,
    dst: np.ndarray,
    R: np.ndarray,
    U0: np.ndarray,
    K0: np.ndarray,
    living: bool,
    T: float,
    dt: float,
    eta_U: float,
    eta_K: float,
    r_eff: float = R_EFF,
) -> dict:
    """First-order Cayley-Euler integrator for Gates 3 & 4 production runs."""
    N, D, _ = U0.shape
    inv_D = 1.0 / D
    I_D = np.eye(D, dtype=np.float64)[None, :, :]
    R_T = np.swapaxes(R, 1, 2)
    U = U0.astype(np.float64).copy()
    K = K0.astype(np.float64).copy()
    F0 = mat_free_capital(src, dst, R, U, K, r_eff)

    n_steps = int(round(T / dt))
    h = dt * eta_U
    for _ in range(n_steps):
        RU_dst = R @ U[dst]
        RtU_src = R_T @ U[src]
        G = np.zeros((N, D, D), dtype=np.float64)
        np.add.at(G, src, (K * inv_D)[:, None, None] * RU_dst)
        np.add.at(G, dst, (K * inv_D)[:, None, None] * RtU_src)

        M_mat = np.swapaxes(U, 1, 2) @ G
        Omega = 0.5 * (M_mat - np.swapaxes(M_mat, 1, 2))
        U = cayley_step_batch(U, Omega, h, I_D)

        if living:
            RU_dst_new = R @ U[dst]
            c_e = inv_D * np.einsum("eab,eab->e", U[src], RU_dst_new)
            K = np.maximum(K + dt * clr_drift(K, c_e, eta_K, r_eff), K_FLOOR)

    c_final = mat_alignments(src, dst, R, U)
    F1 = float(np.sum(K * c_final - clr_cost(K, r_eff)))
    orth_err = float(np.max(np.abs(np.swapaxes(U, 1, 2) @ U - I_D)))
    return {
        "U": U,
        "K": K,
        "c_final": c_final,
        "F0": F0,
        "F1": F1,
        "dF": F1 - F0,
        "orth_err": orth_err,
    }


def polar_so_retract(M: np.ndarray) -> np.ndarray:
    """Nearest orthogonal matrix via SVD (used for static spectral baseline rounding)."""
    U, _, Vt = np.linalg.svd(M)
    return U @ Vt


def _connection_adjacency(
    src: np.ndarray,
    dst: np.ndarray,
    R: np.ndarray,
    N: int,
    D: int,
) -> sparse.csr_matrix:
    """Build symmetric N*D x N*D Connection-Laplacian block adjacency matrix A_conn."""
    ii, jj = np.meshgrid(np.arange(D), np.arange(D), indexing="ij")
    ii = ii.ravel()
    jj = jj.ravel()
    row_f = (src[:, None] * D + ii[None, :]).ravel()
    col_f = (dst[:, None] * D + jj[None, :]).ravel()
    val_f = R.reshape(-1)
    rows = np.concatenate([row_f, col_f])
    cols = np.concatenate([col_f, row_f])
    vals = np.concatenate([val_f, val_f])
    return sparse.coo_matrix((vals, (rows, cols)), shape=(N * D, N * D)).tocsr()


def static_spectral_sync_so(
    src: np.ndarray,
    dst: np.ndarray,
    R: np.ndarray,
    N: int,
    D: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Static polar-rounded top-D Connection-Laplacian synchronization baseline (deterministic v0)."""
    A_conn = _connection_adjacency(src, dst, R, N, D)
    v0 = np.sin(np.arange(1, N * D + 1, dtype=np.float64) * 1.618033988749895)
    _, vecs = eigsh(A_conn, k=D, which="LA", tol=1e-7, v0=v0)
    U_hat = polar_so_retract(vecs.reshape(N, D, D))
    c_e = mat_alignments(src, dst, R, U_hat)
    return U_hat, c_e


def static_spectral_baselines_so(
    src: np.ndarray,
    dst: np.ndarray,
    R: np.ndarray,
    N: int,
    D: int,
    proj_ranks: tuple[int, ...] = (8, 16, 32),
) -> dict[str, np.ndarray]:
    """Compute polar-rounded top-D sync AND unrounded row-normalized projector scores for ranks D, 2D, 4D."""
    A_conn = _connection_adjacency(src, dst, R, N, D)
    v0 = np.sin(np.arange(1, N * D + 1, dtype=np.float64) * 1.618033988749895)
    kmax = max(max(proj_ranks), D)
    vals, vecs = eigsh(A_conn, k=kmax, which="LA", tol=1e-7, v0=v0)
    order = np.argsort(vals)[::-1]
    vecs = vecs[:, order]

    # Polar-rounded top-D synchronization baseline
    U_hat = polar_so_retract(vecs[:, :D].reshape(N, D, D))
    out: dict[str, np.ndarray] = {"polar_D": mat_alignments(src, dst, R, U_hat)}

    # Stronger unrounded row-normalized spectral projector baselines: Tr(R_e^T V_i V_j^T) / (||V_i||_F ||V_j||_F)
    for r in proj_ranks:
        V = vecs[:, :r].reshape(N, D, r)
        norms = np.linalg.norm(V, axis=(1, 2), keepdims=True)
        Vn = V / np.maximum(norms, 1e-15)
        RV = R @ Vn[dst]
        out[f"proj_{r}"] = np.einsum("eab,eab->e", Vn[src], RV)
    return out


def triangle_holonomy_baseline(
    src: np.ndarray,
    dst: np.ndarray,
    R: np.ndarray,
    N: int,
    D: int,
) -> np.ndarray:
    """One-pass static local 3-cycle consistency score: max_{w in N(u) cap N(v)} (1/D) Tr(R_{uv}^T R_{uw} R_{wv})."""
    adj: list[dict[int, np.ndarray]] = [{} for _ in range(N)]
    for idx in range(len(src)):
        u, v = int(src[idx]), int(dst[idx])
        adj[u][v] = R[idx]
        adj[v][u] = R[idx].T
    scores = np.full(len(src), -1.0, dtype=np.float64)
    inv_D = 1.0 / D
    for idx in range(len(src)):
        u, v = int(src[idx]), int(dst[idx])
        common = adj[u].keys() & adj[v].keys()
        if not common:
            continue
        Ru = adj[u]
        Rv = adj[v]
        Ruv = R[idx]
        best = -1.0
        for w in common:
            val = inv_D * float(np.einsum("ab,ab->", Ruv, Ru[w] @ Rv[w].T))
            if val > best:
                best = val
        scores[idx] = best
    return scores


def circular_partition_accuracy(phi: np.ndarray, labels: np.ndarray) -> float:
    """Bipartition accuracy of circular U(1) phases projected onto their centered 2D principal axis."""
    pts = np.stack([np.cos(phi), np.sin(phi)], axis=1)
    pts -= np.mean(pts, axis=0, keepdims=True)
    cov = pts.T @ pts
    _, vecs = np.linalg.eigh(cov)
    proj = pts @ vecs[:, 1]
    return partition_accuracy(proj, labels)


# ==============================================================================
# 4. Exact Spectral, Conductance, Topological & Classification Readouts
# ==============================================================================

def spectral_readouts_exact(
    src: np.ndarray,
    dst: np.ndarray,
    N: int,
    k_weights: np.ndarray | None = None,
) -> tuple[float, np.ndarray, float, np.ndarray]:
    """Deterministic dense eigh for N <= 512: returns (lam2_L, fvec_L, lam2_Lsym, fvec_Lsym)."""
    if k_weights is None:
        k_weights = np.ones(len(src), dtype=np.float64)
    A = np.zeros((N, N), dtype=np.float64)
    A[src, dst] = k_weights
    A[dst, src] = k_weights
    deg = np.sum(A, axis=1)
    L = np.diag(deg) - A
    vals_L, vecs_L = np.linalg.eigh(L)
    inv_sqrt = np.where(deg > 1e-15, 1.0 / np.sqrt(np.maximum(deg, 1e-15)), 0.0)
    Lsym = np.eye(N) - (inv_sqrt[:, None] * A) * inv_sqrt[None, :]
    vals_S, vecs_S = np.linalg.eigh(Lsym)
    return float(vals_L[1]), vecs_L[:, 1], float(vals_S[1]), inv_sqrt * vecs_S[:, 1]


def partition_accuracy(scores: np.ndarray, labels: np.ndarray) -> float:
    """Median-split balanced bipartition accuracy (sign-invariant)."""
    med = float(np.median(scores))
    pred = (scores >= med).astype(np.int64)
    acc = float(np.mean(pred == labels))
    return max(acc, 1.0 - acc)


def effective_conductance(
    src: np.ndarray,
    dst: np.ndarray,
    K: np.ndarray,
    N: int,
    left_pins: np.ndarray,
    right_pins: np.ndarray,
) -> float:
    """Exact DC effective conductance between Left pins (V=0) and Right pins (V=1)."""
    A = sparse.coo_matrix(
        (np.concatenate([K, K]), (np.concatenate([src, dst]), np.concatenate([dst, src]))),
        shape=(N, N),
    ).tocsr()
    deg = np.asarray(A.sum(axis=1)).ravel()
    Lmat = sparse.diags(deg) - A
    pin_mask = np.zeros(N, dtype=bool)
    pin_mask[left_pins] = True
    pin_mask[right_pins] = True
    interior = np.where(~pin_mask)[0]
    v = np.zeros(N, dtype=np.float64)
    v[right_pins] = 1.0
    rhs = -Lmat[interior, :][:, right_pins] @ np.ones(len(right_pins), dtype=np.float64)
    Lii = Lmat[interior, :][:, interior]
    v_int = spsolve(Lii + 1e-18 * sparse.eye(len(interior), format="csr"), rhs)
    v[interior] = v_int
    return float(np.sum(K * (v[src] - v[dst]) ** 2))


def active_topology_stats(
    src: np.ndarray,
    dst: np.ndarray,
    K_rel: np.ndarray,
    N: int,
    thr: float = 0.5,
) -> tuple[int, float, int]:
    """Count active edges (K/K* > thr), mean active degree, and active coherent triangles."""
    active = K_rel > thr
    sa = src[active]
    da = dst[active]
    n_act = int(np.sum(active))
    mean_deg = float(2.0 * n_act / N)
    adj = np.zeros((N, N), dtype=np.float64)
    adj[sa, da] = 1.0
    adj[da, sa] = 1.0
    A2 = adj @ adj
    n_tri = int(round(float(np.sum(A2 * adj) / 6.0)))
    return n_act, mean_deg, n_tri


def compute_auroc(scores: np.ndarray, labels: np.ndarray) -> float:
    """Exact tie-averaged Mann-Whitney AUROC."""
    pos_mask = labels == 1
    n_pos = int(np.sum(pos_mask))
    n_neg = int(len(labels) - n_pos)
    if n_pos == 0 or n_neg == 0:
        return 0.5
    order = np.argsort(scores, kind="mergesort")
    ranks = np.empty(len(scores), dtype=np.float64)
    ranks[order] = np.arange(1, len(scores) + 1, dtype=np.float64)
    s_sorted = scores[order]
    n = len(scores)
    i = 0
    while i < n:
        j = i + 1
        while j < n and s_sorted[j] == s_sorted[i]:
            j += 1
        if j - i > 1:
            ranks[order[i:j]] = 0.5 * (i + 1 + j)
        i = j
    sum_pos = float(np.sum(ranks[pos_mask]))
    return float((sum_pos - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg))


def fixed_threshold_f1(pred_mask: np.ndarray, labels: np.ndarray) -> float:
    """Binary F1 score for a fixed boolean prediction mask."""
    pos = labels == 1
    tp = int(np.sum(pred_mask & pos))
    fp = int(np.sum(pred_mask & (~pos)))
    fn = int(np.sum((~pred_mask) & pos))
    return float(2 * tp / max(2 * tp + fp + fn, 1))


def oracle_best_f1(scores: np.ndarray, labels: np.ndarray) -> float:
    """Oracle-optimal threshold F1 over ALL exact sorted cutpoints (gives baselines maximum credit)."""
    order = np.argsort(scores, kind="mergesort")[::-1]
    y = (labels[order] == 1).astype(np.int64)
    total_pos = int(np.sum(y))
    if total_pos == 0:
        return 0.0
    tp = np.cumsum(y)
    k = np.arange(1, len(y) + 1)
    # Only evaluate at boundaries where score changes (so tied scores aren't artificially split)
    s_desc = scores[order]
    is_boundary = np.empty(len(y), dtype=bool)
    is_boundary[:-1] = s_desc[:-1] != s_desc[1:]
    is_boundary[-1] = True
    f1s = (2.0 * tp[is_boundary]) / (k[is_boundary] + total_pos)
    return float(np.max(f1s))


def signed_perm_group_b3_second_moment() -> float:
    """Exact finite-group check for Theorem 7(2): E_{B_3}[((1/3) Tr W)^2] = 1/9 over all 48 elements."""
    D = 3
    total = 0.0
    count = 0
    for perm in itertools.permutations(range(D)):
        for signs in itertools.product((-1.0, 1.0), repeat=D):
            tr = sum(signs[a] for a in range(D) if perm[a] == a)
            total += (tr / D) ** 2
            count += 1
    return total / count
