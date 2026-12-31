"""Pure-physics coupled-oscillator engines & exact readouts for Experiment R-J21.

Zero neural networks, zero backpropagation, zero training:
  - Exact 18-stage Gauss CF for R_U1(K) = I_1(K)/I_0(K) and exact Foundation clrCost quadrature.
  - Strict IEEE-754 (@njit(fastmath=False, cache=False)) Riemannian SO(8) CliffordMotherPrimitive
    + Foundation.CLR engine (bit-exact under -B -O and -B, verified <= 1e-13 against direct numpy
    reference in Gate 1) with general-D numpy fallback.
  - Independent unsplit 2nd-order Cayley-RK2 integrator + direct naive reference engine for Gate 1.
  - Exact DC effective conductance solver, multi-site detached-cluster & partial-damage tracker,
    active triangle & cycle-rank (beta_1) counter, static spectral baselines
    (polar_D, proj_8/16/32/64/128), and one-pass local triangle-holonomy baseline.
"""
from __future__ import annotations

from numba import njit
import numpy as np
from scipy import sparse
from scipy.sparse.linalg import eigsh, spsolve
from scipy.special import ive

from .worlds import K_FLOOR, R_EFF


# ==============================================================================
# 1. Exact Bessel R_U1, Equilibrium K*, and Foundation clrCost
# ==============================================================================

def R_u1_cf(K: np.ndarray | float) -> np.ndarray | float:
    """18-stage Gauss continued fraction for R_U1(K) = I_1(K) / I_0(K) on K >= 0."""
    scalar = np.ndim(K) == 0
    x = np.asarray(K, dtype=np.float64)
    out = np.zeros_like(x)
    pos = x > 0.0
    if np.any(pos):
        xp = x[pos]
        cf = np.zeros_like(xp)
        x2 = xp * xp
        for n in range(18, 0, -1):
            cf = x2 / (2.0 * n + 2.0 + cf)
        val = xp / (2.0 + cf)
        big = xp > 6.0
        if np.any(big):
            xb = xp[big]
            val[big] = ive(1, xb) / np.maximum(ive(0, xb), 1e-300)
        out[pos] = val
    return float(out) if scalar else out


def solve_K_star(r_eff: float = R_EFF) -> float:
    """Unique positive resting equilibrium K* solving R_U1(K*) = 2 K* / r_eff (r_eff > 4)."""
    lo, hi = 1e-4, 10.0
    for _ in range(120):
        mid = 0.5 * (lo + hi)
        if R_u1_cf(mid) - 2.0 * mid / r_eff > 0.0:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


K_STAR = solve_K_star(R_EFF)
_GL_X, _GL_W = np.polynomial.legendre.leggauss(24)


def clr_cost(K: np.ndarray | float, r_eff: float = R_EFF) -> np.ndarray | float:
    """Exact Foundation structure cost U(k) = integral_1^k 2s / (r * R_0(s)) ds for k > 0."""
    scalar = np.ndim(K) == 0
    k = np.maximum(np.asarray(K, dtype=np.float64), K_FLOOR)
    ln_k = np.log(k)
    u = 0.5 * ln_k[..., None] * (_GL_X + 1.0)
    s = np.exp(u)
    r0 = R_u1_cf(s)
    ratio = np.where(s < 1e-6, 2.0 + 0.25 * s * s, s / np.maximum(r0, 1e-300))
    integrand = (2.0 / r_eff) * s * ratio
    res = np.sum(integrand * _GL_W, axis=-1) * (0.5 * ln_k)
    return float(res) if scalar else res


def clr_drift(K: np.ndarray, c: np.ndarray, eta_K: float, r_eff: float = R_EFF) -> np.ndarray:
    """Foundation.CLR bond drift: K_dot = eta_K * (c * R_U1(K) - 2 K / r_eff)."""
    return eta_K * (c * R_u1_cf(K) - 2.0 * K / r_eff)


# ==============================================================================
# 2. Strict IEEE-754 Numba SO(8) Kernel & Reference Integrators
# ==============================================================================

@njit(fastmath=False, cache=False)
def _r_u1_cf_scalar(x: float) -> float:
    if x <= 0.0:
        return 0.0
    x2 = x * x
    cf = 0.0
    for n in range(18, 0, -1):
        cf = x2 / (2.0 * n + 2.0 + cf)
    return x / (2.0 + cf)


@njit(fastmath=False, cache=False)
def _solve_8x8(A: np.ndarray, B: np.ndarray, Q: np.ndarray) -> None:
    """In-place Gauss-Jordan elimination with partial pivoting solving A Q = B for 8x8 matrices."""
    M = np.empty((8, 16), dtype=np.float64)
    for i in range(8):
        for j in range(8):
            M[i, j] = A[i, j]
            M[i, 8 + j] = B[i, j]
    for col in range(8):
        piv = col
        best = abs(M[col, col])
        for r in range(col + 1, 8):
            v = abs(M[r, col])
            if v > best:
                best = v
                piv = r
        if piv != col:
            for j in range(col, 16):
                tmp = M[col, j]
                M[col, j] = M[piv, j]
                M[piv, j] = tmp
        inv_p = 1.0 / M[col, col]
        for j in range(col, 16):
            M[col, j] *= inv_p
        for r in range(8):
            if r != col:
                f = M[r, col]
                if f != 0.0:
                    for j in range(col, 16):
                        M[r, j] -= f * M[col, j]
    for i in range(8):
        for j in range(8):
            Q[i, j] = M[i, 8 + j]


@njit(fastmath=False, cache=False)
def _so_step_d8_numba(
    src: np.ndarray,
    dst: np.ndarray,
    R: np.ndarray,
    R_T: np.ndarray,
    U: np.ndarray,
    K: np.ndarray,
    n_steps: int,
    dt: float,
    h: float,
    eta_K: float,
    r_eff: float,
    floor_val: float,
    living: bool,
) -> None:
    """Strict IEEE-754 Cayley-Euler SO(8)+CLR loop (bit-exact under -B -O and -B)."""
    N = U.shape[0]
    M = src.shape[0]
    inv_D = 0.125
    G = np.empty((N, 8, 8), dtype=np.float64)
    A = np.empty((8, 8), dtype=np.float64)
    B = np.empty((8, 8), dtype=np.float64)
    Q = np.empty((8, 8), dtype=np.float64)
    U_new = np.empty((8, 8), dtype=np.float64)
    M_mat = np.empty((8, 8), dtype=np.float64)
    RU = np.empty((M, 8, 8), dtype=np.float64)

    for e in range(M):
        v = dst[e]
        for a in range(8):
            s0 = s1 = s2 = s3 = s4 = s5 = s6 = s7 = 0.0
            for c in range(8):
                r = R[e, a, c]
                s0 += r * U[v, c, 0]; s1 += r * U[v, c, 1]
                s2 += r * U[v, c, 2]; s3 += r * U[v, c, 3]
                s4 += r * U[v, c, 4]; s5 += r * U[v, c, 5]
                s6 += r * U[v, c, 6]; s7 += r * U[v, c, 7]
            RU[e, a, 0] = s0; RU[e, a, 1] = s1; RU[e, a, 2] = s2; RU[e, a, 3] = s3
            RU[e, a, 4] = s4; RU[e, a, 5] = s5; RU[e, a, 6] = s6; RU[e, a, 7] = s7

    for _ in range(n_steps):
        G[:, :, :] = 0.0
        for e in range(M):
            u = src[e]
            v = dst[e]
            w = K[e] * inv_D
            for a in range(8):
                G[u, a, 0] += w * RU[e, a, 0]; G[u, a, 1] += w * RU[e, a, 1]
                G[u, a, 2] += w * RU[e, a, 2]; G[u, a, 3] += w * RU[e, a, 3]
                G[u, a, 4] += w * RU[e, a, 4]; G[u, a, 5] += w * RU[e, a, 5]
                G[u, a, 6] += w * RU[e, a, 6]; G[u, a, 7] += w * RU[e, a, 7]
                s0 = s1 = s2 = s3 = s4 = s5 = s6 = s7 = 0.0
                for c in range(8):
                    r = R_T[e, a, c]
                    s0 += r * U[u, c, 0]; s1 += r * U[u, c, 1]
                    s2 += r * U[u, c, 2]; s3 += r * U[u, c, 3]
                    s4 += r * U[u, c, 4]; s5 += r * U[u, c, 5]
                    s6 += r * U[u, c, 6]; s7 += r * U[u, c, 7]
                G[v, a, 0] += w * s0; G[v, a, 1] += w * s1
                G[v, a, 2] += w * s2; G[v, a, 3] += w * s3
                G[v, a, 4] += w * s4; G[v, a, 5] += w * s5
                G[v, a, 6] += w * s6; G[v, a, 7] += w * s7

        for i in range(N):
            for a in range(8):
                s0 = s1 = s2 = s3 = s4 = s5 = s6 = s7 = 0.0
                for c in range(8):
                    u_ca = U[i, c, a]
                    s0 += u_ca * G[i, c, 0]; s1 += u_ca * G[i, c, 1]
                    s2 += u_ca * G[i, c, 2]; s3 += u_ca * G[i, c, 3]
                    s4 += u_ca * G[i, c, 4]; s5 += u_ca * G[i, c, 5]
                    s6 += u_ca * G[i, c, 6]; s7 += u_ca * G[i, c, 7]
                M_mat[a, 0] = s0; M_mat[a, 1] = s1; M_mat[a, 2] = s2; M_mat[a, 3] = s3
                M_mat[a, 4] = s4; M_mat[a, 5] = s5; M_mat[a, 6] = s6; M_mat[a, 7] = s7
            for a in range(8):
                for b in range(8):
                    half_h_om = 0.25 * h * (M_mat[a, b] - M_mat[b, a])
                    if a == b:
                        A[a, b] = 1.0 - half_h_om; B[a, b] = 1.0 + half_h_om
                    else:
                        A[a, b] = -half_h_om; B[a, b] = half_h_om
            _solve_8x8(A, B, Q)
            for a in range(8):
                s0 = s1 = s2 = s3 = s4 = s5 = s6 = s7 = 0.0
                for c in range(8):
                    u_ac = U[i, a, c]
                    s0 += u_ac * Q[c, 0]; s1 += u_ac * Q[c, 1]
                    s2 += u_ac * Q[c, 2]; s3 += u_ac * Q[c, 3]
                    s4 += u_ac * Q[c, 4]; s5 += u_ac * Q[c, 5]
                    s6 += u_ac * Q[c, 6]; s7 += u_ac * Q[c, 7]
                U_new[a, 0] = s0; U_new[a, 1] = s1; U_new[a, 2] = s2; U_new[a, 3] = s3
                U_new[a, 4] = s4; U_new[a, 5] = s5; U_new[a, 6] = s6; U_new[a, 7] = s7
            for a in range(8):
                for b in range(8):
                    U[i, a, b] = U_new[a, b]

        for e in range(M):
            u = src[e]
            v = dst[e]
            tr = 0.0
            for a in range(8):
                s0 = s1 = s2 = s3 = s4 = s5 = s6 = s7 = 0.0
                for c in range(8):
                    r = R[e, a, c]
                    s0 += r * U[v, c, 0]; s1 += r * U[v, c, 1]
                    s2 += r * U[v, c, 2]; s3 += r * U[v, c, 3]
                    s4 += r * U[v, c, 4]; s5 += r * U[v, c, 5]
                    s6 += r * U[v, c, 6]; s7 += r * U[v, c, 7]
                RU[e, a, 0] = s0; RU[e, a, 1] = s1; RU[e, a, 2] = s2; RU[e, a, 3] = s3
                RU[e, a, 4] = s4; RU[e, a, 5] = s5; RU[e, a, 6] = s6; RU[e, a, 7] = s7
                if living:
                    tr += (
                        U[u, a, 0] * s0 + U[u, a, 1] * s1 + U[u, a, 2] * s2 + U[u, a, 3] * s3
                        + U[u, a, 4] * s4 + U[u, a, 5] * s5 + U[u, a, 6] * s6 + U[u, a, 7] * s7
                    )
            if living:
                c_e = tr * inv_D
                ke = K[e]
                r0 = _r_u1_cf_scalar(ke)
                knew = ke + dt * eta_K * (c_e * r0 - 2.0 * ke / r_eff)
                K[e] = knew if knew > floor_val else floor_val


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
    """Exact real SO(D) Mother-Primitive Free Coherence Capital."""
    c_e = mat_alignments(src, dst, R, U)
    return float(np.sum(K * c_e - clr_cost(K, r_eff)))


def cayley_step_batch(U: np.ndarray, Omega: np.ndarray, h: float, I_D: np.ndarray) -> np.ndarray:
    """Exact SO(D)-preserving Cayley retraction U_new = U @ (I - (h/2) Omega)^{-1} (I + (h/2) Omega)."""
    Q = np.linalg.solve(I_D - 0.5 * h * Omega, I_D + 0.5 * h * Omega)
    return U @ Q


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
    """Exact skew velocity Omega_i, CLR drift dK/dt, and Theorem 3(2) dissipation dF_mat/dt."""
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
    """Unsplit 2nd-order Cayley-RK2 integrator for Gate 1 post-pulse ascent & order verification."""
    D = U0.shape[1]
    I_D = np.eye(D, dtype=np.float64)[None, :, :]
    R_T = np.ascontiguousarray(np.swapaxes(R, 1, 2))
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


def evolve_so_naive_reference(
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
    """Direct np.add.at Cayley-Euler reference (used in Gate 1 to verify production kernel parity)."""
    N, D, _ = U0.shape
    inv_D = 1.0 / D
    I_D = np.eye(D, dtype=np.float64)[None, :, :]
    R_T = np.ascontiguousarray(np.swapaxes(R, 1, 2))
    U = U0.astype(np.float64).copy()
    K = K0.astype(np.float64).copy()
    h = dt * eta_U
    for _ in range(int(round(T / dt))):
        RU_dst = R @ U[dst]
        RtU_src = R_T @ U[src]
        G = np.zeros((N, D, D), dtype=np.float64)
        np.add.at(G, src, (K * inv_D)[:, None, None] * RU_dst)
        np.add.at(G, dst, (K * inv_D)[:, None, None] * RtU_src)
        M_mat = np.swapaxes(U, 1, 2) @ G
        Omega = 0.5 * (M_mat - np.swapaxes(M_mat, 1, 2))
        U = cayley_step_batch(U, Omega, h, I_D)
        RU_new = R @ U[dst]
        c_e = inv_D * np.einsum("eab,eab->e", U[src], RU_new)
        K = np.maximum(K + dt * clr_drift(K, c_e, eta_K, r_eff), K_FLOOR)
    return {"U": U, "K": K}


def evolve_so_living_pulse(
    src: np.ndarray,
    dst: np.ndarray,
    R: np.ndarray,
    U0: np.ndarray,
    K0: np.ndarray,
    T1: float,
    T2: float,
    dt: float,
    eta_U: float,
    eta_K: float,
    beta_pulse: float = 0.35,
    constant_floor: bool = False,
    living: bool = True,
    r_eff: float = R_EFF,
) -> dict:
    """Production Cayley-Euler SO(D)+CLR with optional blind uniform re-nucleation pulse.

    Uses strict IEEE-754 Numba kernel for D = 8 (verified <= 1e-13 vs direct numpy reference in
    Gate 1) and clean CSR-numpy fallback for arbitrary D != 8.
    """
    N, D, _ = U0.shape
    M = len(src)
    K_st = solve_K_star(r_eff)
    inv_D = 1.0 / D
    I_D = np.eye(D, dtype=np.float64)[None, :, :]
    R_c = np.ascontiguousarray(R, dtype=np.float64)
    R_T = np.ascontiguousarray(np.swapaxes(R_c, 1, 2), dtype=np.float64)
    src_i = np.ascontiguousarray(src, dtype=np.int64)
    dst_i = np.ascontiguousarray(dst, dtype=np.int64)

    U = np.ascontiguousarray(U0, dtype=np.float64).copy()
    K = np.ascontiguousarray(K0, dtype=np.float64).copy()
    h = dt * eta_U
    F0 = mat_free_capital(src_i, dst_i, R_c, U, K, r_eff)

    if D != 8:
        S_src = sparse.csr_matrix((np.ones(M, dtype=np.float64), (src_i, np.arange(M))), shape=(N, M))
        S_dst = sparse.csr_matrix((np.ones(M, dtype=np.float64), (dst_i, np.arange(M))), shape=(N, M))

    def run_segment(T_seg: float, floor_val: float) -> None:
        nonlocal U, K
        n_steps = int(round(T_seg / dt))
        if n_steps <= 0:
            return
        if D == 8:
            _so_step_d8_numba(src_i, dst_i, R_c, R_T, U, K, n_steps, dt, h, eta_K, r_eff, floor_val, living)
            return
        RU_dst = R_c @ U[dst_i]
        for _ in range(n_steps):
            RtU_src = R_T @ U[src_i]
            w = (K * inv_D)[:, None]
            G = (
                S_src @ (w * RU_dst.reshape(M, D * D))
                + S_dst @ (w * RtU_src.reshape(M, D * D))
            ).reshape(N, D, D)
            M_mat = np.swapaxes(U, 1, 2) @ G
            Omega = 0.5 * (M_mat - np.swapaxes(M_mat, 1, 2))
            U = cayley_step_batch(U, Omega, h, I_D)
            RU_dst = R_c @ U[dst_i]
            if living:
                c_e = inv_D * np.einsum("eab,eab->e", U[src_i], RU_dst)
                K = np.maximum(K + dt * clr_drift(K, c_e, eta_K, r_eff), floor_val)

    if constant_floor:
        run_segment(T1 + T2, beta_pulse * K_st)
        F_post_pulse = F0
    else:
        run_segment(T1, K_FLOOR)
        if T2 > 0.0:
            if living and beta_pulse > 0.0:
                K = np.maximum(K, beta_pulse * K_st)
            F_post_pulse = mat_free_capital(src_i, dst_i, R_c, U, K, r_eff)
            run_segment(T2, K_FLOOR)
        else:
            F_post_pulse = mat_free_capital(src_i, dst_i, R_c, U, K, r_eff)

    c_final = mat_alignments(src_i, dst_i, R_c, U)
    F1 = float(np.sum(K * c_final - clr_cost(K, r_eff)))
    orth_err = float(np.max(np.abs(np.swapaxes(U, 1, 2) @ U - I_D)))
    return {
        "U": U,
        "K": K,
        "c_final": c_final,
        "F0": F0,
        "F_post_pulse": F_post_pulse,
        "F1": F1,
        "dF_stage2": F1 - F_post_pulse,
        "orth_err": orth_err,
    }


# ==============================================================================
# 3. Static Spectral & Local Triangle-Holonomy Baselines
# ==============================================================================

def polar_so_retract(M: np.ndarray) -> np.ndarray:
    """Nearest orthogonal matrix via SVD."""
    U, _, Vt = np.linalg.svd(M)
    return U @ Vt


def _connection_adjacency(src: np.ndarray, dst: np.ndarray, R: np.ndarray, N: int, D: int) -> sparse.csr_matrix:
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


def static_spectral_baselines_so(
    src: np.ndarray,
    dst: np.ndarray,
    R: np.ndarray,
    N: int,
    D: int,
    proj_ranks: tuple[int, ...] = (8, 16, 32, 64, 128),
) -> dict[str, np.ndarray]:
    """Compute polar-rounded top-D sync AND unrounded row-normalized spectral projectors (8..128)."""
    A_conn = _connection_adjacency(src, dst, R, N, D)
    v0 = np.sin(np.arange(1, N * D + 1, dtype=np.float64) * 1.618033988749895)
    kmax = max(max(proj_ranks), D)
    vals, vecs = eigsh(A_conn, k=kmax, which="LA", tol=1e-7, v0=v0)
    order = np.argsort(vals)[::-1]
    vecs = vecs[:, order]

    U_hat = polar_so_retract(vecs[:, :D].reshape(N, D, D))
    out: dict[str, np.ndarray] = {"polar_D": mat_alignments(src, dst, R, U_hat)}
    for r in proj_ranks:
        V = vecs[:, :r].reshape(N, D, r)
        norms = np.linalg.norm(V, axis=(1, 2), keepdims=True)
        Vn = V / np.maximum(norms, 1e-15)
        RV = R @ Vn[dst]
        out[f"proj_{r}"] = np.einsum("eab,eab->e", Vn[src], RV)
    return out


def triangle_holonomy_baseline(src: np.ndarray, dst: np.ndarray, R: np.ndarray, N: int, D: int) -> np.ndarray:
    """One-pass static local 3-cycle consistency: max_{w in N(u) cap N(v)} (1/D) Tr(R_uv^T R_uw R_wv)."""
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


# ==============================================================================
# 4. Exact Conductance, Multi-Site Cluster Detachment & Classification Metrics
# ==============================================================================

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
) -> tuple[int, float, int, int]:
    """Count active edges (K/K* > thr), mean active degree, active triangles, and cycle rank beta_1."""
    active = K_rel > thr
    sa, da = src[active], dst[active]
    n_act = int(np.sum(active))
    mean_deg = float(2.0 * n_act / N)
    adj = np.zeros((N, N), dtype=np.float64)
    adj[sa, da] = 1.0
    adj[da, sa] = 1.0
    n_tri = int(round(float(np.sum((adj @ adj) * adj) / 6.0)))
    # Exact first Betti number beta_1 = E - N + C over the active subgraph
    nbrs: list[list[int]] = [[] for _ in range(N)]
    for u, v in zip(sa, da):
        iu, iv = int(u), int(v)
        nbrs[iu].append(iv)
        nbrs[iv].append(iu)
    seen = [False] * N
    n_comp = 0
    for i in range(N):
        if not seen[i]:
            n_comp += 1
            q = [i]
            seen[i] = True
            while q:
                cur = q.pop()
                for nb in nbrs[cur]:
                    if not seen[nb]:
                        seen[nb] = True
                        q.append(nb)
    beta_1 = int(n_act - N + n_comp)
    return n_act, mean_deg, n_tri, beta_1


def fixed_threshold_f1(K_rel: np.ndarray, labels: np.ndarray, thr: float = 0.5) -> float:
    """Non-oracle binary F1 at fixed physical survival threshold K / K* > thr."""
    pred = K_rel > thr
    pos = labels == 1
    tp = int(np.sum(pred & pos))
    fp = int(np.sum(pred & (~pos)))
    fn = int(np.sum((~pred) & pos))
    return float(2 * tp / max(2 * tp + fp + fn, 1))


def detachment_and_cluster_stats(
    src: np.ndarray,
    dst: np.ndarray,
    kind: np.ndarray,
    K_rel: np.ndarray,
    N: int,
    thr: float = 0.5,
    int_ports: np.ndarray | None = None,
) -> dict[str, int]:
    """Track single fully detached sites, multi-site detached clusters, partial damage, and interior-port detachment."""
    sheet_mask = kind == 0
    if not np.any(sheet_mask):
        return {
            "n_fully_detached": 0,
            "n_detached_clusters": 0,
            "n_detached_cluster_verts": 0,
            "max_detached_cluster_size": 0,
            "n_damaged_sheet_verts": 0,
            "n_int_port_detached": 0,
        }
    deg_true = np.bincount(np.concatenate([src[sheet_mask], dst[sheet_mask]]), minlength=N)
    alive_sheet = sheet_mask & (K_rel > thr)
    deg_alive = np.bincount(np.concatenate([src[alive_sheet], dst[alive_sheet]]), minlength=N)

    n_fully_det = int(np.sum((deg_true > 0) & (deg_alive == 0)))
    n_damaged = int(np.sum((deg_true > 0) & (deg_alive < deg_true)))

    adj: list[list[int]] = [[] for _ in range(N)]
    for u, v in zip(src[alive_sheet], dst[alive_sheet]):
        iu, iv = int(u), int(v)
        adj[iu].append(iv)
        adj[iv].append(iu)

    seen = [False] * N
    small_sizes: list[int] = []
    detached_verts: set[int] = set()
    for i in range(N):
        if not seen[i]:
            q = [i]
            seen[i] = True
            comp: list[int] = []
            while q:
                cur = q.pop()
                comp.append(cur)
                for nb in adj[cur]:
                    if not seen[nb]:
                        seen[nb] = True
                        q.append(nb)
            if len(comp) < N // 4:
                small_sizes.append(len(comp))
                detached_verts.update(comp)

    int_port_set = {int(v) for v in int_ports} if int_ports is not None else set()
    return {
        "n_fully_detached": n_fully_det,
        "n_detached_clusters": int(len(small_sizes)),
        "n_detached_cluster_verts": int(sum(small_sizes)),
        "max_detached_cluster_size": int(max(small_sizes)) if small_sizes else 0,
        "n_damaged_sheet_verts": n_damaged,
        "n_int_port_detached": int(len(int_port_set & detached_verts)),
    }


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


def oracle_best_f1(scores: np.ndarray, labels: np.ndarray) -> float:
    """Oracle-optimal threshold F1 over ALL exact sorted cutpoints (gives baselines max credit)."""
    order = np.argsort(scores, kind="mergesort")[::-1]
    y = (labels[order] == 1).astype(np.int64)
    total_pos = int(np.sum(y))
    if total_pos == 0:
        return 0.0
    tp = np.cumsum(y)
    k = np.arange(1, len(y) + 1)
    s_desc = scores[order]
    is_boundary = np.empty(len(y), dtype=bool)
    is_boundary[:-1] = s_desc[:-1] != s_desc[1:]
    is_boundary[-1] = True
    f1s = (2.0 * tp[is_boundary]) / (k[is_boundary] + total_pos)
    return float(np.max(f1s))
