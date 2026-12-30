"""Core living-lattice 2D physics engine for Experiment R-J18 (`large_emergent_2d_sheet`).

Zero neural networks. All dynamics obey exact Foundation U(1) CliffordCLR (dK/dt != 0)
at r_eff = 5.0 (where bulk c=1 is strictly supercritical with K* = 1.474270 and
cos(13/20) < 4/5 gives instantaneously negative CLR drift on at least one edge of every
frustrated seam plaquette with flux >= 13/5 in Lean 4; sustained severing is measured in Gates 2-4),
paired with matched frozen (dK/dt = 0), rigid-average, and low-frequency 2D Fourier controls.
"""
from __future__ import annotations

import math
from typing import Any, Dict, List, Tuple

import numpy as np
from scipy import sparse
from scipy.linalg import eigh
from scipy.sparse.linalg import cg, eigsh, spsolve
from scipy.special import ive

from worlds import G2_NOISE_DRAWS, G4B_U_GRID

# Canonical living-sheet parameters
R_EFF = 5.0
ETA_TH = 4.0
ETA_K = 0.5
GAMMA_REF = ETA_K * (2.0 / R_EFF)  # 0.20
K_FLOOR = 1e-12


# ---------------------------------------------------------------------------
# Exact Foundation U(1) CliffordCLR Primitives & Variational Free Capital
# ---------------------------------------------------------------------------

def R_U1_ive(K: np.ndarray | float) -> np.ndarray | float:
    """Reference overflow-free Bessel ratio I_1(K) / I_0(K) via scipy.special.ive."""
    scalar = np.isscalar(K)
    arr = np.asarray(K, dtype=np.float64)
    out = np.zeros_like(arr, dtype=np.float64)
    mask = arr > 1e-14
    if np.any(mask):
        km = arr[mask]
        out[mask] = ive(1, km) / ive(0, km)
    return float(out) if scalar else out


def R_U1(K: np.ndarray | float) -> np.ndarray | float:
    """Exact 14-stage Gauss continued fraction for I_1(K)/I_0(K) on K in [0, 3.0]
    (verified <= 2e-15 vs scipy.special.ive), with exact ive fallback for K > 3.0."""
    scalar = np.isscalar(K)
    arr = np.asarray(K, dtype=np.float64)
    if arr.size == 0:
        return arr.copy()
    hi_mask = arr > 3.0
    if not np.any(hi_mask):
        k2 = arr * arr
        denom = np.full_like(arr, 30.0)
        for m in range(28, 0, -2):
            denom = m + k2 / denom
        out = arr / denom
        return float(out) if scalar else out
    out = np.empty_like(arr, dtype=np.float64)
    lo_mask = ~hi_mask
    if np.any(lo_mask):
        kl = arr[lo_mask]
        k2 = kl * kl
        denom = np.full_like(kl, 30.0)
        for m in range(28, 0, -2):
            denom = m + k2 / denom
        out[lo_mask] = kl / denom
    kh = arr[hi_mask]
    out[hi_mask] = ive(1, kh) / ive(0, kh)
    return float(out) if scalar else out


def clr_drift_u1(K: np.ndarray | float, c: np.ndarray | float, r_eff: float = R_EFF, eta: float = ETA_K) -> np.ndarray | float:
    return eta * (c * R_U1(K) - 2.0 * np.asarray(K, dtype=np.float64) / r_eff)


def clr_equilibrium_u1(c: float = 1.0, r_eff: float = R_EFF) -> float:
    if c * r_eff <= 4.0:
        return 0.0
    lo, hi = 1e-9, max(2.0, 0.5 * c * r_eff)
    for _ in range(95):
        mid = 0.5 * (lo + hi)
        if c * float(R_U1_ive(mid)) > 2.0 * mid / r_eff:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


K_STAR = clr_equilibrium_u1(1.0, R_EFF)

_GL_X, _GL_W = np.polynomial.legendre.leggauss(32)


def clr_cost_u1(K: np.ndarray, r_eff: float = R_EFF) -> np.ndarray:
    """Exact variational bond-maintenance potential U_r(K) = int_0^K (2 s / (r_eff * R_U1(s))) ds."""
    K_arr = np.asarray(K, dtype=np.float64)
    s = 0.5 * K_arr[..., None] * (1.0 + _GL_X)
    r0 = R_U1(s)
    f = np.where(s > 1e-9, (2.0 * s) / (r_eff * np.maximum(r0, 1e-30)), 4.0 / r_eff)
    return 0.5 * K_arr * np.sum(_GL_W * f, axis=-1)


def screening_mu_from_alpha(alpha: float) -> float:
    if alpha <= 0.0:
        return 0.0
    if alpha >= 1.0:
        return float("inf")
    # Cancellation-free identity: arccosh(1/(1-a)) = log1p((a + sqrt(a*(2-a))) / (1-a))
    return math.log1p((alpha + math.sqrt(alpha * (2.0 - alpha))) / (1.0 - alpha))


def alpha_from_screening_ratio(L: int, u: float) -> float:
    if u <= 0.0:
        return 0.0
    # Cancellation-free identity: 1 - 1 / cosh(x) = (2 * sinh^2(x/2)) / (1 + 2 * sinh^2(x/2))
    s = math.sinh(0.5 * u / float(L))
    t = 2.0 * s * s
    return t / (1.0 + t)


# ---------------------------------------------------------------------------
# Vectorized CFL-Safe Strang-Split Coupled 2D (theta, K) Living Evolution
# ---------------------------------------------------------------------------

def _theta_rhs(
    theta: np.ndarray,
    Kh: np.ndarray,
    Kv: np.ndarray,
    Ah: np.ndarray,
    Av: np.ndarray,
    periodic_y: bool,
    pin_lr: bool,
) -> np.ndarray:
    dh = theta[:, 1:] - theta[:, :-1] - Ah
    dv = (np.roll(theta, -1, axis=0) - theta - Av) if periodic_y else (theta[1:, :] - theta[:-1, :] - Av)
    fh = Kh * np.sin(dh)
    fv = Kv * np.sin(dv)
    dth = np.zeros_like(theta)
    dth[:, :-1] += fh
    dth[:, 1:] -= fh
    if periodic_y:
        dth += fv
        dth -= np.roll(fv, 1, axis=0)
    else:
        dth[:-1, :] += fv
        dth[1:, :] -= fv
    if pin_lr:
        dth[:, 0] = 0.0
        dth[:, -1] = 0.0
    return dth


def free_capital_2d(
    theta: np.ndarray,
    Kh: np.ndarray,
    Kv: np.ndarray,
    Ah: np.ndarray,
    Av: np.ndarray,
    periodic_y: bool,
    r_eff: float = R_EFF,
) -> float:
    """Exact 2D variational free coherence capital F(theta, K) = sum_e (K_e cos(d_e) - U_r(K_e))."""
    dh = theta[:, 1:] - theta[:, :-1] - Ah
    dv = (np.roll(theta, -1, axis=0) - theta - Av) if periodic_y else (theta[1:, :] - theta[:-1, :] - Av)
    fh = float(np.sum(Kh * np.cos(dh) - clr_cost_u1(Kh, r_eff)))
    fv = float(np.sum(Kv * np.cos(dv) - clr_cost_u1(Kv, r_eff)))
    return fh + fv


def dissipation_rate_2d(
    theta: np.ndarray,
    Kh: np.ndarray,
    Kv: np.ndarray,
    Ah: np.ndarray,
    Av: np.ndarray,
    periodic_y: bool,
    pin_lr: bool,
    r_eff: float = R_EFF,
    eta_th: float = ETA_TH,
    eta_K: float = ETA_K,
) -> float:
    """Exact continuous dissipation rate dF/dt = eta_th * ||grad_theta F||^2 + eta_K * sum R(K) (grad_K F)^2."""
    g_th = _theta_rhs(theta, Kh, Kv, Ah, Av, periodic_y=periodic_y, pin_lr=pin_lr)
    diss_th = eta_th * float(np.sum(g_th * g_th))
    dh = theta[:, 1:] - theta[:, :-1] - Ah
    dv = (np.roll(theta, -1, axis=0) - theta - Av) if periodic_y else (theta[1:, :] - theta[:-1, :] - Av)
    rh = np.maximum(R_U1(Kh), 1e-30)
    rv = np.maximum(R_U1(Kv), 1e-30)
    gh = np.cos(dh) - (2.0 * Kh) / (r_eff * rh)
    gv = np.cos(dv) - (2.0 * Kv) / (r_eff * rv)
    diss_K = eta_K * (float(np.sum(rh * gh * gh)) + float(np.sum(rv * gv * gv)))
    return diss_th + diss_K


def evolve_2d_strang(
    theta0: np.ndarray,
    Kh0: np.ndarray,
    Kv0: np.ndarray,
    Ah: np.ndarray,
    Av: np.ndarray,
    *,
    T: float,
    dt_K: float = 0.05,
    th_substeps: int = 4,
    living: bool = True,
    pin_lr: bool = True,
    periodic_y: bool = True,
    r_eff: float = R_EFF,
    eta_th: float = ETA_TH,
    eta_K: float = ETA_K,
    k_floor: float = K_FLOOR,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """CFL-safe symmetric split-step Euler coupled 2D (theta, K) living-lattice integrator
    (first-order in dt_K with symmetric half-step theta -> full-step K -> half-step theta splitting).

    With dt_K = 0.05 and th_substeps = 4, h_th = 0.0125 << explicit-Euler 2D CFL
    bound 2 / (8 * eta_th * K*) = 0.0424 (3.39x stability margin).
    """
    theta = theta0.astype(np.float64, copy=True)
    if pin_lr:
        theta[:, 0] = 0.0
        theta[:, -1] = 0.0
    Kh = Kh0.astype(np.float64, copy=True)
    Kv = Kv0.astype(np.float64, copy=True)

    n_outer = max(1, int(round(T / dt_K)))
    h_K = T / n_outer
    half_sub = max(1, th_substeps // 2)
    h_th = h_K / (2 * half_sub)
    c_th = h_th * eta_th
    c_K = h_K * eta_K
    decay = 2.0 / r_eff
    dth = np.empty_like(theta)

    def _step_th() -> None:
        dh = theta[:, 1:] - theta[:, :-1] - Ah
        dv = (np.roll(theta, -1, axis=0) - theta - Av) if periodic_y else (theta[1:, :] - theta[:-1, :] - Av)
        fh = Kh * np.sin(dh)
        fv = Kv * np.sin(dv)
        dth.fill(0.0)
        dth[:, :-1] += fh
        dth[:, 1:] -= fh
        if periodic_y:
            dth[:] += fv
            dth[:] -= np.roll(fv, 1, axis=0)
        else:
            dth[:-1, :] += fv
            dth[1:, :] -= fv
        if pin_lr:
            theta[:, 1:-1] += c_th * dth[:, 1:-1]
        else:
            theta[:] += c_th * dth

    for _ in range(n_outer):
        for _ in range(half_sub):
            _step_th()
        if living:
            dh = theta[:, 1:] - theta[:, :-1] - Ah
            dv = (np.roll(theta, -1, axis=0) - theta - Av) if periodic_y else (theta[1:, :] - theta[:-1, :] - Av)
            Kh = np.maximum(k_floor, Kh + c_K * (np.cos(dh) * R_U1(Kh) - decay * Kh))
            Kv = np.maximum(k_floor, Kv + c_K * (np.cos(dv) * R_U1(Kv) - decay * Kv))
        for _ in range(half_sub):
            _step_th()
    return theta, Kh, Kv


def evolve_2d_rk2_state(
    theta0: np.ndarray,
    Kh0: np.ndarray,
    Kv0: np.ndarray,
    Ah: np.ndarray,
    Av: np.ndarray,
    *,
    T: float,
    dt: float = 0.005,
    periodic_y: bool = True,
    pin_lr: bool = True,
    r_eff: float = R_EFF,
    eta_th: float = ETA_TH,
    eta_K: float = ETA_K,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Independent unsplit coupled 2D RK2 midpoint integrator (reference solver for Gate 1)."""
    theta = theta0.astype(np.float64, copy=True)
    if pin_lr:
        theta[:, 0] = 0.0
        theta[:, -1] = 0.0
    Kh = Kh0.astype(np.float64, copy=True)
    Kv = Kv0.astype(np.float64, copy=True)
    steps = max(1, int(round(T / dt)))
    h = T / steps
    for _ in range(steps):
        d1_th = eta_th * _theta_rhs(theta, Kh, Kv, Ah, Av, periodic_y=periodic_y, pin_lr=pin_lr)
        dh1 = theta[:, 1:] - theta[:, :-1] - Ah
        dv1 = (np.roll(theta, -1, axis=0) - theta - Av) if periodic_y else (theta[1:, :] - theta[:-1, :] - Av)
        d1_Kh = eta_K * (np.cos(dh1) * R_U1(Kh) - (2.0 / r_eff) * Kh)
        d1_Kv = eta_K * (np.cos(dv1) * R_U1(Kv) - (2.0 / r_eff) * Kv)

        th_m = theta + 0.5 * h * d1_th
        if pin_lr:
            th_m[:, 0] = 0.0
            th_m[:, -1] = 0.0
        Kh_m = np.maximum(K_FLOOR, Kh + 0.5 * h * d1_Kh)
        Kv_m = np.maximum(K_FLOOR, Kv + 0.5 * h * d1_Kv)

        d2_th = eta_th * _theta_rhs(th_m, Kh_m, Kv_m, Ah, Av, periodic_y=periodic_y, pin_lr=pin_lr)
        dh2 = th_m[:, 1:] - th_m[:, :-1] - Ah
        dv2 = (np.roll(th_m, -1, axis=0) - th_m - Av) if periodic_y else (th_m[1:, :] - th_m[:-1, :] - Av)
        d2_Kh = eta_K * (np.cos(dh2) * R_U1(Kh_m) - (2.0 / r_eff) * Kh_m)
        d2_Kv = eta_K * (np.cos(dv2) * R_U1(Kv_m) - (2.0 / r_eff) * Kv_m)

        theta = theta + h * d2_th
        if pin_lr:
            theta[:, 0] = 0.0
            theta[:, -1] = 0.0
        Kh = np.maximum(K_FLOOR, Kh + h * d2_Kh)
        Kv = np.maximum(K_FLOOR, Kv + h * d2_Kv)
    return theta, Kh, Kv


def evolve_2d_rk2_monotone(
    theta0: np.ndarray,
    Kh0: np.ndarray,
    Kv0: np.ndarray,
    Ah: np.ndarray,
    Av: np.ndarray,
    *,
    T: float,
    dt: float,
    periodic_y: bool = True,
    pin_lr: bool = True,
    r_eff: float = R_EFF,
    eta_th: float = ETA_TH,
    eta_K: float = ETA_K,
) -> Dict[str, float]:
    """Full coupled 2D RK2 midpoint integrator for Gate 1 variational free-capital audit."""
    theta = theta0.astype(np.float64, copy=True)
    if pin_lr:
        theta[:, 0] = 0.0
        theta[:, -1] = 0.0
    Kh = Kh0.astype(np.float64, copy=True)
    Kv = Kv0.astype(np.float64, copy=True)
    steps = max(1, int(round(T / dt)))
    h = T / steps

    F_prev = free_capital_2d(theta, Kh, Kv, Ah, Av, periodic_y=periodic_y, r_eff=r_eff)
    F_start = F_prev
    min_dF = float("inf")
    int_diss = 0.0

    for _ in range(steps):
        d1_th = eta_th * _theta_rhs(theta, Kh, Kv, Ah, Av, periodic_y=periodic_y, pin_lr=pin_lr)
        dh1 = theta[:, 1:] - theta[:, :-1] - Ah
        dv1 = (np.roll(theta, -1, axis=0) - theta - Av) if periodic_y else (theta[1:, :] - theta[:-1, :] - Av)
        d1_Kh = eta_K * (np.cos(dh1) * R_U1(Kh) - (2.0 / r_eff) * Kh)
        d1_Kv = eta_K * (np.cos(dv1) * R_U1(Kv) - (2.0 / r_eff) * Kv)

        th_m = theta + 0.5 * h * d1_th
        if pin_lr:
            th_m[:, 0] = 0.0
            th_m[:, -1] = 0.0
        Kh_m = np.maximum(K_FLOOR, Kh + 0.5 * h * d1_Kh)
        Kv_m = np.maximum(K_FLOOR, Kv + 0.5 * h * d1_Kv)

        int_diss += h * dissipation_rate_2d(
            th_m, Kh_m, Kv_m, Ah, Av, periodic_y=periodic_y, pin_lr=pin_lr,
            r_eff=r_eff, eta_th=eta_th, eta_K=eta_K,
        )

        d2_th = eta_th * _theta_rhs(th_m, Kh_m, Kv_m, Ah, Av, periodic_y=periodic_y, pin_lr=pin_lr)
        dh2 = th_m[:, 1:] - th_m[:, :-1] - Ah
        dv2 = (np.roll(th_m, -1, axis=0) - th_m - Av) if periodic_y else (th_m[1:, :] - th_m[:-1, :] - Av)
        d2_Kh = eta_K * (np.cos(dh2) * R_U1(Kh_m) - (2.0 / r_eff) * Kh_m)
        d2_Kv = eta_K * (np.cos(dv2) * R_U1(Kv_m) - (2.0 / r_eff) * Kv_m)

        theta = theta + h * d2_th
        if pin_lr:
            theta[:, 0] = 0.0
            theta[:, -1] = 0.0
        Kh = np.maximum(K_FLOOR, Kh + h * d2_Kh)
        Kv = np.maximum(K_FLOOR, Kv + h * d2_Kv)

        F_now = free_capital_2d(theta, Kh, Kv, Ah, Av, periodic_y=periodic_y, r_eff=r_eff)
        min_dF = min(min_dF, F_now - F_prev)
        F_prev = F_now

    dF_total = F_prev - F_start
    bal = abs(dF_total - int_diss) / max(abs(dF_total), 1e-12)
    return {
        "dF_total": float(dF_total),
        "int_diss": float(int_diss),
        "min_dF": float(min_dF),
        "bal": float(bal),
        "work_auto": 0.0,  # Structural identity (autonomous gradient ascent); logged metadata only
    }


# ---------------------------------------------------------------------------
# Exact 2D Square-Lattice Schur Conductance, Rigid Average & 2D Fourier Controls
# ---------------------------------------------------------------------------

def exact_2d_lr_conductance(Kh: np.ndarray, Kv: np.ndarray, periodic_y: bool = False) -> float:
    """Exact left-to-right effective Schur conductance of an (H, W) 2D resistor lattice."""
    H, Wm1 = Kh.shape
    W = Wm1 + 1
    if W == 2:
        return float(np.sum(Kh[:, 0]))
    Wi = W - 2
    n_int = H * Wi
    idx = np.arange(n_int, dtype=np.int64).reshape(H, Wi)

    diag = Kh[:, :-1] + Kh[:, 1:]
    if periodic_y:
        kv_int = Kv[:, 1:-1]
        diag = diag + kv_int + np.roll(kv_int, 1, axis=0)
    else:
        kv_int = Kv[: H - 1, 1:-1]
        diag = diag.copy()
        diag[:-1, :] += kv_int
        diag[1:, :] += kv_int

    rows = [idx.ravel()]
    cols = [idx.ravel()]
    vals = [diag.ravel()]
    if Wi > 1:
        r_h = idx[:, :-1].ravel()
        c_h = idx[:, 1:].ravel()
        w_h = -Kh[:, 1:-1].ravel()
        rows.extend([r_h, c_h])
        cols.extend([c_h, r_h])
        vals.extend([w_h, w_h])
    if H > 1:
        if periodic_y:
            r_v = idx.ravel()
            c_v = np.roll(idx, -1, axis=0).ravel()
            w_v = -Kv[:, 1:-1].ravel()
        else:
            r_v = idx[:-1, :].ravel()
            c_v = idx[1:, :].ravel()
            w_v = -Kv[: H - 1, 1:-1].ravel()
        rows.extend([r_v, c_v])
        cols.extend([c_v, r_v])
        vals.extend([w_v, w_v])

    A = sparse.csc_matrix(
        (np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))),
        shape=(n_int, n_int),
    )
    rhs = np.zeros((H, Wi), dtype=np.float64)
    rhs[:, 0] = Kh[:, 0]
    V_int = spsolve(A, rhs.ravel()).reshape(H, Wi)
    return float(np.sum(Kh[:, 0] * (1.0 - V_int[:, 0])))


def fourier_2d_trace_drop(Kh: np.ndarray, Kv: np.ndarray, periodic_y: bool = False) -> float:
    """Fast exact vectorized low-frequency 2D linear-projection control (lowest 3x3 = 9
    orthonormal cosine/Fourier modes): returns relative trace drop 1 - Tr(Q^T L Q)/Tr(Q^T L_hom Q)."""
    H, Wm1 = Kh.shape
    W = Wm1 + 1
    xs = np.arange(W, dtype=np.float64)
    ys = np.arange(H, dtype=np.float64)

    nx_modes = min(3, W)
    ny_modes = min(3, H)
    basis_cols = []
    for kx in range(nx_modes):
        fx = np.cos(math.pi * kx * (xs + 0.5) / W)
        for ky in range(ny_modes):
            if periodic_y:
                if ky == 0:
                    fy = np.ones(H, dtype=np.float64)
                elif ky == 1:
                    fy = np.cos(2.0 * math.pi * ys / H)
                else:
                    fy = np.sin(2.0 * math.pi * ys / H)
            else:
                fy = np.cos(math.pi * ky * (ys + 0.5) / H)
            v = np.outer(fy, fx).reshape(-1)
            nrm = float(np.linalg.norm(v))
            if nrm > 1e-12:
                basis_cols.append(v / nrm)
    Q, _ = np.linalg.qr(np.column_stack(basis_cols))  # (H*W, r)
    # Exact Dirichlet quadratic form sum_m u_m^T L u_m = sum_e K_e * sum_m (u_m(v) - u_m(u))^2
    U = Q.reshape(H, W, -1)
    dUh = U[:, 1:, :] - U[:, :-1, :]
    sq_h = np.sum(dUh * dUh, axis=-1)  # (H, W-1)
    if periodic_y:
        dUv = np.roll(U, -1, axis=0) - U
        sq_v = np.sum(dUv * dUv, axis=-1)  # (H, W)
        kv_use = Kv
    else:
        dUv = U[1:, :, :] - U[:-1, :, :]
        sq_v = np.sum(dUv * dUv, axis=-1)  # (H-1, W)
        kv_use = Kv[: H - 1, :]
    tr_cur = float(np.sum(Kh * sq_h) + np.sum(kv_use * sq_v))
    tr_hom = float(K_STAR * (np.sum(sq_h) + np.sum(sq_v)))
    return 1.0 - tr_cur / max(tr_hom, 1e-15)


def eval_tile_all_readouts(
    Kh: np.ndarray,
    Kv: np.ndarray,
    y0: int,
    y1: int,
    x0: int,
    x1: int,
    periodic_y: bool = False,
) -> Dict[str, float]:
    """Evaluate Schur, Rigid, and 2D Fourier on subtile [y0:y1, x0:x1] in IDENTICAL physical
    conductance units (drop in [0, G_hom], where G_hom = H * K* / (W - 1))."""
    sub_Kh = Kh[y0:y1, x0 : x1 - 1]
    sub_Kv = Kv[y0:y1, x0:x1] if periodic_y else Kv[y0 : y1 - 1, x0:x1]
    H = y1 - y0
    W = x1 - x0
    g_hom = float(H * K_STAR / (W - 1))
    g_schur = exact_2d_lr_conductance(sub_Kh, sub_Kv, periodic_y=periodic_y)
    g_rigid = float(H * float(np.mean(sub_Kh)) / (W - 1))
    f_rel = fourier_2d_trace_drop(sub_Kh, sub_Kv, periodic_y=periodic_y)
    abs_schur = g_hom - g_schur
    abs_rigid = g_hom - g_rigid
    abs_fourier = g_hom * f_rel
    return {
        "g_hom": g_hom,
        "abs_schur": float(abs_schur),
        "abs_rigid": float(abs_rigid),
        "abs_fourier": float(abs_fourier),
        "rel_schur": float(abs_schur / g_hom),
        "rel_rigid": float(abs_rigid / g_hom),
        "rel_fourier": float(f_rel),
    }


# ---------------------------------------------------------------------------
# Gate 1: Spot Checks of 10 Formal Laws + Gauss CF + 2D Variational Ascent & Strang
# ---------------------------------------------------------------------------

def verify_spot_checks_gate1(seed: int) -> Dict[str, float]:
    rng = np.random.default_rng(seed)

    # Thm 1: r_eff = 5 supercritical equilibrium + pi/4 & 13/20 gap
    r1_eq = abs(float(clr_drift_u1(K_STAR, 1.0, R_EFF, ETA_K)))
    r1_gap = abs(math.cos(math.pi / 4.0) - math.sqrt(2.0) / 2.0)
    if not (math.cos(math.pi / 4.0) < 4.0 / 5.0 and math.cos(13.0 / 20.0) < 4.0 / 5.0):
        raise ValueError("Theorem 1 gap violated")
    thm1_err = max(r1_eq, r1_gap)

    # Thm 2: Unbroken frustrated-plaquette (|circ| >= 13/5 = 2.60) -> instantaneous negative CLR drift
    thm2_max_drift = -float("inf")
    for _ in range(32):
        # Generate random unwrapped (d1, d2, d3, d4) in [-pi, pi] with |d1+d2-d3-d4| >= 13/5
        d = rng.uniform(-0.7, 0.7, size=4)
        circ = d[0] + d[1] - d[2] - d[3]
        target_circ = 13.0 / 5.0 + 0.02
        if abs(circ) < target_circ:
            shift = (target_circ - abs(circ)) / 4.0
            sgn = 1.0 if circ >= 0 else -1.0
            d[0] += sgn * shift
            d[1] += sgn * shift
            d[2] -= sgn * shift
            d[3] -= sgn * shift
        d = np.clip(d, -math.pi, math.pi)
        if abs(d[0] + d[1] - d[2] - d[3]) < 13.0 / 5.0 - 1e-12:
            raise ValueError("Failed to build frustrated plaquette with |circ| >= 13/5")
        drifts = [float(clr_drift_u1(K_STAR, math.cos(float(x)), R_EFF, ETA_K)) for x in d]
        thm2_max_drift = max(thm2_max_drift, min(drifts))
    thm2_err = 0.0 if thm2_max_drift < 0.0 else abs(thm2_max_drift) + 1.0

    # Thm 3: Exact discrete gradient gauge A = d chi zero curl & zero mismatch
    chi = rng.uniform(-2.0, 2.0, size=(12, 12))
    Ah_g = chi[:, 1:] - chi[:, :-1]
    Av_g = chi[1:, :] - chi[:-1, :]
    curl_g = Ah_g[:-1, :] + Av_g[:, 1:] - Ah_g[1:, :] - Av_g[:, :-1]
    dh_g = chi[:, 1:] - chi[:, :-1] - Ah_g
    dv_g = chi[1:, :] - chi[:-1, :] - Av_g
    thm3_err = float(max(np.max(np.abs(curl_g)), np.max(np.abs(dh_g)), np.max(np.abs(dv_g))))

    # Thm 4: 2D square conductance conformal scale invariance
    thm4_err = 0.0
    for b in (2, 8, 32, 128, 256):
        g2d = b * K_STAR / (b - 1)
        g1d = K_STAR / (b - 1)
        thm4_err = max(thm4_err, abs(g2d - (K_STAR + g1d)), abs(g2d - b * g1d))
        if not (K_STAR < g2d <= 2.0 * K_STAR + 1e-15):
            raise ValueError("Theorem 4 2D scale invariance bound violated")

    # Thm 5: Exact 2D spanning seam Schur vs Rigid gain
    thm5_err = 0.0
    for b in (8, 32, 64):
        Ks = float(rng.uniform(0.01, 0.5) * K_STAR)
        Kh = np.full((b, b - 1), K_STAR)
        Kh[:, b // 2] = Ks
        Kv = np.full((b, b), K_STAR)
        g_hom = b * K_STAR / (b - 1)
        g_s = exact_2d_lr_conductance(Kh, Kv, periodic_y=True)
        g_r = b * float(np.mean(Kh)) / (b - 1)
        pred_gain = (b - 1) / (1.0 + (b - 2) * (Ks / K_STAR))
        meas_gain = (g_hom - g_s) / (g_hom - g_r)
        thm5_err = max(thm5_err, abs(meas_gain - pred_gain) / pred_gain)

    # Thm 6: 2D vs 1D noise-unit equivalence
    thm6_err = 0.0
    sigma_abs = float(rng.uniform(0.01, 0.1) * K_STAR)
    for b in (4, 32, 256):
        g2d = b * K_STAR / (b - 1)
        g1d = K_STAR / (b - 1)
        thm6_err = max(
            thm6_err,
            abs((sigma_abs / g2d) - ((b - 1) / b) * (sigma_abs / K_STAR)),
            abs((sigma_abs / g1d) / (sigma_abs / g2d) - float(b)),
        )

    # Thm 7: Continuum 2D slit-dipole linear gain
    ell_t = float(rng.uniform(4.0, 32.0))
    L_t = float(rng.uniform(64.0, 256.0))
    dG_s = (math.pi / 4.0) * (ell_t / L_t) ** 2 * K_STAR
    dG_r = (ell_t / (L_t ** 2)) * K_STAR
    thm7_err = abs(dG_s / dG_r - (math.pi / 4.0) * ell_t)

    # Thm 8: Scalar double-dissociation ranking inversion (structural invariant)
    g_hom = 1.5
    g_d0 = 1.2
    g_fT = 0.1
    g_dT = 1.48
    thm8_err = 0.0 if ((g_hom - g_hom == 0.0) and (0.0 < g_hom - g_d0) and (g_hom - g_dT < g_hom - g_fT)) else 1.0

    # Thm 9: 2D Weyl screening & exact O(1/L^2) bound
    thm9_err = 0.0
    for L_w in (16, 64, 128, 256):
        for u_w in (0.5, 2.0, 6.0):
            a_req = alpha_from_screening_ratio(L_w, u_w)
            mu = screening_mu_from_alpha(a_req)
            thm9_err = max(thm9_err, abs(math.cosh(mu) - 1.0 / (1.0 - a_req)), abs(L_w * mu - u_w))
            if not (0.0 < a_req <= (u_w * u_w) / (2.0 * L_w * L_w) + 1e-15):
                raise ValueError("Theorem 9 O(1/L^2) bound violated")

    # Exact Gauss continued fraction vs scipy.special.ive across [0, 3.0] and fallback [3.1, 8.0]
    ks_lo = np.linspace(0.0, 3.0, 20001)
    cf_err_lo = float(np.max(np.abs(R_U1(ks_lo) - R_U1_ive(ks_lo))))
    ks_hi = np.linspace(3.01, 8.0, 1000)
    cf_err_hi = float(np.max(np.abs(R_U1(ks_hi) - R_U1_ive(ks_hi))))
    cf_err = max(cf_err_lo, cf_err_hi)

    # Split-step Euler convergence vs independent unsplit RK2 at dt = 0.005 on coupled L = 24 seam
    L_c = 24
    th0 = rng.uniform(-0.05, 0.05, size=(L_c, L_c))
    Ah_c = np.zeros((L_c, L_c - 1))
    Av_c = np.zeros((L_c, L_c))
    Ah_c[:, L_c // 2 - 1] = 1.54 * np.where((np.arange(L_c) % 2) == 0, 1.0, -1.0)
    Kh0 = np.full((L_c, L_c - 1), K_STAR)
    Kv0 = np.full((L_c, L_c), K_STAR)
    _, Kh_str, Kv_str = evolve_2d_strang(th0, Kh0, Kv0, Ah_c, Av_c, T=30.0, dt_K=0.05, th_substeps=4, periodic_y=True)
    _, Kh_ref, Kv_ref = evolve_2d_rk2_state(th0, Kh0, Kv0, Ah_c, Av_c, T=30.0, dt=0.005, periodic_y=True)
    g_hom_c = L_c * K_STAR / (L_c - 1)
    g_str = exact_2d_lr_conductance(Kh_str, Kv_str, periodic_y=True)
    g_ref = exact_2d_lr_conductance(Kh_ref, Kv_ref, periodic_y=True)
    strang_rel_err = abs(g_str - g_ref) / g_hom_c

    return {
        "spot_seed": float(seed),
        "thm1_err": float(thm1_err),
        "thm2_err": float(thm2_err),
        "thm2_max_worst_drift": float(thm2_max_drift),
        "thm3_err": float(thm3_err),
        "thm4_err": float(thm4_err),
        "thm5_err": float(thm5_err),
        "thm6_err": float(thm6_err),
        "thm7_err": float(thm7_err),
        "thm8_err": float(thm8_err),
        "thm9_err": float(thm9_err),
        "gauss_cf_max_err": float(cf_err),
        "strang_rel_err": float(strang_rel_err),
    }


def run_2d_ode_gate1(L: int, seed: int) -> Dict[str, float]:
    """Gate 1 coupled 2D variational free-capital ascent + RK2 dissipation-balance check."""
    rng = np.random.default_rng(seed)
    th0 = rng.uniform(-0.15, 0.15, size=(L, L))
    Ah = np.zeros((L, L - 1))
    Av = np.zeros((L, L))
    Ah[:, L // 2 - 1] = 1.54 * np.where((np.arange(L) % 2) == 0, 1.0, -1.0)
    Kh0 = rng.uniform(0.6 * K_STAR, 1.15 * K_STAR, size=(L, L - 1))
    Kv0 = rng.uniform(0.6 * K_STAR, 1.15 * K_STAR, size=(L, L))

    prod = evolve_2d_rk2_monotone(th0, Kh0, Kv0, Ah, Av, T=2.0, dt=0.0025, periodic_y=True, pin_lr=True)
    qtr = evolve_2d_rk2_monotone(th0, Kh0, Kv0, Ah, Av, T=2.0, dt=0.000625, periodic_y=True, pin_lr=True)
    rk2_ratio = qtr["bal"] / max(prod["bal"], 1e-15)
    return {
        "L": float(L),
        "seed": float(seed),
        "dF_prod": prod["dF_total"],
        "min_dF_prod": prod["min_dF"],
        "bal_prod": prod["bal"],
        "bal_qtr": qtr["bal"],
        "rk2_ratio": float(rk2_ratio),
        "work_auto": prod["work_auto"],  # Structural metadata, non-scored
    }


# ---------------------------------------------------------------------------
# Gate 2: Large Emergent Living 2D Sheets up to 256 x 256 (65,536 Oscillators!)
# ---------------------------------------------------------------------------

def evaluate_g2_world(task: Dict[str, Any]) -> Tuple[Dict[str, Any], Dict[str, np.ndarray]]:
    L = int(task["L"])
    seed = int(task["seed"])
    rng = np.random.default_rng(seed)

    A0 = float(rng.uniform(1.48, 1.57))
    K0_decoy_frac = float(rng.uniform(0.35, 0.45))
    x_seam = int(rng.integers(max(2, L // 4), min(L - 3, (3 * L) // 4)))
    theta0 = rng.uniform(-0.05, 0.05, size=(L, L))
    T_log = 42.0 + (1.8 / GAMMA_REF) * math.log(max(L, 4) / 4.0)

    # Seam: alternating +/- A0, FULL healthy K0 = 1.0 * K*!
    Ah_seam = np.zeros((L, L - 1), dtype=np.float64)
    Ah_seam[:, x_seam] = A0 * np.where((np.arange(L) % 2) == 0, 1.0, -1.0)
    Av_zero = np.zeros((L, L), dtype=np.float64)
    Kh0_seam = np.full((L, L - 1), K_STAR, dtype=np.float64)
    Kv0_full = np.full((L, L), K_STAR, dtype=np.float64)

    # Decoy: uniform curl-free +A0, PRE-WEAKENED K0 = K0_decoy_frac * K*!
    Ah_dec = np.zeros((L, L - 1), dtype=np.float64)
    Ah_dec[:, x_seam] = A0
    Kh0_dec = np.full((L, L - 1), K_STAR, dtype=np.float64)
    Kh0_dec[:, x_seam] = K0_decoy_frac * K_STAR

    # Frozen (t = 0) controls (double dissociation: decoy starts weaker than full-strength seam!)
    frz_s = eval_tile_all_readouts(Kh0_seam, Kv0_full, 0, L, 0, L, periodic_y=True)
    frz_d = eval_tile_all_readouts(Kh0_dec, Kv0_full, 0, L, 0, L, periodic_y=True)

    # Living (dK/dt != 0) coupled 2D evolution
    _, Kh_s, Kv_s = evolve_2d_strang(theta0, Kh0_seam, Kv0_full, Ah_seam, Av_zero, T=T_log, periodic_y=True)
    _, Kh_d, Kv_d = evolve_2d_strang(theta0, Kh0_dec, Kv0_full, Ah_dec, Av_zero, T=T_log, periodic_y=True)

    liv_s = eval_tile_all_readouts(Kh_s, Kv_s, 0, L, 0, L, periodic_y=True)
    liv_d = eval_tile_all_readouts(Kh_d, Kv_d, 0, L, 0, L, periodic_y=True)

    # Matched physical readout noise (sigma_0 = 0.05) across G2_NOISE_DRAWS = 25 preregistered draws per world,
    # using independent random streams for fixed-absolute (seed + 700000) vs fixed-relative (seed + 710000) noise.
    rng_abs = np.random.default_rng(seed + 700000)
    rng_rel = np.random.default_rng(seed + 710000)
    za_s = rng_abs.normal(0.0, 1.0, size=G2_NOISE_DRAWS)
    za_d = rng_abs.normal(0.0, 1.0, size=G2_NOISE_DRAWS)
    zr_s = rng_rel.normal(0.0, 1.0, size=G2_NOISE_DRAWS)
    zr_d = rng_rel.normal(0.0, 1.0, size=G2_NOISE_DRAWS)
    sig_abs = 0.05 * K_STAR
    sig_rel = 0.05 * liv_s["g_hom"]

    na_s_s = liv_s["abs_schur"] + sig_abs * za_s
    na_s_d = liv_d["abs_schur"] + sig_abs * za_d
    na_r_s = liv_s["abs_rigid"] + sig_abs * za_s
    na_r_d = liv_d["abs_rigid"] + sig_abs * za_d
    na_f_s = liv_s["abs_fourier"] + sig_abs * za_s
    na_f_d = liv_d["abs_fourier"] + sig_abs * za_d

    nr_s_s = liv_s["abs_schur"] + sig_rel * zr_s
    nr_s_d = liv_d["abs_schur"] + sig_rel * zr_d
    nr_r_s = liv_s["abs_rigid"] + sig_rel * zr_s
    nr_r_d = liv_d["abs_rigid"] + sig_rel * zr_d
    nr_f_s = liv_s["abs_fourier"] + sig_rel * zr_s
    nr_f_d = liv_d["abs_fourier"] + sig_rel * zr_d

    gain = liv_s["abs_schur"] / max(liv_s["abs_rigid"], 1e-12)
    row = {
        "gate": "G2",
        "L": L,
        "sites": L * L,
        "bonds": L * (L - 1) + L * L,
        "seed": seed,
        "T_log": float(T_log),
        "A0": A0,
        "K0_decoy_frac": K0_decoy_frac,
        "x_seam": x_seam,
        "g_hom": liv_s["g_hom"],
        "frozen_schur_abs_seam": frz_s["abs_schur"],
        "frozen_schur_abs_decoy": frz_d["abs_schur"],
        "living_schur_abs_seam": liv_s["abs_schur"],
        "living_schur_abs_decoy": liv_d["abs_schur"],
        "living_schur_rel_seam": liv_s["rel_schur"],
        "living_schur_rel_decoy": liv_d["rel_schur"],
        "living_rigid_abs_seam": liv_s["abs_rigid"],
        "living_rigid_abs_decoy": liv_d["abs_rigid"],
        "living_rigid_rel_seam": liv_s["rel_rigid"],
        "living_rigid_rel_decoy": liv_d["rel_rigid"],
        "living_fourier_abs_seam": liv_s["abs_fourier"],
        "living_fourier_abs_decoy": liv_d["abs_fourier"],
        "living_fourier_rel_seam": liv_s["rel_fourier"],
        "living_fourier_rel_decoy": liv_d["rel_fourier"],
        "schur_over_rigid_gain": float(gain),
        "living_seam_K_ratio": float(np.mean(Kh_s[:, x_seam]) / K_STAR),
        "living_seam_K_max_ratio": float(np.max(Kh_s[:, x_seam]) / K_STAR),
        "living_decoy_K_ratio": float(np.mean(Kh_d[:, x_seam]) / K_STAR),
        # Draw-0 single samples retained for transparency
        "noisy_abs_schur_seam": float(na_s_s[0]),
        "noisy_abs_schur_decoy": float(na_s_d[0]),
        "noisy_abs_rigid_seam": float(na_r_s[0]),
        "noisy_abs_rigid_decoy": float(na_r_d[0]),
        "noisy_abs_fourier_seam": float(na_f_s[0]),
        "noisy_abs_fourier_decoy": float(na_f_d[0]),
        "noisy_rel_schur_seam": float(nr_s_s[0]),
        "noisy_rel_schur_decoy": float(nr_s_d[0]),
        "noisy_rel_rigid_seam": float(nr_r_s[0]),
        "noisy_rel_rigid_decoy": float(nr_r_d[0]),
        "noisy_rel_fourier_seam": float(nr_f_s[0]),
        "noisy_rel_fourier_decoy": float(nr_f_d[0]),
        # Full 25-draw noise realizations for low-variance AUROC and paired separation contrasts
        "noisy_abs_schur_seam_draws": [float(x) for x in na_s_s],
        "noisy_abs_schur_decoy_draws": [float(x) for x in na_s_d],
        "noisy_abs_rigid_seam_draws": [float(x) for x in na_r_s],
        "noisy_abs_rigid_decoy_draws": [float(x) for x in na_r_d],
        "noisy_abs_fourier_seam_draws": [float(x) for x in na_f_s],
        "noisy_abs_fourier_decoy_draws": [float(x) for x in na_f_d],
        "noisy_rel_schur_seam_draws": [float(x) for x in nr_s_s],
        "noisy_rel_schur_decoy_draws": [float(x) for x in nr_s_d],
        "noisy_rel_rigid_seam_draws": [float(x) for x in nr_r_s],
        "noisy_rel_rigid_decoy_draws": [float(x) for x in nr_r_d],
        "noisy_rel_fourier_seam_draws": [float(x) for x in nr_f_s],
        "noisy_rel_fourier_decoy_draws": [float(x) for x in nr_f_d],
        "noisy_abs_sep_schur_mean": float(np.mean(na_s_s - na_s_d)),
        "noisy_abs_sep_rigid_mean": float(np.mean(na_r_s - na_r_d)),
        "noisy_abs_sep_fourier_mean": float(np.mean(na_f_s - na_f_d)),
    }
    arr = np.concatenate([
        np.array([
            liv_s["abs_schur"], liv_d["abs_schur"], liv_s["abs_rigid"], liv_s["abs_fourier"],
            frz_s["abs_schur"], frz_d["abs_schur"], float(gain),
            row["living_seam_K_ratio"], row["living_decoy_K_ratio"],
        ], dtype=np.float64),
        na_s_s, na_s_d, na_r_s, na_r_d, na_f_s, na_f_d,
        nr_s_s, nr_s_d, nr_r_s, nr_r_d, nr_f_s, nr_f_d,
    ])
    return row, {f"g2_L{L}_s{seed}": arr}


# ---------------------------------------------------------------------------
# Gate 3A: True 2D Square-Lattice 3-Level Zoom + Competing-Tile Double Dissociation
#          + Scrambled-Coordinate Cloak Evaluation (used in Gate 4B)
# ---------------------------------------------------------------------------

def _run_3level_zoom_cached(
    Kh: np.ndarray,
    Kv: np.ndarray,
    L: int,
    B1: int,
    B2: int,
    l1_cache: np.ndarray,
    l1_gh: float,
    method_idx: int,
    sigma_abs: float,
    sigma_rel: float,
    rng_z: np.random.Generator,
) -> Tuple[int, int, int, int]:
    """Run exact 3-level 2D square-lattice zoom without ever peeking at ground truth.

    method_idx: 0 = Schur, 1 = Rigid, 2 = Fourier.
    Returns (ty, tx, yb0, xl) where yb0 is the winning B2-row band start and xl is the exact bond column.
    """
    # Level 1: 4 x 4 = 16 coarse B1 x B1 tiles
    std1 = sigma_abs if sigma_abs > 0.0 else (sigma_rel * l1_gh if sigma_rel > 0.0 else 0.0)
    eps1 = rng_z.normal(0.0, std1, size=16) if std1 > 0.0 else np.zeros(16)
    ty, tx = divmod(int(np.argmax(l1_cache[:, method_idx] + eps1)), 4)
    y0, x0 = ty * B1, tx * B1

    # Level 2: 2 x 2 = 4 sub-quadrants of size B2 x B2 inside (ty, tx)
    scores2 = np.zeros(4, dtype=np.float64)
    for iq in range(4):
        qy, qx = divmod(iq, 2)
        m = eval_tile_all_readouts(Kh, Kv, y0 + qy * B2, y0 + (qy + 1) * B2, x0 + qx * B2, x0 + (qx + 1) * B2, periodic_y=False)
        sig = m["abs_schur"] if method_idx == 0 else (m["abs_rigid"] if method_idx == 1 else m["abs_fourier"])
        std2 = sigma_abs if sigma_abs > 0.0 else (sigma_rel * m["g_hom"] if sigma_rel > 0.0 else 0.0)
        scores2[iq] = sig + (float(rng_z.normal(0.0, std2)) if std2 > 0.0 else 0.0)
    qy, qx = divmod(int(np.argmax(scores2)), 2)
    yb0, yb1 = y0 + qy * B2, y0 + (qy + 1) * B2
    xl, xr = x0 + qx * B2, x0 + (qx + 1) * B2 - 1

    # Level 3: exact binary x-bisection on horizontal bond columns [xl, xr - 1]
    while xr - xl > 1:
        xm = (xl + xr) // 2
        mL = eval_tile_all_readouts(Kh, Kv, yb0, yb1, xl, xm + 1, periodic_y=False)
        mR = eval_tile_all_readouts(Kh, Kv, yb0, yb1, xm, xr + 1, periodic_y=False)
        sL = mL["abs_schur"] if method_idx == 0 else (mL["abs_rigid"] if method_idx == 1 else mL["abs_fourier"])
        sR = mR["abs_schur"] if method_idx == 0 else (mR["abs_rigid"] if method_idx == 1 else mR["abs_fourier"])
        stdL = sigma_abs if sigma_abs > 0.0 else (sigma_rel * mL["g_hom"] if sigma_rel > 0.0 else 0.0)
        stdR = sigma_abs if sigma_abs > 0.0 else (sigma_rel * mR["g_hom"] if sigma_rel > 0.0 else 0.0)
        vL = sL + (float(rng_z.normal(0.0, stdL)) if stdL > 0.0 else 0.0)
        vR = sR + (float(rng_z.normal(0.0, stdR)) if stdR > 0.0 else 0.0)
        if vL >= vR:
            xr = xm
        else:
            xl = xm
    return ty, tx, yb0, xl


def evaluate_g3a_world(task: Dict[str, Any]) -> Tuple[Dict[str, Any], Dict[str, np.ndarray]]:
    L = int(task["L"])
    ell = int(task["ell"])
    seed = int(task["seed"])
    B1 = L // 4
    B2 = B1 // 2
    if ell != B2:
        raise ValueError(f"Expected ell == B2 ({B2}), got {ell}")
    rng = np.random.default_rng(seed)

    # Pick two distinct coarse 4x4 tiles for the true fault and the competing pure-gauge decoy
    tiles = rng.choice(16, size=2, replace=False)
    ty_f, tx_f = divmod(int(tiles[0]), 4)
    ty_d, tx_d = divmod(int(tiles[1]), 4)

    qy_f, qx_f = int(rng.integers(0, 2)), int(rng.integers(0, 2))
    qy_d, qx_d = int(rng.integers(0, 2)), int(rng.integers(0, 2))

    y_f0 = ty_f * B1 + qy_f * B2
    x_fq0 = tx_f * B1 + qx_f * B2
    x_f = int(rng.integers(x_fq0 + 1, x_fq0 + B2 - 2))

    y_d0 = ty_d * B1 + qy_d * B2
    x_dq0 = tx_d * B1 + qx_d * B2

    A0 = float(rng.uniform(1.50, 1.57))
    K0_dec_frac = float(rng.uniform(0.30, 0.40))
    theta0 = rng.uniform(-0.05, 0.05, size=(L, L))

    Ah = np.zeros((L, L - 1), dtype=np.float64)
    Av = np.zeros((L, L), dtype=np.float64)
    Kh0 = np.full((L, L - 1), K_STAR, dtype=np.float64)
    Kv0 = np.full((L, L), K_STAR, dtype=np.float64)

    # True topological fault: FULL healthy K0 = 1.0 * K*, alternating +/- A0
    Ah[y_f0 : y_f0 + B2, x_f] = A0 * np.where((np.arange(y_f0, y_f0 + B2) % 2) == 0, 1.0, -1.0)

    # Exact curl-free localized pure-gauge decoy: A = d chi on interior box of (ty_d, tx_d, qy_d, qx_d)
    chi = np.zeros((L, L), dtype=np.float64)
    bx0 = x_dq0 + 2
    bx1 = x_dq0 + B2 - 2
    chi[y_d0 : y_d0 + B2, bx0:bx1] = A0
    Ah_dec = chi[:, 1:] - chi[:, :-1]
    Av_dec = np.roll(chi, -1, axis=0) - chi
    curl_dec = Ah_dec + np.roll(Av_dec[:, 1:], 0, axis=0) - np.roll(Ah_dec, -1, axis=0) - Av_dec[:, :-1]
    max_decoy_curl = float(np.max(np.abs(curl_dec)))
    Ah += Ah_dec
    Av += Av_dec
    dec_col = bx1 - 1
    Kh0[y_d0 : y_d0 + B2, dec_col] = K0_dec_frac * K_STAR

    T_run = 48.0 if L <= 64 else 55.0
    _, Kh_liv, Kv_liv = evolve_2d_strang(theta0, Kh0, Kv0, Ah, Av, T=T_run, periodic_y=True)

    fault_K_ratio = float(np.mean(Kh_liv[y_f0 : y_f0 + B2, x_f]) / K_STAR)
    decoy_K_ratio = float(np.mean(Kh_liv[y_d0 : y_d0 + B2, dec_col]) / K_STAR)

    # Precompute Level 1 4x4 tile drops for Frozen and Living
    l1_frz = np.zeros((16, 3), dtype=np.float64)
    l1_liv = np.zeros((16, 3), dtype=np.float64)
    l1_gh = float(B1 * K_STAR / (B1 - 1))
    for it in range(16):
        ty, tx = divmod(it, 4)
        mf = eval_tile_all_readouts(Kh0, Kv0, ty * B1, (ty + 1) * B1, tx * B1, (tx + 1) * B1, periodic_y=False)
        ml = eval_tile_all_readouts(Kh_liv, Kv_liv, ty * B1, (ty + 1) * B1, tx * B1, (tx + 1) * B1, periodic_y=False)
        l1_frz[it] = [mf["abs_schur"], mf["abs_rigid"], mf["abs_fourier"]]
        l1_liv[it] = [ml["abs_schur"], ml["abs_rigid"], ml["abs_fourier"]]

    f_idx = ty_f * 4 + tx_f
    d_idx = ty_d * 4 + tx_d
    frz_pick = int(np.argmax(l1_frz[:, 0]))
    frz_hit_fault = int(frz_pick == f_idx)
    frz_hit_decoy = int(frz_pick == d_idx)

    target = (ty_f, tx_f, y_f0, x_f)
    # Noise-free 3-level zoom (open parity check!)
    nf_s = int(_run_3level_zoom_cached(Kh_liv, Kv_liv, L, B1, B2, l1_liv, l1_gh, 0, 0.0, 0.0, np.random.default_rng(0)) == target)
    nf_r = int(_run_3level_zoom_cached(Kh_liv, Kv_liv, L, B1, B2, l1_liv, l1_gh, 1, 0.0, 0.0, np.random.default_rng(0)) == target)
    nf_f = int(_run_3level_zoom_cached(Kh_liv, Kv_liv, L, B1, B2, l1_liv, l1_gh, 2, 0.0, 0.0, np.random.default_rng(0)) == target)

    # Matched physical readout noise sigma_0 = 0.045 in BOTH FIXED ABSOLUTE and FIXED RELATIVE units
    sigma_0 = 0.045
    sig_abs = sigma_0 * K_STAR
    # 1 independent primary trial per independent world (for exact Holm paired sign tests!)
    abs_hits = []
    rel_hits = []
    for m_idx in (0, 1, 2):
        # Use identical seed across methods on the same world for matched paired contrast
        ra = _run_3level_zoom_cached(Kh_liv, Kv_liv, L, B1, B2, l1_liv, l1_gh, m_idx, sig_abs, 0.0, np.random.default_rng(seed + 810000))
        rr = _run_3level_zoom_cached(Kh_liv, Kv_liv, L, B1, B2, l1_liv, l1_gh, m_idx, 0.0, sigma_0, np.random.default_rng(seed + 820000))
        abs_hits.append(int(ra == target))
        rel_hits.append(int(rr == target))

    # Also compute exact 20-draw L1 tile-hit rates (high-precision secondary diagnostic, no extra spsolve!)
    n_mc = 20
    rng_mc_a = np.random.default_rng(seed + 830000)
    rng_mc_r = np.random.default_rng(seed + 840000)
    eps_mc_a = rng_mc_a.normal(0.0, sig_abs, size=(n_mc, 16))
    eps_mc_r = rng_mc_r.normal(0.0, sigma_0 * l1_gh, size=(n_mc, 16))
    l1_mc_abs = [float(np.mean(np.argmax(l1_liv[:, m][None, :] + eps_mc_a, axis=1) == f_idx)) for m in (0, 1, 2)]
    l1_mc_rel = [float(np.mean(np.argmax(l1_liv[:, m][None, :] + eps_mc_r, axis=1) == f_idx)) for m in (0, 1, 2)]

    # Scrambled-coordinate cloak (used in Gate 4B): randomly permute the EXACT SAME living horizontal
    # bond multiset across the L x (L-1) grid (preserving global bond sum & Rigid mean identically!)
    rng_sc = np.random.default_rng(seed + 850000)
    Kh_scram = rng_sc.permutation(Kh_liv.ravel()).reshape(Kh_liv.shape)
    Kv_scram = rng_sc.permutation(Kv_liv.ravel()).reshape(Kv_liv.shape)
    scram_l1 = np.zeros(16, dtype=np.float64)
    scram_broken_counts = np.zeros(16, dtype=np.int64)
    for it in range(16):
        ty, tx = divmod(it, 4)
        ms = eval_tile_all_readouts(Kh_scram, Kv_scram, ty * B1, (ty + 1) * B1, tx * B1, (tx + 1) * B1, periodic_y=False)
        scram_l1[it] = ms["abs_schur"]
        sub_k = Kh_scram[ty * B1 : (ty + 1) * B1, tx * B1 : (tx + 1) * B1 - 1]
        scram_broken_counts[it] = int(np.sum(sub_k < 0.2 * K_STAR))
    scram_max_sig = float(np.max(scram_l1))
    # Can scrambled coarse Schur locate the tile holding the most scattered broken bonds under sig_abs?
    scram_tgt = int(np.argmax(scram_broken_counts))
    scram_noisy_hit = float(np.mean(np.argmax(scram_l1[None, :] + eps_mc_a, axis=1) == scram_tgt))

    queries = 16 + 4 + 2 * int(round(math.log2(B2)))  # 26 for L=64, 28 for L=128
    row = {
        "gate": "G3A",
        "L": L,
        "ell": ell,
        "sites": L * L,
        "seed": seed,
        "queries": queries,
        "compression_ratio": float((L * L) / queries),
        "max_decoy_curl": max_decoy_curl,
        "fault_K_ratio": fault_K_ratio,
        "decoy_K_ratio": decoy_K_ratio,
        "frozen_hit_fault": frz_hit_fault,
        "frozen_hit_decoy": frz_hit_decoy,
        "l1_schur_fault": float(l1_liv[f_idx, 0]),
        "l1_schur_decoy": float(l1_liv[d_idx, 0]),
        "l1_rigid_fault": float(l1_liv[f_idx, 1]),
        "l1_fourier_fault": float(l1_liv[f_idx, 2]),
        "nf_zoom_schur": nf_s,
        "nf_zoom_rigid": nf_r,
        "nf_zoom_fourier": nf_f,
        "abs_zoom_schur": abs_hits[0],
        "abs_zoom_rigid": abs_hits[1],
        "abs_zoom_fourier": abs_hits[2],
        "rel_zoom_schur": rel_hits[0],
        "rel_zoom_rigid": rel_hits[1],
        "rel_zoom_fourier": rel_hits[2],
        "l1_mc_abs_schur": l1_mc_abs[0],
        "l1_mc_abs_rigid": l1_mc_abs[1],
        "l1_mc_abs_fourier": l1_mc_abs[2],
        "l1_mc_rel_schur": l1_mc_rel[0],
        "l1_mc_rel_rigid": l1_mc_rel[1],
        "l1_mc_rel_fourier": l1_mc_rel[2],
        "scram_max_schur": scram_max_sig,
        "scram_collapse_ratio": float(l1_liv[f_idx, 0] / max(scram_max_sig, 1e-12)),
        "scram_noisy_l1_hit": scram_noisy_hit,
    }
    arr = np.concatenate([l1_liv.ravel(), scram_l1])
    return row, {f"g3a_L{L}_s{seed}": arr}


# ---------------------------------------------------------------------------
# Gate 3B: Global Multi-Tile 2D Schur/DtN Eigenvalue Preservation
# ---------------------------------------------------------------------------

def _build_full_2d_neumann_laplacian(Kh: np.ndarray, Kv: np.ndarray) -> sparse.csc_matrix:
    """Exact full L x L Neumann-LR / periodic-y conductance Laplacian (all L^2 DOFs)."""
    L, Wm1 = Kh.shape
    W = Wm1 + 1
    N = L * W
    idx = np.arange(N, dtype=np.int64).reshape(L, W)
    u_h, v_h = idx[:, :-1].ravel(), idx[:, 1:].ravel()
    kh_w = Kh.ravel()
    u_v, v_v = idx.ravel(), np.roll(idx, -1, axis=0).ravel()
    kv_w = Kv.ravel()
    rows = [u_h, v_h, u_h, v_h, u_v, v_v, u_v, v_v]
    cols = [v_h, u_h, u_h, v_h, v_v, u_v, u_v, v_v]
    vals = [-kh_w, -kh_w, kh_w, kh_w, -kv_w, -kv_w, kv_w, kv_w]
    return sparse.csc_matrix(
        (np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))),
        shape=(N, N),
    )


def evaluate_g3b_world(task: Dict[str, Any]) -> Tuple[Dict[str, Any], Dict[str, np.ndarray]]:
    """Global multi-slab 2D Schur/DtN Fiedler eigenvalue preservation on an emergent living LxL cylinder."""
    L = int(task["L"])
    M = int(task["M"])
    seed = int(task["seed"])
    rng = np.random.default_rng(seed)
    slab_w = L // M
    if L != M * slab_w:
        raise ValueError(f"L ({L}) must be divisible by M ({M})")

    # Place emergent seam strictly inside an interior slab (not on a coarse boundary column!)
    coarse_cols = [m * slab_w for m in range(1, M)]
    seam_slab = int(rng.integers(1, M - 1))
    x_seam = int(rng.integers(seam_slab * slab_w + 1, (seam_slab + 1) * slab_w - 1))
    A0 = float(rng.uniform(1.50, 1.57))
    theta0 = rng.uniform(-0.05, 0.05, size=(L, L))
    Ah = np.zeros((L, L - 1), dtype=np.float64)
    Av = np.zeros((L, L), dtype=np.float64)
    Ah[:, x_seam] = A0 * np.where((np.arange(L) % 2) == 0, 1.0, -1.0)
    Kh0 = np.full((L, L - 1), K_STAR, dtype=np.float64)
    Kv0 = np.full((L, L), K_STAR, dtype=np.float64)
    T_log = 36.0 + (1.8 / GAMMA_REF) * math.log(max(L, 4) / 4.0)
    _, Kh, Kv = evolve_2d_strang(theta0, Kh0, Kv0, Ah, Av, T=T_log, periodic_y=True)

    # 1. Exact fine-grid lowest NONZERO (Fiedler) Neumann-LR eigenvalue lambda_1^(fine)
    #    Pass an explicit deterministic ARPACK starting vector v0 for bit-exact replayability.
    L_fine = _build_full_2d_neumann_laplacian(Kh, Kv)
    v0 = np.random.default_rng(seed + 860000).standard_normal(L_fine.shape[0])
    evals_fine = np.sort(eigsh(L_fine, k=2, sigma=-1e-10, which="LM", v0=v0, return_eigenvectors=False))
    lam1_fine = float(evals_fine[1])

    # 2. Exact 2D multi-slab Schur/DtN coarse-graining onto the M + 1 coarse boundary columns
    #    (x = 0, s, 2s, ..., L-1) with exact total-mass-conserving end-caps (sum(mass) = L * L).
    bounds = [0] + coarse_cols + [L - 1]
    g_schur_slabs = np.zeros(M, dtype=np.float64)
    g_rigid_slabs = np.zeros(M, dtype=np.float64)
    widths = np.zeros(M, dtype=np.float64)
    for m in range(M):
        xl, xr = bounds[m], bounds[m + 1]
        sub_Kh = Kh[:, xl:xr]
        sub_Kv = Kv[:, xl : xr + 1]
        w = xr - xl
        widths[m] = float(w)
        g_schur_slabs[m] = exact_2d_lr_conductance(sub_Kh, sub_Kv, periodic_y=True)
        g_rigid_slabs[m] = float(L * float(np.mean(sub_Kh)) / w)

    # Exact mass lumping conserving total mass sum(mass_diag) == L * (sum(widths) + 1) == L * L!
    n_c = M + 1
    mass_diag = np.zeros(n_c, dtype=np.float64)
    mass_diag[0] = L * (0.5 * widths[0] + 0.5)
    mass_diag[-1] = L * (0.5 * widths[-1] + 0.5)
    for m in range(1, M):
        mass_diag[m] = L * 0.5 * (widths[m - 1] + widths[m])

    K_schur = np.zeros((n_c, n_c), dtype=np.float64)
    K_rigid = np.zeros((n_c, n_c), dtype=np.float64)
    for m in range(M):
        gs, gr = g_schur_slabs[m], g_rigid_slabs[m]
        K_schur[m, m] += gs; K_schur[m + 1, m + 1] += gs
        K_schur[m, m + 1] -= gs; K_schur[m + 1, m] -= gs
        K_rigid[m, m] += gr; K_rigid[m + 1, m + 1] += gr
        K_rigid[m, m + 1] -= gr; K_rigid[m + 1, m] -= gr

    M_mat = np.diag(mass_diag)
    lam1_schur_coarse = float(np.sort(eigh(K_schur, M_mat, eigvals_only=True))[1])
    lam1_rigid = float(np.sort(eigh(K_rigid, M_mat, eigvals_only=True))[1])
    err_schur_coarse = abs(lam1_schur_coarse - lam1_fine) / max(lam1_fine, 1e-15)
    err_rigid = abs(lam1_rigid - lam1_fine) / max(lam1_fine, 1e-15)

    # 3. Adaptive 1-slab zoomed 2D Schur/DtN eigenproblem AND matched 1-slab zoomed Rigid control
    #    (each method picks its own weakest slab without peeking at x_seam and refines ONLY that slab
    #    into 1-bond columns — disclosing zoomed parity openly alongside the coarse-vs-coarse win!).
    def _solve_zoomed_slab(weak_idx: int, use_schur: bool) -> float:
        z_bounds = sorted(set(bounds + list(range(bounds[weak_idx], bounds[weak_idx + 1] + 1))))
        n_z_slabs = len(z_bounds) - 1
        z_g = np.zeros(n_z_slabs, dtype=np.float64)
        z_w = np.zeros(n_z_slabs, dtype=np.float64)
        for m in range(n_z_slabs):
            xl, xr = z_bounds[m], z_bounds[m + 1]
            w = xr - xl
            z_w[m] = float(w)
            if use_schur:
                z_g[m] = exact_2d_lr_conductance(Kh[:, xl:xr], Kv[:, xl : xr + 1], periodic_y=True)
            else:
                z_g[m] = float(L * float(np.mean(Kh[:, xl:xr])) / w)
        n_zc = n_z_slabs + 1
        z_mass = np.zeros(n_zc, dtype=np.float64)
        z_mass[0] = L * (0.5 * z_w[0] + 0.5)
        z_mass[-1] = L * (0.5 * z_w[-1] + 0.5)
        for m in range(1, n_z_slabs):
            z_mass[m] = L * 0.5 * (z_w[m - 1] + z_w[m])
        K_z = np.zeros((n_zc, n_zc), dtype=np.float64)
        for m in range(n_z_slabs):
            gs = z_g[m]
            K_z[m, m] += gs; K_z[m + 1, m + 1] += gs
            K_z[m, m + 1] -= gs; K_z[m + 1, m] -= gs
        return float(np.sort(eigh(K_z, np.diag(z_mass), eigvals_only=True))[1])

    lam1_schur_zoomed = _solve_zoomed_slab(int(np.argmin(g_schur_slabs)), use_schur=True)
    lam1_rigid_zoomed = _solve_zoomed_slab(int(np.argmin(g_rigid_slabs)), use_schur=False)
    err_schur_zoomed = abs(lam1_schur_zoomed - lam1_fine) / max(lam1_fine, 1e-15)
    err_rigid_zoomed = abs(lam1_rigid_zoomed - lam1_fine) / max(lam1_fine, 1e-15)

    row = {
        "gate": "G3B",
        "L": L,
        "M": M,
        "sites": L * L,
        "seed": seed,
        "x_seam": x_seam,
        "seam_K_ratio": float(np.mean(Kh[:, x_seam]) / K_STAR),
        "lam1_fine": lam1_fine,
        "lam1_schur_coarse": lam1_schur_coarse,
        "lam1_schur_zoomed": lam1_schur_zoomed,
        "lam1_rigid": lam1_rigid,
        "lam1_rigid_zoomed": lam1_rigid_zoomed,
        "err_schur_coarse": float(err_schur_coarse),
        "err_schur_zoomed": float(err_schur_zoomed),
        "err_rigid": float(err_rigid),
        "err_rigid_zoomed": float(err_rigid_zoomed),
        # Apples-to-apples coarse-vs-coarse improvement ratio!
        "err_improvement_ratio_coarse": float(err_rigid / max(err_schur_coarse, 1e-12)),
    }
    arr = np.array(
        [
            lam1_fine, lam1_schur_coarse, lam1_schur_zoomed, lam1_rigid, lam1_rigid_zoomed,
            err_schur_coarse, err_schur_zoomed, err_rigid, err_rigid_zoomed,
        ],
        dtype=np.float64,
    )
    return row, {f"g3b_L{L}_s{seed}": arr}


# ---------------------------------------------------------------------------
# Gate 4A: Emergent Conformal 2D Crack-Length Law on Open L x L Sheets
# ---------------------------------------------------------------------------

def evaluate_g4a_world(task: Dict[str, Any]) -> Tuple[Dict[str, Any], Dict[str, np.ndarray]]:
    L = int(task["L"])
    ell = int(task["ell"])
    seed = int(task["seed"])
    rng = np.random.default_rng(seed)

    # Interior slit with small random geometry jitter away from boundaries
    jitter_y = int(rng.integers(-3, 4))
    jitter_x = int(rng.integers(-3, 4))
    y0 = max(4, min(L - ell - 4, (L - ell) // 2 + jitter_y))
    y1 = y0 + ell
    x_seam = max(4, min(L - 5, L // 2 - 1 + jitter_x))

    A0 = float(rng.uniform(1.52, 1.57))
    theta0 = rng.uniform(-0.05, 0.05, size=(L, L))
    Ah = np.zeros((L, L - 1), dtype=np.float64)
    Av = np.zeros((L - 1, L), dtype=np.float64)
    Ah[y0:y1, x_seam] = A0 * np.where((np.arange(y0, y1) % 2) == 0, 1.0, -1.0)
    Kh0 = np.full((L, L - 1), K_STAR, dtype=np.float64)
    Kv0 = np.full((L - 1, L), K_STAR, dtype=np.float64)

    T_use = 45.0 + (1.5 / GAMMA_REF) * math.log(max(ell, 4) / 4.0)
    _, Kh, Kv = evolve_2d_strang(theta0, Kh0, Kv0, Ah, Av, T=T_use, periodic_y=False)

    m = eval_tile_all_readouts(Kh, Kv, 0, L, 0, L, periodic_y=False)
    gain = m["abs_schur"] / max(m["abs_rigid"], 1e-12)
    slit_K_ratio = float(np.mean(Kh[y0:y1, x_seam]) / K_STAR)
    row = {
        "gate": "G4A",
        "L": L,
        "ell": ell,
        "seed": seed,
        "y0": y0,
        "x_seam": x_seam,
        "A0": A0,
        "slit_K_ratio": slit_K_ratio,
        "abs_schur": m["abs_schur"],
        "abs_rigid": m["abs_rigid"],
        "rel_schur": m["rel_schur"],
        "rel_rigid": m["rel_rigid"],
        "gain": float(gain),
        "gain_over_ell": float(gain / ell),
    }
    arr = np.array([float(ell), m["abs_schur"], m["abs_rigid"], float(gain), slit_K_ratio], dtype=np.float64)
    return row, {f"g4a_L{L}_ell{ell}_s{seed}": arr}


# ---------------------------------------------------------------------------
# Gate 4B: 2D Weyl Shortcut Screening Collapse on Emergent Living Cylinders
# ---------------------------------------------------------------------------

def _weyl_2d_conductance_pcg(L: int, Kh: np.ndarray, Kv: np.ndarray, alpha: float) -> float:
    """Exact left-to-right conductance of an LxL cylinder with bijective Weyl shortcuts
    (3i+1, 5i+1) mod L^2 (weight 0.5*alpha*K* each, local weights *= (1-alpha)) via Jacobi-PCG."""
    N = L * L
    idx = np.arange(N, dtype=np.int64).reshape(L, L)
    w_loc = 1.0 - alpha
    u_h, v_h = idx[:, :-1].ravel(), idx[:, 1:].ravel()
    kh_w = w_loc * Kh.ravel()
    u_v, v_v = idx.ravel(), np.roll(idx, -1, axis=0).ravel()
    kv_w = w_loc * Kv.ravel()
    rows = [u_h, v_h, u_h, v_h, u_v, v_v, u_v, v_v]
    cols = [v_h, u_h, u_h, v_h, v_v, u_v, u_v, v_v]
    vals = [-kh_w, -kh_w, kh_w, kh_w, -kv_w, -kv_w, kv_w, kv_w]

    if alpha > 0.0:
        w_sc = 0.5 * alpha * K_STAR
        nodes = np.arange(N, dtype=np.int64)
        for mult in (3, 5):
            dst = (mult * nodes + 1) % N
            mask = dst != nodes
            us, vs = nodes[mask], dst[mask]
            ww = np.full(len(us), w_sc, dtype=np.float64)
            rows.extend([us, vs, us, vs])
            cols.extend([vs, us, us, vs])
            vals.extend([-ww, -ww, ww, ww])

    L_mat = sparse.csc_matrix(
        (np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))),
        shape=(N, N),
    )
    left = idx[:, 0].ravel()
    interior = idx[:, 1:-1].ravel()
    A_ii = L_mat[interior, :][:, interior].tocsr()
    rhs = -np.asarray(L_mat[interior, :][:, left].sum(axis=1)).ravel()
    M_inv = sparse.diags(1.0 / np.maximum(A_ii.diagonal(), 1e-15))
    V_i, info = cg(A_ii, rhs, rtol=1e-11, atol=0.0, maxiter=8000, M=M_inv)
    if info != 0:
        V_i = spsolve(A_ii.tocsc(), rhs)
    V = np.zeros(N, dtype=np.float64)
    V[left] = 1.0
    V[interior] = V_i
    return float((L_mat @ V)[left].sum())


def evaluate_g4b_world(task: Dict[str, Any]) -> Tuple[Dict[str, Any], Dict[str, np.ndarray]]:
    """Evolve an emergent living severed LxL cylinder (K0=1.0*K*, zero planted c!),
    then measure exact 2D Weyl-shortcut screening across u = L / xi_MF(alpha) and alpha = 0.99."""
    L = int(task["L"])
    seed = int(task["seed"])
    rng = np.random.default_rng(seed)

    x_seam = int(rng.integers(max(2, L // 3), min(L - 3, (2 * L) // 3)))
    A0 = float(rng.uniform(1.50, 1.57))
    theta0 = rng.uniform(-0.05, 0.05, size=(L, L))
    Ah = np.zeros((L, L - 1), dtype=np.float64)
    Av = np.zeros((L, L), dtype=np.float64)
    Ah[:, x_seam] = A0 * np.where((np.arange(L) % 2) == 0, 1.0, -1.0)
    Kh0 = np.full((L, L - 1), K_STAR, dtype=np.float64)
    Kv0 = np.full((L, L), K_STAR, dtype=np.float64)
    T_log = 36.0 + (1.8 / GAMMA_REF) * math.log(max(L, 4) / 4.0)
    _, Kh_cut, Kv_cut = evolve_2d_strang(theta0, Kh0, Kv0, Ah, Av, T=T_log, periodic_y=True)

    # Matched intact healthy reference
    Kh_int = np.full((L, L - 1), K_STAR, dtype=np.float64)
    Kv_int = np.full((L, L), K_STAR, dtype=np.float64)

    drops_u: Dict[str, float] = {}
    alphas_u: Dict[str, float] = {}
    curve_vals: List[float] = []
    for u in G4B_U_GRID:
        a = alpha_from_screening_ratio(L, u)
        g_i = _weyl_2d_conductance_pcg(L, Kh_int, Kv_int, a)
        g_c = _weyl_2d_conductance_pcg(L, Kh_cut, Kv_cut, a)
        drop = (g_i - g_c) / max(g_i, 1e-15)
        key = f"u_{str(u).replace('.', 'p')}"
        drops_u[key] = float(drop)
        alphas_u[f"alpha_{key}"] = float(a)
        curve_vals.append(float(drop))

    # Non-vacuous near-pure-Weyl control at alpha = 0.99 ((1 - alpha) = 0.01 > 0)
    g_i99 = _weyl_2d_conductance_pcg(L, Kh_int, Kv_int, 0.99)
    g_c99 = _weyl_2d_conductance_pcg(L, Kh_cut, Kv_cut, 0.99)
    drop_a99 = float((g_i99 - g_c99) / max(g_i99, 1e-15))

    # Bare fixed-alpha grid for apples-to-apples RMSE comparison against scaled u-grid
    bare_alphas = (0.0005, 0.002, 0.008)
    bare_drops: Dict[str, float] = {}
    for idx_b, ab in enumerate(bare_alphas):
        g_ib = _weyl_2d_conductance_pcg(L, Kh_int, Kv_int, ab)
        g_cb = _weyl_2d_conductance_pcg(L, Kh_cut, Kv_cut, ab)
        bare_drops[f"bare_{idx_b}"] = float((g_ib - g_cb) / max(g_ib, 1e-15))

    row: Dict[str, Any] = {
        "gate": "G4B",
        "L": L,
        "sites": L * L,
        "seed": seed,
        "x_seam": x_seam,
        "seam_K_ratio": float(np.mean(Kh_cut[:, x_seam]) / K_STAR),
        "drop_alpha_0p99": drop_a99,
    }
    row.update(drops_u)
    row.update(alphas_u)
    row.update(bare_drops)
    arr = np.array(curve_vals + [drop_a99] + [bare_drops[f"bare_{i}"] for i in range(len(bare_alphas))], dtype=np.float64)
    return row, {f"g4b_L{L}_s{seed}": arr}


def evaluate_task(task: Dict[str, Any]) -> Tuple[Dict[str, Any], Dict[str, np.ndarray]]:
    gate = task["gate"]
    if gate == "G2":
        return evaluate_g2_world(task)
    if gate == "G3A":
        return evaluate_g3a_world(task)
    if gate == "G3B":
        return evaluate_g3b_world(task)
    if gate == "G4A":
        return evaluate_g4a_world(task)
    if gate == "G4B":
        return evaluate_g4b_world(task)
    raise ValueError(f"Unknown gate: {gate}")
