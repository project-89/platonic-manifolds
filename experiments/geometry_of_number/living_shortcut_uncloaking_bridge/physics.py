"""Core living-lattice physics engine for Experiment R-J19 (`living_shortcut_uncloaking_bridge`).

Zero neural networks. All dynamics obey exact Foundation U(1) CliffordCLR (dK/dt != 0)
at r_eff = 5.0 (K* = 1.4742702965...), co-evolving BOTH local bonds and nonlocal shortcuts
(or zero-grid scrambled graphs) under one unified zero-work gradient flow of Free Coherence Capital.
"""
from __future__ import annotations

import math
from typing import Any, Dict, List, Tuple

import numpy as np
from scipy import sparse
from scipy.linalg import eigh
from scipy.sparse.linalg import cg, spsolve
from scipy.special import ive

from worlds import G4B_COARSE_DRAWS, TaskSpec

# Exact Foundation U(1) CliffordCLR constants
R_EFF = 5.0
K_FLOOR = 1e-12

# Unified Bridge operating point (Gates 1, 2, 3): zero gauge A=0, unpinned, full K(0)=K*
ETA_K_BRIDGE = 1.0
ETA_TH_BRIDGE = 0.5  # ratio eta_K / eta_th = 2.0
DELTA_PHI_SUPER = 2.5  # O(1) non-hilltop contrast (sin = 0.5985, cos = -0.8011)
DELTA_PHI_SUB = 0.45   # strictly subcritical decoy (cos = 0.9004 > 4/5)
T_BRIDGE = 40.0
T_BRIDGE_L32 = 160.0   # Longer finite-size settling horizon at L=32 (2/L wall contribution)
DT_K_BRIDGE = 0.05
TH_SUBSTEPS_BRIDGE = 2

# Local-sheet closure operating point (Gate 4, exact R-J18 parameters)
ETA_TH_LOCAL = 4.0
ETA_K_LOCAL = 0.5
A0_SEAM = 1.55


# ---------------------------------------------------------------------------
# Exact Foundation U(1) CliffordCLR Primitives & Variational Free Capital
# ---------------------------------------------------------------------------

def R_U1_ive(K: np.ndarray | float) -> np.ndarray | float:
    scalar = np.isscalar(K)
    arr = np.asarray(K, dtype=np.float64)
    out = np.zeros_like(arr, dtype=np.float64)
    mask = arr > 1e-14
    if np.any(mask):
        km = arr[mask]
        out[mask] = ive(1, km) / ive(0, km)
    return float(out) if scalar else out


def R_U1(K: np.ndarray | float) -> np.ndarray | float:
    """Exact 14-stage Gauss continued fraction for I_1(K)/I_0(K) on [0, 3.0], exact ive fallback > 3.0."""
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
    """Exact variational bond-maintenance cost U_r(K) = int_0^K (2 s / (r_eff * R_U1(s))) ds."""
    K_arr = np.asarray(K, dtype=np.float64)
    s = 0.5 * K_arr[..., None] * (1.0 + _GL_X)
    r0 = R_U1(s)
    f = np.where(s > 1e-9, (2.0 * s) / (r_eff * np.maximum(r0, 1e-30)), 4.0 / r_eff)
    return 0.5 * K_arr * np.sum(_GL_W * f, axis=-1)


def alpha_from_screening_ratio(L: int, u: float) -> float:
    if u <= 0.0:
        return 0.0
    s = math.sinh(0.5 * u / float(L))
    t = 2.0 * s * s
    return t / (1.0 + t)


def lean_separatrix_bounds(
    eta_K: float = ETA_K_BRIDGE,
    eta_th: float = ETA_TH_BRIDGE,
    phi_0: float = DELTA_PHI_SUPER,
    r_eff: float = R_EFF,
    K_0: float = K_STAR,
) -> Dict[str, float]:
    """Conservative two-sided mean-field per-site cross-degree sufficient bounds from Lean Theorems 4 & 5."""
    phi_crit = math.acos(4.0 / r_eff)
    d_cross_lower = (eta_K / eta_th) * (phi_0 - 0.5 * math.pi) / (r_eff * K_0)
    gamma_max = eta_K * (0.5 + 2.0 / r_eff)
    t_star = math.log(2.0) / gamma_max
    s_min = min(math.sin(phi_crit), math.sin(phi_0))
    d_cross_upper = (phi_0 - phi_crit) / (eta_th * K_0 * s_min * t_star)
    return {
        "phi_crit": phi_crit,
        "d_cross_lower": d_cross_lower,
        "d_cross_upper": d_cross_upper,
        "cos_subcrit_045": math.cos(DELTA_PHI_SUB),
    }


# ---------------------------------------------------------------------------
# General Arbitrary-BondGraph Free Capital, RK2 Reference & Strang-Split Flow
# ---------------------------------------------------------------------------

def free_capital_graph(theta: np.ndarray, u: np.ndarray, v: np.ndarray, K: np.ndarray) -> float:
    diff = theta[v] - theta[u]
    return float(np.sum(K * np.cos(diff) - clr_cost_u1(K, R_EFF)))


def _graph_rhs(
    theta: np.ndarray,
    K: np.ndarray,
    u: np.ndarray,
    v: np.ndarray,
    eta_th: float,
    eta_K: float,
) -> Tuple[np.ndarray, np.ndarray, float]:
    diff = theta[v] - theta[u]
    f_e = K * np.sin(diff)
    grad_phi = np.zeros_like(theta)
    np.add.at(grad_phi, u, -f_e)
    np.add.at(grad_phi, v, f_e)
    # Note: d(theta)/dt = -eta_th * grad_phi = eta_th * sum_{e=(i,j)} K_e sin(theta_j - theta_i)
    dtheta = -eta_th * grad_phi
    c_e = np.cos(diff)
    r0 = R_U1(K)
    dK = eta_K * (c_e * r0 - (2.0 / R_EFF) * K)
    # Exact instantaneous free-capital ascent rate dF/dt (Lean Theorem 1)
    mob = eta_K * r0
    slope = np.where(K > 1e-12, (2.0 * K) / (R_EFF * np.maximum(r0, 1e-30)), 4.0 / R_EFF)
    diss = float(eta_th * np.sum(grad_phi * grad_phi) + np.sum(mob * (slope - c_e) ** 2))
    return dtheta, dK, diss


def evolve_graph_rk2(
    theta0: np.ndarray,
    K0: np.ndarray,
    u: np.ndarray,
    v: np.ndarray,
    *,
    eta_th: float = ETA_TH_BRIDGE,
    eta_K: float = ETA_K_BRIDGE,
    T: float = 2.0,
    dt: float = 0.005,
) -> Dict[str, Any]:
    """Independent unsplit classical RK2 (Heun) integrator on any finite BondGraph."""
    theta = theta0.astype(np.float64).copy()
    K = K0.astype(np.float64).copy()
    n_steps = max(1, int(round(T / dt)))
    h = T / n_steps

    F_prev = free_capital_graph(theta, u, v, K)
    F_init = F_prev
    int_diss = 0.0
    mono_violations = 0
    max_neg_step = 0.0

    for _ in range(n_steps):
        dth1, dK1, diss1 = _graph_rhs(theta, K, u, v, eta_th, eta_K)
        th_p = theta + h * dth1
        K_p = np.maximum(K_FLOOR, K + h * dK1)
        dth2, dK2, diss2 = _graph_rhs(th_p, K_p, u, v, eta_th, eta_K)
        theta = theta + 0.5 * h * (dth1 + dth2)
        K = np.maximum(K_FLOOR, K + 0.5 * h * (dK1 + dK2))
        F_cur = free_capital_graph(theta, u, v, K)
        dF_step = F_cur - F_prev
        if dF_step < -1e-11:
            mono_violations += 1
            max_neg_step = max(max_neg_step, -dF_step)
        int_diss += 0.5 * h * (diss1 + diss2)
        F_prev = F_cur

    dF_total = F_prev - F_init
    bal_rel = abs(dF_total - int_diss) / max(abs(dF_total), 1e-12)
    return {
        "theta": theta,
        "K": K,
        "F_init": F_init,
        "F_final": F_prev,
        "dF_total": dF_total,
        "int_diss": int_diss,
        "bal_rel": bal_rel,
        "mono_violations": mono_violations,
        "max_neg_step": max_neg_step,
        "work_auto": 0.0,
    }


def evolve_graph_split_euler(
    theta0: np.ndarray,
    K0: np.ndarray,
    u: np.ndarray,
    v: np.ndarray,
    *,
    eta_th: float = ETA_TH_BRIDGE,
    eta_K: float = ETA_K_BRIDGE,
    T: float = T_BRIDGE,
    dt_K: float = DT_K_BRIDGE,
    th_substeps: int = TH_SUBSTEPS_BRIDGE,
    living_mask: np.ndarray | None = None,
) -> Tuple[np.ndarray, np.ndarray]:
    """Symmetric split-step Euler (first-order accurate) coupled (theta, K) integrator on any finite BondGraph."""
    theta = theta0.astype(np.float64).copy()
    K = K0.astype(np.float64).copy()
    n_outer = max(1, int(round(T / dt_K)))
    h_K = T / n_outer
    half_sub = max(1, th_substeps // 2)
    h_th = h_K / (2 * half_sub)
    c_th = h_th * eta_th
    c_K = h_K * eta_K
    decay = 2.0 / R_EFF
    dth = np.empty_like(theta)

    for _ in range(n_outer):
        for _ in range(half_sub):
            f_e = K * np.sin(theta[v] - theta[u])
            dth.fill(0.0)
            np.add.at(dth, u, f_e)
            np.add.at(dth, v, -f_e)
            theta += c_th * dth
        d_e = theta[v] - theta[u]
        if living_mask is None:
            K = np.maximum(K_FLOOR, K + c_K * (np.cos(d_e) * R_U1(K) - decay * K))
        else:
            Km = K[living_mask]
            K[living_mask] = np.maximum(
                K_FLOOR, Km + c_K * (np.cos(d_e[living_mask]) * R_U1(Km) - decay * Km)
            )
        for _ in range(half_sub):
            f_e = K * np.sin(theta[v] - theta[u])
            dth.fill(0.0)
            np.add.at(dth, u, f_e)
            np.add.at(dth, v, -f_e)
            theta += c_th * dth

    return theta, K


# ---------------------------------------------------------------------------
# 2D Periodic-y Lattice + Weyl Shortcuts Helpers & Exact Conductance Solvers
# ---------------------------------------------------------------------------

def build_weyl_shortcut_pool(L: int, mults: Tuple[int, ...] = (3, 5)) -> Tuple[np.ndarray, np.ndarray]:
    """Deterministic bijective Weyl shortcut pool (m*i + 1) mod L^2 excluding self-loops."""
    N = L * L
    nodes = np.arange(N, dtype=np.int64)
    u_list, v_list = [], []
    for m in mults:
        dst = (m * nodes + 1) % N
        mask = dst != nodes
        u_list.append(nodes[mask])
        v_list.append(dst[mask])
    return np.concatenate(u_list), np.concatenate(v_list)


def build_2d_local_edges_periodic_y(L: int) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    idx = np.arange(L * L, dtype=np.int64).reshape(L, L)
    uh, vh = idx[:, :-1].ravel(), idx[:, 1:].ravel()
    uv, vv = idx.ravel(), np.roll(idx, -1, axis=0).ravel()
    return uh, vh, uv, vv


def total_graph_lr_conductance(
    L: int,
    Kh: np.ndarray,
    Kv: np.ndarray,
    sc_u: np.ndarray,
    sc_v: np.ndarray,
    K_sc: np.ndarray,
    *,
    force_direct: bool = False,
) -> float:
    """Exact left-column (V=1) to right-column (V=0) effective conductance on periodic-y 2D + shortcuts."""
    N = L * L
    idx = np.arange(N, dtype=np.int64).reshape(L, L)
    u_h, v_h = idx[:, :-1].ravel(), idx[:, 1:].ravel()
    kh_w = Kh.ravel()
    u_v, v_v = idx.ravel(), np.roll(idx, -1, axis=0).ravel()
    kv_w = Kv.ravel()
    rows = [u_h, v_h, u_h, v_h, u_v, v_v, u_v, v_v]
    cols = [v_h, u_h, u_h, v_h, v_v, u_v, u_v, v_v]
    vals = [-kh_w, -kh_w, kh_w, kh_w, -kv_w, -kv_w, kv_w, kv_w]
    if len(sc_u) > 0:
        rows.extend([sc_u, sc_v, sc_u, sc_v])
        cols.extend([sc_v, sc_u, sc_u, sc_v])
        vals.extend([-K_sc, -K_sc, K_sc, K_sc])
    L_mat = sparse.csc_matrix(
        (np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))),
        shape=(N, N),
    )
    left = idx[:, 0].ravel()
    interior = idx[:, 1:-1].ravel()
    A_ii = L_mat[interior, :][:, interior]
    rhs = -np.asarray(L_mat[interior, :][:, left].sum(axis=1)).ravel()
    if force_direct:
        V_i = spsolve(A_ii.tocsc(), rhs)
    else:
        A_csr = A_ii.tocsr()
        M_inv = sparse.diags(1.0 / np.maximum(A_csr.diagonal(), 1e-15))
        V_i, info = cg(A_csr, rhs, rtol=1e-11, atol=0.0, maxiter=8000, M=M_inv)
        if info != 0:
            V_i = spsolve(A_ii.tocsc(), rhs)
    V = np.zeros(N, dtype=np.float64)
    V[left] = 1.0
    V[interior] = V_i
    return float((L_mat @ V)[left].sum())


def open_2d_lr_conductance(Kh: np.ndarray, Kv: np.ndarray) -> float:
    """Exact direct sparse-LU left-to-right conductance on an open-BC H x W 2D sheet."""
    H, Wm1 = Kh.shape
    W = Wm1 + 1
    Wi = W - 2
    n_i = H * Wi
    idx = np.arange(n_i, dtype=np.int64).reshape(H, Wi)
    diag = (Kh[:, :-1] + Kh[:, 1:]).copy()
    diag[:-1, :] += Kv[:, 1:-1]
    diag[1:, :] += Kv[:, 1:-1]
    rows = [
        idx.ravel(),
        idx[:, :-1].ravel(),
        idx[:, 1:].ravel(),
        idx[:-1, :].ravel(),
        idx[1:, :].ravel(),
    ]
    cols = [
        idx.ravel(),
        idx[:, 1:].ravel(),
        idx[:, :-1].ravel(),
        idx[1:, :].ravel(),
        idx[:-1, :].ravel(),
    ]
    vals = [
        diag.ravel(),
        -Kh[:, 1:-1].ravel(),
        -Kh[:, 1:-1].ravel(),
        -Kv[:, 1:-1].ravel(),
        -Kv[:, 1:-1].ravel(),
    ]
    A = sparse.csc_matrix(
        (np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))),
        shape=(n_i, n_i),
    )
    rhs = np.zeros((H, Wi), dtype=np.float64)
    rhs[:, 0] = Kh[:, 0]
    V = spsolve(A, rhs.ravel()).reshape(H, Wi)
    return float(np.sum(Kh[:, 0] * (1.0 - V[:, 0])))


def periodic_2d_lr_conductance(Kh: np.ndarray, Kv: np.ndarray) -> float:
    """Exact direct sparse-LU left-to-right conductance on a periodic-y H x W 2D cylinder."""
    H, Wm1 = Kh.shape
    W = Wm1 + 1
    Wi = W - 2
    n_i = H * Wi
    idx = np.arange(n_i, dtype=np.int64).reshape(H, Wi)
    kv_in = Kv[:, 1:-1]
    diag = Kh[:, :-1] + Kh[:, 1:] + kv_in + np.roll(kv_in, 1, axis=0)
    idx_dn = np.roll(idx, -1, axis=0)
    rows = [
        idx.ravel(),
        idx[:, :-1].ravel(),
        idx[:, 1:].ravel(),
        idx.ravel(),
        idx_dn.ravel(),
    ]
    cols = [
        idx.ravel(),
        idx[:, 1:].ravel(),
        idx[:, :-1].ravel(),
        idx_dn.ravel(),
        idx.ravel(),
    ]
    vals = [
        diag.ravel(),
        -Kh[:, 1:-1].ravel(),
        -Kh[:, 1:-1].ravel(),
        -kv_in.ravel(),
        -kv_in.ravel(),
    ]
    A = sparse.csc_matrix(
        (np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))),
        shape=(n_i, n_i),
    )
    rhs = np.zeros((H, Wi), dtype=np.float64)
    rhs[:, 0] = Kh[:, 0]
    V = spsolve(A, rhs.ravel()).reshape(H, Wi)
    return float(np.sum(Kh[:, 0] * (1.0 - V[:, 0])))


def evolve_2d_bridge_sheet(
    L: int,
    sc_u: np.ndarray,
    sc_v: np.ndarray,
    *,
    delta_phi: float = DELTA_PHI_SUPER,
    living_sc: bool = True,
    weaken_wall: float = 1.0,
    eta_th: float = ETA_TH_BRIDGE,
    eta_K: float = ETA_K_BRIDGE,
    T: float = T_BRIDGE,
    dt_K: float = DT_K_BRIDGE,
    th_substeps: int = TH_SUBSTEPS_BRIDGE,
    seed: int = 0,
) -> Dict[str, Any]:
    """Zero-gauge (A=0), completely unpinned (pin_lr=False) 2D sheet + Weyl shortcuts,
    ALL local & shortcut bonds initialized at K* (except explicit subcritical decoy test)."""
    x_wall = L // 2 - 1
    rng = np.random.default_rng(seed)
    theta = rng.uniform(-0.08, 0.08, size=(L, L))
    theta[:, x_wall + 1 :] += delta_phi
    Kh = np.full((L, L - 1), K_STAR, dtype=np.float64)
    Kh[:, x_wall] *= weaken_wall
    Kv = np.full((L, L), K_STAR, dtype=np.float64)
    K_sc = np.full(len(sc_u), K_STAR, dtype=np.float64)

    # Record exact initial Free Coherence Capital on the full 2D+shortcut BondGraph
    uh, vh, uv, vv = build_2d_local_edges_periodic_y(L)
    u_all = np.concatenate([uh, uv, sc_u]) if len(sc_u) > 0 else np.concatenate([uh, uv])
    v_all = np.concatenate([vh, vv, sc_v]) if len(sc_u) > 0 else np.concatenate([vh, vv])
    K0_all = np.concatenate([Kh.ravel(), Kv.ravel(), K_sc]) if len(sc_u) > 0 else np.concatenate([Kh.ravel(), Kv.ravel()])
    F0 = free_capital_graph(theta.ravel(), u_all, v_all, K0_all)

    n_outer = max(1, int(round(T / dt_K)))
    h_K = T / n_outer
    half_sub = max(1, th_substeps // 2)
    h_th = h_K / (2 * half_sub)
    c_th = h_th * eta_th
    c_K = h_K * eta_K
    decay = 2.0 / R_EFF
    dth = np.empty((L, L), dtype=np.float64)

    def _step_th() -> None:
        dh = theta[:, 1:] - theta[:, :-1]
        dv = np.roll(theta, -1, axis=0) - theta
        fh = Kh * np.sin(dh)
        fv = Kv * np.sin(dv)
        dth.fill(0.0)
        dth[:, :-1] += fh
        dth[:, 1:] -= fh
        dth[:] += fv
        dth[:] -= np.roll(fv, 1, axis=0)
        if len(sc_u) > 0:
            tf = theta.ravel()
            fsc = K_sc * np.sin(tf[sc_v] - tf[sc_u])
            df = dth.ravel()
            np.add.at(df, sc_u, fsc)
            np.add.at(df, sc_v, -fsc)
        theta[:] += c_th * dth

    for _ in range(n_outer):
        for _ in range(half_sub):
            _step_th()
        dh = theta[:, 1:] - theta[:, :-1]
        dv = np.roll(theta, -1, axis=0) - theta
        Kh = np.maximum(K_FLOOR, Kh + c_K * (np.cos(dh) * R_U1(Kh) - decay * Kh))
        Kv = np.maximum(K_FLOOR, Kv + c_K * (np.cos(dv) * R_U1(Kv) - decay * Kv))
        if living_sc and len(sc_u) > 0:
            tf = theta.ravel()
            dsc = tf[sc_v] - tf[sc_u]
            K_sc = np.maximum(K_FLOOR, K_sc + c_K * (np.cos(dsc) * R_U1(K_sc) - decay * K_sc))
        for _ in range(half_sub):
            _step_th()

    KT_all = np.concatenate([Kh.ravel(), Kv.ravel(), K_sc]) if len(sc_u) > 0 else np.concatenate([Kh.ravel(), Kv.ravel()])
    FT = free_capital_graph(theta.ravel(), u_all, v_all, KT_all)

    g_cur = total_graph_lr_conductance(L, Kh, Kv, sc_u, sc_v, K_sc)
    g_hom = L * K_STAR / float(L - 1)
    is_cross = ((sc_u % L) <= x_wall) != ((sc_v % L) <= x_wall)
    is_intra = ~is_cross
    zL = np.mean(np.exp(1j * theta[:, : x_wall + 1]))
    zR = np.mean(np.exp(1j * theta[:, x_wall + 1 :]))
    phase_sep = abs(math.atan2(float(np.imag(zR * np.conj(zL))), float(np.real(zR * np.conj(zL)))))

    return {
        "g_cur": g_cur,
        "g_hom": g_hom,
        "g_rel": g_cur / g_hom,
        "wall_k_rel": float(np.mean(Kh[:, x_wall]) / K_STAR),
        "bulk_k_rel": float(np.mean(np.delete(Kh, x_wall, axis=1)) / K_STAR),
        "cross_k_rel": float(np.mean(K_sc[is_cross]) / K_STAR) if np.any(is_cross) else 0.0,
        "cross_max_rel": float(np.max(K_sc[is_cross]) / K_STAR) if np.any(is_cross) else 0.0,
        "intra_k_rel": float(np.mean(K_sc[is_intra]) / K_STAR) if np.any(is_intra) else 1.0,
        "n_cross": int(np.sum(is_cross)),
        "n_intra": int(np.sum(is_intra)),
        "phase_sep": phase_sep,
        "dF": FT - F0,
    }


def evolve_2d_emergent_gauge_sheet(
    L: int,
    *,
    Ah: np.ndarray,
    periodic_y: bool,
    T: float,
    seed: int,
    eta_th: float = ETA_TH_LOCAL,
    eta_K: float = ETA_K_LOCAL,
    dt_K: float = 0.05,
    th_substeps: int = 4,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Exact R-J18 living emergent 2D sheet evolution for Gate 4 local-sheet closure."""
    rng = np.random.default_rng(seed)
    theta = rng.uniform(-0.05, 0.05, size=(L, L))
    theta[:, 0] = 0.0
    theta[:, -1] = 0.0
    Kh = np.full((L, L - 1), K_STAR, dtype=np.float64)
    Kv = np.full((L, L) if periodic_y else (L - 1, L), K_STAR, dtype=np.float64)

    n_outer = max(1, int(round(T / dt_K)))
    h_K = T / n_outer
    half_sub = max(1, th_substeps // 2)
    h_th = h_K / (2 * half_sub)
    c_th = h_th * eta_th
    c_K = h_K * eta_K
    decay = 2.0 / R_EFF
    dth = np.empty((L, L), dtype=np.float64)

    def _step_th() -> None:
        dh = theta[:, 1:] - theta[:, :-1] - Ah
        dv = (np.roll(theta, -1, axis=0) - theta) if periodic_y else (theta[1:, :] - theta[:-1, :])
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
        theta[:, 1:-1] += c_th * dth[:, 1:-1]

    for _ in range(n_outer):
        for _ in range(half_sub):
            _step_th()
        dh = theta[:, 1:] - theta[:, :-1] - Ah
        dv = (np.roll(theta, -1, axis=0) - theta) if periodic_y else (theta[1:, :] - theta[:-1, :])
        Kh = np.maximum(K_FLOOR, Kh + c_K * (np.cos(dh) * R_U1(Kh) - decay * Kh))
        Kv = np.maximum(K_FLOOR, Kv + c_K * (np.cos(dv) * R_U1(Kv) - decay * Kv))
        for _ in range(half_sub):
            _step_th()

    return theta, Kh, Kv


# ---------------------------------------------------------------------------
# Zero-Grid Scrambled 2-Community / ER Graph Builder & Deterministic Fiedler
# ---------------------------------------------------------------------------

def laplacian_fiedler_deterministic(
    N: int, u: np.ndarray, v: np.ndarray, weights: np.ndarray
) -> Tuple[float, float, np.ndarray]:
    """Exact dense symmetric eigendecomposition with canonical sign fixing on v2."""
    rows = np.concatenate([u, v, u, v])
    cols = np.concatenate([v, u, u, v])
    vals = np.concatenate([-weights, -weights, weights, weights])
    L_mat = sparse.csc_matrix((vals, (rows, cols)), shape=(N, N)).toarray()
    evals, evecs = eigh(L_mat)
    v2 = evecs[:, 1].copy()
    idx_max = int(np.argmax(np.abs(v2)))
    if v2[idx_max] < 0.0:
        v2 = -v2
    return float(evals[1]), float(evals[2]), v2


def generate_connected_scrambled_graph(
    N: int, d_avg: float, d_out: float, seed: int
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, float, float, np.ndarray]:
    """Generate a strictly connected scrambled 2-block graph (min_deg >= 2, lambda_2 > 0.15)."""
    half = N // 2
    d_in = d_avg - d_out
    if d_in <= 0.0 or d_out <= 0.0:
        raise ValueError(f"Invalid SBM degrees: d_avg={d_avg}, d_out={d_out}")
    p_in = d_in / float(half - 1)
    p_out = d_out / float(half)
    rng = np.random.default_rng(seed)

    for attempt in range(64):
        u_l, v_l = [], []
        for c0 in (0, half):
            ii, jj = np.triu_indices(half, k=1)
            keep = rng.random(len(ii)) < p_in
            u_l.append(c0 + ii[keep])
            v_l.append(c0 + jj[keep])
        ii, jj = np.meshgrid(np.arange(half), np.arange(half, N), indexing="ij")
        ii, jj = ii.ravel(), jj.ravel()
        keep = rng.random(len(ii)) < p_out
        u_cross, v_cross = ii[keep], jj[keep]
        if len(u_cross) == 0:
            continue
        u_all = np.concatenate(u_l + [u_cross]).astype(np.int64)
        v_all = np.concatenate(v_l + [v_cross]).astype(np.int64)
        deg = np.bincount(np.concatenate([u_all, v_all]), minlength=N)
        if int(np.min(deg)) < 2:
            continue
        is_cross = np.zeros(len(u_all), dtype=bool)
        is_cross[-len(u_cross) :] = True
        perm = rng.permutation(N)
        u_scr = perm[u_all]
        v_scr = perm[v_all]
        true_lbl = np.zeros(N, dtype=np.int64)
        true_lbl[perm[half:]] = 1
        lam2, lam3, v2 = laplacian_fiedler_deterministic(N, u_scr, v_scr, np.full(len(u_scr), K_STAR))
        if lam2 > 0.15:
            return u_scr, v_scr, is_cross, true_lbl, lam2, lam3, v2
    raise RuntimeError(f"Failed to sample connected graph for N={N}, d_avg={d_avg}, d_out={d_out}, seed={seed}")


# ---------------------------------------------------------------------------
# Gate 1 Spot Checks & ODE Monotone Ascent Verification
# ---------------------------------------------------------------------------

def verify_spot_checks_gate1(seed: int) -> Dict[str, Any]:
    rng = np.random.default_rng(seed)
    ks = np.linspace(0.0, 3.0, 5000)
    gauss_cf_max_err = float(np.max(np.abs(R_U1(ks) - R_U1_ive(ks))))

    # PCG vs direct LU on 32x32 2D + Weyl shortcuts (random positive weights)
    L_pcg = 32
    sc_u_all, sc_v_all = build_weyl_shortcut_pool(L_pcg)
    sel = rng.permutation(len(sc_u_all))[:200]
    su, sv = sc_u_all[sel], sc_v_all[sel]
    Kh = rng.uniform(0.2, 1.5, size=(L_pcg, L_pcg - 1))
    Kv = rng.uniform(0.2, 1.5, size=(L_pcg, L_pcg))
    K_sc = rng.uniform(0.05, 1.5, size=len(su))
    g_pcg = total_graph_lr_conductance(L_pcg, Kh, Kv, su, sv, K_sc, force_direct=False)
    g_lu = total_graph_lr_conductance(L_pcg, Kh, Kv, su, sv, K_sc, force_direct=True)
    pcg_rel_err = abs(g_pcg - g_lu) / max(abs(g_lu), 1e-12)

    # Split-step Euler vs independent unsplit RK2 at operating horizon T=40.0 on 16x16 2D+Weyl
    L_cmp = 16
    u_pool, v_pool = build_weyl_shortcut_pool(L_cmp)
    sel16 = rng.permutation(len(u_pool))[:52]  # deg ~ 0.40
    su16, sv16 = u_pool[sel16], v_pool[sel16]
    uh, vh, uv, vv = build_2d_local_edges_periodic_y(L_cmp)
    u2d = np.concatenate([uh, uv, su16])
    v2d = np.concatenate([vh, vv, sv16])
    th0_2d = rng.uniform(-0.08, 0.08, size=(L_cmp, L_cmp))
    th0_2d[:, L_cmp // 2 :] += DELTA_PHI_SUPER
    K0_2d = np.full(len(u2d), K_STAR, dtype=np.float64)
    rk_2d = evolve_graph_rk2(th0_2d.ravel(), K0_2d, u2d, v2d, T=T_BRIDGE, dt=0.005)
    _, K_se_2d = evolve_graph_split_euler(th0_2d.ravel(), K0_2d, u2d, v2d, T=T_BRIDGE, dt_K=DT_K_BRIDGE, th_substeps=TH_SUBSTEPS_BRIDGE)
    split_2d_K_err = float(np.max(np.abs(K_se_2d - rk_2d["K"])) / K_STAR)
    n_h = L_cmp * (L_cmp - 1)
    n_v = L_cmp * L_cmp
    g_rk_2d = total_graph_lr_conductance(L_cmp, rk_2d["K"][:n_h].reshape(L_cmp, L_cmp - 1), rk_2d["K"][n_h : n_h + n_v].reshape(L_cmp, L_cmp), su16, sv16, rk_2d["K"][n_h + n_v :])
    g_se_2d = total_graph_lr_conductance(L_cmp, K_se_2d[:n_h].reshape(L_cmp, L_cmp - 1), K_se_2d[n_h : n_h + n_v].reshape(L_cmp, L_cmp), su16, sv16, K_se_2d[n_h + n_v :])
    g_hom_16 = L_cmp * K_STAR / float(L_cmp - 1)
    split_2d_G_err = abs(g_se_2d - g_rk_2d) / g_hom_16

    # Split-step Euler vs independent unsplit RK2 at operating horizon T=40.0 on N=64 scrambled graph
    u_sc, v_sc, _, _, _, _, v2_sc = generate_connected_scrambled_graph(64, 12.0, 0.25, seed + 17)
    th0_sc = np.where(v2_sc > np.median(v2_sc), DELTA_PHI_SUPER, 0.0) + rng.uniform(-0.10, 0.10, size=64)
    K0_sc = np.full(len(u_sc), K_STAR, dtype=np.float64)
    rk_sc = evolve_graph_rk2(th0_sc, K0_sc, u_sc, v_sc, T=T_BRIDGE, dt=0.005)
    _, K_se_sc = evolve_graph_split_euler(th0_sc, K0_sc, u_sc, v_sc, T=T_BRIDGE, dt_K=DT_K_BRIDGE, th_substeps=TH_SUBSTEPS_BRIDGE)
    split_sc_K_err = float(np.max(np.abs(K_se_sc - rk_sc["K"])) / K_STAR)
    l2_rk, _, _ = laplacian_fiedler_deterministic(64, u_sc, v_sc, rk_sc["K"])
    l2_se, _, _ = laplacian_fiedler_deterministic(64, u_sc, v_sc, K_se_sc)
    split_sc_l2_err = abs(l2_se - l2_rk)

    bounds = lean_separatrix_bounds()
    return {
        "seed": seed,
        "K_star": K_STAR,
        "gauss_cf_max_err": gauss_cf_max_err,
        "pcg_rel_err": pcg_rel_err,
        "split_2d_K_err": split_2d_K_err,
        "split_2d_G_err": split_2d_G_err,
        "split_sc_K_err": split_sc_K_err,
        "split_sc_l2_err": split_sc_l2_err,
        "lean_bounds": bounds,
    }


def run_ode_gate1(kind: str, size: int, seed: int) -> Dict[str, Any]:
    rng = np.random.default_rng(seed)
    if kind == "2d_weyl":
        L = size
        u_pool, v_pool = build_weyl_shortcut_pool(L)
        n_e = int(round(0.20 * L * L))
        sel = rng.permutation(len(u_pool))[:n_e]
        uh, vh, uv, vv = build_2d_local_edges_periodic_y(L)
        u = np.concatenate([uh, uv, u_pool[sel]])
        v = np.concatenate([vh, vv, v_pool[sel]])
        th = rng.uniform(-0.08, 0.08, size=(L, L))
        th[:, L // 2 :] += DELTA_PHI_SUPER
        theta0 = th.ravel()
    elif kind == "scrambled":
        u, v, _, _, _, _, v2 = generate_connected_scrambled_graph(size, 10.0, 0.30, seed + 31)
        theta0 = np.where(v2 > np.median(v2), DELTA_PHI_SUPER, 0.0) + rng.uniform(-0.10, 0.10, size=size)
    else:
        raise ValueError(f"Unknown ODE Gate 1 kind: {kind}")

    K0 = np.full(len(u), K_STAR, dtype=np.float64)
    r_full = evolve_graph_rk2(theta0, K0, u, v, T=2.0, dt=0.01)
    r_half = evolve_graph_rk2(theta0, K0, u, v, T=2.0, dt=0.005)
    r_qtr = evolve_graph_rk2(theta0, K0, u, v, T=2.0, dt=0.0025)
    return {
        "kind": kind,
        "size": size,
        "seed": seed,
        "dF_qtr": r_qtr["dF_total"],
        "work_auto": r_qtr["work_auto"],
        "mono_violations_qtr": r_qtr["mono_violations"],
        "bal_full": r_full["bal_rel"],
        "bal_half": r_half["bal_rel"],
        "bal_qtr": r_qtr["bal_rel"],
        "rk2_ratio": r_qtr["bal_rel"] / max(r_full["bal_rel"], 1e-15),
    }


# ---------------------------------------------------------------------------
# Gate 2, Gate 3, Gate 4 World Evaluators
# ---------------------------------------------------------------------------

def _auroc(pos_scores: np.ndarray, neg_scores: np.ndarray) -> float:
    """Exact Mann-Whitney AUROC (positive class = cracked, expected higher drop)."""
    p = np.asarray(pos_scores, dtype=np.float64)[:, None]
    n = np.asarray(neg_scores, dtype=np.float64)[None, :]
    return float(np.mean((p > n) + 0.5 * (p == n)))


def evaluate_gate2a(task: TaskSpec) -> Tuple[Dict[str, Any], Dict[str, np.ndarray]]:
    L = int(task.params["L"])
    deg_target = float(task.params["deg"])
    u_pool, v_pool = build_weyl_shortcut_pool(L)
    rng_e = np.random.default_rng(task.seed)
    n_e = max(2, min(len(u_pool), int(round(0.5 * deg_target * L * L))))
    sel = rng_e.permutation(len(u_pool))[:n_e]
    su, sv = u_pool[sel], v_pool[sel]
    deg_actual = 2.0 * len(su) / float(L * L)
    T_use = T_BRIDGE_L32 if L == 32 else T_BRIDGE

    frz = evolve_2d_bridge_sheet(L, su, sv, delta_phi=DELTA_PHI_SUPER, living_sc=False, T=T_use, seed=task.seed + 10_000)
    liv = evolve_2d_bridge_sheet(L, su, sv, delta_phi=DELTA_PHI_SUPER, living_sc=True, T=T_use, seed=task.seed + 10_000)

    row = {
        "gate": "gate2a",
        "world_id": task.world_id,
        "seed": task.seed,
        "L": L,
        "T": T_use,
        "deg_target": deg_target,
        "deg_actual": deg_actual,
        "n_sc_edges": int(len(su)),
        "cross_edge_frac": float(liv["n_cross"] / max(len(su), 1)),
        "frozen_g_rel": frz["g_rel"],
        "frozen_wall_k": frz["wall_k_rel"],
        "frozen_phase_sep": frz["phase_sep"],
        "living_g_rel": liv["g_rel"],
        "living_wall_k": liv["wall_k_rel"],
        "living_bulk_k": liv["bulk_k_rel"],
        "living_cross_k": liv["cross_k_rel"],
        "living_cross_max": liv["cross_max_rel"],
        "living_intra_k": liv["intra_k_rel"],
        "living_phase_sep": liv["phase_sep"],
        "living_dF": liv["dF"],
        "n_cross": liv["n_cross"],
        "n_intra": liv["n_intra"],
        "conductance_contrast": frz["g_rel"] / max(liv["g_rel"], 1e-12),
    }
    return row, {}


def evaluate_gate2a_frozen_cross(task: TaskSpec) -> Tuple[Dict[str, Any], Dict[str, np.ndarray]]:
    """Empirical frozen-shortcut cloaking curve over tiny shortcut counts n_e in {1, 2, 4, 8, 16}."""
    L = int(task.params["L"])
    ne_grid = [int(n) for n in task.params["ne_grid"]]  # type: ignore[union-attr]
    u_pool, v_pool = build_weyl_shortcut_pool(L)
    perm = np.random.default_rng(task.seed).permutation(len(u_pool))
    g_rels: List[float] = []
    for ne in ne_grid:
        sel = perm[:ne]
        res = evolve_2d_bridge_sheet(
            L, u_pool[sel], v_pool[sel], delta_phi=DELTA_PHI_SUPER, living_sc=False,
            T=T_BRIDGE, seed=task.seed + 10_000,
        )
        g_rels.append(res["g_rel"])
    row = {
        "gate": "gate2a_frozen_cross",
        "world_id": task.world_id,
        "seed": task.seed,
        "L": L,
        "ne_grid": ne_grid,
        "g_rels": g_rels,
    }
    return row, {f"{task.world_id}_frz_g_rels": np.asarray(g_rels, dtype=np.float64)}


def evaluate_gate2b_causal(task: TaskSpec) -> Tuple[Dict[str, Any], Dict[str, np.ndarray]]:
    L = int(task.params["L"])
    deg_target = float(task.params["deg"])
    mode = str(task.params["mode"])
    u_pool, v_pool = build_weyl_shortcut_pool(L)
    rng_e = np.random.default_rng(task.seed)
    n_e = max(2, min(len(u_pool), int(round(0.5 * deg_target * L * L))))
    sel = rng_e.permutation(len(u_pool))[:n_e]
    su, sv = u_pool[sel], v_pool[sel]

    if mode == "in_phase":
        delta_phi, weaken_wall = 0.0, 1.0
    elif mode == "subcrit_decoy":
        delta_phi, weaken_wall = DELTA_PHI_SUB, 0.35
    elif mode == "supercrit_living":
        delta_phi, weaken_wall = DELTA_PHI_SUPER, 1.0
    else:
        raise ValueError(f"Unknown Gate 2B causal mode: {mode}")

    res = evolve_2d_bridge_sheet(
        L, su, sv, delta_phi=delta_phi, living_sc=True, weaken_wall=weaken_wall, seed=task.seed + 10_000
    )
    row = {
        "gate": "gate2b_causal",
        "world_id": task.world_id,
        "seed": task.seed,
        "L": L,
        "deg_target": deg_target,
        "mode": mode,
        "delta_phi": delta_phi,
        "weaken_wall": weaken_wall,
        "g_rel": res["g_rel"],
        "wall_k": res["wall_k_rel"],
        "cross_k": res["cross_k_rel"],
        "cross_max": res["cross_max_rel"],
        "intra_k": res["intra_k_rel"],
        "phase_sep": res["phase_sep"],
        "dF": res["dF"],
    }
    return row, {}


def evaluate_gate2b_ratio(task: TaskSpec) -> Tuple[Dict[str, Any], Dict[str, np.ndarray]]:
    L = int(task.params["L"])
    ratio = float(task.params["ratio"])
    degs = [float(d) for d in task.params["degs"]]  # type: ignore[union-attr]
    eta_K = 1.0
    eta_th = 1.0 / ratio
    u_pool, v_pool = build_weyl_shortcut_pool(L)
    rng_e = np.random.default_rng(task.seed)
    perm_e = rng_e.permutation(len(u_pool))

    g_rels: List[float] = []
    cross_ks: List[float] = []
    for d in degs:
        n_e = max(2, min(len(u_pool), int(round(0.5 * d * L * L))))
        sel = perm_e[:n_e]
        res = evolve_2d_bridge_sheet(
            L, u_pool[sel], v_pool[sel], delta_phi=DELTA_PHI_SUPER, living_sc=True,
            eta_th=eta_th, eta_K=eta_K, T=T_BRIDGE, seed=task.seed + 10_000
        )
        g_rels.append(res["g_rel"])
        cross_ks.append(res["cross_k_rel"])

    deg_c = float("nan")
    for i in range(len(degs) - 1):
        if g_rels[i] < 0.5 <= g_rels[i + 1]:
            frac = (0.5 - g_rels[i]) / max(g_rels[i + 1] - g_rels[i], 1e-12)
            deg_c = degs[i] + frac * (degs[i + 1] - degs[i])
            break
    if math.isnan(deg_c):
        deg_c = degs[0] if g_rels[0] >= 0.5 else degs[-1]

    row = {
        "gate": "gate2b_ratio",
        "world_id": task.world_id,
        "seed": task.seed,
        "L": L,
        "ratio": ratio,
        "eta_K": eta_K,
        "eta_th": eta_th,
        "degs": degs,
        "g_rels": g_rels,
        "cross_ks": cross_ks,
        "deg_c": deg_c,
        "uncloaked_min_g_rel": float(min(g_rels)),
        "cloaked_max_g_rel": float(max(g_rels)),
    }
    return row, {f"{task.world_id}_g_rels": np.asarray(g_rels, dtype=np.float64)}


def evaluate_gate3(task: TaskSpec) -> Tuple[Dict[str, Any], Dict[str, np.ndarray]]:
    N = int(task.params["N"])
    regime = str(task.params["regime"])
    d_avg = float(task.params["d_avg"])
    d_out = float(task.params["d_out"])
    delta_phi = float(task.params["delta_phi"])
    init_mode = str(task.params.get("init_mode", "fiedler"))

    u_scr, v_scr, is_cross, true_lbl, lam2_frz, lam3_frz, v2_frz = generate_connected_scrambled_graph(
        N, d_avg, d_out, task.seed
    )
    med_frz = float(np.median(v2_frz))
    pred_frz = (v2_frz > med_frz).astype(np.int64)
    acc_frz = max(float(np.mean(pred_frz == true_lbl)), float(np.mean(pred_frz != true_lbl)))

    rng_th = np.random.default_rng(task.seed + 20_000)
    if init_mode == "fiedler":
        # Label-free median-split of the frozen scrambled Fiedler eigenvector
        init_part = (v2_frz > med_frz).astype(np.int64)
    elif init_mode == "random_balanced":
        # Causal control: random balanced 50/50 partition of the exact same modular graph
        init_part = np.zeros(N, dtype=np.int64)
        init_part[rng_th.permutation(N)[: N // 2]] = 1
    else:
        raise ValueError(f"Unknown Gate 3 init_mode: {init_mode}")

    theta0 = np.where(init_part == 1, delta_phi, 0.0) + rng_th.uniform(-0.10, 0.10, size=N)
    K0 = np.full(len(u_scr), K_STAR, dtype=np.float64)
    F0 = free_capital_graph(theta0, u_scr, v_scr, K0)

    theta_end, K_end = evolve_graph_split_euler(
        theta0, K0, u_scr, v_scr,
        eta_th=ETA_TH_BRIDGE, eta_K=ETA_K_BRIDGE,
        T=T_BRIDGE, dt_K=DT_K_BRIDGE, th_substeps=TH_SUBSTEPS_BRIDGE,
    )
    FT = free_capital_graph(theta_end, u_scr, v_scr, K_end)

    lam2_liv, lam3_liv, v2_liv = laplacian_fiedler_deterministic(N, u_scr, v_scr, K_end)
    pred_liv = (v2_liv > float(np.median(v2_liv))).astype(np.int64)
    acc_liv = max(float(np.mean(pred_liv == true_lbl)), float(np.mean(pred_liv != true_lbl)))

    # Exact Courant-Fischer / Rayleigh upper bound check (Lean Theorem 8)
    M = N // 2
    rayleigh_rhs = (2.0 / float(M)) * float(np.sum(K_end[is_cross]))
    rayleigh_ok = bool(lam2_liv <= rayleigh_rhs + 1e-9)

    lam2_ratio = lam2_liv / max(lam2_frz, 1e-12)
    row = {
        "gate": "gate3",
        "world_id": task.world_id,
        "seed": task.seed,
        "N": N,
        "regime": regime,
        "init_mode": init_mode,
        "d_avg": d_avg,
        "d_out": d_out,
        "delta_phi": delta_phi,
        "n_edges": int(len(u_scr)),
        "n_cross": int(np.sum(is_cross)),
        "lam2_frozen": lam2_frz,
        "lam3_frozen": lam3_frz,
        "lam2_living": lam2_liv,
        "lam3_living": lam3_liv,
        "lam2_ratio": lam2_ratio,
        "cleaved": bool(lam2_ratio < 0.01),
        "cross_k": float(np.mean(K_end[is_cross]) / K_STAR),
        "cross_max": float(np.max(K_end[is_cross]) / K_STAR),
        "intra_k": float(np.mean(K_end[~is_cross]) / K_STAR),
        "acc_frozen": acc_frz,
        "acc_living": acc_liv,
        "rayleigh_rhs": rayleigh_rhs,
        "rayleigh_ok": rayleigh_ok,
        "dF": FT - F0,
    }
    return row, {}


def evaluate_gate4a(task: TaskSpec) -> Tuple[Dict[str, Any], Dict[str, np.ndarray]]:
    L = int(task.params["L"])
    label = str(task.params["label"])
    ell = int(task.params["ell"])
    T_horizon = float(task.params["T"])
    eta_K = float(task.params.get("eta_K", ETA_K_LOCAL))
    eta_th = float(task.params.get("eta_th", ETA_TH_LOCAL))

    col = L // 2 - 1
    y0 = (L - ell) // 2
    y1 = y0 + ell
    Ah = np.zeros((L, L - 1), dtype=np.float64)
    Ah[y0:y1, col] = A0_SEAM * np.where((np.arange(y0, y1) % 2) == 0, 1.0, -1.0)

    _, Kh, Kv = evolve_2d_emergent_gauge_sheet(
        L, Ah=Ah, periodic_y=False, T=T_horizon, seed=task.seed, eta_th=eta_th, eta_K=eta_K
    )
    g_hom = L * K_STAR / float(L - 1)
    g_liv = open_2d_lr_conductance(Kh, Kv)
    r_liv = L * float(np.mean(Kh)) / float(L - 1)
    gain_liv = (g_hom - g_liv) / max(g_hom - r_liv, 1e-12)

    Kh_id = np.full((L, L - 1), K_STAR, dtype=np.float64)
    Kh_id[y0:y1, col] = K_FLOOR
    Kv_id = np.full((L - 1, L), K_STAR, dtype=np.float64)
    g_id = open_2d_lr_conductance(Kh_id, Kv_id)
    r_id = L * float(np.mean(Kh_id)) / float(L - 1)
    gain_id = (g_hom - g_id) / max(g_hom - r_id, 1e-12)

    row = {
        "gate": "gate4a",
        "world_id": task.world_id,
        "seed": task.seed,
        "L": L,
        "label": label,
        "ell": ell,
        "T": T_horizon,
        "eta_K": eta_K,
        "eta_th": eta_th,
        "k_slit_mean": float(np.mean(Kh[y0:y1, col]) / K_STAR),
        "k_slit_max": float(np.max(Kh[y0:y1, col]) / K_STAR),
        "gain_living": gain_liv,
        "gain_ideal": gain_id,
        "gain_per_ell_living": gain_liv / float(ell),
        "gain_per_ell_ideal": gain_id / float(ell),
        "rel_gap_to_ideal": abs(gain_liv - gain_id) / max(gain_id, 1e-12),
    }
    return row, {}


def evaluate_gate4b(task: TaskSpec) -> Tuple[Dict[str, Any], Dict[str, np.ndarray]]:
    L = int(task.params["L"])
    n_draws = int(task.params["n_draws"])
    col = L // 2 - 1
    g_hom = L * K_STAR / float(L - 1)
    rng_n = np.random.default_rng(task.seed + 30_000)

    sig_abs = 0.045 * K_STAR
    sig_bond = 0.25 * K_STAR
    sig_mult = 0.25

    def _eval_pair(
        Kh_ok: np.ndarray,
        Kv_ok: np.ndarray,
        Kh_c: np.ndarray,
        Kv_c: np.ndarray,
        periodic_y: bool,
    ) -> Dict[str, Any]:
        solve_G = periodic_2d_lr_conductance if periodic_y else open_2d_lr_conductance
        g_s_ok = solve_G(Kh_ok, Kv_ok)
        g_s_cr = solve_G(Kh_c, Kv_c)
        g_r_ok = L * float(np.mean(Kh_ok)) / float(L - 1)
        g_r_cr = L * float(np.mean(Kh_c)) / float(L - 1)

        s_ok_c = g_s_ok + rng_n.normal(0.0, sig_abs, size=G4B_COARSE_DRAWS)
        s_cr_c = g_s_cr + rng_n.normal(0.0, sig_abs, size=G4B_COARSE_DRAWS)
        r_ok_c = g_r_ok + rng_n.normal(0.0, sig_abs, size=G4B_COARSE_DRAWS)
        r_cr_c = g_r_cr + rng_n.normal(0.0, sig_abs, size=G4B_COARSE_DRAWS)
        auroc_s_coarse = _auroc(g_hom - s_cr_c, g_hom - s_ok_c)
        auroc_r_coarse = _auroc(g_hom - r_cr_c, g_hom - r_ok_c)
        snr_s_coarse = (g_s_ok - g_s_cr) / sig_abs
        snr_r_coarse = (g_r_ok - g_r_cr) / sig_abs

        sa_ok, sa_cr, ra_ok, ra_cr = [], [], [], []
        sm_ok, sm_cr, rm_ok, rm_cr = [], [], [], []
        for _ in range(n_draws):
            kh1 = np.maximum(1e-6, Kh_ok + rng_n.normal(0.0, sig_bond, size=Kh_ok.shape))
            kv1 = np.maximum(1e-6, Kv_ok + rng_n.normal(0.0, sig_bond, size=Kv_ok.shape))
            kh2 = np.maximum(1e-6, Kh_c + rng_n.normal(0.0, sig_bond, size=Kh_c.shape))
            kv2 = np.maximum(1e-6, Kv_c + rng_n.normal(0.0, sig_bond, size=Kv_c.shape))
            sa_ok.append(solve_G(kh1, kv1))
            sa_cr.append(solve_G(kh2, kv2))
            ra_ok.append(L * float(np.mean(kh1)) / float(L - 1))
            ra_cr.append(L * float(np.mean(kh2)) / float(L - 1))

            mh1 = np.maximum(1e-6, 1.0 + rng_n.normal(0.0, sig_mult, size=Kh_ok.shape))
            mv1 = np.maximum(1e-6, 1.0 + rng_n.normal(0.0, sig_mult, size=Kv_ok.shape))
            mh2 = np.maximum(1e-6, 1.0 + rng_n.normal(0.0, sig_mult, size=Kh_c.shape))
            mv2 = np.maximum(1e-6, 1.0 + rng_n.normal(0.0, sig_mult, size=Kv_c.shape))
            kh1m, kv1m = Kh_ok * mh1, Kv_ok * mv1
            kh2m, kv2m = Kh_c * mh2, Kv_c * mv2
            sm_ok.append(solve_G(kh1m, kv1m))
            sm_cr.append(solve_G(kh2m, kv2m))
            rm_ok.append(L * float(np.mean(kh1m)) / float(L - 1))
            rm_cr.append(L * float(np.mean(kh2m)) / float(L - 1))

        sa_ok_a, sa_cr_a, ra_ok_a, ra_cr_a = map(np.asarray, (sa_ok, sa_cr, ra_ok, ra_cr))
        sm_ok_a, sm_cr_a, rm_ok_a, rm_cr_a = map(np.asarray, (sm_ok, sm_cr, rm_ok, rm_cr))

        def _snr(ok_arr: np.ndarray, cr_arr: np.ndarray) -> float:
            pooled = math.sqrt(0.5 * (float(np.var(ok_arr, ddof=1)) + float(np.var(cr_arr, ddof=1))))
            return float((np.mean(ok_arr) - np.mean(cr_arr)) / max(pooled, 1e-12))

        return {
            "clean_schur_drop": g_s_ok - g_s_cr,
            "clean_rigid_drop": g_r_ok - g_r_cr,
            "coarse_snr_schur": snr_s_coarse,
            "coarse_snr_rigid": snr_r_coarse,
            "coarse_auroc_schur": auroc_s_coarse,
            "coarse_auroc_rigid": auroc_r_coarse,
            "add_snr_schur": _snr(sa_ok_a, sa_cr_a),
            "add_snr_rigid": _snr(ra_ok_a, ra_cr_a),
            "add_auroc_schur": _auroc(g_hom - sa_cr_a, g_hom - sa_ok_a),
            "add_auroc_rigid": _auroc(g_hom - ra_cr_a, g_hom - ra_ok_a),
            "mult_snr_schur": _snr(sm_ok_a, sm_cr_a),
            "mult_snr_rigid": _snr(rm_ok_a, rm_cr_a),
            "mult_auroc_schur": _auroc(g_hom - sm_cr_a, g_hom - sm_ok_a),
            "mult_auroc_rigid": _auroc(g_hom - rm_cr_a, g_hom - rm_ok_a),
        }

    # (1) Spanning seam on periodic-y cylinder (zero free-edge unwinding, matching R-J18 Gate 2 & Lean Thm 9)
    Ah_ok = np.zeros((L, L - 1), dtype=np.float64)
    _, Kh_ok_per, Kv_ok_per = evolve_2d_emergent_gauge_sheet(L, Ah=Ah_ok, periodic_y=True, T=15.0, seed=task.seed)
    Ah_full = np.zeros((L, L - 1), dtype=np.float64)
    Ah_full[:, col] = A0_SEAM * np.where((np.arange(L) % 2) == 0, 1.0, -1.0)
    _, Kh_full, Kv_full = evolve_2d_emergent_gauge_sheet(L, Ah=Ah_full, periodic_y=True, T=45.0, seed=task.seed + 10_000)
    full_m = _eval_pair(Kh_ok_per, Kv_ok_per, Kh_full, Kv_full, periodic_y=True)

    # (2) Interior ell=16 slit on open-BC sheet (matching R-J18 Gate 4A)
    _, Kh_ok_open, Kv_ok_open = evolve_2d_emergent_gauge_sheet(L, Ah=Ah_ok, periodic_y=False, T=15.0, seed=task.seed + 5_000)
    y0 = L // 2 - 8
    Ah_slit = np.zeros((L, L - 1), dtype=np.float64)
    Ah_slit[y0 : y0 + 16, col] = A0_SEAM * np.where((np.arange(y0, y0 + 16) % 2) == 0, 1.0, -1.0)
    _, Kh_slit, Kv_slit = evolve_2d_emergent_gauge_sheet(L, Ah=Ah_slit, periodic_y=False, T=65.0, seed=task.seed + 20_000)
    slit_m = _eval_pair(Kh_ok_open, Kv_ok_open, Kh_slit, Kv_slit, periodic_y=False)

    row = {
        "gate": "gate4b",
        "world_id": task.world_id,
        "seed": task.seed,
        "L": L,
        "n_draws": n_draws,
        "full_k_seam": float(np.mean(Kh_full[:, col]) / K_STAR),
        "slit_k_seam": float(np.mean(Kh_slit[y0 : y0 + 16, col]) / K_STAR),
        "full": full_m,
        "slit": slit_m,
    }
    return row, {}


def evaluate_gate4c(task: TaskSpec) -> Tuple[Dict[str, Any], Dict[str, np.ndarray]]:
    L = int(task.params["L"])
    u_grid = [float(u) for u in task.params["u_grid"]]  # type: ignore[union-attr]
    rng = np.random.default_rng(task.seed)
    x_seam = int(rng.integers(L // 4, 3 * L // 4))
    Ah = np.zeros((L, L - 1), dtype=np.float64)
    Ah[:, x_seam] = A0_SEAM * np.where((np.arange(L) % 2) == 0, 1.0, -1.0)

    _, Kh, Kv = evolve_2d_emergent_gauge_sheet(L, Ah=Ah, periodic_y=True, T=45.0, seed=task.seed)
    sc_u, sc_v = build_weyl_shortcut_pool(L)

    Kh_int = np.full((L, L - 1), K_STAR, dtype=np.float64)
    Kv_int = np.full((L, L), K_STAR, dtype=np.float64)

    alphas: List[float] = []
    drops: List[float] = []
    for u_val in u_grid:
        alpha = alpha_from_screening_ratio(L, u_val)
        alphas.append(alpha)
        K_sc = np.full(len(sc_u), 0.5 * alpha * K_STAR, dtype=np.float64)
        g_int = total_graph_lr_conductance(L, (1.0 - alpha) * Kh_int, (1.0 - alpha) * Kv_int, sc_u, sc_v, K_sc)
        g_crk = total_graph_lr_conductance(L, (1.0 - alpha) * Kh, (1.0 - alpha) * Kv, sc_u, sc_v, K_sc)
        drops.append((g_int - g_crk) / max(g_int, 1e-12))

    row = {
        "gate": "gate4c",
        "world_id": task.world_id,
        "seed": task.seed,
        "L": L,
        "x_seam": x_seam,
        "k_seam_rel": float(np.mean(Kh[:, x_seam]) / K_STAR),
        "u_grid": u_grid,
        "alphas": alphas,
        "drops": drops,
    }
    return row, {f"{task.world_id}_drops": np.asarray(drops, dtype=np.float64)}


def evaluate_task(task: TaskSpec) -> Tuple[Dict[str, Any], Dict[str, np.ndarray]]:
    if task.gate == "gate2a":
        return evaluate_gate2a(task)
    if task.gate == "gate2a_frozen_cross":
        return evaluate_gate2a_frozen_cross(task)
    if task.gate == "gate2b_causal":
        return evaluate_gate2b_causal(task)
    if task.gate == "gate2b_ratio":
        return evaluate_gate2b_ratio(task)
    if task.gate == "gate3":
        return evaluate_gate3(task)
    if task.gate == "gate4a":
        return evaluate_gate4a(task)
    if task.gate == "gate4b":
        return evaluate_gate4b(task)
    if task.gate == "gate4c":
        return evaluate_gate4c(task)
    raise ValueError(f"Unknown task gate: {task.gate}")
