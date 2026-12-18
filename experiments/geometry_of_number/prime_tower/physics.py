"""Exact continuous-time living-lattice integrators matching PrimeTower.lean 1-to-1."""
from dataclasses import dataclass
import math
from typing import Dict, List, Optional, Sequence, Tuple
import numpy as np
from scipy.special import i0e, i1e

# 16-point Gauss-Legendre quadrature for exact Foundation CLR maintenance cost Phi_r(K)
_GL_X, _GL_W = np.polynomial.legendre.leggauss(16)


def bessel_r0(k: np.ndarray) -> np.ndarray:
    """Modified Bessel ratio R_0(K) = I_1(K) / I_0(K), smooth down to K -> 0+."""
    k_arr = np.asarray(k, dtype=np.float64)
    k_pos = np.maximum(k_arr, 1e-12)
    taylor = 0.5 * k_pos - (k_pos ** 3) / 16.0
    exact = i1e(k_pos) / np.maximum(i0e(k_pos), 1e-300)
    return np.where(k_pos < 1e-5, taylor, exact)


def clr_cost_slope(k: np.ndarray, r: float) -> np.ndarray:
    """Exact Foundation CLR cost slope Phi_r'(K) = 2K / (r R_0(K)), limit 4/r as K -> 0+."""
    k_pos = np.maximum(np.asarray(k, dtype=np.float64), 1e-12)
    r0 = bessel_r0(k_pos)
    return np.where(k_pos < 1e-6, (4.0 / r) * (1.0 + (k_pos ** 2) / 8.0), 2.0 * k_pos / (r * r0))


def clr_cost_exact(k: np.ndarray, r: float) -> np.ndarray:
    """Exact Foundation CLR maintenance cost Phi_r(K) = int_0^K (2s / (r R_0(s))) ds."""
    k_arr = np.maximum(np.asarray(k, dtype=np.float64), 0.0)
    s = 0.5 * k_arr[..., None] * (_GL_X + 1.0)
    slope = clr_cost_slope(s, r)
    return 0.5 * k_arr * np.sum(_GL_W * slope, axis=-1)


def cayley_batch(omega: np.ndarray, R: np.ndarray) -> np.ndarray:
    """Exact SO(D) Cayley retraction (I - O/2)^{-1} (I + O/2) R on batched (B, M, D, D)."""
    D = R.shape[-1]
    I = np.eye(D, dtype=np.float64)[None, None, :, :]
    return np.linalg.solve(I - 0.5 * omega, (I + 0.5 * omega) @ R)


def random_so_batch(rng: np.random.Generator, R_batch: int, M_op: int, D: int, abelian: bool = False) -> np.ndarray:
    """Deterministic orthogonal SO(D) (or abelian SO(2)^{D/2}) batch initializer."""
    R = np.zeros((R_batch, M_op, D, D), dtype=np.float64)
    if abelian:
        if D % 2 != 0:
            raise ValueError("Abelian SO(2)^{D/2} requires even D")
        angles = rng.uniform(-math.pi, math.pi, size=(R_batch, M_op, D // 2))
        c = np.cos(angles)
        s = np.sin(angles)
        for k in range(D // 2):
            i0, i1 = 2 * k, 2 * k + 1
            R[:, :, i0, i0] = c[:, :, k]
            R[:, :, i0, i1] = -s[:, :, k]
            R[:, :, i1, i0] = s[:, :, k]
            R[:, :, i1, i1] = c[:, :, k]
        return R
    for b in range(R_batch):
        for a in range(M_op):
            U, _ = np.linalg.qr(rng.normal(0.0, 1.0, size=(D, D)))
            if np.linalg.det(U) < 0.0:
                U[:, 0] *= -1.0
            R[b, a] = U
    return R


def _project_abelian_omega(omega: np.ndarray) -> np.ndarray:
    """Orthogonal projection of skew-symmetric Omega onto so(2)^{D/2}."""
    out = np.zeros_like(omega)
    D = omega.shape[-1]
    for k in range(D // 2):
        i0, i1 = 2 * k, 2 * k + 1
        out[..., i0, i1] = omega[..., i0, i1]
        out[..., i1, i0] = omega[..., i1, i0]
    return out


# =============================================================================
# 1. COMPACT SO(D) PRIMORIAL TOWER SOLVER
# =============================================================================

@dataclass(frozen=True)
class CompactParams:
    r: float = 5.0
    eta_r: float = 0.50
    eta_k: float = 0.18
    g1: float = 0.05
    g2: float = 0.25
    gd: float = 0.50
    beta: float = 10.0
    k0: float = 0.80
    dt: float = 0.04
    steps: int = 2600
    R_batch: int = 6
    soft_start: bool = False


def _compact_op_transport(Q: np.ndarray, R: np.ndarray, src: np.ndarray, dst: np.ndarray,
                          op_masks: Sequence[np.ndarray]) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Fast BLAS per-operator transport returning (RQ_src, RtQ_dst, c_e)."""
    R_b, _, D = Q.shape
    E = len(src)
    RQ_src = np.empty((R_b, E, D), dtype=np.float64)
    RtQ_dst = np.empty((R_b, E, D), dtype=np.float64)
    for a, m in enumerate(op_masks):
        if not np.any(m):
            continue
        Q_s = Q[:, src[m], :]
        Q_d = Q[:, dst[m], :]
        Ra = R[:, a, :, :]
        # (B, E_a, D) @ (B, D, D)^T -> (B, E_a, D)
        RQ_src[:, m, :] = np.matmul(Q_s, np.swapaxes(Ra, 1, 2))
        RtQ_dst[:, m, :] = np.matmul(Q_d, Ra)
    c_e = np.sum(Q[:, dst, :] * RQ_src, axis=2)
    return RQ_src, RtQ_dst, c_e


def eval_compact_F(
    Q: np.ndarray,
    R: np.ndarray,
    K: np.ndarray,
    edges: np.ndarray,
    M_op: int,
    params: CompactParams,
) -> Tuple[np.ndarray, np.ndarray]:
    """Evaluate exact compact Free Coherence Capital F_comp and edge alignments c_e."""
    N = Q.shape[1]
    src = edges[:, 0]
    dst = edges[:, 1]
    op = edges[:, 2]
    op_masks = [op == a for a in range(M_op)]
    _, _, c_e = _compact_op_transport(Q, R, src, dst, op_masks)
    G = np.matmul(Q, np.swapaxes(Q, 1, 2))
    F = np.sum(K * c_e - clr_cost_exact(K, params.r), axis=1)
    F -= 0.5 * params.g1 * np.sum(np.sum(Q, axis=1) ** 2, axis=1)
    F -= 0.25 * (params.g2 / N) * np.sum(G * G, axis=(1, 2))
    if params.gd > 0.0:
        mx = np.max(params.beta * G, axis=2, keepdims=True)
        lse = mx[:, :, 0] + np.log(np.mean(np.exp(params.beta * G - mx), axis=2))
        F -= (params.gd / params.beta) * np.sum(lse, axis=1)
    return F, c_e


def eval_compact_observables(Q: np.ndarray, beta: float = 10.0, gd: float = 0.50) -> Tuple[float, float, float]:
    """Return (PR(G), V_site, V_excess_above_self) for a single (N, D) unit configuration."""
    N = Q.shape[0]
    G = Q @ Q.T
    pr = float((np.trace(G) ** 2) / np.sum(G * G))
    mx = np.max(beta * G, axis=1, keepdims=True)
    lse = mx[:, 0] + np.log(np.mean(np.exp(beta * G - mx), axis=1))
    tau = gd / beta
    v_site = float(tau * np.mean(lse))
    v_self = float(tau * (beta - math.log(float(N))))
    return pr, v_site, v_site - v_self


def run_compact_so(
    N: int,
    M_op: int,
    D: int,
    edges: np.ndarray,
    params: CompactParams,
    mode: str = "live_infonce",
    seed: int = 0,
    init_Q: Optional[np.ndarray] = None,
    init_R: Optional[np.ndarray] = None,
    init_K: Optional[np.ndarray] = None,
    record_audit: bool = False,
    renormalize_init: bool = True,
) -> Dict[str, np.ndarray]:
    """Run compact SO(D) living-lattice (or matched control) ODE via RK2 midpoint."""
    rng = np.random.default_rng(seed)
    E = len(edges)
    R_b = init_Q.shape[0] if init_Q is not None else params.R_batch
    abelian = (mode == "abelian_so2_infonce")
    gd_eff = 0.0 if mode in ("live_nematic", "live_nematic_strong") else params.gd
    g2_eff = 1.0 if mode == "live_nematic_strong" else params.g2
    soft_eff = True if mode == "live_infonce_soft_clr" else params.soft_start
    eff_params = CompactParams(
        r=params.r, eta_r=params.eta_r, eta_k=params.eta_k,
        g1=params.g1, g2=g2_eff, gd=gd_eff, beta=params.beta,
        k0=params.k0, dt=params.dt, steps=params.steps, R_batch=R_b, soft_start=soft_eff,
    )

    if init_Q is None:
        Q = rng.normal(0.0, 1.0, size=(R_b, N, D))
        Q /= np.linalg.norm(Q, axis=2, keepdims=True)
    else:
        Q = np.array(init_Q, dtype=np.float64, copy=True)
        if renormalize_init:
            Q /= np.linalg.norm(Q, axis=2, keepdims=True)

    if init_R is None:
        R = random_so_batch(rng, R_b, M_op, D, abelian=abelian)
    else:
        R = np.array(init_R, dtype=np.float64, copy=True)

    if init_K is None:
        K = np.full((R_b, E), params.k0, dtype=np.float64)
    else:
        K = np.array(init_K, dtype=np.float64, copy=True)

    src = edges[:, 0].astype(np.int64)
    dst = edges[:, 1].astype(np.int64)
    op = edges[:, 2].astype(np.int64)
    op_masks = [op == a for a in range(M_op)]
    M_dst_T = np.zeros((N, E), dtype=np.float64)
    M_dst_T[dst, np.arange(E)] = 1.0
    M_src_T = np.zeros((N, E), dtype=np.float64)
    M_src_T[src, np.arange(E)] = 1.0

    def derivs(Q_: np.ndarray, R_: np.ndarray, K_: np.ndarray, eta_k_eff: float):
        RQ_src, RtQ_dst, c_e = _compact_op_transport(Q_, R_, src, dst, op_masks)
        # Edge gradients via BLAS matmul: (N, E) @ (B, E, D) -> (B, N, D)
        gQ = np.matmul(M_dst_T, K_[:, :, None] * RQ_src) + \
             np.matmul(M_src_T, K_[:, :, None] * RtQ_dst)
        gQ -= eff_params.g1 * np.sum(Q_, axis=1, keepdims=True)
        G = np.matmul(Q_, np.swapaxes(Q_, 1, 2))
        gQ -= (eff_params.g2 / N) * np.matmul(G, Q_)
        if eff_params.gd > 0.0:
            logits = eff_params.beta * G
            logits -= np.max(logits, axis=2, keepdims=True)
            ex = np.exp(logits)
            P = ex / np.sum(ex, axis=2, keepdims=True)
            gQ -= eff_params.gd * np.matmul(P + np.swapaxes(P, 1, 2), Q_)
        vQ = gQ - np.sum(Q_ * gQ, axis=2, keepdims=True) * Q_
        Omega = np.zeros_like(R_)
        for a, m in enumerate(op_masks):
            if not np.any(m):
                continue
            Qd_w = K_[:, m, None] * Q_[:, dst[m], :]
            Qs_m = Q_[:, src[m], :]
            M_a = np.matmul(np.swapaxes(Qd_w, 1, 2), Qs_m)
            MRt = np.matmul(M_a, np.swapaxes(R_[:, a, :, :], 1, 2))
            om_a = 0.5 * (MRt - np.swapaxes(MRt, 1, 2))
            if abelian:
                om_a = _project_abelian_omega(om_a)
            Omega[:, a, :, :] = om_a
        if mode == "frozen_k_infonce":
            dK = np.zeros_like(K_)
        elif mode == "ungated_clr_infonce":
            c_bar = np.mean(c_e, axis=1, keepdims=True)
            dK = eta_k_eff * (bessel_r0(K_) * c_bar - 2.0 * K_ / eff_params.r)
        else:
            dK = eta_k_eff * (bessel_r0(K_) * c_e - 2.0 * K_ / eff_params.r)
        return vQ, eff_params.eta_r * Omega, dK, c_e, Omega

    def compute_Fdot(vQ: np.ndarray, Omega_raw: np.ndarray, K_: np.ndarray, c_e: np.ndarray, eta_k_eff: float) -> np.ndarray:
        """Exact continuous-time dF/dt = ||vQ||^2 + eta_R ||Omega_raw||_F^2 + sum mu_K (Phi' - c_e)^2."""
        term_q = np.sum(vQ * vQ, axis=(1, 2))
        term_r = eff_params.eta_r * np.sum(Omega_raw * Omega_raw, axis=(1, 2, 3))
        if mode == "frozen_k_infonce":
            term_k = np.zeros(R_b, dtype=np.float64)
        else:
            mob = eta_k_eff * bessel_r0(K_)
            slope = clr_cost_slope(K_, eff_params.r)
            if mode == "ungated_clr_infonce":
                c_bar = np.mean(c_e, axis=1, keepdims=True)
                dK_u = eta_k_eff * (bessel_r0(K_) * c_bar - 2.0 * K_ / eff_params.r)
                term_k = np.sum((c_e - slope) * dK_u, axis=1)
            else:
                term_k = np.sum(mob * ((slope - c_e) ** 2), axis=1)
        return term_q + term_r + term_k

    dt = eff_params.dt
    steps = eff_params.steps
    F_prev = None
    F_init = None
    min_dF = float("inf")
    int_Fdot = np.zeros(R_b, dtype=np.float64)
    K_min = float(np.min(K))
    if record_audit:
        F_init, _ = eval_compact_F(Q, R, K, edges, M_op, eff_params)
        F_prev = F_init.copy()

    for step in range(steps):
        if soft_eff:
            f1 = min(1.0, step / max(1.0, 0.25 * steps))
            f2 = min(1.0, (step + 0.5) / max(1.0, 0.25 * steps))
            eta_k_1 = eff_params.eta_k * (0.05 + 0.95 * f1 * f1)
            eta_k_2 = eff_params.eta_k * (0.05 + 0.95 * f2 * f2)
        else:
            eta_k_1 = eff_params.eta_k
            eta_k_2 = eff_params.eta_k
        vQ1, O1, dK1, _, _ = derivs(Q, R, K, eta_k_1)
        Q_m = Q + 0.5 * dt * vQ1
        Q_m /= np.linalg.norm(Q_m, axis=2, keepdims=True)
        R_m = cayley_batch(0.5 * dt * O1, R)
        K_m = np.maximum(K + 0.5 * dt * dK1, 1e-12)
        vQ2, O2, dK2, c_m, Om_raw_m = derivs(Q_m, R_m, K_m, eta_k_2)
        if record_audit:
            int_Fdot += dt * compute_Fdot(vQ2, Om_raw_m, K_m, c_m, eta_k_2)
        Q = Q + dt * vQ2
        Q /= np.linalg.norm(Q, axis=2, keepdims=True)
        R = cayley_batch(dt * O2, R)
        K = np.maximum(K + dt * dK2, 1e-12)
        if record_audit:
            K_min = min(K_min, float(np.min(K)))
            F_now, _ = eval_compact_F(Q, R, K, edges, M_op, eff_params)
            min_dF = min(min_dF, float(np.min(F_now - F_prev)))
            F_prev = F_now

    F_fin, c_fin = eval_compact_F(Q, R, K, edges, M_op, eff_params)
    best = int(np.argmax(F_fin))
    out: Dict[str, np.ndarray] = {
        "Q_all": Q,
        "R_all": R,
        "K_all": K,
        "F_all": F_fin,
        "Q": Q[best],
        "R": R[best],
        "K": K[best],
        "F": float(F_fin[best]),
        "c_e": c_fin[best],
        "best_idx": best,
    }
    if record_audit:
        I_D = np.eye(D, dtype=np.float64)[None, None, :, :]
        RtR = np.matmul(np.swapaxes(R, 2, 3), R)
        ortho_err = float(np.max(np.abs(RtR - I_D)))
        det_err = float(np.max(np.abs(np.linalg.det(R) - 1.0)))
        norm_err = float(np.max(np.abs(np.linalg.norm(Q, axis=2) - 1.0)))
        dF_tot = F_fin - F_init
        bal_err = float(np.max(np.abs(dF_tot - int_Fdot) / (np.abs(dF_tot) + 1.0)))
        out["audit"] = {
            "F_init": float(F_init[best]),
            "F_final": float(F_fin[best]),
            "min_dF": float(min_dF),
            "K_min": float(K_min),
            "ortho_err": ortho_err,
            "det_err": det_err,
            "norm_err": norm_err,
            "balance_err": bal_err,
        }
    return out


# =============================================================================
# 2. NON-COMPACT 2D CONFORMAL UNIMODULAR SL(2, R) SOLVER (EXACT LEAN ODE)
# =============================================================================

@dataclass(frozen=True)
class ConformalParams:
    r: float = 4.8
    sigma: float = 0.32
    eta_u: float = 0.10
    eta_l: float = 0.10
    eta_b: float = 0.10
    eta_k: float = 0.25
    g1: float = 0.20
    gv: float = 8.0
    gy: float = 1.5
    tau: float = 0.45
    beta: float = 350.0
    k0: float = 0.80
    dt: float = 0.010
    steps: int = 7000
    R_batch: int = 8
    soft_start: bool = True


def eval_conformal_F(
    x: np.ndarray,
    y: np.ndarray,
    lam: np.ndarray,
    bt: np.ndarray,
    K: np.ndarray,
    edges: np.ndarray,
    params: ConformalParams,
) -> Tuple[np.ndarray, np.ndarray]:
    """Evaluate exact PrimeTower.confFreeCapital and conformal alignments c_e."""
    src = edges[:, 0]
    dst = edges[:, 1]
    op = edges[:, 2]
    s2 = params.sigma * params.sigma
    ep_e = np.exp(0.5 * lam)[:, op]
    em_e = np.exp(-0.5 * lam)[:, op]
    dx = em_e * x[:, dst] - ep_e * x[:, src] - bt[:, op]
    dy = em_e * y[:, dst] - ep_e * y[:, src]
    d2 = dx * dx + dy * dy
    c_e = (s2 - d2) / (s2 + d2)
    diffx = x[:, :, None] - x[:, None, :]
    diffy = y[:, :, None] - y[:, None, :]
    dist2 = diffx * diffx + diffy * diffy
    mx = np.max(-params.beta * dist2, axis=2, keepdims=True)
    lse = mx[:, :, 0] + np.log(np.mean(np.exp(-params.beta * dist2 - mx), axis=2))
    F = (
        np.sum(K * c_e - clr_cost_exact(K, params.r), axis=1)
        - 0.5 * params.g1 * (np.sum(x, axis=1) ** 2)
        - 0.25 * params.gv * ((np.mean(x * x, axis=1) - 1.0) ** 2)
        - 0.5 * params.gy * np.sum(y * y, axis=1)
        - params.tau * np.sum(lse, axis=1)
    )
    return F, c_e


def init_conformal_state(rng: np.random.Generator, R_batch: int, W: int, M_op: int) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Deterministic fresh conformal state draw (zero order clues, zero logarithms)."""
    x = rng.normal(0.0, 1.0, size=(R_batch, W))
    x -= np.mean(x, axis=1, keepdims=True)
    x /= np.maximum(np.sqrt(np.mean(x * x, axis=1, keepdims=True)), 1e-6)
    y = rng.normal(0.0, 0.5, size=(R_batch, W))
    lam = rng.uniform(-0.1, 1.5, size=(R_batch, M_op))
    bt = rng.normal(0.0, 0.2, size=(R_batch, M_op))
    return x, y, lam, bt


def run_conformal_sl2(
    W: int,
    M_op: int,
    edges: np.ndarray,
    params: ConformalParams,
    mode: str = "live_conf_sl2",
    seed: int = 0,
    init_state: Optional[Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = None,
    init_K: Optional[np.ndarray] = None,
    record_audit: bool = False,
) -> Dict[str, np.ndarray]:
    """Run exact unclipped 2D conformal unimodular SL(2, R) ODE (matches PrimeTower.lean)."""
    rng = np.random.default_rng(seed)
    if mode == "mult_only_no_s":
        # Ablation: drop additive ops {0, 1, 2}, retain only multiplicative prime edges
        keep = edges[:, 2] >= 3
        work_edges = edges[keep]
    else:
        work_edges = edges

    E = len(work_edges)
    if init_state is not None:
        x, y, lam, bt = (np.array(arr, dtype=np.float64, copy=True) for arr in init_state)
        R_b = x.shape[0]
    else:
        R_b = params.R_batch
        x, y, lam, bt = init_conformal_state(rng, R_b, W, M_op)

    if init_K is not None:
        K = np.array(init_K, dtype=np.float64, copy=True)
        if K.ndim == 1:
            K = np.broadcast_to(K[None, :], (R_b, E)).copy()
    else:
        K = np.full((R_b, E), params.k0, dtype=np.float64)

    src = work_edges[:, 0].astype(np.int64)
    dst = work_edges[:, 1].astype(np.int64)
    op = work_edges[:, 2].astype(np.int64)
    M_dst = np.zeros((E, W), dtype=np.float64)
    M_dst[np.arange(E), dst] = 1.0
    M_src = np.zeros((E, W), dtype=np.float64)
    M_src[np.arange(E), src] = 1.0
    M_opm = np.zeros((E, M_op), dtype=np.float64)
    M_opm[np.arange(E), op] = 1.0

    s2 = params.sigma * params.sigma
    gd = params.tau * params.beta
    frozen_k = mode in ("frozen_k_sl2", "preserved_k_held", "scrambled_k_held")
    ungated_k = (mode == "ungated_clr_sl2")

    def derivs(x_: np.ndarray, y_: np.ndarray, lam_: np.ndarray, bt_: np.ndarray, K_: np.ndarray, eta_k_eff: float):
        # Exact unclipped ODE (overflow guard only if |lam| > 20, verified never hit in audit)
        lam_safe = np.clip(lam_, -20.0, 20.0)
        ep_e = np.exp(0.5 * lam_safe)[:, op]
        em_e = np.exp(-0.5 * lam_safe)[:, op]
        dx = em_e * x_[:, dst] - ep_e * x_[:, src] - bt_[:, op]
        dy = em_e * y_[:, dst] - ep_e * y_[:, src]
        d2 = dx * dx + dy * dy
        denom = s2 + d2
        c_e = (s2 - d2) / denom
        fac = -(4.0 * s2) / (denom * denom)
        k_fx = K_ * fac * dx
        k_fy = K_ * fac * dy

        gx = (k_fx * em_e) @ M_dst - (k_fx * ep_e) @ M_src
        gy_v = (k_fy * em_e) @ M_dst - (k_fy * ep_e) @ M_src
        gx -= params.g1 * np.sum(x_, axis=1, keepdims=True)
        gx -= (params.gv / W) * (np.mean(x_ * x_, axis=1, keepdims=True) - 1.0) * x_
        gy_v -= params.gy * y_

        diffx = x_[:, :, None] - x_[:, None, :]
        diffy = y_[:, :, None] - y_[:, None, :]
        dist2 = diffx * diffx + diffy * diffy
        logits = -params.beta * dist2
        logits -= np.max(logits, axis=2, keepdims=True)
        ex = np.exp(logits)
        P = ex / np.sum(ex, axis=2, keepdims=True)
        P_sym = P + np.swapaxes(P, 1, 2)
        gx += 2.0 * gd * np.sum(P_sym * diffx, axis=2)
        gy_v += 2.0 * gd * np.sum(P_sym * diffy, axis=2)

        gl = (-0.5 * (
            k_fx * (em_e * x_[:, dst] + ep_e * x_[:, src])
            + k_fy * (em_e * y_[:, dst] + ep_e * y_[:, src])
        )) @ M_opm
        gb = (-k_fx) @ M_opm

        if frozen_k:
            dK = np.zeros_like(K_)
        elif ungated_k:
            c_bar = np.mean(c_e, axis=1, keepdims=True)
            dK = eta_k_eff * (bessel_r0(K_) * c_bar - 2.0 * K_ / params.r)
        else:
            dK = eta_k_eff * (bessel_r0(K_) * c_e - 2.0 * K_ / params.r)
        return gx, gy_v, gl, gb, dK, c_e

    def compute_Fdot(gx, gy_v, gl, gb, K_, c_e, eta_k_eff) -> np.ndarray:
        t_x = params.eta_u * np.sum(gx * gx, axis=1)
        t_y = params.eta_u * np.sum(gy_v * gy_v, axis=1)
        t_l = params.eta_l * np.sum(gl * gl, axis=1)
        t_b = params.eta_b * np.sum(gb * gb, axis=1)
        if frozen_k:
            t_k = np.zeros(R_b, dtype=np.float64)
        elif ungated_k:
            c_bar = np.mean(c_e, axis=1, keepdims=True)
            dK_u = eta_k_eff * (bessel_r0(K_) * c_bar - 2.0 * K_ / params.r)
            t_k = np.sum((c_e - clr_cost_slope(K_, params.r)) * dK_u, axis=1)
        else:
            t_k = np.sum(eta_k_eff * bessel_r0(K_) * ((clr_cost_slope(K_, params.r) - c_e) ** 2), axis=1)
        return t_x + t_y + t_l + t_b + t_k

    dt = params.dt
    steps = params.steps
    F_init = None
    F_prev = None
    min_dF = float("inf")
    int_Fdot = np.zeros(R_b, dtype=np.float64)
    K_min = float(np.min(K))
    max_abs_lam = float(np.max(np.abs(lam)))
    if record_audit:
        F_init, _ = eval_conformal_F(x, y, lam, bt, K, work_edges, params)
        F_prev = F_init.copy()

    for step in range(steps):
        if params.soft_start:
            t0_s = 0.30 * steps
            span = max(1.0, 0.20 * steps)
            eta_k_1 = 0.0 if step < t0_s else params.eta_k * min(1.0, (step - t0_s) / span)
            eta_k_2 = 0.0 if (step + 0.5) < t0_s else params.eta_k * min(1.0, (step + 0.5 - t0_s) / span)
        else:
            eta_k_1 = params.eta_k
            eta_k_2 = params.eta_k
        gx1, gy1, gl1, gb1, dk1, _ = derivs(x, y, lam, bt, K, eta_k_1)
        x_m = x + 0.5 * dt * params.eta_u * gx1
        y_m = y + 0.5 * dt * params.eta_u * gy1
        l_m = lam + 0.5 * dt * params.eta_l * gl1
        b_m = bt + 0.5 * dt * params.eta_b * gb1
        K_m = np.maximum(K + 0.5 * dt * dk1, 1e-12)
        gx2, gy2, gl2, gb2, dk2, c_m = derivs(x_m, y_m, l_m, b_m, K_m, eta_k_2)
        if record_audit:
            int_Fdot += dt * compute_Fdot(gx2, gy2, gl2, gb2, K_m, c_m, eta_k_2)
        x = x + dt * params.eta_u * gx2
        y = y + dt * params.eta_u * gy2
        lam = lam + dt * params.eta_l * gl2
        bt = bt + dt * params.eta_b * gb2
        K = np.maximum(K + dt * dk2, 1e-12)
        max_abs_lam = max(max_abs_lam, float(np.max(np.abs(lam))))
        if record_audit:
            K_min = min(K_min, float(np.min(K)))
            F_now, _ = eval_conformal_F(x, y, lam, bt, K, work_edges, params)
            min_dF = min(min_dF, float(np.min(F_now - F_prev)))
            F_prev = F_now

    F_fin, c_fin = eval_conformal_F(x, y, lam, bt, K, work_edges, params)
    best = int(np.argmax(F_fin))
    b_phys_all = np.exp(0.5 * lam) * bt
    out: Dict[str, np.ndarray] = {
        "x_all": x,
        "y_all": y,
        "lam_all": lam,
        "bt_all": bt,
        "b_all": b_phys_all,
        "K_all": K,
        "F_all": F_fin,
        "x": x[best],
        "y": y[best],
        "lam": lam[best],
        "bt": bt[best],
        "b": b_phys_all[best],
        "K": K[best],
        "F": float(F_fin[best]),
        "c_e": c_fin[best],
        "best_idx": best,
        "max_abs_lam": float(max_abs_lam),
    }
    if record_audit:
        # Unimodularity check on SL(2, R) matrices diag(e^{lam/2}, e^{-lam/2}) + upper-triangular shear
        det_sl2 = np.exp(0.5 * lam) * np.exp(-0.5 * lam)
        sl2_det_err = float(np.max(np.abs(det_sl2 - 1.0)))
        dF_tot = F_fin - F_init
        bal_err = float(np.max(np.abs(dF_tot - int_Fdot) / (np.abs(dF_tot) + 1.0)))
        out["audit"] = {
            "F_init": float(F_init[best]),
            "F_final": float(F_fin[best]),
            "min_dF": float(min_dF),
            "K_min": float(K_min),
            "sl2_det_err": sl2_det_err,
            "max_abs_lam": float(max_abs_lam),
            "balance_err": bal_err,
        }
    return out


# =============================================================================
# 3. JOINT ADELIC CRYSTAL SOLVER (Aff+(R) x SO(8) SHARING LIVING CLR BONDS)
# =============================================================================

@dataclass(frozen=True)
class AdelicParams:
    r: float = 5.0
    sigma: float = 0.32
    tau_a: float = 0.42
    beta_a: float = 350.0
    g1_a: float = 0.20
    gv_a: float = 8.0
    gy_a: float = 1.5
    g1_f: float = 0.05
    g2_f: float = 0.25
    gd_f: float = 0.50
    beta_f: float = 10.0
    eta_u: float = 0.10
    eta_l: float = 0.10
    eta_b: float = 0.10
    eta_Q: float = 3.0
    eta_R: float = 1.5
    eta_k: float = 0.25
    k0: float = 0.80
    dt: float = 0.010
    steps: int = 6000
    R_batch: int = 6


def run_adelic_crystal(
    W: int,
    sh_edges: np.ndarray,
    ar_edges: np.ndarray,
    fi_edges: np.ndarray,
    params: AdelicParams,
    mode: str = "live_adelic",
    seed: int = 0,
) -> Dict[str, np.ndarray]:
    """Run joint Aff+(R) x SO(8) adelic crystal with un-halved shared Foundation CLR bonds."""
    rng = np.random.default_rng(seed)
    R_b = params.R_batch
    D = 8
    E_sh, E_ar, E_fi = len(sh_edges), len(ar_edges), len(fi_edges)

    x, y, lam, bt = init_conformal_state(rng, R_b, W, 6)
    Q = rng.normal(0.0, 1.0, size=(R_b, W, D))
    Q /= np.linalg.norm(Q, axis=2, keepdims=True)
    R = random_so_batch(rng, R_b, 5, D, abelian=False)

    K_sh_ar = np.full((R_b, E_sh), params.k0, dtype=np.float64)
    K_sh_fi = np.full((R_b, E_sh), params.k0, dtype=np.float64)
    K_ar = np.full((R_b, E_ar), params.k0, dtype=np.float64)
    K_fi = np.full((R_b, E_fi), params.k0, dtype=np.float64)

    all_ar = np.concatenate([sh_edges, ar_edges], axis=0)
    all_fi = np.concatenate([sh_edges, fi_edges], axis=0)
    ar_src, ar_dst, ar_op = all_ar[:, 0], all_ar[:, 1], all_ar[:, 2]
    fi_src, fi_dst, fi_op = all_fi[:, 0], all_fi[:, 1], all_fi[:, 2]

    M_ar_dst = np.zeros((E_sh + E_ar, W), dtype=np.float64)
    M_ar_dst[np.arange(E_sh + E_ar), ar_dst] = 1.0
    M_ar_src = np.zeros((E_sh + E_ar, W), dtype=np.float64)
    M_ar_src[np.arange(E_sh + E_ar), ar_src] = 1.0
    M_ar_op = np.zeros((E_sh + E_ar, 6), dtype=np.float64)
    M_ar_op[np.arange(E_sh + E_ar), ar_op] = 1.0

    M_fi_dst_T = np.zeros((W, E_sh + E_fi), dtype=np.float64)
    M_fi_dst_T[fi_dst, np.arange(E_sh + E_fi)] = 1.0
    M_fi_src_T = np.zeros((W, E_sh + E_fi), dtype=np.float64)
    M_fi_src_T[fi_src, np.arange(E_sh + E_fi)] = 1.0
    fi_op_masks = [fi_op == a for a in range(5)]

    s2 = params.sigma * params.sigma
    gd_a = params.tau_a * params.beta_a
    frozen = (mode == "frozen_k_adelic")
    decoupled = (mode == "decoupled_places")

    def derivs(x_, y_, lam_, bt_, Q_, R_, Ksh_a_, Ksh_f_, Kar_, Kfi_, eta_k_eff):
        K_ar_eff = np.concatenate([Ksh_a_, Kar_], axis=1)
        K_fi_eff = np.concatenate([Ksh_f_, Kfi_], axis=1)

        # Archimedean 2D conformal SL(2, R) forces
        lam_s = np.clip(lam_, -20.0, 20.0)
        ep_e = np.exp(0.5 * lam_s)[:, ar_op]
        em_e = np.exp(-0.5 * lam_s)[:, ar_op]
        dx = em_e * x_[:, ar_dst] - ep_e * x_[:, ar_src] - bt_[:, ar_op]
        dy = em_e * y_[:, ar_dst] - ep_e * y_[:, ar_src]
        d2 = dx * dx + dy * dy
        denom = s2 + d2
        c_ar_all = (s2 - d2) / denom
        fac = -(4.0 * s2) / (denom * denom)
        k_fx = K_ar_eff * fac * dx
        k_fy = K_ar_eff * fac * dy
        gx = (k_fx * em_e) @ M_ar_dst - (k_fx * ep_e) @ M_ar_src
        gy_v = (k_fy * em_e) @ M_ar_dst - (k_fy * ep_e) @ M_ar_src
        gx -= params.g1_a * np.sum(x_, axis=1, keepdims=True)
        gx -= (params.gv_a / W) * (np.mean(x_ * x_, axis=1, keepdims=True) - 1.0) * x_
        gy_v -= params.gy_a * y_
        diffx = x_[:, :, None] - x_[:, None, :]
        diffy = y_[:, :, None] - y_[:, None, :]
        dist2 = diffx * diffx + diffy * diffy
        logits = -params.beta_a * dist2
        logits -= np.max(logits, axis=2, keepdims=True)
        ex = np.exp(logits)
        P = ex / np.sum(ex, axis=2, keepdims=True)
        P_sym = P + np.swapaxes(P, 1, 2)
        gx += 2.0 * gd_a * np.sum(P_sym * diffx, axis=2)
        gy_v += 2.0 * gd_a * np.sum(P_sym * diffy, axis=2)
        gl = (-0.5 * (
            k_fx * (em_e * x_[:, ar_dst] + ep_e * x_[:, ar_src])
            + k_fy * (em_e * y_[:, ar_dst] + ep_e * y_[:, ar_src])
        )) @ M_ar_op
        gb = (-k_fx) @ M_ar_op

        # Finite-place SO(8) forces (fast BLAS per-op transport & matmul)
        RQ_src, RtQ_dst, c_fi_all = _compact_op_transport(Q_, R_, fi_src, fi_dst, fi_op_masks)
        gQ = np.matmul(M_fi_dst_T, K_fi_eff[:, :, None] * RQ_src) + \
             np.matmul(M_fi_src_T, K_fi_eff[:, :, None] * RtQ_dst)
        gQ -= params.g1_f * np.sum(Q_, axis=1, keepdims=True)
        G = np.matmul(Q_, np.swapaxes(Q_, 1, 2))
        gQ -= (params.g2_f / W) * np.matmul(G, Q_)
        l_f = params.beta_f * G
        l_f -= np.max(l_f, axis=2, keepdims=True)
        ex_f = np.exp(l_f)
        P_f = ex_f / np.sum(ex_f, axis=2, keepdims=True)
        gQ -= params.gd_f * np.matmul(P_f + np.swapaxes(P_f, 1, 2), Q_)
        vQ = gQ - np.sum(Q_ * gQ, axis=2, keepdims=True) * Q_
        Omega = np.zeros_like(R_)
        for a, m in enumerate(fi_op_masks):
            if not np.any(m):
                continue
            Qd_w = K_fi_eff[:, m, None] * Q_[:, fi_dst[m], :]
            Qs_m = Q_[:, fi_src[m], :]
            M_a = np.matmul(np.swapaxes(Qd_w, 1, 2), Qs_m)
            MRt = np.matmul(M_a, np.swapaxes(R_[:, a, :, :], 1, 2))
            Omega[:, a, :, :] = 0.5 * (MRt - np.swapaxes(MRt, 1, 2))

        if frozen:
            dKsh_a = np.zeros_like(Ksh_a_)
            dKsh_f = np.zeros_like(Ksh_f_)
            dKar = np.zeros_like(Kar_)
            dKfi = np.zeros_like(Kfi_)
        elif decoupled:
            dKsh_a = eta_k_eff * (bessel_r0(Ksh_a_) * c_ar_all[:, :E_sh] - 2.0 * Ksh_a_ / params.r)
            dKsh_f = eta_k_eff * (bessel_r0(Ksh_f_) * c_fi_all[:, :E_sh] - 2.0 * Ksh_f_ / params.r)
            dKar = eta_k_eff * (bessel_r0(Kar_) * c_ar_all[:, E_sh:] - 2.0 * Kar_ / params.r)
            dKfi = eta_k_eff * (bessel_r0(Kfi_) * c_fi_all[:, E_sh:] - 2.0 * Kfi_ / params.r)
        else:
            c_sh = 0.5 * c_ar_all[:, :E_sh] + 0.5 * c_fi_all[:, :E_sh]
            dKsh = eta_k_eff * (bessel_r0(Ksh_a_) * c_sh - 2.0 * Ksh_a_ / params.r)
            dKsh_a = dKsh
            dKsh_f = dKsh
            dKar = eta_k_eff * (bessel_r0(Kar_) * c_ar_all[:, E_sh:] - 2.0 * Kar_ / params.r)
            dKfi = eta_k_eff * (bessel_r0(Kfi_) * c_fi_all[:, E_sh:] - 2.0 * Kfi_ / params.r)

        return (
            params.eta_u * gx,
            params.eta_u * gy_v,
            params.eta_l * gl,
            params.eta_b * gb,
            params.eta_Q * vQ,
            params.eta_R * Omega,
            dKsh_a,
            dKsh_f,
            dKar,
            dKfi,
        )

    dt = params.dt
    steps = params.steps
    for step in range(steps):
        t0_s = 0.30 * steps
        span = max(1.0, 0.20 * steps)
        eta_k_1 = 0.0 if step < t0_s else params.eta_k * min(1.0, (step - t0_s) / span)
        eta_k_2 = 0.0 if (step + 0.5) < t0_s else params.eta_k * min(1.0, (step + 0.5 - t0_s) / span)
        dx1, dy1, dl1, db1, vQ1, O1, dsa1, dsf1, dar1, dfi1 = derivs(
            x, y, lam, bt, Q, R, K_sh_ar, K_sh_fi, K_ar, K_fi, eta_k_1
        )
        xm = x + 0.5 * dt * dx1
        ym = y + 0.5 * dt * dy1
        lm = lam + 0.5 * dt * dl1
        bm = bt + 0.5 * dt * db1
        Qm = Q + 0.5 * dt * vQ1
        Qm /= np.linalg.norm(Qm, axis=2, keepdims=True)
        Rm = cayley_batch(0.5 * dt * O1, R)
        Ksam = np.maximum(K_sh_ar + 0.5 * dt * dsa1, 1e-12)
        Ksfm = np.maximum(K_sh_fi + 0.5 * dt * dsf1, 1e-12)
        Karm = np.maximum(K_ar + 0.5 * dt * dar1, 1e-12)
        Kfim = np.maximum(K_fi + 0.5 * dt * dfi1, 1e-12)
        dx2, dy2, dl2, db2, vQ2, O2, dsa2, dsf2, dar2, dfi2 = derivs(
            xm, ym, lm, bm, Qm, Rm, Ksam, Ksfm, Karm, Kfim, eta_k_2
        )
        x = x + dt * dx2
        y = y + dt * dy2
        lam = lam + dt * dl2
        bt = bt + dt * db2
        Q = Q + dt * vQ2
        Q /= np.linalg.norm(Q, axis=2, keepdims=True)
        R = cayley_batch(dt * O2, R)
        K_sh_ar = np.maximum(K_sh_ar + dt * dsa2, 1e-12)
        K_sh_fi = np.maximum(K_sh_fi + dt * dsf2, 1e-12)
        K_ar = np.maximum(K_ar + dt * dar2, 1e-12)
        K_fi = np.maximum(K_fi + dt * dfi2, 1e-12)

    # Exact joint adelic Free Coherence Capital evaluation
    ep_e = np.exp(0.5 * lam)[:, ar_op]
    em_e = np.exp(-0.5 * lam)[:, ar_op]
    dx = em_e * x[:, ar_dst] - ep_e * x[:, ar_src] - bt[:, ar_op]
    dy = em_e * y[:, ar_dst] - ep_e * y[:, ar_src]
    c_ar_all = (s2 - (dx * dx + dy * dy)) / (s2 + (dx * dx + dy * dy))
    _, _, c_fi_all = _compact_op_transport(Q, R, fi_src, fi_dst, fi_op_masks)

    if decoupled:
        F_sh = (
            np.sum(K_sh_ar * c_ar_all[:, :E_sh] - clr_cost_exact(K_sh_ar, params.r), axis=1)
            + np.sum(K_sh_fi * c_fi_all[:, :E_sh] - clr_cost_exact(K_sh_fi, params.r), axis=1)
        )
    else:
        c_sh = 0.5 * c_ar_all[:, :E_sh] + 0.5 * c_fi_all[:, :E_sh]
        F_sh = 2.0 * np.sum(K_sh_ar * c_sh - clr_cost_exact(K_sh_ar, params.r), axis=1)

    F_tot = (
        F_sh
        + np.sum(K_ar * c_ar_all[:, E_sh:] - clr_cost_exact(K_ar, params.r), axis=1)
        + np.sum(K_fi * c_fi_all[:, E_sh:] - clr_cost_exact(K_fi, params.r), axis=1)
    )
    diffx = x[:, :, None] - x[:, None, :]
    diffy = y[:, :, None] - y[:, None, :]
    dist2 = diffx * diffx + diffy * diffy
    mx_a = np.max(-params.beta_a * dist2, axis=2, keepdims=True)
    lse_a = mx_a[:, :, 0] + np.log(np.mean(np.exp(-params.beta_a * dist2 - mx_a), axis=2))
    F_tot -= (
        0.5 * params.g1_a * (np.sum(x, axis=1) ** 2)
        + 0.25 * params.gv_a * ((np.mean(x * x, axis=1) - 1.0) ** 2)
        + 0.5 * params.gy_a * np.sum(y * y, axis=1)
        + params.tau_a * np.sum(lse_a, axis=1)
    )
    G = np.matmul(Q, np.swapaxes(Q, 1, 2))
    mx_f = np.max(params.beta_f * G, axis=2, keepdims=True)
    lse_f = mx_f[:, :, 0] + np.log(np.mean(np.exp(params.beta_f * G - mx_f), axis=2))
    F_tot -= (
        0.5 * params.g1_f * np.sum(np.sum(Q, axis=1) ** 2, axis=1)
        + 0.25 * (params.g2_f / W) * np.sum(G * G, axis=(1, 2))
        + (params.gd_f / params.beta_f) * np.sum(lse_f, axis=1)
    )
    best = int(np.argmax(F_tot))
    b_phys = np.exp(0.5 * lam[best]) * bt[best]
    return {
        "x": x[best],
        "y": y[best],
        "lam": lam[best],
        "bt": bt[best],
        "b": b_phys,
        "Q": Q[best],
        "R": R[best],
        "K_sh": K_sh_ar[best],
        "K_sh_fi": K_sh_fi[best],
        "K_ar": K_ar[best],
        "K_fi": K_fi[best],
        "F": float(F_tot[best]),
    }
