"""Exact continuous-time living-lattice integrators matching PrimeTowerEquilibrium.lean 1-to-1."""
from dataclasses import dataclass
import math
from typing import Dict, Optional, Sequence, Tuple
import numpy as np
from scipy.special import i0e, i1e

_GL_X, _GL_W = np.polynomial.legendre.leggauss(16)

# Universal dimensionless compact equilibrium repulsion law (derived in PrimeTowerEquilibrium.lean):
#   gamma_d_eq(N, E, r) = ALPHA_EQ * (2 E / N) * K*(r),  beta = BETA_COMPACT_EQ
ALPHA_EQ: float = 0.25
BETA_COMPACT_EQ: float = 12.0


def bessel_r0(k: np.ndarray) -> np.ndarray:
    """Modified Bessel ratio R_0(K) = I_1(K) / I_0(K) for K >= 0 (exact small-K series, zero floor)."""
    k_arr = np.asarray(k, dtype=np.float64)
    if np.any(k_arr < 0.0):
        raise RuntimeError(f"Negative bond strength in bessel_r0: min={float(np.min(k_arr))}")
    small = k_arr < 1e-4
    k_safe = np.where(small, 1.0, k_arr)
    taylor = 0.5 * k_arr * (1.0 - (k_arr * k_arr) / 8.0 + (k_arr ** 4) / 48.0)
    exact = i1e(k_safe) / i0e(k_safe)
    return np.where(small, taylor, exact)


def clr_cost_slope(k: np.ndarray, r: float) -> np.ndarray:
    """Exact Foundation CLR cost slope Phi_r'(K) = 2K / (r R_0(K)), smooth limit 4/r as K -> 0+."""
    k_arr = np.asarray(k, dtype=np.float64)
    if np.any(k_arr < 0.0):
        raise RuntimeError(f"Negative bond strength in clr_cost_slope: min={float(np.min(k_arr))}")
    small = k_arr < 1e-4
    k_safe = np.where(small, 1.0, k_arr)
    taylor = (4.0 / r) * (1.0 + (k_arr * k_arr) / 8.0 - (k_arr ** 4) / 192.0)
    r0_safe = i1e(k_safe) / i0e(k_safe)
    exact = 2.0 * k_safe / (r * r0_safe)
    return np.where(small, taylor, exact)


def clr_cost_exact(k: np.ndarray, r: float) -> np.ndarray:
    """Exact Foundation CLR maintenance cost Phi_r(K) = int_0^K (2s / (r R_0(s))) ds."""
    k_arr = np.asarray(k, dtype=np.float64)
    if np.any(k_arr < 0.0):
        raise RuntimeError(f"Negative bond strength in clr_cost_exact: min={float(np.min(k_arr))}")
    s = 0.5 * k_arr[..., None] * (_GL_X + 1.0)
    slope = clr_cost_slope(s, r)
    return 0.5 * k_arr * np.sum(_GL_W * slope, axis=-1)


def k_star_exact(r: float) -> float:
    """Exact unique aligned CLR resting bond K*(r) > 0 solving R_0(K*) = 2 K* / r for r > 4."""
    if not (r > 4.0 and math.isfinite(r)):
        raise ValueError(f"CLR resting bond requires r > 4, got r={r}")
    lo, hi = 1e-9, float(r)
    for _ in range(80):
        mid = 0.5 * (lo + hi)
        if float(bessel_r0(np.array([mid]))[0]) > (2.0 * mid / r):
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


def degree_scaled_gd(N: int, E: int, r: float, alpha: float = ALPHA_EQ) -> float:
    """N-invariant degree-scaled equilibrium repulsion floor: alpha * (2 E / N) * K*(r)."""
    if N <= 0 or E <= 0 or alpha <= 0.0:
        raise ValueError(f"Invalid degree_scaled_gd inputs: N={N}, E={E}, alpha={alpha}")
    d_bar = (2.0 * float(E)) / float(N)
    return float(alpha * d_bar * k_star_exact(r))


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
    out = np.zeros_like(omega)
    D = omega.shape[-1]
    for k in range(D // 2):
        i0, i1 = 2 * k, 2 * k + 1
        out[..., i0, i1] = omega[..., i0, i1]
        out[..., i1, i0] = omega[..., i1, i0]
    return out


def _cosine_cool(t_phys: float, T_cool: float) -> Tuple[float, float]:
    """Smooth C^1 cosine weight w(t) from 1 at t=0 to 0 at t>=T_cool, and exact dw/dt."""
    if T_cool <= 0.0 or t_phys >= T_cool:
        return 0.0, 0.0
    if t_phys <= 0.0:
        return 1.0, 0.0
    u = t_phys / T_cool
    w = 0.5 * (1.0 + math.cos(math.pi * u))
    dw_dt = -0.5 * (math.pi / T_cool) * math.sin(math.pi * u)
    return w, dw_dt


def _compact_op_transport(
    Q: np.ndarray,
    R: np.ndarray,
    src: np.ndarray,
    dst: np.ndarray,
    op_masks: Sequence[np.ndarray],
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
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
        RQ_src[:, m, :] = np.matmul(Q_s, np.swapaxes(Ra, 1, 2))
        RtQ_dst[:, m, :] = np.matmul(Q_d, Ra)
    c_e = np.sum(Q[:, dst, :] * RQ_src, axis=2)
    return RQ_src, RtQ_dst, c_e


# =============================================================================
# 1. COMPACT SO(D) AUTONOMOUS DEGREE-SCALED EQUILIBRIUM SOLVER
# =============================================================================

@dataclass(frozen=True)
class CompactEqParams:
    r: float = 5.0
    eta_r: float = 0.50
    eta_k: float = 0.18
    g1: float = 0.05
    g2: float = 0.25
    alpha_eq: float = ALPHA_EQ
    beta: float = BETA_COMPACT_EQ
    k0: float = 0.80
    dt: float = 0.04
    steps: int = 3200
    R_batch: int = 8
    # Historical R-X12 annealing overrides (used only when mode == "rx12_anneal")
    rx12_gd_hot: float = 2.50
    rx12_gd_cold: float = 0.50
    rx12_beta: float = 10.0
    rx12_k0: float = 0.35
    rx12_cool_frac: float = 0.35
    rx12_ek_soft_frac: float = 0.05
    rx12_ek_power: float = 2.0


def eval_compact_F(
    Q: np.ndarray,
    R: np.ndarray,
    K: np.ndarray,
    edges: np.ndarray,
    M_op: int,
    r: float,
    g1: float,
    g2: float,
    gd: float,
    beta: float,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Evaluate exact compact Free Coherence Capital F, edge alignments c_e, and sum_i log P_i."""
    N = Q.shape[1]
    src, dst, op = edges[:, 0], edges[:, 1], edges[:, 2]
    op_masks = [op == a for a in range(M_op)]
    _, _, c_e = _compact_op_transport(Q, R, src, dst, op_masks)
    G = np.matmul(Q, np.swapaxes(Q, 1, 2))
    F = np.sum(K * c_e - clr_cost_exact(K, r), axis=1)
    F -= 0.5 * g1 * np.sum(np.sum(Q, axis=1) ** 2, axis=1)
    F -= 0.25 * (g2 / N) * np.sum(G * G, axis=(1, 2))
    mx = np.max(beta * G, axis=2, keepdims=True)
    lse = mx[:, :, 0] + np.log(np.mean(np.exp(beta * G - mx), axis=2))
    sum_logP = np.sum(lse, axis=1)
    if gd > 0.0:
        F -= (gd / beta) * sum_logP
    return F, c_e, sum_logP


def eval_compact_observables(Q: np.ndarray, beta: float = BETA_COMPACT_EQ, gd: float = 1.0) -> Tuple[float, float, float]:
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
    params: CompactEqParams,
    mode: str = "live_eq",
    seed: int = 0,
    init_Q: Optional[np.ndarray] = None,
    init_R: Optional[np.ndarray] = None,
    init_K: Optional[np.ndarray] = None,
    record_audit: bool = False,
    renormalize_init: bool = True,
) -> Dict[str, np.ndarray]:
    """Run compact SO(D) autonomous degree-scaled equilibrium ODE (or matched control) via RK2."""
    rng = np.random.default_rng(seed)
    E = len(edges)
    R_b = init_Q.shape[0] if init_Q is not None else params.R_batch
    abelian = (mode == "abelian_so2_eq")
    is_rx12 = (mode == "rx12_anneal")
    gd_auto = degree_scaled_gd(N, E, params.r, params.alpha_eq)

    if mode == "live_nematic":
        gd_hot_eff = gd_cold_eff = 0.0
        beta_eff = params.beta
        k0_eff = params.k0
    elif mode == "fixed_gd05":
        gd_hot_eff = gd_cold_eff = 0.50
        beta_eff = params.beta
        k0_eff = params.k0
    elif is_rx12:
        gd_hot_eff = params.rx12_gd_hot
        gd_cold_eff = params.rx12_gd_cold
        beta_eff = params.rx12_beta
        k0_eff = params.rx12_k0
    else:
        # live_eq, frozen_k_eq, ungated_clr_eq, abelian_so2_eq all share exact autonomous degree-scaled floor!
        gd_hot_eff = gd_cold_eff = gd_auto
        beta_eff = params.beta
        k0_eff = params.k0

    T_cool_rx12 = params.rx12_cool_frac * (params.steps * params.dt)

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
        K = np.full((R_b, E), k0_eff, dtype=np.float64)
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

    def sched(t_phys: float) -> Tuple[float, float, float]:
        if not is_rx12:
            return gd_cold_eff, 0.0, params.eta_k
        w, dw_dt = _cosine_cool(t_phys, T_cool_rx12)
        gd_t = gd_cold_eff + (gd_hot_eff - gd_cold_eff) * w
        gd_dot = (gd_hot_eff - gd_cold_eff) * dw_dt
        ek_t = params.eta_k * (
            params.rx12_ek_soft_frac + (1.0 - params.rx12_ek_soft_frac) * ((1.0 - w) ** params.rx12_ek_power)
        )
        return gd_t, gd_dot, ek_t

    def derivs(Q_: np.ndarray, R_: np.ndarray, K_: np.ndarray, gd_t: float, ek_t: float):
        RQ_src, RtQ_dst, c_e = _compact_op_transport(Q_, R_, src, dst, op_masks)
        gQ = np.matmul(M_dst_T, K_[:, :, None] * RQ_src) + \
             np.matmul(M_src_T, K_[:, :, None] * RtQ_dst)
        gQ -= params.g1 * np.sum(Q_, axis=1, keepdims=True)
        G = np.matmul(Q_, np.swapaxes(Q_, 1, 2))
        gQ -= (params.g2 / N) * np.matmul(G, Q_)
        if gd_t > 0.0:
            logits = beta_eff * G
            logits -= np.max(logits, axis=2, keepdims=True)
            ex = np.exp(logits)
            P = ex / np.sum(ex, axis=2, keepdims=True)
            gQ -= gd_t * np.matmul(P + np.swapaxes(P, 1, 2), Q_)
        vQ = gQ - np.sum(Q_ * gQ, axis=2, keepdims=True) * Q_
        Omega = np.zeros_like(R_)
        for a, m in enumerate(op_masks):
            if not np.any(m):
                continue
            Qd_w = K_[:, m, None] * Q_[:, dst[m], :]
            M_a = np.matmul(np.swapaxes(Qd_w, 1, 2), Q_[:, src[m], :])
            MRt = np.matmul(M_a, np.swapaxes(R_[:, a, :, :], 1, 2))
            om_a = 0.5 * (MRt - np.swapaxes(MRt, 1, 2))
            if abelian:
                om_a = _project_abelian_omega(om_a)
            Omega[:, a, :, :] = om_a
        if mode == "frozen_k_eq":
            dK = np.zeros_like(K_)
        elif mode == "ungated_clr_eq":
            c_bar = np.mean(c_e, axis=1, keepdims=True)
            dK = ek_t * (bessel_r0(K_) * c_bar - 2.0 * K_ / params.r)
        else:
            dK = ek_t * (bessel_r0(K_) * c_e - 2.0 * K_ / params.r)
        return vQ, params.eta_r * Omega, dK, c_e, Omega

    def compute_Fdot_and_work(Q_, vQ, Omega_raw, K_, c_e, ek_t, gd_dot) -> Tuple[np.ndarray, np.ndarray]:
        t_q = np.sum(vQ * vQ, axis=(1, 2))
        t_r = params.eta_r * np.sum(Omega_raw * Omega_raw, axis=(1, 2, 3))
        if mode == "frozen_k_eq":
            t_k = np.zeros(R_b, dtype=np.float64)
        elif mode == "ungated_clr_eq":
            c_bar = np.mean(c_e, axis=1, keepdims=True)
            dK_u = ek_t * (bessel_r0(K_) * c_bar - 2.0 * K_ / params.r)
            t_k = np.sum((c_e - clr_cost_slope(K_, params.r)) * dK_u, axis=1)
        else:
            t_k = np.sum(ek_t * bessel_r0(K_) * ((clr_cost_slope(K_, params.r) - c_e) ** 2), axis=1)
        D_auto = t_q + t_r + t_k
        if gd_dot != 0.0:
            G = np.matmul(Q_, np.swapaxes(Q_, 1, 2))
            mx = np.max(beta_eff * G, axis=2, keepdims=True)
            lse = mx[:, :, 0] + np.log(np.mean(np.exp(beta_eff * G - mx), axis=2))
            W_dot = -(gd_dot / beta_eff) * np.sum(lse, axis=1)
        else:
            W_dot = np.zeros(R_b, dtype=np.float64)
        return D_auto, W_dot

    dt = params.dt
    steps = params.steps
    F_init = None
    F_prev = None
    min_dF_all = float("inf")
    int_Fdot = np.zeros(R_b, dtype=np.float64)
    int_Wdot = np.zeros(R_b, dtype=np.float64)
    K_min = float(np.min(K))
    if record_audit:
        gd0, _, _ = sched(0.0)
        F_init, _, _ = eval_compact_F(Q, R, K, edges, M_op, params.r, params.g1, params.g2, gd0, beta_eff)
        F_prev = F_init.copy()

    for step in range(steps):
        t1 = step * dt
        t2 = (step + 0.5) * dt
        t_end = (step + 1) * dt
        gd1, _, ek1 = sched(t1)
        gd2, gdd2, ek2 = sched(t2)
        vQ1, O1, dK1, _, _ = derivs(Q, R, K, gd1, ek1)
        Qm = Q + 0.5 * dt * vQ1
        Qm /= np.linalg.norm(Qm, axis=2, keepdims=True)
        Rm = cayley_batch(0.5 * dt * O1, R)
        Km = K + 0.5 * dt * dK1
        km_min = float(np.min(Km))
        if not (km_min > 0.0 and math.isfinite(km_min)):
            raise RuntimeError(f"Compact midpoint bond positivity violation at step {step}: min_Km={km_min}")
        vQ2, O2, dK2, c_m, Om_raw_m = derivs(Qm, Rm, Km, gd2, ek2)
        if record_audit:
            da, wd = compute_Fdot_and_work(Qm, vQ2, Om_raw_m, Km, c_m, ek2, gdd2)
            int_Fdot += dt * (da + wd)
            int_Wdot += dt * wd
        Q = Q + dt * vQ2
        Q /= np.linalg.norm(Q, axis=2, keepdims=True)
        R = cayley_batch(dt * O2, R)
        K = K + dt * dK2
        k_min_now = min(km_min, float(np.min(K)))
        if not (k_min_now > 0.0 and math.isfinite(k_min_now)):
            raise RuntimeError(f"Compact full-step bond positivity violation at step {step}: min_K={k_min_now}")
        K_min = min(K_min, k_min_now)
        if record_audit:
            gd_e, _, _ = sched(t_end)
            F_now, _, _ = eval_compact_F(Q, R, K, edges, M_op, params.r, params.g1, params.g2, gd_e, beta_eff)
            if (not is_rx12) or (t1 >= T_cool_rx12):
                min_dF_all = min(min_dF_all, float(np.min(F_now - F_prev)))
            F_prev = F_now

    gd_final, _, _ = sched(steps * dt)
    F_fin, c_fin, _ = eval_compact_F(Q, R, K, edges, M_op, params.r, params.g1, params.g2, gd_final, beta_eff)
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
        "gd_used": float(gd_final),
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
            "work_total": float(np.max(np.abs(int_Wdot))),
            "min_dF_all": float(min_dF_all),
            "K_min": float(K_min),
            "ortho_err": ortho_err,
            "det_err": det_err,
            "norm_err": norm_err,
            "balance_err": bal_err,
            "gd_used": float(gd_final),
        }
    return out


# =============================================================================
# 2. PRODUCT-BUNDLE NUCLEATION -> ZERO-WORK RELEASE WITH DEGREE-SCALED FLOOR
# =============================================================================

@dataclass(frozen=True)
class SpawnProductParams:
    r: float = 5.0
    eta_r: float = 0.50
    eta_k: float = 0.18
    g1: float = 0.05
    g2: float = 0.25
    gd_hot: float = 5.00
    alpha_eq: float = ALPHA_EQ
    beta: float = BETA_COMPACT_EQ
    k0: float = 0.35
    dt: float = 0.04
    steps: int = 3200
    R_batch: int = 10
    T_rel: float = 76.8       # 0.60 * (3200 * 0.04)
    old_relax_mob: float = 0.05
    new_fiber_mob: float = 2.0
    ek_soft_frac: float = 0.015
    ek_power: float = 4.0


def run_spawn_product_to_full(
    N: int,
    M_op: int,
    D_old: int,
    D_new: int,
    edges: np.ndarray,
    params: SpawnProductParams,
    init_Q: np.ndarray,
    init_R: np.ndarray,
    init_K: Optional[np.ndarray] = None,
    use_product_bundle: bool = True,
    record_audit: bool = False,
    renormalize_init: bool = True,
) -> Dict[str, np.ndarray]:
    """Run parity-lifted product-bundle nucleation S^{D_old-1}(1/sqrt2) x S^{D_new-1}(1/sqrt2)
    with block-diagonal SO(D_old) x SO(D_new) for t < T_rel, releasing onto autonomous S^{D-1} x SO(D)
    at universal degree-scaled equilibrium floor gd_cold = alpha_eq * (2 E / N) * K*(r)."""
    E = len(edges)
    R_b = init_Q.shape[0]
    gd_cold_eq = degree_scaled_gd(N, E, params.r, params.alpha_eq)

    Q = np.array(init_Q, dtype=np.float64, copy=True)
    if renormalize_init:
        if use_product_bundle:
            Q[:, :, :D_old] *= math.sqrt(0.5) / np.linalg.norm(Q[:, :, :D_old], axis=2, keepdims=True)
            Q[:, :, D_old:] *= math.sqrt(0.5) / np.linalg.norm(Q[:, :, D_old:], axis=2, keepdims=True)
        else:
            Q /= np.linalg.norm(Q, axis=2, keepdims=True)
    R = np.array(init_R, dtype=np.float64, copy=True)
    K = np.full((R_b, E), params.k0, dtype=np.float64) if init_K is None else np.array(init_K, dtype=np.float64, copy=True)

    src = edges[:, 0].astype(np.int64)
    dst = edges[:, 1].astype(np.int64)
    op = edges[:, 2].astype(np.int64)
    op_masks = [op == a for a in range(M_op)]
    M_dst_T = np.zeros((N, E), dtype=np.float64)
    M_dst_T[dst, np.arange(E)] = 1.0
    M_src_T = np.zeros((N, E), dtype=np.float64)
    M_src_T[src, np.arange(E)] = 1.0

    def sched(t_phys: float) -> Tuple[float, float, float, bool]:
        in_prod = use_product_bundle and (t_phys < params.T_rel - 1e-12)
        w, dw_dt = _cosine_cool(t_phys, params.T_rel)
        gd_t = gd_cold_eq + (params.gd_hot - gd_cold_eq) * w
        gd_dot = (params.gd_hot - gd_cold_eq) * dw_dt
        ek_t = params.eta_k * (params.ek_soft_frac + (1.0 - params.ek_soft_frac) * ((1.0 - w) ** params.ek_power))
        return gd_t, gd_dot, ek_t, in_prod

    def proj_Q_product(Q_: np.ndarray, gQ_: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        Qo, Qn = Q_[:, :, :D_old], Q_[:, :, D_old:]
        go, gn = gQ_[:, :, :D_old], gQ_[:, :, D_old:]
        no2 = np.maximum(np.sum(Qo * Qo, axis=2, keepdims=True), 1e-12)
        nn2 = np.maximum(np.sum(Qn * Qn, axis=2, keepdims=True), 1e-12)
        to = go - (np.sum(Qo * go, axis=2, keepdims=True) / no2) * Qo
        tn = gn - (np.sum(Qn * gn, axis=2, keepdims=True) / nn2) * Qn
        vQ = np.concatenate([params.old_relax_mob * to, params.new_fiber_mob * tn], axis=2)
        return vQ, to, tn

    def renorm_Q(Q_: np.ndarray, in_prod: bool) -> np.ndarray:
        if in_prod:
            Q_[:, :, :D_old] *= math.sqrt(0.5) / np.linalg.norm(Q_[:, :, :D_old], axis=2, keepdims=True)
            Q_[:, :, D_old:] *= math.sqrt(0.5) / np.linalg.norm(Q_[:, :, D_old:], axis=2, keepdims=True)
            return Q_
        return Q_ / np.linalg.norm(Q_, axis=2, keepdims=True)

    def derivs(Q_: np.ndarray, R_: np.ndarray, K_: np.ndarray, gd_t: float, ek_t: float, in_prod: bool):
        RQ_src, RtQ_dst, c_e = _compact_op_transport(Q_, R_, src, dst, op_masks)
        gQ = np.matmul(M_dst_T, K_[:, :, None] * RQ_src) + \
             np.matmul(M_src_T, K_[:, :, None] * RtQ_dst)
        gQ -= params.g1 * np.sum(Q_, axis=1, keepdims=True)
        G = np.matmul(Q_, np.swapaxes(Q_, 1, 2))
        gQ -= (params.g2 / N) * np.matmul(G, Q_)
        logits = params.beta * G
        logits -= np.max(logits, axis=2, keepdims=True)
        ex = np.exp(logits)
        P = ex / np.sum(ex, axis=2, keepdims=True)
        gQ -= gd_t * np.matmul(P + np.swapaxes(P, 1, 2), Q_)
        if in_prod:
            vQ, to, tn = proj_Q_product(Q_, gQ)
        else:
            vQ = gQ - np.sum(Q_ * gQ, axis=2, keepdims=True) * Q_
            to, tn = None, None
        Omega_raw = np.zeros_like(R_)
        Omega_eff = np.zeros_like(R_)
        for a, m in enumerate(op_masks):
            if not np.any(m):
                continue
            Qd_w = K_[:, m, None] * Q_[:, dst[m], :]
            M_a = np.matmul(np.swapaxes(Qd_w, 1, 2), Q_[:, src[m], :])
            MRt = np.matmul(M_a, np.swapaxes(R_[:, a, :, :], 1, 2))
            om = 0.5 * (MRt - np.swapaxes(MRt, 1, 2))
            Omega_raw[:, a, :, :] = om
            if in_prod:
                om_b = np.zeros_like(om)
                om_b[:, :D_old, :D_old] = params.old_relax_mob * om[:, :D_old, :D_old]
                om_b[:, D_old:, D_old:] = params.new_fiber_mob * om[:, D_old:, D_old:]
                Omega_eff[:, a, :, :] = om_b
            else:
                Omega_eff[:, a, :, :] = om
        dK = ek_t * (bessel_r0(K_) * c_e - 2.0 * K_ / params.r)
        return vQ, params.eta_r * Omega_eff, dK, c_e, Omega_raw, Omega_eff, to, tn

    def compute_Fdot_and_work(Q_, vQ, to, tn, Om_raw, Om_eff, K_, c_e, ek_t, gd_dot, in_prod):
        if in_prod:
            t_q = params.old_relax_mob * np.sum(to * to, axis=(1, 2)) + \
                  params.new_fiber_mob * np.sum(tn * tn, axis=(1, 2))
            t_r = params.eta_r * np.sum(Om_eff * Om_raw, axis=(1, 2, 3))
        else:
            t_q = np.sum(vQ * vQ, axis=(1, 2))
            t_r = params.eta_r * np.sum(Om_raw * Om_raw, axis=(1, 2, 3))
        t_k = np.sum(ek_t * bessel_r0(K_) * ((clr_cost_slope(K_, params.r) - c_e) ** 2), axis=1)
        D_auto = t_q + t_r + t_k
        if gd_dot != 0.0:
            G = np.matmul(Q_, np.swapaxes(Q_, 1, 2))
            mx = np.max(params.beta * G, axis=2, keepdims=True)
            lse = mx[:, :, 0] + np.log(np.mean(np.exp(params.beta * G - mx), axis=2))
            W_dot = -(gd_dot / params.beta) * np.sum(lse, axis=1)
        else:
            W_dot = np.zeros(R_b, dtype=np.float64)
        return D_auto, W_dot

    dt = params.dt
    steps = params.steps
    F_init = None
    F_prev = None
    min_dF_post_rel = float("inf")
    max_fiber_norm_err = 0.0
    handoff_jump = 0.0
    int_Fdot = np.zeros(R_b, dtype=np.float64)
    int_Wdot = np.zeros(R_b, dtype=np.float64)
    K_min = float(np.min(K))
    prev_in_prod = use_product_bundle and (0.0 < params.T_rel - 1e-12)

    if record_audit:
        gd0, _, _, _ = sched(0.0)
        F_init, _, _ = eval_compact_F(Q, R, K, edges, M_op, params.r, params.g1, params.g2, gd0, params.beta)
        F_prev = F_init.copy()

    for step in range(steps):
        t1 = step * dt
        t2 = (step + 0.5) * dt
        t_end = (step + 1) * dt
        gd1, _, ek1, ip1 = sched(t1)
        gd2, gdd2, ek2, ip2 = sched(t2)

        if record_audit and prev_in_prod and (not ip1):
            F_before, _, _ = eval_compact_F(Q, R, K, edges, M_op, params.r, params.g1, params.g2, gd1, params.beta)
            Q_rel = Q / np.linalg.norm(Q, axis=2, keepdims=True)
            F_after, _, _ = eval_compact_F(Q_rel, R, K, edges, M_op, params.r, params.g1, params.g2, gd1, params.beta)
            handoff_jump = float(np.max(np.abs(F_after - F_before)))
        prev_in_prod = ip1

        vQ1, O1, dK1, _, _, _, _, _ = derivs(Q, R, K, gd1, ek1, ip1)
        Qm = renorm_Q(Q + 0.5 * dt * vQ1, ip1)
        Rm = cayley_batch(0.5 * dt * O1, R)
        Km = K + 0.5 * dt * dK1
        km_min = float(np.min(Km))
        if not (km_min > 0.0 and math.isfinite(km_min)):
            raise RuntimeError(f"Spawn midpoint bond positivity violation at step {step}: min_Km={km_min}")
        vQ2, O2, dK2, c_m, Om_raw_m, Om_eff_m, to_m, tn_m = derivs(Qm, Rm, Km, gd2, ek2, ip2)
        if record_audit:
            da, wd = compute_Fdot_and_work(Qm, vQ2, to_m, tn_m, Om_raw_m, Om_eff_m, Km, c_m, ek2, gdd2, ip2)
            int_Fdot += dt * (da + wd)
            int_Wdot += dt * wd
        Q = renorm_Q(Q + dt * vQ2, ip2)
        R = cayley_batch(dt * O2, R)
        K = K + dt * dK2
        k_min_now = min(km_min, float(np.min(K)))
        if not (k_min_now > 0.0 and math.isfinite(k_min_now)):
            raise RuntimeError(f"Spawn full-step bond positivity violation at step {step}: min_K={k_min_now}")
        K_min = min(K_min, k_min_now)
        if record_audit:
            if ip2:
                e_old = float(np.max(np.abs(np.sum(Q[:, :, :D_old] ** 2, axis=2) - 0.5)))
                e_new = float(np.max(np.abs(np.sum(Q[:, :, D_old:] ** 2, axis=2) - 0.5)))
                max_fiber_norm_err = max(max_fiber_norm_err, e_old, e_new)
            gd_e, _, _, _ = sched(t_end)
            F_now, _, _ = eval_compact_F(Q, R, K, edges, M_op, params.r, params.g1, params.g2, gd_e, params.beta)
            if t1 >= params.T_rel:
                min_dF_post_rel = min(min_dF_post_rel, float(np.min(F_now - F_prev)))
            F_prev = F_now

    gd_final, _, _, _ = sched(steps * dt)
    F_fin, c_fin, _ = eval_compact_F(Q, R, K, edges, M_op, params.r, params.g1, params.g2, gd_final, params.beta)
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
        "gd_cold_eq": float(gd_cold_eq),
    }
    if record_audit:
        D = D_old + D_new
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
            "work_total": float(int_Wdot[best]),
            "min_dF_post_rel": float(min_dF_post_rel),
            "max_fiber_norm_err": float(max_fiber_norm_err),
            "handoff_jump": float(handoff_jump),
            "K_min": float(K_min),
            "ortho_err": ortho_err,
            "det_err": det_err,
            "norm_err": norm_err,
            "balance_err": bal_err,
            "gd_cold_eq": float(gd_cold_eq),
        }
    return out


# =============================================================================
# 3. NON-COMPACT CONFORMAL SL(2, R) SCALE-WIDTH COOLING SOLVER
# =============================================================================

@dataclass(frozen=True)
class ConformalAnnealParams:
    r: float = 5.4
    sigma_hot: float = 1.40
    sigma_cold: float = 0.28
    eta_u: float = 0.10
    eta_l: float = 0.10
    eta_b: float = 0.10
    eta_k: float = 0.25
    g1: float = 0.20
    gv: float = 8.0
    gy: float = 2.0
    tau: float = 0.30
    beta: float = 350.0
    k0: float = 0.40
    dt: float = 0.010
    steps: int = 7000
    R_batch: int = 8
    T_cool: float = 31.5
    T_k_start: float = 21.0
    T_k_span: float = 17.5
    anneal: bool = True


def eval_conformal_F(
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
) -> Tuple[np.ndarray, np.ndarray]:
    """Evaluate exact PrimeTowerEquilibrium.sl2FreeCapital and conformal alignments c_e."""
    src, dst, op = edges[:, 0], edges[:, 1], edges[:, 2]
    s2 = sigma * sigma
    ep_e = np.exp(0.5 * lam)[:, op]
    em_e = np.exp(-0.5 * lam)[:, op]
    dx = em_e * x[:, dst] - ep_e * x[:, src] - bt[:, op]
    dy = em_e * y[:, dst] - ep_e * y[:, src]
    d2 = dx * dx + dy * dy
    c_e = (s2 - d2) / (s2 + d2)
    diffx = x[:, :, None] - x[:, None, :]
    diffy = y[:, :, None] - y[:, None, :]
    dist2 = diffx * diffx + diffy * diffy
    mx = np.max(-beta * dist2, axis=2, keepdims=True)
    lse = mx[:, :, 0] + np.log(np.mean(np.exp(-beta * dist2 - mx), axis=2))
    F = (
        np.sum(K * c_e - clr_cost_exact(K, r), axis=1)
        - 0.5 * g1 * (np.sum(x, axis=1) ** 2)
        - 0.25 * gv * ((np.mean(x * x, axis=1) - 1.0) ** 2)
        - 0.5 * gy * np.sum(y * y, axis=1)
        - tau * np.sum(lse, axis=1)
    )
    return F, c_e


def init_conformal_state(rng: np.random.Generator, R_batch: int, W: int, M_op: int) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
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
    params: ConformalAnnealParams,
    mode: str = "live_conf_anneal",
    seed: int = 0,
    init_state: Optional[Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = None,
    init_K: Optional[np.ndarray] = None,
    record_audit: bool = False,
) -> Dict[str, np.ndarray]:
    """Run exact unclipped 2D conformal SL(2, R) ODE with scale-width cooling."""
    rng = np.random.default_rng(seed)
    work_edges = edges[edges[:, 2] >= 3] if mode == "mult_only_anneal" else edges
    E = len(work_edges)

    is_rx11 = (mode == "rx11_fixed_sigma")
    r_eff = 4.8 if is_rx11 else params.r
    tau_eff = 0.45 if is_rx11 else params.tau
    gy_eff = 1.5 if is_rx11 else params.gy
    k0_eff = 0.80 if is_rx11 else params.k0
    eta_k_eff = 0.25 if is_rx11 else params.eta_k
    sig_hot_eff = 0.32 if is_rx11 else (params.sigma_hot if params.anneal else params.sigma_cold)
    sig_cold_eff = 0.32 if is_rx11 else params.sigma_cold
    use_cool = (not is_rx11) and params.anneal
    T_total = params.steps * params.dt
    tk_start_eff = (0.30 * T_total) if is_rx11 else params.T_k_start
    tk_span_eff = (0.20 * T_total) if is_rx11 else params.T_k_span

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
        K = np.full((R_b, E), k0_eff, dtype=np.float64)

    src = work_edges[:, 0].astype(np.int64)
    dst = work_edges[:, 1].astype(np.int64)
    op = work_edges[:, 2].astype(np.int64)
    M_dst = np.zeros((E, W), dtype=np.float64)
    M_dst[np.arange(E), dst] = 1.0
    M_src = np.zeros((E, W), dtype=np.float64)
    M_src[np.arange(E), src] = 1.0
    M_opm = np.zeros((E, M_op), dtype=np.float64)
    M_opm[np.arange(E), op] = 1.0

    gd = tau_eff * params.beta
    frozen_k = mode in ("frozen_k_anneal", "preserved_k_held", "scrambled_k_held")
    ungated_k = (mode == "ungated_clr_anneal")

    def sched(t_phys: float) -> Tuple[float, float, float]:
        if use_cool:
            w, dw_dt = _cosine_cool(t_phys, params.T_cool)
            sig_t = sig_cold_eff + (sig_hot_eff - sig_cold_eff) * w
            sig_dot = (sig_hot_eff - sig_cold_eff) * dw_dt
        else:
            sig_t, sig_dot = sig_cold_eff, 0.0
        if is_rx11:
            ramp = 0.0 if t_phys < tk_start_eff else min(1.0, (t_phys - tk_start_eff) / max(1e-9, tk_span_eff))
            ek_t = eta_k_eff * ramp
        else:
            ramp = 0.0 if t_phys < tk_start_eff else min(1.0, (t_phys - tk_start_eff) / max(1e-9, tk_span_eff))
            ek_t = eta_k_eff * (0.01 + 0.99 * ramp)
        return sig_t, sig_dot, ek_t

    def derivs(x_, y_, lam_, bt_, K_, sig_t: float, ek_t: float):
        s2 = sig_t * sig_t
        lam_abs = float(np.max(np.abs(lam_)))
        if not (lam_abs <= 20.0 and math.isfinite(lam_abs)):
            raise RuntimeError(f"Conformal scale overflow: max|lam|={lam_abs}")
        ep_e = np.exp(0.5 * lam_)[:, op]
        em_e = np.exp(-0.5 * lam_)[:, op]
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
        gy_v -= gy_eff * y_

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
            dK = ek_t * (bessel_r0(K_) * c_bar - 2.0 * K_ / r_eff)
        else:
            dK = ek_t * (bessel_r0(K_) * c_e - 2.0 * K_ / r_eff)
        return gx, gy_v, gl, gb, dK, c_e, d2

    dt = params.dt
    steps = params.steps
    K_min = float(np.min(K))
    max_abs_lam = float(np.max(np.abs(lam)))

    for step in range(steps):
        t1 = step * dt
        t2 = (step + 0.5) * dt
        s1, _, ek1 = sched(t1)
        s2, _, ek2 = sched(t2)
        gx1, gy1, gl1, gb1, dk1, _, _ = derivs(x, y, lam, bt, K, s1, ek1)
        xm = x + 0.5 * dt * params.eta_u * gx1
        ym = y + 0.5 * dt * params.eta_u * gy1
        lm = lam + 0.5 * dt * params.eta_l * gl1
        bm = bt + 0.5 * dt * params.eta_b * gb1
        Km = K + 0.5 * dt * dk1
        km_min = float(np.min(Km))
        if not (km_min > 0.0 and math.isfinite(km_min)):
            raise RuntimeError(f"Conformal midpoint bond positivity violation at step {step}: min_Km={km_min}")
        gx2, gy2, gl2, gb2, dk2, _, _ = derivs(xm, ym, lm, bm, Km, s2, ek2)
        x = x + dt * params.eta_u * gx2
        y = y + dt * params.eta_u * gy2
        lam = lam + dt * params.eta_l * gl2
        bt = bt + dt * params.eta_b * gb2
        K = K + dt * dk2
        k_min_now = min(km_min, float(np.min(K)))
        if not (k_min_now > 0.0 and math.isfinite(k_min_now)):
            raise RuntimeError(f"Conformal full-step bond positivity violation at step {step}: min_K={k_min_now}")
        K_min = min(K_min, k_min_now)
        max_abs_lam = max(max_abs_lam, float(np.max(np.abs(lm))), float(np.max(np.abs(lam))))

    lam_fin_abs = float(np.max(np.abs(lam)))
    if not (lam_fin_abs <= 20.0 and math.isfinite(lam_fin_abs)):
        raise RuntimeError(f"Conformal terminal scale overflow: max|lam|={lam_fin_abs}")
    s_final, _, _ = sched(steps * dt)
    F_fin, c_fin = eval_conformal_F(x, y, lam, bt, K, work_edges, r_eff, s_final, params.g1, params.gv, gy_eff, tau_eff, params.beta)
    best = int(np.argmax(F_fin))
    b_phys_all = np.exp(0.5 * lam) * bt
    return {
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
        "K_min": float(K_min),
        "max_abs_lam": float(max_abs_lam),
    }


# =============================================================================
# 4. JOINT ADELIC CRYSTAL SOLVER WITH AUTONOMOUS DEGREE-SCALED FINITE PLACE
#    (MATCHES PrimeTowerEquilibrium.lean §4 1-TO-1 WITH FULL FIRST-LAW AUDIT)
# =============================================================================

@dataclass(frozen=True)
class AdelicEqParams:
    r: float = 5.0
    sigma_hot: float = 1.40
    sigma_cold: float = 0.30
    tau_a: float = 0.40
    beta_a: float = 350.0
    g1_a: float = 0.20
    gv_a: float = 8.0
    gy_a: float = 1.8
    g1_f: float = 0.05
    g2_f: float = 0.25
    alpha_eq: float = ALPHA_EQ
    beta_f: float = BETA_COMPACT_EQ
    eta_u: float = 0.10
    eta_l: float = 0.10
    eta_b: float = 0.10
    eta_Q: float = 3.0
    eta_R: float = 1.5
    eta_k: float = 1.20
    k0: float = 0.35
    dt: float = 0.010
    steps: int = 6000
    R_batch: int = 8
    T_cool: float = 24.0
    T_k_start: float = 20.0
    T_k_span: float = 10.0


def eval_adelic_F(
    x: np.ndarray,
    y: np.ndarray,
    lam: np.ndarray,
    bt: np.ndarray,
    Q: np.ndarray,
    R: np.ndarray,
    K_sh_ar: np.ndarray,
    K_sh_fi: np.ndarray,
    K_ar: np.ndarray,
    K_fi: np.ndarray,
    all_ar: np.ndarray,
    all_fi: np.ndarray,
    params: AdelicEqParams,
    sigma: float,
    gd_f: float,
    beta_f: float,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Evaluate exact PrimeTowerEquilibrium.adelicFreeCapital = F_ar + F_fi."""
    K_ar_full = np.concatenate([K_sh_ar, K_ar], axis=1)
    K_fi_full = np.concatenate([K_sh_fi, K_fi], axis=1)
    F_ar, _ = eval_conformal_F(
        x, y, lam, bt, K_ar_full, all_ar, params.r, sigma,
        params.g1_a, params.gv_a, params.gy_a, params.tau_a, params.beta_a,
    )
    F_fi, _, _ = eval_compact_F(
        Q, R, K_fi_full, all_fi, 5, params.r, params.g1_f, params.g2_f, gd_f, beta_f,
    )
    return F_ar + F_fi, F_ar, F_fi


def run_adelic_crystal(
    W: int,
    sh_edges: np.ndarray,
    ar_edges: np.ndarray,
    fi_edges: np.ndarray,
    params: AdelicEqParams,
    mode: str = "live_adelic_eq",
    seed: int = 0,
    init_bundle: Optional[Dict[str, np.ndarray]] = None,
    record_audit: bool = False,
) -> Dict[str, np.ndarray]:
    """Run joint Aff+(R) x SO(8) adelic crystal with autonomous degree-scaled finite-place
    equilibrium repulsion + smooth Archimedean scale cooling + shared living CLR bonds."""
    rng = np.random.default_rng(seed)
    D = 8
    E_sh, E_ar, E_fi = len(sh_edges), len(ar_edges), len(fi_edges)
    all_ar = np.concatenate([sh_edges, ar_edges], axis=0)
    all_fi = np.concatenate([sh_edges, fi_edges], axis=0)

    is_rx12 = (mode == "rx12_anneal_adelic")
    gd_f_auto = degree_scaled_gd(W, E_sh + E_fi, params.r, params.alpha_eq)

    if is_rx12:
        gdf_hot_eff = 5.50
        gdf_cold_eff = 0.50
        beta_f_eff = 10.0
    else:
        # Autonomous constant finite-place equilibrium floor (W_fi == 0)!
        gdf_hot_eff = gdf_cold_eff = gd_f_auto
        beta_f_eff = params.beta_f
    tk_start_eff = params.T_k_start
    tk_span_eff = params.T_k_span

    if init_bundle is not None:
        x = np.array(init_bundle["x"], dtype=np.float64, copy=True)
        y = np.array(init_bundle["y"], dtype=np.float64, copy=True)
        lam = np.array(init_bundle["lam"], dtype=np.float64, copy=True)
        bt = np.array(init_bundle["bt"], dtype=np.float64, copy=True)
        Q = np.array(init_bundle["Q"], dtype=np.float64, copy=True)
        R = np.array(init_bundle["R"], dtype=np.float64, copy=True)
        K_sh_ar = np.array(init_bundle["K_sh_ar"], dtype=np.float64, copy=True)
        K_sh_fi = np.array(init_bundle["K_sh_fi"], dtype=np.float64, copy=True)
        K_ar = np.array(init_bundle["K_ar"], dtype=np.float64, copy=True)
        K_fi = np.array(init_bundle["K_fi"], dtype=np.float64, copy=True)
        R_b = x.shape[0]
    else:
        R_b = params.R_batch
        x, y, lam, bt = init_conformal_state(rng, R_b, W, 6)
        Q = rng.normal(0.0, 1.0, size=(R_b, W, D))
        Q /= np.linalg.norm(Q, axis=2, keepdims=True)
        R = random_so_batch(rng, R_b, 5, D, abelian=False)
        K_sh_ar = np.full((R_b, E_sh), params.k0, dtype=np.float64)
        K_sh_fi = np.full((R_b, E_sh), params.k0, dtype=np.float64)
        K_ar = np.full((R_b, E_ar), params.k0, dtype=np.float64)
        K_fi = np.full((R_b, E_fi), params.k0, dtype=np.float64)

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

    gd_a = params.tau_a * params.beta_a
    frozen = (mode == "frozen_k_adelic")
    decoupled = (mode == "decoupled_places")

    def sched(t_phys: float) -> Tuple[float, float, float, float, float]:
        w, dw_dt = _cosine_cool(t_phys, params.T_cool)
        sig_t = params.sigma_cold + (params.sigma_hot - params.sigma_cold) * w
        sig_dot = (params.sigma_hot - params.sigma_cold) * dw_dt
        gdf_t = gdf_cold_eff + (gdf_hot_eff - gdf_cold_eff) * w
        gdf_dot = (gdf_hot_eff - gdf_cold_eff) * dw_dt
        ramp = 0.0 if t_phys < tk_start_eff else min(1.0, (t_phys - tk_start_eff) / max(1e-9, tk_span_eff))
        ek_t = params.eta_k * (0.002 + 0.998 * ramp)
        return sig_t, sig_dot, gdf_t, gdf_dot, ek_t

    def derivs(x_, y_, lam_, bt_, Q_, R_, Ksh_a_, Ksh_f_, Kar_, Kfi_, sig_t: float, gdf_t: float, ek_t: float):
        K_ar_eff = np.concatenate([Ksh_a_, Kar_], axis=1)
        K_fi_eff = np.concatenate([Ksh_f_, Kfi_], axis=1)
        s2 = sig_t * sig_t
        lam_abs = float(np.max(np.abs(lam_)))
        if not (lam_abs <= 20.0 and math.isfinite(lam_abs)):
            raise RuntimeError(f"Adelic conformal scale overflow: max|lam|={lam_abs}")
        ep_e = np.exp(0.5 * lam_)[:, ar_op]
        em_e = np.exp(-0.5 * lam_)[:, ar_op]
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

        RQ_src, RtQ_dst, c_fi_all = _compact_op_transport(Q_, R_, fi_src, fi_dst, fi_op_masks)
        gQ = np.matmul(M_fi_dst_T, K_fi_eff[:, :, None] * RQ_src) + \
             np.matmul(M_fi_src_T, K_fi_eff[:, :, None] * RtQ_dst)
        gQ -= params.g1_f * np.sum(Q_, axis=1, keepdims=True)
        G = np.matmul(Q_, np.swapaxes(Q_, 1, 2))
        gQ -= (params.g2_f / W) * np.matmul(G, Q_)
        l_f = beta_f_eff * G
        l_f -= np.max(l_f, axis=2, keepdims=True)
        ex_f = np.exp(l_f)
        P_f = ex_f / np.sum(ex_f, axis=2, keepdims=True)
        gQ -= gdf_t * np.matmul(P_f + np.swapaxes(P_f, 1, 2), Q_)
        vQ = gQ - np.sum(Q_ * gQ, axis=2, keepdims=True) * Q_
        Omega = np.zeros_like(R_)
        for a, m in enumerate(fi_op_masks):
            if not np.any(m):
                continue
            Qd_w = K_fi_eff[:, m, None] * Q_[:, fi_dst[m], :]
            M_a = np.matmul(np.swapaxes(Qd_w, 1, 2), Q_[:, fi_src[m], :])
            MRt = np.matmul(M_a, np.swapaxes(R_[:, a, :, :], 1, 2))
            Omega[:, a, :, :] = 0.5 * (MRt - np.swapaxes(MRt, 1, 2))

        if frozen:
            dKsh_a = np.zeros_like(Ksh_a_)
            dKsh_f = np.zeros_like(Ksh_f_)
            dKar = np.zeros_like(Kar_)
            dKfi = np.zeros_like(Kfi_)
        elif decoupled:
            dKsh_a = ek_t * (bessel_r0(Ksh_a_) * c_ar_all[:, :E_sh] - 2.0 * Ksh_a_ / params.r)
            dKsh_f = ek_t * (bessel_r0(Ksh_f_) * c_fi_all[:, :E_sh] - 2.0 * Ksh_f_ / params.r)
            dKar = ek_t * (bessel_r0(Kar_) * c_ar_all[:, E_sh:] - 2.0 * Kar_ / params.r)
            dKfi = ek_t * (bessel_r0(Kfi_) * c_fi_all[:, E_sh:] - 2.0 * Kfi_ / params.r)
        else:
            c_sh = 0.5 * c_ar_all[:, :E_sh] + 0.5 * c_fi_all[:, :E_sh]
            dKsh = ek_t * (bessel_r0(Ksh_a_) * c_sh - 2.0 * Ksh_a_ / params.r)
            dKsh_a = dKsh
            dKsh_f = dKsh
            dKar = ek_t * (bessel_r0(Kar_) * c_ar_all[:, E_sh:] - 2.0 * Kar_ / params.r)
            dKfi = ek_t * (bessel_r0(Kfi_) * c_fi_all[:, E_sh:] - 2.0 * Kfi_ / params.r)

        return (
            gx, gy_v, gl, gb, vQ, Omega,
            dKsh_a, dKsh_f, dKar, dKfi,
            c_ar_all, c_fi_all, d2,
        )

    def compute_Fdot_and_work(
        Q_, gx, gy_v, gl, gb, vQ, Omega, Ksh_a_, Ksh_f_, Kar_, Kfi_,
        c_ar_all, c_fi_all, d2, sig_t, sig_dot, gdf_dot, ek_t,
    ) -> Tuple[np.ndarray, np.ndarray]:
        # Exact Theorem 12 coupled Adelic first law!
        D_ar_geom = (
            params.eta_u * np.sum(gx * gx, axis=1)
            + params.eta_u * np.sum(gy_v * gy_v, axis=1)
            + params.eta_l * np.sum(gl * gl, axis=1)
            + params.eta_b * np.sum(gb * gb, axis=1)
        )
        D_fi_geom = (
            params.eta_Q * np.sum(vQ * vQ, axis=(1, 2))
            + params.eta_R * np.sum(Omega * Omega, axis=(1, 2, 3))
        )
        if frozen:
            D_K = np.zeros(R_b, dtype=np.float64)
        elif decoupled:
            D_sh_a = np.sum(ek_t * bessel_r0(Ksh_a_) * ((clr_cost_slope(Ksh_a_, params.r) - c_ar_all[:, :E_sh]) ** 2), axis=1)
            D_sh_f = np.sum(ek_t * bessel_r0(Ksh_f_) * ((clr_cost_slope(Ksh_f_, params.r) - c_fi_all[:, :E_sh]) ** 2), axis=1)
            D_ar_k = np.sum(ek_t * bessel_r0(Kar_) * ((clr_cost_slope(Kar_, params.r) - c_ar_all[:, E_sh:]) ** 2), axis=1)
            D_fi_k = np.sum(ek_t * bessel_r0(Kfi_) * ((clr_cost_slope(Kfi_, params.r) - c_fi_all[:, E_sh:]) ** 2), axis=1)
            D_K = D_sh_a + D_sh_f + D_ar_k + D_fi_k
        else:
            c_sh = 0.5 * c_ar_all[:, :E_sh] + 0.5 * c_fi_all[:, :E_sh]
            # Exact factor of 2 from F_tot = F_ar + F_fi sharing K_sh!
            D_sh = 2.0 * np.sum(ek_t * bessel_r0(Ksh_a_) * ((clr_cost_slope(Ksh_a_, params.r) - c_sh) ** 2), axis=1)
            D_ar_k = np.sum(ek_t * bessel_r0(Kar_) * ((clr_cost_slope(Kar_, params.r) - c_ar_all[:, E_sh:]) ** 2), axis=1)
            D_fi_k = np.sum(ek_t * bessel_r0(Kfi_) * ((clr_cost_slope(Kfi_, params.r) - c_fi_all[:, E_sh:]) ** 2), axis=1)
            D_K = D_sh + D_ar_k + D_fi_k
        D_auto = D_ar_geom + D_fi_geom + D_K

        W_dot = np.zeros(R_b, dtype=np.float64)
        if sig_dot != 0.0:
            s2 = sig_t * sig_t
            dc_ds = (4.0 * sig_t * d2) / ((s2 + d2) ** 2)
            K_ar_eff = np.concatenate([Ksh_a_, Kar_], axis=1)
            W_dot += sig_dot * np.sum(K_ar_eff * dc_ds, axis=1)
        if gdf_dot != 0.0:
            G = np.matmul(Q_, np.swapaxes(Q_, 1, 2))
            mx = np.max(beta_f_eff * G, axis=2, keepdims=True)
            lse = mx[:, :, 0] + np.log(np.mean(np.exp(beta_f_eff * G - mx), axis=2))
            W_dot -= (gdf_dot / beta_f_eff) * np.sum(lse, axis=1)
        return D_auto, W_dot

    dt = params.dt
    F_init = None
    F_prev = None
    min_dF_post_cool = float("inf")
    int_Fdot = np.zeros(R_b, dtype=np.float64)
    int_Wdot = np.zeros(R_b, dtype=np.float64)
    K_min = min(float(np.min(K_sh_ar)), float(np.min(K_sh_fi)), float(np.min(K_ar)), float(np.min(K_fi)))
    max_abs_lam = float(np.max(np.abs(lam)))

    if record_audit:
        s0, _, gf0, _, _ = sched(0.0)
        F_init, _, _ = eval_adelic_F(x, y, lam, bt, Q, R, K_sh_ar, K_sh_fi, K_ar, K_fi, all_ar, all_fi, params, s0, gf0, beta_f_eff)
        F_prev = F_init.copy()

    for step in range(params.steps):
        t1 = step * dt
        t2 = (step + 0.5) * dt
        t_end = (step + 1) * dt
        s1, _, gf1, _, ek1 = sched(t1)
        s2, sd2, gf2, gfd2, ek2 = sched(t2)
        gx1, gy1, gl1, gb1, vQ1, O1, dsa1, dsf1, dar1, dfi1, _, _, _ = derivs(
            x, y, lam, bt, Q, R, K_sh_ar, K_sh_fi, K_ar, K_fi, s1, gf1, ek1
        )
        xm = x + 0.5 * dt * params.eta_u * gx1
        ym = y + 0.5 * dt * params.eta_u * gy1
        lm = lam + 0.5 * dt * params.eta_l * gl1
        bm = bt + 0.5 * dt * params.eta_b * gb1
        Qm = Q + 0.5 * dt * params.eta_Q * vQ1
        Qm /= np.linalg.norm(Qm, axis=2, keepdims=True)
        Rm = cayley_batch(0.5 * dt * params.eta_R * O1, R)
        Ksam = K_sh_ar + 0.5 * dt * dsa1
        Ksfm = K_sh_fi + 0.5 * dt * dsf1
        Karm = K_ar + 0.5 * dt * dar1
        Kfim = K_fi + 0.5 * dt * dfi1
        km_min = min(float(np.min(Ksam)), float(np.min(Ksfm)), float(np.min(Karm)), float(np.min(Kfim)))
        if not (km_min > 0.0 and math.isfinite(km_min)):
            raise RuntimeError(f"Adelic midpoint bond positivity violation at step {step}: min_Km={km_min}")
        gx2, gy2, gl2, gb2, vQ2, O2, dsa2, dsf2, dar2, dfi2, car_m, cfi_m, d2_m = derivs(
            xm, ym, lm, bm, Qm, Rm, Ksam, Ksfm, Karm, Kfim, s2, gf2, ek2
        )
        if record_audit:
            da, wd = compute_Fdot_and_work(
                Qm, gx2, gy2, gl2, gb2, vQ2, O2, Ksam, Ksfm, Karm, Kfim,
                car_m, cfi_m, d2_m, s2, sd2, gfd2, ek2,
            )
            int_Fdot += dt * (da + wd)
            int_Wdot += dt * wd
        x = x + dt * params.eta_u * gx2
        y = y + dt * params.eta_u * gy2
        lam = lam + dt * params.eta_l * gl2
        bt = bt + dt * params.eta_b * gb2
        Q = Q + dt * params.eta_Q * vQ2
        Q /= np.linalg.norm(Q, axis=2, keepdims=True)
        R = cayley_batch(dt * params.eta_R * O2, R)
        K_sh_ar = K_sh_ar + dt * dsa2
        K_sh_fi = K_sh_fi + dt * dsf2
        K_ar = K_ar + dt * dar2
        K_fi = K_fi + dt * dfi2
        k_min_now = min(km_min, float(np.min(K_sh_ar)), float(np.min(K_sh_fi)), float(np.min(K_ar)), float(np.min(K_fi)))
        if not (k_min_now > 0.0 and math.isfinite(k_min_now)):
            raise RuntimeError(f"Adelic full-step bond positivity violation at step {step}: min_K={k_min_now}")
        K_min = min(K_min, k_min_now)
        max_abs_lam = max(max_abs_lam, float(np.max(np.abs(lm))), float(np.max(np.abs(lam))))
        if record_audit:
            se, _, gfe, _, _ = sched(t_end)
            F_now, _, _ = eval_adelic_F(x, y, lam, bt, Q, R, K_sh_ar, K_sh_fi, K_ar, K_fi, all_ar, all_fi, params, se, gfe, beta_f_eff)
            if t1 >= params.T_cool:
                min_dF_post_cool = min(min_dF_post_cool, float(np.min(F_now - F_prev)))
            F_prev = F_now

    lam_fin_abs = float(np.max(np.abs(lam)))
    if not (lam_fin_abs <= 20.0 and math.isfinite(lam_fin_abs)):
        raise RuntimeError(f"Adelic terminal conformal scale overflow: max|lam|={lam_fin_abs}")
    s_fin, _, gf_fin, _, _ = sched(params.steps * dt)
    F_tot, F_ar_fin, F_fi_fin = eval_adelic_F(x, y, lam, bt, Q, R, K_sh_ar, K_sh_fi, K_ar, K_fi, all_ar, all_fi, params, s_fin, gf_fin, beta_f_eff)
    best = int(np.argmax(F_tot))
    b_phys = np.exp(0.5 * lam[best]) * bt[best]
    out: Dict[str, np.ndarray] = {
        "x_all": x,
        "y_all": y,
        "lam_all": lam,
        "bt_all": bt,
        "Q_all": Q,
        "R_all": R,
        "K_sh_ar_all": K_sh_ar,
        "K_sh_fi_all": K_sh_fi,
        "K_ar_all": K_ar,
        "K_fi_all": K_fi,
        "F_all": F_tot,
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
        "F_ar": float(F_ar_fin[best]),
        "F_fi": float(F_fi_fin[best]),
        "best_idx": best,
        "gd_f_used": float(gf_fin),
    }
    if record_audit:
        I_D = np.eye(D, dtype=np.float64)[None, None, :, :]
        RtR = np.matmul(np.swapaxes(R, 2, 3), R)
        ortho_err = float(np.max(np.abs(RtR - I_D)))
        det_err = float(np.max(np.abs(np.linalg.det(R) - 1.0)))
        norm_err = float(np.max(np.abs(np.linalg.norm(Q, axis=2) - 1.0)))
        sl2_det_err = float(np.max(np.abs(np.exp(0.5 * lam) * np.exp(-0.5 * lam) - 1.0)))
        dF_tot = F_tot - F_init
        bal_err = float(np.max(np.abs(dF_tot - int_Fdot) / (np.abs(dF_tot) + 1.0)))
        out["audit"] = {
            "F_init": float(F_init[best]),
            "F_final": float(F_tot[best]),
            "work_total": float(int_Wdot[best]),
            "min_dF_post_cool": float(min_dF_post_cool),
            "K_min": float(K_min),
            "ortho_err": ortho_err,
            "det_err": det_err,
            "norm_err": norm_err,
            "sl2_det_err": sl2_det_err,
            "max_abs_lam": float(max_abs_lam),
            "balance_err": bal_err,
            "gd_f_used": float(gf_fin),
        }
    return out
