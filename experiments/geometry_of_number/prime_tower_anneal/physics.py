"""Exact continuous-time living-lattice integrators matching PrimeTowerAnneal.lean 1-to-1."""
from dataclasses import dataclass
import math
from typing import Dict, Optional, Sequence, Tuple
import numpy as np
from scipy.special import i0e, i1e

_GL_X, _GL_W = np.polynomial.legendre.leggauss(16)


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
# 1. COMPACT SO(D) BASIN-ANNEALED SOLVER (MATCHES PrimeTowerAnneal.lean §1)
# =============================================================================

@dataclass(frozen=True)
class CompactAnnealParams:
    r: float = 5.0
    eta_r: float = 0.50
    eta_k: float = 0.18
    g1: float = 0.05
    g2: float = 0.25
    gd_hot: float = 2.50
    gd_cold: float = 0.50
    beta: float = 10.0
    k0: float = 0.35
    dt: float = 0.04
    steps: int = 3200
    R_batch: int = 8
    T_cool: float = 44.8      # 0.35 * (3200 * 0.04) in continuous physical time!
    anneal: bool = True
    ek_soft_frac: float = 0.05
    ek_power: float = 2.0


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
    params: CompactAnnealParams,
    mode: str = "live_anneal",
    seed: int = 0,
    init_Q: Optional[np.ndarray] = None,
    init_R: Optional[np.ndarray] = None,
    init_K: Optional[np.ndarray] = None,
    record_audit: bool = False,
    renormalize_init: bool = True,
) -> Dict[str, np.ndarray]:
    """Run compact SO(D) living basin-annealed ODE (or matched control) via RK2 midpoint."""
    rng = np.random.default_rng(seed)
    E = len(edges)
    R_b = init_Q.shape[0] if init_Q is not None else params.R_batch
    abelian = (mode == "abelian_so2_anneal")
    use_anneal = params.anneal and (mode != "rx11_unannealed")
    gd_hot_eff = 0.0 if mode == "live_nematic" else (params.gd_hot if use_anneal else params.gd_cold)
    gd_cold_eff = 0.0 if mode == "live_nematic" else params.gd_cold
    k0_eff = 0.80 if mode == "rx11_unannealed" else params.k0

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
        if not use_anneal:
            return gd_cold_eff, 0.0, params.eta_k
        w, dw_dt = _cosine_cool(t_phys, params.T_cool)
        gd_t = gd_cold_eff + (gd_hot_eff - gd_cold_eff) * w
        gd_dot = (gd_hot_eff - gd_cold_eff) * dw_dt
        ek_t = params.eta_k * (params.ek_soft_frac + (1.0 - params.ek_soft_frac) * ((1.0 - w) ** params.ek_power))
        return gd_t, gd_dot, ek_t

    def derivs(Q_: np.ndarray, R_: np.ndarray, K_: np.ndarray, gd_t: float, ek_t: float):
        RQ_src, RtQ_dst, c_e = _compact_op_transport(Q_, R_, src, dst, op_masks)
        gQ = np.matmul(M_dst_T, K_[:, :, None] * RQ_src) + \
             np.matmul(M_src_T, K_[:, :, None] * RtQ_dst)
        gQ -= params.g1 * np.sum(Q_, axis=1, keepdims=True)
        G = np.matmul(Q_, np.swapaxes(Q_, 1, 2))
        gQ -= (params.g2 / N) * np.matmul(G, Q_)
        if gd_t > 0.0:
            logits = params.beta * G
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
        if mode == "frozen_k_anneal":
            dK = np.zeros_like(K_)
        elif mode == "ungated_clr_anneal":
            c_bar = np.mean(c_e, axis=1, keepdims=True)
            dK = ek_t * (bessel_r0(K_) * c_bar - 2.0 * K_ / params.r)
        else:
            dK = ek_t * (bessel_r0(K_) * c_e - 2.0 * K_ / params.r)
        return vQ, params.eta_r * Omega, dK, c_e, Omega

    def compute_Fdot_and_work(Q_, vQ, Omega_raw, K_, c_e, ek_t, gd_dot) -> Tuple[np.ndarray, np.ndarray]:
        t_q = np.sum(vQ * vQ, axis=(1, 2))
        t_r = params.eta_r * np.sum(Omega_raw * Omega_raw, axis=(1, 2, 3))
        if mode == "frozen_k_anneal":
            t_k = np.zeros(R_b, dtype=np.float64)
        elif mode == "ungated_clr_anneal":
            c_bar = np.mean(c_e, axis=1, keepdims=True)
            dK_u = ek_t * (bessel_r0(K_) * c_bar - 2.0 * K_ / params.r)
            t_k = np.sum((c_e - clr_cost_slope(K_, params.r)) * dK_u, axis=1)
        else:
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
    min_dF_post_cool = float("inf")
    int_Fdot = np.zeros(R_b, dtype=np.float64)
    int_Wdot = np.zeros(R_b, dtype=np.float64)
    K_min = float(np.min(K))
    if record_audit:
        gd0, _, _ = sched(0.0)
        F_init, _, _ = eval_compact_F(Q, R, K, edges, M_op, params.r, params.g1, params.g2, gd0, params.beta)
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
            F_now, _, _ = eval_compact_F(Q, R, K, edges, M_op, params.r, params.g1, params.g2, gd_e, params.beta)
            if (not use_anneal) or (t1 >= params.T_cool):
                min_dF_post_cool = min(min_dF_post_cool, float(np.min(F_now - F_prev)))
            F_prev = F_now

    gd_final, _, _ = sched(steps * dt)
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
            "work_total": float(int_Wdot[best]),
            "min_dF_post_cool": float(min_dF_post_cool),
            "K_min": float(K_min),
            "ortho_err": ortho_err,
            "det_err": det_err,
            "norm_err": norm_err,
            "balance_err": bal_err,
        }
    return out


# =============================================================================
# 2. PRODUCT-BUNDLE NUCLEATION -> ZERO-WORK FULL-SPHERE RELEASE (PrimeTowerAnneal.lean §3)
# =============================================================================

@dataclass(frozen=True)
class SpawnProductParams:
    r: float = 5.0
    eta_r: float = 0.50
    eta_k: float = 0.18
    g1: float = 0.05
    g2: float = 0.25
    gd_hot: float = 5.00
    gd_cold: float = 0.80
    beta: float = 12.0
    k0: float = 0.35
    dt: float = 0.04
    steps: int = 3200
    R_batch: int = 10
    T_rel: float = 76.8       # 0.60 * (3200 * 0.04) in continuous physical time!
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
    with block-diagonal SO(D_old) x SO(D_new) for t < T_rel, then exact zero-work release
    onto full autonomous S^{D-1} x SO(D) for t >= T_rel."""
    D = D_old + D_new
    E = len(edges)
    R_b = init_Q.shape[0]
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
        gd_t = params.gd_cold + (params.gd_hot - params.gd_cold) * w
        gd_dot = (params.gd_hot - params.gd_cold) * dw_dt
        # Smooth, strictly positive living CLR ramp (soft during nucleation, full autonomous eta_k for t >= T_rel)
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
        if ek_t > 0.0:
            t_k = np.sum(ek_t * bessel_r0(K_) * ((clr_cost_slope(K_, params.r) - c_e) ** 2), axis=1)
        else:
            t_k = np.zeros(R_b, dtype=np.float64)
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
    released = False

    if record_audit:
        gd0, _, _, _ = sched(0.0)
        F_init, _, _ = eval_compact_F(Q, R, K, edges, M_op, params.r, params.g1, params.g2, gd0, params.beta)
        F_prev = F_init.copy()

    for step in range(steps):
        t1 = step * dt
        t2 = (step + 0.5) * dt
        t_end = (step + 1) * dt
        gd1, _, ek1, in_p1 = sched(t1)
        gd2, gdd2, ek2, in_p2 = sched(t2)
        if record_audit and use_product_bundle and (not released) and (not in_p1):
            # Exact zero-work handoff check at release instant t1 >= T_rel
            F_before, _, _ = eval_compact_F(Q, R, K, edges, M_op, params.r, params.g1, params.g2, params.gd_cold, params.beta)
            F_after, _, _ = eval_compact_F(Q / np.linalg.norm(Q, axis=2, keepdims=True), R, K, edges, M_op, params.r, params.g1, params.g2, params.gd_cold, params.beta)
            handoff_jump = float(np.max(np.abs(F_after - F_before)))
            released = True

        vQ1, O1, dK1, _, _, _, _, _ = derivs(Q, R, K, gd1, ek1, in_p1)
        Qm = renorm_Q(Q + 0.5 * dt * vQ1, in_p1)
        Rm = cayley_batch(0.5 * dt * O1, R)
        Km = K + 0.5 * dt * dK1
        km_min = float(np.min(Km))
        if not (km_min > 0.0 and math.isfinite(km_min)):
            raise RuntimeError(f"Spawn midpoint bond positivity violation at step {step}: min_Km={km_min}")
        vQ2, O2, dK2, c_m, Om_raw_m, Om_eff_m, to_m, tn_m = derivs(Qm, Rm, Km, gd2, ek2, in_p2)
        if record_audit:
            da, wd = compute_Fdot_and_work(Qm, vQ2, to_m, tn_m, Om_raw_m, Om_eff_m, Km, c_m, ek2, gdd2, in_p2)
            int_Fdot += dt * (da + wd)
            int_Wdot += dt * wd
        Q = renorm_Q(Q + dt * vQ2, in_p2)
        R = cayley_batch(dt * O2, R)
        K = K + dt * dK2
        k_min_now = min(km_min, float(np.min(K)))
        if not (k_min_now > 0.0 and math.isfinite(k_min_now)):
            raise RuntimeError(f"Spawn full-step bond positivity violation at step {step}: min_K={k_min_now}")
        K_min = min(K_min, k_min_now)
        if record_audit:
            if in_p2:
                o_err = float(np.max(np.abs(np.sum(Q[:, :, :D_old] ** 2, axis=2) - 0.5)))
                n_err = float(np.max(np.abs(np.sum(Q[:, :, D_old:] ** 2, axis=2) - 0.5)))
                max_fiber_norm_err = max(max_fiber_norm_err, o_err, n_err)
            gd_e, _, _, _ = sched(t_end)
            F_now, _, _ = eval_compact_F(Q, R, K, edges, M_op, params.r, params.g1, params.g2, gd_e, params.beta)
            if t1 >= params.T_rel - 1e-12:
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
            "work_total": float(int_Wdot[best]),
            "min_dF_post_rel": float(min_dF_post_rel),
            "max_fiber_norm_err": float(max_fiber_norm_err),
            "handoff_jump": float(handoff_jump),
            "K_min": float(K_min),
            "ortho_err": ortho_err,
            "det_err": det_err,
            "norm_err": norm_err,
            "balance_err": bal_err,
        }
    return out


# =============================================================================
# 3. NON-COMPACT 2D CONFORMAL SL(2, R) SCALE-WIDTH COOLING (PrimeTowerAnneal.lean §2)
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
    T_cool: float = 31.5      # 0.45 * (7000 * 0.010) in continuous physical time!
    T_k_start: float = 21.0   # 0.30 * 70.0
    T_k_span: float = 17.5    # 0.25 * 70.0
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
    """Evaluate exact PrimeTowerAnneal.sl2FreeCapital and conformal alignments c_e."""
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
            sig_t = sig_cold_eff
            sig_dot = 0.0
        if is_rx11:
            # Exact historical R-X11 schedule (prime_tower/physics.py:532-537)
            ramp = 0.0 if t_phys < tk_start_eff else min(1.0, (t_phys - tk_start_eff) / max(1e-9, tk_span_eff))
            ek_t = eta_k_eff * ramp
        else:
            # Strictly positive soft-to-full living mobility from t=0 (dK/dt != 0 everywhere)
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

    def compute_Fdot_and_work(gx, gy_v, gl, gb, K_, c_e, d2, sig_t, sig_dot, ek_t):
        t_x = params.eta_u * np.sum(gx * gx, axis=1)
        t_y = params.eta_u * np.sum(gy_v * gy_v, axis=1)
        t_l = params.eta_l * np.sum(gl * gl, axis=1)
        t_b = params.eta_b * np.sum(gb * gb, axis=1)
        if frozen_k or ek_t == 0.0:
            t_k = np.zeros(R_b, dtype=np.float64)
        elif ungated_k:
            c_bar = np.mean(c_e, axis=1, keepdims=True)
            dK_u = ek_t * (bessel_r0(K_) * c_bar - 2.0 * K_ / r_eff)
            t_k = np.sum((c_e - clr_cost_slope(K_, r_eff)) * dK_u, axis=1)
        else:
            t_k = np.sum(ek_t * bessel_r0(K_) * ((clr_cost_slope(K_, r_eff) - c_e) ** 2), axis=1)
        D_auto = t_x + t_y + t_l + t_b + t_k
        if sig_dot != 0.0:
            s2 = sig_t * sig_t
            dc_ds = (4.0 * sig_t * d2) / ((s2 + d2) ** 2)
            W_dot = sig_dot * np.sum(K_ * dc_ds, axis=1)
        else:
            W_dot = np.zeros(R_b, dtype=np.float64)
        return D_auto, W_dot

    dt = params.dt
    steps = params.steps
    F_init = None
    F_prev = None
    min_dF_post_cool = float("inf")
    int_Fdot = np.zeros(R_b, dtype=np.float64)
    int_Wdot = np.zeros(R_b, dtype=np.float64)
    K_min = float(np.min(K))
    max_abs_lam = float(np.max(np.abs(lam)))

    if record_audit:
        s0, _, _ = sched(0.0)
        F_init, _ = eval_conformal_F(x, y, lam, bt, K, work_edges, r_eff, s0, params.g1, params.gv, gy_eff, tau_eff, params.beta)
        F_prev = F_init.copy()

    for step in range(steps):
        t1 = step * dt
        t2 = (step + 0.5) * dt
        t_end = (step + 1) * dt
        s1, _, ek1 = sched(t1)
        s2, sd2, ek2 = sched(t2)
        gx1, gy1, gl1, gb1, dk1, _, _ = derivs(x, y, lam, bt, K, s1, ek1)
        xm = x + 0.5 * dt * params.eta_u * gx1
        ym = y + 0.5 * dt * params.eta_u * gy1
        lm = lam + 0.5 * dt * params.eta_l * gl1
        bm = bt + 0.5 * dt * params.eta_b * gb1
        Km = K + 0.5 * dt * dk1
        km_min = float(np.min(Km))
        if not (km_min > 0.0 and math.isfinite(km_min)):
            raise RuntimeError(f"Conformal midpoint bond positivity violation at step {step}: min_Km={km_min}")
        gx2, gy2, gl2, gb2, dk2, c_m, d2_m = derivs(xm, ym, lm, bm, Km, s2, ek2)
        if record_audit:
            da, wd = compute_Fdot_and_work(gx2, gy2, gl2, gb2, Km, c_m, d2_m, s2, sd2, ek2)
            int_Fdot += dt * (da + wd)
            int_Wdot += dt * wd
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
        if record_audit:
            se, _, _ = sched(t_end)
            F_now, _ = eval_conformal_F(x, y, lam, bt, K, work_edges, r_eff, se, params.g1, params.gv, gy_eff, tau_eff, params.beta)
            if (not use_cool) or (t1 >= params.T_cool):
                min_dF_post_cool = min(min_dF_post_cool, float(np.min(F_now - F_prev)))
            F_prev = F_now

    lam_fin_abs = float(np.max(np.abs(lam)))
    if not (lam_fin_abs <= 20.0 and math.isfinite(lam_fin_abs)):
        raise RuntimeError(f"Conformal terminal scale overflow: max|lam|={lam_fin_abs}")
    s_final, _, _ = sched(steps * dt)
    F_fin, c_fin = eval_conformal_F(x, y, lam, bt, K, work_edges, r_eff, s_final, params.g1, params.gv, gy_eff, tau_eff, params.beta)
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
        det_sl2 = np.exp(0.5 * lam) * np.exp(-0.5 * lam)
        sl2_det_err = float(np.max(np.abs(det_sl2 - 1.0)))
        dF_tot = F_fin - F_init
        bal_err = float(np.max(np.abs(dF_tot - int_Fdot) / (np.abs(dF_tot) + 1.0)))
        out["audit"] = {
            "F_init": float(F_init[best]),
            "F_final": float(F_fin[best]),
            "work_total": float(int_Wdot[best]),
            "min_dF_post_cool": float(min_dF_post_cool),
            "K_min": float(K_min),
            "sl2_det_err": sl2_det_err,
            "max_abs_lam": float(max_abs_lam),
            "balance_err": bal_err,
        }
    return out


# =============================================================================
# 4. JOINT ADELIC CRYSTAL SOLVER WITH UNIFIED BASIN ANNEALING (Aff+(R) x SO(8))
# =============================================================================

@dataclass(frozen=True)
class AdelicAnnealParams:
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
    gd_f_hot: float = 5.50
    gd_f_cold: float = 0.50
    beta_f: float = 10.0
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
    T_cool: float = 24.0      # 0.40 * 60.0
    T_k_start: float = 20.0   # 0.333 * 60.0 (phase-ordered: crystallize basin first, then full CLR)
    T_k_span: float = 10.0    # 0.167 * 60.0


def run_adelic_crystal(
    W: int,
    sh_edges: np.ndarray,
    ar_edges: np.ndarray,
    fi_edges: np.ndarray,
    params: AdelicAnnealParams,
    mode: str = "live_adelic_anneal",
    seed: int = 0,
) -> Dict[str, np.ndarray]:
    """Run joint Aff+(R) x SO(8) adelic crystal with unified basin annealing + shared living CLR."""
    rng = np.random.default_rng(seed)
    R_b = params.R_batch
    D = 8
    E_sh, E_ar, E_fi = len(sh_edges), len(ar_edges), len(fi_edges)

    is_rx11 = (mode == "rx11_unannealed_adelic")
    k0_eff = 0.80 if is_rx11 else params.k0
    tau_a_eff = 0.42 if is_rx11 else params.tau_a
    gy_a_eff = 1.5 if is_rx11 else params.gy_a
    sig_hot_eff = 0.32 if is_rx11 else params.sigma_hot
    sig_cold_eff = 0.32 if is_rx11 else params.sigma_cold
    gdf_hot_eff = 0.50 if is_rx11 else params.gd_f_hot
    gdf_cold_eff = params.gd_f_cold
    eta_k_eff = 0.25 if is_rx11 else params.eta_k
    tk_start_eff = 18.0 if is_rx11 else params.T_k_start
    tk_span_eff = 12.0 if is_rx11 else params.T_k_span

    x, y, lam, bt = init_conformal_state(rng, R_b, W, 6)
    Q = rng.normal(0.0, 1.0, size=(R_b, W, D))
    Q /= np.linalg.norm(Q, axis=2, keepdims=True)
    R = random_so_batch(rng, R_b, 5, D, abelian=False)

    K_sh_ar = np.full((R_b, E_sh), k0_eff, dtype=np.float64)
    K_sh_fi = np.full((R_b, E_sh), k0_eff, dtype=np.float64)
    K_ar = np.full((R_b, E_ar), k0_eff, dtype=np.float64)
    K_fi = np.full((R_b, E_fi), k0_eff, dtype=np.float64)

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

    gd_a = tau_a_eff * params.beta_a
    frozen = (mode == "frozen_k_adelic")
    decoupled = (mode == "decoupled_places")

    def sched(t_phys: float) -> Tuple[float, float, float]:
        if is_rx11:
            sig_t, gdf_t = sig_cold_eff, gdf_cold_eff
        else:
            w, _ = _cosine_cool(t_phys, params.T_cool)
            sig_t = sig_cold_eff + (sig_hot_eff - sig_cold_eff) * w
            gdf_t = gdf_cold_eff + (gdf_hot_eff - gdf_cold_eff) * w
        if is_rx11:
            ramp = 0.0 if t_phys < tk_start_eff else min(1.0, (t_phys - tk_start_eff) / max(1e-9, tk_span_eff))
            ek_t = eta_k_eff * ramp
        else:
            ramp = 0.0 if t_phys < tk_start_eff else min(1.0, (t_phys - tk_start_eff) / max(1e-9, tk_span_eff))
            ek_t = eta_k_eff * (0.002 + 0.998 * ramp)
        return sig_t, gdf_t, ek_t

    def derivs(x_, y_, lam_, bt_, Q_, R_, Ksh_a_, Ksh_f_, Kar_, Kfi_, sig_t, gdf_t, ek_t):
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
        gy_v -= gy_a_eff * y_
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
        l_f = params.beta_f * G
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
    for step in range(params.steps):
        s1, gf1, ek1 = sched(step * dt)
        s2, gf2, ek2 = sched((step + 0.5) * dt)
        dx1, dy1, dl1, db1, vQ1, O1, dsa1, dsf1, dar1, dfi1 = derivs(
            x, y, lam, bt, Q, R, K_sh_ar, K_sh_fi, K_ar, K_fi, s1, gf1, ek1
        )
        xm = x + 0.5 * dt * dx1
        ym = y + 0.5 * dt * dy1
        lm = lam + 0.5 * dt * dl1
        bm = bt + 0.5 * dt * db1
        Qm = Q + 0.5 * dt * vQ1
        Qm /= np.linalg.norm(Qm, axis=2, keepdims=True)
        Rm = cayley_batch(0.5 * dt * O1, R)
        Ksam = K_sh_ar + 0.5 * dt * dsa1
        Ksfm = K_sh_fi + 0.5 * dt * dsf1
        Karm = K_ar + 0.5 * dt * dar1
        Kfim = K_fi + 0.5 * dt * dfi1
        km_min = min(float(np.min(Ksam)), float(np.min(Ksfm)), float(np.min(Karm)), float(np.min(Kfim)))
        if not (km_min > 0.0 and math.isfinite(km_min)):
            raise RuntimeError(f"Adelic midpoint bond positivity violation at step {step}: min_Km={km_min}")
        dx2, dy2, dl2, db2, vQ2, O2, dsa2, dsf2, dar2, dfi2 = derivs(
            xm, ym, lm, bm, Qm, Rm, Ksam, Ksfm, Karm, Kfim, s2, gf2, ek2
        )
        x = x + dt * dx2
        y = y + dt * dy2
        lam = lam + dt * dl2
        bt = bt + dt * db2
        Q = Q + dt * vQ2
        Q /= np.linalg.norm(Q, axis=2, keepdims=True)
        R = cayley_batch(dt * O2, R)
        K_sh_ar = K_sh_ar + dt * dsa2
        K_sh_fi = K_sh_fi + dt * dsf2
        K_ar = K_ar + dt * dar2
        K_fi = K_fi + dt * dfi2
        k_min_now = min(float(np.min(K_sh_ar)), float(np.min(K_sh_fi)), float(np.min(K_ar)), float(np.min(K_fi)))
        if not (k_min_now > 0.0 and math.isfinite(k_min_now)):
            raise RuntimeError(f"Adelic full-step bond positivity violation at step {step}: min_K={k_min_now}")

    lam_fin_abs = float(np.max(np.abs(lam)))
    if not (lam_fin_abs <= 20.0 and math.isfinite(lam_fin_abs)):
        raise RuntimeError(f"Adelic terminal conformal scale overflow: max|lam|={lam_fin_abs}")
    K_ar_full = np.concatenate([K_sh_ar, K_ar], axis=1)
    K_fi_full = np.concatenate([K_sh_fi, K_fi], axis=1)
    F_ar, _ = eval_conformal_F(x, y, lam, bt, K_ar_full, all_ar, params.r, sig_cold_eff, params.g1_a, params.gv_a, gy_a_eff, tau_a_eff, params.beta_a)
    F_fi, _, _ = eval_compact_F(Q, R, K_fi_full, all_fi, 5, params.r, params.g1_f, params.g2_f, gdf_cold_eff, params.beta_f)
    F_tot = F_ar + F_fi
    best = int(np.argmax(F_tot))
    b_phys = np.exp(0.5 * lam[best]) * bt[best]
    return {
        "x": x[best],
        "y": y[best],
        "lam": lam[best],
        "b": b_phys,
        "Q": Q[best],
        "R": R[best],
        "K_sh": K_sh_ar[best],
        "K_sh_fi": K_sh_fi[best],
        "K_ar": K_ar[best],
        "K_fi": K_fi[best],
        "F": float(F_tot[best]),
    }
