"""Exact continuous-time living-lattice integrators and isometric dimension-lift primitives for R-X15."""
from dataclasses import dataclass
import math
from typing import Dict, Optional, Sequence, Tuple
import numpy as np
from scipy.special import i0e, i1e

_GL_X, _GL_W = np.polynomial.legendre.leggauss(16)

# Unchanged R-X13/R-X14 universal dimensionless compact equilibrium repulsion law:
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
    """N- and D-invariant degree-scaled equilibrium repulsion floor: alpha * (2 E / N) * K*(r)."""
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


def compute_op_frustration(
    Q: np.ndarray,
    R: np.ndarray,
    edges: np.ndarray,
    M_op: int,
) -> Tuple[np.ndarray, np.ndarray]:
    """Label-free, operator-permutation-symmetric frustration spread max_a(c_bar_a) - min_a(c_bar_a)."""
    src = edges[:, 0].astype(np.int64)
    dst = edges[:, 1].astype(np.int64)
    op = edges[:, 2].astype(np.int64)
    op_masks = [op == a for a in range(M_op)]
    _, _, c_e = _compact_op_transport(Q, R, src, dst, op_masks)
    c_bars = np.stack([np.mean(c_e[:, m], axis=1) for m in op_masks], axis=1)
    frust = np.max(c_bars, axis=1) - np.min(c_bars, axis=1)
    return frust, c_bars


def lift_compact_state_exact(
    Q: np.ndarray,
    R: np.ndarray,
    R_ext: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray]:
    """Exact zero-work isometric lift SO(D1) -> SO(D1 + D2): Q -> [Q, 0], R -> diag(R, R_ext)."""
    R_b, N, D1 = Q.shape
    M_op = R.shape[1]
    D2 = R_ext.shape[-1]
    Q_lift = np.zeros((R_b, N, D1 + D2), dtype=np.float64)
    Q_lift[:, :, :D1] = Q
    R_lift = np.zeros((R_b, M_op, D1 + D2, D1 + D2), dtype=np.float64)
    R_lift[:, :, :D1, :D1] = R
    R_lift[:, :, D1:, D1:] = R_ext
    return Q_lift, R_lift


def seed_orthogonal_fiber(
    Q: np.ndarray,
    Q_ext_unit: np.ndarray,
    eps_orth: float = 0.25,
) -> np.ndarray:
    """Discontinuous symmetry-breaking kick onto orthogonal fiber while preserving base orientation."""
    if not (0.0 <= eps_orth < 1.0):
        raise ValueError(f"eps_orth must lie in [0, 1), got {eps_orth}")
    c0 = math.sqrt(1.0 - eps_orth * eps_orth)
    Q_new = np.concatenate([c0 * Q, eps_orth * Q_ext_unit], axis=2)
    Q_new /= np.linalg.norm(Q_new, axis=2, keepdims=True)
    return Q_new


def seed_same_dim_tangent_kick(
    Q: np.ndarray,
    Z_rand: np.ndarray,
    eps_orth: float = 0.25,
) -> np.ndarray:
    """Matched same-dimension angular kick: exact <Q_new_i, Q_i> = sqrt(1 - eps_orth^2) inside S^{D-1}."""
    if not (0.0 <= eps_orth < 1.0):
        raise ValueError(f"eps_orth must lie in [0, 1), got {eps_orth}")
    Z_perp = Z_rand - np.sum(Z_rand * Q, axis=2, keepdims=True) * Q
    norms = np.linalg.norm(Z_perp, axis=2, keepdims=True)
    if np.any(norms <= 1e-12):
        raise RuntimeError("Degenerate tangent projection in seed_same_dim_tangent_kick")
    Z_perp = Z_perp / norms
    c0 = math.sqrt(1.0 - eps_orth * eps_orth)
    Q_new = c0 * Q + eps_orth * Z_perp
    Q_new /= np.linalg.norm(Q_new, axis=2, keepdims=True)
    return Q_new


def analyze_divisor_spectrum(Q: np.ndarray, perm: np.ndarray, N: int) -> Dict[str, float]:
    """Decompose unit-sphere crystal Fourier power by exact character order q = N / gcd(k, N)."""
    Q_can = Q[perm]
    F_hat = np.fft.rfft(Q_can, axis=0)
    power = np.sum(np.abs(F_hat) ** 2, axis=1) / float(N * N)
    if len(power) > 2:
        power[1 : len(power) - (1 if N % 2 == 0 else 0)] *= 2.0
    prim_pow = 0.0
    comp_pow = 0.0
    prime_pow = 0.0
    for k in range(1, len(power)):
        p_val = float(power[k])
        if p_val <= 0.0:
            continue
        q = N // math.gcd(k, N)
        if q == N:
            prim_pow += p_val
        # Check if q is prime (single-factor direct-sum mode) vs multi-prime divisor (cyclotomic composite mode)
        is_p = (q >= 2) and all(q % d != 0 for d in range(2, int(math.isqrt(q)) + 1))
        if is_p:
            prime_pow += p_val
        else:
            comp_pow += p_val
    return {
        "prim_power": float(prim_pow),
        "multi_prime_power": float(comp_pow),
        "single_prime_power": float(prime_pow),
    }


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
    if mode not in ("live_eq", "fixed_gd05", "frozen_k_eq", "abelian_so2_eq"):
        raise ValueError(f"Unsupported compact mode: {mode}")
    rng = np.random.default_rng(seed)
    E = len(edges)
    R_b = init_Q.shape[0] if init_Q is not None else params.R_batch
    abelian = (mode == "abelian_so2_eq")
    gd_auto = degree_scaled_gd(N, E, params.r, params.alpha_eq)
    gd_eff = 0.50 if mode == "fixed_gd05" else gd_auto

    beta_eff = params.beta
    k0_eff = params.k0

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

    def derivs(Q_: np.ndarray, R_: np.ndarray, K_: np.ndarray):
        RQ_src, RtQ_dst, c_e = _compact_op_transport(Q_, R_, src, dst, op_masks)
        gQ = np.matmul(M_dst_T, K_[:, :, None] * RQ_src) + \
             np.matmul(M_src_T, K_[:, :, None] * RtQ_dst)
        gQ -= params.g1 * np.sum(Q_, axis=1, keepdims=True)
        G = np.matmul(Q_, np.swapaxes(Q_, 1, 2))
        gQ -= (params.g2 / N) * np.matmul(G, Q_)
        if gd_eff > 0.0:
            logits = beta_eff * G
            logits -= np.max(logits, axis=2, keepdims=True)
            ex = np.exp(logits)
            P = ex / np.sum(ex, axis=2, keepdims=True)
            gQ -= gd_eff * np.matmul(P + np.swapaxes(P, 1, 2), Q_)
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
        else:
            dK = params.eta_k * (bessel_r0(K_) * c_e - 2.0 * K_ / params.r)
        return vQ, params.eta_r * Omega, dK, c_e, Omega

    def compute_Fdot(vQ, Omega_raw, K_, c_e) -> np.ndarray:
        t_q = np.sum(vQ * vQ, axis=(1, 2))
        t_r = params.eta_r * np.sum(Omega_raw * Omega_raw, axis=(1, 2, 3))
        if mode == "frozen_k_eq":
            t_k = np.zeros(R_b, dtype=np.float64)
        else:
            t_k = np.sum(params.eta_k * bessel_r0(K_) * ((clr_cost_slope(K_, params.r) - c_e) ** 2), axis=1)
        return t_q + t_r + t_k

    dt = params.dt
    steps = params.steps
    F_init = None
    F_prev = None
    min_dF_all = float("inf")
    int_Fdot = np.zeros(R_b, dtype=np.float64)
    K_min = float(np.min(K))
    if record_audit:
        F_init, _, _ = eval_compact_F(Q, R, K, edges, M_op, params.r, params.g1, params.g2, gd_eff, beta_eff)
        F_prev = F_init.copy()

    for step in range(steps):
        vQ1, O1, dK1, _, _ = derivs(Q, R, K)
        Qm = Q + 0.5 * dt * vQ1
        Qm /= np.linalg.norm(Qm, axis=2, keepdims=True)
        Rm = cayley_batch(0.5 * dt * O1, R)
        Km = K + 0.5 * dt * dK1
        km_min = float(np.min(Km))
        if not (km_min > 0.0 and math.isfinite(km_min)):
            raise RuntimeError(f"Compact midpoint bond positivity violation at step {step}: min_Km={km_min}")
        vQ2, O2, dK2, c_m, Om_raw_m = derivs(Qm, Rm, Km)
        if record_audit:
            int_Fdot += dt * compute_Fdot(vQ2, Om_raw_m, Km, c_m)
        Q = Q + dt * vQ2
        Q /= np.linalg.norm(Q, axis=2, keepdims=True)
        R = cayley_batch(dt * O2, R)
        K = K + dt * dK2
        k_min_now = min(km_min, float(np.min(K)))
        if not (k_min_now > 0.0 and math.isfinite(k_min_now)):
            raise RuntimeError(f"Compact full-step bond positivity violation at step {step}: min_K={k_min_now}")
        K_min = min(K_min, k_min_now)
        if record_audit:
            F_now, _, _ = eval_compact_F(Q, R, K, edges, M_op, params.r, params.g1, params.g2, gd_eff, beta_eff)
            min_dF_all = min(min_dF_all, float(np.min(F_now - F_prev)))
            F_prev = F_now

    F_fin, c_fin, _ = eval_compact_F(Q, R, K, edges, M_op, params.r, params.g1, params.g2, gd_eff, beta_eff)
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
        "gd_used": float(gd_eff),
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
            "work_total": 0.0,
            "min_dF_all": float(min_dF_all),
            "K_min": float(K_min),
            "ortho_err": ortho_err,
            "det_err": det_err,
            "norm_err": norm_err,
            "balance_err": bal_err,
            "gd_used": float(gd_eff),
        }
    return out
