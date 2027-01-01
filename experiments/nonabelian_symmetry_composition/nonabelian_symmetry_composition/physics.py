"""Pure-physics Living Gauge-Coupled Oscillator Lattice (dK/dt != 0).

Implements the exact Free Coherence Capital functional proven in
`NonAbelianSymmetryComposition.lean`:

    F(V, R, K) = sum_e K_e <v_{dst_e}, R_{gen_e} v_{src_e}>
                 - sum_e clrCost(r_clr, K_e)
                 - (lam_pr_eff / (2 N)) ||V V^T||_F^2
                 - (lam_sep_eff / (N beta)) sum_{x != y} exp(beta (<v_x, v_y> - 1))

with:
- Unit-sphere state oscillators V_x in S^{r-1},
- Orthogonal generator rotors R_g in O(r) (or commuting Cartan torus for the Abelian control),
- Living CliffordCLR bond couplings K_e >= 0 obeying
      dK_e / dt = eta_K * (c_e * R_0(K_e) - 2 K_e / r_clr),
  where R_0(K) = I_1(K) / I_0(K) and c_crit = 4 / r_clr.

Zero neural networks, zero backpropagation, zero external dependencies beyond NumPy.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import numpy as np


# 24-point Gauss-Legendre nodes and weights on [0, 1] for exact convex CLR upkeep integral.
_GL_NODES_M11, _GL_WEIGHTS_M11 = np.polynomial.legendre.leggauss(24)
_GL_NODES_01 = 0.5 * (_GL_NODES_M11 + 1.0)
_GL_WEIGHTS_01 = 0.5 * _GL_WEIGHTS_M11


@dataclass(frozen=True)
class LatticeConfig:
    """Physical parameters of the living gauge-coupled oscillator lattice."""

    r_clr: float = 5.2          # Effective coordination -> bifurcation threshold c_crit = 4 / r_clr = 0.7692
    eta_K: float = 0.06         # Adiabatic living CLR adaptation rate (0.0 for frozen controls)
    K_init: float = 1.5         # Uniform initial bond coupling near clean equilibrium K*(1) ~ 1.43
    lam_pr: float = 1.2         # Welch / Participation-Ratio diversity coefficient (scaled by mean_deg)
    lam_sep: float = 2.6        # Boltzmann coset-distinctness coefficient (scaled by mean_deg)
    beta_sep: float = 10.0      # Boltzmann distinctness sharpness
    steps: int = 950            # Total physical relaxation steps per thermal quench
    warmup_steps: int = 260     # Nucleation & thermal-annealing steps at K = K_init before engaging CliffordCLR
    anneal_steps: int = 110     # Smooth quadratic Langevin cooling schedule T(t) -> 0 to melt domain walls
    T_anneal: float = 0.22      # Initial Langevin annealing amplitude (decays smoothly to 0 by step anneal_steps)
    rotor_blend: float = 0.60   # Damped polar-Procrustes rotor relaxation weight
    dt_v: float = 0.14          # Degree-preconditioned tangential state oscillator step size
    gamma_v: float = 0.15       # Heavy-ball velocity damping factor
    n_restarts: int = 24        # Independent deterministic random-sphere thermal quenches (batched)
    k_floor: float = 1e-12      # Strict positivity floor for CLR couplings
    k_cap: float = 6.0          # Numerical safety ceiling (never reached for r_clr = 5.2, K* ~ 1.43)


def bessel_r0(K: np.ndarray | float) -> np.ndarray:
    """Exact modified Bessel ratio R_0(K) = I_1(K) / I_0(K) for K >= 0 (IEEE-754 float64 accurate)."""
    k_arr = np.asarray(K, dtype=np.float64)
    scalar = k_arr.ndim == 0
    k = np.maximum(np.atleast_1d(k_arr), 0.0)
    out = np.zeros_like(k)

    # Small / moderate K <= 25: exact convergent power series (55 terms -> < 1e-16 error, no overflow).
    small = k <= 25.0
    if np.any(small):
        ks = k[small]
        half = 0.5 * ks
        half2 = half * half
        term0 = np.ones_like(ks)
        term1 = half.copy()
        s0 = term0.copy()
        s1 = term1.copy()
        for m in range(1, 56):
            mf = float(m)
            term0 = term0 * half2 / (mf * mf)
            term1 = term1 * half2 / (mf * (mf + 1.0))
            s0 = s0 + term0
            s1 = s1 + term1
        out[small] = s1 / s0

    # Large K > 25: exact Hankel asymptotic expansion for scaled I_1(K) / I_0(K) (13 terms -> < 1e-15).
    large = ~small
    if np.any(large):
        kl = k[large]
        inv8k = 1.0 / (8.0 * kl)
        a0 = np.ones_like(kl)
        a1 = np.ones_like(kl)
        t0 = np.ones_like(kl)
        t1 = np.ones_like(kl)
        for m in range(1, 13):
            odd = float(2 * m - 1)
            t0 = t0 * (odd * odd) * inv8k / float(m)
            t1 = t1 * (odd * odd - 4.0) * inv8k / float(m)
            a0 = a0 + t0
            a1 = a1 + t1
        out[large] = a1 / a0

    return float(out[0]) if scalar else out.reshape(k_arr.shape)


def clr_cost_slope(K: np.ndarray | float, r_clr: float) -> np.ndarray:
    """Exact marginal upkeep cost U'_r(K) = 2 K / (r_clr * R_0(K)), with smooth limit 4 / r_clr at K=0."""
    k_arr = np.asarray(K, dtype=np.float64)
    scalar = k_arr.ndim == 0
    k = np.maximum(np.atleast_1d(k_arr), 0.0)
    out = np.empty_like(k)
    tiny = k < 1e-6
    if np.any(tiny):
        kt = k[tiny]
        # R_0(u) = u/2 - u^3/16 + u^5/96 - ... => 2u / R_0(u) = 4 * (1 + u^2/8 - u^4/192 + ...)
        out[tiny] = (4.0 / r_clr) * (1.0 + (kt * kt) / 8.0)
    pos = ~tiny
    if np.any(pos):
        kp = k[pos]
        out[pos] = (2.0 * kp) / (r_clr * bessel_r0(kp))
    return float(out[0]) if scalar else out.reshape(k_arr.shape)


def clr_cost_exact(K: np.ndarray | float, r_clr: float) -> np.ndarray:
    """Exact convex CLR bond upkeep U_r(K) = integral_0^K (2 u / (r_clr * R_0(u))) du via 24-pt Gauss-Legendre.

    Note: `Foundation.Rung0.JointCoherenceAscent.clrCost` integrates from lower limit 1 rather than 0,
    which differs by the constant per-edge offset `integral_0^1 (2u / (r_clr R_0(u))) du`
    (~0.8005147831014179 at r_clr = 5.2). All derivatives, CliffordCLR drift, and within-world
    Free Coherence Capital comparisons are strictly identical.
    """
    k_arr = np.asarray(K, dtype=np.float64)
    scalar = k_arr.ndim == 0
    k = np.maximum(np.atleast_1d(k_arr).ravel(), 0.0)
    # Quadrature points shape (n, 24)
    u = k[:, None] * _GL_NODES_01[None, :]
    slopes = clr_cost_slope(u, r_clr)
    vals = k * (slopes @ _GL_WEIGHTS_01)
    return float(vals[0]) if scalar else vals.reshape(k_arr.shape)


def clr_drift(K: np.ndarray | float, c: np.ndarray | float, eta: float, r_clr: float) -> np.ndarray:
    """Exact CliffordCLR drift: dK/dt = eta * (c * R_0(K) - 2 K / r_clr)."""
    k_arr = np.asarray(K, dtype=np.float64)
    c_arr = np.asarray(c, dtype=np.float64)
    res = eta * (c_arr * bessel_r0(k_arr) - (2.0 * k_arr) / r_clr)
    if np.ndim(K) == 0 and np.ndim(c) == 0:
        return float(res)
    return res


def clr_equilibrium(c: float, r_clr: float) -> float:
    """Unique positive CLR resting equilibrium K*(c) for c > 4 / r_clr, else 0.0."""
    if c <= 4.0 / r_clr:
        return 0.0
    lo, hi = 0.0, max(1.0, 0.5 * r_clr * c + 2.0)
    while clr_drift(hi, c, 1.0, r_clr) > 0.0:
        hi *= 2.0
    for _ in range(90):
        mid = 0.5 * (lo + hi)
        if clr_drift(mid, c, 1.0, r_clr) > 0.0:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


def edge_alignments(
    V: np.ndarray,
    R: np.ndarray,
    src: np.ndarray,
    gen: np.ndarray,
    dst: np.ndarray,
) -> np.ndarray:
    """Gauge-transported edge alignments c_e = <v_{dst_e}, R_{gen_e} v_{src_e}>."""
    if len(src) == 0:
        return np.zeros(0, dtype=np.float64)
    transported = np.einsum("eij,ej->ei", R[gen], V[src])
    return np.einsum("ei,ei->e", V[dst], transported)


def gen_corr_matrices(
    V: np.ndarray,
    K: np.ndarray,
    src: np.ndarray,
    gen: np.ndarray,
    dst: np.ndarray,
    M: int,
) -> np.ndarray:
    """Generator correlation matrices M_g = sum_{e: gen_e = g} K_e v_{dst_e} v_{src_e}^T."""
    r = V.shape[1]
    corr = np.zeros((M, r, r), dtype=np.float64)
    for g in range(M):
        mask = gen == g
        if np.any(mask):
            w_dst = V[dst[mask]] * K[mask, None]
            corr[g] = w_dst.T @ V[src[mask]]
    return corr


def free_gauge_capital(
    V: np.ndarray,
    R: np.ndarray,
    K: np.ndarray,
    src: np.ndarray,
    gen: np.ndarray,
    dst: np.ndarray,
    r_clr: float,
    lam_pr_eff: float,
    lam_sep_eff: float,
    beta_sep: float,
) -> float:
    """Exact Free Coherence Capital F(V, R, K) matching `freeGaugeCapital` in Lean 4."""
    N = V.shape[0]
    c = edge_alignments(V, R, src, gen, dst)
    align_term = float(np.dot(K, c))
    upkeep_term = float(np.sum(clr_cost_exact(K, r_clr)))

    gram = V @ V.T
    welch_term = (lam_pr_eff / (2.0 * N)) * float(np.sum(gram * gram))

    exp_mat = np.exp(beta_sep * (gram - 1.0))
    np.fill_diagonal(exp_mat, 0.0)
    sep_term = (lam_sep_eff / (N * beta_sep)) * float(np.sum(exp_mat))

    return align_term - upkeep_term - welch_term - sep_term


def grad_V(
    V: np.ndarray,
    R: np.ndarray,
    K: np.ndarray,
    src: np.ndarray,
    gen: np.ndarray,
    dst: np.ndarray,
    lam_pr_eff: float,
    lam_sep_eff: float,
    beta_sep: float,
) -> np.ndarray:
    """Exact Euclidean gradient dF/dV matching `gradV` in Lean 4."""
    N, r = V.shape
    gV = np.zeros((N, r), dtype=np.float64)
    if len(src) > 0:
        w_to_dst = K[:, None] * np.einsum("eij,ej->ei", R[gen], V[src])
        w_to_src = K[:, None] * np.einsum("eji,ej->ei", R[gen], V[dst])
        np.add.at(gV, dst, w_to_dst)
        np.add.at(gV, src, w_to_src)

    gram = V @ V.T
    gV -= (2.0 * lam_pr_eff / N) * (gram @ V)

    exp_mat = np.exp(beta_sep * (gram - 1.0))
    np.fill_diagonal(exp_mat, 0.0)
    gV -= (2.0 * lam_sep_eff / N) * (exp_mat @ V)
    return gV


def grad_R(
    V: np.ndarray,
    K: np.ndarray,
    src: np.ndarray,
    gen: np.ndarray,
    dst: np.ndarray,
    M: int,
) -> np.ndarray:
    """Exact Euclidean gradient dF/dR_g = genCorr_g matching `gradR` in Lean 4."""
    return gen_corr_matrices(V, K, src, gen, dst, M)


def rotor_omega(
    V: np.ndarray,
    R: np.ndarray,
    K: np.ndarray,
    src: np.ndarray,
    gen: np.ndarray,
    dst: np.ndarray,
    M: int,
) -> np.ndarray:
    """Left-invariant skew-symmetric Lie-algebra ascent velocity Omega_g = 0.5 (M_g R_g^T - R_g M_g^T)."""
    Mg = grad_R(V, K, src, gen, dst, M)
    MRt = np.einsum("gij,gkj->gik", Mg, R)
    return 0.5 * (MRt - np.swapaxes(MRt, 1, 2))


def exact_ascent_rate(
    V: np.ndarray,
    R: np.ndarray,
    K: np.ndarray,
    src: np.ndarray,
    gen: np.ndarray,
    dst: np.ndarray,
    M: int,
    eta_K: float,
    r_clr: float,
    lam_pr_eff: float,
    lam_sep_eff: float,
    beta_sep: float,
) -> Tuple[float, float, float, float]:
    """Exact Theorem 5 instantaneous Free Coherence Capital ascent rate dF/dt >= 0.

    Returns (total_rate, v_rate, r_rate, k_rate).
    """
    gV = grad_V(V, R, K, src, gen, dst, lam_pr_eff, lam_sep_eff, beta_sep)
    proj = np.einsum("xi,xi->x", gV, V)[:, None] * V
    dV = gV - proj
    v_rate = float(np.sum(dV * dV))

    Om = rotor_omega(V, R, K, src, gen, dst, M)
    r_rate = float(np.sum(Om * Om))

    c = edge_alignments(V, R, src, gen, dst)
    mob = eta_K * bessel_r0(K)
    slope = clr_cost_slope(K, r_clr)
    k_rate = float(np.sum(mob * (c - slope) ** 2))

    return (v_rate + r_rate + k_rate, v_rate, r_rate, k_rate)


def _cayley_orth_step(Om: np.ndarray, R: np.ndarray, dt: float) -> np.ndarray:
    """Exact orthogonality-preserving Cayley retraction (I - dt/2 Om)^{-1} (I + dt/2 Om) R."""
    r = R.shape[-1]
    eye = np.eye(r, dtype=np.float64)
    out = np.empty_like(R)
    for g in range(R.shape[0]):
        half = 0.5 * dt * Om[g]
        lhs = eye - half
        rhs = (eye + half) @ R[g]
        out[g] = np.linalg.solve(lhs, rhs)
    return out


def step_continuous_ascent(
    V: np.ndarray,
    R: np.ndarray,
    K: np.ndarray,
    src: np.ndarray,
    gen: np.ndarray,
    dst: np.ndarray,
    M: int,
    eta_K: float,
    r_clr: float,
    lam_pr_eff: float,
    lam_sep_eff: float,
    beta_sep: float,
    dt: float,
    k_floor: float = 1e-12,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """One small-step Riemannian + Lie-algebra + CliffordCLR continuous-time ascent step."""
    gV = grad_V(V, R, K, src, gen, dst, lam_pr_eff, lam_sep_eff, beta_sep)
    dV = gV - np.einsum("xi,xi->x", gV, V)[:, None] * V
    V_next = V + dt * dV
    V_next /= np.maximum(np.linalg.norm(V_next, axis=1, keepdims=True), 1e-15)

    Om = rotor_omega(V, R, K, src, gen, dst, M)
    R_next = _cayley_orth_step(Om, R, dt)

    c = edge_alignments(V, R, src, gen, dst)
    K_next = np.maximum(K + dt * clr_drift(K, c, eta_K, r_clr), k_floor)
    return V_next, R_next, K_next


def _polar_orthogonal_procrustes(M_mat: np.ndarray) -> np.ndarray:
    """Exact orthogonal polar factor P in O(r) maximizing Tr(P^T M_mat) (Theorem 4)."""
    U, _, Vt = np.linalg.svd(M_mat, full_matrices=False)
    return U @ Vt


def _abelian_cartan_procrustes(M_mat: np.ndarray) -> np.ndarray:
    """Exact maximal-Abelian Cartan torus rotor R in SO(2)^{floor(r/2)} x O(1)^{r mod 2}
    maximizing Tr(R^T M_mat) while preserving strict commutativity [R_g, R_h] = 0 (Theorem 1).
    """
    r = M_mat.shape[0]
    R = np.zeros((r, r), dtype=np.float64)
    pairs = r // 2
    for b in range(pairs):
        i0, i1 = 2 * b, 2 * b + 1
        # Maximize cos(theta) (M00 + M11) + sin(theta) (M10 - M01)
        # Note R_block = [[cos, -sin], [sin, cos]], so Tr(R^T M) = cos(M00 + M11) + sin(M10 - M01).
        a = M_mat[i0, i0] + M_mat[i1, i1]
        s = M_mat[i1, i0] - M_mat[i0, i1]
        norm = float(np.hypot(a, s))
        if norm > 1e-15:
            ct, st = a / norm, s / norm
        else:
            ct, st = 1.0, 0.0
        R[i0, i0] = ct
        R[i0, i1] = -st
        R[i1, i0] = st
        R[i1, i1] = ct
    if r % 2 == 1:
        R[r - 1, r - 1] = 1.0 if M_mat[r - 1, r - 1] >= 0.0 else -1.0
    return R


def _update_rotors(
    V: np.ndarray,
    K: np.ndarray,
    src: np.ndarray,
    gen: np.ndarray,
    dst: np.ndarray,
    M: int,
    abelian: bool,
    prev_R: Optional[np.ndarray] = None,
    blend: float = 1.0,
) -> np.ndarray:
    """Exact (or damped-polar) generator rotor update on O(r) or Cartan torus."""
    corr = gen_corr_matrices(V, K, src, gen, dst, M)
    r = V.shape[1]
    R = np.empty((M, r, r), dtype=np.float64)
    for g in range(M):
        if np.max(np.abs(corr[g])) < 1e-15:
            R[g] = prev_R[g].copy() if prev_R is not None else np.eye(r, dtype=np.float64)
            continue
        Rt = _abelian_cartan_procrustes(corr[g]) if abelian else _polar_orthogonal_procrustes(corr[g])
        if prev_R is not None and blend < 1.0:
            blended = (1.0 - blend) * prev_R[g] + blend * Rt
            R[g] = _abelian_cartan_procrustes(blended) if abelian else _polar_orthogonal_procrustes(blended)
        else:
            R[g] = Rt
    return R


def _polar_orthogonal_batch(M_batch: np.ndarray) -> np.ndarray:
    """Vectorized exact orthogonal polar factor on batch (B, r, r) -> (B, r, r)."""
    U, _, Vt = np.linalg.svd(M_batch, full_matrices=False)
    return U @ Vt


def _abelian_cartan_batch(M_batch: np.ndarray) -> np.ndarray:
    """Vectorized exact maximal-Abelian Cartan torus rotor on batch (B, r, r) -> (B, r, r)."""
    B, r, _ = M_batch.shape
    R = np.zeros((B, r, r), dtype=np.float64)
    pairs = r // 2
    for b in range(pairs):
        i0, i1 = 2 * b, 2 * b + 1
        a = M_batch[:, i0, i0] + M_batch[:, i1, i1]
        s = M_batch[:, i1, i0] - M_batch[:, i0, i1]
        norm = np.hypot(a, s)
        good = norm > 1e-15
        ct = np.where(good, a / np.where(good, norm, 1.0), 1.0)
        st = np.where(good, s / np.where(good, norm, 1.0), 0.0)
        R[:, i0, i0] = ct
        R[:, i0, i1] = -st
        R[:, i1, i0] = st
        R[:, i1, i1] = ct
    if r % 2 == 1:
        R[:, r - 1, r - 1] = np.where(M_batch[:, r - 1, r - 1] >= 0.0, 1.0, -1.0)
    return R


def solve_gauge_lattice(
    N: int,
    M: int,
    r: int,
    src: np.ndarray,
    gen: np.ndarray,
    dst: np.ndarray,
    seed: int,
    cfg: LatticeConfig = LatticeConfig(),
    *,
    abelian: bool = False,
    living_K: bool = True,
    k_override: Optional[float] = None,
    init_state_perm: Optional[np.ndarray] = None,
    init_gen_perm: Optional[np.ndarray] = None,
) -> Dict[str, np.ndarray | float]:
    """Solve blind symmetry discovery via vectorized multi-quench Free Coherence Capital selection.

    Runs `cfg.n_restarts` completely independent deterministic thermal quenches in a
    single vectorized NumPy batch (zero cross-quench communication) and selects the final
    state strictly by exact observed Free Coherence Capital F_obs(V, R, K) (including
    exact convex CLR upkeep). Zero access to held-out transitions, corruption flags, or labels.

    `init_state_perm` and `init_gen_perm` (default None) are strictly for Gate-1 matched-randomness
    relabeling equivariance tests so the relabeled graph starts from identical physical geometry and
    receives the exact relabeled Langevin noise stream.
    """
    B = int(cfg.n_restarts)
    E = len(src)
    deg_x = np.maximum(
        (np.bincount(src, minlength=N) + np.bincount(dst, minlength=N)).astype(np.float64),
        1.0,
    )
    mean_deg = float(np.mean(deg_x))
    lam_pr_eff = cfg.lam_pr * mean_deg
    lam_sep_eff = cfg.lam_sep * mean_deg

    # Independent deterministic RNG per quench so each trajectory is isolated and reproducible
    rngs = [np.random.default_rng(int(seed) * 1009 + q * 7919 + 17) for q in range(B)]
    V = np.empty((B, N, r), dtype=np.float64)
    R = np.empty((B, M, r, r), dtype=np.float64)
    for q, rng in enumerate(rngs):
        vq = rng.standard_normal((N, r))
        vq -= vq.mean(axis=0, keepdims=True)
        vq /= np.maximum(np.linalg.norm(vq, axis=1, keepdims=True), 1e-15)
        if init_state_perm is not None:
            V[q, init_state_perm] = vq
        else:
            V[q] = vq
        for g in range(M):
            raw = rng.standard_normal((r, r))
            rg = _abelian_cartan_procrustes(raw) if abelian else _polar_orthogonal_procrustes(raw)
            if init_gen_perm is not None:
                R[q, int(init_gen_perm[g])] = rg
            else:
                R[q, g] = rg

    k0 = cfg.K_init if k_override is None else float(k_override)
    K = np.full((B, E), k0, dtype=np.float64)
    vel = np.zeros_like(V)
    # Fix node inertia preconditioner to cfg.K_init across all modes (so Frozen-MatchedMeanK shares
    # the exact same step-size preconditioner as Living-NonAbelian and Frozen-NonAbelian).
    inv_inertia = 1.0 / (deg_x[None, :, None] * cfg.K_init + 1.0)
    eta_eff = cfg.eta_K if living_K else 0.0

    # Precompute incidence matrices for fast exact vectorized node-gradient accumulation (N x E)
    M_dst_T = np.zeros((N, E), dtype=np.float64)
    M_src_T = np.zeros((N, E), dtype=np.float64)
    if E > 0:
        M_dst_T[dst, np.arange(E)] = 1.0
        M_src_T[src, np.arange(E)] = 1.0
    gen_masks = [gen == g for g in range(M)]
    gen_src = [src[m] for m in gen_masks]
    gen_dst = [dst[m] for m in gen_masks]
    eye_mask = (~np.eye(N, dtype=bool))[None, :, :]
    proj_fn = _abelian_cartan_batch if abelian else _polar_orthogonal_batch
    blend = cfg.rotor_blend

    for step in range(cfg.steps):
        # 1. Damped polar-Procrustes (or Cartan torus) rotor ascent per generator
        for g in range(M):
            mask = gen_masks[g]
            if not np.any(mask):
                continue
            vd = V[:, gen_dst[g], :] * K[:, mask, None]  # (B, E_g, r)
            vs = V[:, gen_src[g], :]                     # (B, E_g, r)
            Mg = np.matmul(np.swapaxes(vd, 1, 2), vs)    # (B, r, r)
            Rt = proj_fn(Mg)
            if blend < 1.0:
                R[:, g] = proj_fn((1.0 - blend) * R[:, g] + blend * Rt)
            else:
                R[:, g] = Rt

        # 2. Exact Euclidean gradient grad_V across batch (B, N, r)
        RVx = np.empty((B, E, r), dtype=np.float64)
        RTvy = np.empty((B, E, r), dtype=np.float64)
        for g in range(M):
            mask = gen_masks[g]
            if not np.any(mask):
                continue
            Rg = R[:, g]  # (B, r, r)
            RVx[:, mask, :] = np.matmul(V[:, gen_src[g], :], np.swapaxes(Rg, 1, 2))
            RTvy[:, mask, :] = np.matmul(V[:, gen_dst[g], :], Rg)

        gV = np.matmul(M_dst_T[None, :, :], K[:, :, None] * RVx) + np.matmul(
            M_src_T[None, :, :], K[:, :, None] * RTvy
        )
        gram = np.matmul(V, np.swapaxes(V, 1, 2))  # (B, N, N)
        gV -= (2.0 * lam_pr_eff / float(N)) * np.matmul(gram, V)
        exp_mat = np.exp(cfg.beta_sep * (gram - 1.0)) * eye_mask
        gV -= (2.0 * lam_sep_eff / float(N)) * np.matmul(exp_mat, V)

        # 3. Degree-preconditioned tangential heavy-ball update with smooth Langevin annealing
        f = gV * inv_inertia
        f_tan = f - np.sum(f * V, axis=2, keepdims=True) * V
        vel = (1.0 - cfg.gamma_v) * vel + cfg.dt_v * f_tan
        if cfg.T_anneal > 0.0 and step < cfg.anneal_steps:
            frac = 1.0 - float(step) / float(cfg.anneal_steps)
            amp = cfg.T_anneal * frac * frac
            xi_raw = np.stack([rng.standard_normal((N, r)) for rng in rngs], axis=0)
            if init_state_perm is not None:
                xi = np.empty_like(xi_raw)
                xi[:, init_state_perm, :] = xi_raw
            else:
                xi = xi_raw
            xi -= np.sum(xi * V, axis=2, keepdims=True) * V
            vel = vel + amp * xi
        vel -= np.sum(vel * V, axis=2, keepdims=True) * V

        V = V + cfg.dt_v * vel
        V /= np.maximum(np.linalg.norm(V, axis=2, keepdims=True), 1e-15)

        # 4. Exact living CliffordCLR bond evolution after nucleation warmup
        if living_K and step >= cfg.warmup_steps:
            c_step = np.empty((B, E), dtype=np.float64)
            for g in range(M):
                mask = gen_masks[g]
                if not np.any(mask):
                    continue
                rv = np.matmul(V[:, gen_src[g], :], np.swapaxes(R[:, g], 1, 2))
                c_step[:, mask] = np.sum(V[:, gen_dst[g], :] * rv, axis=2)
            dK = clr_drift(K, c_step, eta_eff, cfg.r_clr)
            K = np.clip(K + dK, cfg.k_floor, cfg.k_cap)

    # 5. Select strictly by exact observed Free Coherence Capital F_obs(V, R, K)
    best: Optional[Dict[str, np.ndarray | float]] = None
    best_F = -np.inf
    for q in range(B):
        F_q = free_gauge_capital(
            V[q], R[q], K[q], src, gen, dst, cfg.r_clr, lam_pr_eff, lam_sep_eff, cfg.beta_sep
        )
        if F_q > best_F:
            best_F = F_q
            best = {
                "V": V[q].copy(),
                "R": R[q].copy(),
                "K": K[q].copy(),
                "c": edge_alignments(V[q], R[q], src, gen, dst),
                "F_obs": float(F_q),
                "lam_pr_eff": float(lam_pr_eff),
                "lam_sep_eff": float(lam_sep_eff),
            }
    if best is None:
        raise RuntimeError("No quench finished with finite Free Coherence Capital")
    return best


def solve_static_spectral_procrustes(
    N: int,
    M: int,
    r: int,
    src: np.ndarray,
    gen: np.ndarray,
    dst: np.ndarray,
    cfg: LatticeConfig = LatticeConfig(),
) -> Dict[str, np.ndarray | float]:
    """Frozen static baseline: top-r symmetric normalized adjacency eigenvectors + one-shot polar Procrustes."""
    E = len(src)
    A = np.zeros((N, N), dtype=np.float64)
    for e in range(E):
        A[src[e], dst[e]] += 1.0
        A[dst[e], src[e]] += 1.0
    deg = np.sum(A, axis=1)
    inv_sqrt = np.where(deg > 0.0, 1.0 / np.sqrt(np.maximum(deg, 1e-15)), 0.0)
    A_norm = (inv_sqrt[:, None] * A) * inv_sqrt[None, :]
    evals, evecs = np.linalg.eigh(A_norm)
    # Exclude the trivial constant top eigenvector if N > r; take next r nontrivial eigenvectors.
    idx = np.argsort(evals)[::-1]
    if N > r:
        chosen = idx[1 : r + 1]
    else:
        chosen = idx[:r]
    V = np.zeros((N, r), dtype=np.float64)
    V[:, : len(chosen)] = evecs[:, chosen]
    norms = np.linalg.norm(V, axis=1, keepdims=True)
    # Deterministic fallback for any zero-norm row
    zero_rows = (norms[:, 0] < 1e-12)
    if np.any(zero_rows):
        V[zero_rows, 0] = 1.0
        norms = np.linalg.norm(V, axis=1, keepdims=True)
    V = V / norms

    K = np.full(E, cfg.K_init, dtype=np.float64)
    R = _update_rotors(V, K, src, gen, dst, M, abelian=False)
    deg_x = np.maximum((np.bincount(src, minlength=N) + np.bincount(dst, minlength=N)).astype(np.float64), 1.0)
    mean_deg = float(np.mean(deg_x))
    lam_pr_eff = cfg.lam_pr * mean_deg
    lam_sep_eff = cfg.lam_sep * mean_deg
    F_obs = free_gauge_capital(
        V, R, K, src, gen, dst, cfg.r_clr, lam_pr_eff, lam_sep_eff, cfg.beta_sep
    )
    return {
        "V": V,
        "R": R,
        "K": K,
        "c": edge_alignments(V, R, src, gen, dst),
        "F_obs": float(F_obs),
        "lam_pr_eff": float(lam_pr_eff),
        "lam_sep_eff": float(lam_sep_eff),
    }


def solve_direct_lookup(
    N: int,
    M: int,
    src: np.ndarray,
    gen: np.ndarray,
    dst: np.ndarray,
) -> np.ndarray:
    """Non-geometric tabular baseline: majority-vote observed transition table (-1 on unseen pairs)."""
    table = np.full((N, M), -1, dtype=np.int64)
    counts: Dict[Tuple[int, int], Dict[int, int]] = {}
    for x, g, y in zip(src.tolist(), gen.tolist(), dst.tolist()):
        bucket = counts.setdefault((x, g), {})
        bucket[y] = bucket.get(y, 0) + 1
    for (x, g), bucket in counts.items():
        # Deterministic tie-break by smallest destination ID
        best_y = sorted(bucket.items(), key=lambda kv: (-kv[1], kv[0]))[0][0]
        table[x, g] = best_y
    return table


def predict_words(
    V: np.ndarray,
    R: np.ndarray,
    queries: List[Tuple[int, Tuple[int, ...], int]],
) -> np.ndarray:
    """Zero-shot parallel-transport word prediction: R_{g_k} ... R_{g_1} v_x -> nearest state on S^{r-1}.

    Word convention matches right-to-left group action: word (g_k, ..., g_1) applies g_1 first,
    then g_2, ..., then g_k, matching `w.foldr (fun g acc => ρ g *ᵥ acc) (v x)` in Theorem 2.
    """
    if not queries:
        return np.zeros(0, dtype=np.int64)
    preds = np.empty(len(queries), dtype=np.int64)
    # Cache composed rotors per unique word tuple for speed
    word_cache: Dict[Tuple[int, ...], np.ndarray] = {}
    r = V.shape[1]
    eye = np.eye(r, dtype=np.float64)
    for idx, (x, word, _y_true) in enumerate(queries):
        mat = word_cache.get(word)
        if mat is None:
            mat = eye
            for g in reversed(word):
                mat = R[g] @ mat
            word_cache[word] = mat
        v_pred = mat @ V[x]
        scores = V @ v_pred
        preds[idx] = int(np.argmax(scores))
    return preds


def predict_words_lookup(
    table: np.ndarray,
    queries: List[Tuple[int, Tuple[int, ...], int]],
) -> np.ndarray:
    """Tabular baseline prediction: chains observed transitions, returns -1 on any unseen hop."""
    preds = np.full(len(queries), -1, dtype=np.int64)
    for idx, (x, word, _y_true) in enumerate(queries):
        cur = int(x)
        ok = True
        for g in reversed(word):
            nxt = int(table[cur, g])
            if nxt < 0:
                ok = False
                break
            cur = nxt
        if ok:
            preds[idx] = cur
    return preds


def predict_words_lookup_commuting(
    table: np.ndarray,
    queries: List[Tuple[int, Tuple[int, ...], int]],
) -> np.ndarray:
    """Order-swapping tabular baseline for commuting 2-hop queries: tries (g1, g2) then (g2, g1)."""
    preds = np.full(len(queries), -1, dtype=np.int64)
    for idx, (x, word, _y_true) in enumerate(queries):
        for candidate in (word, tuple(reversed(word))):
            cur = int(x)
            ok = True
            for g in reversed(candidate):
                nxt = int(table[cur, g])
                if nxt < 0:
                    ok = False
                    break
                cur = nxt
            if ok:
                preds[idx] = cur
                break
    return preds


def mean_commutator_norm(R: np.ndarray, noncomm_gen_pairs: List[Tuple[int, int]]) -> float:
    """Mean Frobenius commutator norm ||R_{g1} R_{g2} - R_{g2} R_{g1}||_F over non-commuting pairs."""
    if not noncomm_gen_pairs:
        return 0.0
    norms = [
        float(np.linalg.norm(R[g1] @ R[g2] - R[g2] @ R[g1], ord="fro"))
        for (g1, g2) in noncomm_gen_pairs
    ]
    return float(np.mean(norms))


def cross_factor_geometry_diagnostics(
    R: np.ndarray,
    cross_gen_pairs: List[Tuple[int, int]],
) -> Tuple[float, float]:
    """Return (max_commutator_norm, max_block_defect_norm) over commuting cross-factor pairs.

    - `max_commutator_norm = max ||R_1 R_2 - R_2 R_1||_F` vanishes for ANY commuting-factor rep.
    - `max_block_defect_norm = max ||(R_1 - I)(R_2 - I)||_F` vanishes specifically for orthogonal
      direct-sum reps (Theorem 8a), distinguishing strict direct-sum vs twisted faithful reps.
    """
    if not cross_gen_pairs:
        return 0.0, 0.0
    eye = np.eye(R.shape[-1], dtype=np.float64)
    comm_max = max(
        float(np.linalg.norm(R[g1] @ R[g2] - R[g2] @ R[g1], ord="fro"))
        for (g1, g2) in cross_gen_pairs
    )
    defect_max = max(
        float(np.linalg.norm((R[g1] - eye) @ (R[g2] - eye), ord="fro"))
        for (g1, g2) in cross_gen_pairs
    )
    return comm_max, defect_max
