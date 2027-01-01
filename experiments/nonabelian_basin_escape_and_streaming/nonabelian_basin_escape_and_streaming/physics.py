"""Pure-physics Living Non-Abelian Lattice with Kaluza-Klein Topological Unknotting
and Autonomous Coherence-Thermostat Online Streaming (`dK/dt != 0`).

Implements the exact mathematical laws formally verified in `NonAbelianChiralUnknotting.lean`:
1. Exact Free Coherence Capital functional `F(V, R, K)` on `S^{r-1}` states, `O(r)` rotors,
   and living `CliffordCLR` couplings `dK_e / dt = eta_K (c_e R_0(K_e) - 2 K_e / r_clr)`.
2. Kaluza-Klein Extra-Dimensional Lifting (`O(r) -> SO(r + k) -> O(r)`): runs Phase 1 strictly
   inside special-orthogonal `SO(r + k)` (`det = +1` via exact Kabsch polar projection) with frozen
   couplings, applies exact `O(r + k)` gauge-covariant, state-permutation-invariant spectral
   compactification (`eigh(V^T V)`) back to target dimension `r`, and completes Phase 2 living
   `CliffordCLR` crystallization (`dK/dt != 0`) in `O(r)`. Evaluated against exact schedule-matched
   native (`native_r_matched_sched`) and uncompactified (`stay_lifted`) controls as well as the
   historical NA-1 baseline (`native_r_na1`).
3. Autonomous Coherence-Thermostat Online Streaming: replaces external warmup/anneal clocks and
   regime-shift detectors with a single continuous gauge-invariant thermostat ODE:
       phi = clip(1 - c_bar / c_melt, 0, 1)
       d(theta)/dt = (phi - theta) / tau(phi, theta)
   which responds strictly to instantaneous alignment loss (`c_bar < c_melt`), exhibiting weak
   transient activation under minority incoherent poisoning (`~25-26%`) and strong crisis heating
   under `75%` edge turnover, achieving non-collapsed high-capital crystallization (`F_obs`) and
   self-cooling (`theta -> 0`) on a coherent `75%` majority (contrasted against a matched-turnover
   `75%` incoherent corruption control).

Zero neural networks, zero backpropagation, zero external dependencies beyond NumPy.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np


# 24-point Gauss-Legendre nodes and weights on [0, 1] for exact convex CLR upkeep integral.
_GL_NODES_M11, _GL_WEIGHTS_M11 = np.polynomial.legendre.leggauss(24)
_GL_NODES_01 = 0.5 * (_GL_NODES_M11 + 1.0)
_GL_WEIGHTS_01 = 0.5 * _GL_WEIGHTS_M11


@dataclass(frozen=True)
class NA2Config:
    """Physical parameters for Experiment NA-2 (Kaluza-Klein unknotting + autonomous streaming)."""

    # Shared CliffordMotherPrimitive + CliffordCLR substrate parameters (identical to NA-1)
    r_clr: float = 5.2
    eta_K: float = 0.06
    K_init: float = 1.5
    lam_pr: float = 1.2
    lam_sep: float = 2.6
    beta_sep: float = 10.0
    rotor_blend: float = 0.60
    dt_v: float = 0.14
    gamma_v: float = 0.15
    n_restarts: int = 24
    k_floor: float = 1e-12
    k_cap: float = 6.0

    # Batch / Kaluza-Klein unknotting schedule (matched total budget = 950 steps)
    steps: int = 950
    warmup_steps: int = 260
    anneal_steps: int = 110
    T_anneal: float = 0.22
    kk_extra_dim: int = 4
    kk_lift_steps: int = 340
    kk_post_anneal_steps: int = 50
    kk_post_T_anneal: float = 0.08
    kk_post_clr_delay: int = 80

    # Autonomous Coherence-Thermostat Streaming ODE parameters (ZERO external timers / shift detectors)
    c_melt: float = 0.70
    T_thermo_max: float = 0.35
    alpha_R: float = 0.35
    eta_nuc: float = 0.35
    tau_heat: float = 2.5
    tau_cool: float = 95.0
    theta_clr_cutoff: float = 0.15
    theta_nuc_onset: float = 0.10
    theta_nuc_span: float = 0.40
    theta_r_onset: float = 0.08
    stream_tick_steps: int = 850


# ---------------------------------------------------------------------------
# Exact Bessel Ratio & CliffordCLR Primitives
# ---------------------------------------------------------------------------

def bessel_r0(K: np.ndarray | float) -> np.ndarray:
    """Exact modified Bessel ratio R_0(K) = I_1(K) / I_0(K) for K >= 0 (float64 accurate)."""
    k_arr = np.asarray(K, dtype=np.float64)
    scalar = k_arr.ndim == 0
    k = np.maximum(np.atleast_1d(k_arr), 0.0)
    out = np.zeros_like(k)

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
    """Exact marginal upkeep cost U'_r(K) = 2 K / (r_clr * R_0(K)), limit 4 / r_clr at K = 0."""
    k_arr = np.asarray(K, dtype=np.float64)
    scalar = k_arr.ndim == 0
    k = np.maximum(np.atleast_1d(k_arr), 0.0)
    out = np.empty_like(k)
    tiny = k < 1e-6
    if np.any(tiny):
        kt = k[tiny]
        out[tiny] = (4.0 / r_clr) * (1.0 + (kt * kt) / 8.0)
    pos = ~tiny
    if np.any(pos):
        kp = k[pos]
        out[pos] = (2.0 * kp) / (r_clr * bessel_r0(kp))
    return float(out[0]) if scalar else out.reshape(k_arr.shape)


def clr_cost_exact(K: np.ndarray | float, r_clr: float) -> np.ndarray:
    """Exact convex CLR bond upkeep integral_0^K (2 u / (r_clr R_0(u))) du via 24-pt Gauss-Legendre.

    Differs from `Foundation.Rung0.JointCoherenceAscent.clrCost` (lower limit 1) solely by the
    constant per-edge offset ~0.8005147831014179 at r_clr = 5.2; all derivatives, CliffordCLR
    drift, equilibria, and within-world Free Coherence Capital comparisons are strictly identical.
    """
    k_arr = np.asarray(K, dtype=np.float64)
    scalar = k_arr.ndim == 0
    k = np.maximum(np.atleast_1d(k_arr).ravel(), 0.0)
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
    """Exact Free Coherence Capital F(V, R, K)."""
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


# ---------------------------------------------------------------------------
# Exact Polar-Procrustes & Maximal-Abelian Cartan Projections
# ---------------------------------------------------------------------------

def _polar_orthogonal_procrustes(M_mat: np.ndarray) -> np.ndarray:
    U, _, Vt = np.linalg.svd(M_mat, full_matrices=False)
    return U @ Vt


def _polar_so_procrustes(M_mat: np.ndarray) -> np.ndarray:
    """Exact Kabsch projection onto SO(r): argmax_{R in SO(r)} Tr(R^T M)."""
    U, _, Vt = np.linalg.svd(M_mat, full_matrices=False)
    if float(np.linalg.det(U @ Vt)) < 0.0:
        U = U.copy()
        U[:, -1] = -U[:, -1]
    return U @ Vt


def _abelian_cartan_procrustes(M_mat: np.ndarray) -> np.ndarray:
    r = M_mat.shape[0]
    R = np.zeros((r, r), dtype=np.float64)
    pairs = r // 2
    for b in range(pairs):
        i0, i1 = 2 * b, 2 * b + 1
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


def _polar_orthogonal_batch(M_batch: np.ndarray) -> np.ndarray:
    U, _, Vt = np.linalg.svd(M_batch, full_matrices=False)
    return U @ Vt


def _polar_so_batch(M_batch: np.ndarray) -> np.ndarray:
    """Batched exact Kabsch projection onto SO(r) (det = +1 invariant, O(r)-gauge-covariant)."""
    U, _, Vt = np.linalg.svd(M_batch, full_matrices=False)
    det = np.linalg.det(np.matmul(U, Vt))
    if np.any(det < 0.0):
        U = U.copy()
        U[:, :, -1] *= np.where(det < 0.0, -1.0, 1.0)[:, None]
    return np.matmul(U, Vt)


def _abelian_cartan_batch(M_batch: np.ndarray) -> np.ndarray:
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


def _batch_eval_F(
    V: np.ndarray,
    R: np.ndarray,
    K: np.ndarray,
    gen_masks: List[np.ndarray],
    gen_src: List[np.ndarray],
    gen_dst: List[np.ndarray],
    eye_mask: np.ndarray,
    r_clr: float,
    lam_pr_eff: float,
    lam_sep_eff: float,
    beta_sep: float,
) -> Tuple[np.ndarray, np.ndarray]:
    B, N, _r = V.shape
    E = K.shape[1]
    c_all = np.empty((B, E), dtype=np.float64)
    for g, mask in enumerate(gen_masks):
        if np.any(mask):
            rv = np.matmul(V[:, gen_src[g], :], np.swapaxes(R[:, g], 1, 2))
            c_all[:, mask] = np.sum(V[:, gen_dst[g], :] * rv, axis=2)
    gram = np.matmul(V, np.swapaxes(V, 1, 2))
    em = np.exp(beta_sep * (gram - 1.0)) * eye_mask
    F_all = (
        np.sum(K * c_all - clr_cost_exact(K, r_clr), axis=1)
        - (lam_pr_eff / (2.0 * float(N))) * np.sum(gram * gram, axis=(1, 2))
        - (lam_sep_eff / (float(N) * beta_sep)) * np.sum(em, axis=(1, 2))
    )
    return F_all, c_all


# ---------------------------------------------------------------------------
# Pillar I: Kaluza-Klein Extra-Dimensional Topological Unknotting Solver
# ---------------------------------------------------------------------------

def _run_batch_phase(
    V: np.ndarray,
    R: np.ndarray,
    K: np.ndarray,
    vel: np.ndarray,
    rngs: List[np.random.Generator],
    gen_masks: List[np.ndarray],
    gen_src: List[np.ndarray],
    gen_dst: List[np.ndarray],
    M_dst_T: np.ndarray,
    M_src_T: np.ndarray,
    eye_mask: np.ndarray,
    inv_inertia: np.ndarray,
    lam_pr_eff: float,
    lam_sep_eff: float,
    cfg: NA2Config,
    *,
    n_steps: int,
    anneal_steps: int,
    T_anneal: float,
    living_K: bool,
    living_start: int,
    step_offset: int,
    abelian: bool,
    special_orth: bool = False,
    init_state_perm: Optional[np.ndarray] = None,
    record_every: int = 0,
    cross_gen_pairs: Optional[List[Tuple[int, int]]] = None,
    traj_log: Optional[List[Dict[str, object]]] = None,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, float]:
    B, N, r = V.shape
    M = R.shape[1]
    E = K.shape[1]
    if abelian:
        proj_fn = _abelian_cartan_batch
    elif special_orth:
        proj_fn = _polar_so_batch
    else:
        proj_fn = _polar_orthogonal_batch
    eta_eff = cfg.eta_K if living_K else 0.0
    max_so_det_err = 0.0
    if special_orth:
        max_so_det_err = max(max_so_det_err, float(np.max(np.abs(np.linalg.det(R) - 1.0))))

    for s in range(n_steps):
        g_step = step_offset + s
        for g in range(M):
            mask = gen_masks[g]
            if not np.any(mask):
                continue
            vd = V[:, gen_dst[g], :] * K[:, mask, None]
            vs = V[:, gen_src[g], :]
            Rt = proj_fn(np.matmul(np.swapaxes(vd, 1, 2), vs))
            R[:, g] = proj_fn((1.0 - cfg.rotor_blend) * R[:, g] + cfg.rotor_blend * Rt)
        if special_orth:
            max_so_det_err = max(max_so_det_err, float(np.max(np.abs(np.linalg.det(R) - 1.0))))

        RVx = np.empty((B, E, r), dtype=np.float64)
        RTvy = np.empty((B, E, r), dtype=np.float64)
        for g in range(M):
            mask = gen_masks[g]
            if not np.any(mask):
                continue
            Rg = R[:, g]
            RVx[:, mask, :] = np.matmul(V[:, gen_src[g], :], np.swapaxes(Rg, 1, 2))
            RTvy[:, mask, :] = np.matmul(V[:, gen_dst[g], :], Rg)

        gV = np.matmul(M_dst_T[None, :, :], K[:, :, None] * RVx) + np.matmul(
            M_src_T[None, :, :], K[:, :, None] * RTvy
        )
        gram = np.matmul(V, np.swapaxes(V, 1, 2))
        gV -= (2.0 * lam_pr_eff / float(N)) * np.matmul(gram, V)
        em = np.exp(cfg.beta_sep * (gram - 1.0)) * eye_mask
        gV -= (2.0 * lam_sep_eff / float(N)) * np.matmul(em, V)

        f = gV * inv_inertia
        f_tan = f - np.sum(f * V, axis=2, keepdims=True) * V
        vel = (1.0 - cfg.gamma_v) * vel + cfg.dt_v * f_tan
        if T_anneal > 0.0 and s < anneal_steps:
            frac = 1.0 - float(s) / float(anneal_steps)
            amp = T_anneal * frac * frac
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

        if living_K and g_step >= living_start:
            c_step = np.empty((B, E), dtype=np.float64)
            for g in range(M):
                mask = gen_masks[g]
                if not np.any(mask):
                    continue
                rv = np.matmul(V[:, gen_src[g], :], np.swapaxes(R[:, g], 1, 2))
                c_step[:, mask] = np.sum(V[:, gen_dst[g], :] * rv, axis=2)
            K = np.clip(K + clr_drift(K, c_step, eta_eff, cfg.r_clr), cfg.k_floor, cfg.k_cap)

        if record_every > 0 and traj_log is not None and (
            g_step == 0 or (g_step + 1) % record_every == 0
        ):
            F_now, c_now = _batch_eval_F(
                V, R, K, gen_masks, gen_src, gen_dst, eye_mask,
                cfg.r_clr, lam_pr_eff, lam_sep_eff, cfg.beta_sep,
            )
            xc_now = [
                cross_factor_geometry_diagnostics(R[q], cross_gen_pairs)[0]
                if cross_gen_pairs else 0.0
                for q in range(B)
            ]
            best_now = int(np.argmax(F_now))
            traj_log.append({
                "step": int(g_step + 1),
                "r_active": int(r),
                "F_best": float(F_now[best_now]),
                "F_median": float(np.median(F_now)),
                "c_best": float(np.mean(c_now[best_now])),
                "xcomm_best": float(xc_now[best_now]),
                "xcomm_median": float(np.median(xc_now)),
                "frac_low_xcomm": float(np.mean(np.array(xc_now) < 0.1)),
            })

    return V, R, K, vel, float(max_so_det_err)


def compactify_lifted_state(
    V_lift: np.ndarray,
    R_lift: np.ndarray,
    r_target: int,
    *,
    abelian: bool = False,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Exact O(r_lift) gauge-covariant spectral compactification onto top-r_target principal subspace.

    - Non-Abelian (`abelian=False`): exact state-permutation-invariant covariance eigenbasis
      (`eigh(V^T V)`), matching Lean Theorem 4 (`stateCov`).
    - Abelian (`abelian=True`): selects complete 2D Cartan rotation blocks `(2b, 2b+1)` ranked by
      total block variance (retaining the trailing 1D Cartan singleton when both `r_init` and
      `r_target` are odd, or the highest-variance unused axis when `r_init` is even and `r_target`
      is odd), preserving every 2D rotation plane intact prior to reprojection.
    """
    M = R_lift.shape[0]
    if abelian:
        col_var = np.sum(V_lift * V_lift, axis=0)
        r_init = V_lift.shape[1]
        n_blocks_init = r_init // 2
        n_blocks_target = r_target // 2
        block_vars = np.array(
            [float(col_var[2 * b] + col_var[2 * b + 1]) for b in range(n_blocks_init)],
            dtype=np.float64,
        )
        # Select top complete 2D Cartan blocks; sort selected block indices deterministically
        chosen_blocks = sorted(
            np.argsort(-block_vars, kind="mergesort")[:n_blocks_target].tolist()
        )
        cols: List[int] = []
        used = set()
        for b in chosen_blocks:
            cols.append(2 * b)
            cols.append(2 * b + 1)
            used.add(2 * b)
            used.add(2 * b + 1)
        if r_target % 2 == 1:
            if r_init % 2 == 1 and (r_init - 1) not in used:
                cols.append(r_init - 1)
            else:
                rem_cols = [c for c in range(r_init) if c not in used]
                best_c = max(rem_cols, key=lambda c: (float(col_var[c]), -c))
                cols.append(int(best_c))
        Q_sub = np.zeros((r_init, r_target), dtype=np.float64)
        for j, col in enumerate(cols):
            Q_sub[int(col), j] = 1.0
    else:
        # Exact state-permutation-invariant covariance eigenbasis (matches Lean Theorem 4 `stateCov`)
        cov = V_lift.T @ V_lift
        _, evecs = np.linalg.eigh(cov)
        Q_sub = evecs[:, -r_target:]
    vp = V_lift @ Q_sub
    vp /= np.maximum(np.linalg.norm(vp, axis=1, keepdims=True), 1e-15)
    R_proj = np.empty((M, r_target, r_target), dtype=np.float64)
    proj_1 = _abelian_cartan_procrustes if abelian else _polar_orthogonal_procrustes
    for g in range(M):
        R_proj[g] = proj_1(Q_sub.T @ R_lift[g] @ Q_sub)
    return vp, R_proj, Q_sub


def solve_kk_lattice(
    N: int,
    M: int,
    r_target: int,
    src: np.ndarray,
    gen: np.ndarray,
    dst: np.ndarray,
    seed: int,
    cfg: NA2Config = NA2Config(),
    *,
    mode: str = "living_kk_lift",
    k_override: Optional[float] = None,
    init_state_perm: Optional[np.ndarray] = None,
    init_gen_perm: Optional[np.ndarray] = None,
    record_every: int = 0,
    cross_gen_pairs: Optional[List[Tuple[int, int]]] = None,
) -> Dict[str, object]:
    """Equal-budget solver supporting:
    - `living_kk_lift`: Phase 1 frozen-K strictly in SO(r + k) -> spectral compactification ->
      Phase 2 velocity reset + 50-step micro-anneal + 80-step CLR delay + 530 living CLR steps in O(r).
    - `native_r_matched_sched`: Native O(r) (extra_dim = 0) with the EXACT SAME two-phase schedule
      as `living_kk_lift` (340 frozen steps -> velocity reset + 50-step micro-anneal + 80-step CLR
      delay + 530 living CLR steps), isolating the extra-dimensional lift + compactification cleanly.
    - `native_r_na1`: Historical NA-1 single-phase baseline directly in O(r) (260 warmup + 690 CLR).
    - `stay_lifted`: Exact same two-phase schedule and Phase 1 SO(r + k) lift as `living_kk_lift`,
      staying in O(r + k) without compactification in Phase 2, isolating compactification cleanly.
    - `abelian_kk_lift`: Exact same two-phase schedule and r + k -> r block-preserving Cartan lift.
    - `frozen_kk_lift`: Same r + k -> r lift with frozen K (dK/dt = 0).

    All modes share exact `B = cfg.n_restarts`, exact total `cfg.steps`, fixed `K_init` inertia
    preconditioner, and strictly observed-only `argmax F_obs` selection.
    """
    valid_modes = {
        "living_kk_lift",
        "native_r_matched_sched",
        "native_r_na1",
        "stay_lifted",
        "abelian_kk_lift",
        "frozen_kk_lift",
    }
    if mode not in valid_modes:
        raise ValueError(f"Unknown mode {mode!r}")

    abelian = mode == "abelian_kk_lift"
    living_K = mode != "frozen_kk_lift"
    use_lift = mode in {"living_kk_lift", "stay_lifted", "abelian_kk_lift", "frozen_kk_lift"}
    compactify = mode in {"living_kk_lift", "abelian_kk_lift", "frozen_kk_lift"}
    two_phase = mode in {
        "living_kk_lift",
        "native_r_matched_sched",
        "stay_lifted",
        "abelian_kk_lift",
        "frozen_kk_lift",
    }

    # Welch-bounded dimensional lift cap (r_lift <= N // 5 prevents outlier overfitting on small N)
    extra_dim = min(cfg.kk_extra_dim, max(0, N // 5 - r_target)) if use_lift else 0
    phase1_so = bool(use_lift and extra_dim > 0 and not abelian)
    r_init = r_target + extra_dim
    B = int(cfg.n_restarts)
    E = len(src)

    deg_x = np.maximum(
        (np.bincount(src, minlength=N) + np.bincount(dst, minlength=N)).astype(np.float64),
        1.0,
    )
    mean_deg = float(np.mean(deg_x))
    lam_pr_eff = cfg.lam_pr * mean_deg
    lam_sep_eff = cfg.lam_sep * mean_deg
    inv_inertia = 1.0 / (deg_x[None, :, None] * cfg.K_init + 1.0)

    M_dst_T = np.zeros((N, E), dtype=np.float64)
    M_src_T = np.zeros((N, E), dtype=np.float64)
    if E > 0:
        M_dst_T[dst, np.arange(E)] = 1.0
        M_src_T[src, np.arange(E)] = 1.0
    gen_masks = [gen == g for g in range(M)]
    gen_src = [src[m] for m in gen_masks]
    gen_dst = [dst[m] for m in gen_masks]
    eye_mask = (~np.eye(N, dtype=bool))[None, :, :]

    rngs = [np.random.default_rng(int(seed) * 1009 + q * 7919 + 17) for q in range(B)]
    V = np.empty((B, N, r_init), dtype=np.float64)
    R = np.empty((B, M, r_init, r_init), dtype=np.float64)
    if abelian:
        proj_1 = _abelian_cartan_procrustes
    elif phase1_so:
        proj_1 = _polar_so_procrustes
    else:
        proj_1 = _polar_orthogonal_procrustes
    for q, rng in enumerate(rngs):
        vq = rng.standard_normal((N, r_init))
        vq -= vq.mean(axis=0, keepdims=True)
        vq /= np.maximum(np.linalg.norm(vq, axis=1, keepdims=True), 1e-15)
        if init_state_perm is not None:
            V[q, init_state_perm] = vq
        else:
            V[q] = vq
        for g in range(M):
            rg = proj_1(rng.standard_normal((r_init, r_init)))
            if init_gen_perm is not None:
                R[q, int(init_gen_perm[g])] = rg
            else:
                R[q, g] = rg

    k0 = cfg.K_init if k_override is None else float(k_override)
    K = np.full((B, E), k0, dtype=np.float64)
    vel = np.zeros_like(V)
    traj_log: List[Dict[str, object]] = []
    phase1_max_so_det_err = 0.0

    if two_phase:
        # Phase 1: Frozen-K preparation (strictly inside SO(r + k) when lifted & non-Abelian)
        V, R, K, vel, phase1_max_so_det_err = _run_batch_phase(
            V, R, K, vel, rngs, gen_masks, gen_src, gen_dst, M_dst_T, M_src_T,
            eye_mask, inv_inertia, lam_pr_eff, lam_sep_eff, cfg,
            n_steps=cfg.kk_lift_steps,
            anneal_steps=min(cfg.anneal_steps, cfg.kk_lift_steps),
            T_anneal=cfg.T_anneal,
            living_K=False,
            living_start=cfg.steps + 1,
            step_offset=0,
            abelian=abelian,
            special_orth=phase1_so,
            init_state_perm=init_state_perm,
            record_every=record_every,
            cross_gen_pairs=cross_gen_pairs,
            traj_log=traj_log,
        )
        if extra_dim > 0 and compactify:
            # Gauge-covariant spectral compactification back to exact target dimension r_target
            V_proj = np.empty((B, N, r_target), dtype=np.float64)
            R_proj = np.empty((B, M, r_target, r_target), dtype=np.float64)
            for q in range(B):
                vp, rp, _ = compactify_lifted_state(V[q], R[q], r_target, abelian=abelian)
                V_proj[q] = vp
                R_proj[q] = rp
            V, R = V_proj, R_proj
        vel = np.zeros_like(V)

        # Phase 2: Crystallize & run living CliffordCLR (exact matched schedule across all 2-phase arms)
        rem = cfg.steps - cfg.kk_lift_steps
        V, R, K, vel, _ = _run_batch_phase(
            V, R, K, vel, rngs, gen_masks, gen_src, gen_dst, M_dst_T, M_src_T,
            eye_mask, inv_inertia, lam_pr_eff, lam_sep_eff, cfg,
            n_steps=rem,
            anneal_steps=cfg.kk_post_anneal_steps,
            T_anneal=cfg.kk_post_T_anneal,
            living_K=living_K,
            living_start=cfg.kk_lift_steps + cfg.kk_post_clr_delay,
            step_offset=cfg.kk_lift_steps,
            abelian=abelian,
            special_orth=False,
            init_state_perm=init_state_perm,
            record_every=record_every,
            cross_gen_pairs=cross_gen_pairs,
            traj_log=traj_log,
        )
    else:
        V, R, K, vel, _ = _run_batch_phase(
            V, R, K, vel, rngs, gen_masks, gen_src, gen_dst, M_dst_T, M_src_T,
            eye_mask, inv_inertia, lam_pr_eff, lam_sep_eff, cfg,
            n_steps=cfg.steps,
            anneal_steps=cfg.anneal_steps,
            T_anneal=cfg.T_anneal,
            living_K=living_K,
            living_start=cfg.warmup_steps,
            step_offset=0,
            abelian=abelian,
            special_orth=False,
            init_state_perm=init_state_perm,
            record_every=record_every,
            cross_gen_pairs=cross_gen_pairs,
            traj_log=traj_log,
        )

    F_all, c_all = _batch_eval_F(
        V, R, K, gen_masks, gen_src, gen_dst, eye_mask,
        cfg.r_clr, lam_pr_eff, lam_sep_eff, cfg.beta_sep,
    )
    best_q = int(np.argmax(F_all))
    return {
        "V": V[best_q].copy(),
        "R": R[best_q].copy(),
        "K": K[best_q].copy(),
        "c": c_all[best_q].copy(),
        "F_obs": float(F_all[best_q]),
        "V_all": V,
        "R_all": R,
        "K_all": K,
        "F_all": F_all,
        "c_all": c_all,
        "r_init": int(r_init),
        "r_final": int(V.shape[2]),
        "extra_dim": int(extra_dim),
        "phase1_so": bool(phase1_so),
        "phase1_max_so_det_err": float(phase1_max_so_det_err),
        "lam_pr_eff": float(lam_pr_eff),
        "lam_sep_eff": float(lam_sep_eff),
        "trajectory": traj_log,
    }


# ---------------------------------------------------------------------------
# Pillar II: Autonomous Coherence-Thermostat Online Streaming Lattice
# ---------------------------------------------------------------------------

def thermostat_update_scalar(
    theta: float,
    c_bar: float,
    c_melt: float,
    tau_heat: float,
    tau_cool: float,
) -> Tuple[float, float]:
    """Exact scalar autonomous thermostat step matching `thermoStep` in Lean 4 Theorem 5."""
    phi = float(np.clip(1.0 - c_bar / c_melt, 0.0, 1.0))
    tau = tau_heat if phi > theta else tau_cool
    theta_next = float(np.clip(theta + (phi - theta) / tau, 0.0, 1.0))
    return theta_next, phi


class AutonomousThermostatLattice:
    """Continuous Online Streaming Living Lattice driven by an Autonomous Coherence Thermostat.

    State carried continuously across streaming ticks: `(V, R, vel, theta, K_mem)`.
    - ZERO external warmup/anneal clocks (`living_thermo`, `frozen_thermo`, `abelian_thermo`).
    - ZERO regime-shift detectors, ZERO outlier detectors, ZERO state resets.
    - Modes:
      * `living_thermo`: Living `CliffordCLR` + autonomous coherence thermostat.
      * `cold_living`: Living `CliffordCLR` WITHOUT thermostat (initial tick-1 nucleation only).
      * `frozen_thermo`: Exact same autonomous thermostat with frozen `K` (`dK/dt = 0`).
      * `abelian_thermo`: Exact same living `CliffordCLR` + thermostat on commuting Cartan torus.
    """

    def __init__(
        self,
        N: int,
        M: int,
        r: int,
        seed: int,
        cfg: NA2Config = NA2Config(),
        *,
        mode: str = "living_thermo",
        k_override: Optional[float] = None,
        init_state_perm: Optional[np.ndarray] = None,
        init_gen_perm: Optional[np.ndarray] = None,
    ) -> None:
        valid = {"living_thermo", "cold_living", "frozen_thermo", "abelian_thermo"}
        if mode not in valid:
            raise ValueError(f"Unknown streaming mode {mode!r}")
        self.N = int(N)
        self.M = int(M)
        self.r = int(r)
        self.B = int(cfg.n_restarts)
        self.cfg = cfg
        self.mode = mode
        self.k_override = k_override
        self.init_state_perm = init_state_perm
        self.init_gen_perm = init_gen_perm
        self.living_K = mode != "frozen_thermo"
        self.abelian = mode == "abelian_thermo"
        self.use_thermo = mode in {"living_thermo", "frozen_thermo", "abelian_thermo"}

        self.rngs = [np.random.default_rng(int(seed) * 1009 + q * 7919 + 17) for q in range(self.B)]
        self.V = np.empty((self.B, self.N, self.r), dtype=np.float64)
        self.R = np.empty((self.B, self.M, self.r, self.r), dtype=np.float64)
        proj_1 = _abelian_cartan_procrustes if self.abelian else _polar_orthogonal_procrustes
        for q, rng in enumerate(self.rngs):
            vq = rng.standard_normal((self.N, self.r))
            vq -= vq.mean(axis=0, keepdims=True)
            vq /= np.maximum(np.linalg.norm(vq, axis=1, keepdims=True), 1e-15)
            if init_state_perm is not None:
                self.V[q, init_state_perm] = vq
            else:
                self.V[q] = vq
            for g in range(self.M):
                rg = proj_1(rng.standard_normal((self.r, self.r)))
                if init_gen_perm is not None:
                    self.R[q, int(init_gen_perm[g])] = rg
                else:
                    self.R[q, g] = rg

        self.vel = np.zeros_like(self.V)
        # Initial thermal state: disordered start has theta = 1.0 (autonomous annealing from chaos)
        self.theta = np.ones(self.B, dtype=np.float64) if self.use_thermo else np.zeros(self.B, dtype=np.float64)
        self.K_mem: Dict[Tuple[int, int, int], np.ndarray] = {}
        self.eye_mask = (~np.eye(self.N, dtype=bool))[None, :, :]
        self.proj_fn = _abelian_cartan_batch if self.abelian else _polar_orthogonal_batch
        self.total_steps = 0

    def clone(self) -> "AutonomousThermostatLattice":
        """Deep-copy continuous lattice state and RNG bit-generators for counterfactual branch controls."""
        obj = AutonomousThermostatLattice.__new__(AutonomousThermostatLattice)
        obj.N = self.N
        obj.M = self.M
        obj.r = self.r
        obj.B = self.B
        obj.cfg = self.cfg
        obj.mode = self.mode
        obj.k_override = self.k_override
        obj.init_state_perm = None if self.init_state_perm is None else self.init_state_perm.copy()
        obj.init_gen_perm = None if self.init_gen_perm is None else self.init_gen_perm.copy()
        obj.living_K = self.living_K
        obj.abelian = self.abelian
        obj.use_thermo = self.use_thermo
        obj.rngs = []
        for rng in self.rngs:
            bg = type(rng.bit_generator)()
            bg.state = rng.bit_generator.state
            obj.rngs.append(np.random.Generator(bg))
        obj.V = self.V.copy()
        obj.R = self.R.copy()
        obj.vel = self.vel.copy()
        obj.theta = self.theta.copy()
        obj.K_mem = {edge: arr.copy() for edge, arr in self.K_mem.items()}
        obj.eye_mask = self.eye_mask.copy()
        obj.proj_fn = self.proj_fn
        obj.total_steps = self.total_steps
        return obj

    def step_window(
        self,
        edges: Sequence[Tuple[int, int, int]],
        *,
        tick_steps: Optional[int] = None,
    ) -> Dict[str, object]:
        """Continuously advance the lattice on the current active stream window `edges`."""
        cfg = self.cfg
        n_steps = cfg.stream_tick_steps if tick_steps is None else int(tick_steps)
        src = np.array([e[0] for e in edges], dtype=np.int64)
        gen = np.array([e[1] for e in edges], dtype=np.int64)
        dst = np.array([e[2] for e in edges], dtype=np.int64)
        E = len(edges)
        N, M, r, B = self.N, self.M, self.r, self.B

        k0 = cfg.K_init if self.k_override is None else float(self.k_override)
        K = np.empty((B, E), dtype=np.float64)
        for idx, edge in enumerate(edges):
            if self.living_K and edge in self.K_mem:
                K[:, idx] = self.K_mem[edge]
            else:
                K[:, idx] = k0

        deg_x = np.maximum(
            (np.bincount(src, minlength=N) + np.bincount(dst, minlength=N)).astype(np.float64),
            1.0,
        )
        mean_deg = float(np.mean(deg_x))
        lam_pr_eff = cfg.lam_pr * mean_deg
        lam_sep_eff = cfg.lam_sep * mean_deg
        # Fixed K_init inertia preconditioner across all modes (matched step-size geometry)
        inv_inertia = 1.0 / (deg_x[None, :, None] * cfg.K_init + 1.0)
        eta_eff = cfg.eta_K if self.living_K else 0.0

        M_dst_T = np.zeros((N, E), dtype=np.float64)
        M_src_T = np.zeros((N, E), dtype=np.float64)
        if E > 0:
            M_dst_T[dst, np.arange(E)] = 1.0
            M_src_T[src, np.arange(E)] = 1.0
        gen_masks = [gen == g for g in range(M)]
        gen_src = [src[m] for m in gen_masks]
        gen_dst = [dst[m] for m in gen_masks]

        V, R, vel, theta = self.V, self.R, self.vel, self.theta
        theta_peak = 0.0
        theta_end = 0.0
        theta_rep_peak = np.zeros(B, dtype=np.float64)
        c_bar_start = 0.0
        c_bar_end = 0.0

        # Canonical generator loop order for matched-randomness permutation equivariance testing
        inv_gen_order = (
            [int(np.where(self.init_gen_perm == bg)[0][0]) for bg in range(M)]
            if self.init_gen_perm is not None else list(range(M))
        )

        for s in range(n_steps):
            self.total_steps += 1
            c_step = np.empty((B, E), dtype=np.float64)
            for g in range(M):
                mask = gen_masks[g]
                if not np.any(mask):
                    continue
                rv = np.matmul(V[:, gen_src[g], :], np.swapaxes(R[:, g], 1, 2))
                c_step[:, mask] = np.sum(V[:, gen_dst[g], :] * rv, axis=2)

            c_bar = np.mean(c_step, axis=1) if E > 0 else np.ones(B, dtype=np.float64)
            if s == 0:
                c_bar_start = float(np.mean(c_bar))
            if self.use_thermo:
                phi = np.clip(1.0 - c_bar / cfg.c_melt, 0.0, 1.0)
                tau = np.where(phi > theta, cfg.tau_heat, cfg.tau_cool)
                theta = np.clip(theta + (phi - theta) / tau, 0.0, 1.0)
                theta_peak = max(theta_peak, float(np.mean(theta)))
                theta_rep_peak = np.maximum(theta_rep_peak, theta)
                if s == n_steps - 1:
                    theta_end = float(np.mean(theta))
                    c_bar_end = float(np.mean(c_bar))
            elif s == n_steps - 1:
                c_bar_end = float(np.mean(c_bar))

            # 1. Rotor ascent with dimensionless thermostat agitation (identically 0 when cool!)
            th_hot = np.maximum(0.0, theta - cfg.theta_r_onset)
            has_r_noise = self.use_thermo and bool(np.any(th_hot > 1e-12))
            if has_r_noise:
                # Draw canonical per-generator noise in unpermuted generator order for equivariance
                xi_R_canon = [
                    np.stack([rng.standard_normal((r, r)) for rng in self.rngs], axis=0)
                    for _ in range(M)
                ]
            for g in range(M):
                mask = gen_masks[g]
                if not np.any(mask):
                    continue
                Mg = np.matmul(
                    np.swapaxes(V[:, gen_dst[g], :] * K[:, mask, None], 1, 2),
                    V[:, gen_src[g], :],
                )
                if has_r_noise:
                    mg_norm = np.linalg.norm(Mg, axis=(1, 2), keepdims=True)
                    xi_R = xi_R_canon[inv_gen_order[g]]
                    Mg = Mg + (cfg.alpha_R * th_hot[:, None, None] * mg_norm / float(r)) * xi_R
                Rt = self.proj_fn(Mg)
                R[:, g] = self.proj_fn((1.0 - cfg.rotor_blend) * R[:, g] + cfg.rotor_blend * Rt)

            # 2. State oscillator heavy-ball update with autonomous thermal bath
            RVx = np.empty((B, E, r), dtype=np.float64)
            RTvy = np.empty((B, E, r), dtype=np.float64)
            for g in range(M):
                mask = gen_masks[g]
                if not np.any(mask):
                    continue
                Rg = R[:, g]
                RVx[:, mask, :] = np.matmul(V[:, gen_src[g], :], np.swapaxes(Rg, 1, 2))
                RTvy[:, mask, :] = np.matmul(V[:, gen_dst[g], :], Rg)

            gV = np.matmul(M_dst_T[None, :, :], K[:, :, None] * RVx) + np.matmul(
                M_src_T[None, :, :], K[:, :, None] * RTvy
            )
            gram = np.matmul(V, np.swapaxes(V, 1, 2))
            gV -= (2.0 * lam_pr_eff / float(N)) * np.matmul(gram, V)
            em = np.exp(cfg.beta_sep * (gram - 1.0)) * self.eye_mask
            gV -= (2.0 * lam_sep_eff / float(N)) * np.matmul(em, V)

            f = gV * inv_inertia
            f_tan = f - np.sum(f * V, axis=2, keepdims=True) * V
            vel = (1.0 - cfg.gamma_v) * vel + cfg.dt_v * f_tan
            if self.use_thermo:
                amp = (cfg.T_thermo_max * theta * theta)[:, None, None]
                if np.any(amp > 1e-6):
                    xi_raw = np.stack([rng.standard_normal((N, r)) for rng in self.rngs], axis=0)
                    if self.init_state_perm is not None:
                        xi = np.empty_like(xi_raw)
                        xi[:, self.init_state_perm, :] = xi_raw
                    else:
                        xi = xi_raw
                    xi -= np.sum(xi * V, axis=2, keepdims=True) * V
                    vel = vel + amp * xi
            elif self.total_steps <= cfg.anneal_steps:
                # Cold living control: ONLY initial tick-1 nucleation noise, zero autonomous thermostat
                frac = 1.0 - float(self.total_steps) / float(cfg.anneal_steps)
                amp_s = cfg.T_anneal * frac * frac
                xi_raw = np.stack([rng.standard_normal((N, r)) for rng in self.rngs], axis=0)
                if self.init_state_perm is not None:
                    xi = np.empty_like(xi_raw)
                    xi[:, self.init_state_perm, :] = xi_raw
                else:
                    xi = xi_raw
                xi -= np.sum(xi * V, axis=2, keepdims=True) * V
                vel = vel + amp_s * xi
            vel -= np.sum(vel * V, axis=2, keepdims=True) * V
            V = V + cfg.dt_v * vel
            V /= np.maximum(np.linalg.norm(V, axis=2, keepdims=True), 1e-15)

            # 3. Living CliffordCLR + homeostatic coupling re-nucleation
            if self.living_K:
                for g in range(M):
                    mask = gen_masks[g]
                    if not np.any(mask):
                        continue
                    rv = np.matmul(V[:, gen_src[g], :], np.swapaxes(R[:, g], 1, 2))
                    c_step[:, mask] = np.sum(V[:, gen_dst[g], :] * rv, axis=2)
                if self.use_thermo:
                    gate_clr = np.clip(1.0 - theta / cfg.theta_clr_cutoff, 0.0, 1.0)[:, None]
                    gate_nuc = np.clip(
                        (theta - cfg.theta_nuc_onset) / cfg.theta_nuc_span, 0.0, 1.0
                    )[:, None]
                    dK = gate_clr * clr_drift(K, c_step, eta_eff, cfg.r_clr) + (
                        cfg.eta_nuc * gate_nuc
                    ) * (cfg.K_init - K)
                    K = np.clip(K + dK, cfg.k_floor, cfg.k_cap)
                elif self.total_steps > cfg.warmup_steps:
                    K = np.clip(K + clr_drift(K, c_step, eta_eff, cfg.r_clr), cfg.k_floor, cfg.k_cap)

        self.V, self.R, self.vel, self.theta = V, R, vel, theta
        # Persist active living edge couplings continuously into the next streaming tick
        self.K_mem = {edge: K[:, idx].copy() for idx, edge in enumerate(edges)}

        F_all, c_all = _batch_eval_F(
            V, R, K, gen_masks, gen_src, gen_dst, self.eye_mask,
            cfg.r_clr, lam_pr_eff, lam_sep_eff, cfg.beta_sep,
        )
        bq = int(np.argmax(F_all))
        return {
            "V": V[bq].copy(),
            "R": R[bq].copy(),
            "K": K[bq].copy(),
            "c": c_all[bq].copy(),
            "F_obs": float(F_all[bq]),
            "theta_peak": float(theta_peak),
            "theta_end": float(theta_end),
            "theta_best_peak": float(theta_rep_peak[bq]),
            "theta_best_end": float(theta[bq]),
            "n_replicas_nuc_active": int(np.sum(theta_rep_peak > cfg.theta_nuc_onset)),
            "c_bar_start": float(c_bar_start),
            "c_bar_end": float(c_bar_end),
            "K_mean": float(np.mean(K[bq])) if E > 0 else float(k0),
        }


# ---------------------------------------------------------------------------
# Prediction, Tabular Zero-Leakage Baselines & Geometry Diagnostics
# ---------------------------------------------------------------------------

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
        best_y = sorted(bucket.items(), key=lambda kv: (-kv[1], kv[0]))[0][0]
        table[x, g] = best_y
    return table


def predict_words(
    V: np.ndarray,
    R: np.ndarray,
    queries: List[Tuple[int, Tuple[int, ...], int]],
) -> np.ndarray:
    """Zero-shot parallel-transport word prediction R_{g_k} ... R_{g_1} v_x -> nearest state."""
    if not queries:
        return np.zeros(0, dtype=np.int64)
    preds = np.empty(len(queries), dtype=np.int64)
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
        preds[idx] = int(np.argmax(V @ v_pred))
    return preds


def predict_words_lookup(
    table: np.ndarray,
    queries: List[Tuple[int, Tuple[int, ...], int]],
) -> np.ndarray:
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


def cross_factor_geometry_diagnostics(
    R: np.ndarray,
    cross_gen_pairs: List[Tuple[int, int]],
) -> Tuple[float, float]:
    """Return (max_commutator_norm, max_block_defect_norm) over commuting cross-factor pairs."""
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
