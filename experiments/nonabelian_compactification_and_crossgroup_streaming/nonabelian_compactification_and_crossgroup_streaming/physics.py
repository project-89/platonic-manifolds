"""Pure-physics Living Non-Abelian Lattice for Experiment NA-3 (`dK/dt != 0`):
Double Dissociation of Extra-Dimensional Lifting vs. Spectral Compactification,
Structure-Preserving Targeted Factor Quarantine, & Non-Isomorphic Cross-Group Streaming.

Implements the exact mathematical laws formally verified in
`NonAbelianCompactificationAndCrossGroup.lean`:
1. Exact Free Coherence Capital functional `F(V, R, K)` on `S^{r-1}` states, `O(r)` rotors,
   and living `CliffordCLR` couplings `dK_e / dt = eta_K (c_e R_0(K_e) - 2 K_e / r_clr)`.
2. Two-Phase Kaluza-Klein Lifting (`O(r) -> SO(r + k) -> O(r)`) with explicit configurable lift
   dimension `extra_dim` enabling clean double dissociation:
   - Gate 2 (Expansion Isolator, `k = 4`, clean hard `G2` composites): BOTH `living_kk_lift` and
     `stay_lifted` bypass 4D chiral locking relative to schedule-matched `native_r_matched_sched`.
   - Gate 3 (Compactification Isolator, `r_lift = N // 2`, `18%` non-duplicate replacement
     corruption): `stay_lifted` absorbs non-duplicate outliers into extra dimensions (Lean Theorem 1)
     and collapses, whereas `living_kk_lift` removes the excess-dimensional capacity via
     `O(r+k)`-gauge-covariant spectral compactification (`eigh(V^T V)`) so Phase-2 living
     `CliffordCLR` exposes and melts the corrupted edges. (Lean Theorem 2 proves clean-subspace
     Rayleigh separation under its low-tail-energy premise `tail_E < lam_min`; in Gate 3's
     high-corruption `r_lift = N // 2` regime, empirical recovery combines spectral dimension
     reduction with Phase-2 living `CliffordCLR` purification.)
3. Autonomous Coherence-Thermostat Online Streaming (`AutonomousThermostatLattice`):
   Zero external clocks, zero shift detectors, zero factor/outlier labels, zero state resets.
   Tested under:
   - Gate 4: `50%` structure-preserving targeted Factor-2 poisoning (Factor 1 `100%` intact) vs.
     exact key- & Phase-A-retention-matched coherent partial Factor-2 shift (`G_1 x G_2 -> G_1 x G_2'`).
   - Gate 5: Strictly non-isomorphic order-24 cross-group transitions (`S_4 <-> A_4 x Z_2 <-> D_12`,
     `M = 3`, `r = 5`) with `25%` poisoning, `75%/25%` mixed reorganization, and matched `75%`
     incoherent turnover counterfactual.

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
class NA3Config:
    """Unified physical parameters for Experiment NA-3 across all 5 gates."""

    # Shared CliffordMotherPrimitive + CliffordCLR substrate parameters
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

    # Unified Two-Phase Kaluza-Klein schedule (matched total budget = 950 steps across ALL batch arms)
    steps: int = 950
    anneal_steps: int = 110
    T_anneal: float = 0.22
    kk_extra_dim: int = 4
    kk_lift_steps: int = 340
    kk_post_anneal_steps: int = 60
    kk_post_T_anneal: float = 0.14
    kk_post_clr_delay: int = 30

    # Autonomous Coherence-Thermostat Streaming ODE parameters (ZERO clocks / shift detectors / labels)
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
    """Exact convex CLR bond upkeep integral_0^K (2 u / (r_clr R_0(u))) du via 24-pt Gauss-Legendre."""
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
# Pillar I: Kaluza-Klein Extra-Dimensional Lifting & Spectral Compactification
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
    cfg: NA3Config,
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

    return V, R, K, vel, float(max_so_det_err)


def compactify_lifted_state(
    V_lift: np.ndarray,
    R_lift: np.ndarray,
    r_target: int,
    *,
    abelian: bool = False,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, float]:
    """Exact O(r_lift) gauge-covariant spectral compactification onto top-r_target principal subspace.

    Returns `(V_proj, R_proj, Q_sub, tail_energy_frac)` where `tail_energy_frac` is the fraction of
    state norm energy discarded in the trailing `r_lift - r_target` dimensions.
    - Non-Abelian (`abelian=False`): exact state-permutation-invariant covariance eigenbasis
      (`eigh(V^T V)`), matching Lean Theorem 2 (`stateCov`).
    - Abelian (`abelian=True`): selects complete 2D Cartan rotation blocks `(2b, 2b+1)` ranked by
      total block variance, preserving every 2D rotation plane intact prior to reprojection.
    """
    M = R_lift.shape[0]
    r_init = V_lift.shape[1]
    total_energy = float(np.sum(V_lift * V_lift))
    if abelian:
        col_var = np.sum(V_lift * V_lift, axis=0)
        n_blocks_init = r_init // 2
        n_blocks_target = r_target // 2
        block_vars = np.array(
            [float(col_var[2 * b] + col_var[2 * b + 1]) for b in range(n_blocks_init)],
            dtype=np.float64,
        )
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
        kept_energy = float(sum(float(col_var[c]) for c in cols))
    else:
        cov = V_lift.T @ V_lift
        evals, evecs = np.linalg.eigh(cov)
        Q_sub = evecs[:, -r_target:]
        kept_energy = float(np.sum(np.maximum(evals[-r_target:], 0.0)))

    tail_energy_frac = max(0.0, 1.0 - kept_energy / max(total_energy, 1e-15))
    vp = V_lift @ Q_sub
    vp /= np.maximum(np.linalg.norm(vp, axis=1, keepdims=True), 1e-15)
    R_proj = np.empty((M, r_target, r_target), dtype=np.float64)
    proj_1 = _abelian_cartan_procrustes if abelian else _polar_orthogonal_procrustes
    for g in range(M):
        R_proj[g] = proj_1(Q_sub.T @ R_lift[g] @ Q_sub)
    return vp, R_proj, Q_sub, float(tail_energy_frac)


def solve_kk_lattice(
    N: int,
    M: int,
    r_target: int,
    src: np.ndarray,
    gen: np.ndarray,
    dst: np.ndarray,
    seed: int,
    cfg: NA3Config = NA3Config(),
    *,
    mode: str = "living_kk_lift",
    extra_dim_override: Optional[int] = None,
    k_override: Optional[float] = None,
    init_state_perm: Optional[np.ndarray] = None,
    init_gen_perm: Optional[np.ndarray] = None,
) -> Dict[str, object]:
    """Exact schedule-matched two-phase solver supporting the NA-3 Pillar I Double Dissociation:
    - `living_kk_lift`: Phase 1 frozen-K strictly in SO(r + k) -> spectral compactification ->
      Phase 2 velocity reset + re-anneal + living CliffordCLR in O(r).
    - `stay_lifted`: Exact same two-phase schedule & Phase 1 SO(r + k) lift, staying in O(r + k)
      without spectral compactification in Phase 2 (isolates compactification).
    - `native_r_matched_sched`: Exact same two-phase schedule natively in O(r) (`extra_dim = 0`,
      isolates extra-dimensional expansion vs O(r)).
    - `native_so_matched_sched`: Exact same two-phase schedule natively in `SO(r)` during Phase 1
      (`extra_dim = 0`, `det = +1`) and `O(r)` during Phase 2, isolating extra-dimensional expansion
      strictly at matched Phase-1 orientation (`SO`).
    - `frozen_kk_lift`: Exact same lift + compactification with frozen `K` (`dK/dt = 0`).
    - `abelian_kk_lift`: Exact same lift + complete-2D-block Cartan compactification on commuting torus.

    All arms share identical `B = cfg.n_restarts`, exact total `cfg.steps`, identical two-phase
    annealing/delay schedule, fixed `K_init` inertia preconditioner, and observed-only `argmax F_obs`.
    """
    valid_modes = {
        "living_kk_lift",
        "stay_lifted",
        "native_r_matched_sched",
        "native_so_matched_sched",
        "frozen_kk_lift",
        "abelian_kk_lift",
    }
    if mode not in valid_modes:
        raise ValueError(f"Unknown mode {mode!r}")

    abelian = mode == "abelian_kk_lift"
    living_K = mode != "frozen_kk_lift"
    use_lift = mode in {"living_kk_lift", "stay_lifted", "abelian_kk_lift", "frozen_kk_lift"}
    compactify = mode in {"living_kk_lift", "abelian_kk_lift", "frozen_kk_lift"}

    raw_extra = cfg.kk_extra_dim if extra_dim_override is None else int(extra_dim_override)
    extra_dim = min(max(0, raw_extra), max(0, N - r_target)) if use_lift else 0
    phase1_so = (mode == "native_so_matched_sched") or bool(use_lift and extra_dim > 0 and not abelian)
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
    )

    mean_tail_energy_frac = 0.0
    if extra_dim > 0 and compactify:
        V_proj = np.empty((B, N, r_target), dtype=np.float64)
        R_proj = np.empty((B, M, r_target, r_target), dtype=np.float64)
        tail_fracs = np.empty(B, dtype=np.float64)
        for q in range(B):
            vp, rp, _, tf = compactify_lifted_state(V[q], R[q], r_target, abelian=abelian)
            V_proj[q] = vp
            R_proj[q] = rp
            tail_fracs[q] = tf
        V, R = V_proj, R_proj
        mean_tail_energy_frac = float(np.mean(tail_fracs))
    vel = np.zeros_like(V)

    # Phase 2: Matched re-anneal + living CliffordCLR crystallization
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
        "mean_tail_energy_frac": float(mean_tail_energy_frac),
        "lam_pr_eff": float(lam_pr_eff),
        "lam_sep_eff": float(lam_sep_eff),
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
    """Exact scalar autonomous thermostat step."""
    phi = float(np.clip(1.0 - c_bar / c_melt, 0.0, 1.0))
    tau = tau_heat if phi > theta else tau_cool
    theta_next = float(np.clip(theta + (phi - theta) / tau, 0.0, 1.0))
    return theta_next, phi


class AutonomousThermostatLattice:
    """Continuous Online Streaming Living Lattice driven by an Autonomous Coherence Thermostat.

    State carried continuously across streaming ticks: `(V, R, vel, theta, K_mem)`.
    - ZERO external warmup/anneal clocks (`living_thermo`, `frozen_thermo`, `abelian_thermo`).
    - ZERO regime-shift detectors, ZERO factor labels, ZERO outlier labels, ZERO state resets.
    """

    def __init__(
        self,
        N: int,
        M: int,
        r: int,
        seed: int,
        cfg: NA3Config = NA3Config(),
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
        self.theta = np.ones(self.B, dtype=np.float64)
        self.K_mem: Dict[Tuple[int, int, int], np.ndarray] = {}
        self.total_steps: int = 0
        self.eye_mask = (~np.eye(self.N, dtype=bool))[None, :, :]

    def clone(self) -> "AutonomousThermostatLattice":
        """Exact deep copy of continuous lattice state `(V, R, vel, theta, K_mem, rngs)` for causal forks."""
        other = object.__new__(AutonomousThermostatLattice)
        other.N = self.N
        other.M = self.M
        other.r = self.r
        other.B = self.B
        other.cfg = self.cfg
        other.mode = self.mode
        other.k_override = self.k_override
        other.init_state_perm = None if self.init_state_perm is None else self.init_state_perm.copy()
        other.init_gen_perm = None if self.init_gen_perm is None else self.init_gen_perm.copy()
        other.living_K = self.living_K
        other.abelian = self.abelian
        other.use_thermo = self.use_thermo
        other.V = self.V.copy()
        other.R = self.R.copy()
        other.vel = self.vel.copy()
        other.theta = self.theta.copy()
        other.K_mem = {k: v.copy() for k, v in self.K_mem.items()}
        other.total_steps = self.total_steps
        other.eye_mask = self.eye_mask.copy()
        other.rngs = []
        for rng in self.rngs:
            bg = type(rng.bit_generator)()
            bg.state = rng.bit_generator.state
            other.rngs.append(np.random.Generator(bg))
        return other

    def step_window(
        self,
        edges: Sequence[Tuple[int, int, int]],
        *,
        tick_steps: Optional[int] = None,
    ) -> Dict[str, object]:
        """Run one continuous streaming window without resets, clocks, or shift notifications."""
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
        inv_inertia = 1.0 / (deg_x[None, :, None] * cfg.K_init + 1.0)

        M_dst_T = np.zeros((N, E), dtype=np.float64)
        M_src_T = np.zeros((N, E), dtype=np.float64)
        if E > 0:
            M_dst_T[dst, np.arange(E)] = 1.0
            M_src_T[src, np.arange(E)] = 1.0
        gen_masks = [gen == g for g in range(M)]
        gen_src = [src[m] for m in gen_masks]
        gen_dst = [dst[m] for m in gen_masks]
        proj_fn = _abelian_cartan_batch if self.abelian else _polar_orthogonal_batch

        V, R, vel, theta = self.V, self.R, self.vel, self.theta
        theta_peak_arr = np.zeros(B, dtype=np.float64)
        nuc_active_arr = np.zeros(B, dtype=bool)
        c_bar_start: Optional[float] = None

        # Canonical generator loop order for matched-randomness permutation equivariance testing
        inv_gen_order = (
            [int(np.where(self.init_gen_perm == bg)[0][0]) for bg in range(M)]
            if self.init_gen_perm is not None else list(range(M))
        )

        for _s in range(n_steps):
            self.total_steps += 1
            c_step = np.empty((B, E), dtype=np.float64)
            for g in range(M):
                mask = gen_masks[g]
                if not np.any(mask):
                    continue
                rv = np.matmul(V[:, gen_src[g], :], np.swapaxes(R[:, g], 1, 2))
                c_step[:, mask] = np.sum(V[:, gen_dst[g], :] * rv, axis=2)
            c_bar = np.mean(c_step, axis=1) if E > 0 else np.ones(B, dtype=np.float64)
            if c_bar_start is None:
                c_bar_start = float(np.mean(c_bar))

            if self.use_thermo:
                phi = np.clip(1.0 - c_bar / cfg.c_melt, 0.0, 1.0)
                tau = np.where(phi > theta, cfg.tau_heat, cfg.tau_cool)
                theta = np.clip(theta + (phi - theta) / tau, 0.0, 1.0)
            else:
                if self.total_steps <= cfg.anneal_steps:
                    frac = 1.0 - float(self.total_steps - 1) / float(cfg.anneal_steps)
                    theta = np.full(B, frac * frac, dtype=np.float64)
                else:
                    theta = np.zeros(B, dtype=np.float64)
            theta_peak_arr = np.maximum(theta_peak_arr, theta)

            # 1. Exact Polar-Procrustes rotor update (+ autonomous rotor agitation only when hot)
            th_hot = np.maximum(0.0, theta - cfg.theta_r_onset)
            has_r_noise = self.use_thermo and (not self.abelian) and bool(np.any(th_hot > 1e-12))
            if has_r_noise:
                xi_R_canon = [
                    np.stack([rng.standard_normal((r, r)) for rng in self.rngs], axis=0)
                    for _ in range(M)
                ]
            for g in range(M):
                mask = gen_masks[g]
                if not np.any(mask):
                    continue
                vd = V[:, gen_dst[g], :] * K[:, mask, None]
                vs = V[:, gen_src[g], :]
                Mg = np.matmul(np.swapaxes(vd, 1, 2), vs)
                if has_r_noise:
                    mg_norm = np.linalg.norm(Mg, axis=(1, 2), keepdims=True)
                    xi_R = xi_R_canon[inv_gen_order[g]]
                    Mg = Mg + (cfg.alpha_R * th_hot[:, None, None] * mg_norm / float(r)) * xi_R
                Rt = proj_fn(Mg)
                R[:, g] = proj_fn((1.0 - cfg.rotor_blend) * R[:, g] + cfg.rotor_blend * Rt)

            # 2. Exact gauge-covariant state update on S^{r-1}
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
            else:
                amp = (cfg.T_anneal * theta)[:, None, None]
            if np.any(amp > 1e-6):
                xi_raw = np.stack([rng.standard_normal((N, r)) for rng in self.rngs], axis=0)
                if self.init_state_perm is not None:
                    xi = np.empty_like(xi_raw)
                    xi[:, self.init_state_perm, :] = xi_raw
                else:
                    xi = xi_raw
                xi -= np.sum(xi * V, axis=2, keepdims=True) * V
                vel = vel + amp * xi
            vel -= np.sum(vel * V, axis=2, keepdims=True) * V
            V = V + cfg.dt_v * vel
            V /= np.maximum(np.linalg.norm(V, axis=2, keepdims=True), 1e-15)

            # 3. Living CliffordCLR + thermostat-gated liquid re-nucleation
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
                    nuc_active_arr |= (gate_nuc[:, 0] > 0.0)
                    dK = gate_clr * clr_drift(K, c_step, cfg.eta_K, cfg.r_clr) + (
                        cfg.eta_nuc * gate_nuc
                    ) * (cfg.K_init - K)
                    K = np.clip(K + dK, cfg.k_floor, cfg.k_cap)
                else:
                    if self.total_steps > cfg.anneal_steps:
                        K = np.clip(
                            K + clr_drift(K, c_step, cfg.eta_K, cfg.r_clr), cfg.k_floor, cfg.k_cap
                        )

        self.V = V
        self.R = R
        self.vel = vel
        self.theta = theta
        if self.living_K:
            self.K_mem = {edge: K[:, idx].copy() for idx, edge in enumerate(edges)}

        F_all, c_all = _batch_eval_F(
            V, R, K, gen_masks, gen_src, gen_dst, self.eye_mask,
            cfg.r_clr, lam_pr_eff, lam_sep_eff, cfg.beta_sep,
        )
        best_q = int(np.argmax(F_all))
        return {
            "V": V[best_q].copy(),
            "R": R[best_q].copy(),
            "K": K[best_q].copy(),
            "c": c_all[best_q].copy(),
            "F_obs": float(F_all[best_q]),
            "F_all": F_all.copy(),
            "theta_peak": float(np.mean(theta_peak_arr)),
            "theta_end": float(np.mean(theta)),
            "theta_best_peak": float(theta_peak_arr[best_q]),
            "theta_best_end": float(theta[best_q]),
            "n_replicas_nuc_active": int(np.sum(nuc_active_arr)),
            "c_bar_start": float(c_bar_start if c_bar_start is not None else 1.0),
            "c_bar_end": float(np.mean(c_all[best_q])) if E > 0 else 1.0,
            "K_mean": float(np.mean(K[best_q])) if E > 0 else k0,
        }


# ---------------------------------------------------------------------------
# Diagnostics, Lookup Baselines, & Compositional Readout
# ---------------------------------------------------------------------------

def cross_factor_geometry_diagnostics(
    R: np.ndarray,
    cross_gen_pairs: Sequence[Tuple[int, int]],
) -> Tuple[float, float]:
    """Return `(mean_cross_commutator_norm, max_cross_commutator_norm)` across factor pairs."""
    if not cross_gen_pairs:
        return 0.0, 0.0
    norms = [
        float(np.linalg.norm(R[g1] @ R[g2] - R[g2] @ R[g1]))
        for (g1, g2) in cross_gen_pairs
    ]
    return float(np.mean(norms)), float(np.max(norms))


def predict_words(
    V: np.ndarray,
    R: np.ndarray,
    queries: Sequence[Tuple[int, Tuple[int, ...], int]],
) -> np.ndarray:
    """Zero-shot compositional readout: nearest unit-sphere state to R_{g_L}...R_{g_1} v_x."""
    preds = np.empty(len(queries), dtype=np.int64)
    for i, (x, word, _y_true) in enumerate(queries):
        v = V[x]
        for g in reversed(word):
            v = R[g] @ v
        preds[i] = int(np.argmax(V @ v))
    return preds


def solve_direct_lookup(
    N: int,
    M: int,
    src: np.ndarray,
    gen: np.ndarray,
    dst: np.ndarray,
) -> np.ndarray:
    """Exact majority-vote direct-lookup transition table (-1 for unobserved (x, g))."""
    table = np.full((N, M), -1, dtype=np.int64)
    buckets: Dict[Tuple[int, int], Dict[int, int]] = {}
    for x, g, y in zip(src.tolist(), gen.tolist(), dst.tolist()):
        d = buckets.setdefault((x, g), {})
        d[y] = d.get(y, 0) + 1
    for (x, g), counts in buckets.items():
        table[x, g] = max(counts.items(), key=lambda kv: (kv[1], -kv[0]))[0]
    return table


def predict_words_lookup(
    table: np.ndarray,
    queries: Sequence[Tuple[int, Tuple[int, ...], int]],
) -> np.ndarray:
    """Strict path-chaining lookup (returns -1 on any unobserved hop)."""
    preds = np.empty(len(queries), dtype=np.int64)
    for i, (x, word, _y_true) in enumerate(queries):
        cur = int(x)
        for g in reversed(word):
            cur = int(table[cur, g])
            if cur < 0:
                break
        preds[i] = cur
    return preds


def predict_words_lookup_commuting(
    table: np.ndarray,
    queries: Sequence[Tuple[int, Tuple[int, ...], int]],
) -> np.ndarray:
    """Commuting-aware lookup: checks reversed 2-hop order if forward order has a missing hop."""
    preds = np.empty(len(queries), dtype=np.int64)
    for i, (x, word, _y_true) in enumerate(queries):
        cur = int(x)
        for g in reversed(word):
            cur = int(table[cur, g])
            if cur < 0:
                break
        if cur < 0 and len(word) == 2:
            alt = int(x)
            for g in word:
                alt = int(table[alt, g])
                if alt < 0:
                    break
            cur = alt
        preds[i] = cur
    return preds
