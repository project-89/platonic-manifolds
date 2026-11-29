"""
Pure-Physics Coherence Capital Solver on the Unit Hypersphere (S^{D-1})^N.

Instantiates Foundation/Rung0_Substrate/Capital.lean's abstract product structure
`capital (Iφ ρ : ℝ) := Iφ * ρ` with the concrete spectral choice `ρ := PR(Z)`
(a modeling choice not made in Capital.lean, which leaves ρ abstract and does not
prove the capital ascent law):
    C_p(Z) = I_phi(Z) * PR(Z)^p,
where:
    I_phi(Z) = <K, Z Z^T> = Tr(Z^T K Z)          (phase alignment)
    PR(Z)    = N^2 / ||Z^T Z||_F^2                (spectral participation ratio on (S^{D-1})^N)

The family has zero coupling-strength hyperparameter (no gamma, no eigendecomposition)
and a single richness exponent p >= 0 with two canonical points (p = 0.5 and p = 1.0).

Analytically derived and numerically verified properties (not Lean kernel theorems):
  1. Log-capital gradient / self-tuning Nematic Lohe field:
       grad_Z log C_p(Z) = (2 / I_phi(Z)) * ( K Z - (gamma_auto(Z) / N) Z (Z^T Z) ),
       gamma_auto(Z)     = 2 p N I_phi(Z) / ||Z^T Z||_F^2.
  2. Exact scale invariance: under K -> c K (c > 0), Z*(c K) == Z*(K),
     PR(c K) == PR(K), and gamma_auto(c K) == c * gamma_auto(K).
  3. Spectrahedron relaxation bound at p = 1/2 (Cauchy-Schwarz): on the trace-only
     relaxation {G >= 0, Tr(G) = N}, C_{1/2}(G) = N <K, G> / ||G||_F <= N ||K_+||_F,
     with unique maximizer G* = (N / Tr(K_+)) K_+ (Diffusion Nystrom t = 1/2) and
     gamma_auto(G*) = Tr(K_+) = gamma_Nys. The unit-sphere rank <= D solver approaches
     this relaxation bound without eigendecomposition.
  4. Virial identity: for every unit-sphere Z, the sum of frozen-bath local energies
     E_loc(z_i) = -<(K Z)_i, z_i> + (gamma_auto / (2 N)) z_i^T (Z^T Z) z_i satisfies
     sum_i E_loc(z_i) == (p - 1) * I_phi(Z), vanishing identically at p = 1.0.
  5. Certified CapitalLegal backtracking ascent (implementing the discrete legality gate
     pattern of CertifiedCoherenceGrowth.legalityGate): every accepted step enforces
     C_p(Z_{k+1}) >= C_p(Z_k) in float64, guaranteeing a monotone capital trace.
  6. Frozen-bath online insertion (structural analogy to Growth.lean spawn-is-descent,
     which proves attractive-only consensus descent on S^1, extended here to S^{D-1}
     with frozen nematic repulsion): query rows initialize at row_l2_normalize(K_cross @ Z_anchors)
     and relax strictly row-wise under certified local energy descent with exact 0.0 anchor
     drift and exact 0.0 inter-query drift.

Also provides `solve_coherence_capital_burg` maximizing the log-det Burg capital
    C_Burg(Z) = exp(beta * I_phi(Z)) * det(Z^T Z + eps I_D)^alpha
via certified monotone log-capital ascent (Delta log C_Burg >= 0).

Lean 4 references (Foundation/Rung0_Substrate, 0 sorry):
  - Capital.lean: `capital`, `capital_both_required`, `capital_deriv`, `capital_le_of_le`
  - CertifiedCoherenceGrowth.lean: `CapitalLegal`, `legalityGate`, `CertifiedStep`,
    `certifiedTrace_monotone`
  - Growth.lean (structural analogy): `localSpawnEnergy_ge`, `localSpawnEnergy_foc`,
    `kuramoto_prune_free`
  - SpectralLoheNystromDuality.lean: `nematicLohe_eq_diffusionNystrom_half_at_trace_gamma`
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Optional, Tuple

import numpy as np
from scipy.linalg import cho_factor, cho_solve

from .nematic_lohe import _tangent_project, row_l2_normalize


@dataclass(frozen=True)
class CoherenceCapitalBath:
    """Frozen Coherence Capital equilibrium bath for zero-drift online insertion."""

    Z_anchors: np.ndarray                 # (N, D) unit-norm anchor coordinates
    C_cov: np.ndarray                     # (D, D) = Z_anchors^T Z_anchors
    gamma_self: float                     # 2 * p * N * I_phi / ||Z^T Z||_F^2
    I_phi: float                          # <K, Z Z^T>
    pr: float                             # N^2 / ||Z^T Z||_F^2
    capital_value: float                  # I_phi * pr^p
    p: float                              # structural richness exponent
    capital_history: Tuple[float, ...]    # monotone CapitalLegal trace
    n_accepted_steps: int
    n_rejected_steps: int
    monotone_legal: bool                  # True iff C_{k+1} >= C_k for every step
    n_warmup_steps: int = 0               # attractive warm-in steps if initial I_phi <= 0
    converged: bool = False
    stop_reason: str = "max_steps"        # "grad_tol", "step_tol", "line_search_rollback", "max_steps"
    final_rel_grad: float = 0.0
    center_K: bool = False
    k_col_mean: Optional[np.ndarray] = None
    k_grand_mean: float = 0.0


@dataclass(frozen=True)
class CoherenceCapitalBurgBath:
    """Frozen Burg Log-Det Coherence Capital equilibrium bath."""

    Z_anchors: np.ndarray                     # (N, D) unit-norm anchor coordinates
    C_cov: np.ndarray                         # (D, D) = Z_anchors^T Z_anchors
    M_inv: np.ndarray                         # (D, D) = (Z_anchors^T Z_anchors + eps I_D)^{-1}
    beta: float
    alpha: float
    eps: float
    I_phi: float
    log_det: float
    log_capital: float                        # beta * I_phi + alpha * log det(Z^T Z + eps I)
    pr: float
    log_capital_history: Tuple[float, ...]    # monotone log-capital trace
    n_accepted_steps: int
    n_rejected_steps: int
    monotone_legal: bool
    converged: bool = False
    stop_reason: str = "max_steps"
    center_K: bool = False
    k_col_mean: Optional[np.ndarray] = None
    k_grand_mean: float = 0.0


def _safe_capital(I_phi: float, pr: float, p_val: float) -> float:
    """Compute I_phi * pr^p safely in float64, raising ValueError on overflow."""
    if p_val == 0.0:
        return float(I_phi)
    log_val = math.log(I_phi) + p_val * math.log(pr)
    if not math.isfinite(log_val) or log_val > 709.0:
        raise ValueError(
            f"Coherence capital C_p = I_phi * PR^p overflows float64 (p={p_val}, PR={pr:.4g}, I_phi={I_phi:.4g})."
        )
    return float(math.exp(log_val))


def _safe_frobenius_normalize(K_work: np.ndarray) -> Tuple[np.ndarray, float]:
    """
    Overflow/underflow-safe Frobenius normalization K_unit = K_work / ||K_work||_F.
    Dividing by max|K_work| first avoids intermediate squaring overflow (e.g. 1e160)
    and underflow (e.g. 1e-170).
    """
    k_max = float(np.max(np.abs(K_work)))
    if k_max == 0.0:
        raise ValueError("Coupling matrix K is identically zero; no positive phase-alignment basin.")
    K_scaled = K_work / k_max
    frob_scaled = float(np.linalg.norm(K_scaled, ord="fro"))
    k_frob = k_max * frob_scaled
    if not math.isfinite(k_frob) or k_frob <= 0.0:
        raise ValueError(f"Coupling matrix Frobenius scale {k_frob} is not representable in float64.")
    return K_scaled / frob_scaled, float(k_frob)


def _prepare_symmetric_coupling(
    K: np.ndarray,
    center_K: bool = False,
) -> Tuple[np.ndarray, Optional[np.ndarray], float]:
    """Validate, symmetrize, and optionally double-center square coupling matrix K."""
    K_arr = np.asarray(K, dtype=np.float64)
    if K_arr.ndim != 2 or K_arr.shape[0] != K_arr.shape[1] or K_arr.shape[0] < 1:
        raise ValueError(f"Expected non-empty square coupling matrix (N, N), got {K_arr.shape}")
    if not np.all(np.isfinite(K_arr)):
        raise ValueError("Coupling matrix K contains non-finite values.")
    K_sym = 0.5 * (K_arr + K_arr.T)
    if not center_K:
        return K_sym, None, 0.0
    col_mean = K_sym.mean(axis=0, keepdims=True)
    grand_mean = float(K_sym.mean())
    K_c = K_sym - col_mean.T - col_mean + grand_mean
    K_c = 0.5 * (K_c + K_c.T)
    return K_c, col_mean, grand_mean


def coherence_capital_value(
    K: np.ndarray,
    Z: np.ndarray,
    p: float = 1.0,
) -> Tuple[float, float, float, float]:
    """
    Evaluate Coherence Capital C_p(Z) = I_phi(Z) * PR(Z)^p and its self-tuning coupling.

    Parameters
    ----------
    K : (N, N) array_like
        Symmetric coupling matrix (symmetrized internally).
    Z : (N, D) array_like
        Oscillator coordinates on (S^{D-1})^N.
    p : float, default 1.0
        Non-negative richness exponent (p = 1.0 gives C = I_phi * PR;
        p = 0.5 matches the trace-only spectrahedron Diffusion Nystrom t = 1/2 relaxation).

    Returns
    -------
    (capital, I_phi, pr, gamma_self) : tuple of four floats
        capital    = I_phi * pr^p
        I_phi      = <K_sym, Z Z^T>
        pr         = N^2 / ||Z^T Z||_F^2
        gamma_self = 2 * p * N * I_phi / ||Z^T Z||_F^2

    Raises
    ------
    ValueError
        If shapes/finiteness are invalid, p < 0, Z is identically zero, or I_phi <= 0.
    """
    K_sym, _, _ = _prepare_symmetric_coupling(K, center_K=False)
    Z_arr = np.asarray(Z, dtype=np.float64)
    if Z_arr.ndim != 2 or Z_arr.shape[0] != K_sym.shape[0] or Z_arr.shape[1] < 1:
        raise ValueError(
            f"Expected Z of shape ({K_sym.shape[0]}, D) with D >= 1, got {Z_arr.shape}"
        )
    if not np.all(np.isfinite(Z_arr)):
        raise ValueError("Coordinate matrix Z contains non-finite values.")
    p_val = float(p)
    if not math.isfinite(p_val) or p_val < 0.0:
        raise ValueError(f"Richness exponent p must be finite and >= 0, got {p}")

    I_phi = float(np.sum(Z_arr * (K_sym @ Z_arr)))
    if I_phi <= 0.0:
        raise ValueError(
            f"Coherence capital requires strictly positive phase alignment I_phi > 0, got {I_phi:.6e}."
        )
    C_cov = Z_arr.T @ Z_arr
    frob_sq = float(np.sum(C_cov * C_cov))
    if frob_sq <= 0.0:
        raise ValueError("Coordinate matrix Z has zero Frobenius covariance ||Z^T Z||_F^2 == 0.")

    n_nodes = float(Z_arr.shape[0])
    pr = (n_nodes * n_nodes) / frob_sq
    capital = _safe_capital(I_phi, pr, p_val)
    gamma_self = (2.0 * p_val * n_nodes * I_phi) / frob_sq
    return float(capital), float(I_phi), float(pr), float(gamma_self)


def coherence_capital_log_gradient(
    K: np.ndarray,
    Z: np.ndarray,
    p: float = 1.0,
) -> np.ndarray:
    """
    Exact Euclidean gradient of log C_p(Z) = log I_phi(Z) + p log(N^2 / ||Z^T Z||_F^2):
        grad_Z log C_p(Z) = (2 / I_phi) * (K_sym Z - (gamma_self / N) Z (Z^T Z)).
    """
    K_sym, _, _ = _prepare_symmetric_coupling(K, center_K=False)
    _, I_phi, _, gamma_self = coherence_capital_value(K_sym, Z, p=p)
    Z_arr = np.asarray(Z, dtype=np.float64)
    n_nodes = float(Z_arr.shape[0])
    C_cov = Z_arr.T @ Z_arr
    G = (K_sym @ Z_arr) - (gamma_self / n_nodes) * (Z_arr @ C_cov)
    return (2.0 / I_phi) * G


def _init_unit_sphere(
    n_nodes: int,
    dim: int,
    seed: int,
    Z_init: Optional[np.ndarray],
) -> np.ndarray:
    if Z_init is not None:
        Z0 = np.asarray(Z_init, dtype=np.float64)
        if Z0.ndim != 2 or Z0.shape != (n_nodes, dim):
            raise ValueError(f"Expected Z_init of shape ({n_nodes}, {dim}), got {Z0.shape}")
        if not np.all(np.isfinite(Z0)):
            raise ValueError("Z_init contains non-finite values.")
        if np.any(np.linalg.norm(Z0, axis=1) <= 1e-12):
            raise ValueError("Z_init contains a near-zero row.")
        return row_l2_normalize(Z0)
    rng = np.random.default_rng(int(seed))
    return row_l2_normalize(rng.standard_normal((n_nodes, dim)))


def solve_coherence_capital_lohe(
    K: np.ndarray,
    dim: int = 256,
    p: float = 1.0,
    steps: int = 400,
    seed: int = 42,
    tol: float = 1e-6,
    center_K: bool = False,
    Z_init: Optional[np.ndarray] = None,
    K_cross: Optional[np.ndarray] = None,
    query_steps: int = 40,
) -> Tuple[np.ndarray, CoherenceCapitalBath]:
    """
    Maximize Coherence Capital C_p(Z) = I_phi(Z) * PR(Z)^p on (S^{dim-1})^N via
    scale-invariant, certified CapitalLegal backtracking ascent (zero eigh, zero gamma).

    At each step, computes the exact self-tuned Nematic Lohe field
        g = K Z - (gamma_auto(Z) / N) Z (Z^T Z),
    projects onto T_Z (S^{dim-1})^N, normalizes by the max tangent row norm so the
    step trajectory is invariant under K -> c K (c > 0), and retracts onto the unit
    sphere accepting ONLY transitions that satisfy CapitalLegal (C_cand >= C_cur).

    If initial phase alignment I_phi(Z_0) <= 0 (common on zero-diagonal graphs), runs
    a scale-invariant attractive I_phi ascent warm-in to enter the I_phi > 0 basin
    before starting the certified CapitalLegal trace.

    Returns
    -------
    (Z_out, bath)
        If K_cross is None, Z_out is Z_anchors (N, dim).
        If K_cross is provided (M, N), Z_out is insert_online_coherence_capital(K_cross, bath).
    """
    K_work, col_mean, grand_mean = _prepare_symmetric_coupling(K, center_K=center_K)
    n_nodes = K_work.shape[0]
    dim_i = int(dim)
    if dim_i < 1:
        raise ValueError(f"dim must be >= 1, got {dim}")
    p_val = float(p)
    if not math.isfinite(p_val) or p_val < 0.0:
        raise ValueError(f"p must be finite and >= 0, got {p}")
    steps_i = int(steps)
    if steps_i < 0:
        raise ValueError(f"steps must be >= 0, got {steps}")
    tol_val = float(tol)
    if not math.isfinite(tol_val) or tol_val < 0.0:
        raise ValueError(f"tol must be finite and >= 0, got {tol}")

    # Non-dimensionalize K_unit = K_work / ||K_work||_F safely (dividing by max|K_work| first)
    # so optimization runs at O(1) scale across arbitrary K -> c K (c > 0), including extreme
    # scales like 1e-170 or 1e160 where direct Frobenius squaring would underflow/overflow.
    # Physical outputs (I_phi, capital_value, gamma_self, capital_history) rescale linearly by k_frob.
    K_unit, k_frob = _safe_frobenius_normalize(K_work)

    Z = _init_unit_sphere(n_nodes, dim_i, seed, Z_init)
    KZ = K_unit @ Z
    I_phi = float(np.sum(Z * KZ))

    # Scale-invariant attractive warm-in ONLY if initial configuration has I_phi <= 0
    # (or vanishes at numerical precision relative to ||K_unit||_F == 1).
    n_warmup = 0
    if I_phi <= 1e-12:
        for _ in range(50):
            G_att = _tangent_project(Z, KZ)
            g_att_max = float(np.max(np.linalg.norm(G_att, axis=1)))
            if g_att_max <= 1e-15:
                break
            D_att = G_att / g_att_max
            eta_w = 0.5
            warm_ok = False
            for _ in range(25):
                Z_cand = row_l2_normalize(Z + eta_w * D_att)
                KZ_cand = K_unit @ Z_cand
                I_cand = float(np.sum(Z_cand * KZ_cand))
                if I_cand > I_phi:
                    Z, KZ, I_phi = Z_cand, KZ_cand, I_cand
                    n_warmup += 1
                    warm_ok = True
                    break
                eta_w *= 0.5
            if not warm_ok or I_phi > 1e-6:
                break
    if I_phi <= 0.0:
        raise ValueError(
            "Coupling matrix K has no reachable positive phase-alignment basin (I_phi <= 0)."
        )

    n_f = float(n_nodes)
    C_cov = Z.T @ Z
    frob_sq = float(np.sum(C_cov * C_cov))
    pr = (n_f * n_f) / frob_sq
    C_cur = _safe_capital(I_phi, pr, p_val)
    gamma_self = (2.0 * p_val * n_f * I_phi) / frob_sq

    history_unit = [float(C_cur)]
    n_accepted = 0
    n_rejected = 0
    converged = False
    stop_reason = "max_steps"
    eta = 0.5
    c1 = 1e-4

    for st in range(steps_i):
        G = KZ - (gamma_self / n_f) * (Z @ C_cov)
        G_tan = _tangent_project(Z, G)
        g_max = float(np.max(np.linalg.norm(G_tan, axis=1)))
        scale_ref = I_phi / n_f
        rel_grad = g_max / max(scale_ref, 1e-300)
        if g_max == 0.0 or rel_grad <= 1e-14:
            converged = True
            stop_reason = "grad_tol"
            break

        # Exact scale-invariant direction (K -> c K cancels identically!)
        D_dir = G_tan / g_max
        dir_deriv = (2.0 / (I_phi * g_max)) * float(np.sum(G_tan * G_tan))

        eta_try = min(eta * 1.25, 2.0) if st > 0 else eta
        accepted = False
        step_disp = 0.0
        for bt in range(30):
            Z_cand = row_l2_normalize(Z + eta_try * D_dir)
            KZ_cand = K_unit @ Z_cand
            I_cand = float(np.sum(Z_cand * KZ_cand))
            if I_cand > 0.0:
                C_cov_cand = Z_cand.T @ Z_cand
                frob_sq_cand = float(np.sum(C_cov_cand * C_cov_cand))
                pr_cand = (n_f * n_f) / frob_sq_cand
                C_cand = _safe_capital(I_cand, pr_cand, p_val)
                # Ratio form prevents log(c) cancellation under K -> c K
                d_log_C = math.log(I_cand / I_phi) + (
                    0.0 if p_val == 0.0 else p_val * math.log(frob_sq / frob_sq_cand)
                )
                armijo_ok = d_log_C >= c1 * eta_try * dir_deriv
                legal_ok = C_cand >= C_cur
                if legal_ok and (armijo_ok or (bt == 29 and d_log_C >= 0.0)):
                    step_disp = float(np.max(np.linalg.norm(Z_cand - Z, axis=1)))
                    Z = Z_cand
                    KZ = KZ_cand
                    I_phi = I_cand
                    C_cov = C_cov_cand
                    frob_sq = frob_sq_cand
                    pr = pr_cand
                    C_cur = C_cand
                    gamma_self = (2.0 * p_val * n_f * I_phi) / frob_sq
                    eta = eta_try
                    n_accepted += 1
                    history_unit.append(float(C_cur))
                    accepted = True
                    break
            n_rejected += 1
            eta_try *= 0.5
            if eta_try < 1e-12:
                break

        if not accepted:
            # CertifiedStep.rollback: retain current state; mark converged only if gradient is small
            stop_reason = "line_search_rollback"
            converged = bool(rel_grad <= max(tol_val, 1e-6))
            break
        if step_disp < tol_val:
            stop_reason = "step_tol"
            converged = bool(rel_grad <= max(10.0 * tol_val, 1e-3))
            break

    G_fin = KZ - (gamma_self / n_f) * (Z @ C_cov)
    G_fin_tan = _tangent_project(Z, G_fin)
    final_rel_grad = float(np.max(np.linalg.norm(G_fin_tan, axis=1))) / max(I_phi / n_f, 1e-300)

    # Rescale physical observables back from K_unit to original K_work units
    if not math.isfinite(k_frob * C_cur):
        raise ValueError(
            f"Physical capital k_frob * C_unit overflows float64 (k_frob={k_frob:.4g}, C_unit={C_cur:.4g})."
        )
    history = [float(k_frob * c_h) for c_h in history_unit]
    monotone_legal = all(history[i + 1] >= history[i] for i in range(len(history) - 1))

    bath = CoherenceCapitalBath(
        Z_anchors=Z.copy(),
        C_cov=C_cov.copy(),
        gamma_self=float(k_frob * gamma_self),
        I_phi=float(k_frob * I_phi),
        pr=float(pr),
        capital_value=float(k_frob * C_cur),
        p=float(p_val),
        capital_history=tuple(history),
        n_accepted_steps=int(n_accepted),
        n_rejected_steps=int(n_rejected),
        monotone_legal=bool(monotone_legal),
        n_warmup_steps=int(n_warmup),
        converged=bool(converged),
        stop_reason=stop_reason,
        final_rel_grad=float(final_rel_grad),
        center_K=bool(center_K),
        k_col_mean=None if col_mean is None else col_mean.copy(),
        k_grand_mean=float(grand_mean),
    )

    if K_cross is None:
        return Z.copy(), bath
    Z_all = insert_online_coherence_capital(K_cross, bath, query_steps=query_steps, tol=tol_val)
    return Z_all, bath


def insert_online_coherence_capital(
    K_cross: np.ndarray,
    bath: CoherenceCapitalBath,
    query_steps: int = 40,
    tol: float = 1e-6,
) -> np.ndarray:
    """
    Zero-anchor-drift, zero-inter-query-drift online insertion into a frozen
    CoherenceCapitalBath (structural analogy to Growth.lean spawn-is-descent).

    Each query row initializes at the attractive consensus row_l2_normalize(k_row @ Z_anchors)
    (zero vector for isolated zero rows, preserved even when bath.center_K is True) and
    relaxes strictly row-wise under the frozen bath local energy:
        E_loc(z) = -<k_row @ Z_anchors, z> + (gamma_self / (2 N_anc)) z^T C_cov z,
    accepting ONLY row-wise energy-descending updates. Dimensionless normalization by
    bath.I_phi / N_anc, cancellation-free quadratic energy differences, and fixed-shape
    matrix products ensure exact 0.0 bit-for-bit inter-query drift and exact K -> c K
    scale invariance.
    """
    K_in = np.asarray(K_cross, dtype=np.float64)
    single = K_in.ndim == 1
    if single:
        K_in = K_in[None, :]
    n_anc, dim = bath.Z_anchors.shape
    if K_in.ndim != 2 or K_in.shape[1] != n_anc:
        raise ValueError(f"Expected K_cross of shape (M, {n_anc}), got {K_in.shape}")
    if not np.all(np.isfinite(K_in)):
        raise ValueError("K_cross contains non-finite values.")
    q_steps = int(query_steps)
    if q_steps < 0:
        raise ValueError(f"query_steps must be >= 0, got {query_steps}")
    tol_val = float(tol)
    if not math.isfinite(tol_val) or tol_val < 0.0:
        raise ValueError(f"tol must be finite and >= 0, got {tol}")

    # Detect genuinely decoupled zero rows BEFORE optional inductive centering
    iso_raw = np.max(np.abs(K_in), axis=1) == 0.0
    if bath.center_K and bath.k_col_mean is not None:
        K_in = K_in - K_in.mean(axis=1, keepdims=True) - bath.k_col_mean + bath.k_grand_mean

    pull_scale = max(abs(bath.I_phi) / float(n_anc), 1e-300)
    pull_u = (K_in / pull_scale) @ bath.Z_anchors
    pnorm_u = np.linalg.norm(pull_u, axis=1, keepdims=True)
    iso = iso_raw | (pnorm_u[:, 0] <= 1e-12)

    Z = np.where(iso[:, None], 0.0, pull_u / np.where(iso[:, None], 1.0, pnorm_u))
    if q_steps == 0 or np.all(iso):
        return Z[0] if single else Z

    m_rows = Z.shape[0]
    coef_u = (float(bath.gamma_self) / float(n_anc)) / pull_scale
    ZC = Z @ bath.C_cov

    active = ~iso
    eta_row = np.full(m_rows, 0.5, dtype=np.float64)
    c1 = 1e-4

    for st in range(q_steps):
        if not np.any(active):
            break
        G_u = pull_u - coef_u * ZC
        G_tan = _tangent_project(Z, G_u)
        gnorm = np.linalg.norm(G_tan, axis=1, keepdims=True)
        still_moving = active & (gnorm[:, 0] > 1e-14)
        if not np.any(still_moving):
            break

        D_dir = np.where(
            still_moving[:, None],
            G_tan / np.where(still_moving[:, None], gnorm, 1.0),
            0.0,
        )
        eta_try = np.minimum(eta_row * 1.25, 2.0) if st > 0 else eta_row.copy()
        pending = still_moving.copy()
        accepted_row = np.zeros(m_rows, dtype=bool)
        step_disp = np.zeros(m_rows, dtype=np.float64)

        for bt in range(25):
            if not np.any(pending):
                break
            # Keep fixed (m_rows, dim) matmul shape for bit-for-bit 0.0 inter-query drift
            Z_cand = np.where(
                pending[:, None],
                row_l2_normalize(Z + eta_try[:, None] * D_dir),
                Z,
            )
            dZ = Z_cand - Z
            dZC = dZ @ bath.C_cov
            # Exact cancellation-free quadratic energy difference:
            # E_u(Z + dZ) - E_u(Z) = -<G_u, dZ> + 0.5 * coef_u * <dZ, dZ @ C_cov>
            dE_u = -np.sum(G_u * dZ, axis=1) + 0.5 * coef_u * np.sum(dZ * dZC, axis=1)
            armijo_ok = dE_u <= -c1 * eta_try * gnorm[:, 0]
            descent_ok = dE_u <= 0.0
            ok = pending & descent_ok & (armijo_ok | (bt == 24))
            if np.any(ok):
                step_disp = np.where(ok, np.linalg.norm(dZ, axis=1), step_disp)
                Z = np.where(ok[:, None], Z_cand, Z)
                ZC = np.where(ok[:, None], ZC + dZC, ZC)
                eta_row = np.where(ok, eta_try, eta_row)
                accepted_row = accepted_row | ok
                pending = pending & (~ok)
            fail = pending
            if np.any(fail):
                eta_try = np.where(fail, eta_try * 0.5, eta_try)
                pending = fail & (eta_try >= 1e-12)

        active = still_moving & accepted_row & (step_disp >= tol_val)

    Z[iso] = 0.0
    return Z[0] if single else Z


def solve_coherence_capital_burg(
    K: np.ndarray,
    dim: int = 256,
    beta: float = 1.0,
    alpha: float = 1.0,
    eps: Optional[float] = None,
    steps: int = 400,
    seed: int = 42,
    tol: float = 1e-6,
    center_K: bool = False,
    Z_init: Optional[np.ndarray] = None,
    K_cross: Optional[np.ndarray] = None,
    query_steps: int = 40,
) -> Tuple[np.ndarray, CoherenceCapitalBurgBath]:
    """
    Maximize Burg Log-Det Coherence Capital on (S^{dim-1})^N:
        C_Burg(Z) = exp(beta * I_phi(Z)) * det(Z^T Z + eps I_D)^alpha
    equivalently maximizing
        log C_Burg(Z) = beta * <K, Z Z^T> + alpha * log det(Z^T Z + eps I_D)
    via certified monotone log-capital backtracking ascent (Delta log C_Burg >= 0).

    Default ridge eps = 0.2 * (N / dim) scales cleanly with the mean eigenvalue N / dim
    of Z^T Z. Uses Cholesky factorization for strictly positive-definite log-det and
    gradient evaluation (no explicit matrix inversion or eigendecomposition).
    """
    K_work, col_mean, grand_mean = _prepare_symmetric_coupling(K, center_K=center_K)
    n_nodes = K_work.shape[0]
    dim_i = int(dim)
    if dim_i < 1:
        raise ValueError(f"dim must be >= 1, got {dim}")
    beta_val = float(beta)
    alpha_val = float(alpha)
    if not math.isfinite(beta_val) or beta_val < 0.0:
        raise ValueError(f"beta must be finite and >= 0, got {beta}")
    if not math.isfinite(alpha_val) or alpha_val < 0.0:
        raise ValueError(f"alpha must be finite and >= 0, got {alpha}")
    eps_val = 0.2 * (float(n_nodes) / float(dim_i)) if eps is None else float(eps)
    if not math.isfinite(eps_val) or eps_val <= 0.0:
        raise ValueError(f"eps must be finite and > 0, got {eps_val}")
    steps_i = int(steps)
    if steps_i < 0:
        raise ValueError(f"steps must be >= 0, got {steps}")
    tol_val = float(tol)
    if not math.isfinite(tol_val) or tol_val < 0.0:
        raise ValueError(f"tol must be finite and >= 0, got {tol}")

    Z = _init_unit_sphere(n_nodes, dim_i, seed, Z_init)
    I_D = np.eye(dim_i, dtype=np.float64)

    def _eval_state(Z_cur: np.ndarray) -> Tuple[np.ndarray, float, np.ndarray, Tuple[np.ndarray, bool], float, float]:
        KZ_c = K_work @ Z_cur
        I_c = float(np.sum(Z_cur * KZ_c))
        C_c = Z_cur.T @ Z_cur
        c_fac = cho_factor(C_c + eps_val * I_D, lower=True, check_finite=False)
        ld = 2.0 * float(np.sum(np.log(np.diag(c_fac[0]))))
        log_cap = beta_val * I_c + alpha_val * ld
        return KZ_c, I_c, C_c, c_fac, ld, log_cap

    KZ, I_phi, C_cov, c_fac, log_det, log_cap = _eval_state(Z)
    history = [float(log_cap)]
    n_accepted = 0
    n_rejected = 0
    converged = False
    stop_reason = "max_steps"
    eta = 0.5
    c1 = 1e-4

    for st in range(steps_i):
        Z_Minv = cho_solve(c_fac, Z.T, check_finite=False).T
        G = 2.0 * beta_val * KZ + 2.0 * alpha_val * Z_Minv
        G_tan = _tangent_project(Z, G)
        g_max = float(np.max(np.linalg.norm(G_tan, axis=1)))
        if g_max <= 1e-14:
            converged = True
            stop_reason = "grad_tol"
            break

        D_dir = G_tan / g_max
        dir_deriv = float(np.sum(G_tan * D_dir))
        eta_try = min(eta * 1.25, 2.0) if st > 0 else eta
        accepted = False
        step_disp = 0.0

        for bt in range(30):
            Z_cand = row_l2_normalize(Z + eta_try * D_dir)
            KZ_c, I_c, C_c, cf_c, ld_c, lcap_c = _eval_state(Z_cand)
            armijo_ok = lcap_c >= log_cap + c1 * eta_try * dir_deriv
            legal_ok = lcap_c >= log_cap
            if legal_ok and (armijo_ok or bt == 29):
                step_disp = float(np.max(np.linalg.norm(Z_cand - Z, axis=1)))
                Z, KZ, I_phi, C_cov, c_fac, log_det, log_cap = (
                    Z_cand, KZ_c, I_c, C_c, cf_c, ld_c, lcap_c
                )
                eta = eta_try
                n_accepted += 1
                history.append(float(log_cap))
                accepted = True
                break
            n_rejected += 1
            eta_try *= 0.5
            if eta_try < 1e-12:
                break

        if not accepted:
            stop_reason = "line_search_rollback"
            converged = bool(g_max <= max(tol_val, 1e-6))
            break
        if step_disp < tol_val:
            stop_reason = "step_tol"
            converged = bool(g_max <= max(10.0 * tol_val, 1e-3))
            break

    M_inv = cho_solve(c_fac, I_D, check_finite=False)
    frob_sq = float(np.sum(C_cov * C_cov))
    pr = (float(n_nodes) ** 2) / max(frob_sq, 1e-300)
    monotone_legal = all(history[i + 1] >= history[i] for i in range(len(history) - 1))

    bath = CoherenceCapitalBurgBath(
        Z_anchors=Z.copy(),
        C_cov=C_cov.copy(),
        M_inv=M_inv,
        beta=beta_val,
        alpha=alpha_val,
        eps=eps_val,
        I_phi=float(I_phi),
        log_det=float(log_det),
        log_capital=float(log_cap),
        pr=float(pr),
        log_capital_history=tuple(history),
        n_accepted_steps=int(n_accepted),
        n_rejected_steps=int(n_rejected),
        monotone_legal=bool(monotone_legal),
        converged=bool(converged),
        stop_reason=stop_reason,
        center_K=bool(center_K),
        k_col_mean=None if col_mean is None else col_mean.copy(),
        k_grand_mean=float(grand_mean),
    )

    if K_cross is None:
        return Z.copy(), bath
    Z_all = insert_online_coherence_capital_burg(K_cross, bath, query_steps=query_steps, tol=tol_val)
    return Z_all, bath


def insert_online_coherence_capital_burg(
    K_cross: np.ndarray,
    bath: CoherenceCapitalBurgBath,
    query_steps: int = 40,
    tol: float = 1e-6,
) -> np.ndarray:
    """
    Strictly row-wise, zero-drift online insertion into a frozen CoherenceCapitalBurgBath
    under certified local energy descent:
        E_loc^Burg(z) = -beta <k_row @ Z_anchors, z> - (alpha / 2) z^T M_inv z.
    """
    K_in = np.asarray(K_cross, dtype=np.float64)
    single = K_in.ndim == 1
    if single:
        K_in = K_in[None, :]
    n_anc = bath.Z_anchors.shape[0]
    if K_in.ndim != 2 or K_in.shape[1] != n_anc:
        raise ValueError(f"Expected K_cross of shape (M, {n_anc}), got {K_in.shape}")
    if not np.all(np.isfinite(K_in)):
        raise ValueError("K_cross contains non-finite values.")
    q_steps = int(query_steps)
    if q_steps < 0:
        raise ValueError(f"query_steps must be >= 0, got {query_steps}")
    tol_val = float(tol)
    if not math.isfinite(tol_val) or tol_val < 0.0:
        raise ValueError(f"tol must be finite and >= 0, got {tol}")

    iso_raw = np.max(np.abs(K_in), axis=1) == 0.0
    if bath.center_K and bath.k_col_mean is not None:
        K_in = K_in - K_in.mean(axis=1, keepdims=True) - bath.k_col_mean + bath.k_grand_mean

    pull = K_in @ bath.Z_anchors
    pnorm = np.linalg.norm(pull, axis=1, keepdims=True)
    iso = iso_raw | (pnorm[:, 0] <= 1e-12)
    Z = np.where(iso[:, None], 0.0, pull / np.where(iso[:, None], 1.0, pnorm))
    if q_steps == 0 or np.all(iso):
        return Z[0] if single else Z

    m_rows = Z.shape[0]
    ZM = Z @ bath.M_inv
    E_cur = -bath.beta * np.sum(pull * Z, axis=1) - 0.5 * bath.alpha * np.sum(Z * ZM, axis=1)
    active = ~iso
    eta_row = np.full(m_rows, 0.5, dtype=np.float64)
    c1 = 1e-4

    for st in range(q_steps):
        if not np.any(active):
            break
        G = bath.beta * pull + bath.alpha * ZM
        G_tan = _tangent_project(Z, G)
        gnorm = np.linalg.norm(G_tan, axis=1, keepdims=True)
        still_moving = active & (gnorm[:, 0] > 1e-14)
        if not np.any(still_moving):
            break

        D_dir = np.where(
            still_moving[:, None],
            G_tan / np.where(still_moving[:, None], gnorm, 1.0),
            0.0,
        )
        eta_try = np.minimum(eta_row * 1.25, 2.0) if st > 0 else eta_row.copy()
        pending = still_moving.copy()
        accepted_row = np.zeros(m_rows, dtype=bool)
        step_disp = np.zeros(m_rows, dtype=np.float64)

        for bt in range(25):
            if not np.any(pending):
                break
            Z_cand = np.where(
                pending[:, None],
                row_l2_normalize(Z + eta_try[:, None] * D_dir),
                Z,
            )
            ZM_cand = Z_cand @ bath.M_inv
            E_cand = -bath.beta * np.sum(pull * Z_cand, axis=1) - 0.5 * bath.alpha * np.sum(
                Z_cand * ZM_cand, axis=1
            )
            armijo_ok = E_cand <= E_cur - c1 * eta_try * gnorm[:, 0]
            descent_ok = E_cand <= E_cur
            ok = pending & descent_ok & (armijo_ok | (bt == 24))
            if np.any(ok):
                step_disp = np.where(ok, np.linalg.norm(Z_cand - Z, axis=1), step_disp)
                Z = np.where(ok[:, None], Z_cand, Z)
                ZM = np.where(ok[:, None], ZM_cand, ZM)
                E_cur = np.where(ok, E_cand, E_cur)
                eta_row = np.where(ok, eta_try, eta_row)
                accepted_row = accepted_row | ok
                pending = pending & (~ok)
            fail = pending
            if np.any(fail):
                eta_try = np.where(fail, eta_try * 0.5, eta_try)
                pending = fail & (eta_try >= 1e-12)

        active = still_moving & accepted_row & (step_disp >= tol_val)

    Z[iso] = 0.0
    return Z[0] if single else Z
