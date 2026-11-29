"""
Pure-Physics Zero-NN Living Knowledge & Surprise Engine (`LivingPlatonicManifold`).

100% analytical NumPy/SciPy geometry — zero neural networks, zero backpropagation,
zero learned adapters. Unifies our formally verified spectral-nematic, frozen-bath,
Sherman-Morrison precision, orthogonal Procrustes, and scale-invariant probing laws
into a single streaming knowledge engine:

  1. Analytical anchor atlas on (S^{D-1})^{N_0}:
       - ``"tikhonov_resolvent"`` (default — closed-form, zero-ODE online reader)
       - ``"tikhonov_heat_kernel"`` (closed-form, zero-ODE online reader)
       - ``"burg_logdet_lohe"`` (zero-eigendecomposition local Burg oscillator ODE)
       - ``"nematic_lohe_auto"`` (water-filling auto-gamma Nematic Lohe oscillator ODE)
     with exact spectral water-filling diagnostics, explicit ``active_rank`` tracking
     (warning when fewer than ``dim`` positive non-trivial eigenvalues exist), and
     separate guards against small-ridge over-whitening and resolvent concentration.
  2. Frozen rigid orthogonal compass R_0 in O(d) mapping the pure-physics anchor
     atlas into any external representation space via `fit_rigid_procrustes`.
  3. Sub-millisecond zero-drift streaming ingestion (`frozen_resolvent`,
     `frozen_burg_ode`, `frozen_nematic_ode`) with exact 0.0 anchor drift and
     exact 0.0 inter-query drift under batch perturbation/reordering (single-item
     `ingest` vs. batched `ingest_batch` embeddings can differ by <= 1e-15 from
     BLAS GEMV vs. GEMM ordering), coupled to an O(D^2) Sherman-Morrison geometric
     surprise meter:
       q_t = z_t^T P_{t-1} z_t >= 0,   I_t = log(1 + q_t) >= 0,
       P_t = P_{t-1} - (u_t u_t^T) / (1 + q_t),   u_t = P_{t-1} z_t,
     preserving the exact Matrix Determinant Lemma telescoping invariant
       log det S_T = log det S_0 + sum_{t < T} I_t
     to FP64 machine precision for well-conditioned Gram matrices.
  4. Scale-invariant active-probing scores (`scale_invariant_sep_ratio` and
     `ratio_margin_score`) and O(N D^2 + k (N D + D^2)) greedy D-optimal (maximum
     log-determinant surprise) subset selection using the exact Loewner contraction
     update.

Lean 4 references (project-89/Foundation, 0 sorry):
  - SpectralLoheNystromDuality.lean:
      `spectral_waterfilling_global_minimizer`,
      `burgLogDetLohe_eq_laplacianResolvent_full_rank`
      (Note: proves full-rank optimality for the full-spectrum mass-constrained
       resolvent; `solve_tikhonov_resolvent` uses top-D positive truncation with
       tau = lambda_top + delta.),
      `entropicLohe_eq_graphHeatKernel_full_rank`
  - CausalBurgShermanMorrison.lean:
      `shermanMorrison_rankOne_inv`,
      `shermanMorrison_loewner_contraction`,
      `matrix_determinant_lemma_rankOne`,
      `causal_burg_logDet_telescoping_info_gain`
      (Note: proves the exact algebraic log-det telescoping identity and nonnegativity;
       in Gaussian linear models with prior precision eps_0 I and unit observation
       noise, (1/2) * log(1 + q_t) is the predictive mutual information gain.)
  - IsotropySNRTradeoffLaws.lean (Module 21):
      `whitening_snr_collapse_and_isotropy_tradeoff`,
      `algebraic_centroid_noise_amplification_under_whitening`,
      `spectral_filter_ordering_zeroing_whitening_ridge_shrink`
      (Note: formalizes the two-zone whitening/ridge/shrinkage trade-off; numerical
       warning thresholds in this module are practical heuristics informed by it.)
  - ScaleInvariantActiveProbingLaws.lean (Module 17):
      `asym_sepRatio_regime_trichotomy_and_scale_invariance`,
      `apollonius_shifted_two_sided_identification`
      (Note: directly formalizes `scale_invariant_sep_ratio` and the Apollonius
       rule; spherical cosine-affinity and d_2/d_1 ratios in `ratio_margin_score`
       are scale-invariant heuristics motivated by the same invariance principle.)
  - PlatonicProcrustes.lean & ZeroNNFrontierTheorems.lean:
      `orthogonal_procrustes_optimal`, `exists_orthogonal_procrustes_minimizer`,
      `frozen_bath_zero_anchor_drift`
"""

from __future__ import annotations

import math
import warnings
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import numpy as np
from scipy.linalg import cho_factor, cho_solve

from .burg_resolvent import (
    FrozenBurgBath,
    insert_online_burg_lohe,
    solve_burg_logdet_lohe,
    solve_tikhonov_heat_kernel,
    solve_tikhonov_resolvent,
    water_filling_diagnostics,
)
from .nematic_lohe import (
    _tangent_project,
    build_sym_knn_coupling,
    participation_ratio,
    row_l2_normalize,
)
from .nystrom import FrozenLoheBath, NystromBath, insert_online_nystrom
from .procrustes import ProcrustesChart, fit_rigid_procrustes

SUPPORTED_GEOMETRIES = (
    "tikhonov_resolvent",
    "tikhonov_heat_kernel",
    "burg_logdet_lohe",
    "nematic_lohe_auto",
)

SUPPORTED_INGEST_MODES = (
    "frozen_resolvent",
    "frozen_burg_ode",
    "frozen_nematic_ode",
)


@dataclass(frozen=True)
class IngestRecord:
    """
    Result of streaming a single item into a `LivingPlatonicManifold`.

    Note on isolated queries: if a query has zero anchor coupling pull
    (``||k_cross @ P_op|| == 0`` or ``||k_cross @ Z_anc|| <= 1e-12``), its
    embedding is deterministically set to the zero vector and its geometric
    surprise ``log(1 + z^T P z)`` is ``0.0`` (``is_isolated=True``). Callers
    detecting disconnected OOD items should inspect ``is_isolated`` or raw
    kernel norm alongside ``surprise``.
    """

    embedding: np.ndarray                      # (D,) unit vector on S^{D-1} (or zero if isolated)
    quadratic_form: float                      # exact q_t = z_t^T P_{t-1} z_t >= 0
    surprise: float                            # exact log-det increment I_t = log(1 + q_t) >= 0
    compass_projection: Optional[np.ndarray]   # (d_compass,) if compass attached, else None
    state_updated: bool                        # True iff P_t was updated via Sherman-Morrison
    step_index: int                            # cumulative Sherman-Morrison update count after call
    is_isolated: bool = False                  # True iff query mapped to zero vector
    label: Optional[Any] = None


@dataclass(frozen=True)
class BatchIngestResult:
    """Result of streaming a batch of items into a `LivingPlatonicManifold`."""

    embeddings: np.ndarray                     # (B, D)
    quadratic_forms: np.ndarray                # (B,)
    surprises: np.ndarray                      # (B,)
    compass_projections: Optional[np.ndarray]  # (B, d_compass) if compass attached, else None
    total_surprise: float                      # sum_t I_t
    mode: str
    isolated_mask: np.ndarray                  # (B,) bool mask of zero-norm isolated rows


@dataclass(frozen=True)
class SubsetSelectionResult:
    """Result of greedy D-optimal / maximum-surprise Sherman-Morrison subset selection."""

    indices: np.ndarray        # (k,) int64 selected pool indices in greedy order
    gains: np.ndarray          # (k,) float64 per-step log(1 + q_j) gains
    total_logdet_gain: float   # sum(gains)
    final_logdet: float        # logdet_init + total_logdet_gain
    eps0: float


@dataclass(frozen=True)
class RatioMarginResult:
    """Result of scale-invariant active-probing ratio scoring."""

    ratio: float
    top1_index: int
    top2_index: int
    top1_score: float
    top2_score: float
    metric: str
    apollonius_sep_ratio: Optional[float] = None
    apollonius_margin: Optional[float] = None


def _require_finite_scalar(name: str, value: float, *, positive: bool = False, nonneg: bool = False) -> float:
    if isinstance(value, bool):
        raise TypeError(f"{name} must be a real scalar, not bool")
    v = float(value)
    if not math.isfinite(v):
        raise ValueError(f"{name} must be finite, got {value}")
    if positive and v <= 0.0:
        raise ValueError(f"{name} must be strictly positive, got {value}")
    if nonneg and v < 0.0:
        raise ValueError(f"{name} must be non-negative, got {value}")
    return v


def _require_strict_int(name: str, value: Any, *, min_val: Optional[int] = None, max_val: Optional[int] = None) -> int:
    if isinstance(value, bool) or not isinstance(value, (int, np.integer)):
        raise TypeError(f"{name} must be an integer, got {type(value).__name__} ({value!r})")
    iv = int(value)
    if min_val is not None and iv < min_val:
        raise ValueError(f"{name} must be >= {min_val}, got {iv}")
    if max_val is not None and iv > max_val:
        raise ValueError(f"{name} must be <= {max_val}, got {iv}")
    return iv


def _require_finite_array(name: str, arr: np.ndarray) -> np.ndarray:
    a = np.asarray(arr, dtype=np.float64)
    if not np.all(np.isfinite(a)):
        raise ValueError(f"{name} contains NaN or infinite values")
    return a


def _safe_unit_vector(v: np.ndarray) -> np.ndarray:
    """Normalize a 1D vector without underflow/overflow across extreme positive scales."""
    max_abs = float(np.max(np.abs(v))) if v.size > 0 else 0.0
    if max_abs == 0.0:
        return np.zeros_like(v, dtype=np.float64)
    scaled = v / max_abs
    norm = float(np.linalg.norm(scaled))
    return scaled / norm if norm > 0.0 else np.zeros_like(v, dtype=np.float64)


def _safe_unit_rows(M: np.ndarray) -> np.ndarray:
    """Row-wise unit normalization immune to extreme scale underflow/overflow."""
    out = np.zeros_like(M, dtype=np.float64)
    if M.shape[0] == 0:
        return out
    max_abs = np.max(np.abs(M), axis=1, keepdims=True)
    nz = max_abs[:, 0] > 0.0
    if np.any(nz):
        scaled = M[nz] / max_abs[nz]
        norms = np.linalg.norm(scaled, axis=1, keepdims=True)
        out[nz] = np.where(norms > 0.0, scaled / np.maximum(norms, 1e-300), 0.0)
    return out


def _solve_spd_inverse_and_logdet(S: np.ndarray) -> Tuple[np.ndarray, float]:
    """Invert symmetric positive-definite S and compute exact log det(S) via Cholesky."""
    S_arr = _require_finite_array("S", S)
    S_sym = 0.5 * (S_arr + S_arr.T)
    D = S_sym.shape[0]
    c, lower = cho_factor(S_sym, lower=True, check_finite=True)
    logdet = float(2.0 * np.sum(np.log(np.diag(c))))
    P = cho_solve((c, lower), np.eye(D, dtype=np.float64), check_finite=False)
    P = 0.5 * (P + P.T)
    return P, logdet


def _insert_nematic_deterministic(
    k_new: np.ndarray,
    bath: FrozenLoheBath,
    steps: int = 40,
    dt: float = 0.20,
    tol: float = 1e-4,
) -> np.ndarray:
    """
    Strictly row-wise, deterministic zero-drift insertion into a FrozenLoheBath.

    Uses a per-row adaptive tangent step cap and per-row convergence mask so distinct
    query rows NEVER couple under batch perturbation/reordering (exact 0.0 anchor drift
    and exact 0.0 batch-composition inter-query drift). Isolated rows
    (||k_row @ Z_anc|| <= 1e-12) map deterministically to the zero vector.
    """
    k = _require_finite_array("k_new", k_new)
    single = k.ndim == 1
    if single:
        k = k[None, :]
    pull = k @ bath.Z_anc
    pnorm = np.linalg.norm(pull, axis=1, keepdims=True)
    iso = pnorm[:, 0] <= 1e-12
    z = np.where(pnorm > 1e-12, pull / np.maximum(pnorm, 1e-12), 0.0)
    active = ~iso

    for st in range(int(steps)):
        if not np.any(active):
            break
        g = pull - bath.gamma_nem * (z @ bath.C_anc) - bath.gamma_mean * bath.m_anc
        v = _tangent_project(z, g)
        vnorm = np.linalg.norm(v, axis=1, keepdims=True)
        step = np.minimum(float(dt), 0.5 / np.maximum(vnorm, 1e-12))
        zn = row_l2_normalize(z + step * v)
        row_diff = np.linalg.norm(zn - z, axis=1)
        z = np.where(active[:, None], zn, z)
        if st >= 20:
            active = active & (row_diff >= tol)
    z[iso] = 0.0
    return z[0] if single else z


def _solve_nematic_auto_anchors(
    Kt_tt: np.ndarray,
    dim: int,
    gamma_nem: float,
    gamma_mean: float = 0.5,
    steps: int = 300,
    dt: float = 0.20,
    tol: float = 1e-4,
    seed: int = 42,
) -> Tuple[np.ndarray, FrozenLoheBath, Dict[str, float]]:
    """Deterministic step-capped Nematic Lohe anchor solver returning a FrozenLoheBath."""
    Kt_sym = 0.5 * (np.asarray(Kt_tt, dtype=np.float64) + np.asarray(Kt_tt, dtype=np.float64).T)
    n_tr = Kt_sym.shape[0]
    rng = np.random.default_rng(int(seed))
    Z = row_l2_normalize(rng.standard_normal((n_tr, int(dim))))
    tr_run = 0
    last_mx = float("inf")
    for st in range(int(steps)):
        C = (Z.T @ Z) / float(n_tr)
        m = Z.mean(axis=0, keepdims=True)
        G = (Kt_sym @ Z) - float(gamma_nem) * (Z @ C) - float(gamma_mean) * m
        V = _tangent_project(Z, G)
        vmax = float(np.linalg.norm(V, axis=1).max())
        step = min(float(dt), 0.5 / max(vmax, 1e-12))
        Zn = row_l2_normalize(Z + step * V)
        last_mx = float(np.linalg.norm(Zn - Z, axis=1).max())
        Z = Zn
        tr_run = st + 1
        if last_mx < tol and st >= 30:
            break
    bath = FrozenLoheBath(
        Z_anc=Z.copy(),
        C_anc=(Z.T @ Z) / float(n_tr),
        m_anc=Z.mean(axis=0, keepdims=True),
        gamma_nem=float(gamma_nem),
        gamma_mean=float(gamma_mean),
    )
    info = {
        "train_pr": participation_ratio(Z),
        "train_steps": float(tr_run),
        "final_max_delta": last_mx,
        "gamma_nem": float(gamma_nem),
    }
    return Z, bath, info


def scale_invariant_sep_ratio(delta: float, eta1: float, eta2: float) -> float:
    """
    Exact scale-invariant asymmetric ball-separation ratio formalized in Lean Module 17
    (`ScaleInvariantActiveProbingLaws.asym_sepRatio_regime_trichotomy_and_scale_invariance`):

        sepRatio(Delta, eta_1, eta_2) = Delta / (eta_1 + eta_2)

    Strictly invariant under positive rescaling (c * Delta, c * eta_1, c * eta_2)
    for all finite non-overflowing c > 0, with exact critical threshold
    sepRatio == 1 <-> asymMargin == 0.
    """
    d = _require_finite_scalar("delta", delta)
    e1 = _require_finite_scalar("eta1", eta1)
    e2 = _require_finite_scalar("eta2", eta2)
    denom = e1 + e2
    if denom <= 0.0:
        raise ValueError(f"Combined radius eta1 + eta2 must be strictly positive, got {denom}")
    return d / denom


def ratio_margin_score(
    z: np.ndarray,
    class_centroids: np.ndarray,
    *,
    metric: str = "cosine",
    class_radii: Optional[np.ndarray] = None,
    eps: float = 1e-12,
) -> RatioMarginResult:
    """
    Scale-invariant active-probing ratio margin score.

    When ``class_radii`` is provided, also computes the exact Lean Module 17
    (`ScaleInvariantActiveProbingLaws`) Apollonius separation ratio
    ``||mu_k1 - mu_k2|| / (eta_k1 + eta_k2)`` and Apollonius decision margin
    ``(d_k2 - eta_k2) - (d_k1 - eta_k1)``. The top-1 vs. top-2 cosine-affinity
    and Euclidean distance ratios are scale-invariant heuristics motivated by
    the same positive-scaling principle (not separately formalized in Module 17).

    Parameters
    ----------
    z : np.ndarray, shape (D,)
        Finite query point in embedding space.
    class_centroids : np.ndarray, shape (C, D), C >= 2
        Finite class centroid vectors.
    metric : {"cosine", "distance"}
        - ``"cosine"`` (default): uses strictly non-negative spherical affinities
          ``a_k = 0.5 * (1 + cos(z, mu_k)) in [0, 1]`` with scale-safe normalization
          (immune to norm underflow/overflow across extreme positive scalings ``c``).
          Returns ``a_(1) / a_(2) >= 1.0`` when ``a_(2) > 0`` (exact ``1.0`` on ties),
          falling back to ``a_(1) / eps`` (or ``inf`` if ``eps == 0``) only when ``a_(2) == 0``.
        - ``"distance"``: uses Euclidean distances ``d_k = ||z - mu_k||_2`` to top-2
          nearest centroids and returns ``d_(2) / d_(1) >= 1.0`` when ``d_(1) > 0``
          (``1.0`` if ``d_(1) == d_(2) == 0``, ``inf`` if ``d_(1) == 0 < d_(2)``),
          strictly invariant under joint positive rescaling ``(c z, c centroids)``
          within representable floating-point range.
    class_radii : Optional[np.ndarray], shape (C,)
        Optional finite non-negative class radii ``eta_k``.
    eps : float
        Finite non-negative guard used only when ``metric == "cosine"`` and ``a_(2) == 0``.
    """
    zv = _require_finite_array("z", z)
    if zv.ndim != 1:
        raise ValueError(f"Expected 1D vector z of shape (D,), got {zv.shape}")
    C_mat = _require_finite_array("class_centroids", class_centroids)
    if C_mat.ndim != 2 or C_mat.shape[0] < 2 or C_mat.shape[1] != zv.shape[0]:
        raise ValueError(
            f"Expected class_centroids of shape (C>=2, {zv.shape[0]}), got {C_mat.shape}"
        )
    eps_v = _require_finite_scalar("eps", eps, nonneg=True)

    if metric == "cosine":
        z_unit = _safe_unit_vector(zv)
        c_unit = _safe_unit_rows(C_mat)
        cosines = np.clip(c_unit @ z_unit, -1.0, 1.0)
        affinities = 0.5 * (1.0 + cosines)
        order = np.argsort(-affinities, kind="mergesort")
        i1, i2 = int(order[0]), int(order[1])
        s1, s2 = float(affinities[i1]), float(affinities[i2])
        if s2 > 0.0:
            ratio = s1 / s2
        elif s1 == 0.0:
            ratio = 1.0
        else:
            ratio = s1 / eps_v if eps_v > 0.0 else float("inf")
    elif metric == "distance":
        # Rescale diffs by max_abs before norm to guard against overflow/underflow
        diffs = C_mat - zv[None, :]
        max_abs = float(np.max(np.abs(diffs)))
        if max_abs == 0.0:
            dists = np.zeros(C_mat.shape[0], dtype=np.float64)
            dists_scaled = dists
        else:
            dists_scaled = np.linalg.norm(diffs / max_abs, axis=1)
            dists = dists_scaled * max_abs
        order = np.argsort(dists_scaled, kind="mergesort")
        i1, i2 = int(order[0]), int(order[1])
        s1, s2 = float(dists[i1]), float(dists[i2])
        r1, r2 = float(dists_scaled[i1]), float(dists_scaled[i2])
        if r1 > 0.0:
            ratio = r2 / r1
        elif r2 == 0.0:
            ratio = 1.0
        else:
            ratio = float("inf")
    else:
        raise ValueError(f"Unknown metric '{metric}'; expected 'cosine' or 'distance'")

    ap_sep_ratio: Optional[float] = None
    ap_margin: Optional[float] = None
    if class_radii is not None:
        radii = _require_finite_array("class_radii", class_radii)
        if radii.shape != (C_mat.shape[0],) or np.any(radii < 0.0):
            raise ValueError(
                f"Expected non-negative class_radii of shape ({C_mat.shape[0]},), got {radii.shape}"
            )
        diffs_ap = C_mat - zv[None, :]
        max_ap = max(float(np.max(np.abs(diffs_ap))), float(np.max(radii)))
        if max_ap == 0.0:
            dists_ap = np.zeros(C_mat.shape[0], dtype=np.float64)
            ap_scores_scaled = np.zeros(C_mat.shape[0], dtype=np.float64)
        else:
            dists_scaled_ap = np.linalg.norm(diffs_ap / max_ap, axis=1)
            dists_ap = dists_scaled_ap * max_ap
            ap_scores_scaled = dists_scaled_ap - (radii / max_ap)
        ap_order = np.argsort(ap_scores_scaled, kind="mergesort")
        a1, a2 = int(ap_order[0]), int(ap_order[1])
        ap_margin = float((dists_ap[a2] - radii[a2]) - (dists_ap[a1] - radii[a1]))
        r_sum = float(radii[a1] + radii[a2])
        if r_sum > 0.0:
            # Scale-safe centroid separation ratio
            delta_scaled = float(np.linalg.norm((C_mat[a1] - C_mat[a2]) / max_ap))
            ap_sep_ratio = scale_invariant_sep_ratio(
                delta_scaled, float(radii[a1] / max_ap), float(radii[a2] / max_ap)
            )

    return RatioMarginResult(
        ratio=float(ratio),
        top1_index=i1,
        top2_index=i2,
        top1_score=s1,
        top2_score=s2,
        metric=metric,
        apollonius_sep_ratio=ap_sep_ratio,
        apollonius_margin=ap_margin,
    )


def select_max_surprise_subset(
    Z_pool: np.ndarray,
    k: int,
    eps0: float = 1.0,
    Z_initial: Optional[np.ndarray] = None,
    refresh_interval: int = 64,
) -> SubsetSelectionResult:
    """
    Pure-physics greedy D-optimal / maximum-surprise subset selection via exact
    Sherman-Morrison rank-1 precision updates (`CausalBurgShermanMorrison.lean`).

    Starting from ``S_0 = eps0 * I_D`` (or ``eps0 * I_D + Z_initial^T Z_initial``),
    selects at each step ``j = 0, ..., k - 1``:

        i_j = argmax_{i not in S} log(1 + z_i^T P_j z_i),

    and applies the exact rank-1 inverse update ``P_{j+1} = P_j - u_j u_j^T / (1 + q_j)``.
    Candidate quadratic forms ``q_i = z_i^T P_j z_i`` are maintained in O(N D) per step
    via exact Loewner contraction (`shermanMorrison_loewner_contraction`, Theorem 1.5):

        q_{j+1}(z_i) = q_j(z_i) - (z_i^T u_j)^2 / (1 + q_j),

    with periodic exact refresh to limit floating-point drift, giving total time
    O(N D^2 + k (N D + D^2)) and exact Matrix Determinant Lemma telescoping:

        log det(S_0 + Z_S^T Z_S) == log det(S_0) + sum_{j < k} log(1 + q_j)

    (accurate to machine precision when ``S_0 + Z_S^T Z_S`` is well-conditioned; extreme
     condition numbers such as ``eps0 <= 1e-10`` or very large vector norms incur
     standard FP64 rank-1 update rounding error).
    """
    Z = _require_finite_array("Z_pool", Z_pool)
    if Z.ndim != 2:
        raise ValueError(f"Expected 2D Z_pool of shape (N, D), got {Z.shape}")
    N, D = Z.shape
    eps0_v = _require_finite_scalar("eps0", eps0, positive=True)
    k_int = _require_strict_int("k", k, min_val=0, max_val=N)
    refresh = _require_strict_int("refresh_interval", refresh_interval, min_val=1)

    if Z_initial is None:
        P = np.eye(D, dtype=np.float64) / eps0_v
        logdet_init = float(D) * float(np.log(eps0_v))
        q_cache = np.sum(Z * Z, axis=1) / eps0_v
    else:
        Z0 = _require_finite_array("Z_initial", Z_initial)
        if Z0.ndim != 2 or Z0.shape[1] != D:
            raise ValueError(f"Expected Z_initial of shape (N_0, {D}), got {Z0.shape}")
        S0 = eps0_v * np.eye(D, dtype=np.float64) + Z0.T @ Z0
        P, logdet_init = _solve_spd_inverse_and_logdet(S0)
        q_cache = np.maximum(np.sum((Z @ P) * Z, axis=1), 0.0)

    selected = np.empty(k_int, dtype=np.int64)
    gains = np.empty(k_int, dtype=np.float64)
    available = np.ones(N, dtype=bool)

    for j in range(k_int):
        scores = np.where(available, q_cache, -np.inf)
        q_max = float(np.max(scores))
        # Break floating-point ULP ties deterministically by lowest index (hardware/BLAS-independent)
        tol_tie = 1e-12 * max(1.0, abs(q_max))
        i_star = int(np.flatnonzero(available & (q_cache >= q_max - tol_tie))[0])
        z_star = Z[i_star]
        u = P @ z_star
        q_exact = max(float(np.dot(z_star, u)), 0.0)
        denom = 1.0 + q_exact

        selected[j] = i_star
        gains[j] = float(np.log1p(q_exact))
        available[i_star] = False

        P = P - np.outer(u, u) / denom
        P = 0.5 * (P + P.T)

        if (j + 1) % refresh == 0 and (j + 1) < k_int:
            q_cache = np.maximum(np.sum((Z @ P) * Z, axis=1), 0.0)
        else:
            proj = Z @ u
            q_cache = np.maximum(q_cache - (proj * proj) / denom, 0.0)

    total_gain = float(np.sum(gains))
    return SubsetSelectionResult(
        indices=selected,
        gains=gains,
        total_logdet_gain=total_gain,
        final_logdet=logdet_init + total_gain,
        eps0=eps0_v,
    )


class LivingPlatonicManifold:
    """
    Pure-Physics Zero-NN Living Knowledge & Surprise Engine.

    Combines a frozen analytical anchor atlas on (S^{D-1})^{N_0}, an optional
    frozen rigid orthogonal Procrustes compass R_0 in O(d), sub-millisecond zero-drift
    streaming ingestion, and an O(D^2) Sherman-Morrison geometric surprise meter.
    """

    def __init__(
        self,
        dim: int = 128,
        geometry: str = "tikhonov_resolvent",
        eps0: float = 1.0,
        delta: float = 0.5,
        eta: float = 0.05,
        beta: float = 2.0,
        alpha: float = 1.0,
        eps_scale: float = 0.2,
        gamma_mean: float = 0.5,
        train_steps: int = 300,
        query_steps: int = 40,
        dt: float = 0.20,
        tol: float = 1e-4,
        seed: int = 42,
        min_safe_ridge: float = 1e-3,
        min_safe_delta: float = 0.05,
    ) -> None:
        self.dim = _require_strict_int("dim", dim, min_val=2)
        if geometry not in SUPPORTED_GEOMETRIES:
            raise ValueError(
                f"Unknown geometry '{geometry}'; expected one of {SUPPORTED_GEOMETRIES}"
            )
        self.geometry = str(geometry)
        self.eps0 = _require_finite_scalar("eps0", eps0, positive=True)
        self.delta = _require_finite_scalar("delta", delta, positive=True)
        self.eta = _require_finite_scalar("eta", eta, positive=True)
        self.beta = _require_finite_scalar("beta", beta)
        self.alpha = _require_finite_scalar("alpha", alpha, positive=True)
        self.eps_scale = _require_finite_scalar("eps_scale", eps_scale, positive=True)
        self.gamma_mean = _require_finite_scalar("gamma_mean", gamma_mean, nonneg=True)
        self.train_steps = _require_strict_int("train_steps", train_steps, min_val=1)
        self.query_steps = _require_strict_int("query_steps", query_steps, min_val=0)
        self.dt = _require_finite_scalar("dt", dt, positive=True)
        self.tol = _require_finite_scalar("tol", tol, nonneg=True)
        self.seed = _require_strict_int("seed", seed)
        self.min_safe_ridge = _require_finite_scalar("min_safe_ridge", min_safe_ridge, nonneg=True)
        self.min_safe_delta = _require_finite_scalar("min_safe_delta", min_safe_delta, nonneg=True)

        # Fitted state (populated by fit_anchors)
        self._fitted: bool = False
        self._Z_anchors: Optional[np.ndarray] = None
        self._P_op_ro: Optional[np.ndarray] = None
        self._active_rank: int = 0
        self._labels: Optional[List[Any]] = None
        self._nystrom_bath: Optional[NystromBath] = None
        self._burg_bath: Optional[FrozenBurgBath] = None
        self._nematic_bath: Optional[FrozenLoheBath] = None
        self._water_filling: Optional[Dict[str, float]] = None
        self._solver_info: Dict[str, float] = {}
        self._overwhitening_warning: Optional[str] = None
        self._concentration_warning: Optional[str] = None
        self._rank_warning: Optional[str] = None

        # Exact Sherman-Morrison precision state
        self._P_init: Optional[np.ndarray] = None
        self._P_curr: Optional[np.ndarray] = None
        self._logdet_0: float = 0.0
        self._total_logdet_gain: float = 0.0
        self._n_stream_updates: int = 0

        # Optional frozen orthogonal Procrustes compass
        self._compass: Optional[ProcrustesChart] = None

        self._check_conditioning_guards()

    def _check_conditioning_guards(self) -> None:
        """
        Check two distinct spectral conditioning regimes:
          1. Small-ridge over-whitening risk (`eps0`, `eta`, or `eps_scale/dim` tiny),
             qualitatively informed by `IsotropySNRTradeoffLaws` (Module 21), where
             pushing toward total-covariance whitening amplifies noise-subspace variance.
          2. Resolvent spectral-concentration risk (`delta` tiny in `tikhonov_resolvent`),
             where `1 / sqrt(tau - lam)` concentrates energy onto the leading mode and
             collapses participation ratio (the opposite of whitening).
        """
        ow_issues: List[str] = []
        if self.geometry in ("tikhonov_resolvent", "tikhonov_heat_kernel") and self.eta < self.min_safe_ridge:
            ow_issues.append(f"eta={self.eta:.3e} < min_safe_ridge={self.min_safe_ridge:.3e}")
        if self.eps0 < self.min_safe_ridge:
            ow_issues.append(f"eps0={self.eps0:.3e} < min_safe_ridge={self.min_safe_ridge:.3e}")
        if self.geometry == "burg_logdet_lohe" and (self.eps_scale / float(self.dim)) < 1e-6:
            ow_issues.append(f"burg_eps=eps_scale/dim={self.eps_scale / float(self.dim):.3e} < 1e-6")

        if ow_issues:
            msg = (
                "Over-whitening risk detected (" + "; ".join(ow_issues) + "): "
                "informed by IsotropySNRTradeoffLaws (Module 21), excessively small ridge "
                "amplifies low-eigenvalue noise modes and degrades trace SNR."
            )
            self._overwhitening_warning = msg
            warnings.warn(msg, UserWarning, stacklevel=3)
        else:
            self._overwhitening_warning = None

        if self.geometry == "tikhonov_resolvent" and self.delta < self.min_safe_delta:
            cmsg = (
                f"Resolvent spectral-concentration risk detected (delta={self.delta:.3e} < "
                f"min_safe_delta={self.min_safe_delta:.3e}): very small delta = tau - lambda_top "
                f"concentrates weight 1/sqrt(tau - lambda) onto the leading eigenmode and can collapse PR."
            )
            self._concentration_warning = cmsg
            warnings.warn(cmsg, UserWarning, stacklevel=3)
        else:
            self._concentration_warning = None

    def _require_fitted(self) -> None:
        if not self._fitted or self._Z_anchors is None or self._P_curr is None or self._P_init is None:
            raise RuntimeError("LivingPlatonicManifold must be fitted with `fit_anchors(...)` first.")

    @property
    def is_fitted(self) -> bool:
        return self._fitted

    @property
    def has_compass(self) -> bool:
        return self._compass is not None

    @property
    def n_anchors(self) -> int:
        self._require_fitted()
        assert self._Z_anchors is not None
        return int(self._Z_anchors.shape[0])

    @property
    def effective_dim(self) -> int:
        """Ambient column dimension of Z_anchors."""
        self._require_fitted()
        assert self._Z_anchors is not None
        return int(self._Z_anchors.shape[1])

    @property
    def active_rank(self) -> int:
        """Numerical rank / active nonzero-mode count of Z_anchors (<= effective_dim)."""
        self._require_fitted()
        return self._active_rank

    @property
    def Z_anchors(self) -> np.ndarray:
        """Read-only view of the frozen anchor atlas Z_0 in (S^{D-1})^{N_0}."""
        self._require_fitted()
        assert self._Z_anchors is not None
        return self._Z_anchors

    @property
    def P_op(self) -> Optional[np.ndarray]:
        """Read-only view of frozen linear out-of-sample operator P_op for spectral geometries (else None)."""
        self._require_fitted()
        return self._P_op_ro

    @property
    def P_init(self) -> np.ndarray:
        """Read-only view of initial inverse precision P_0 = (eps0 I + Z_0^T Z_0)^{-1}."""
        self._require_fitted()
        assert self._P_init is not None
        return self._P_init

    @property
    def P_current(self) -> np.ndarray:
        """Copy of current streaming inverse precision P_t."""
        self._require_fitted()
        assert self._P_curr is not None
        return self._P_curr.copy()

    @property
    def logdet_0(self) -> float:
        self._require_fitted()
        return self._logdet_0

    @property
    def total_logdet_gain(self) -> float:
        self._require_fitted()
        return self._total_logdet_gain

    @property
    def current_logdet(self) -> float:
        self._require_fitted()
        return self._logdet_0 + self._total_logdet_gain

    @property
    def n_stream_updates(self) -> int:
        self._require_fitted()
        return self._n_stream_updates

    @property
    def water_filling(self) -> Dict[str, float]:
        self._require_fitted()
        assert self._water_filling is not None
        return dict(self._water_filling)

    @property
    def compass(self) -> Optional[ProcrustesChart]:
        return self._compass

    def fit_anchors(
        self,
        K_anchors: np.ndarray,
        labels: Optional[Sequence[Any]] = None,
        *,
        already_normalized: bool = True,
        knn_k: int = 25,
    ) -> "LivingPlatonicManifold":
        """
        Construct the frozen pure-physics anchor atlas Z_0 in (S^{D-1})^{N_0} and
        initialize the exact Sherman-Morrison inverse precision P_0 = (eps0 I + Z_0^T Z_0)^{-1}.
        """
        K = _require_finite_array("K_anchors", K_anchors)
        if K.ndim != 2 or K.shape[0] != K.shape[1] or K.shape[0] < 3:
            raise ValueError(f"Expected square K_anchors (N_0>=3, N_0), got {K.shape}")
        n0 = K.shape[0]
        if labels is not None and len(labels) != n0:
            raise ValueError(f"labels length ({len(labels)}) must match N_0 ({n0})")
        knn_k_int = _require_strict_int("knn_k", knn_k, min_val=1)

        if already_normalized:
            Kt = 0.5 * (K + K.T)
        else:
            Kt, _ = build_sym_knn_coupling(K, n_train=n0, knn_k=knn_k_int)

        wf = water_filling_diagnostics(Kt, dim=self.dim)
        self._water_filling = wf

        self._nystrom_bath = None
        self._P_op_ro = None
        self._burg_bath = None
        self._nematic_bath = None
        self._rank_warning = None

        if self.geometry == "tikhonov_resolvent":
            Z0, nys_bath = solve_tikhonov_resolvent(
                Kt, None, dim=self.dim, delta=self.delta, eta=self.eta
            )
            P_op_ro = np.ascontiguousarray(nys_bath.P_op, dtype=np.float64)
            P_op_ro.setflags(write=False)
            Z_ro_b = np.ascontiguousarray(nys_bath.Z_anc, dtype=np.float64)
            Z_ro_b.setflags(write=False)
            eig_ro = np.ascontiguousarray(nys_bath.eigvals, dtype=np.float64)
            eig_ro.setflags(write=False)
            self._nystrom_bath = NystromBath(Z_anc=Z_ro_b, P_op=P_op_ro, eigvals=eig_ro)
            self._P_op_ro = P_op_ro
            self._solver_info = {"train_pr": participation_ratio(Z0)}
        elif self.geometry == "tikhonov_heat_kernel":
            Z0, nys_bath = solve_tikhonov_heat_kernel(
                Kt, None, dim=self.dim, beta=self.beta, eta=self.eta
            )
            P_op_ro = np.ascontiguousarray(nys_bath.P_op, dtype=np.float64)
            P_op_ro.setflags(write=False)
            Z_ro_b = np.ascontiguousarray(nys_bath.Z_anc, dtype=np.float64)
            Z_ro_b.setflags(write=False)
            eig_ro = np.ascontiguousarray(nys_bath.eigvals, dtype=np.float64)
            eig_ro.setflags(write=False)
            self._nystrom_bath = NystromBath(Z_anc=Z_ro_b, P_op=P_op_ro, eigvals=eig_ro)
            self._P_op_ro = P_op_ro
            self._solver_info = {"train_pr": participation_ratio(Z0)}
        elif self.geometry == "burg_logdet_lohe":
            Z0, burg_bath, info = solve_burg_logdet_lohe(
                Kt,
                None,
                dim=self.dim,
                alpha=self.alpha,
                eps_scale=self.eps_scale,
                gamma_mean=self.gamma_mean,
                steps=self.train_steps,
                query_steps=self.query_steps,
                dt=self.dt,
                tol=self.tol,
                seed=self.seed,
            )
            self._burg_bath = burg_bath
            self._solver_info = dict(info)
        elif self.geometry == "nematic_lohe_auto":
            gamma_auto = max(float(wf["gamma_nys"]), 1.0)
            Z0, nem_bath, info = _solve_nematic_auto_anchors(
                Kt,
                dim=self.dim,
                gamma_nem=gamma_auto,
                gamma_mean=self.gamma_mean,
                steps=self.train_steps,
                dt=self.dt,
                tol=self.tol,
                seed=self.seed,
            )
            self._nematic_bath = nem_bath
            self._solver_info = dict(info)
        else:
            raise ValueError(f"Unsupported geometry: {self.geometry}")

        Z0 = np.ascontiguousarray(Z0, dtype=np.float64)
        Z0.setflags(write=False)
        self._Z_anchors = Z0
        self._labels = list(labels) if labels is not None else None

        # Track actual active rank and warn explicitly when spectral modes are non-positive
        d_eff = Z0.shape[1]
        if self._nystrom_bath is not None:
            pos_mask_tol = (self._nystrom_bath.eigvals > 1e-10) & (np.linalg.norm(Z0, axis=0) > 1e-10)
            self._active_rank = int(np.sum(pos_mask_tol))
            if self._active_rank < d_eff:
                rmsg = (
                    f"Rank-deficient spectral anchor atlas: only {self._active_rank} of "
                    f"{d_eff} requested modes have positive eigenvalues (> 1e-10); "
                    f"{d_eff - self._active_rank} trailing mode(s) are zero or numerically negligible."
                )
                self._rank_warning = rmsg
                warnings.warn(rmsg, UserWarning, stacklevel=2)
        else:
            svals = np.linalg.svd(Z0, compute_uv=False)
            self._active_rank = int(np.sum(svals > 1e-10))

        # Build companion frozen ODE baths on Z_0 so any ODE ingestion mode works cleanly
        C_anc = (Z0.T @ Z0) / float(n0)
        m_anc = Z0.mean(axis=0, keepdims=True)
        if self._burg_bath is None:
            eps_b = self.eps_scale / float(d_eff)
            C_inv, _ = _solve_spd_inverse_and_logdet(C_anc + eps_b * np.eye(d_eff, dtype=np.float64))
            self._burg_bath = FrozenBurgBath(
                Z_anc=Z0,
                C_inv=C_inv,
                m_anc=m_anc,
                alpha=self.alpha,
                eps=eps_b,
                gamma_mean=self.gamma_mean,
            )
        if self._nematic_bath is None:
            gamma_auto = max(float(wf["gamma_nys"]), 1.0)
            self._nematic_bath = FrozenLoheBath(
                Z_anc=Z0,
                C_anc=C_anc,
                m_anc=m_anc,
                gamma_nem=gamma_auto,
                gamma_mean=self.gamma_mean,
            )

        # Initialize exact Sherman-Morrison inverse precision P_0 = (eps0 I + Z_0^T Z_0)^{-1}
        S0 = self.eps0 * np.eye(d_eff, dtype=np.float64) + Z0.T @ Z0
        P0, logdet_0 = _solve_spd_inverse_and_logdet(S0)
        P0.setflags(write=False)
        self._P_init = P0
        self._P_curr = P0.copy()
        self._logdet_0 = logdet_0
        self._total_logdet_gain = 0.0
        self._n_stream_updates = 0
        self._compass = None
        self._fitted = True
        return self

    def reset_surprise_state(self) -> None:
        """Reset streaming precision P_t back to initial anchor precision P_0."""
        self._require_fitted()
        assert self._P_init is not None
        self._P_curr = self._P_init.copy()
        self._total_logdet_gain = 0.0
        self._n_stream_updates = 0

    def attach_compass(
        self,
        H_anchors: np.ndarray,
        d_proj: Optional[int] = None,
        anchor_idx: Optional[np.ndarray] = None,
    ) -> ProcrustesChart:
        """
        Fit a single frozen rigid orthogonal Procrustes compass R_0 in O(d) mapping
        the anchor atlas Z_0 into target representation space H (zero neural adapters).

        Parameters
        ----------
        H_anchors : np.ndarray
            Finite target representations of shape (N_0, d_h), or (len(anchor_idx), d_h)
            when ``anchor_idx`` is provided.
        d_proj : Optional[int]
            Shared projection rank (clamped to min(d_z, d_h, n_pairs - 1)).
        anchor_idx : Optional[np.ndarray]
            Optional subset of anchor indices used to fit the rigid compass.
        """
        self._require_fitted()
        assert self._Z_anchors is not None
        H = _require_finite_array("H_anchors", H_anchors)
        if H.ndim != 2:
            raise ValueError(f"Expected 2D H_anchors, got {H.shape}")
        if d_proj is not None:
            d_proj = _require_strict_int("d_proj", d_proj, min_val=1)

        if anchor_idx is None:
            if H.shape[0] != self.n_anchors:
                raise ValueError(
                    f"H_anchors rows ({H.shape[0]}) must match n_anchors ({self.n_anchors})"
                )
            Z_fit, H_fit = self._Z_anchors, H
        else:
            anc = np.asarray(anchor_idx, dtype=np.int64)
            if anc.ndim != 1 or len(anc) < 2:
                raise ValueError("anchor_idx must be a 1D index array with at least 2 entries")
            Z_fit = self._Z_anchors[anc]
            if H.shape[0] == len(anc):
                H_fit = H
            elif H.shape[0] == self.n_anchors:
                H_fit = H[anc]
            else:
                raise ValueError(
                    f"H_anchors rows ({H.shape[0]}) must match len(anchor_idx) ({len(anc)}) "
                    f"or n_anchors ({self.n_anchors})"
                )

        self._compass = fit_rigid_procrustes(Z_fit, H_fit, d_proj=d_proj)
        return self._compass

    def project_to_compass(self, z: np.ndarray) -> np.ndarray:
        """Project embedding(s) z through the frozen orthogonal compass R_0 without refitting."""
        if self._compass is None:
            raise RuntimeError("No compass attached; call `attach_compass(...)` first.")
        arr = _require_finite_array("z", z)
        single = arr.ndim == 1
        if single:
            arr = arr[None, :]
        out = self._compass.transform_source(arr)
        return out[0] if single else out

    def project_target_to_compass(self, h: np.ndarray) -> np.ndarray:
        """Project external target vector(s) h into the shared compass chart."""
        if self._compass is None:
            raise RuntimeError("No compass attached; call `attach_compass(...)` first.")
        arr = _require_finite_array("h", h)
        single = arr.ndim == 1
        if single:
            arr = arr[None, :]
        out = self._compass.project_target(arr)
        return out[0] if single else out

    def _embed_cross(self, K_cross: np.ndarray, mode: str) -> np.ndarray:
        """Zero-drift row-wise mapping from anchor cross-couplings to S^{D-1}."""
        self._require_fitted()
        if mode not in SUPPORTED_INGEST_MODES:
            raise ValueError(f"Unknown mode '{mode}'; expected one of {SUPPORTED_INGEST_MODES}")
        K = _require_finite_array("K_cross", K_cross)
        single = K.ndim == 1
        if single:
            K = K[None, :]
        if K.ndim != 2 or K.shape[1] != self.n_anchors:
            raise ValueError(
                f"Expected cross-coupling shape (B, {self.n_anchors}) or ({self.n_anchors},), got {K.shape}"
            )

        if mode == "frozen_resolvent":
            if self._nystrom_bath is None:
                raise ValueError(
                    f"mode='frozen_resolvent' requires a closed-form spectral anchor geometry "
                    f"('tikhonov_resolvent' or 'tikhonov_heat_kernel'); fitted geometry is '{self.geometry}'. "
                    f"Use mode='frozen_burg_ode' or mode='frozen_nematic_ode'."
                )
            Z = insert_online_nystrom(K, self._nystrom_bath)
        elif mode == "frozen_burg_ode":
            assert self._burg_bath is not None
            Z = insert_online_burg_lohe(
                K, self._burg_bath, steps=self.query_steps, dt=self.dt, tol=self.tol
            )
        elif mode == "frozen_nematic_ode":
            assert self._nematic_bath is not None
            Z = _insert_nematic_deterministic(
                K, self._nematic_bath, steps=self.query_steps, dt=self.dt, tol=self.tol
            )
        else:
            raise ValueError(f"Unsupported mode: {mode}")

        return Z[0] if single else Z

    def score_surprise(
        self,
        z: np.ndarray,
        *,
        use_initial_precision: bool = False,
    ) -> Union[float, np.ndarray]:
        """
        Read-only Sherman-Morrison geometric surprise I(z) = log(1 + z^T P z) >= 0.
        NEVER mutates the internal precision state P_t.
        """
        self._require_fitted()
        P = self._P_init if use_initial_precision else self._P_curr
        assert P is not None
        arr = _require_finite_array("z", z)
        single = arr.ndim == 1
        if single:
            arr = arr[None, :]
        if arr.ndim != 2 or arr.shape[1] != self.effective_dim:
            raise ValueError(
                f"Expected vector(s) of dimension {self.effective_dim}, got shape {arr.shape}"
            )
        U = arr @ P
        q = np.maximum(np.sum(arr * U, axis=1), 0.0)
        gains = np.log1p(q)
        return float(gains[0]) if single else gains

    def ingest(
        self,
        k_cross: np.ndarray,
        mode: str = "frozen_resolvent",
        update_surprise_state: bool = True,
        label: Optional[Any] = None,
    ) -> IngestRecord:
        """
        Stream a single item into the frozen manifold (0.0 anchor drift) and compute
        its exact Sherman-Morrison geometric surprise I_t = log(1 + z_t^T P_{t-1} z_t).
        """
        self._require_fitted()
        assert self._P_curr is not None
        k_arr = _require_finite_array("k_cross", k_cross)
        if k_arr.ndim != 1:
            raise ValueError(f"ingest expects a 1D vector of length {self.n_anchors}; use ingest_batch for 2D.")
        z = self._embed_cross(k_arr, mode=mode)
        is_iso = bool(float(np.linalg.norm(z)) <= 1e-12)
        u = self._P_curr @ z
        q = max(float(np.dot(z, u)), 0.0)
        surprise = float(np.log1p(q))

        if update_surprise_state:
            denom = 1.0 + q
            P_next = self._P_curr - np.outer(u, u) / denom
            self._P_curr = 0.5 * (P_next + P_next.T)
            self._total_logdet_gain += surprise
            self._n_stream_updates += 1

        compass_proj = self.project_to_compass(z) if self._compass is not None else None
        return IngestRecord(
            embedding=z,
            quadratic_form=q,
            surprise=surprise,
            compass_projection=compass_proj,
            state_updated=bool(update_surprise_state),
            step_index=self._n_stream_updates,
            is_isolated=is_iso,
            label=label,
        )

    def ingest_batch(
        self,
        K_cross: np.ndarray,
        mode: str = "frozen_resolvent",
        update_surprise_state: bool = True,
        labels: Optional[Sequence[Any]] = None,
    ) -> BatchIngestResult:
        """
        Stream a batch of B items into the frozen manifold.

        Embeddings are computed strictly row-wise (0.0 anchor drift and exact 0.0
        inter-query drift under batch perturbation or reordering; note single-item
        `ingest()` vs. `ingest_batch()` embeddings can differ by <= 1e-15 from BLAS
        GEMV vs. GEMM summation order). When ``update_surprise_state=True``,
        Sherman-Morrison precision updates are applied strictly causally in row order
        0, ..., B-1 so item t's surprise depends ONLY on the anchor atlas and prior
        stream items < t.
        """
        self._require_fitted()
        assert self._P_curr is not None
        K_arr = _require_finite_array("K_cross", K_cross)
        if K_arr.ndim != 2:
            raise ValueError(f"ingest_batch expects 2D array (B, {self.n_anchors}), got {K_arr.shape}")
        B = K_arr.shape[0]
        if labels is not None and len(labels) != B:
            raise ValueError(f"labels length ({len(labels)}) must match batch size ({B})")

        Z = self._embed_cross(K_arr, mode=mode)
        iso_mask = np.linalg.norm(Z, axis=1) <= 1e-12
        qs = np.empty(B, dtype=np.float64)
        surprises = np.empty(B, dtype=np.float64)

        if update_surprise_state:
            P = self._P_curr
            for t in range(B):
                zt = Z[t]
                u = P @ zt
                q = max(float(np.dot(zt, u)), 0.0)
                inc = float(np.log1p(q))
                qs[t] = q
                surprises[t] = inc
                P = P - np.outer(u, u) / (1.0 + q)
                P = 0.5 * (P + P.T)
            self._P_curr = P
            self._total_logdet_gain += float(np.sum(surprises))
            self._n_stream_updates += B
        else:
            U = Z @ self._P_curr
            qs[:] = np.maximum(np.sum(Z * U, axis=1), 0.0)
            surprises[:] = np.log1p(qs)

        compass_projs = self.project_to_compass(Z) if self._compass is not None else None
        return BatchIngestResult(
            embeddings=Z,
            quadratic_forms=qs,
            surprises=surprises,
            compass_projections=compass_projs,
            total_surprise=float(np.sum(surprises)),
            mode=mode,
            isolated_mask=iso_mask,
        )

    def select_max_surprise_anchors(
        self,
        k: int,
        eps0: Optional[float] = None,
    ) -> SubsetSelectionResult:
        """Select k D-optimal / maximum-surprise anchors from Z_anchors via Sherman-Morrison."""
        self._require_fitted()
        assert self._Z_anchors is not None
        return select_max_surprise_subset(
            self._Z_anchors,
            k=k,
            eps0=self.eps0 if eps0 is None else float(eps0),
        )

    def verify_precision_invariants(
        self,
        Z_stream: Optional[np.ndarray] = None,
    ) -> Dict[str, float]:
        """
        Independently verify Matrix Determinant Lemma telescoping and inverse fidelity
        against direct dense Gram matrix construction S_T = eps0 I + Z_0^T Z_0 + Z_stream^T Z_stream.
        """
        self._require_fitted()
        assert self._Z_anchors is not None and self._P_curr is not None
        d_eff = self.effective_dim
        S = self.eps0 * np.eye(d_eff, dtype=np.float64) + self._Z_anchors.T @ self._Z_anchors
        if Z_stream is not None:
            Zs = _require_finite_array("Z_stream", Z_stream)
            if Zs.ndim == 1:
                Zs = Zs[None, :]
            if Zs.shape[0] > 0:
                S = S + Zs.T @ Zs
        sign, ld_direct = np.linalg.slogdet(S)
        assert sign > 0, "Gram precision matrix S must be strictly positive definite."
        inv_err = float(np.linalg.norm(S @ self._P_curr - np.eye(d_eff, dtype=np.float64), ord="fro"))
        ld_err = abs(float(ld_direct) - self.current_logdet)
        return {
            "logdet_direct": float(ld_direct),
            "logdet_telescoped": self.current_logdet,
            "logdet_abs_error": ld_err,
            "inverse_fro_error": inv_err,
        }

    def diagnostics(self) -> Dict[str, Any]:
        """Return structured engine diagnostics."""
        self._require_fitted()
        return {
            "geometry": self.geometry,
            "n_anchors": self.n_anchors,
            "effective_dim": self.effective_dim,
            "active_rank": self.active_rank,
            "eps0": self.eps0,
            "water_filling": self.water_filling,
            "solver_info": dict(self._solver_info),
            "has_compass": self.has_compass,
            "n_stream_updates": self._n_stream_updates,
            "logdet_0": self._logdet_0,
            "total_logdet_gain": self._total_logdet_gain,
            "current_logdet": self.current_logdet,
            "overwhitening_warning": self._overwhitening_warning,
            "concentration_warning": self._concentration_warning,
            "rank_warning": self._rank_warning,
        }
