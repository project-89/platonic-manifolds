"""
Pure-Physics Active Geometric & Multi-Channel Sensory Reader (`zero_nn.active_geometric_reader`).

Core Philosophy:
  "No AI, No Neural Networks — All Physics, Math & Geometry — Always a Living Lattice (dK/dt != 0)."

Formal Grounding (Lean 4 — `wt-organism-bridge/lean/`):
  1. Direct Physical Inverse (`AnchorRecovery.lean:14-73`, `anchor_component`, `recover_anchor`,
     `lateral_erases_direct`, `anchor_stability`):
       Under ZeroNN's direct external input law
         `F_ext(z, q) = beta_in * max(<z, q>, 0)^2 * (q - <z, q> z)`,
       for any positively illuminated unit site (`a = <z, q> > 0`), `beta_in > 0`, and nonzero
       tangent motion, normalizing the direct response to unit direction `d` satisfies
         `u = q - <d, q> d = a * z  ==>  z = unit(q - <d, q> d)`.
       For any measured unit direction `d'` with `||u'|| = ||q - <d', q> d'|| > 0`, Lean certifies
         `||unit(u') - z|| <= 4 * ||d' - d_exact|| / ||u'||`.
       Sites that are dark (`<d', q> <= 0`), weak-norm (`||Delta|| < response_norm_floor`), or
       ill-conditioned (`||u'|| < denom_floor`) abstain cleanly rather than emitting unstable estimates.
  2. Strict Pre-Onset Causality (`HistoryAddress.lean:33-38`, `prior_signal_causal`):
       Any history channel supplied to a pre-onset `HistoryAddress` prior MUST depend strictly on
       observations fixed before the incoming cue (`i < t`): either (a) a pre-onset active read
       using a fixed cue-independent probe bank, or (b) cached passive per-site observations from
       strictly earlier streamed tokens (`i < t`). Cue-conditioned post-onset reads (`q_new` at tick `t`)
       are explicitly tagged `is_pre_onset_causal = False` and rejected fail-closed by
       `build_history_address_prior(...)`.
  3. Matrix Gate (`Mgate`) Selectivity & Chiral-A vs Symmetric-K Channels (from `v15`):
       - Retains individual per-site direct and lateral responses BEFORE pooling (preserving spatial
         identity lost by bivector pooling alone).
       - Uses `Mgate` (`matrix_gate_open`) rather than `Cgate` as the selective living-lattice
         perturbation gate (preventing static `dK/dt = 0` norm-matched leaks found in `v15`).
       - Exposes an explicit organ-level readout of chiral lag (`A`) vs symmetric (`K`) channels,
         strictly labeled `observability_tier = "internal_coupling_channel"` so external
         displacement-only sensing and internal organ inspection are never conflated.

Runtime Purity Guarantees:
  - Python stdlib + NumPy ONLY (ZERO `scipy`, ZERO ML/DL libraries, ZERO `pickle`).
  - ZERO bare `assert` statements (identical fail-closed behavior under `python3` and `python3 -O`).
  - ZERO `argmax` / `argsort` / `sort` inside the continuous geometric inverse (smooth
    Lean-stability precision weighting `(||Delta|| * ||u||)^p`).
  - Strictly read-only on parent sensors (`0`-bit parent state mutation verified by `state_digest()`).
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any, Mapping, Optional, Sequence

import numpy as np

from zero_nn.living_perturbation_sensor import (
    LivingZeroNNPerturbationSensor,
    sphere_log_map,
)

__all__ = [
    "ActiveReaderConfig",
    "DirectAnchorInversionResult",
    "PassivePerSiteReadout",
    "ActiveGeometricReadout",
    "CouplingChannelReadout",
    "CandidateRankingResult",
    "HistoryAddressPriorPacket",
    "ActiveGeometricVisitReader",
    "build_standard_probe_bank",
    "invert_direct_anchor_single",
    "invert_direct_anchors",
    "verify_anchor_recovery_lean_bound",
    "read_passive_per_site",
    "read_passive_cached_stream",
    "read_active_geometric",
    "read_coupling_channels",
    "align_cloud_via_calibration_axes",
    "masked_cloud_cosine",
    "rank_candidate_visits",
    "build_history_address_prior",
]

_EPS: float = 1e-12


# ---------------------------------------------------------------------------
# Fail-Closed Validation Helpers (Zero Bare `assert`, Identical Under `-O`)
# ---------------------------------------------------------------------------


def _require(cond: bool, msg: str) -> None:
    if not bool(cond):
        raise ValueError(msg)


def _check_bool(val: Any, name: str) -> bool:
    if not isinstance(val, (bool, np.bool_)):
        raise TypeError(f"{name} must be bool, got {type(val).__name__}")
    return bool(val)


def _check_int(val: Any, name: str, *, lo: int, hi: int) -> int:
    if isinstance(val, (bool, np.bool_)) or not isinstance(val, (int, np.integer)):
        raise TypeError(f"{name} must be int, got {type(val).__name__}")
    iv = int(val)
    if iv < lo or iv > hi:
        raise ValueError(f"{name}={iv} out of bounds [{lo}, {hi}]")
    return iv


def _check_float(val: Any, name: str, *, lo: float, hi: float) -> float:
    if isinstance(val, (bool, np.bool_)) or not isinstance(val, (int, float, np.integer, np.floating)):
        raise TypeError(f"{name} must be real scalar, got {type(val).__name__}")
    fv = float(val)
    if not math.isfinite(fv) or fv < lo or fv > hi:
        raise ValueError(f"{name}={fv} out of finite bounds [{lo}, {hi}]")
    return fv


def _check_f64_array(
    arr: Any,
    name: str,
    *,
    ndim: int,
    allow_zero: bool = True,
) -> np.ndarray:
    a = np.asarray(arr, dtype=np.float64)
    if a.ndim != ndim:
        raise ValueError(f"{name} must have ndim={ndim}, got shape={a.shape}")
    if a.size == 0:
        raise ValueError(f"{name} must be non-empty")
    if not bool(np.all(np.isfinite(a))):
        raise ValueError(f"{name} contains NaN or Inf")
    if not allow_zero and float(np.linalg.norm(a)) <= _EPS:
        raise ValueError(f"{name} must be non-zero")
    return a


def _unit_vec(v: np.ndarray, eps: float = _EPS) -> np.ndarray:
    arr = np.asarray(v, dtype=np.float64).ravel()
    _require(bool(np.all(np.isfinite(arr))), "Vector contains NaN or Inf")
    n = float(np.linalg.norm(arr))
    _require(math.isfinite(n), "Vector norm overflowed float64")
    return (arr / n) if n > eps else np.zeros_like(arr)


def _unit_rows_checked(arr: Any, name: str) -> np.ndarray:
    a = _check_f64_array(arr, name, ndim=2, allow_zero=False)
    norms = np.linalg.norm(a, axis=1, keepdims=True)
    _require(bool(np.all(np.isfinite(norms))), f"{name} contains non-finite row norm")
    min_n = float(np.min(norms))
    _require(min_n > _EPS, f"{name} contains zero or near-zero row (min norm={min_n:.3e})")
    return a / norms


# ---------------------------------------------------------------------------
# Configuration & Typed Readout Containers
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class ActiveReaderConfig:
    """Configuration for pure-physics passive, active, and uncertainty-gated readers."""

    probe_dt: float = 0.1
    extrap_fine_dt: float = 0.05
    n_passive_lateral_steps: int = 12
    response_norm_floor: float = 1e-4
    denom_floor: float = 0.05
    direct_alignment_floor: float = 1e-4
    rel_precision_floor: float = 0.40
    fusion_power: float = 6.0
    site_consensus_min: float = 0.50
    min_valid_site_fraction: float = 0.50
    hybrid_min_valid_site_fraction: float = 0.25
    hybrid_margin_threshold: float = 0.015
    decision_margin_floor: float = 1e-4
    direct_channel_weight: float = 1.0
    lateral_channel_weight: float = 1.0
    use_mgate_selectivity: bool = True

    def __post_init__(self) -> None:
        _check_float(self.probe_dt, "probe_dt", lo=1e-4, hi=0.5)
        _check_float(self.extrap_fine_dt, "extrap_fine_dt", lo=1e-4, hi=0.5)
        _require(self.extrap_fine_dt < self.probe_dt, "extrap_fine_dt must be strictly smaller than probe_dt")
        _check_int(self.n_passive_lateral_steps, "n_passive_lateral_steps", lo=1, hi=2000)
        _check_float(self.response_norm_floor, "response_norm_floor", lo=1e-12, hi=1.0)
        _check_float(self.denom_floor, "denom_floor", lo=1e-6, hi=0.95)
        _check_float(self.direct_alignment_floor, "direct_alignment_floor", lo=1e-12, hi=0.95)
        _check_float(self.rel_precision_floor, "rel_precision_floor", lo=0.0, hi=0.99)
        _check_float(self.fusion_power, "fusion_power", lo=0.5, hi=16.0)
        _check_float(self.site_consensus_min, "site_consensus_min", lo=0.0, hi=1.0)
        _check_float(self.min_valid_site_fraction, "min_valid_site_fraction", lo=0.0, hi=1.0)
        _check_float(self.hybrid_min_valid_site_fraction, "hybrid_min_valid_site_fraction", lo=0.0, hi=1.0)
        _check_float(self.hybrid_margin_threshold, "hybrid_margin_threshold", lo=0.0, hi=2.0)
        _check_float(self.decision_margin_floor, "decision_margin_floor", lo=0.0, hi=1.0)
        _check_float(self.direct_channel_weight, "direct_channel_weight", lo=0.0, hi=10.0)
        _check_float(self.lateral_channel_weight, "lateral_channel_weight", lo=0.0, hi=10.0)
        _check_bool(self.use_mgate_selectivity, "use_mgate_selectivity")


@dataclass(frozen=True)
class DirectAnchorInversionResult:
    """Pure geometric inverse of site anchors from probe directions and measured displacements."""

    Z_hat: np.ndarray
    gram_hat: np.ndarray
    valid_site_mask: np.ndarray
    valid_site_fraction: float
    abstained: bool
    abstain_reason: str
    site_response_norms: np.ndarray
    site_denom_norms: np.ndarray
    site_stability_factors: np.ndarray
    site_consensus_coherence: np.ndarray
    site_used_probe_counts: np.ndarray
    mean_stability_factor: Optional[float]
    max_stability_factor: Optional[float]


@dataclass(frozen=True)
class PassivePerSiteReadout:
    """Per-site direct + lateral sensory readout preserving site identity before pooling."""

    direct_displacement: np.ndarray
    direct_tangent_component: np.ndarray
    lateral_site_integral: np.ndarray
    direct_plus_lateral_sites: np.ndarray
    partial_anchor_inversion: DirectAnchorInversionResult
    pooled_bivector: np.ndarray
    matrix_gate_open: bool
    cue_response_gate_open: bool
    burg_familiarity: float
    responsive_site_count: int
    abstained: bool
    abstain_reason: str
    simulated_steps: int
    step_caps_observed: int
    causal_regime: str
    is_pre_onset_causal: bool
    observability_tier: str


@dataclass(frozen=True)
class ActiveGeometricReadout:
    """Pre-onset active geometric anchor cloud read from fixed cue-independent probes."""

    inversion: DirectAnchorInversionResult
    probe_bank: np.ndarray
    method: str
    probe_dt: float
    n_repeats: int
    simulated_steps: int
    step_caps_observed: int
    causal_regime: str
    is_pre_onset_causal: bool
    observability_tier: str


@dataclass(frozen=True)
class CouplingChannelReadout:
    """Explicit organ-level separation of chiral lag (`A`) vs symmetric (`K`) living channels."""

    chiral_A_field: np.ndarray
    sym_K_field: np.ndarray
    chiral_A_matrix: np.ndarray
    sym_K_matrix: np.ndarray
    chiral_fraction: float
    a_frob: float
    k_frob: float
    simulated_steps: int
    causal_regime: str
    is_pre_onset_causal: bool
    observability_tier: str


@dataclass(frozen=True)
class CandidateRankingResult:
    """Visit/donor selection result with explicit rival margin, abstention, and step-cost accounting."""

    selected_visit_id: Optional[str]
    abstained: bool
    abstain_reason: str
    scores_by_visit_id: dict[str, float]
    top_score: float
    strongest_rival_id: Optional[str]
    strongest_rival_score: float
    margin_over_rival: float
    escalated_to_active: bool
    simulated_steps: int
    causal_regime: str
    is_pre_onset_causal: bool
    observability_tier: str


@dataclass(frozen=True)
class HistoryAddressPriorPacket:
    """Verified strictly pre-onset history representation eligible for `HistoryAddress.lean`."""

    feature_array: np.ndarray
    valid_site_mask: Optional[np.ndarray]
    abstained: bool
    abstain_reason: str
    simulated_steps: int
    source_kind: str
    causal_regime: str
    observability_tier: str
    label: Optional[str] = None


# ---------------------------------------------------------------------------
# Pure Geometric Inverse Primitives (`AnchorRecovery.lean`)
# ---------------------------------------------------------------------------


def build_standard_probe_bank(
    dim: int,
    *,
    frame: Optional[Sequence[Sequence[float]] | np.ndarray] = None,
) -> np.ndarray:
    """
    Build the fixed cue-independent `(2*dim + 2, dim)` unit probe bank:
    the signed coordinate axes `{+e_k, -e_k}` and signed diagonal `{+1/sqrt(D), -1/sqrt(D)}`.
    If an orthogonal `frame` (`Q in O(D)`, `det(Q) = +/-1`) is provided, returns `probes @ Q.T`.
    """
    d = _check_int(dim, "dim", lo=2, hi=4096)
    eye = np.eye(d, dtype=np.float64)
    diag = np.full((1, d), 1.0 / math.sqrt(float(d)), dtype=np.float64)
    pos = np.vstack([eye, diag])
    probes = np.vstack([pos, -pos])
    if frame is not None:
        qm = _check_f64_array(frame, "frame", ndim=2, allow_zero=False)
        _require(qm.shape == (d, d), f"frame shape {qm.shape} != ({d}, {d})")
        orth_err = float(np.linalg.norm(qm.T @ qm - np.eye(d), ord="fro"))
        _require(orth_err <= 1e-8, f"frame must be orthogonal, got ||Q^T Q - I||_F = {orth_err:.3e}")
        probes = _unit_rows_checked(probes @ qm.T, "rotated_probes")
    return np.ascontiguousarray(probes, dtype=np.float64)


def invert_direct_anchor_single(
    q: Sequence[float] | np.ndarray,
    displacement: Sequence[float] | np.ndarray,
    *,
    denom_floor: float = 0.05,
    response_norm_floor: float = 1e-4,
    direct_alignment_floor: float = 1e-4,
) -> dict[str, Any]:
    """
    Exact single-site, single-probe inverse from `AnchorRecovery.lean:14-73`:
      Given known unit probe `q` and measured displacement `Delta = z_drv(h) - z_quiet(h)`:
        1. Guard weak-norm / dark site: `||Delta|| >= response_norm_floor`.
        2. Normalize `d = Delta / ||Delta||` and guard positive direct illumination `<d, q> >= direct_alignment_floor`.
        3. Project probe off movement: `u = q - <d, q> d`.
        4. Guard `anchor_stability` denominator: `||u|| >= denom_floor` (stability factor `4 / ||u||`).
        5. Return `z_hat = u / ||u||`.
    """
    qv = _unit_vec(_check_f64_array(q, "q", ndim=1, allow_zero=False))
    dv = _check_f64_array(displacement, "displacement", ndim=1, allow_zero=True)
    _require(qv.shape == dv.shape, f"Shape mismatch: q={qv.shape}, displacement={dv.shape}")
    d_fl = _check_float(denom_floor, "denom_floor", lo=1e-6, hi=0.95)
    r_fl = _check_float(response_norm_floor, "response_norm_floor", lo=1e-12, hi=1.0)
    a_fl = _check_float(direct_alignment_floor, "direct_alignment_floor", lo=1e-12, hi=0.95)

    resp_norm = float(np.linalg.norm(dv))
    if resp_norm < r_fl:
        return {
            "valid": False,
            "abstain_reason": "WEAK_OR_DARK_RESPONSE",
            "z_hat": np.zeros_like(qv),
            "response_norm": resp_norm,
            "direct_alignment": 0.0,
            "denom_norm": 0.0,
            "stability_factor": float("inf"),
        }

    d_hat = dv / resp_norm
    dq = float(np.dot(d_hat, qv))
    if dq < a_fl:
        return {
            "valid": False,
            "abstain_reason": "NONPOSITIVE_DIRECT_ILLUMINATION",
            "z_hat": np.zeros_like(qv),
            "response_norm": resp_norm,
            "direct_alignment": dq,
            "denom_norm": 0.0,
            "stability_factor": float("inf"),
        }

    u = qv - dq * d_hat
    u_norm = float(np.linalg.norm(u))
    if u_norm < d_fl:
        return {
            "valid": False,
            "abstain_reason": "SMALL_DENOMINATOR_UNSTABLE",
            "z_hat": np.zeros_like(qv),
            "response_norm": resp_norm,
            "direct_alignment": dq,
            "denom_norm": u_norm,
            "stability_factor": float("inf"),
        }

    z_hat = u / u_norm
    return {
        "valid": True,
        "abstain_reason": "",
        "z_hat": z_hat,
        "response_norm": resp_norm,
        "direct_alignment": dq,
        "denom_norm": u_norm,
        "stability_factor": float(4.0 / u_norm),
    }


def invert_direct_anchors(
    probes: Sequence[Sequence[float]] | np.ndarray,
    displacements: Sequence[Sequence[Sequence[float]]] | np.ndarray,
    *,
    config: Optional[ActiveReaderConfig] = None,
    probe_weights: Optional[Sequence[float] | np.ndarray] = None,
) -> DirectAnchorInversionResult:
    """
    Pure multi-probe continuous geometric anchor cloud inverse (`AnchorRecovery.lean`).
    Takes ONLY known probe unit vectors `(M, D)` and measured site displacements `(M, N, D)`
    — zero access to pre-probe `Z`, `K`, `A`, endogenous field, or absolute coordinates.

    Uses smooth Lean-stability precision weighting `w_{m,i} = alpha_m * (||Delta_{m,i}|| * ||u_{m,i}||)^p`
    (zero `argmax`, strictly `O(D)` + `det(Q) = -1` covariant when probes transform covariantly).
    """
    cfg = ActiveReaderConfig() if config is None else config
    P = _unit_rows_checked(probes, "probes")
    D_arr = _check_f64_array(displacements, "displacements", ndim=3, allow_zero=True)
    m_probes, d_dim = P.shape
    _require(
        D_arr.shape[0] == m_probes and D_arr.shape[2] == d_dim,
        f"displacements shape {D_arr.shape} incompatible with probes {P.shape}",
    )
    n_sites = int(D_arr.shape[1])

    if probe_weights is not None:
        pw = _check_f64_array(probe_weights, "probe_weights", ndim=1, allow_zero=False)
        _require(pw.shape == (m_probes,), f"probe_weights shape {pw.shape} != ({m_probes},)")
        _require(bool(np.all(pw >= 0.0)), "probe_weights must be non-negative")
    else:
        pw = np.ones(m_probes, dtype=np.float64)

    # Vectorized single-probe inversions over (M, N, D)
    resp_norms = np.linalg.norm(D_arr, axis=2)  # (M, N)
    safe_norms = np.where(resp_norms > _EPS, resp_norms, 1.0)
    d_hat = np.where(resp_norms[:, :, None] > _EPS, D_arr / safe_norms[:, :, None], 0.0)  # (M, N, D)
    dq = np.einsum("mnd,md->mn", d_hat, P)  # (M, N)
    u = P[:, None, :] - dq[:, :, None] * d_hat  # (M, N, D)
    u_norms = np.linalg.norm(u, axis=2)  # (M, N)

    valid_pair = (
        (resp_norms >= float(cfg.response_norm_floor))
        & (dq >= float(cfg.direct_alignment_floor))
        & (u_norms >= float(cfg.denom_floor))
        & (pw[:, None] > 0.0)
    )
    safe_u = np.where(u_norms > _EPS, u_norms, 1.0)
    z_cand = np.where(valid_pair[:, :, None], u / safe_u[:, :, None], 0.0)  # (M, N, D)

    # Smooth scale-free Lean-stability precision weight: (precision / site_max_prec)^p
    # with per-site relative floor rejecting dark/weak noise probes (zero underflow, zero argmax, O(D) covariant!)
    precision = np.where(valid_pair, resp_norms * u_norms, 0.0)
    site_max_prec = np.max(precision, axis=0, keepdims=True)  # (1, N)
    rel_floor = float(cfg.rel_precision_floor) * site_max_prec
    valid_pair = valid_pair & (precision >= rel_floor) & (site_max_prec > 0.0)
    prec_normed = np.where(valid_pair, precision / np.where(site_max_prec > 0.0, site_max_prec, 1.0), 0.0)
    w_raw = np.where(valid_pair, pw[:, None] * np.power(prec_normed, float(cfg.fusion_power)), 0.0)  # (M, N)
    w_sum = np.sum(w_raw, axis=0)  # (N,)
    used_counts = np.sum(valid_pair, axis=0).astype(np.int64)  # (N,)

    z_weighted = np.einsum("mn,mnd->nd", w_raw, z_cand)  # (N, D)
    z_weighted_norm = np.linalg.norm(z_weighted, axis=1)  # (N,)
    consensus = np.where(w_sum > 0.0, z_weighted_norm / np.where(w_sum > 0.0, w_sum, 1.0), 0.0)

    site_valid = (used_counts >= 1) & (w_sum > 0.0) & (consensus >= float(cfg.site_consensus_min)) & (z_weighted_norm > _EPS)
    Z_hat = np.zeros((n_sites, d_dim), dtype=np.float64)
    if bool(np.any(site_valid)):
        Z_hat[site_valid] = z_weighted[site_valid] / z_weighted_norm[site_valid, None]

    # Weighted diagnostic norms & stability factors (4 / ||u||)
    denom_eff = np.where(w_sum > 0.0, np.sum(w_raw * u_norms, axis=0) / np.where(w_sum > 0.0, w_sum, 1.0), 0.0)
    resp_eff = np.where(w_sum > 0.0, np.sum(w_raw * resp_norms, axis=0) / np.where(w_sum > 0.0, w_sum, 1.0), 0.0)
    stab_pair = np.where(valid_pair, 4.0 / np.where(valid_pair, u_norms, 1.0), 0.0)
    stab_eff = np.where(
        site_valid,
        np.sum(w_raw * stab_pair, axis=0) / np.where(site_valid, w_sum, 1.0),
        float("inf"),
    )

    valid_frac = float(np.mean(site_valid))
    if valid_frac < float(cfg.min_valid_site_fraction):
        abstained = True
        abstain_reason = "INSUFFICIENT_VALID_SITES"
    else:
        abstained = False
        abstain_reason = ""

    if bool(np.any(site_valid)):
        mean_stab: Optional[float] = float(np.mean(stab_eff[site_valid]))
        max_stab: Optional[float] = float(np.max(stab_eff[site_valid]))
    else:
        mean_stab = None
        max_stab = None

    gram_hat = Z_hat @ Z_hat.T
    return DirectAnchorInversionResult(
        Z_hat=np.ascontiguousarray(Z_hat, dtype=np.float64),
        gram_hat=np.ascontiguousarray(gram_hat, dtype=np.float64),
        valid_site_mask=site_valid.copy(),
        valid_site_fraction=valid_frac,
        abstained=abstained,
        abstain_reason=abstain_reason,
        site_response_norms=resp_eff.astype(np.float64),
        site_denom_norms=denom_eff.astype(np.float64),
        site_stability_factors=stab_eff.astype(np.float64),
        site_consensus_coherence=consensus.astype(np.float64),
        site_used_probe_counts=used_counts,
        mean_stability_factor=mean_stab,
        max_stability_factor=max_stab,
    )


def verify_anchor_recovery_lean_bound(
    z_true: Sequence[Sequence[float]] | np.ndarray,
    probes: Sequence[Sequence[float]] | np.ndarray,
    displacements_obs: Sequence[Sequence[Sequence[float]]] | np.ndarray,
    *,
    config: Optional[ActiveReaderConfig] = None,
) -> dict[str, Any]:
    """
    Verify `AnchorRecovery.lean:44-73` (`anchor_stability`) on every non-abstained `(probe, site)` pair:
      `||unit(tangent d' q) - z_true|| <= 4 * ||d' - unit(tangent z_true q)|| / ||tangent d' q||`.
    Strictly checks positively illuminated exact pairs (`<z_true, q> > 0` and `||tangent z_true q|| > 1e-12`).
    """
    cfg = ActiveReaderConfig() if config is None else config
    Z = _unit_rows_checked(z_true, "z_true")
    P = _unit_rows_checked(probes, "probes")
    D_obs = _check_f64_array(displacements_obs, "displacements_obs", ndim=3, allow_zero=True)
    m_probes, d_dim = P.shape
    n_sites = Z.shape[0]
    _require(Z.shape[1] == d_dim and D_obs.shape == (m_probes, n_sites, d_dim), "Shape mismatch in Lean bound audit")

    n_checked = 0
    n_satisfied = 0
    max_lhs = 0.0
    max_rhs = 0.0
    max_violation = 0.0
    for m in range(m_probes):
        q = P[m]
        for i in range(n_sites):
            z = Z[i]
            a_true = float(np.dot(z, q))
            t_exact = q - a_true * z
            t_norm = float(np.linalg.norm(t_exact))
            if a_true <= 1e-12 or t_norm <= 1e-12:
                continue
            inv = invert_direct_anchor_single(
                q,
                D_obs[m, i],
                denom_floor=cfg.denom_floor,
                response_norm_floor=cfg.response_norm_floor,
                direct_alignment_floor=cfg.direct_alignment_floor,
            )
            if not inv["valid"]:
                continue
            e_exact = t_exact / t_norm
            d_obs = D_obs[m, i] / inv["response_norm"]
            lhs = float(np.linalg.norm(inv["z_hat"] - z))
            rhs = float(4.0 * float(np.linalg.norm(d_obs - e_exact)) / inv["denom_norm"])
            n_checked += 1
            if lhs <= rhs + 1e-12:
                n_satisfied += 1
            max_lhs = max(max_lhs, lhs)
            max_rhs = max(max_rhs, rhs)
            max_violation = max(max_violation, max(0.0, lhs - rhs))

    return {
        "n_pairs_checked": int(n_checked),
        "n_pairs_satisfied": int(n_satisfied),
        "all_satisfied": bool(n_checked > 0 and n_satisfied == n_checked),
        "max_anchor_err_lhs": float(max_lhs),
        "max_lean_bound_rhs": float(max_rhs),
        "max_violation": float(max_violation),
    }


# ---------------------------------------------------------------------------
# Read-Only Living Sensor Observation Primitives (`0`-Bit Parent Mutation)
# ---------------------------------------------------------------------------


def _observe_noisy_endpoints(
    Z_true: np.ndarray,
    sigma: float,
    rng: Optional[np.random.Generator],
) -> np.ndarray:
    """Apply additive Gaussian coordinate observation noise using a caller-owned shared RNG."""
    if sigma <= 0.0:
        return Z_true.copy()
    _require(rng is not None, "Internal error: shared noise_rng must be initialized when sigma > 0")
    return Z_true + float(sigma) * rng.standard_normal(Z_true.shape)


def _observe_probe_bank_once(
    sensor: LivingZeroNNPerturbationSensor,
    probes: np.ndarray,
    *,
    dt: float,
    measurement_noise_std: float = 0.0,
    noise_rng: Optional[np.random.Generator] = None,
) -> tuple[np.ndarray, int, int]:
    """
    Execute one read-only single-step sweep over `probes` plus ONE shared quiet clone at step `dt`.
    Always preserves the sensor's live coupling evolution (`update_couplings=True`).
    Returns `(displacements (M, N, D), simulated_steps, step_caps)`.
    """
    quiet = sensor.clone()
    q_info = quiet.stream_step(None, dt=dt, update_p_hist=False, update_couplings=True)
    total_caps = int(q_info["step_caps"])
    z_quiet_obs = _observe_noisy_endpoints(quiet.Z, measurement_noise_std, noise_rng)

    deltas = np.empty((probes.shape[0], sensor.N, sensor.D), dtype=np.float64)
    for m in range(probes.shape[0]):
        drv = sensor.clone()
        d_info = drv.stream_step(probes[m], dt=dt, update_p_hist=False, update_couplings=True)
        total_caps += int(d_info["step_caps"])
        z_drv_obs = _observe_noisy_endpoints(drv.Z, measurement_noise_std, noise_rng)
        deltas[m] = z_drv_obs - z_quiet_obs

    simulated_steps = int(probes.shape[0] + 1)
    return deltas, simulated_steps, total_caps


def read_active_geometric(
    sensor: LivingZeroNNPerturbationSensor,
    *,
    probe_bank: Optional[Sequence[Sequence[float]] | np.ndarray] = None,
    probe_bank_is_precommitted_fixed: bool = False,
    method: str = "single_res_h01",
    n_repeats: int = 1,
    config: Optional[ActiveReaderConfig] = None,
    measurement_noise_std: float = 0.0,
    noise_rng: Optional[np.random.Generator] = None,
) -> ActiveGeometricReadout:
    """
    Active geometric interrogation (`AnchorRecovery.lean`) with ZERO parent mutation
    and ZERO access to `sensor.Z, K, A, P_hist`.

    Causality contract (`HistoryAddress.lean`):
      - When `probe_bank is None`, uses the canonical cue-independent fixed bank
        `build_standard_probe_bank(sensor.D)` (`is_pre_onset_causal=True`, `causal_regime="pre_onset_causal"`).
      - When a custom `probe_bank` is supplied, `is_pre_onset_causal` is `True` ONLY if
        `probe_bank_is_precommitted_fixed=True` AND `matrix_rank(probe_bank) >= sensor.D`
        (preventing cue-derived low-rank banks like `[q, -q]` from masquerading as pre-onset priors).

    Supported `method` values:
      - `"single_res_h01"`: single step size `h = cfg.probe_dt` (default `0.1`), cost `(M + 1) * n_repeats`.
        Robust to coordinate observation noise (`sigma = 1e-3`) because it avoids 2-step noise amplification.
      - `"single_res_rep2"`: averages `2` independent `h = cfg.probe_dt` observations (cost `2 * (M + 1)`).
      - `"two_step_extrap"`: Richardson extrapolation `((r^2)*D(h_fine) - D(h_coarse)) / (r - 1)`
        (cost `2 * (M + 1) * n_repeats`), included for honest clean-vs-noisy comparison.
    """
    _require(isinstance(sensor, LivingZeroNNPerturbationSensor), "sensor must be LivingZeroNNPerturbationSensor")
    cfg = ActiveReaderConfig() if config is None else config
    _check_bool(probe_bank_is_precommitted_fixed, "probe_bank_is_precommitted_fixed")
    _require(
        method in ("single_res_h01", "single_res_rep2", "two_step_extrap"),
        f"Unknown active method '{method}'",
    )
    reps = 2 if method == "single_res_rep2" else _check_int(n_repeats, "n_repeats", lo=1, hi=32)
    sigma = _check_float(measurement_noise_std, "measurement_noise_std", lo=0.0, hi=1.0)
    rng_use = (np.random.default_rng(0) if noise_rng is None else noise_rng) if sigma > 0.0 else None

    if probe_bank is None:
        probes = build_standard_probe_bank(sensor.D)
        is_causal = True
        causal_reg = "pre_onset_causal"
    else:
        probes = _unit_rows_checked(probe_bank, "probe_bank")
        _require(probes.shape[1] == sensor.D, f"probe_bank dim {probes.shape[1]} != sensor.D {sensor.D}")
        full_span = int(np.linalg.matrix_rank(probes)) >= sensor.D
        is_causal = bool(probe_bank_is_precommitted_fixed and full_span)
        causal_reg = "pre_onset_causal" if is_causal else "custom_probe_bank_unverified"

    before_digest = sensor.state_digest()
    total_steps = 0
    total_caps = 0
    acc_disp = np.zeros((probes.shape[0], sensor.N, sensor.D), dtype=np.float64)

    for _ in range(reps):
        if method in ("single_res_h01", "single_res_rep2"):
            d_coarse, st_c, caps_c = _observe_probe_bank_once(
                sensor, probes, dt=cfg.probe_dt, measurement_noise_std=sigma, noise_rng=rng_use
            )
            acc_disp += d_coarse
            total_steps += st_c
            total_caps += caps_c
        else:
            d_coarse, st_c, caps_c = _observe_probe_bank_once(
                sensor, probes, dt=cfg.probe_dt, measurement_noise_std=sigma, noise_rng=rng_use
            )
            d_fine, st_f, caps_f = _observe_probe_bank_once(
                sensor, probes, dt=cfg.extrap_fine_dt, measurement_noise_std=sigma, noise_rng=rng_use
            )
            # Richardson velocity cancellation of O(h) chord bias (scaled by probe_dt so norm floors match!)
            # D(h) = h*v + h^2*c + O(h^3)  =>  (r^2 * D(h/r) - D(h)) / (r - 1) = h*v + O(h^3)
            ratio = float(cfg.probe_dt) / float(cfg.extrap_fine_dt)
            vel_extrap = ((ratio * ratio) * d_fine - d_coarse) / (ratio - 1.0)
            acc_disp += vel_extrap
            total_steps += st_c + st_f
            total_caps += caps_c + caps_f

    disp_mean = acc_disp / float(reps)
    _require(sensor.state_digest() == before_digest, "Active geometric probe mutated parent sensor state")

    inv = invert_direct_anchors(probes, disp_mean, config=cfg)
    return ActiveGeometricReadout(
        inversion=inv,
        probe_bank=probes.copy(),
        method=method,
        probe_dt=float(cfg.probe_dt),
        n_repeats=int(reps),
        simulated_steps=int(total_steps),
        step_caps_observed=int(total_caps),
        causal_regime=causal_reg,
        is_pre_onset_causal=is_causal,
        observability_tier="external_displacement_only",
    )


def read_passive_per_site(
    sensor: LivingZeroNNPerturbationSensor,
    cue: Sequence[float] | np.ndarray,
    *,
    config: Optional[ActiveReaderConfig] = None,
    is_pre_onset_cached: bool = False,
    n_lateral_steps: Optional[int] = None,
    include_organ_mgate: bool = True,
    measurement_noise_std: float = 0.0,
    noise_rng: Optional[np.random.Generator] = None,
) -> PassivePerSiteReadout:
    """
    Read-only per-site direct + lateral sensory readout (`0`-bit parent mutation!).

    Preserves BOTH:
      - Step-1 direct displacement `delta_1 = z_drv(h) - z_quiet(h)` per site `(N, D)` AND its
        exact single-cue `AnchorRecovery.lean` partial inverse `partial_anchor_inversion`
        (strictly external displacement-only, zero access to `sensor.Z, K, A, P_hist`);
      - Multi-step per-site lateral transient integral `xi_lat_int` `(N, D)` BEFORE pooling
        (strictly from observed sibling vs driven endpoints and `cue`);
      - Optional organ-level `v15`-compatible pooled bivector `T_int` `(D, D)` and `Mgate`
        (`matrix_gate_open`) selectivity when `include_organ_mgate=True` (explicitly tagged
        `observability_tier="external_endpoints_with_organ_mgate"`, vs `"external_displacement_only"`
        when `include_organ_mgate=False`).

    Causality guard (`HistoryAddress.lean`):
      Set `is_pre_onset_cached=True` ONLY when `cue` is a strictly prior history item `x_s` (`s < t`)
      observed before the incoming query cue arrives. Any read on the incoming query cue MUST keep
      `is_pre_onset_cached=False` (`causal_regime="cue_conditioned_post_onset"`).
    """
    _require(isinstance(sensor, LivingZeroNNPerturbationSensor), "sensor must be LivingZeroNNPerturbationSensor")
    cfg = ActiveReaderConfig() if config is None else config
    _check_bool(is_pre_onset_cached, "is_pre_onset_cached")
    _check_bool(include_organ_mgate, "include_organ_mgate")
    qv = _unit_vec(_check_f64_array(cue, "cue", ndim=1, allow_zero=False))
    _require(qv.shape == (sensor.D,), f"cue dim {qv.shape[0]} != sensor.D {sensor.D}")
    sigma = _check_float(measurement_noise_std, "measurement_noise_std", lo=0.0, hi=1.0)
    rng_use = (np.random.default_rng(0) if noise_rng is None else noise_rng) if sigma > 0.0 else None
    n_lat = cfg.n_passive_lateral_steps if n_lateral_steps is None else _check_int(n_lateral_steps, "n_lateral_steps", lo=0, hi=2000)
    dt_v = float(cfg.probe_dt)

    before_digest = sensor.state_digest()
    sib = sensor.clone()
    drv = sensor.clone()
    info_s1 = sib.stream_step(None, dt=dt_v, update_p_hist=False, update_couplings=True)
    info_d1 = drv.stream_step(qv, dt=dt_v, update_p_hist=False, update_couplings=True)
    total_caps = int(info_s1["step_caps"]) + int(info_d1["step_caps"])
    sim_steps = 2

    z_s1_obs = _observe_noisy_endpoints(sib.Z, sigma, rng_use)
    z_d1_obs = _observe_noisy_endpoints(drv.Z, sigma, rng_use)
    delta_1 = z_d1_obs - z_s1_obs

    # Single-cue partial geometric anchor inverse (strictly displacement-only!)
    partial_inv = invert_direct_anchors(qv[None, :], delta_1[None, :, :], config=cfg)

    # Decompose step-1 displacement into direct (along q - <z, q> z) vs lateral orthogonal component
    z_s1_unit = _unit_rows_checked(z_s1_obs, "z_s1_obs")
    z_d1_unit = _unit_rows_checked(z_d1_obs, "z_d1_obs")
    xi_1, anti_1 = sphere_log_map(z_s1_unit, z_d1_unit, return_antipodal_mask=True)
    e_raw_1 = qv[None, :] - (z_s1_unit @ qv)[:, None] * z_s1_unit
    e_n1 = np.linalg.norm(e_raw_1, axis=1, keepdims=True)
    e_hat_1 = np.where(e_n1 > _EPS, e_raw_1 / np.maximum(e_n1, _EPS), 0.0)
    xi_dir_1 = np.sum(xi_1 * e_hat_1, axis=1, keepdims=True) * e_hat_1
    xi_dir_1[anti_1] = 0.0

    # Organ-level frontier weights & Burg gate (ONLY when include_organ_mgate=True!)
    if include_organ_mgate:
        phi_burg, _ = sensor.burg_familiarity_and_surprise(qv)
        gate_scale = phi_burg * phi_burg
        v_onset = np.linalg.norm(xi_1, axis=1) / dt_v
        K_eff_0 = sensor._effective_k()
        A_eff_0 = sensor._effective_a()
        deg = np.sum(sensor.K, axis=1)
        m_loc = (sensor.K @ sensor.Z) / (deg[:, None] + float(sensor.config.d0_norm))
        phase_mismatch = np.maximum(0.0, 1.0 - np.sum(sensor.Z * m_loc, axis=1))
        link_prop = (K_eff_0 + float(sensor.config.lambda_a) * np.abs(A_eff_0)) @ v_onset
        raw_w = link_prop * (phase_mismatch + 0.1)
        w_front = (gate_scale * raw_w) / (float(np.sum(raw_w)) + float(sensor.config.frontier_weight_sat))
    else:
        phi_burg = 0.0
        gate_scale = 0.0
        w_front = np.full(sensor.N, 1.0 / float(sensor.N), dtype=np.float64)

    xi_lat_int = np.zeros((sensor.N, sensor.D), dtype=np.float64)
    T_int = np.zeros((sensor.D, sensor.D), dtype=np.float64)
    v_int = np.zeros(sensor.D, dtype=np.float64)
    noise_pow = 0.0
    mass = 0.0
    cue_noise_pow = 0.0
    cue_mass = 0.0
    cue_exp_mass = 0.0

    def _accum_lat(zs: np.ndarray, zd: np.ndarray) -> None:
        nonlocal xi_lat_int, T_int, v_int, noise_pow, mass, cue_noise_pow, cue_mass, cue_exp_mass
        xi, anti = sphere_log_map(zs, zd, return_antipodal_mask=True)
        e_raw = qv[None, :] - (zs @ qv)[:, None] * zs
        en = np.linalg.norm(e_raw, axis=1, keepdims=True)
        e_hat = np.where(en > _EPS, e_raw / np.maximum(en, _EPS), 0.0)
        xi_lat = xi - np.sum(xi * e_hat, axis=1, keepdims=True) * e_hat
        xi_lat[anti] = 0.0
        xi_lat_int = xi_lat_int + dt_v * xi_lat
        m_mat = (zs * w_front[:, None]).T @ xi_lat
        T_k = m_mat - m_mat.T
        frob_sq_k = float(np.sum(T_k * T_k))
        T_int = T_int + dt_v * T_k
        noise_pow += dt_v * frob_sq_k
        mass += dt_v * math.sqrt(max(frob_sq_k, 0.0))
        v_k = T_k @ qv
        v_sq = float(np.dot(v_k, v_k))
        v_int = v_int + dt_v * v_k
        cue_noise_pow += dt_v * v_sq
        cue_mass += dt_v * math.sqrt(max(v_sq, 0.0))
        dots_q = np.maximum(zs @ qv, 0.0)
        cue_exp_mass += dt_v * gate_scale * float(np.mean(dots_q * dots_q)) * float(sensor.D)

    _accum_lat(z_s1_unit, z_d1_unit)
    for _ in range(n_lat):
        isib = sib.stream_step(None, dt=dt_v, update_p_hist=False, update_couplings=True)
        idrv = drv.stream_step(qv, dt=dt_v, update_p_hist=False, update_couplings=True)
        total_caps += int(isib["step_caps"]) + int(idrv["step_caps"])
        sim_steps += 2
        zs_u = _unit_rows_checked(_observe_noisy_endpoints(sib.Z, sigma, rng_use), "zs_u")
        zd_u = _unit_rows_checked(_observe_noisy_endpoints(drv.Z, sigma, rng_use), "zd_u")
        _accum_lat(zs_u, zd_u)

    _require(sensor.state_digest() == before_digest, "Passive per-site read mutated parent sensor state")

    T_int = 0.5 * (T_int - T_int.T)
    cur_pow = float(np.sum(T_int * T_int))
    cue_cur_pow = float(np.dot(v_int, v_int))
    # Dimensionless temporal coherence fraction matching v15's T=8.0 (ratio > 4.0 == 0.5*T)
    probe_dur = dt_v * float(n_lat + 1)
    dur_scale = min(1.0, probe_dur / 8.0)
    mgate_open = bool(
        include_organ_mgate
        and (phi_burg > 1e-6)
        and (mass >= float(sensor.config.gate_mass_min) * dur_scale)
        and (cur_pow > float(sensor.config.gate_power_ratio_min) * dur_scale * max(0.0, noise_pow))
    )
    cgate_open = bool(
        include_organ_mgate
        and (phi_burg > 1e-6)
        and (cue_exp_mass >= float(sensor.config.cue_exposure_min) * dur_scale)
        and (cue_mass >= 0.05 * dur_scale)
        and (cue_cur_pow > float(sensor.config.gate_power_ratio_min) * dur_scale * max(0.0, cue_noise_pow))
    )

    # Combine normalized per-site direct and per-site lateral channels into `(N, 2*D)` feature
    d_norm = float(np.linalg.norm(delta_1))
    l_norm = float(np.linalg.norm(xi_lat_int))
    dir_part = (float(cfg.direct_channel_weight) * delta_1 / d_norm) if d_norm > _EPS else np.zeros_like(delta_1)
    lat_part = (float(cfg.lateral_channel_weight) * xi_lat_int / l_norm) if l_norm > _EPS else np.zeros_like(xi_lat_int)
    dual_sites = np.concatenate([dir_part, lat_part], axis=1)

    resp_count = int(np.sum(np.linalg.norm(delta_1, axis=1) >= float(cfg.response_norm_floor)))
    abstained = resp_count == 0
    abstain_reason = "NO_RESPONSIVE_SITES" if abstained else ""
    obs_tier = "external_endpoints_with_organ_mgate" if include_organ_mgate else "external_displacement_only"

    return PassivePerSiteReadout(
        direct_displacement=np.ascontiguousarray(delta_1, dtype=np.float64),
        direct_tangent_component=np.ascontiguousarray(xi_dir_1, dtype=np.float64),
        lateral_site_integral=np.ascontiguousarray(xi_lat_int, dtype=np.float64),
        direct_plus_lateral_sites=np.ascontiguousarray(dual_sites, dtype=np.float64),
        partial_anchor_inversion=partial_inv,
        pooled_bivector=np.ascontiguousarray(T_int, dtype=np.float64),
        matrix_gate_open=mgate_open,
        cue_response_gate_open=cgate_open,
        burg_familiarity=float(phi_burg),
        responsive_site_count=resp_count,
        abstained=abstained,
        abstain_reason=abstain_reason,
        simulated_steps=int(sim_steps),
        step_caps_observed=int(total_caps),
        causal_regime="pre_onset_causal" if is_pre_onset_cached else "cue_conditioned_post_onset",
        is_pre_onset_causal=bool(is_pre_onset_cached),
        observability_tier=obs_tier,
    )


def read_passive_cached_stream(
    sensor: LivingZeroNNPerturbationSensor,
    vectors: Sequence[Sequence[float] | np.ndarray],
    *,
    steps_per_item: int = 1,
    dt: float = 0.1,
    cache_last_k: int = 1,
    config: Optional[ActiveReaderConfig] = None,
    measurement_noise_std: float = 0.0,
    noise_rng: Optional[np.random.Generator] = None,
) -> tuple[dict[str, Any], ActiveGeometricReadout]:
    """
    Stream a history sequence normally on `sensor` while passively recording the single-step
    matched-sibling displacement on the final `cache_last_k` strictly pre-onset tokens (`i < t`).

    Returns `(stream_stats, passive_cached_geometric_readout)` where the readout is strictly
    `pre_onset_causal` (`HistoryAddress.lean`) and costs ONLY `2 * cache_last_k` clone steps!
    """
    _require(isinstance(sensor, LivingZeroNNPerturbationSensor), "sensor must be LivingZeroNNPerturbationSensor")
    cfg = ActiveReaderConfig() if config is None else config
    n_sub = _check_int(steps_per_item, "steps_per_item", lo=1, hi=500)
    dt_v = _check_float(dt, "dt", lo=1e-6, hi=1.0)
    k_win = _check_int(cache_last_k, "cache_last_k", lo=1, hi=64)
    sigma = _check_float(measurement_noise_std, "measurement_noise_std", lo=0.0, hi=1.0)
    rng_use = (np.random.default_rng(0) if noise_rng is None else noise_rng) if sigma > 0.0 else None
    n_items = len(vectors)
    _require(n_items >= 1, "vectors must be non-empty")

    total_caps = 0
    total_gain = 0.0
    cached_probes: list[np.ndarray] = []
    cached_deltas: list[np.ndarray] = []
    cached_weights: list[float] = []
    cache_start = max(0, n_items - k_win)
    passive_steps = 0
    passive_caps = 0

    for idx, vec in enumerate(vectors):
        qv = _unit_vec(_check_f64_array(vec, f"vectors[{idx}]", ndim=1, allow_zero=False))
        for sub in range(n_sub):
            # Capture the final sub-step of each of the last `k_win` tokens strictly before `t`
            if idx >= cache_start and sub == n_sub - 1:
                quiet = sensor.clone()
                q_info = quiet.stream_step(None, dt=dt_v, update_p_hist=False, update_couplings=True)
                passive_caps += int(q_info["step_caps"])
                info = sensor.stream_step(qv, dt=dt_v, update_p_hist=True, update_couplings=True)
                total_caps += int(info["step_caps"])
                total_gain += float(info["step_info_gain"])
                passive_caps += int(info["step_caps"])
                z_q_obs = _observe_noisy_endpoints(quiet.Z, sigma, rng_use)
                z_d_obs = _observe_noisy_endpoints(sensor.Z, sigma, rng_use)
                cached_probes.append(qv)
                cached_deltas.append(z_d_obs - z_q_obs)
                # Exponential recency weight favoring the tick closest to onset t^-
                age = float((n_items - 1) - idx)
                cached_weights.append(math.exp(-0.35 * age))
                # Conservative step accounting: 1 quiet + 1 driven = 2 steps per cached observation
                passive_steps += 2
            else:
                info = sensor.stream_step(qv, dt=dt_v, update_p_hist=True, update_couplings=True)
                total_caps += int(info["step_caps"])
                total_gain += float(info["step_info_gain"])

    probes_arr = np.stack(cached_probes, axis=0)
    deltas_arr = np.stack(cached_deltas, axis=0)
    weights_arr = np.asarray(cached_weights, dtype=np.float64)
    # Allow partial coverage (even 1 natural token illuminates ~50% of sites)
    partial_cfg = ActiveReaderConfig(
        probe_dt=cfg.probe_dt,
        extrap_fine_dt=cfg.extrap_fine_dt,
        n_passive_lateral_steps=cfg.n_passive_lateral_steps,
        response_norm_floor=cfg.response_norm_floor,
        denom_floor=cfg.denom_floor,
        direct_alignment_floor=cfg.direct_alignment_floor,
        rel_precision_floor=cfg.rel_precision_floor,
        fusion_power=cfg.fusion_power,
        site_consensus_min=cfg.site_consensus_min,
        min_valid_site_fraction=min(cfg.min_valid_site_fraction, 0.20),
        hybrid_min_valid_site_fraction=cfg.hybrid_min_valid_site_fraction,
        hybrid_margin_threshold=cfg.hybrid_margin_threshold,
        decision_margin_floor=cfg.decision_margin_floor,
        direct_channel_weight=cfg.direct_channel_weight,
        lateral_channel_weight=cfg.lateral_channel_weight,
        use_mgate_selectivity=cfg.use_mgate_selectivity,
    )
    inv = invert_direct_anchors(probes_arr, deltas_arr, config=partial_cfg, probe_weights=weights_arr)
    readout = ActiveGeometricReadout(
        inversion=inv,
        probe_bank=probes_arr,
        method=f"passive_cached_{len(cached_probes)}tok",
        probe_dt=float(dt_v),
        n_repeats=1,
        simulated_steps=int(passive_steps),
        step_caps_observed=int(passive_caps),
        causal_regime="pre_onset_causal",
        is_pre_onset_causal=True,
        observability_tier="external_displacement_only",
    )
    stats = {
        "items_streamed": n_items,
        "steps_per_item": n_sub,
        "total_steps": n_items * n_sub,
        "total_step_caps": total_caps,
        "sequence_info_gain": total_gain,
        "sim_time": float(sensor.sim_time),
        "cached_tokens": len(cached_probes),
    }
    return stats, readout


def read_coupling_channels(sensor: LivingZeroNNPerturbationSensor) -> CouplingChannelReadout:
    """
    Read-only organ-level inspection separating chiral lag (`A`) from symmetric (`K`) living fields:
      `F_K = tangProj_Z(K_eff @ Z)`, `F_A = tangProj_Z(lambda_a * A_eff @ Z)`.
    Strictly tagged `observability_tier = "internal_coupling_channel"` and `causal_regime = "pre_onset_causal"`.
    """
    _require(isinstance(sensor, LivingZeroNNPerturbationSensor), "sensor must be LivingZeroNNPerturbationSensor")
    Z = sensor.Z
    K_eff = sensor._effective_k()
    A_eff = sensor._effective_a()
    g_k = K_eff @ Z
    f_k = g_k - np.sum(g_k * Z, axis=1, keepdims=True) * Z
    g_a = float(sensor.config.lambda_a) * (A_eff @ Z)
    f_a = g_a - np.sum(g_a * Z, axis=1, keepdims=True) * Z
    nk = float(np.linalg.norm(f_k, ord="fro"))
    na = float(np.linalg.norm(f_a, ord="fro"))
    return CouplingChannelReadout(
        chiral_A_field=np.ascontiguousarray(f_a, dtype=np.float64),
        sym_K_field=np.ascontiguousarray(f_k, dtype=np.float64),
        chiral_A_matrix=np.ascontiguousarray(A_eff.copy(), dtype=np.float64),
        sym_K_matrix=np.ascontiguousarray(K_eff.copy(), dtype=np.float64),
        chiral_fraction=float(na / (nk + na + 1e-30)),
        a_frob=float(np.linalg.norm(sensor.A, ord="fro")),
        k_frob=float(np.linalg.norm(sensor.K, ord="fro")),
        simulated_steps=0,
        causal_regime="pre_onset_causal",
        is_pre_onset_causal=True,
        observability_tier="internal_coupling_channel",
    )


# ---------------------------------------------------------------------------
# Crossed-Frame Alignment, Masked Similarity, Ranking & Hybrid Escalation
# ---------------------------------------------------------------------------


def align_cloud_via_calibration_axes(
    source_cloud: Sequence[Sequence[float]] | np.ndarray,
    source_axes: Sequence[Sequence[float]] | np.ndarray,
    target_axes: Sequence[Sequence[float]] | np.ndarray,
) -> np.ndarray:
    """
    Pure-NumPy orthogonal frame transport (`O(D)`, supporting both proper rotations and
    improper reflections `det(Q) = +/-1`) solved strictly from public calibration axes
    (`source_axes @ Q.T ~= target_axes`), returning `source_cloud @ Q.T`.
    Uses ZERO donor labels, hidden targets, or true anchors.
    """
    cloud = _check_f64_array(source_cloud, "source_cloud", ndim=2, allow_zero=True)
    src = _check_f64_array(source_axes, "source_axes", ndim=2, allow_zero=False)
    tgt = _check_f64_array(target_axes, "target_axes", ndim=2, allow_zero=False)
    _require(src.shape == tgt.shape, f"Calibration axis shape mismatch: {src.shape} vs {tgt.shape}")
    _require(cloud.shape[1] == src.shape[1], f"Cloud dim {cloud.shape[1]} != axes dim {src.shape[1]}")
    # Orthogonal Procrustes in full O(D): maximize Tr(Q @ src.T @ tgt) => Q = V @ U.T
    u, _, vt = np.linalg.svd(src.T @ tgt)
    Q = vt.T @ u.T
    return np.ascontiguousarray(cloud @ Q.T, dtype=np.float64)


def masked_cloud_cosine(
    a: np.ndarray,
    b: np.ndarray,
    *,
    mask_a: Optional[np.ndarray] = None,
    mask_b: Optional[np.ndarray] = None,
    min_shared_sites: int = 1,
) -> tuple[float, int]:
    """
    Cosine similarity between two site-indexed clouds `(N, D)` restricted to jointly valid sites.
    Returns `(cosine, n_shared_sites)`. Returns `(0.0, 0)` if fewer than `min_shared_sites` overlap
    or either restricted slice has near-zero norm.
    """
    aa = _check_f64_array(a, "a", ndim=2, allow_zero=True)
    bb = _check_f64_array(b, "b", ndim=2, allow_zero=True)
    _require(aa.shape == bb.shape, f"Cloud shape mismatch: {aa.shape} vs {bb.shape}")
    n = aa.shape[0]
    m = np.ones(n, dtype=bool)
    if mask_a is not None:
        ma = np.asarray(mask_a, dtype=bool)
        _require(ma.shape == (n,), f"mask_a shape {ma.shape} != ({n},)")
        m &= ma
    if mask_b is not None:
        mb = np.asarray(mask_b, dtype=bool)
        _require(mb.shape == (n,), f"mask_b shape {mb.shape} != ({n},)")
        m &= mb
    n_shared = int(np.sum(m))
    if n_shared < min_shared_sites:
        return 0.0, n_shared
    va = aa[m].reshape(-1)
    vb = bb[m].reshape(-1)
    na = float(np.linalg.norm(va))
    nb = float(np.linalg.norm(vb))
    if na <= _EPS or nb <= _EPS:
        return 0.0, n_shared
    return float(np.dot(va, vb) / (na * nb)), n_shared


def rank_candidate_visits(
    query_feature: np.ndarray,
    prototype_features: Mapping[str, np.ndarray],
    *,
    query_mask: Optional[np.ndarray] = None,
    prototype_masks: Optional[Mapping[str, np.ndarray]] = None,
    query_abstained: bool = False,
    query_abstain_reason: str = "",
    decision_margin_floor: float = 1e-4,
    min_shared_sites: int = 2,
    simulated_steps: int = 0,
    escalated_to_active: bool = False,
    causal_regime: str = "pre_onset_causal",
    is_pre_onset_causal: bool = True,
    observability_tier: str = "external_displacement_only",
) -> CandidateRankingResult:
    """
    Score a query readout against distinct named visit prototypes (`visit_id -> feature`),
    preserving visit IDs, strongest rival margin, and fail-closed tie/weak-margin abstention.
    """
    _require(len(prototype_features) >= 2, "Need at least 2 candidate visits to rank")
    q_arr = np.asarray(query_feature, dtype=np.float64)
    _require(bool(np.all(np.isfinite(q_arr))), "query_feature contains NaN or Inf")
    m_floor = _check_float(decision_margin_floor, "decision_margin_floor", lo=0.0, hi=2.0)

    scores: dict[str, float] = {}
    any_overlap = False
    for vid, pfeat in prototype_features.items():
        p_arr = np.asarray(pfeat, dtype=np.float64)
        _require(p_arr.shape == q_arr.shape, f"Prototype '{vid}' shape {p_arr.shape} != query {q_arr.shape}")
        if query_mask is not None or (prototype_masks is not None and vid in prototype_masks):
            pm = None if prototype_masks is None else prototype_masks.get(vid)
            sc, n_sh = masked_cloud_cosine(q_arr, p_arr, mask_a=query_mask, mask_b=pm, min_shared_sites=min_shared_sites)
            if n_sh >= min_shared_sites:
                any_overlap = True
            scores[str(vid)] = float(sc)
        else:
            qv = q_arr.reshape(-1)
            pv = p_arr.reshape(-1)
            nq = float(np.linalg.norm(qv))
            npv = float(np.linalg.norm(pv))
            if nq > _EPS and npv > _EPS:
                any_overlap = True
                scores[str(vid)] = float(np.dot(qv, pv) / (nq * npv))
            else:
                scores[str(vid)] = 0.0

    # Find top-1 and strongest rival deterministically without breaking ties arbitrarily
    ranked_items = list(scores.items())
    top_id, top_score = ranked_items[0]
    for vid, sc in ranked_items[1:]:
        if sc > top_score:
            top_id, top_score = vid, sc

    rival_id: Optional[str] = None
    rival_score = -float("inf")
    for vid, sc in ranked_items:
        if vid == top_id:
            continue
        if sc > rival_score:
            rival_id, rival_score = vid, sc
    margin = float(top_score - rival_score) if math.isfinite(rival_score) else 0.0

    if query_abstained:
        return CandidateRankingResult(
            selected_visit_id=None,
            abstained=True,
            abstain_reason=query_abstain_reason or "QUERY_ABSTAINED",
            scores_by_visit_id=scores,
            top_score=float(top_score),
            strongest_rival_id=rival_id,
            strongest_rival_score=float(rival_score),
            margin_over_rival=margin,
            escalated_to_active=bool(escalated_to_active),
            simulated_steps=int(simulated_steps),
            causal_regime=causal_regime,
            is_pre_onset_causal=bool(is_pre_onset_causal),
            observability_tier=observability_tier,
        )

    if not any_overlap:
        return CandidateRankingResult(
            selected_visit_id=None,
            abstained=True,
            abstain_reason="NO_VALID_SIGNAL_OVERLAP",
            scores_by_visit_id=scores,
            top_score=float(top_score),
            strongest_rival_id=rival_id,
            strongest_rival_score=float(rival_score),
            margin_over_rival=margin,
            escalated_to_active=bool(escalated_to_active),
            simulated_steps=int(simulated_steps),
            causal_regime=causal_regime,
            is_pre_onset_causal=bool(is_pre_onset_causal),
            observability_tier=observability_tier,
        )

    if margin <= m_floor:
        return CandidateRankingResult(
            selected_visit_id=None,
            abstained=True,
            abstain_reason="AMBIGUOUS_MARGIN_OR_TIE",
            scores_by_visit_id=scores,
            top_score=float(top_score),
            strongest_rival_id=rival_id,
            strongest_rival_score=float(rival_score),
            margin_over_rival=margin,
            escalated_to_active=bool(escalated_to_active),
            simulated_steps=int(simulated_steps),
            causal_regime=causal_regime,
            is_pre_onset_causal=bool(is_pre_onset_causal),
            observability_tier=observability_tier,
        )

    return CandidateRankingResult(
        selected_visit_id=str(top_id),
        abstained=False,
        abstain_reason="",
        scores_by_visit_id=scores,
        top_score=float(top_score),
        strongest_rival_id=rival_id,
        strongest_rival_score=float(rival_score),
        margin_over_rival=margin,
        escalated_to_active=bool(escalated_to_active),
        simulated_steps=int(simulated_steps),
        causal_regime=causal_regime,
        is_pre_onset_causal=bool(is_pre_onset_causal),
        observability_tier=observability_tier,
    )


def build_history_address_prior(
    readout: ActiveGeometricReadout | PassivePerSiteReadout | CouplingChannelReadout,
    *,
    label: Optional[str] = None,
) -> HistoryAddressPriorPacket:
    """
    Enforce `HistoryAddress.lean:33-38` (`prior_signal_causal`) at the Python API boundary:
    accepts ONLY readouts explicitly verified as strictly pre-onset (`is_pre_onset_causal=True`)
    and fails closed (`ValueError`) on any cue-conditioned post-onset readout.
    """
    if not getattr(readout, "is_pre_onset_causal", False):
        raise ValueError(
            "HistoryAddress.lean causality violation: cue-conditioned post-onset readout "
            f"(causal_regime='{getattr(readout, 'causal_regime', 'unknown')}') cannot be "
            "relabeled as a pre-onset HistoryAddress prior."
        )
    if isinstance(readout, ActiveGeometricReadout):
        return HistoryAddressPriorPacket(
            feature_array=readout.inversion.Z_hat.copy(),
            valid_site_mask=readout.inversion.valid_site_mask.copy(),
            abstained=readout.inversion.abstained,
            abstain_reason=readout.inversion.abstain_reason,
            simulated_steps=readout.simulated_steps,
            source_kind=readout.method,
            causal_regime=readout.causal_regime,
            observability_tier=readout.observability_tier,
            label=label,
        )
    if isinstance(readout, PassivePerSiteReadout):
        inv = readout.partial_anchor_inversion
        is_abs = bool(readout.abstained or inv.abstained)
        reason = inv.abstain_reason if inv.abstained else readout.abstain_reason
        return HistoryAddressPriorPacket(
            feature_array=inv.Z_hat.copy(),
            valid_site_mask=inv.valid_site_mask.copy(),
            abstained=is_abs,
            abstain_reason=reason,
            simulated_steps=readout.simulated_steps,
            source_kind="passive_cached_per_site",
            causal_regime=readout.causal_regime,
            observability_tier=readout.observability_tier,
            label=label,
        )
    if isinstance(readout, CouplingChannelReadout):
        return HistoryAddressPriorPacket(
            feature_array=readout.chiral_A_field.copy(),
            valid_site_mask=None,
            abstained=bool(readout.a_frob <= _EPS),
            abstain_reason="ZERO_CHIRAL_CHANNEL" if readout.a_frob <= _EPS else "",
            simulated_steps=readout.simulated_steps,
            source_kind="internal_chiral_A",
            causal_regime=readout.causal_regime,
            observability_tier=readout.observability_tier,
            label=label,
        )
    raise TypeError(f"Unsupported readout type: {type(readout).__name__}")


class ActiveGeometricVisitReader:
    """
    Ergonomic Wave 37 entry point combining all three operating modes with exact step accounting:
      1. Passive per-site read (`select_visit_passive` — either pre-onset cached or cue-conditioned),
      2. Active single-resolution geometric read (`select_visit_active`, `h = 0.1`),
      3. Uncertainty-gated hybrid (`select_visit_hybrid`: passive shortlist -> active escalation
         ONLY when passive margin is below `hybrid_margin_threshold` or passive abstains).
    """

    def __init__(self, config: Optional[ActiveReaderConfig] = None) -> None:
        self.config = ActiveReaderConfig() if config is None else config

    def select_visit_passive_cached(
        self,
        passive_query: ActiveGeometricReadout,
        prototype_clouds: Mapping[str, np.ndarray],
        *,
        prototype_masks: Optional[Mapping[str, np.ndarray]] = None,
        use_gram: bool = False,
    ) -> CandidateRankingResult:
        """Select candidate visit strictly from a pre-onset cached passive geometric read."""
        _require(passive_query.is_pre_onset_causal, "select_visit_passive_cached requires pre_onset_causal readout")
        if use_gram:
            return rank_candidate_visits(
                passive_query.inversion.gram_hat,
                prototype_clouds,
                query_abstained=passive_query.inversion.abstained,
                query_abstain_reason=passive_query.inversion.abstain_reason,
                decision_margin_floor=self.config.decision_margin_floor,
                simulated_steps=passive_query.simulated_steps,
                escalated_to_active=False,
                causal_regime=passive_query.causal_regime,
                is_pre_onset_causal=True,
                observability_tier=passive_query.observability_tier,
            )
        return rank_candidate_visits(
            passive_query.inversion.Z_hat,
            prototype_clouds,
            query_mask=passive_query.inversion.valid_site_mask,
            prototype_masks=prototype_masks,
            query_abstained=passive_query.inversion.abstained,
            query_abstain_reason=passive_query.inversion.abstain_reason,
            decision_margin_floor=self.config.decision_margin_floor,
            simulated_steps=passive_query.simulated_steps,
            escalated_to_active=False,
            causal_regime=passive_query.causal_regime,
            is_pre_onset_causal=True,
            observability_tier=passive_query.observability_tier,
        )

    def select_visit_passive_gated(
        self,
        passive_query: PassivePerSiteReadout,
        prototype_features: Mapping[str, np.ndarray],
        *,
        feature_kind: str = "direct_plus_lateral",
        require_mgate: Optional[bool] = None,
    ) -> CandidateRankingResult:
        """
        Rank candidate visits from a per-site or pooled passive perturbation readout with
        explicit `Mgate` (`matrix_gate_open`) selectivity control (consulting
        `self.config.use_mgate_selectivity` when `require_mgate is None`).
        When `Mgate` is required and closed, abstains fail-closed (`abstain_reason="MGATE_CLOSED"`).
        """
        _require(
            feature_kind in ("direct_plus_lateral", "lateral_only", "pooled_bivector", "direct_displacement"),
            f"Unknown feature_kind '{feature_kind}'",
        )
        gate_req = self.config.use_mgate_selectivity if require_mgate is None else _check_bool(require_mgate, "require_mgate")
        feat_map = {
            "direct_plus_lateral": passive_query.direct_plus_lateral_sites,
            "lateral_only": passive_query.lateral_site_integral,
            "pooled_bivector": passive_query.pooled_bivector,
            "direct_displacement": passive_query.direct_displacement,
        }
        q_abs = passive_query.abstained
        q_reason = passive_query.abstain_reason
        if gate_req and (not passive_query.matrix_gate_open):
            q_abs = True
            q_reason = "MGATE_CLOSED"
        return rank_candidate_visits(
            feat_map[feature_kind],
            prototype_features,
            query_abstained=q_abs,
            query_abstain_reason=q_reason,
            decision_margin_floor=self.config.decision_margin_floor,
            simulated_steps=passive_query.simulated_steps,
            escalated_to_active=False,
            causal_regime=passive_query.causal_regime,
            is_pre_onset_causal=passive_query.is_pre_onset_causal,
            observability_tier=passive_query.observability_tier,
        )

    def select_visit_active(
        self,
        sensor: LivingZeroNNPerturbationSensor,
        prototype_clouds: Mapping[str, np.ndarray],
        *,
        prototype_masks: Optional[Mapping[str, np.ndarray]] = None,
        probe_bank: Optional[np.ndarray] = None,
        probe_bank_is_precommitted_fixed: bool = False,
        method: str = "single_res_h01",
        use_gram: bool = False,
        measurement_noise_std: float = 0.0,
        noise_rng: Optional[np.random.Generator] = None,
    ) -> tuple[CandidateRankingResult, ActiveGeometricReadout]:
        """Run pre-onset active geometric interrogation (`h = 0.1`) and rank candidate visits."""
        active_ro = read_active_geometric(
            sensor,
            probe_bank=probe_bank,
            probe_bank_is_precommitted_fixed=probe_bank_is_precommitted_fixed,
            method=method,
            config=self.config,
            measurement_noise_std=measurement_noise_std,
            noise_rng=noise_rng,
        )
        feat = active_ro.inversion.gram_hat if use_gram else active_ro.inversion.Z_hat
        qmask = None if use_gram else active_ro.inversion.valid_site_mask
        pmasks = None if use_gram else prototype_masks
        res = rank_candidate_visits(
            feat,
            prototype_clouds,
            query_mask=qmask,
            prototype_masks=pmasks,
            query_abstained=active_ro.inversion.abstained,
            query_abstain_reason=active_ro.inversion.abstain_reason,
            decision_margin_floor=self.config.decision_margin_floor,
            simulated_steps=active_ro.simulated_steps,
            escalated_to_active=True,
            causal_regime=active_ro.causal_regime,
            is_pre_onset_causal=active_ro.is_pre_onset_causal,
            observability_tier=active_ro.observability_tier,
        )
        return res, active_ro

    def select_visit_hybrid(
        self,
        sensor: LivingZeroNNPerturbationSensor,
        passive_query: ActiveGeometricReadout,
        prototype_clouds: Mapping[str, np.ndarray],
        *,
        prototype_masks: Optional[Mapping[str, np.ndarray]] = None,
        probe_bank: Optional[np.ndarray] = None,
        probe_bank_is_precommitted_fixed: bool = False,
        margin_threshold: Optional[float] = None,
        use_gram: bool = False,
        measurement_noise_std: float = 0.0,
        noise_rng: Optional[np.random.Generator] = None,
        precomputed_active: Optional[ActiveGeometricReadout] = None,
    ) -> CandidateRankingResult:
        """
        Uncertainty-gated pre-onset hybrid reader (`HistoryAddress.lean`-compliant):
          1. Rank using the cheap pre-onset cached passive read (`passive_query`).
          2. If passive is confident (`not abstained` and `margin_over_rival >= margin_threshold`
             and `valid_site_fraction >= hybrid_min_valid_site_fraction`), accept immediately with
             ZERO active probe steps!
          3. Otherwise escalate to active single-resolution geometric interrogation (`h = 0.1`),
             adding its exact step count to the passive step count.
        """
        _require(passive_query.is_pre_onset_causal, "Hybrid pre-onset mode requires pre_onset_causal passive_query")
        tau = self.config.hybrid_margin_threshold if margin_threshold is None else _check_float(
            margin_threshold, "margin_threshold", lo=0.0, hi=2.0
        )
        p_res = self.select_visit_passive_cached(
            passive_query,
            prototype_clouds,
            prototype_masks=prototype_masks,
            use_gram=use_gram,
        )
        if (
            (not p_res.abstained)
            and (p_res.margin_over_rival >= tau)
            and (passive_query.inversion.valid_site_fraction >= float(self.config.hybrid_min_valid_site_fraction))
        ):
            return p_res

        if precomputed_active is not None:
            active_ro = precomputed_active
            _require(active_ro.is_pre_onset_causal, "precomputed_active must be pre_onset_causal")
        else:
            active_ro = read_active_geometric(
                sensor,
                probe_bank=probe_bank,
                probe_bank_is_precommitted_fixed=probe_bank_is_precommitted_fixed,
                method="single_res_h01",
                config=self.config,
                measurement_noise_std=measurement_noise_std,
                noise_rng=noise_rng,
            )
            _require(active_ro.is_pre_onset_causal, "Hybrid escalation requires pre_onset_causal active probe bank")

        feat = active_ro.inversion.gram_hat if use_gram else active_ro.inversion.Z_hat
        qmask = None if use_gram else active_ro.inversion.valid_site_mask
        pmasks = None if use_gram else prototype_masks
        return rank_candidate_visits(
            feat,
            prototype_clouds,
            query_mask=qmask,
            prototype_masks=pmasks,
            query_abstained=active_ro.inversion.abstained,
            query_abstain_reason=active_ro.inversion.abstain_reason,
            decision_margin_floor=self.config.decision_margin_floor,
            simulated_steps=int(passive_query.simulated_steps + active_ro.simulated_steps),
            escalated_to_active=True,
            causal_regime="pre_onset_causal",
            is_pre_onset_causal=True,
            observability_tier="external_displacement_only",
        )
