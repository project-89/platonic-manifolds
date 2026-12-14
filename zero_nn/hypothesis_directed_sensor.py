"""
Pure-Physics Hypothesis-Directed Internal Sensing Instrument (`zero_nn.hypothesis_directed_sensor`).

Core Philosophy:
  "No AI, No Neural Networks — All Physics, Math & Geometry — Always a Living Lattice (dK/dt != 0)."

Formal Grounding (Lean 4 — `wt-organism-bridge/lean/`):
  1. Hypothesis-Directed Probe Separation (`ProbeSeparation.lean:19-160`, `probe_no_decision`,
     `probe_resolution_iff`, `probe_contrast_error`, `probe_illuminated_separation`):
       Given two plausible competing pre-onset memories `(i, j)` represented strictly by external
       cached `ProbeView` measurements `(R_i^quiet, r_i, {R_i(q), eps_i(q)})` and
       `(R_j^quiet, r_j, {R_j(q), eps_j(q)})` (ZERO private-state `Z, K, A, P_hist` ranking!):
         - When `||R_i^quiet - R_j^quiet||_F <= r_i + r_j`, `probe_no_decision` proves no finite
           sequence of repeated quiet measurements can worst-case identify `i` vs `j`.
         - `probe_resolution_iff` proves an internal perturbation along probe `q` resolves `(i, j)`
           iff `||R_i(q) - R_j(q)||_F > eps_i(q) + eps_j(q)`, where `eps_k(q) = a_k(q) + b_k(q)` is
           the exact sum of driven and quiet endpoint error radii (`probe_contrast_error`).
         - The instrument therefore selects the optimal internal perturbation strictly from cached
           pre-onset responses via:
             `q* = argmax_q ( ||R_i(q) - R_j(q)||_F - eps_i(q) - eps_j(q) )`
           and flags `certified_separable_by_lean_bound = (best_margin > min_certified_margin)`.
  2. Direct Anchor Inverse (`AnchorRecovery.lean:14-73`, re-exported via `active_geometric_reader`):
       Single-resolution (`h = 0.1`) stepping avoids two-step noise amplification while preserving
       Lean-certified anchor recovery bounds.
  3. Chiral Lag Survival & Covariance (`ChiralSurvival.lean:35-258`, `chiral_skew`,
     `chiral_covariant`, `chiral_field_margin`):
       Supports both `probe_steps = 1` (direct anchor-space separation at 2 clone steps per probe)
       and short multi-step living propagation (`probe_steps > 1`, `dK/dt, dA/dt != 0`) that
       converts internal chiral lag bonds `A` into external displacements without peeking at `A`,
       while providing direct verification of `chiral_skew`, `O(D)` + improper-reflection +
       site-permutation covariance (`chiral_covariant`), and `chiral_field_margin`.

Runtime Purity & Handoff Guarantees (Core Track D3 Ready):
  - Python stdlib + NumPy ONLY (ZERO `scipy`, ZERO ML/DL libraries, ZERO `pickle`).
  - ZERO bare `assert` statements (identical fail-closed behavior under `python3` and `python3 -O`).
  - ZERO private-state ranking: `select_hypothesis_directed_probes` accepts ONLY external cached
    `CachedHypothesisProfile` objects (never a sensor instance or private `Z, K, A, P_hist`).
  - Exact `O(D)` proper-rotation and improper-reflection (`det(Q) = -1`) frame covariance.
  - Strictly read-only on parent sensors (`0`-bit parent state mutation verified by `state_digest()`).
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any, Mapping, Optional, Sequence

import numpy as np

from zero_nn.active_geometric_reader import (
    ActiveReaderConfig,
    align_cloud_via_calibration_axes,
    build_standard_probe_bank,
    verify_anchor_recovery_lean_bound,
)
from zero_nn.living_perturbation_sensor import LivingZeroNNPerturbationSensor

__all__ = [
    "HypothesisSensorConfig",
    "CachedHypothesisProfile",
    "ProbeSelectionResult",
    "DirectedDisambiguationResult",
    "ShortlistDisambiguationResult",
    "HypothesisDirectedSensor",
    "build_standard_probe_bank",
    "apply_orthogonal_frame_to_profile",
    "align_profile_via_calibration_axes",
    "capture_cached_hypothesis_profile",
    "select_hypothesis_directed_probes",
    "measure_external_contrasts",
    "measure_external_quiet_observable",
    "disambiguate_hypotheses_directed",
    "disambiguate_hypotheses_quiet_matched",
    "disambiguate_hypotheses_uniform_matched",
    "select_and_disambiguate_from_bank",
    "verify_probe_separation_lean_bounds",
    "verify_chiral_survival_lean_bounds",
    "verify_anchor_recovery_lean_bound",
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


def _unit_rows_checked(arr: Any, name: str) -> np.ndarray:
    a = _check_f64_array(arr, name, ndim=2, allow_zero=False)
    norms = np.linalg.norm(a, axis=1, keepdims=True)
    _require(bool(np.all(np.isfinite(norms))), f"{name} contains non-finite row norm")
    min_n = float(np.min(norms))
    _require(min_n > _EPS, f"{name} contains zero or near-zero row (min norm={min_n:.3e})")
    return a / norms


def _check_orth_matrix(Q: Any, dim: int, name: str = "Q") -> np.ndarray:
    qm = _check_f64_array(Q, name, ndim=2, allow_zero=False)
    _require(qm.shape == (dim, dim), f"{name} shape {qm.shape} != ({dim}, {dim})")
    orth_err = float(np.linalg.norm(qm.T @ qm - np.eye(dim), ord="fro"))
    _require(orth_err <= 1e-8, f"{name} must be orthogonal, got ||Q^T Q - I||_F = {orth_err:.3e}")
    return np.ascontiguousarray(qm, dtype=np.float64)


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


# ---------------------------------------------------------------------------
# Configuration & Typed External-Only Containers
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class HypothesisSensorConfig:
    """Configuration for the v17 hypothesis-directed internal sensing instrument."""

    probe_dt: float = 0.1
    probe_steps: int = 1
    quiet_steps: int = 1
    error_radius_scale: float = 1.0
    min_certified_margin: float = 1e-6
    quiet_ambiguity_margin_floor: float = 0.02
    decision_margin_floor: float = 1e-6
    require_certified_margin: bool = False
    require_ball_membership: bool = False

    def __post_init__(self) -> None:
        _check_float(self.probe_dt, "probe_dt", lo=1e-4, hi=0.5)
        _check_int(self.probe_steps, "probe_steps", lo=1, hi=200)
        _check_int(self.quiet_steps, "quiet_steps", lo=1, hi=200)
        _check_float(self.error_radius_scale, "error_radius_scale", lo=0.0, hi=100.0)
        _check_float(self.min_certified_margin, "min_certified_margin", lo=0.0, hi=10.0)
        _check_float(self.quiet_ambiguity_margin_floor, "quiet_ambiguity_margin_floor", lo=0.0, hi=10.0)
        _check_float(self.decision_margin_floor, "decision_margin_floor", lo=0.0, hi=10.0)
        _check_bool(self.require_certified_margin, "require_certified_margin")
        _check_bool(self.require_ball_membership, "require_ball_membership")


@dataclass(frozen=True)
class CachedHypothesisProfile:
    """
    External pre-onset cached `ProbeView` measurements for one stored hypothesis.
    Contains ZERO private sensor state (`Z`, `K`, `A`, `P_hist`).
    """

    hypothesis_id: str
    probe_bank: np.ndarray
    quiet_observable: np.ndarray
    quiet_radius: float
    cached_contrasts: np.ndarray
    contrast_radii: np.ndarray
    probe_dt: float
    probe_steps: int
    quiet_steps: int
    n_sites: int
    dim: int
    capture_simulated_steps: int
    causal_regime: str = "pre_onset_causal"
    is_pre_onset_causal: bool = True
    observability_tier: str = "external_displacement_only"
    radius_semantics: str = "deterministic_bounded_error"


@dataclass(frozen=True)
class ProbeSelectionResult:
    """Result of selecting the optimal hypothesis-directed probe(s) q* strictly from cached profiles."""

    hypothesis_i: str
    hypothesis_j: str
    selected_probe_indices: tuple[int, ...]
    selected_probes: np.ndarray
    all_probe_gaps: np.ndarray
    all_probe_margins: np.ndarray
    best_probe_index: int
    best_probe: np.ndarray
    best_gap: float
    best_margin: float
    best_combined_radius: float
    quiet_gap: float
    quiet_combined_radius: float
    quiet_ambiguous_by_lean_bound: bool
    certified_separable_by_lean_bound: bool
    uses_private_state: bool = False


@dataclass(frozen=True)
class DirectedDisambiguationResult:
    """Result of binary hypothesis disambiguation with exact step-cost and Lean-ball accounting."""

    selected_hypothesis_id: Optional[str]
    abstained: bool
    abstain_reason: str
    hypothesis_i: str
    hypothesis_j: str
    dist_to_i: float
    dist_to_j: float
    decision_margin: float
    in_certified_ball_i: bool
    in_certified_ball_j: bool
    method: str
    probe_selection: Optional[ProbeSelectionResult]
    used_probe_indices: tuple[int, ...]
    simulated_steps: int
    step_caps_observed: int
    causal_regime: str = "pre_onset_causal"
    is_pre_onset_causal: bool = True
    observability_tier: str = "external_displacement_only"


@dataclass(frozen=True)
class ShortlistDisambiguationResult:
    """Result of multi-hypothesis quiet shortlist followed by directed disambiguation on ambiguous top-2."""

    selected_hypothesis_id: Optional[str]
    abstained: bool
    abstain_reason: str
    quiet_top_id: str
    quiet_rival_id: str
    quiet_margin: float
    quiet_distances_by_id: dict[str, float]
    escalated_to_directed_probe: bool
    directed_result: Optional[DirectedDisambiguationResult]
    total_simulated_steps: int
    causal_regime: str = "pre_onset_causal"
    is_pre_onset_causal: bool = True
    observability_tier: str = "external_displacement_only"


# ---------------------------------------------------------------------------
# Frame Transport for External Cached Profiles (`O(D)`, `det(Q) = +/-1`)
# ---------------------------------------------------------------------------


def apply_orthogonal_frame_to_profile(
    profile: CachedHypothesisProfile,
    Q: Sequence[Sequence[float]] | np.ndarray,
) -> CachedHypothesisProfile:
    """
    Exact `O(D)` + improper-reflection (`det(Q) = -1`) frame transport on a `CachedHypothesisProfile`:
      `probe_bank -> probe_bank @ Q.T`, `quiet_observable -> quiet_observable @ Q.T`,
      `cached_contrasts -> cached_contrasts @ Q.T`, preserving scalar error radii exactly.
    """
    qm = _check_orth_matrix(Q, profile.dim, "Q")
    return CachedHypothesisProfile(
        hypothesis_id=profile.hypothesis_id,
        probe_bank=np.ascontiguousarray(profile.probe_bank @ qm.T, dtype=np.float64),
        quiet_observable=np.ascontiguousarray(profile.quiet_observable @ qm.T, dtype=np.float64),
        quiet_radius=float(profile.quiet_radius),
        cached_contrasts=np.ascontiguousarray(profile.cached_contrasts @ qm.T, dtype=np.float64),
        contrast_radii=profile.contrast_radii.copy(),
        probe_dt=float(profile.probe_dt),
        probe_steps=int(profile.probe_steps),
        quiet_steps=int(profile.quiet_steps),
        n_sites=int(profile.n_sites),
        dim=int(profile.dim),
        capture_simulated_steps=int(profile.capture_simulated_steps),
        causal_regime=profile.causal_regime,
        is_pre_onset_causal=bool(profile.is_pre_onset_causal),
        observability_tier=profile.observability_tier,
        radius_semantics=profile.radius_semantics,
    )


def align_profile_via_calibration_axes(
    profile: CachedHypothesisProfile,
    source_axes: Sequence[Sequence[float]] | np.ndarray,
    target_axes: Sequence[Sequence[float]] | np.ndarray,
) -> CachedHypothesisProfile:
    """
    Transport an external `CachedHypothesisProfile` across an unknown crossed orthogonal or
    reflected (`det = -1`) frame using ONLY public calibration axes (zero labels or private Z).
    """
    src = _check_f64_array(source_axes, "source_axes", ndim=2, allow_zero=False)
    tgt = _check_f64_array(target_axes, "target_axes", ndim=2, allow_zero=False)
    _require(src.shape == tgt.shape and src.shape[1] == profile.dim, "Calibration axis shape mismatch")
    _require(
        int(np.linalg.matrix_rank(src)) >= profile.dim and int(np.linalg.matrix_rank(tgt)) >= profile.dim,
        "Calibration axes must span full ambient dimension D for unique O(D) frame recovery",
    )
    u, _, vt = np.linalg.svd(src.T @ tgt)
    Q = vt.T @ u.T
    return apply_orthogonal_frame_to_profile(profile, Q)


# ---------------------------------------------------------------------------
# External Displacement Observation Primitives (`0`-Bit Parent Mutation)
# ---------------------------------------------------------------------------


def measure_external_quiet_observable(
    sensor: LivingZeroNNPerturbationSensor,
    *,
    dt: float = 0.1,
    quiet_steps: int = 1,
    n_repeats: int = 1,
    measurement_noise_std: float = 0.0,
    noise_rng: Optional[np.random.Generator] = None,
) -> tuple[np.ndarray, int, int]:
    """
    Observe the external quiet endogenous displacement `z_quiet_obs(quiet_steps * dt) - z_pre_obs`
    without reading private `K, A, P_hist` or mutating the parent sensor.
    Respects `sensor.config.living_k` / `sensor.config.living_a` so frozen static controls stay
    bit-exact frozen (`||dK|| == 0, ||dA|| == 0`) throughout measurement.
    When `measurement_noise_std > 0` and `noise_rng is None`, creates a fresh independent RNG
    per call (never reusing a fixed seed across separate cache/test calls) while advancing one
    shared RNG across all endpoints inside the call.
    """
    _require(isinstance(sensor, LivingZeroNNPerturbationSensor), "sensor must be LivingZeroNNPerturbationSensor")
    dt_v = _check_float(dt, "dt", lo=1e-4, hi=0.5)
    q_steps = _check_int(quiet_steps, "quiet_steps", lo=1, hi=200)
    reps = _check_int(n_repeats, "n_repeats", lo=1, hi=128)
    sigma = _check_float(measurement_noise_std, "measurement_noise_std", lo=0.0, hi=1.0)
    rng_use = (np.random.default_rng() if noise_rng is None else noise_rng) if sigma > 0.0 else None
    upd_couplings = bool(sensor.config.living_k or sensor.config.living_a)

    before_digest = sensor.state_digest()
    acc = np.zeros((sensor.N, sensor.D), dtype=np.float64)
    total_caps = 0
    for _ in range(reps):
        z_pre_obs = _observe_noisy_endpoints(sensor.Z, sigma, rng_use)
        quiet = sensor.clone()
        for _ in range(q_steps):
            info = quiet.stream_step(None, dt=dt_v, update_p_hist=False, update_couplings=upd_couplings)
            total_caps += int(info["step_caps"])
        z_post_obs = _observe_noisy_endpoints(quiet.Z, sigma, rng_use)
        acc += (z_post_obs - z_pre_obs)

    _require(sensor.state_digest() == before_digest, "Quiet observation mutated parent sensor state")
    return np.ascontiguousarray(acc / float(reps), dtype=np.float64), int(reps * q_steps), int(total_caps)


def measure_external_contrasts(
    sensor: LivingZeroNNPerturbationSensor,
    probes: Sequence[Sequence[float]] | np.ndarray,
    *,
    dt: float = 0.1,
    probe_steps: int = 1,
    n_repeats: int = 1,
    measurement_noise_std: float = 0.0,
    noise_rng: Optional[np.random.Generator] = None,
) -> tuple[np.ndarray, int, int]:
    """
    Execute read-only internal perturbations along `probes` `(B, D)` and subtract ONE shared fresh
    quiet clone per repeat (`ProbeSeparation.lean:6-8`), respecting `sensor.config.living_k` /
    `sensor.config.living_a` (keeping static controls bit-exact frozen) and `0`-bit parent mutation.
    When `measurement_noise_std > 0` and `noise_rng is None`, creates a fresh independent RNG per
    call while advancing that single RNG across all endpoints inside the call.

    Exact step cost: `n_repeats * (B + 1) * probe_steps` simulated clone steps.
    Returns `(contrasts (B, N, D), simulated_steps, step_caps)`.
    """
    _require(isinstance(sensor, LivingZeroNNPerturbationSensor), "sensor must be LivingZeroNNPerturbationSensor")
    P = _unit_rows_checked(probes, "probes")
    _require(P.shape[1] == sensor.D, f"probes dim {P.shape[1]} != sensor.D {sensor.D}")
    dt_v = _check_float(dt, "dt", lo=1e-4, hi=0.5)
    p_steps = _check_int(probe_steps, "probe_steps", lo=1, hi=200)
    reps = _check_int(n_repeats, "n_repeats", lo=1, hi=64)
    sigma = _check_float(measurement_noise_std, "measurement_noise_std", lo=0.0, hi=1.0)
    rng_use = (np.random.default_rng() if noise_rng is None else noise_rng) if sigma > 0.0 else None
    upd_couplings = bool(sensor.config.living_k or sensor.config.living_a)

    before_digest = sensor.state_digest()
    n_probes = P.shape[0]
    acc = np.zeros((n_probes, sensor.N, sensor.D), dtype=np.float64)
    total_caps = 0

    for _ in range(reps):
        quiet = sensor.clone()
        for _ in range(p_steps):
            q_info = quiet.stream_step(None, dt=dt_v, update_p_hist=False, update_couplings=upd_couplings)
            total_caps += int(q_info["step_caps"])
        z_quiet_obs = _observe_noisy_endpoints(quiet.Z, sigma, rng_use)

        for m in range(n_probes):
            drv = sensor.clone()
            for _ in range(p_steps):
                d_info = drv.stream_step(P[m], dt=dt_v, update_p_hist=False, update_couplings=upd_couplings)
                total_caps += int(d_info["step_caps"])
            z_drv_obs = _observe_noisy_endpoints(drv.Z, sigma, rng_use)
            acc[m] += (z_drv_obs - z_quiet_obs)

    _require(sensor.state_digest() == before_digest, "Contrast measurement mutated parent sensor state")
    sim_steps = int(reps * (n_probes + 1) * p_steps)
    return np.ascontiguousarray(acc / float(reps), dtype=np.float64), sim_steps, int(total_caps)


def capture_cached_hypothesis_profile(
    sensor: LivingZeroNNPerturbationSensor,
    hypothesis_id: str,
    *,
    probe_bank: Optional[Sequence[Sequence[float]] | np.ndarray] = None,
    probe_bank_is_precommitted_fixed: bool = False,
    config: Optional[HypothesisSensorConfig] = None,
    quiet_radius: Optional[float] = None,
    contrast_radii: Optional[Sequence[float] | np.ndarray] = None,
    measurement_noise_std: float = 0.0,
    expected_test_noise_std: float = 0.0,
    noise_rng: Optional[np.random.Generator] = None,
) -> CachedHypothesisProfile:
    """
    Capture an external-only cached pre-onset `CachedHypothesisProfile` for one stored hypothesis.
    Stores ONLY external quiet displacement, per-probe contrasts `R_i(q)`, and scalar error radii
    `r_i`, `eps_i(q)` (ZERO private `Z, K, A, P_hist` fields!).

    Radius semantics:
      - Explicit user-supplied `quiet_radius` / `contrast_radii` (or noiseless `sigma == 0`) are
        tagged `radius_semantics="deterministic_bounded_error"` for bounded-error `ProbeSeparation.lean`
        certification.
      - Auto-computed Gaussian radii `error_radius_scale * sqrt(2 * N * D * (sigma^2 + expected_test_noise_std^2))`
        are tagged `radius_semantics="gaussian_rms_empirical_scale"` (empirical RMS noise scale for
        noise-aware probe ranking, NOT a deterministic worst-case bound under unbounded Gaussian noise).
    """
    _require(isinstance(sensor, LivingZeroNNPerturbationSensor), "sensor must be LivingZeroNNPerturbationSensor")
    _require(isinstance(hypothesis_id, str) and len(hypothesis_id.strip()) > 0, "hypothesis_id must be non-empty str")
    cfg = HypothesisSensorConfig() if config is None else config
    _check_bool(probe_bank_is_precommitted_fixed, "probe_bank_is_precommitted_fixed")
    sigma = _check_float(measurement_noise_std, "measurement_noise_std", lo=0.0, hi=1.0)
    sigma_t = _check_float(expected_test_noise_std, "expected_test_noise_std", lo=0.0, hi=1.0)
    rng_use = (np.random.default_rng() if noise_rng is None else noise_rng) if sigma > 0.0 else None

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

    q_obs, q_steps_used, _ = measure_external_quiet_observable(
        sensor,
        dt=cfg.probe_dt,
        quiet_steps=cfg.quiet_steps,
        n_repeats=1,
        measurement_noise_std=sigma,
        noise_rng=rng_use,
    )
    contrasts, c_steps_used, _ = measure_external_contrasts(
        sensor,
        probes,
        dt=cfg.probe_dt,
        probe_steps=cfg.probe_steps,
        n_repeats=1,
        measurement_noise_std=sigma,
        noise_rng=rng_use,
    )

    # Combined cache-to-test Gaussian RMS discrepancy scale (empirical noise scale, not deterministic worst-case bound)
    default_rad = float(cfg.error_radius_scale) * math.sqrt(
        2.0 * float(sensor.N * sensor.D) * (sigma * sigma + sigma_t * sigma_t)
    )
    used_gaussian_rms = False
    if quiet_radius is None:
        q_rad = default_rad
        if sigma > 0.0 or sigma_t > 0.0:
            used_gaussian_rms = True
    else:
        q_rad = _check_float(quiet_radius, "quiet_radius", lo=0.0, hi=1e6)

    if contrast_radii is None:
        c_rads = np.full(probes.shape[0], default_rad, dtype=np.float64)
        if sigma > 0.0 or sigma_t > 0.0:
            used_gaussian_rms = True
    else:
        c_rads = _check_f64_array(contrast_radii, "contrast_radii", ndim=1, allow_zero=True)
        _require(c_rads.shape == (probes.shape[0],), f"contrast_radii shape {c_rads.shape} != ({probes.shape[0]},)")
        _require(bool(np.all(c_rads >= 0.0)), "contrast_radii must be non-negative")

    rad_sem = "gaussian_rms_empirical_scale" if used_gaussian_rms else "deterministic_bounded_error"
    return CachedHypothesisProfile(
        hypothesis_id=str(hypothesis_id),
        probe_bank=probes.copy(),
        quiet_observable=q_obs,
        quiet_radius=float(q_rad),
        cached_contrasts=contrasts,
        contrast_radii=c_rads.copy(),
        probe_dt=float(cfg.probe_dt),
        probe_steps=int(cfg.probe_steps),
        quiet_steps=int(cfg.quiet_steps),
        n_sites=int(sensor.N),
        dim=int(sensor.D),
        capture_simulated_steps=int(q_steps_used + c_steps_used),
        causal_regime=causal_reg,
        is_pre_onset_causal=is_causal,
        observability_tier="external_displacement_only",
        radius_semantics=rad_sem,
    )


# ---------------------------------------------------------------------------
# Pure External Hypothesis-Directed Probe Selection (ZERO Private State!)
# ---------------------------------------------------------------------------


def select_hypothesis_directed_probes(
    profile_i: CachedHypothesisProfile,
    profile_j: CachedHypothesisProfile,
    *,
    n_probes: int = 1,
    config: Optional[HypothesisSensorConfig] = None,
) -> ProbeSelectionResult:
    """
    Select the most informative internal perturbation(s) strictly from cached pre-onset responses
    (ZERO private-state ranking — does not accept a sensor object!):

        `q* = argmax_q ( ||R_i(q) - R_j(q)||_F - eps_i(q) - eps_j(q) )`

    Strictly `O(D)` + improper-reflection (`det(Q) = -1`) covariant: rotating both profiles by `Q`
    preserves every gap `||R_i(q) - R_j(q)||_F` and margin identically to float64 precision,
    selecting the identical probe index and covariant direction `q* @ Q.T`.
    """
    _require(isinstance(profile_i, CachedHypothesisProfile), "profile_i must be CachedHypothesisProfile")
    _require(isinstance(profile_j, CachedHypothesisProfile), "profile_j must be CachedHypothesisProfile")
    _require(profile_i.hypothesis_id != profile_j.hypothesis_id, "Competing hypotheses must have distinct IDs")
    _require(profile_i.probe_bank.shape == profile_j.probe_bank.shape, "Probe bank shape mismatch")
    _require(
        float(np.max(np.abs(profile_i.probe_bank - profile_j.probe_bank))) <= 1e-10,
        "Competing cached profiles must share an aligned probe bank",
    )
    _require(
        profile_i.cached_contrasts.shape == profile_j.cached_contrasts.shape,
        "Cached contrast shape mismatch",
    )
    _require(
        profile_i.probe_steps == profile_j.probe_steps
        and profile_i.quiet_steps == profile_j.quiet_steps
        and math.isclose(profile_i.probe_dt, profile_j.probe_dt, rel_tol=0.0, abs_tol=1e-12),
        "Competing cached profiles must share identical (probe_dt, probe_steps, quiet_steps)",
    )
    cfg = HypothesisSensorConfig() if config is None else config
    m_total = int(profile_i.probe_bank.shape[0])
    k_sel = _check_int(n_probes, "n_probes", lo=1, hi=m_total)

    # Exact Lean ProbeSeparation.lean gap and margin across all candidate directions q in Q
    diffs = profile_i.cached_contrasts - profile_j.cached_contrasts  # (M, N, D)
    gaps = np.linalg.norm(diffs.reshape(m_total, -1), axis=1)  # (M,)
    combined_radii = profile_i.contrast_radii + profile_j.contrast_radii  # (M,)
    margins = gaps - combined_radii  # (M,)

    # Deterministic descending selection (tie-breaking by stable index order -> strictly O(D) covariant!)
    order = sorted(range(m_total), key=lambda idx: (-float(margins[idx]), idx))
    chosen = tuple(order[:k_sel])
    best_idx = chosen[0]

    # Conservative IEEE-754 boundary tolerance `_EPS = 1e-12` prevents 1-ULP roundoff from
    # certifying exact contact boundaries (`gap == r_i + r_j`).
    quiet_gap = float(np.linalg.norm(profile_i.quiet_observable - profile_j.quiet_observable))
    quiet_comb_r = float(profile_i.quiet_radius + profile_j.quiet_radius)
    quiet_ambig = bool(quiet_gap <= quiet_comb_r + _EPS)
    cert_sep = bool(float(margins[best_idx]) > max(float(cfg.min_certified_margin), _EPS))

    return ProbeSelectionResult(
        hypothesis_i=profile_i.hypothesis_id,
        hypothesis_j=profile_j.hypothesis_id,
        selected_probe_indices=chosen,
        selected_probes=np.ascontiguousarray(profile_i.probe_bank[list(chosen)], dtype=np.float64),
        all_probe_gaps=np.ascontiguousarray(gaps, dtype=np.float64),
        all_probe_margins=np.ascontiguousarray(margins, dtype=np.float64),
        best_probe_index=int(best_idx),
        best_probe=np.ascontiguousarray(profile_i.probe_bank[best_idx].copy(), dtype=np.float64),
        best_gap=float(gaps[best_idx]),
        best_margin=float(margins[best_idx]),
        best_combined_radius=float(combined_radii[best_idx]),
        quiet_gap=quiet_gap,
        quiet_combined_radius=quiet_comb_r,
        quiet_ambiguous_by_lean_bound=quiet_ambig,
        certified_separable_by_lean_bound=cert_sep,
        uses_private_state=False,
    )


# ---------------------------------------------------------------------------
# Head-to-Head Disambiguation Execution: Directed vs Quiet vs Uniform
# ---------------------------------------------------------------------------


def _decide_from_distances(
    *,
    hypothesis_i: str,
    hypothesis_j: str,
    dist_i: float,
    dist_j: float,
    ball_i: float,
    ball_j: float,
    cfg: HypothesisSensorConfig,
    force_abstain_reason: str = "",
) -> tuple[Optional[str], bool, str, bool, bool]:
    in_bi = bool(dist_i <= ball_i)
    in_bj = bool(dist_j <= ball_j)
    if force_abstain_reason:
        return None, True, force_abstain_reason, in_bi, in_bj
    if cfg.require_ball_membership:
        if in_bi and not in_bj:
            return hypothesis_i, False, "", in_bi, in_bj
        if in_bj and not in_bi:
            return hypothesis_j, False, "", in_bi, in_bj
        reason = "BOTH_IN_CERTIFIED_BALLS" if (in_bi and in_bj) else "OUTSIDE_BOTH_CERTIFIED_BALLS"
        return None, True, reason, in_bi, in_bj

    margin = abs(dist_j - dist_i)
    if margin <= float(cfg.decision_margin_floor):
        return None, True, "AMBIGUOUS_DISTANCE_TIE", in_bi, in_bj
    winner = hypothesis_i if dist_i < dist_j else hypothesis_j
    return winner, False, "", in_bi, in_bj


def disambiguate_hypotheses_directed(
    sensor: LivingZeroNNPerturbationSensor,
    profile_i: CachedHypothesisProfile,
    profile_j: CachedHypothesisProfile,
    *,
    n_probes: int = 1,
    config: Optional[HypothesisSensorConfig] = None,
    measurement_noise_std: float = 0.0,
    noise_rng: Optional[np.random.Generator] = None,
) -> DirectedDisambiguationResult:
    """
    Hypothesis-directed internal sensing:
      1. Select `q*` (or top-`n_probes`) strictly from cached pre-onset profiles `(profile_i, profile_j)`.
      2. Execute ONLY those `n_probes` perturbations + 1 shared quiet clone on `sensor.clone()`
         (exact cost `(n_probes + 1) * probe_steps`; `0`-bit parent mutation).
      3. Disambiguate `i` vs `j` purely from measured external contrasts.
    """
    cfg = HypothesisSensorConfig() if config is None else config
    _require(isinstance(sensor, LivingZeroNNPerturbationSensor), "sensor must be LivingZeroNNPerturbationSensor")
    _require(
        profile_i.n_sites == sensor.N and profile_j.n_sites == sensor.N and profile_i.dim == sensor.D and profile_j.dim == sensor.D,
        "Profile shape must match sensor (N, D)",
    )
    _require(
        profile_i.probe_steps == cfg.probe_steps and profile_j.probe_steps == cfg.probe_steps,
        "Profile probe_steps must match config.probe_steps",
    )
    _require(
        math.isclose(profile_i.probe_dt, cfg.probe_dt, rel_tol=0.0, abs_tol=1e-12)
        and math.isclose(profile_j.probe_dt, cfg.probe_dt, rel_tol=0.0, abs_tol=1e-12),
        "Profile probe_dt must match config.probe_dt",
    )
    sel = select_hypothesis_directed_probes(profile_i, profile_j, n_probes=n_probes, config=cfg)

    if cfg.require_certified_margin and (not sel.certified_separable_by_lean_bound):
        return DirectedDisambiguationResult(
            selected_hypothesis_id=None,
            abstained=True,
            abstain_reason="UNCERTIFIED_PROBE_MARGIN",
            hypothesis_i=profile_i.hypothesis_id,
            hypothesis_j=profile_j.hypothesis_id,
            dist_to_i=0.0,
            dist_to_j=0.0,
            decision_margin=0.0,
            in_certified_ball_i=False,
            in_certified_ball_j=False,
            method=f"hypothesis_directed_b{n_probes}_m{cfg.probe_steps}",
            probe_selection=sel,
            used_probe_indices=sel.selected_probe_indices,
            simulated_steps=0,
            step_caps_observed=0,
            causal_regime="pre_onset_causal" if (profile_i.is_pre_onset_causal and profile_j.is_pre_onset_causal) else "custom_probe_bank_unverified",
            is_pre_onset_causal=bool(profile_i.is_pre_onset_causal and profile_j.is_pre_onset_causal),
            observability_tier="external_displacement_only",
        )

    meas, sim_steps, caps = measure_external_contrasts(
        sensor,
        sel.selected_probes,
        dt=cfg.probe_dt,
        probe_steps=cfg.probe_steps,
        n_repeats=1,
        measurement_noise_std=measurement_noise_std,
        noise_rng=noise_rng,
    )
    idxs = list(sel.selected_probe_indices)
    ref_i = profile_i.cached_contrasts[idxs]
    ref_j = profile_j.cached_contrasts[idxs]
    # Frobenius distance over selected probe contrast stack
    dist_i = float(np.linalg.norm(meas - ref_i))
    dist_j = float(np.linalg.norm(meas - ref_j))
    ball_i = float(np.linalg.norm(profile_i.contrast_radii[idxs]))
    ball_j = float(np.linalg.norm(profile_j.contrast_radii[idxs]))

    winner, abstained, reason, in_bi, in_bj = _decide_from_distances(
        hypothesis_i=profile_i.hypothesis_id,
        hypothesis_j=profile_j.hypothesis_id,
        dist_i=dist_i,
        dist_j=dist_j,
        ball_i=ball_i,
        ball_j=ball_j,
        cfg=cfg,
    )
    causal_ok = bool(profile_i.is_pre_onset_causal and profile_j.is_pre_onset_causal)
    return DirectedDisambiguationResult(
        selected_hypothesis_id=winner,
        abstained=abstained,
        abstain_reason=reason,
        hypothesis_i=profile_i.hypothesis_id,
        hypothesis_j=profile_j.hypothesis_id,
        dist_to_i=dist_i,
        dist_to_j=dist_j,
        decision_margin=abs(dist_j - dist_i),
        in_certified_ball_i=in_bi,
        in_certified_ball_j=in_bj,
        method=f"hypothesis_directed_b{n_probes}_m{cfg.probe_steps}",
        probe_selection=sel,
        used_probe_indices=sel.selected_probe_indices,
        simulated_steps=int(sim_steps),
        step_caps_observed=int(caps),
        causal_regime="pre_onset_causal" if causal_ok else "custom_probe_bank_unverified",
        is_pre_onset_causal=causal_ok,
        observability_tier="external_displacement_only",
    )


def disambiguate_hypotheses_quiet_matched(
    sensor: LivingZeroNNPerturbationSensor,
    profile_i: CachedHypothesisProfile,
    profile_j: CachedHypothesisProfile,
    *,
    target_steps: int,
    config: Optional[HypothesisSensorConfig] = None,
    measurement_noise_std: float = 0.0,
    noise_rng: Optional[np.random.Generator] = None,
) -> DirectedDisambiguationResult:
    """
    Matched-budget quiet observation control (`ProbeSeparation.lean` `QuietIdentifies`):
    averages repeated quiet endogenous displacement reads consuming `<= target_steps` clone steps
    (exact `n_repeats = max(1, target_steps // quiet_steps)`). Zero driven probes, zero private state.
    """
    cfg = HypothesisSensorConfig() if config is None else config
    _require(isinstance(sensor, LivingZeroNNPerturbationSensor), "sensor must be LivingZeroNNPerturbationSensor")
    _require(isinstance(profile_i, CachedHypothesisProfile) and isinstance(profile_j, CachedHypothesisProfile), "Profiles must be CachedHypothesisProfile")
    _require(profile_i.hypothesis_id != profile_j.hypothesis_id, "Competing hypotheses must have distinct IDs")
    _require(
        profile_i.n_sites == sensor.N and profile_j.n_sites == sensor.N and profile_i.dim == sensor.D and profile_j.dim == sensor.D,
        "Profile shape must match sensor (N, D)",
    )
    _require(
        profile_i.quiet_steps == cfg.quiet_steps and profile_j.quiet_steps == cfg.quiet_steps,
        "Profile quiet_steps must match config.quiet_steps",
    )
    _require(
        math.isclose(profile_i.probe_dt, cfg.probe_dt, rel_tol=0.0, abs_tol=1e-12)
        and math.isclose(profile_j.probe_dt, cfg.probe_dt, rel_tol=0.0, abs_tol=1e-12),
        "Profile probe_dt must match config.probe_dt",
    )
    t_steps = _check_int(target_steps, "target_steps", lo=1, hi=2000)
    _require(
        t_steps >= int(cfg.quiet_steps),
        f"target_steps={t_steps} < quiet_steps={cfg.quiet_steps}; cannot satisfy matched quiet budget without overspending",
    )
    n_reps = t_steps // int(cfg.quiet_steps)
    q_obs, sim_steps, caps = measure_external_quiet_observable(
        sensor,
        dt=cfg.probe_dt,
        quiet_steps=cfg.quiet_steps,
        n_repeats=n_reps,
        measurement_noise_std=measurement_noise_std,
        noise_rng=noise_rng,
    )
    dist_i = float(np.linalg.norm(q_obs - profile_i.quiet_observable))
    dist_j = float(np.linalg.norm(q_obs - profile_j.quiet_observable))
    # Worst-case quiet radius matches `ProbeSeparation.lean` `QuietIdentifies` (unaffected by repetition).
    winner, abstained, reason, in_bi, in_bj = _decide_from_distances(
        hypothesis_i=profile_i.hypothesis_id,
        hypothesis_j=profile_j.hypothesis_id,
        dist_i=dist_i,
        dist_j=dist_j,
        ball_i=profile_i.quiet_radius,
        ball_j=profile_j.quiet_radius,
        cfg=cfg,
    )
    causal_ok = bool(profile_i.is_pre_onset_causal and profile_j.is_pre_onset_causal)
    return DirectedDisambiguationResult(
        selected_hypothesis_id=winner,
        abstained=abstained,
        abstain_reason=reason,
        hypothesis_i=profile_i.hypothesis_id,
        hypothesis_j=profile_j.hypothesis_id,
        dist_to_i=dist_i,
        dist_to_j=dist_j,
        decision_margin=abs(dist_j - dist_i),
        in_certified_ball_i=in_bi,
        in_certified_ball_j=in_bj,
        method=f"quiet_matched_r{n_reps}_q{cfg.quiet_steps}",
        probe_selection=None,
        used_probe_indices=(),
        simulated_steps=int(sim_steps),
        step_caps_observed=int(caps),
        causal_regime="pre_onset_causal" if causal_ok else "custom_probe_bank_unverified",
        is_pre_onset_causal=causal_ok,
        observability_tier="external_displacement_only",
    )


def disambiguate_hypotheses_uniform_matched(
    sensor: LivingZeroNNPerturbationSensor,
    profile_i: CachedHypothesisProfile,
    profile_j: CachedHypothesisProfile,
    *,
    probe_indices: Sequence[int],
    config: Optional[HypothesisSensorConfig] = None,
    measurement_noise_std: float = 0.0,
    noise_rng: Optional[np.random.Generator] = None,
) -> DirectedDisambiguationResult:
    """
    Matched-budget non-adaptive uniform probing control: executes the specified non-adaptive
    `probe_indices` from `profile_i.probe_bank` at identical `(len(probe_indices) + 1) * probe_steps`
    sensing cost (isolating the exact causal gain of hypothesis-directed `q*` selection!).
    """
    cfg = HypothesisSensorConfig() if config is None else config
    _require(isinstance(sensor, LivingZeroNNPerturbationSensor), "sensor must be LivingZeroNNPerturbationSensor")
    _require(isinstance(profile_i, CachedHypothesisProfile) and isinstance(profile_j, CachedHypothesisProfile), "Profiles must be CachedHypothesisProfile")
    _require(profile_i.hypothesis_id != profile_j.hypothesis_id, "Competing hypotheses must have distinct IDs")
    _require(
        profile_i.n_sites == sensor.N and profile_j.n_sites == sensor.N and profile_i.dim == sensor.D and profile_j.dim == sensor.D,
        "Profile shape must match sensor (N, D)",
    )
    _require(
        profile_i.probe_steps == cfg.probe_steps and profile_j.probe_steps == cfg.probe_steps,
        "Profile probe_steps must match config.probe_steps",
    )
    _require(
        math.isclose(profile_i.probe_dt, cfg.probe_dt, rel_tol=0.0, abs_tol=1e-12)
        and math.isclose(profile_j.probe_dt, cfg.probe_dt, rel_tol=0.0, abs_tol=1e-12),
        "Profile probe_dt must match config.probe_dt",
    )
    _require(profile_i.probe_bank.shape == profile_j.probe_bank.shape, "Probe bank shape mismatch")
    _require(
        float(np.max(np.abs(profile_i.probe_bank - profile_j.probe_bank))) <= 1e-10,
        "Competing cached profiles must share an aligned probe bank",
    )
    _require(len(probe_indices) >= 1, "probe_indices must be non-empty")
    m_total = int(profile_i.probe_bank.shape[0])
    idxs = tuple(_check_int(idx, "probe_index", lo=0, hi=m_total - 1) for idx in probe_indices)
    _require(len(set(idxs)) == len(idxs), "probe_indices must be distinct")
    selected_probes = profile_i.probe_bank[list(idxs)]

    meas, sim_steps, caps = measure_external_contrasts(
        sensor,
        selected_probes,
        dt=cfg.probe_dt,
        probe_steps=cfg.probe_steps,
        n_repeats=1,
        measurement_noise_std=measurement_noise_std,
        noise_rng=noise_rng,
    )
    ref_i = profile_i.cached_contrasts[list(idxs)]
    ref_j = profile_j.cached_contrasts[list(idxs)]
    dist_i = float(np.linalg.norm(meas - ref_i))
    dist_j = float(np.linalg.norm(meas - ref_j))
    ball_i = float(np.linalg.norm(profile_i.contrast_radii[list(idxs)]))
    ball_j = float(np.linalg.norm(profile_j.contrast_radii[list(idxs)]))

    winner, abstained, reason, in_bi, in_bj = _decide_from_distances(
        hypothesis_i=profile_i.hypothesis_id,
        hypothesis_j=profile_j.hypothesis_id,
        dist_i=dist_i,
        dist_j=dist_j,
        ball_i=ball_i,
        ball_j=ball_j,
        cfg=cfg,
    )
    causal_ok = bool(profile_i.is_pre_onset_causal and profile_j.is_pre_onset_causal)
    return DirectedDisambiguationResult(
        selected_hypothesis_id=winner,
        abstained=abstained,
        abstain_reason=reason,
        hypothesis_i=profile_i.hypothesis_id,
        hypothesis_j=profile_j.hypothesis_id,
        dist_to_i=dist_i,
        dist_to_j=dist_j,
        decision_margin=abs(dist_j - dist_i),
        in_certified_ball_i=in_bi,
        in_certified_ball_j=in_bj,
        method=f"uniform_matched_b{len(idxs)}_m{cfg.probe_steps}",
        probe_selection=None,
        used_probe_indices=idxs,
        simulated_steps=int(sim_steps),
        step_caps_observed=int(caps),
        causal_regime="pre_onset_causal" if causal_ok else "custom_probe_bank_unverified",
        is_pre_onset_causal=causal_ok,
        observability_tier="external_displacement_only",
    )


def select_and_disambiguate_from_bank(
    sensor: LivingZeroNNPerturbationSensor,
    profiles_by_id: Mapping[str, CachedHypothesisProfile],
    *,
    n_probes: int = 1,
    config: Optional[HypothesisSensorConfig] = None,
    always_disambiguate_top2: bool = False,
    measurement_noise_std: float = 0.0,
    noise_rng: Optional[np.random.Generator] = None,
) -> ShortlistDisambiguationResult:
    """
    End-to-end Core Track D3 entry point:
      1. Quiet shortlist over all external cached profiles (`quiet_steps` clone steps).
      2. Identify the top-2 closest hypotheses `(top_id, rival_id)` and quiet margin `d_rival - d_top`.
      3. If quiet is ambiguous (`quiet_margin < cfg.quiet_ambiguity_margin_floor` or Lean quiet balls
         overlap or `always_disambiguate_top2=True`), invoke `disambiguate_hypotheses_directed`
         strictly on `(profiles_by_id[top_id], profiles_by_id[rival_id])`.
    """
    _require(isinstance(sensor, LivingZeroNNPerturbationSensor), "sensor must be LivingZeroNNPerturbationSensor")
    _require(len(profiles_by_id) >= 2, "Need at least 2 cached hypotheses")
    cfg = HypothesisSensorConfig() if config is None else config
    for hid, prof in profiles_by_id.items():
        _require(isinstance(prof, CachedHypothesisProfile), f"Profile {hid} must be CachedHypothesisProfile")
        _require(prof.n_sites == sensor.N and prof.dim == sensor.D, f"Profile {hid} shape mismatch")
        _require(prof.quiet_steps == cfg.quiet_steps, f"Profile {hid} quiet_steps != config.quiet_steps")
        _require(prof.probe_steps == cfg.probe_steps, f"Profile {hid} probe_steps != config.probe_steps")
        _require(
            math.isclose(prof.probe_dt, cfg.probe_dt, rel_tol=0.0, abs_tol=1e-12),
            f"Profile {hid} probe_dt != config.probe_dt",
        )
    all_causal = all(bool(prof.is_pre_onset_causal) for prof in profiles_by_id.values())
    sigma = _check_float(measurement_noise_std, "measurement_noise_std", lo=0.0, hi=1.0)
    rng_use = (np.random.default_rng() if noise_rng is None else noise_rng) if sigma > 0.0 else None

    q_obs, q_steps, _ = measure_external_quiet_observable(
        sensor,
        dt=cfg.probe_dt,
        quiet_steps=cfg.quiet_steps,
        n_repeats=1,
        measurement_noise_std=sigma,
        noise_rng=rng_use,
    )
    dists = {
        str(hid): float(np.linalg.norm(q_obs - prof.quiet_observable))
        for hid, prof in profiles_by_id.items()
    }
    ordered = sorted(dists.items(), key=lambda kv: (kv[1], kv[0]))
    top_id, top_d = ordered[0]
    rival_id, rival_d = ordered[1]
    quiet_margin = float(rival_d - top_d)

    p_top = profiles_by_id[top_id]
    p_riv = profiles_by_id[rival_id]
    quiet_pair_gap = float(np.linalg.norm(p_top.quiet_observable - p_riv.quiet_observable))
    lean_quiet_overlap = quiet_pair_gap <= float(p_top.quiet_radius + p_riv.quiet_radius) + _EPS

    need_probe = bool(always_disambiguate_top2 or lean_quiet_overlap or (quiet_margin < float(cfg.quiet_ambiguity_margin_floor)))
    if not need_probe:
        if cfg.require_ball_membership:
            in_top = bool(top_d <= float(p_top.quiet_radius))
            in_riv = bool(rival_d <= float(p_riv.quiet_radius))
            if not (in_top and not in_riv):
                reason = "BOTH_IN_CERTIFIED_QUIET_BALLS" if (in_top and in_riv) else "OUTSIDE_CERTIFIED_QUIET_BALL"
                return ShortlistDisambiguationResult(
                    selected_hypothesis_id=None,
                    abstained=True,
                    abstain_reason=reason,
                    quiet_top_id=top_id,
                    quiet_rival_id=rival_id,
                    quiet_margin=quiet_margin,
                    quiet_distances_by_id=dists,
                    escalated_to_directed_probe=False,
                    directed_result=None,
                    total_simulated_steps=int(q_steps),
                    causal_regime="pre_onset_causal" if all_causal else "custom_probe_bank_unverified",
                    is_pre_onset_causal=all_causal,
                    observability_tier="external_displacement_only",
                )
        return ShortlistDisambiguationResult(
            selected_hypothesis_id=top_id,
            abstained=False,
            abstain_reason="",
            quiet_top_id=top_id,
            quiet_rival_id=rival_id,
            quiet_margin=quiet_margin,
            quiet_distances_by_id=dists,
            escalated_to_directed_probe=False,
            directed_result=None,
            total_simulated_steps=int(q_steps),
            causal_regime="pre_onset_causal" if all_causal else "custom_probe_bank_unverified",
            is_pre_onset_causal=all_causal,
            observability_tier="external_displacement_only",
        )

    dir_res = disambiguate_hypotheses_directed(
        sensor,
        p_top,
        p_riv,
        n_probes=n_probes,
        config=cfg,
        measurement_noise_std=sigma,
        noise_rng=rng_use,
    )
    return ShortlistDisambiguationResult(
        selected_hypothesis_id=dir_res.selected_hypothesis_id,
        abstained=dir_res.abstained,
        abstain_reason=dir_res.abstain_reason,
        quiet_top_id=top_id,
        quiet_rival_id=rival_id,
        quiet_margin=quiet_margin,
        quiet_distances_by_id=dists,
        escalated_to_directed_probe=True,
        directed_result=dir_res,
        total_simulated_steps=int(q_steps + dir_res.simulated_steps),
        causal_regime=dir_res.causal_regime,
        is_pre_onset_causal=dir_res.is_pre_onset_causal,
        observability_tier="external_displacement_only",
    )


class HypothesisDirectedSensor:
    """Ergonomic Core Track D3 wrapper around the v17 hypothesis-directed sensing primitives."""

    def __init__(self, config: Optional[HypothesisSensorConfig] = None) -> None:
        self.config = HypothesisSensorConfig() if config is None else config

    def capture_profile(
        self,
        sensor: LivingZeroNNPerturbationSensor,
        hypothesis_id: str,
        *,
        probe_bank: Optional[np.ndarray] = None,
        probe_bank_is_precommitted_fixed: bool = False,
        quiet_radius: Optional[float] = None,
        contrast_radii: Optional[np.ndarray] = None,
        measurement_noise_std: float = 0.0,
        expected_test_noise_std: float = 0.0,
        noise_rng: Optional[np.random.Generator] = None,
    ) -> CachedHypothesisProfile:
        return capture_cached_hypothesis_profile(
            sensor,
            hypothesis_id,
            probe_bank=probe_bank,
            probe_bank_is_precommitted_fixed=probe_bank_is_precommitted_fixed,
            config=self.config,
            quiet_radius=quiet_radius,
            contrast_radii=contrast_radii,
            measurement_noise_std=measurement_noise_std,
            expected_test_noise_std=expected_test_noise_std,
            noise_rng=noise_rng,
        )

    def select_probes(
        self,
        profile_i: CachedHypothesisProfile,
        profile_j: CachedHypothesisProfile,
        *,
        n_probes: int = 1,
    ) -> ProbeSelectionResult:
        return select_hypothesis_directed_probes(profile_i, profile_j, n_probes=n_probes, config=self.config)

    def disambiguate_pair(
        self,
        sensor: LivingZeroNNPerturbationSensor,
        profile_i: CachedHypothesisProfile,
        profile_j: CachedHypothesisProfile,
        *,
        n_probes: int = 1,
        measurement_noise_std: float = 0.0,
        noise_rng: Optional[np.random.Generator] = None,
    ) -> DirectedDisambiguationResult:
        return disambiguate_hypotheses_directed(
            sensor,
            profile_i,
            profile_j,
            n_probes=n_probes,
            config=self.config,
            measurement_noise_std=measurement_noise_std,
            noise_rng=noise_rng,
        )

    def disambiguate_from_bank(
        self,
        sensor: LivingZeroNNPerturbationSensor,
        profiles_by_id: Mapping[str, CachedHypothesisProfile],
        *,
        n_probes: int = 1,
        always_disambiguate_top2: bool = False,
        measurement_noise_std: float = 0.0,
        noise_rng: Optional[np.random.Generator] = None,
    ) -> ShortlistDisambiguationResult:
        return select_and_disambiguate_from_bank(
            sensor,
            profiles_by_id,
            n_probes=n_probes,
            config=self.config,
            always_disambiguate_top2=always_disambiguate_top2,
            measurement_noise_std=measurement_noise_std,
            noise_rng=noise_rng,
        )


# ---------------------------------------------------------------------------
# Direct Lean 4 Theorem Audits (`ProbeSeparation.lean` & `ChiralSurvival.lean`)
# ---------------------------------------------------------------------------


def verify_probe_separation_lean_bounds(
    profile_i: CachedHypothesisProfile,
    profile_j: CachedHypothesisProfile,
    selection: ProbeSelectionResult,
    *,
    z_true_i: Optional[np.ndarray] = None,
    z_true_j: Optional[np.ndarray] = None,
    beta_in: float = 0.95,
    min_certified_margin: float = 0.0,
) -> dict[str, Any]:
    """
    Offline oracle audit of `ProbeSeparation.lean` directly (never invoked by runtime sensing):
      1. `probe_no_decision` / `probe_overlap`: `quiet_ambiguous == (quiet_gap <= r_i + r_j + _EPS)`
         (where `_EPS = 1e-12` is a conservative IEEE-754 boundary tolerance).
      2. `probe_resolution_iff`: explicitly evaluates the FULL Lean conjunction
         `ProbeResolves u v q r s a b <==> (quiet_gap <= r_i + r_j + _EPS) AND (contrast_gap > a + b + tol)`
         and checks consistency with `selection.quiet_ambiguous_by_lean_bound` and
         `selection.certified_separable_by_lean_bound`.
      3. Ideal single-site tangent inequality from `probe_illuminated_separation` (`ProbeSeparation.lean:128-160`):
         when exact pre-probe unit anchors `(z_true_i, z_true_j)` are supplied, verifies at every
         positively illuminated site `k` along `q*` the ideal tangent inequality:
           `dist(z_i, z_j) * <z_i, q*> * m <= 4 * ||g_i * tangent(z_i, q*) - g_j * tangent(z_j, q*)||`
         (reported explicitly as the ideal single-site tangent inequality, distinct from nonlinear
         finite-step contrast evolution).
    """
    q_gap_re = float(np.linalg.norm(profile_i.quiet_observable - profile_j.quiet_observable))
    q_rad_re = float(profile_i.quiet_radius + profile_j.quiet_radius)
    quiet_overlap_re = bool(q_gap_re <= q_rad_re + _EPS)
    no_dec_match = bool(selection.quiet_ambiguous_by_lean_bound == quiet_overlap_re)

    idx = selection.best_probe_index
    c_gap_re = float(np.linalg.norm(profile_i.cached_contrasts[idx] - profile_j.cached_contrasts[idx]))
    c_rad_re = float(profile_i.contrast_radii[idx] + profile_j.contrast_radii[idx])
    margin_re = c_gap_re - c_rad_re
    tol = max(float(min_certified_margin), _EPS)
    active_sep_re = bool(margin_re > tol)
    probe_resolves_eval = bool(quiet_overlap_re and active_sep_re)
    sel_resolves = bool(selection.quiet_ambiguous_by_lean_bound and selection.certified_separable_by_lean_bound)

    res_iff_match = bool(
        math.isclose(selection.best_gap, c_gap_re, rel_tol=1e-12, abs_tol=1e-15)
        and math.isclose(selection.best_margin, margin_re, rel_tol=1e-12, abs_tol=1e-15)
        and (selection.certified_separable_by_lean_bound == active_sep_re)
        and (probe_resolves_eval == sel_resolves)
    )

    n_illum_checked = 0
    n_illum_sat = 0
    max_illum_viol = 0.0
    if z_true_i is not None and z_true_j is not None:
        Zi = _unit_rows_checked(z_true_i, "z_true_i")
        Zj = _unit_rows_checked(z_true_j, "z_true_j")
        _require(Zi.shape == Zj.shape and Zi.shape[1] == profile_i.dim, "Anchor shape mismatch")
        q = selection.best_probe
        for k in range(Zi.shape[0]):
            zi, zj = Zi[k], Zj[k]
            ai = float(np.dot(zi, q))
            aj = float(np.dot(zj, q))
            if ai <= 1e-8 or aj <= 1e-8:
                continue
            ti = q - ai * zi
            tj = q - aj * zj
            if float(np.linalg.norm(ti)) <= 1e-8 or float(np.linalg.norm(tj)) <= 1e-8:
                continue
            ui = (float(beta_in) * ai * ai) * ti
            vj = (float(beta_in) * aj * aj) * tj
            m_floor = min(float(np.linalg.norm(ui)), float(np.linalg.norm(vj)))
            if m_floor <= 1e-12:
                continue
            lhs = float(np.linalg.norm(zi - zj)) * ai * m_floor
            rhs = 4.0 * float(np.linalg.norm(ui - vj))
            n_illum_checked += 1
            if lhs <= rhs + 1e-12:
                n_illum_sat += 1
            max_illum_viol = max(max_illum_viol, max(0.0, lhs - rhs))

    return {
        "probe_no_decision_consistent": no_dec_match,
        "probe_resolves_premise_quiet_overlap": quiet_overlap_re,
        "probe_resolves_premise_active_margin": active_sep_re,
        "probe_resolves_evaluated": probe_resolves_eval,
        "probe_resolution_iff_consistent": res_iff_match,
        "ideal_tangent_illuminated_sites_checked": int(n_illum_checked),
        "ideal_tangent_illuminated_sites_satisfied": int(n_illum_sat),
        "ideal_tangent_illuminated_all_satisfied": bool(n_illum_checked == 0 or n_illum_sat == n_illum_checked),
        "ideal_tangent_max_violation": float(max_illum_viol),
    }


def _chiral_field_mat(W: np.ndarray, Z: np.ndarray) -> np.ndarray:
    """Exact `ChiralSurvival.lean:155-159` `chiralField W z i = tangent (z i) (sum_j W i j * z j)`."""
    rows = W @ Z
    return rows - np.sum(rows * Z, axis=1, keepdims=True) * Z


def _chiral_cost_vec(W: np.ndarray, X: np.ndarray, Z: np.ndarray, Z_hat: np.ndarray) -> np.ndarray:
    """Exact `ChiralSurvival.lean:198-199` `chiralCost W X z x i`."""
    d_pose = np.linalg.norm(Z - Z_hat, axis=1)  # (N,)
    abs_w = np.abs(W)
    abs_dw = np.abs(W - X)
    # sum_j (|W_ij - X_ij| + |W_ij| * (||z_j - x_j|| + 2 * ||z_i - x_i||))
    return np.sum(abs_dw, axis=1) + (abs_w @ d_pose) + 2.0 * d_pose * np.sum(abs_w, axis=1)


def verify_chiral_survival_lean_bounds(
    sensor_a: LivingZeroNNPerturbationSensor,
    sensor_b: LivingZeroNNPerturbationSensor,
    *,
    frame_Q: Sequence[Sequence[float]] | np.ndarray,
    site_perm: Sequence[int],
    bond_pert_eps: float = 1e-3,
    pose_pert_delta: float = 1e-3,
    seed: int = 0,
) -> dict[str, Any]:
    """
    Offline oracle audit of `ChiralSurvival.lean:35-258` directly on live ZeroNN sensors
    (never invoked by runtime sensing or hypothesis ranking):
      1. `chiral_skew`: `A + A^T == 0` and `diag(A) == 0`.
      2. `chiral_covariant`: exact `O(D)` + improper-reflection (`det(Q) = -1`) AND site-permutation
         covariance `chiralField(P W P^T, P Z Q^T) == P chiralField(W, Z) Q^T`.
      3. `chiral_field_margin`: `||chiralField(W, z, i) - chiralField(X, x, i)|| <= chiralCost(W, X, z, x, i)`
         and margin preservation `tau + cost_a + cost_b < ||F_a - F_b|| ==> tau < ||F_a' - F_b'||`.
    """
    _require(isinstance(sensor_a, LivingZeroNNPerturbationSensor), "sensor_a must be LivingZeroNNPerturbationSensor")
    _require(isinstance(sensor_b, LivingZeroNNPerturbationSensor), "sensor_b must be LivingZeroNNPerturbationSensor")
    _require(sensor_a.N == sensor_b.N and sensor_a.D == sensor_b.D, "Sensor shape mismatch")
    n, d = sensor_a.N, sensor_a.D
    qm = _check_orth_matrix(frame_Q, d, "frame_Q")
    perm = [int(x) for x in site_perm]
    _require(sorted(perm) == list(range(n)), "site_perm must be a permutation of range(N)")

    # 1. chiral_skew
    skew_err = float(
        max(
            np.max(np.abs(sensor_a.A + sensor_a.A.T)),
            np.max(np.abs(np.diag(sensor_a.A))),
            np.max(np.abs(sensor_b.A + sensor_b.A.T)),
            np.max(np.abs(np.diag(sensor_b.A))),
        )
    )

    # 2. chiral_covariant (with effective chiral matrix W = lambda_a * A_eff)
    Wa = float(sensor_a.config.lambda_a) * sensor_a._effective_a()
    Wb = float(sensor_b.config.lambda_a) * sensor_b._effective_a()
    Fa = _chiral_field_mat(Wa, sensor_a.Z)
    Fb = _chiral_field_mat(Wb, sensor_b.Z)

    # Reindex: decoder label at source site i is sigma(i) => inv_perm[sigma(i)] = i
    inv_perm = [0] * n
    for src_i, dst_i in enumerate(perm):
        inv_perm[dst_i] = src_i
    Wa_re = Wa[np.ix_(inv_perm, inv_perm)]
    Za_re = sensor_a.Z[inv_perm] @ qm.T
    Fa_re = _chiral_field_mat(Wa_re, Za_re)
    Fa_expected = Fa[inv_perm] @ qm.T
    cov_err = float(np.max(np.abs(Fa_re - Fa_expected)))

    # 3. chiral_field_margin under bounded skew-bond and unit-pose perturbations
    rng = np.random.default_rng(seed)
    noise_w1 = rng.uniform(-bond_pert_eps, bond_pert_eps, size=(n, n))
    noise_w1 = 0.5 * (noise_w1 - noise_w1.T)
    np.fill_diagonal(noise_w1, 0.0)
    Xa = Wa + noise_w1

    noise_w2 = rng.uniform(-bond_pert_eps, bond_pert_eps, size=(n, n))
    noise_w2 = 0.5 * (noise_w2 - noise_w2.T)
    np.fill_diagonal(noise_w2, 0.0)
    Yb = Wb + noise_w2

    z1_p = sensor_a.Z + pose_pert_delta * rng.standard_normal((n, d))
    z1_p = _unit_rows_checked(z1_p, "z1_p")
    z2_p = sensor_b.Z + pose_pert_delta * rng.standard_normal((n, d))
    z2_p = _unit_rows_checked(z2_p, "z2_p")

    Fa_p = _chiral_field_mat(Xa, z1_p)
    Fb_p = _chiral_field_mat(Yb, z2_p)
    err_a = np.linalg.norm(Fa - Fa_p, axis=1)
    err_b = np.linalg.norm(Fb - Fb_p, axis=1)
    cost_a = _chiral_cost_vec(Wa, Xa, sensor_a.Z, z1_p)
    cost_b = _chiral_cost_vec(Wb, Yb, sensor_b.Z, z2_p)

    viol_a = float(np.max(np.maximum(0.0, err_a - cost_a)))
    viol_b = float(np.max(np.maximum(0.0, err_b - cost_b)))

    # Check margin preservation implication on every site where ||Fa_i - Fb_i|| > cost_a_i + cost_b_i
    gap_orig = np.linalg.norm(Fa - Fb, axis=1)
    gap_pert = np.linalg.norm(Fa_p - Fb_p, axis=1)
    margin_req = gap_orig - (cost_a + cost_b)
    cert_mask = margin_req > 1e-12
    n_cert_sites = int(np.sum(cert_mask))
    if n_cert_sites > 0:
        margin_preserved = bool(np.all(gap_pert[cert_mask] + 1e-12 >= margin_req[cert_mask]))
        max_margin_viol = float(np.max(np.maximum(0.0, margin_req[cert_mask] - gap_pert[cert_mask])))
    else:
        margin_preserved = True
        max_margin_viol = 0.0

    max_viol = max(viol_a, viol_b, max_margin_viol)
    return {
        "chiral_skew_max_err": skew_err,
        "chiral_covariant_max_err": cov_err,
        "chiral_field_bound_max_violation": max(viol_a, viol_b),
        "chiral_margin_certified_sites": n_cert_sites,
        "chiral_margin_all_preserved": margin_preserved,
        "all_chiral_lean_bounds_satisfied": bool(
            skew_err <= 1e-15 and cov_err <= 1e-12 and max_viol <= 1e-12 and margin_preserved
        ),
    }
