"""
Sprint 7 Lane 1B — Clean Coordinate-Free Layer 2/3 Living Sensor Adapters (`zero_nn.layer23_order_adapter`).

Core Philosophy:
  "No AI, No Neural Networks — All Physics, Math & Geometry — Always a Living Lattice (dK/dt != 0, dA/dt != 0)."

Architecture (Strictly Read-Only Wrapper Over Locked v15/v16/v17 Modules — Zero Edits to v15-v17):
  1. Layer 2 (`Layer23LivingMindAdapter`):
       - 1-step direct anchor inverse (`active_geometric_reader.read_active_geometric`, `single_res_h01`,
         `AnchorRecovery.lean`).
       - `probe_steps = 4` hypothesis-directed internal bond-scar readout (`hypothesis_directed_sensor`,
         `0`-bit parent mutation, preserving `radius_semantics` for downstream Living Mind 7B callers).
  2. Layer 3 (`probe_perpendicular_handedness` & `probe_single_kick_matched_control`):
       - **Shared-Tangent Riemannian Betti-Onsager Reciprocity Law** on `(S^{D-1})^N`:
         For any gradient-plus-chiral flow `dZ/dt = -grad Phi(Z) + lambda_A P_{T_Z}(A Z)` (where `Phi`
         includes ANY symmetric coupling `K = K^T`, Burg dispersion, mean-field, and causal precision `P_hist`),
         the infinitesimal pure-external matched-sibling bilinear antisymmetrizer
             `W(p, q) = <dZ^(0)(q), dZ_dot(p)>_F - <dZ^(0)(p), dZ_dot(q)>_F`
         cancels EVERY potential force identically when `A = 0`; the finite-step estimator (`dt > 0`)
         suppresses `A = 0` potential residuals cubically (`O(dt^3)`) while isolating
         `2 * lambda_A * sum_{i,j} A_eff[i,j] <dz_i^(0)(q), dz_j^(0)(p)>`!
       - Because orthogonal directions `(q_a, q_v)` on `S^{D-1}` share their common tangent directions along
         perpendicular axes `e_perp perp span(q_a, q_v)`, a 3-token SVO clause `(q_a, q_v, q_b)` supplies its
         own canonical perpendicular polarizations `(q_a ± q_b)/sqrt(2)`, `(q_v ± q_b)/sqrt(2)`, `(q_v ± q_a)/sqrt(2)`,
         giving:
           * `100%` pure external matched-sibling observability across ALL THREE Layer-3 modes
             (ZERO private `K, A, P_hist` reads or helper calls, `0`-bit parent mutation),
           * exact `O(D)` + improper-reflection (`det(Q) = -1`) invariance,
           * exact mirror-order antisymmetry (`H(q_b, q_v, q_a) == -H(q_a, q_v, q_b)`),
           * simultaneous multi-episode SVO recovery while `A = 0` collapses empirically to chance!
       - For 2-token pairs `(q_a, q_b)` without a pivot verb: uses shared-tangent Betti-Onsager if an explicit
         `polarization_cue` is supplied, or an independent pure-external flat matched-sibling bivector `T(q) in so(D)`
         computed directly from `sensor.clone()` + `stream_step()` (zero private-state calls).
  3. Language Bond Transplant (`transplant_coupling_state`, `R-H3` test helper):
       - Transfers donor `(K, A)` (or `A = 0` symmetrized falsifier with `living_a=False`) into a neutral
         resting recipient clone with `0`-bit mutation on both recipient and donor.
  4. Multi-History Two-Timescale Complementary + `P_hist` Novelty Order Organ (`ElasticMultiHistoryOrderOrgan`):
       - Pairs a fast working lattice (`fast_gamma_a`) with `P_hist` inverse-Burg novelty damping and a slow
         long-horizon backbone (`slow_gamma_a`) receiving unidirectional fast->slow elastic consolidation
         (`(K_F, A_F) -> (K_S, A_S)`). The fast channel avoids slow-to-fast interference and cures `R-U4`
         entrenched first-writer intrusion (diverging nonlinearly from age-matched solitary-response sums),
         while the slow backbone retains older orthogonal episodes at much higher margin than a fast-only lattice.

Runtime Purity:
  - Python stdlib + NumPy ONLY (ZERO `scipy`, ZERO ML/DL libraries, ZERO `pickle`, ZERO bare `assert`).
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any, Optional, Sequence

import numpy as np

from zero_nn.active_geometric_reader import (
    ActiveGeometricReadout,
    ActiveReaderConfig,
    read_active_geometric,
)
from zero_nn.hypothesis_directed_sensor import (
    CachedHypothesisProfile,
    DirectedDisambiguationResult,
    HypothesisSensorConfig,
    capture_cached_hypothesis_profile,
    disambiguate_hypotheses_directed,
)
from zero_nn.living_perturbation_sensor import (
    LivingSensorConfig,
    LivingZeroNNPerturbationSensor,
)

__all__ = [
    "Layer3HandednessReadout",
    "SingleKickControlReadout",
    "Layer23LivingMindAdapter",
    "ElasticMultiHistoryConfig",
    "ElasticMultiHistoryOrderOrgan",
    "orthonormalize_cue_plane",
    "probe_perpendicular_handedness",
    "probe_single_kick_matched_control",
    "transplant_coupling_state",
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


def _unit_vec(arr: Any, name: str, dim: int) -> np.ndarray:
    v = np.asarray(arr, dtype=np.float64)
    _require(v.ndim == 1 and v.shape[0] == dim, f"{name} must be 1D vector of dim {dim}, got {v.shape}")
    _require(bool(np.all(np.isfinite(v))), f"{name} contains non-finite values")
    nrm = float(np.linalg.norm(v))
    _require(nrm > _EPS, f"{name} must be non-zero")
    return np.ascontiguousarray(v / nrm, dtype=np.float64)


def _check_orth_matrix(Q: Any, dim: int, name: str = "Q") -> np.ndarray:
    qm = np.asarray(Q, dtype=np.float64)
    _require(qm.ndim == 2 and qm.shape == (dim, dim), f"{name} shape {qm.shape} != ({dim}, {dim})")
    _require(bool(np.all(np.isfinite(qm))), f"{name} contains non-finite values")
    orth_err = float(np.linalg.norm(qm.T @ qm - np.eye(dim), ord="fro"))
    _require(orth_err <= 1e-8, f"{name} must be orthogonal, got ||Q^T Q - I||_F = {orth_err:.3e}")
    return np.ascontiguousarray(qm, dtype=np.float64)


# ---------------------------------------------------------------------------
# Coordinate-Free Symmetric Orthonormalization (`O(D)` + Reflection Exact)
# ---------------------------------------------------------------------------


def orthonormalize_cue_plane(
    cue_a: Sequence[float] | np.ndarray,
    cue_b: Sequence[float] | np.ndarray,
    *,
    pivot_cue: Optional[Sequence[float] | np.ndarray] = None,
    dim: int,
    orth_floor: float = 1e-6,
) -> tuple[np.ndarray, np.ndarray, Optional[np.ndarray]]:
    """
    Coordinate-free symmetric Loewdin orthonormalization of `(cue_a, cue_b)` (and optional
    `pivot_cue` for 3-token SVO clauses). Preserves exact swap symmetry under `cue_a <-> cue_b`
    and exact `O(D)` + improper-reflection (`det(Q) = -1`) covariance!
    """
    ua = _unit_vec(cue_a, "cue_a", dim)
    ub = _unit_vec(cue_b, "cue_b", dim)
    s_plus = ua + ub
    s_minus = ua - ub
    np_norm = float(np.linalg.norm(s_plus))
    nm_norm = float(np.linalg.norm(s_minus))
    _require(np_norm > orth_floor and nm_norm > orth_floor, "cue_a and cue_b are nearly collinear/antipodal")
    e_plus = s_plus / np_norm
    e_minus = s_minus / nm_norm
    inv_sqrt2 = 1.0 / math.sqrt(2.0)
    qa = np.ascontiguousarray((e_plus + e_minus) * inv_sqrt2, dtype=np.float64)
    qb = np.ascontiguousarray((e_plus - e_minus) * inv_sqrt2, dtype=np.float64)

    if pivot_cue is None:
        return qa, qb, None

    uv = _unit_vec(pivot_cue, "pivot_cue", dim)
    v_perp = uv - float(np.dot(uv, qa)) * qa - float(np.dot(uv, qb)) * qb
    nv = float(np.linalg.norm(v_perp))
    _require(nv > orth_floor, "pivot_cue lies inside span(cue_a, cue_b)")
    qv = np.ascontiguousarray(v_perp / nv, dtype=np.float64)
    return qa, qb, qv


# ---------------------------------------------------------------------------
# Pure-External Matched-Sibling Betti-Onsager Kick & Velocity Primitive
# ---------------------------------------------------------------------------


def _external_matched_sibling_kick_and_velocity(
    sensor: LivingZeroNNPerturbationSensor,
    q_unit: np.ndarray,
    *,
    dt: float,
    n_free_steps: int,
    measurement_noise_std: float,
    noise_rng: Optional[np.random.Generator],
) -> tuple[np.ndarray, np.ndarray, int]:
    """
    100% pure-external matched-sibling probe (`0`-bit parent mutation, ZERO private `K, A, P_hist` reads!).
    Runs two isolated clones (`c_kick` receiving one step of `q_unit`, `c_sib` unforced), followed by
    `n_free_steps` unforced matched steps. Measures initial tangent displacement `dZ_0` and mean
    propagated velocity `dZ_vel = (mean_{k=1..n_free} dZ_k - dZ_0) / (0.5 * (n_free + 1) * dt)`.
    When `measurement_noise_std > 0`, adds independent Gaussian noise from `noise_rng` to every external
    pose observation (single advancing generator so noise never cancels across clones or cues).
    """
    c_kick = sensor.clone()
    c_sib = sensor.clone()
    c_kick.stream_step(q_unit, dt=dt, update_p_hist=False, update_couplings=False)
    c_sib.stream_step(None, dt=dt, update_p_hist=False, update_couplings=False)

    zk0 = c_kick.Z.copy()
    zs0 = c_sib.Z.copy()
    if measurement_noise_std > 0.0:
        _require(noise_rng is not None, "noise_rng required when measurement_noise_std > 0")
        zk0 = zk0 + noise_rng.normal(0.0, measurement_noise_std, size=zk0.shape)
        zs0 = zs0 + noise_rng.normal(0.0, measurement_noise_std, size=zs0.shape)
    dz0 = zk0 - zs0
    # Project onto unit-sphere tangent at observed resting sibling pose (unit-normalized for noisy obs)
    zs0_unit = zs0 / np.maximum(np.linalg.norm(zs0, axis=1, keepdims=True), _EPS)
    dz0 = dz0 - np.sum(dz0 * zs0_unit, axis=1, keepdims=True) * zs0_unit

    dz_sum = np.zeros_like(dz0)
    for _ in range(n_free_steps):
        c_kick.stream_step(None, dt=dt, update_p_hist=False, update_couplings=False)
        c_sib.stream_step(None, dt=dt, update_p_hist=False, update_couplings=False)
        zkt = c_kick.Z.copy()
        zst = c_sib.Z.copy()
        if measurement_noise_std > 0.0:
            zkt = zkt + noise_rng.normal(0.0, measurement_noise_std, size=zkt.shape)
            zst = zst + noise_rng.normal(0.0, measurement_noise_std, size=zst.shape)
        dzk = zkt - zst
        zst_unit = zst / np.maximum(np.linalg.norm(zst, axis=1, keepdims=True), _EPS)
        dzk = dzk - np.sum(dzk * zst_unit, axis=1, keepdims=True) * zst_unit
        dz_sum += dzk

    t_mid = 0.5 * float(n_free_steps + 1) * float(dt)
    vel = (dz_sum / float(n_free_steps) - dz0) / t_mid
    sim_steps = int(2 * (1 + n_free_steps))
    return (
        np.ascontiguousarray(dz0, dtype=np.float64),
        np.ascontiguousarray(vel, dtype=np.float64),
        sim_steps,
    )


def _betti_antisym(
    res_p: tuple[np.ndarray, np.ndarray, int],
    res_q: tuple[np.ndarray, np.ndarray, int],
) -> float:
    """Exact Riemannian Betti-Onsager bilinear antisymmetrizer `<dZ_0(q), vel(p)>_F - <dZ_0(p), vel(q)>_F`."""
    dp, vp, _ = res_p
    dq, vq, _ = res_q
    return float(np.sum(dq * vp) - np.sum(dp * vq))


def _external_flat_bivector_integral(
    sensor: LivingZeroNNPerturbationSensor,
    q_unit: np.ndarray,
    *,
    dt: float,
    n_steps: int,
    measurement_noise_std: float,
    noise_rng: Optional[np.random.Generator],
) -> tuple[np.ndarray, int]:
    """
    100% pure-external flat matched-sibling lateral bivector integral `T(q) in so(D)` computed
    strictly via `sensor.clone()` and `stream_step()` (ZERO calls to `_effective_k`, `_effective_a`,
    or `burg_familiarity_and_surprise`, `0`-bit parent mutation).
    """
    c_kick = sensor.clone()
    c_sib = sensor.clone()
    T_int = np.zeros((sensor.D, sensor.D), dtype=np.float64)
    w = 1.0 / float(max(sensor.N, 1))
    for k in range(n_steps):
        c_kick.stream_step(q_unit if k == 0 else None, dt=dt, update_p_hist=False, update_couplings=False)
        c_sib.stream_step(None, dt=dt, update_p_hist=False, update_couplings=False)
        zk = c_kick.Z.copy()
        zs = c_sib.Z.copy()
        if measurement_noise_std > 0.0:
            _require(noise_rng is not None, "noise_rng required when measurement_noise_std > 0")
            zk = zk + noise_rng.normal(0.0, measurement_noise_std, size=zk.shape)
            zs = zs + noise_rng.normal(0.0, measurement_noise_std, size=zs.shape)
        zs_unit = zs / np.maximum(np.linalg.norm(zs, axis=1, keepdims=True), _EPS)
        xi = zk - zs
        # Tangent to resting sibling pose & lateral to kick cue q_unit
        xi = xi - np.sum(xi * zs_unit, axis=1, keepdims=True) * zs_unit
        xi_lat = xi - (xi @ q_unit)[:, None] * q_unit[None, :]
        m_mat = (w * zs_unit).T @ xi_lat
        T_int = T_int + float(dt) * (m_mat - m_mat.T)
    T_int = np.ascontiguousarray(0.5 * (T_int - T_int.T), dtype=np.float64)
    return T_int, int(2 * n_steps)


# ---------------------------------------------------------------------------
# Typed Output Containers
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class Layer3HandednessReadout:
    """Coordinate-free Layer-3 perpendicular handedness readout."""

    handedness_score: float
    predicted_order: Optional[str]
    abstained: bool
    abstain_reason: str
    edge_av_term: float
    edge_vb_term: float
    q_a: np.ndarray
    q_b: np.ndarray
    q_pivot: Optional[np.ndarray]
    mode: str
    simulated_steps: int
    observability_tier: str = "external_displacement_only"


@dataclass(frozen=True)
class SingleKickControlReadout:
    """Equally funded symmetric single-kick control (identically blind to mirror order `a <-> b`)."""

    symmetric_cue: np.ndarray
    displacement_norm: float
    velocity_norm: float
    symmetric_projection: float
    simulated_steps: int
    observability_tier: str = "external_displacement_only"


# ---------------------------------------------------------------------------
# Layer 3 Handedness Readout & Equally Funded Single-Kick Control
# ---------------------------------------------------------------------------


def probe_perpendicular_handedness(
    sensor: LivingZeroNNPerturbationSensor,
    cue_a: Sequence[float] | np.ndarray,
    cue_b: Sequence[float] | np.ndarray,
    *,
    pivot_cue: Optional[Sequence[float] | np.ndarray] = None,
    polarization_cue: Optional[Sequence[float] | np.ndarray] = None,
    dt: float = 0.1,
    n_free_steps: int = 4,
    bivector_steps: int = 16,
    decision_floor: float = 1e-12,
    measurement_noise_std: float = 0.0,
    noise_rng: Optional[np.random.Generator] = None,
) -> Layer3HandednessReadout:
    """
    Pure-external Layer-3 perpendicular handedness readout (`0`-bit parent mutation!).

    Modes:
      - `pivot_cue is not None` (3-token SVO clause `"dog chased cat"` vs `"cat chased dog"`):
        Uses the exact **7-cue Shared-Tangent Riemannian Betti-Onsager Reciprocity Law** polarized along
        `±q_b` for edge `a -> v` and `±q_a` for edge `v -> b`. Exact `O(D)` + improper-reflection
        (`det(Q) = -1`) invariance, exact `cue_a <-> cue_b` antisymmetry, exact `A = 0` potential cancellation!
      - `pivot_cue is None` and `polarization_cue is not None` (2-token pair with explicit perpendicular axis):
        Uses the exact **4-cue Shared-Tangent Betti-Onsager Reciprocity Law** polarized along `±e_perp`.
      - `pivot_cue is None` and `polarization_cue is None` (2-token pair without external axis):
        Uses pure-external flat matched-sibling bivectors `T(q) in so(D)` (`readout_mode="flat"`,
        `use_burg_gate=False`), `H_2cue = 0.5 * (q_b^T T(q_a) q_a - q_a^T T(q_b) q_b)`.
    """
    _require(isinstance(sensor, LivingZeroNNPerturbationSensor), "sensor must be LivingZeroNNPerturbationSensor")
    dt_v = _check_float(dt, "dt", lo=1e-4, hi=0.5)
    n_free = _check_int(n_free_steps, "n_free_steps", lo=1, hi=100)
    biv_steps = _check_int(bivector_steps, "bivector_steps", lo=2, hi=400)
    floor_v = _check_float(decision_floor, "decision_floor", lo=0.0, hi=10.0)
    sigma = _check_float(measurement_noise_std, "measurement_noise_std", lo=0.0, hi=1.0)
    rng_use = (np.random.default_rng() if noise_rng is None else noise_rng) if sigma > 0.0 else None

    qa, qb, qv = orthonormalize_cue_plane(cue_a, cue_b, pivot_cue=pivot_cue, dim=sensor.D)
    before_digest = sensor.state_digest()
    inv_s2 = 1.0 / math.sqrt(2.0)

    if qv is not None:
        # 7-cue Shared-Tangent Betti-Onsager SVO Reciprocity (exact a <-> b antisymmetry!)
        cues_ordered = [
            ("ab", (qa + qb) * inv_s2),
            ("va", (qv + qa) * inv_s2),
            ("vb", (qv + qb) * inv_s2),
            ("amb", (qa - qb) * inv_s2),
            ("bma", (qb - qa) * inv_s2),
            ("vmb", (qv - qb) * inv_s2),
            ("vma", (qv - qa) * inv_s2),
        ]
        res: dict[str, tuple[np.ndarray, np.ndarray, int]] = {}
        sim_steps = 0
        for name, q_dir in cues_ordered:
            r_out = _external_matched_sibling_kick_and_velocity(
                sensor,
                q_dir,
                dt=dt_v,
                n_free_steps=n_free,
                measurement_noise_std=sigma,
                noise_rng=rng_use,
            )
            res[name] = r_out
            sim_steps += r_out[2]
        # Edge a -> v polarized by ±q_b; Edge v -> b polarized by ±q_a
        edge_av = 0.5 * (_betti_antisym(res["ab"], res["vb"]) + _betti_antisym(res["amb"], res["vmb"]))
        edge_vb = 0.5 * (_betti_antisym(res["va"], res["ab"]) + _betti_antisym(res["vma"], res["bma"]))
        score = 0.5 * (edge_av + edge_vb)
        mode = "svo_betti_shared_tangent_7cue"
    elif polarization_cue is not None:
        _, _, qe = orthonormalize_cue_plane(qa, qb, pivot_cue=polarization_cue, dim=sensor.D)
        _require(qe is not None, "polarization_cue failed orthonormalization")
        cues_2 = [
            ("ap", (qa + qe) * inv_s2),
            ("bp", (qb + qe) * inv_s2),
            ("am", (qa - qe) * inv_s2),
            ("bm", (qb - qe) * inv_s2),
        ]
        res2: dict[str, tuple[np.ndarray, np.ndarray, int]] = {}
        sim_steps = 0
        for name, q_dir in cues_2:
            r_out = _external_matched_sibling_kick_and_velocity(
                sensor,
                q_dir,
                dt=dt_v,
                n_free_steps=n_free,
                measurement_noise_std=sigma,
                noise_rng=rng_use,
            )
            res2[name] = r_out
            sim_steps += r_out[2]
        score = 0.5 * (_betti_antisym(res2["ap"], res2["bp"]) + _betti_antisym(res2["am"], res2["bm"]))
        edge_av = score
        edge_vb = 0.0
        mode = "pair_betti_shared_tangent_4cue"
    else:
        # 2-token pair fallback via independent pure-external flat matched-sibling bivectors T(q) in so(D)
        # (zero calls to _effective_k, _effective_a, or burg_familiarity_and_surprise!)
        Ta, steps_a = _external_flat_bivector_integral(
            sensor,
            qa,
            dt=dt_v,
            n_steps=biv_steps,
            measurement_noise_std=sigma,
            noise_rng=rng_use,
        )
        Tb, steps_b = _external_flat_bivector_integral(
            sensor,
            qb,
            dt=dt_v,
            n_steps=biv_steps,
            measurement_noise_std=sigma,
            noise_rng=rng_use,
        )
        score = 0.5 * (float(qb @ (Ta @ qa)) - float(qa @ (Tb @ qb)))
        edge_av = score
        edge_vb = 0.0
        sim_steps = int(steps_a + steps_b)
        mode = "pair_bivector_2cue"

    _require(sensor.state_digest() == before_digest, "Layer-3 handedness probe mutated parent sensor")

    if abs(score) <= floor_v:
        pred = None
        abstained = True
        reason = "BELOW_HANDEDNESS_FLOOR"
    else:
        pred = "A_before_B" if score > 0.0 else "B_before_A"
        abstained = False
        reason = ""

    return Layer3HandednessReadout(
        handedness_score=float(score),
        predicted_order=pred,
        abstained=abstained,
        abstain_reason=reason,
        edge_av_term=float(edge_av),
        edge_vb_term=float(edge_vb),
        q_a=qa,
        q_b=qb,
        q_pivot=qv,
        mode=mode,
        simulated_steps=sim_steps,
        observability_tier="external_displacement_only",
    )


def probe_single_kick_matched_control(
    sensor: LivingZeroNNPerturbationSensor,
    cue_a: Sequence[float] | np.ndarray,
    cue_b: Sequence[float] | np.ndarray,
    *,
    pivot_cue: Optional[Sequence[float] | np.ndarray] = None,
    dt: float = 0.1,
    total_clone_steps: int = 70,
    measurement_noise_std: float = 0.0,
    noise_rng: Optional[np.random.Generator] = None,
) -> SingleKickControlReadout:
    """
    Equally funded symmetric single-kick control (`[Atlas]` matched-budget control):
    spends the exact same `total_clone_steps` (`2 * (1 + n_free_single) == total_clone_steps`) on a
    single symmetric kick `q_sym = unit(q_a + q_b)` (no perpendicular second cue!).
    Identically invariant under mirror reversal `cue_a <-> cue_b`!
    """
    _require(isinstance(sensor, LivingZeroNNPerturbationSensor), "sensor must be LivingZeroNNPerturbationSensor")
    dt_v = _check_float(dt, "dt", lo=1e-4, hi=0.5)
    t_steps = _check_int(total_clone_steps, "total_clone_steps", lo=4, hi=2000)
    _require(t_steps % 2 == 0, "total_clone_steps must be even for matched sibling single-kick control")
    n_free_single = max(1, (t_steps // 2) - 1)
    sigma = _check_float(measurement_noise_std, "measurement_noise_std", lo=0.0, hi=1.0)
    rng_use = (np.random.default_rng() if noise_rng is None else noise_rng) if sigma > 0.0 else None

    qa, qb, qv = orthonormalize_cue_plane(cue_a, cue_b, pivot_cue=pivot_cue, dim=sensor.D)
    q_sym = (qa + qb) / math.sqrt(2.0)
    before_digest = sensor.state_digest()

    dz0, vel, sim_steps = _external_matched_sibling_kick_and_velocity(
        sensor,
        q_sym,
        dt=dt_v,
        n_free_steps=n_free_single,
        measurement_noise_std=sigma,
        noise_rng=rng_use,
    )
    _require(sensor.state_digest() == before_digest, "Single-kick control mutated parent sensor")

    disp_norm = float(np.linalg.norm(dz0, ord="fro"))
    vel_norm = float(np.linalg.norm(vel, ord="fro"))
    # Strictly symmetric under qa <-> qb (blind to mirror order by exact symmetry!)
    sym_proj = float(np.sum(vel @ qv)) if qv is not None else float(np.sum(vel @ q_sym))
    return SingleKickControlReadout(
        symmetric_cue=np.ascontiguousarray(q_sym, dtype=np.float64),
        displacement_norm=disp_norm,
        velocity_norm=vel_norm,
        symmetric_projection=sym_proj,
        simulated_steps=sim_steps,
        observability_tier="external_displacement_only",
    )


# ---------------------------------------------------------------------------
# Language Bond Transplant (`R-H3` Helper — Zero Mutation on Recipient & Donor)
# ---------------------------------------------------------------------------


def transplant_coupling_state(
    recipient: LivingZeroNNPerturbationSensor,
    donor: LivingZeroNNPerturbationSensor,
    *,
    transfer_k: bool = True,
    transfer_a: bool = True,
    symmetrize_a: bool = False,
) -> LivingZeroNNPerturbationSensor:
    """
    Create a fresh living clone holding `recipient`'s post-reset resting pose `Z`, `P_hist`, and
    traces while installing `donor`'s living couplings `(K, A)` (or setting `A = 0` with `living_a=False`
    when `symmetrize_a=True` for the `A = 0` symmetrized falsifier!).
    Guarantees `0`-bit mutation on BOTH `recipient` and `donor`.
    """
    _require(isinstance(recipient, LivingZeroNNPerturbationSensor), "recipient must be LivingZeroNNPerturbationSensor")
    _require(isinstance(donor, LivingZeroNNPerturbationSensor), "donor must be LivingZeroNNPerturbationSensor")
    _require(recipient.N == donor.N and recipient.D == donor.D, "Recipient and donor shape mismatch")
    _check_bool(transfer_k, "transfer_k")
    _check_bool(transfer_a, "transfer_a")
    _check_bool(symmetrize_a, "symmetrize_a")

    d_rec = recipient.state_digest()
    d_don = donor.state_digest()

    cfg_dict = dict(recipient.config.__dict__)
    if symmetrize_a:
        cfg_dict["living_a"] = False
    new_cfg = LivingSensorConfig(**cfg_dict)

    K_new = donor.K.copy() if transfer_k else recipient.K.copy()
    if symmetrize_a:
        A_new = np.zeros_like(recipient.A)
    elif transfer_a:
        A_new = donor.A.copy()
    else:
        A_new = recipient.A.copy()

    out = LivingZeroNNPerturbationSensor(recipient.Z.copy(), K_new, config=new_cfg, _exact_copy=True)
    out.K = np.ascontiguousarray(0.5 * (K_new + K_new.T), dtype=np.float64)
    np.fill_diagonal(out.K, 0.0)
    out.A = np.ascontiguousarray(0.5 * (A_new - A_new.T), dtype=np.float64)
    np.fill_diagonal(out.A, 0.0)
    out.P_hist = recipient.P_hist.copy()
    out.f_site = recipient.f_site.copy()
    out.s_site = recipient.s_site.copy()
    out.eps_anc = float(recipient.eps_anc)
    out.sim_time = float(recipient.sim_time)
    out.ticks = int(recipient.ticks)
    out.total_info_gain = float(recipient.total_info_gain)
    out.total_step_caps = int(recipient.total_step_caps)

    _require(recipient.state_digest() == d_rec, "transplant_coupling_state mutated recipient")
    _require(donor.state_digest() == d_don, "transplant_coupling_state mutated donor")
    return out


# ---------------------------------------------------------------------------
# Unified Layer 2 / Layer 3 Adapter for Living Mind 7B
# ---------------------------------------------------------------------------


class Layer23LivingMindAdapter:
    """
    Clean, reflection-exact (`det(Q) = -1`) adapter packaging locked `v15`/`v16`/`v17` sensors
    and Layer-3 Shared-Tangent Betti-Onsager handedness for Living Mind 7B without mutating state.
    """

    def __init__(
        self,
        *,
        layer2_reader_cfg: Optional[ActiveReaderConfig] = None,
        layer2_scar_cfg: Optional[HypothesisSensorConfig] = None,
        layer3_dt: float = 0.1,
        layer3_free_steps: int = 4,
    ) -> None:
        self.layer2_reader_cfg = ActiveReaderConfig() if layer2_reader_cfg is None else layer2_reader_cfg
        self.layer2_scar_cfg = (
            HypothesisSensorConfig(probe_dt=0.1, probe_steps=4, quiet_steps=1)
            if layer2_scar_cfg is None
            else layer2_scar_cfg
        )
        self.layer3_dt = _check_float(layer3_dt, "layer3_dt", lo=1e-4, hi=0.5)
        self.layer3_free_steps = _check_int(layer3_free_steps, "layer3_free_steps", lo=1, hi=100)

    def read_layer2_anchor_inverse(
        self,
        sensor: LivingZeroNNPerturbationSensor,
        *,
        probe_bank: Optional[np.ndarray] = None,
        measurement_noise_std: float = 0.0,
        noise_rng: Optional[np.random.Generator] = None,
    ) -> ActiveGeometricReadout:
        rng_use = (np.random.default_rng() if noise_rng is None else noise_rng) if measurement_noise_std > 0.0 else None
        return read_active_geometric(
            sensor,
            probe_bank=probe_bank,
            method="single_res_h01",
            config=self.layer2_reader_cfg,
            measurement_noise_std=measurement_noise_std,
            noise_rng=rng_use,
        )

    def capture_layer2_scar_profile(
        self,
        sensor: LivingZeroNNPerturbationSensor,
        hypothesis_id: str,
        *,
        probe_bank: Optional[np.ndarray] = None,
        probe_bank_is_precommitted_fixed: bool = False,
        measurement_noise_std: float = 0.0,
        expected_test_noise_std: float = 0.0,
        noise_rng: Optional[np.random.Generator] = None,
    ) -> CachedHypothesisProfile:
        return capture_cached_hypothesis_profile(
            sensor,
            hypothesis_id,
            probe_bank=probe_bank,
            probe_bank_is_precommitted_fixed=probe_bank_is_precommitted_fixed,
            config=self.layer2_scar_cfg,
            measurement_noise_std=measurement_noise_std,
            expected_test_noise_std=expected_test_noise_std,
            noise_rng=noise_rng,
        )

    def read_layer2_directed_scar(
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
            config=self.layer2_scar_cfg,
            measurement_noise_std=measurement_noise_std,
            noise_rng=noise_rng,
        )

    def read_layer3_handedness(
        self,
        sensor: LivingZeroNNPerturbationSensor,
        cue_a: Sequence[float] | np.ndarray,
        cue_b: Sequence[float] | np.ndarray,
        *,
        pivot_cue: Optional[Sequence[float] | np.ndarray] = None,
        polarization_cue: Optional[Sequence[float] | np.ndarray] = None,
        n_free_steps: Optional[int] = None,
        measurement_noise_std: float = 0.0,
        noise_rng: Optional[np.random.Generator] = None,
    ) -> Layer3HandednessReadout:
        return probe_perpendicular_handedness(
            sensor,
            cue_a,
            cue_b,
            pivot_cue=pivot_cue,
            polarization_cue=polarization_cue,
            dt=self.layer3_dt,
            n_free_steps=self.layer3_free_steps if n_free_steps is None else n_free_steps,
            measurement_noise_std=measurement_noise_std,
            noise_rng=noise_rng,
        )

    def transplant(
        self,
        recipient: LivingZeroNNPerturbationSensor,
        donor: LivingZeroNNPerturbationSensor,
        *,
        transfer_k: bool = True,
        transfer_a: bool = True,
        symmetrize_a: bool = False,
    ) -> LivingZeroNNPerturbationSensor:
        return transplant_coupling_state(
            recipient,
            donor,
            transfer_k=transfer_k,
            transfer_a=transfer_a,
            symmetrize_a=symmetrize_a,
        )


# ---------------------------------------------------------------------------
# Two-Timescale Elastic + P_hist Novelty + Betti-Onsager Multi-History Organ
# (Breaking R-U4 Entrenched First-Writer Intrusion & Linear Solitary Sums)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class ElasticMultiHistoryConfig:
    """Configuration for two-timescale elastic + `P_hist` novelty multi-history order retention."""

    dt: float = 0.1
    steps_per_token: int = 6
    inter_episode_settle: int = 4
    fast_gamma_a: float = 0.45
    slow_gamma_a: float = 0.012
    elastic_k_pull: float = 0.15
    elastic_a_pull: float = 0.15
    novelty_weight_floor: float = 0.25
    novelty_boost_scale: float = 1.6
    use_novelty_damping: bool = True
    use_elastic_two_scale: bool = True
    use_living_a: bool = True

    def __post_init__(self) -> None:
        _check_float(self.dt, "dt", lo=1e-4, hi=0.5)
        _check_int(self.steps_per_token, "steps_per_token", lo=1, hi=50)
        _check_int(self.inter_episode_settle, "inter_episode_settle", lo=0, hi=200)
        _check_float(self.fast_gamma_a, "fast_gamma_a", lo=0.0, hi=5.0)
        _check_float(self.slow_gamma_a, "slow_gamma_a", lo=0.0, hi=5.0)
        _check_float(self.elastic_k_pull, "elastic_k_pull", lo=0.0, hi=1.0)
        _check_float(self.elastic_a_pull, "elastic_a_pull", lo=0.0, hi=1.0)
        _check_float(self.novelty_weight_floor, "novelty_weight_floor", lo=0.05, hi=1.0)
        _check_float(self.novelty_boost_scale, "novelty_boost_scale", lo=0.0, hi=10.0)
        _check_bool(self.use_novelty_damping, "use_novelty_damping")
        _check_bool(self.use_elastic_two_scale, "use_elastic_two_scale")
        _check_bool(self.use_living_a, "use_living_a")


class ElasticMultiHistoryOrderOrgan:
    """
    Pure-physics two-timescale complementary multi-history order organ combining:
      1. Agile fast working lattice (`fast_gamma_a`) with `P_hist` inverse-Burg novelty write scheduling
         (suppressing repeated stale subspaces nonlinearly to cure `R-U4` entrenched first-writer
         intrusion and diverge genuinely from age-matched linear solitary-response sums),
      2. Slow long-horizon backbone (`slow_gamma_a`) receiving unidirectional fast->slow elastic
         consolidation `(K_F, A_F) -> (K_S, A_S)` (retaining older orthogonal episodes at much higher
         margin than a fast-only lattice without injecting slow first-writer intrusion back into `fast`), and
      3. Shared-tangent Riemannian Betti-Onsager readout (`probe_perpendicular_handedness`, `0`-bit mutation).

    When `use_novelty_damping=False` and `use_elastic_two_scale=False`, cleanly reduces to a
    single-timescale flat control.
    """

    def __init__(
        self,
        Z_birth: Sequence[Sequence[float]] | np.ndarray,
        K_birth: Sequence[Sequence[float]] | np.ndarray,
        *,
        config: Optional[ElasticMultiHistoryConfig] = None,
    ) -> None:
        self.config = ElasticMultiHistoryConfig() if config is None else config
        cfg_f = LivingSensorConfig(
            living_k=True,
            living_a=bool(self.config.use_living_a),
            gamma_a=float(self.config.fast_gamma_a if self.config.use_elastic_two_scale else self.config.slow_gamma_a),
        )
        cfg_s = LivingSensorConfig(
            living_k=True,
            living_a=bool(self.config.use_living_a),
            gamma_a=float(self.config.slow_gamma_a),
        )
        self.fast = LivingZeroNNPerturbationSensor(Z_birth, K_birth, config=cfg_f)
        self.slow = LivingZeroNNPerturbationSensor(Z_birth, K_birth, config=cfg_s)
        self.dim = int(self.fast.D)
        self.n_sites = int(self.fast.N)
        self.episodes_written: int = 0
        self.write_novelties: list[float] = []

    def clone(self) -> "ElasticMultiHistoryOrderOrgan":
        out = ElasticMultiHistoryOrderOrgan(self.fast.Z.copy(), self.fast.K.copy(), config=self.config)
        out.fast = self.fast.clone()
        out.slow = self.slow.clone()
        out.episodes_written = int(self.episodes_written)
        out.write_novelties = list(self.write_novelties)
        return out

    def state_digest(self) -> str:
        return f"{self.fast.state_digest()}|{self.slow.state_digest()}|{self.episodes_written}"

    def apply_orthogonal_frame(self, Q: Sequence[Sequence[float]] | np.ndarray) -> None:
        qm = _check_orth_matrix(Q, self.dim, "Q")
        self.fast.apply_orthogonal_frame(qm)
        self.slow.apply_orthogonal_frame(qm)

    def write_episode(
        self,
        tokens: Sequence[Sequence[float] | np.ndarray],
        *,
        override_steps_per_token: Optional[int] = None,
    ) -> dict[str, Any]:
        """
        Stream one episode of unit vectors through the living two-timescale lattice with
        inverse-Burg `P_hist` novelty scaling (or explicit `override_steps_per_token` for
        exact exposure-matched / dose-matched solitary baselines) and unidirectional
        fast->slow elastic consolidation.
        """
        _require(len(tokens) >= 2, "Episode must contain at least 2 tokens")
        vecs = [_unit_vec(tok, f"token[{i}]", self.dim) for i, tok in enumerate(tokens)]
        cfg = self.config

        # Coordinate-free inverse-Burg novelty score BEFORE writing this episode
        surp_vals = [float(self.slow.burg_familiarity_and_surprise(v)[1]) for v in vecs]
        mean_surp = float(np.mean(surp_vals))
        novelty_frac = mean_surp / (1.0 + mean_surp)
        if override_steps_per_token is not None:
            eff_steps = _check_int(override_steps_per_token, "override_steps_per_token", lo=1, hi=50)
        elif cfg.use_novelty_damping:
            scale = float(cfg.novelty_weight_floor) + float(cfg.novelty_boost_scale) * novelty_frac
            eff_steps = max(2, int(round(float(cfg.steps_per_token) * scale)))
        else:
            eff_steps = int(cfg.steps_per_token)

        for v in vecs:
            for _ in range(eff_steps):
                self.fast.stream_step(v, dt=cfg.dt, update_p_hist=True, update_couplings=True)
                self.slow.stream_step(v, dt=cfg.dt, update_p_hist=True, update_couplings=True)

        for _ in range(cfg.inter_episode_settle):
            self.fast.stream_step(None, dt=cfg.dt, update_p_hist=False, update_couplings=True)
            self.slow.stream_step(None, dt=cfg.dt, update_p_hist=False, update_couplings=True)

        if cfg.use_elastic_two_scale:
            ak = float(cfg.elastic_k_pull)
            aa = float(cfg.elastic_a_pull)
            w_nov = (0.35 + 0.65 * novelty_frac) if cfg.use_novelty_damping else 1.0
            k_blend = (1.0 - ak * w_nov) * self.slow.K + (ak * w_nov) * self.fast.K
            self.slow.K = np.ascontiguousarray(0.5 * (k_blend + k_blend.T), dtype=np.float64)
            np.fill_diagonal(self.slow.K, 0.0)
            if cfg.use_living_a:
                a_blend = (1.0 - aa * w_nov) * self.slow.A + (aa * w_nov) * self.fast.A
                self.slow.A = np.ascontiguousarray(0.5 * (a_blend - a_blend.T), dtype=np.float64)
                np.fill_diagonal(self.slow.A, 0.0)

        self.episodes_written += 1
        self.write_novelties.append(novelty_frac)
        return {
            "episodes_written": self.episodes_written,
            "novelty_frac": novelty_frac,
            "effective_steps_per_token": eff_steps,
            "total_ticks": int(len(vecs) * eff_steps + cfg.inter_episode_settle),
        }

    def query_order_in_plane(
        self,
        cue_a: Sequence[float] | np.ndarray,
        cue_b: Sequence[float] | np.ndarray,
        *,
        pivot_cue: Optional[Sequence[float] | np.ndarray] = None,
        polarization_cue: Optional[Sequence[float] | np.ndarray] = None,
        n_free_steps: int = 4,
        channel: str = "fast",
        measurement_noise_std: float = 0.0,
        noise_rng: Optional[np.random.Generator] = None,
    ) -> Layer3HandednessReadout:
        """
        Read-only orthogonal plane handedness query (`0`-bit mutation on fast & slow!).
        `channel` in `{"fast", "slow", "elastic_combined"}`:
          - `"fast"`: agile working channel (tracks latest updates/reversals, breaks entrenched `R-U4` intrusion).
          - `"slow"`: consolidated slow backbone (retains older orthogonal episodes across long streams).
          - `"elastic_combined"`: isolated composite clone (`0.5*(K_F+K_S)`, `0.65*A_F + 0.35*A_S`).
        """
        _require(channel in ("fast", "slow", "elastic_combined"), f"Unknown channel '{channel}'")
        before_d = self.state_digest()
        if channel == "fast" or (not self.config.use_elastic_two_scale):
            target = self.fast
        elif channel == "slow":
            target = self.slow
        else:
            target = self.slow.clone()
            k_c = 0.5 * (self.fast.K + self.slow.K)
            a_c = 0.65 * self.fast.A + 0.35 * self.slow.A
            target.K = np.ascontiguousarray(0.5 * (k_c + k_c.T), dtype=np.float64)
            np.fill_diagonal(target.K, 0.0)
            target.A = np.ascontiguousarray(0.5 * (a_c - a_c.T), dtype=np.float64)
            np.fill_diagonal(target.A, 0.0)

        out = probe_perpendicular_handedness(
            target,
            cue_a,
            cue_b,
            pivot_cue=pivot_cue,
            polarization_cue=polarization_cue,
            dt=self.config.dt,
            n_free_steps=n_free_steps,
            measurement_noise_std=measurement_noise_std,
            noise_rng=noise_rng,
        )
        _require(self.state_digest() == before_d, "query_order_in_plane mutated ElasticMultiHistoryOrderOrgan")
        return out
