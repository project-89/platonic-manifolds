"""
Pure-Physics Zero-NN Living Perturbation Sensor (`zero_nn.living_perturbation_sensor`).

Core Philosophy:
  "No AI, No Neural Networks — All Physics, Math & Geometry — Always a Living Lattice (dK/dt != 0)."

Architecture & Honest Formal Grounding:
  1. Warm-Start Causal Burg Log-Det Anchors & Continuous-Time Sherman-Morrison Precision:
       - Maintains anchor oscillators `Z(t) in (S^{D-1})^N` without resetting across windows,
         governed by local Burg Log-Det Lohe anti-collapse (`SpectralLoheNystromDuality.lean`)
         and exact continuous-time Sherman-Morrison history precision
         `S_{t+dt} = S_t + dt * x_t x_t^T`, `P_t = S_t^{-1}` (`CausalBurgShermanMorrison.lean`),
         satisfying exact telescoping `log det S_T - D log eps_hist == sum log(1 + dt * x^T P x)`
         and exact subspace familiarity `phi_Burg(q) = 1 - eps_hist * (q^T P q) in [0, 1)`.
  2. Living Adaptive Couplings (`dK/dt != 0`) via Extended `CliffordCLR` + Chiral Lag Bonds:
       - Symmetric living conductance `K(t)` uses discrete explicit-Euler steps with exact Bessel
         `R_U1(K) = I_1(K)/I_0(K)` drift
         `K_{t+dt} = clip(K_t + dt * eta_k * (c_ij * R_U1(K_t) - 2 * K_t / r_coord + k_nuc * max(0, c_ij - 4 / r_coord)), 0, k_cap)`:
         strictly contracting toward zero for subcritical alignments `c_ij <= 4 / r_coord`, with
         exploratory smooth supercritical nucleation `k_nuc` (set `k_nuc = 0.0` for pure canonical
         zero-nucleation drift) and upper ceiling `k_cap`.
       - Coupling normalization uses regularized symmetric degree normalization
         `K_eff_ij = K_ij / sqrt((d_i + d_0)(d_j + d_0))` (motivated by Module 92's extensive-plug-in
         no-go theorem; distinct from Module 92's 1D chain Kirchhoff series conductance) together
         with optional pure-additive meta-alignment `M_i = (K Z)_i / (d_i + d_0)` and local
         phase-mismatch frontier weighting `1 - <z_i, M_i> + 0.1` (all ablations independently toggleable).
       - Living antisymmetric causal lag bonds `A(t) = -A(t)^T` (`Motion.lean` fast-slow lag
         `u_i v_j - v_i u_j`) gated by symmetric anchor readiness `d_i / (d_i + d_0)` (so dormant
         `K ~ 0` suppresses chiral creation, while positive `K` conducts chiral flow).
       - Sensory fast/slow filters `(f_site, s_site)` update independently of `living_a` so
         `living_a=False` cleanly isolates symmetric CLR without disabling slow-trace coupling.
  3. Matched No-Input Sibling Differential & Separate Raw Token vs. History Transient Readout:
       - `probe_perturbation(q)` is strictly read-only (`0`-bit parent mutation verified by
         `state_digest()`), forking bit-identical clones `(sib, drv)` at `T_probe`.
       - Onset step 1 applies the exact spherical geodesic log-map inverse (excluding capped and
         antipodal sites) and covariant two-view plane intersection (`Motion.lean` `recover_shared_input`,
         fitted unnormalized plane residual `max_fitted_plane_ratio_residual`, known-input oracle
         bound helper `compute_motion_lean_reference_bound`, and held-out 3rd-site CV)
         to decode raw token identity `q_hat` SEPARATELY from history.
       - Over probe duration `T_probe`, lateral sibling displacements strictly orthogonal to
         `span(z_i^sib, q_hat)` assemble the `O(D)` + `det(Q) = -1` covariant Clifford grade-2
         bivector transient `T(t_k) = sum_i w_i (z_i^sib(t_k) ^ xi_i^lat(t_k)) in so(D)` and
         cue-addressed tangent response `v_k = T(t_k) @ q_hat in T_{q_hat} S^{D-1}`.
       - Reports TWO exploratory gates independently (neither claiming exact equivalence to DO-11's
         `MotionGate.lean:8-23` local-exposure / recent-vs-saved selection semantics):
           (a) Exploratory DO-11-inspired cue-response gate (`cue_response_gate_open`): exact
               `Motion.lean` cue-power inequality `||dt * sum_k v_k||^2 > 4 * dt * sum_k ||v_k||^2`
               plus Burg subspace exposure mass `>= cue_exposure_min`, `cue_transient_mass >= 0.05`,
               and valid onset;
           (b) Exploratory full-bivector matrix gate (`matrix_gate_open`):
               `||T_int||_F^2 > 4 * dt * sum_k ||T_k||_F^2` plus matrix mass `>= gate_mass_min`
               and valid onset.
       - `probe_perturbation_paired_readouts(q)` evaluates BOTH frontier-weighted (`module92`) and
         gain-matched uniform (`flat_gain_matched`, matched L1 weight sum within `<= 1e-13`)
         readouts on the EXACT SAME matched-sibling trajectory, isolating readout non-smearing
         with zero upstream confound.

Runtime Purity Guarantees (Module Scope):
  - Python stdlib + NumPy ONLY (ZERO `scipy`, ZERO ML/DL libraries, ZERO `pickle`).
  - ZERO bare `assert` statements (identical fail-closed checks under `python3` and `python3 -O`).
  - ZERO AST-banned selectors (`argmax`, `argmin`, `argsort`, `argpartition`, `partition`,
    `sorted`, `.sort`) anywhere in this module.
  - Exact post-birth `O(D)` and improper reflection `det(Q) = -1` streaming + readout covariance
    (`<= 1e-12`) conditional on a fixed birth atlas (`apply_orthogonal_frame(Q)`).
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
import hashlib
import json
import math
from typing import Any, Optional, Sequence

import numpy as np

__all__ = [
    "PHYSICAL_SENSOR_ZERO_ARGMAX_FUNCTIONS",
    "LivingSensorConfig",
    "TwoViewOnsetReadout",
    "PerturbationTransientReadout",
    "PairedReadoutResult",
    "LivingZeroNNPerturbationSensor",
    "bessel_ratio_u1_vec",
    "sphere_exp_map",
    "sphere_log_map",
    "invert_sphere_exp_map_motion",
    "decode_covariant_two_view_motion",
    "compute_motion_lean_reference_bound",
    "solve_burg_anchors_pure_np",
    "build_householder_reflection",
]

PHYSICAL_SENSOR_ZERO_ARGMAX_FUNCTIONS: tuple[str, ...] = (
    "bessel_ratio_u1_vec",
    "sphere_exp_map",
    "sphere_log_map",
    "invert_sphere_exp_map_motion",
    "decode_covariant_two_view_motion",
    "solve_burg_anchors_pure_np",
    "LivingZeroNNPerturbationSensor.endogenous_tangent",
    "LivingZeroNNPerturbationSensor.stream_step",
    "LivingZeroNNPerturbationSensor.probe_perturbation",
    "LivingZeroNNPerturbationSensor.probe_perturbation_paired_readouts",
    "LivingZeroNNPerturbationSensor.static_endpoint_readout",
)

_EPS: float = 1e-12
_ALLOWED_NORM_MODES = ("regularized_degree", "extensive_unnorm", "gain_matched_extensive")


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


def _check_nonzero_rows_unit(arr: Any, name: str) -> np.ndarray:
    """Validate 2D finite array with strictly finite non-zero row norms (`> 1e-12`) and unit-normalize."""
    a = _check_f64_array(arr, name, ndim=2, allow_zero=False)
    norms = np.linalg.norm(a, axis=1, keepdims=True)
    if not bool(np.all(np.isfinite(norms))):
        raise ValueError(f"{name} contains overflowing or non-finite row norm")
    min_n = float(np.min(norms))
    if not math.isfinite(min_n) or min_n <= _EPS:
        raise ValueError(f"{name} contains zero or near-zero row (min row norm={min_n:.3e})")
    return a / norms


def _check_strict_bool_mask(mask: Any, name: str, n: int) -> np.ndarray:
    if isinstance(mask, np.ndarray):
        if mask.ndim != 1 or mask.shape != (n,):
            raise ValueError(f"{name} must have shape ({n},), got {mask.shape}")
        if mask.dtype != np.bool_:
            raise TypeError(f"{name} ndarray must have dtype=bool, got {mask.dtype}")
        return mask.copy()
    if isinstance(mask, (list, tuple)):
        if len(mask) != n:
            raise ValueError(f"{name} length {len(mask)} != {n}")
        for idx, item in enumerate(mask):
            if not isinstance(item, (bool, np.bool_)):
                raise TypeError(f"{name}[{idx}] must be bool, got {type(item).__name__}")
        return np.asarray(mask, dtype=bool)
    raise TypeError(f"{name} must be 1D bool array/list/tuple, got {type(mask).__name__}")


def _unit_vec(v: np.ndarray, eps: float = _EPS) -> np.ndarray:
    arr = np.asarray(v, dtype=np.float64).ravel()
    if not bool(np.all(np.isfinite(arr))):
        raise ValueError("Vector contains NaN or Inf")
    n = float(np.linalg.norm(arr))
    if not math.isfinite(n):
        raise ValueError("Vector Euclidean norm overflowed float64")
    return (arr / n) if n > eps else np.zeros_like(arr)


def _spd_inv_cholesky(S: np.ndarray) -> np.ndarray:
    """Pure-NumPy symmetric positive-definite matrix inverse via Cholesky solve."""
    S_sym = 0.5 * (S + S.T)
    L = np.linalg.cholesky(S_sym)
    I_d = np.eye(S_sym.shape[0], dtype=np.float64)
    Y = np.linalg.solve(L, I_d)
    P = np.linalg.solve(L.T, Y)
    return 0.5 * (P + P.T)


def _compute_effective_k(
    K_mat: np.ndarray,
    *,
    norm_mode: str,
    d0_norm: float,
    gain_match_target_norm: Optional[float] = None,
) -> np.ndarray:
    """
    Compute effective symmetric coupling matrix according to `norm_mode`:
      - `regularized_degree`: `K_ij / sqrt((d_i + d_0)(d_j + d_0))` (dormant -> 0, spectral norm < 1)
      - `extensive_unnorm`: `K / N`
      - `gain_matched_extensive`: `K` rescaled to match `gain_match_target_norm` (when positive)
        to isolate hub-smearing geometry from raw amplitude starvation.
    """
    if norm_mode == "regularized_degree":
        deg = np.sum(K_mat, axis=1)
        inv_s = 1.0 / np.sqrt(deg + float(d0_norm))
        return (K_mat * inv_s[:, None]) * inv_s[None, :]
    if norm_mode == "extensive_unnorm":
        return K_mat / max(float(K_mat.shape[0]), 1.0)
    if norm_mode == "gain_matched_extensive":
        raw_n = float(np.linalg.norm(K_mat, ord="fro"))
        if gain_match_target_norm is not None and raw_n > _EPS:
            return K_mat * (float(gain_match_target_norm) / raw_n)
        # Match Frobenius norm of regularized_degree on the exact same K_mat!
        deg = np.sum(K_mat, axis=1)
        inv_s = 1.0 / np.sqrt(deg + float(d0_norm))
        k_reg = (K_mat * inv_s[:, None]) * inv_s[None, :]
        reg_n = float(np.linalg.norm(k_reg, ord="fro"))
        return K_mat * (reg_n / raw_n) if raw_n > _EPS else np.zeros_like(K_mat)
    raise ValueError(f"Unknown coupling_norm_mode '{norm_mode}'; expected one of {_ALLOWED_NORM_MODES}")


# ---------------------------------------------------------------------------
# Pure-Physics Mathematical Primitives (Zero `scipy`, Zero `argmax`)
# ---------------------------------------------------------------------------


def bessel_ratio_u1_vec(K: np.ndarray) -> np.ndarray:
    """
    Pure-NumPy modified Bessel ratio `R_U1(K) = I_1(K) / I_0(K)` for `K >= 0`.
    Uses Maclaurin series `0.5*K*(1 - K^2/8)` for `0 < K <= 1e-8` (zero overflow even on
    subnormals like `1e-310`), Gauss continued fraction for `1e-8 < K <= 60`, and an 11-term
    exact-rational Hankel asymptotic expansion (Horner form) for `K > 60`.
    Empirically verified to `<= 1e-15` absolute error against an independent 100-digit
    `decimal` modified-Bessel power series across the tested grid in `[0, 1000]`
    (including subnormal `1e-310`, crossover `60 +/- 1e-3`, and `140.88141386181718`;
    registered sensor experiments operate strictly within `K in [0, 5]`).
    """
    x = np.maximum(np.asarray(K, dtype=np.float64), 0.0)
    if not bool(np.all(np.isfinite(x))):
        raise ValueError("K contains non-finite values")
    out = np.zeros_like(x, dtype=np.float64)
    tiny = (x > 0.0) & (x <= 1e-8)
    if bool(np.any(tiny)):
        xt = x[tiny]
        out[tiny] = 0.5 * xt * (1.0 - 0.125 * xt * xt)
    small = (x > 1e-8) & (x <= 60.0)
    if bool(np.any(small)):
        xs = x[small]
        depth = max(48, int(2.5 * float(np.max(xs))) + 48)
        r = np.zeros_like(xs)
        for m in range(depth, 0, -1):
            r = 1.0 / ((2.0 * float(m)) / xs + r)
        out[small] = r
    large = x > 60.0
    if bool(np.any(large)):
        inv = 1.0 / x[large]
        # Exact rational Hankel ratio coefficients c_0..c_10 evaluated via Horner's rule
        hankel_desc = (
            -55384775.0 / 262144.0,
            -23797.0 / 512.0,
            -375733.0 / 32768.0,
            -103.0 / 32.0,
            -1073.0 / 1024.0,
            -13.0 / 32.0,
            -25.0 / 128.0,
            -0.125,
            -0.125,
            -0.5,
            1.0,
        )
        acc = np.zeros_like(inv)
        for ck in hankel_desc:
            acc = acc * inv + ck
        out[large] = acc
    return out


def sphere_exp_map(
    Z: np.ndarray,
    V: np.ndarray,
    dt: float,
    *,
    max_angle: float = 1.45,
) -> tuple[np.ndarray, int, np.ndarray]:
    """
    Exact spherical geodesic exponential map on `(S^{D-1})^N`:
      `z_i^+ = cos(theta_i) z_i + sin(theta_i) (v_i / ||v_i||)`,
      `theta_i = min(dt * ||v_i||, max_angle)`.
    Strictly `O(D)` + `det(Q) = -1` covariant; rejects zero rows in `Z`.
    Returns `(Z_next, n_step_caps, capped_mask)`.
    """
    zb = _check_nonzero_rows_unit(Z, "Z")
    vm = _check_f64_array(V, "V", ndim=2, allow_zero=True)
    _require(zb.shape == vm.shape, f"Shape mismatch: Z={zb.shape}, V={vm.shape}")
    dt_v = _check_float(dt, "dt", lo=1e-12, hi=10.0)
    ang_cap = _check_float(max_angle, "max_angle", lo=1e-6, hi=0.5 * math.pi - 1e-3)

    vt = vm - np.sum(vm * zb, axis=1, keepdims=True) * zb
    if not bool(np.all(np.isfinite(vt))):
        raise ValueError("Tangent velocity projection V overflowed float64")
    vn = np.linalg.norm(vt, axis=1, keepdims=True)
    if not bool(np.all(np.isfinite(vn))):
        raise ValueError("Tangent velocity row norm overflowed float64")
    theta_raw = dt_v * vn
    capped_mask = (theta_raw[:, 0] > ang_cap).copy()
    n_caps = int(np.sum(capped_mask))
    theta = np.minimum(theta_raw, ang_cap)
    nz = vn[:, 0] > 1e-15
    z_next = zb.copy()
    if bool(np.any(nz)):
        th = theta[nz]
        vhat = vt[nz] / vn[nz]
        raw_next = np.cos(th) * zb[nz] + np.sin(th) * vhat
        z_next[nz] = _check_nonzero_rows_unit(raw_next, "z_next")
    return z_next, n_caps, capped_mask


def sphere_log_map(
    Z_base: np.ndarray,
    Z_target: np.ndarray,
    *,
    return_antipodal_mask: bool = False,
) -> np.ndarray | tuple[np.ndarray, np.ndarray]:
    """
    Exact spherical geodesic log map `Log_{z_i}(w_i) in T_{z_i} S^{D-1}` using
    well-conditioned `atan2` and exact small-angle Taylor series `1 + s^2 / 6`.
    Rejects zero rows. Explicitly detects unresolved near-antipodal pairs
    (`sin(theta) <= 1e-8` and `cos(theta) <= 0`), setting their tangent output to zero
    and flagging them in `antipodal_mask` (or raising ValueError if `return_antipodal_mask=False`
    and an unresolved antipode is encountered).
    """
    zb = _check_nonzero_rows_unit(Z_base, "Z_base")
    zt = _check_nonzero_rows_unit(Z_target, "Z_target")
    _require(zb.shape == zt.shape, f"Shape mismatch: Z_base={zb.shape}, Z_target={zt.shape}")

    c = np.clip(np.sum(zb * zt, axis=1, keepdims=True), -1.0, 1.0)
    tau = zt - c * zb
    s = np.linalg.norm(tau, axis=1, keepdims=True)
    theta = np.arctan2(s, c)
    antipodal_mask = (s[:, 0] <= 1e-8) & (c[:, 0] <= 0.0)
    if (not return_antipodal_mask) and bool(np.any(antipodal_mask)):
        raise ValueError(
            f"Unresolved near-antipodal geodesic pair detected on {int(np.sum(antipodal_mask))} site(s)"
        )
    out = np.zeros_like(zb)
    small = (s[:, 0] <= 1e-8) & (c[:, 0] > 0.0) & (s[:, 0] > 0.0)
    reg = s[:, 0] > 1e-8
    if bool(np.any(small)):
        ss = s[small]
        out[small] = (1.0 + (ss * ss) / 6.0) * tau[small]
    if bool(np.any(reg)):
        out[reg] = (theta[reg] / s[reg]) * tau[reg]
    out[antipodal_mask] = 0.0
    out = out - np.sum(out * zb, axis=1, keepdims=True) * zb
    if return_antipodal_mask:
        return out, antipodal_mask.copy()
    return out


def invert_sphere_exp_map_motion(
    z_before: Sequence[Sequence[float]] | np.ndarray,
    z_after: Sequence[Sequence[float]] | np.ndarray,
    endogenous_tangents: Sequence[Sequence[float]] | np.ndarray,
    *,
    dt: float,
    max_step_angle: float = 1.45,
    capped_mask: Sequence[bool] | np.ndarray | None = None,
    near_zero_floor: float = 1e-12,
    raw_rms_dose_floor: float = 1e-12,
) -> dict[str, Any]:
    """
    Exact spherical geodesic log-map motion inverse (`Motion.lean` + Wave 35 `living_cavity.py`):
      `v_tot_i = Log_{z_i}(z_i^+) / dt`, `r_i = tangProj_{z_i}(v_tot_i - f_i)`.
    Explicitly flags AND excludes as saturated:
      - sites at or above `max_step_angle - 1e-6` or `cos <= 1e-6`,
      - sites explicitly marked in `capped_mask` (propagated from `sphere_exp_map`), and
      - unresolved near-antipodal sites (`antipodal_mask`).
    """
    zb = _check_nonzero_rows_unit(z_before, "z_before")
    za = _check_nonzero_rows_unit(z_after, "z_after")
    f_end = _check_f64_array(endogenous_tangents, "endogenous_tangents", ndim=2, allow_zero=True)
    _require(zb.shape == za.shape and zb.shape == f_end.shape, "Shape mismatch in invert_sphere_exp_map_motion")
    dt_v = _check_float(dt, "dt", lo=1e-12, hi=10.0)
    ang_cap = _check_float(max_step_angle, "max_step_angle", lo=1e-6, hi=0.5 * math.pi - 1e-3)
    nz_fl = _check_float(near_zero_floor, "near_zero_floor", lo=0.0, hi=1e-3)
    dose_fl = _check_float(raw_rms_dose_floor, "raw_rms_dose_floor", lo=0.0, hi=1e-3)

    n, d = zb.shape
    c = np.clip(np.sum(zb * za, axis=1), -1.0, 1.0)
    tau = za - c[:, None] * zb
    s = np.linalg.norm(tau, axis=1)
    thetas = np.arctan2(s, c)
    log_vecs, antipodal = sphere_log_map(zb, za, return_antipodal_mask=True)
    saturated = (thetas >= ang_cap - 1e-6) | (c <= 1e-6) | antipodal
    if capped_mask is not None:
        saturated = saturated | _check_strict_bool_mask(capped_mask, "capped_mask", n)
    near_zero = (s <= nz_fl) & (c > 0.0)
    v_tot = log_vecs / dt_v
    v_tot[saturated] = 0.0

    residuals = v_tot - f_end
    residuals = residuals - np.sum(residuals * zb, axis=1, keepdims=True) * zb
    if not bool(np.all(np.isfinite(residuals))):
        raise ValueError("Motion inverse residual overflowed float64")
    res_norms = np.linalg.norm(residuals, axis=1)
    if not bool(np.all(np.isfinite(res_norms))):
        raise ValueError("Motion inverse residual row norm overflowed float64")
    rms_res = res_norms / math.sqrt(float(max(d, 1)))
    below_dose = rms_res < dose_fl
    eligible = ~saturated
    return {
        "residuals": residuals,
        "v_total": v_tot,
        "thetas": thetas,
        "sin_thetas": s,
        "residual_norms": res_norms,
        "residual_rms": rms_res,
        "saturated_mask": saturated,
        "antipodal_mask": antipodal,
        "near_zero_mask": near_zero,
        "below_dose_floor_mask": below_dose,
        "eligible_mask": eligible,
        "n_saturated": int(np.sum(saturated)),
        "n_antipodal": int(np.sum(antipodal)),
        "n_near_zero": int(np.sum(near_zero)),
        "n_below_dose_floor": int(np.sum(below_dose)),
        "n_eligible": int(np.sum(eligible)),
    }


@dataclass(frozen=True)
class TwoViewOnsetReadout:
    """
    Raw token identity decoded blindly at onset step 1, strictly separate from history.
    Reports BOTH internal blind consistency diagnostics:
      - `max_fitted_plane_ratio_residual`: unnormalized internal consistency residual
        `||across(w, e, d + a_hat * z)|| / ||across(w, e, z)||` evaluated at the fitted
        `a_hat = planeRatio(z, d, w, e)` (`None` if no valid pairs; note this is an internal
        geometric consistency diagnostic and does NOT bound coherent cue displacement — use
        `compute_motion_lean_reference_bound` with an oracle reference `u_true` on known-input
        audits to verify `Motion.lean:151-160` directly!), and
      - `max_normalized_plane_err`: unit-vector residual consistency (`None` if no valid pairs).
    Never coerces missing held-out third-site errors (`None`) to `0.0`.
    """

    u_recovered: np.ndarray
    mean_fallback: np.ndarray
    valid: bool
    ambiguous: bool
    cross_validated_multiview: bool
    has_heldout_third_site: bool
    abstain_reason: str
    n_eligible_sites: int
    n_saturated_excluded: int
    n_below_dose_excluded: int
    n_near_zero_seen: int
    n_active_sites: int
    n_valid_pairs: int
    effective_pair_count: float
    pair_coherence: float
    max_pair_sep: float
    min_used_sep_norm: Optional[float]
    max_normalized_plane_err: Optional[float]
    max_fitted_plane_ratio_residual: Optional[float]
    third_site_max_err: Optional[float]
    heldout_third_site_max_err: Optional[float]
    heldout_third_site_weighted_err: Optional[float]
    max_residual_norm: float


def decode_covariant_two_view_motion(
    z_before: Sequence[Sequence[float]] | np.ndarray,
    residuals: Sequence[Sequence[float]] | np.ndarray,
    *,
    eligible_mask: Sequence[bool] | np.ndarray | None = None,
    saturated_mask: Sequence[bool] | np.ndarray | None = None,
    near_zero_mask: Sequence[bool] | np.ndarray | None = None,
    below_dose_floor_mask: Sequence[bool] | np.ndarray | None = None,
    rel_norm_floor: float = 1e-4,
    abs_norm_floor: float = 1e-10,
    sep_floor: float = 1e-8,
    plane_err_tol: float = 1e-4,
    max_ratio_error: float = 5e-2,
    consensus_tol: float = 0.99,
    third_site_tol: float = 1e-3,
    require_third_site_cv: bool = False,
) -> TwoViewOnsetReadout:
    """
    Pure-Physics Zero-`argmax` `O(D)` + `det(Q) = -1` Covariant Two-View Shared-Input Decoder
    implementing `Motion.lean` (`recover_shared_input`, `planeRatio`, exact unnormalized
    `ratio_error = ||across w e (d + a*z)|| / ||across w e z||`) plus true held-out 3rd-site CV.

    Scale-invariant under uniform positive gain scaling `r -> c * r` (`c > abs_norm_floor`).
    Never mixes `mean_fallback` into `u_recovered`.
    """
    zb = _check_nonzero_rows_unit(z_before, "z_before")
    r_mat = _check_f64_array(residuals, "residuals", ndim=2, allow_zero=True)
    _require(zb.shape == r_mat.shape, f"Shape mismatch: z_before={zb.shape}, residuals={r_mat.shape}")
    n, d = zb.shape

    rel_fl = _check_float(rel_norm_floor, "rel_norm_floor", lo=0.0, hi=1.0)
    abs_fl = _check_float(abs_norm_floor, "abs_norm_floor", lo=0.0, hi=1.0)
    sep_fl = _check_float(sep_floor, "sep_floor", lo=1e-15, hi=1.0)
    perr_tol = _check_float(plane_err_tol, "plane_err_tol", lo=1e-15, hi=1.0)
    ratio_tol = _check_float(max_ratio_error, "max_ratio_error", lo=1e-12, hi=10.0)
    cons_tol = _check_float(consensus_tol, "consensus_tol", lo=0.0, hi=1.0)
    ts_tol = _check_float(third_site_tol, "third_site_tol", lo=1e-15, hi=1.0)
    req_cv = _check_bool(require_third_site_cv, "require_third_site_cv")

    elig = np.ones(n, dtype=bool)
    if eligible_mask is not None:
        elig &= _check_strict_bool_mask(eligible_mask, "eligible_mask", n)
    n_sat_excl = 0
    if saturated_mask is not None:
        sm = _check_strict_bool_mask(saturated_mask, "saturated_mask", n)
        n_sat_excl = int(np.sum(sm))
        elig &= ~sm
    n_dose_excl = 0
    if below_dose_floor_mask is not None:
        dm = _check_strict_bool_mask(below_dose_floor_mask, "below_dose_floor_mask", n)
        n_dose_excl = int(np.sum(dm))
        elig &= ~dm
    n_nz_seen = 0
    if near_zero_mask is not None:
        nzm = _check_strict_bool_mask(near_zero_mask, "near_zero_mask", n)
        n_nz_seen = int(np.sum(nzm))

    r_tang = r_mat - np.sum(r_mat * zb, axis=1, keepdims=True) * zb
    if not bool(np.all(np.isfinite(r_tang))):
        raise ValueError("Tangent residual projection overflowed float64")
    norms = np.linalg.norm(r_tang, axis=1)
    if not bool(np.all(np.isfinite(norms))):
        raise ValueError("Residual row norm overflowed float64")
    elig_ids = [i for i in range(n) if bool(elig[i])]
    if elig_ids:
        mean_raw = np.mean(r_tang[elig_ids], axis=0)
        max_norm = float(np.max(norms[elig_ids]))
    else:
        mean_raw = np.zeros(d, dtype=np.float64)
        max_norm = 0.0
    mean_fallback = _unit_vec(mean_raw)

    eff_floor = max(abs_fl, rel_fl * max_norm)
    active_ids = [
        i for i in elig_ids if float(norms[i]) > 0.0 and float(norms[i]) >= eff_floor and max_norm > 0.0 and max_norm >= abs_fl
    ]

    def _abstain(
        reason: str,
        *,
        n_vp: int = 0,
        eff_pairs: float = 0.0,
        p_coh: float = 0.0,
        max_sep_v: float = 0.0,
        min_sep_v: Optional[float] = None,
        max_pe: Optional[float] = None,
        max_re: Optional[float] = None,
        ts_in: Optional[float] = None,
        ts_ho: Optional[float] = None,
        ts_ho_w: Optional[float] = None,
    ) -> TwoViewOnsetReadout:
        return TwoViewOnsetReadout(
            u_recovered=np.zeros(d, dtype=np.float64),
            mean_fallback=mean_fallback,
            valid=False,
            ambiguous=True,
            cross_validated_multiview=False,
            has_heldout_third_site=len(active_ids) >= 3,
            abstain_reason=reason,
            n_eligible_sites=len(elig_ids),
            n_saturated_excluded=n_sat_excl,
            n_below_dose_excluded=n_dose_excl,
            n_near_zero_seen=n_nz_seen,
            n_active_sites=len(active_ids),
            n_valid_pairs=int(n_vp),
            effective_pair_count=float(eff_pairs),
            pair_coherence=float(p_coh),
            max_pair_sep=float(max_sep_v),
            min_used_sep_norm=min_sep_v,
            max_normalized_plane_err=max_pe,
            max_fitted_plane_ratio_residual=max_re,
            third_site_max_err=ts_in,
            heldout_third_site_max_err=ts_ho,
            heldout_third_site_weighted_err=ts_ho_w,
            max_residual_norm=max_norm,
        )

    if len(active_ids) < 2:
        reason = "BELOW_DOSE_FLOOR" if (n_dose_excl > 0 and len(elig_ids) < 2) else "TOO_FEW_ELIGIBLE_SITES"
        return _abstain(reason)

    d_hat = np.zeros((n, d), dtype=np.float64)
    r_rel = np.zeros(n, dtype=np.float64)
    for i in active_ids:
        d_hat[i] = r_tang[i] / float(norms[i])
        r_rel[i] = float(norms[i]) / max(max_norm, 1e-30)

    u_acc = np.zeros(d, dtype=np.float64)
    w_sum = 0.0
    w_sq_sum = 0.0
    n_valid_pairs = 0
    max_sep = 0.0
    min_used_sep_norm = float("inf")
    max_p_err = 0.0
    max_lean_re = 0.0
    heldout_max_err = 0.0
    heldout_w_err_sum = 0.0
    heldout_w_sum = 0.0
    all_heldout_pos = True

    for i in active_ids:
        zi = zb[i]
        di = d_hat[i]
        ri2 = float(r_rel[i]) ** 2
        for j in active_ids:
            if j == i:
                continue
            zj = zb[j]
            dj = d_hat[j]
            # across(zj, dj, zi) and across(zj, dj, di)
            u_p = zi - float(np.dot(zi, zj)) * zj - float(np.dot(zi, dj)) * dj
            v_p = di - float(np.dot(di, zj)) * zj - float(np.dot(di, dj)) * dj
            dist = float(np.dot(u_p, u_p))
            if dist > max_sep:
                max_sep = dist
            if dist < sep_fl:
                continue
            ratio = -float(np.dot(u_p, v_p)) / dist
            sol_raw = di + ratio * zi
            sn = float(np.linalg.norm(sol_raw))
            if sn <= _EPS:
                continue
            sol = sol_raw / sn
            if float(np.dot(sol, di)) <= 0.0 or float(np.dot(sol, dj)) <= 0.0:
                continue
            # Exact UNNORMALIZED Motion.lean:151-152 ratio_error: ||across(zj, dj, d_i + a * z_i)|| / ||across(zj, dj, z_i)||
            raw_across_j = sol_raw - float(np.dot(sol_raw, zj)) * zj - float(np.dot(sol_raw, dj)) * dj
            sep_norm = math.sqrt(dist)
            lean_re = float(np.linalg.norm(raw_across_j)) / max(sep_norm, 1e-18)

            # Normalized plane consistency residual on both views
            err_j = float(np.linalg.norm(sol - float(np.dot(sol, zj)) * zj - float(np.dot(sol, dj)) * dj))
            err_i = float(np.linalg.norm(sol - float(np.dot(sol, zi)) * zi - float(np.dot(sol, di)) * di))
            p_err = max(err_i, err_j)

            if p_err <= perr_tol and lean_re <= ratio_tol:
                w_ij = dist * ri2 * (float(r_rel[j]) ** 2)
                u_acc += w_ij * sol
                w_sum += w_ij
                w_sq_sum += w_ij * w_ij
                n_valid_pairs += 1
                if p_err > max_p_err:
                    max_p_err = p_err
                if lean_re > max_lean_re:
                    max_lean_re = lean_re
                if sep_norm < min_used_sep_norm:
                    min_used_sep_norm = sep_norm
                if len(active_ids) >= 3:
                    pair_ho_max = 0.0
                    for k in active_ids:
                        if k == i or k == j:
                            continue
                        zk = zb[k]
                        dk = d_hat[k]
                        if float(np.dot(sol, dk)) <= 0.0:
                            all_heldout_pos = False
                        ek = float(np.linalg.norm(sol - float(np.dot(sol, zk)) * zk - float(np.dot(sol, dk)) * dk))
                        if ek > pair_ho_max:
                            pair_ho_max = ek
                    if pair_ho_max > heldout_max_err:
                        heldout_max_err = pair_ho_max
                    heldout_w_err_sum += w_ij * pair_ho_max
                    heldout_w_sum += w_ij

    if n_valid_pairs == 0 or w_sum <= _EPS:
        return _abstain(
            "NO_SEPARATED_PAIRS",
            max_sep_v=max_sep,
            min_sep_v=None,
            max_pe=None,
            max_re=None,
        )

    eff_pairs = float((w_sum * w_sum) / max(w_sq_sum, 1e-30))
    u_mean = u_acc / w_sum
    pair_coh = float(np.linalg.norm(u_mean))
    u_rec = (u_mean / pair_coh) if pair_coh > _EPS else np.zeros(d, dtype=np.float64)
    min_sep_out: Optional[float] = None if not math.isfinite(min_used_sep_norm) else float(min_used_sep_norm)

    third_max_err = 0.0
    all_pos = True
    for k in active_ids:
        zk = zb[k]
        dk = d_hat[k]
        if float(np.dot(u_rec, dk)) <= 0.0:
            all_pos = False
        ek = float(np.linalg.norm(u_rec - float(np.dot(u_rec, zk)) * zk - float(np.dot(u_rec, dk)) * dk))
        if ek > third_max_err:
            third_max_err = ek

    has_ho = len(active_ids) >= 3
    ho_max_out: Optional[float] = float(heldout_max_err) if has_ho else None
    ho_w_out: Optional[float] = float(heldout_w_err_sum / max(heldout_w_sum, 1e-30)) if has_ho else None
    cv_multiview = bool(
        has_ho
        and (pair_coh >= cons_tol)
        and all_pos
        and all_heldout_pos
        and (third_max_err <= ts_tol)
        and (heldout_max_err <= ts_tol)
    )

    if pair_coh < cons_tol:
        return _abstain(
            "LOW_PAIR_CONSENSUS",
            n_vp=n_valid_pairs,
            eff_pairs=eff_pairs,
            p_coh=pair_coh,
            max_sep_v=max_sep,
            min_sep_v=min_sep_out,
            max_pe=max_p_err,
            max_re=max_lean_re,
            ts_in=third_max_err,
            ts_ho=ho_max_out,
            ts_ho_w=ho_w_out,
        )
    if (not all_pos) or (has_ho and not all_heldout_pos):
        return _abstain(
            "NEGATIVE_SIGN_CONFLICT",
            n_vp=n_valid_pairs,
            eff_pairs=eff_pairs,
            p_coh=pair_coh,
            max_sep_v=max_sep,
            min_sep_v=min_sep_out,
            max_pe=max_p_err,
            max_re=max_lean_re,
            ts_in=third_max_err,
            ts_ho=ho_max_out,
            ts_ho_w=ho_w_out,
        )
    if (third_max_err > ts_tol) or (has_ho and heldout_max_err > ts_tol):
        return _abstain(
            "THIRD_SITE_RESIDUAL_EXCEEDED",
            n_vp=n_valid_pairs,
            eff_pairs=eff_pairs,
            p_coh=pair_coh,
            max_sep_v=max_sep,
            min_sep_v=min_sep_out,
            max_pe=max_p_err,
            max_re=max_lean_re,
            ts_in=third_max_err,
            ts_ho=ho_max_out,
            ts_ho_w=ho_w_out,
        )
    if req_cv and not cv_multiview:
        return _abstain(
            "MISSING_THIRD_SITE_CV",
            n_vp=n_valid_pairs,
            eff_pairs=eff_pairs,
            p_coh=pair_coh,
            max_sep_v=max_sep,
            min_sep_v=min_sep_out,
            max_pe=max_p_err,
            max_re=max_lean_re,
            ts_in=third_max_err,
            ts_ho=ho_max_out,
            ts_ho_w=ho_w_out,
        )

    return TwoViewOnsetReadout(
        u_recovered=u_rec,
        mean_fallback=mean_fallback,
        valid=True,
        ambiguous=False,
        cross_validated_multiview=cv_multiview,
        has_heldout_third_site=has_ho,
        abstain_reason="OK_MULTIVIEW_CV" if cv_multiview else "OK_TWO_SITE_ONLY",
        n_eligible_sites=len(elig_ids),
        n_saturated_excluded=n_sat_excl,
        n_below_dose_excluded=n_dose_excl,
        n_near_zero_seen=n_nz_seen,
        n_active_sites=len(active_ids),
        n_valid_pairs=int(n_valid_pairs),
        effective_pair_count=eff_pairs,
        pair_coherence=pair_coh,
        max_pair_sep=max_sep,
        min_used_sep_norm=min_sep_out,
        max_normalized_plane_err=max_p_err,
        max_fitted_plane_ratio_residual=max_lean_re,
        third_site_max_err=third_max_err,
        heldout_third_site_max_err=ho_max_out,
        heldout_third_site_weighted_err=ho_w_out,
        max_residual_norm=max_norm,
    )


def compute_motion_lean_reference_bound(
    z_before: Sequence[Sequence[float]] | np.ndarray,
    residuals: Sequence[Sequence[float]] | np.ndarray,
    u_true: Sequence[float] | np.ndarray,
    *,
    eligible_mask: Sequence[bool] | np.ndarray | None = None,
    rel_norm_floor: float = 1e-4,
    abs_norm_floor: float = 1e-10,
    sep_floor: float = 1e-8,
) -> dict[str, Any]:
    """
    Known-input verification of `Motion.lean:151-175` (`ratio_error` & `two_responses`):
    For each separated active pair `(i, j)`, computes the exact oracle reference coefficient
    `a_ref = <z_i, u_true> / ||tangent(z_i, u_true)||`, the actual coefficient error
    `|planeRatio(z_i, d_i, z_j, d_j) - a_ref|`, and the exact `Motion.lean:152` upper bound
    `||across(z_j, d_j, d_i + a_ref * z_i)|| / ||across(z_j, d_j, z_i)||`.
    """
    zb = _check_nonzero_rows_unit(z_before, "z_before")
    r_mat = _check_f64_array(residuals, "residuals", ndim=2, allow_zero=True)
    ut = _unit_vec(_check_f64_array(u_true, "u_true", ndim=1, allow_zero=False))
    _require(zb.shape == r_mat.shape and zb.shape[1] == ut.shape[0], "Shape mismatch in compute_motion_lean_reference_bound")
    n = zb.shape[0]
    elig = np.ones(n, dtype=bool)
    if eligible_mask is not None:
        elig &= _check_strict_bool_mask(eligible_mask, "eligible_mask", n)

    r_tang = r_mat - np.sum(r_mat * zb, axis=1, keepdims=True) * zb
    if not bool(np.all(np.isfinite(r_tang))):
        raise ValueError("Tangent residual projection overflowed float64")
    norms = np.linalg.norm(r_tang, axis=1)
    if not bool(np.all(np.isfinite(norms))):
        raise ValueError("Residual row norm overflowed float64")
    elig_ids = [i for i in range(n) if bool(elig[i])]
    max_norm = float(np.max(norms[elig_ids])) if elig_ids else 0.0
    eff_floor = max(float(abs_norm_floor), float(rel_norm_floor) * max_norm)
    active_ids = [i for i in elig_ids if float(norms[i]) > 0.0 and float(norms[i]) >= eff_floor and max_norm > 0.0]

    d_hat = np.zeros_like(zb)
    for i in active_ids:
        d_hat[i] = r_tang[i] / float(norms[i])

    n_pairs = 0
    max_actual_err = 0.0
    max_ref_bound = 0.0
    all_sat = True
    for i in active_ids:
        zi = zb[i]
        di = d_hat[i]
        ti_true = ut - float(np.dot(ut, zi)) * zi
        ti_norm = float(np.linalg.norm(ti_true))
        if ti_norm <= _EPS:
            continue
        a_ref = float(np.dot(zi, ut)) / ti_norm
        for j in active_ids:
            if j == i:
                continue
            zj = zb[j]
            dj = d_hat[j]
            u_p = zi - float(np.dot(zi, zj)) * zj - float(np.dot(zi, dj)) * dj
            v_p = di - float(np.dot(di, zj)) * zj - float(np.dot(di, dj)) * dj
            dist = float(np.dot(u_p, u_p))
            if dist < float(sep_floor):
                continue
            a_hat = -float(np.dot(u_p, v_p)) / dist
            actual_err = abs(a_hat - a_ref)
            combo = di + a_ref * zi
            across_combo = combo - float(np.dot(combo, zj)) * zj - float(np.dot(combo, dj)) * dj
            ref_bound = float(np.linalg.norm(across_combo)) / math.sqrt(dist)
            n_pairs += 1
            if actual_err > max_actual_err:
                max_actual_err = actual_err
            if ref_bound > max_ref_bound:
                max_ref_bound = ref_bound
            if actual_err > ref_bound + 1e-12:
                all_sat = False
    return {
        "n_pairs_checked": int(n_pairs),
        "max_actual_coeff_err": float(max_actual_err) if n_pairs > 0 else None,
        "max_lean_reference_bound": float(max_ref_bound) if n_pairs > 0 else None,
        "all_pairs_satisfy_lean_bound": bool(all_sat and n_pairs > 0),
    }


def _sphere_parallel_transport(z_old: np.ndarray, z_new: np.ndarray, W: np.ndarray) -> np.ndarray:
    """
    Exact isometric parallel transport of tangent vectors `W in T_{z_old} (S^{D-1})^N` along the
    geodesic `z_old -> z_new`:
      `T(w) = w - (<z_new, w> / (1 + <z_old, z_new>)) * (z_old + z_new)`.
    Preserves all inner products to machine precision (`~1e-16`) and is strictly `O(D)` + `det(Q)=-1` covariant.
    """
    denom = np.maximum(1.0 + np.sum(z_old * z_new, axis=1, keepdims=True), 1e-15)
    coeff = np.sum(z_new * W, axis=1, keepdims=True) / denom
    out = W - coeff * (z_old + z_new)
    return out - np.sum(out * z_new, axis=1, keepdims=True) * z_new


def solve_burg_anchors_pure_np(
    K0: np.ndarray,
    *,
    dim: int = 12,
    alpha_burg: float = 2.0,
    eps_anc_scale: float = 0.25,
    gamma_mean: float = 0.4,
    d0_norm: float = 1.0,
    coupling_norm_mode: str = "regularized_degree",
    steps: int = 1000,
    dt: float = 0.25,
    tol: float = 1e-6,
    seed: int = 42,
    Z_init: Optional[np.ndarray] = None,
) -> tuple[np.ndarray, dict[str, Any]]:
    """
    Pure-NumPy (zero `scipy`, zero eigendecomposition) Burg Log-Det Lohe birth equilibrium solver
    using the EXACT SAME effective coupling operator `_compute_effective_k` as streaming dynamics,
    with Riemannian L-BFGS (`m = 8`), exact isometric spherical parallel transport, recomputed
    curvature reciprocals `rho`, monotone Armijo geodesic backtracking, and explicit `converged` flag.
    """
    K_arr = _check_f64_array(K0, "K0", ndim=2, allow_zero=True)
    _require(K_arr.shape[0] == K_arr.shape[1] and K_arr.shape[0] >= 4, "K0 must be square (N>=4, N>=4)")
    K_sym = np.maximum(0.5 * (K_arr + K_arr.T), 0.0)
    np.fill_diagonal(K_sym, 0.0)
    n_anc = int(K_sym.shape[0])
    d = _check_int(dim, "dim", lo=3, hi=256)
    alpha_v = _check_float(alpha_burg, "alpha_burg", lo=0.0, hi=50.0)
    eps_sc = _check_float(eps_anc_scale, "eps_anc_scale", lo=1e-4, hi=10.0)
    g_mean = _check_float(gamma_mean, "gamma_mean", lo=0.0, hi=20.0)
    d0_v = _check_float(d0_norm, "d0_norm", lo=1e-3, hi=100.0)
    _require(coupling_norm_mode in _ALLOWED_NORM_MODES, f"Unknown coupling_norm_mode '{coupling_norm_mode}'")
    n_steps = _check_int(steps, "steps", lo=1, hi=5000)
    dt_v = _check_float(dt, "dt", lo=1e-4, hi=1.0)
    tol_v = _check_float(tol, "tol", lo=0.0, hi=1.0)

    K_eff = _compute_effective_k(K_sym, norm_mode=coupling_norm_mode, d0_norm=d0_v)

    if Z_init is not None:
        Z = _check_nonzero_rows_unit(Z_init, "Z_init")
        _require(Z.shape == (n_anc, d), f"Z_init shape {Z.shape} != ({n_anc}, {d})")
    else:
        rng = np.random.default_rng(int(seed))
        Z = _check_nonzero_rows_unit(rng.standard_normal((n_anc, d)), "Z_rand")

    eps = eps_sc / float(d)
    I_d = np.eye(d, dtype=np.float64)

    def _energy(z_cur: np.ndarray) -> float:
        c_cur = (z_cur.T @ z_cur) / float(n_anc)
        _, ld = np.linalg.slogdet(c_cur + eps * I_d)
        m_cur = np.mean(z_cur, axis=0)
        return (
            (-0.5 / float(n_anc)) * float(np.sum(z_cur * (K_eff @ z_cur)))
            - 0.5 * (alpha_v / float(d)) * float(ld)
            + 0.5 * g_mean * float(np.dot(m_cur, m_cur))
        )

    def _tangent_field(z_cur: np.ndarray) -> np.ndarray:
        c_cur = (z_cur.T @ z_cur) / float(n_anc)
        c_inv = _spd_inv_cholesky(c_cur + eps * I_d)
        m_cur = np.mean(z_cur, axis=0, keepdims=True)
        g_cur = (K_eff @ z_cur) + (alpha_v / float(d)) * (z_cur @ c_inv) - g_mean * m_cur
        return g_cur - np.sum(g_cur * z_cur, axis=1, keepdims=True) * z_cur

    def _proj(z_cur: np.ndarray, v_cur: np.ndarray) -> np.ndarray:
        return v_cur - np.sum(v_cur * z_cur, axis=1, keepdims=True) * z_cur

    e_init = _energy(Z)
    e_cur = e_init
    V = _tangent_field(Z)
    s_list: list[np.ndarray] = []
    y_list: list[np.ndarray] = []
    rho_list: list[float] = []
    m_hist = 8
    steps_run = 0
    for st in range(n_steps):
        max_tang = float(np.max(np.linalg.norm(V, axis=1)))
        if max_tang < tol_v:
            break
        q = V.copy()
        alphas: list[float] = []
        for sk, yk, rk in zip(reversed(s_list), reversed(y_list), reversed(rho_list)):
            a = rk * float(np.sum(sk * q))
            alphas.append(a)
            q = q - a * yk
        if s_list:
            sy_last = float(np.sum(s_list[-1] * y_list[-1]))
            yy_last = float(np.sum(y_list[-1] * y_list[-1]))
            gamma_scale = sy_last / max(yy_last, 1e-18)
        else:
            gamma_scale = dt_v
        r = gamma_scale * q
        for sk, yk, rk, a in zip(s_list, y_list, rho_list, reversed(alphas)):
            b = rk * float(np.sum(yk * r))
            r = r + sk * (a - b)
        p = _proj(Z, r)
        pv = float(np.sum(p * V))
        if pv <= 1e-18:
            p = V.copy()
            s_list.clear()
            y_list.clear()
            rho_list.clear()
            pv = float(np.sum(p * V))

        step = 1.0
        accepted = False
        for _ in range(18):
            Zn, _, _ = sphere_exp_map(Z, step * p, 1.0, max_angle=0.5)
            e_try = _energy(Zn)
            if e_try <= e_cur - 1e-4 * step * (pv / float(n_anc)) + 1e-15:
                Vn = _tangent_field(Zn)
                # Always transport ALL existing curvature pairs isometrically & recompute consistent rho!
                new_s: list[np.ndarray] = []
                new_y: list[np.ndarray] = []
                new_r: list[float] = []
                for sk, yk in zip(s_list, y_list):
                    st_k = _sphere_parallel_transport(Z, Zn, sk)
                    yt_k = _sphere_parallel_transport(Z, Zn, yk)
                    sy_k = float(np.sum(st_k * yt_k))
                    sn_yn_k = float(np.linalg.norm(st_k) * np.linalg.norm(yt_k))
                    if sy_k > 1e-14 * sn_yn_k and sn_yn_k > 1e-18:
                        new_s.append(st_k)
                        new_y.append(yt_k)
                        new_r.append(1.0 / sy_k)
                log_step, anti_step = sphere_log_map(Z, Zn, return_antipodal_mask=True)
                if not bool(np.any(anti_step)):
                    s_new = _sphere_parallel_transport(Z, Zn, log_step)
                    y_new = _sphere_parallel_transport(Z, Zn, V) - Vn
                    sy_new = float(np.sum(s_new * y_new))
                    sn_yn = float(np.linalg.norm(s_new) * np.linalg.norm(y_new))
                    if sy_new > 1e-14 * sn_yn and sn_yn > 1e-18:
                        new_s.append(s_new)
                        new_y.append(y_new)
                        new_r.append(1.0 / sy_new)
                if len(new_s) > m_hist:
                    new_s = new_s[-m_hist:]
                    new_y = new_y[-m_hist:]
                    new_r = new_r[-m_hist:]
                s_list, y_list, rho_list = new_s, new_y, new_r
                Z = Zn
                V = Vn
                e_cur = e_try
                accepted = True
                break
            step *= 0.5
        if not accepted:
            if s_list:
                s_list.clear()
                y_list.clear()
                rho_list.clear()
                continue
            break
        steps_run = st + 1

    max_tang = float(np.max(np.linalg.norm(V, axis=1)))
    converged = bool(max_tang < tol_v)
    e_final = e_cur
    C_fin = (Z.T @ Z) / float(n_anc)
    tr_c = float(np.trace(C_fin))
    pr = (tr_c * tr_c) / max(float(np.sum(C_fin * C_fin)), _EPS)
    return Z, {
        "energy_init": float(e_init),
        "energy_final": float(e_final),
        "energy_delta": float(e_final - e_init),
        "participation_ratio": float(pr),
        "max_endogenous_tangent": float(max_tang),
        "steps_run": float(steps_run),
        "tol": float(tol_v),
        "converged": converged,
    }


def build_householder_reflection(dim: int, seed: int) -> np.ndarray:
    """Deterministic improper orthogonal reflection `Q in O(dim)` with `det(Q) = -1`."""
    d = _check_int(dim, "dim", lo=2, hi=256)
    rng = np.random.default_rng(int(seed))
    u = _unit_vec(rng.standard_normal(d))
    Q = np.eye(d, dtype=np.float64) - 2.0 * np.outer(u, u)
    return np.ascontiguousarray(Q, dtype=np.float64)


# ---------------------------------------------------------------------------
# Sensor Configuration & Readout Dataclasses
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class LivingSensorConfig:
    """
    Validation-locked pure-physics configuration for `LivingZeroNNPerturbationSensor`.
    Supports clean independent ablations of `living_k`, `living_a`, `use_meta_alignment`,
    `coupling_norm_mode`, and canonical zero-nucleation `k_nuc = 0.0`.
    """

    alpha_burg: float = 2.0
    eps_anc_scale: float = 0.25
    gamma_mean: float = 0.4
    eps_hist: float = 1.5
    beta_hist: float = 0.04
    beta_in: float = 0.95
    eta_k: float = 1.6
    r_coord: float = 6.2
    k_nuc: float = 0.75
    k_cap: float = 5.0
    d0_norm: float = 1.0
    eta_a: float = 0.55
    gamma_a: float = 0.03
    lambda_a: float = 0.55
    a_sat: float = 0.30
    tau_fast: float = 0.5
    tau_slow: float = 3.0
    max_step_angle: float = 1.45
    frontier_weight_sat: float = 0.50
    gate_mass_min: float = 0.15
    gate_power_ratio_min: float = 4.0
    cue_exposure_min: float = 1.0
    living_k: bool = True
    living_a: bool = True
    use_meta_alignment: bool = True
    coupling_norm_mode: str = "regularized_degree"
    chiral_norm_mode: str = "regularized_degree"

    def __post_init__(self) -> None:
        _check_float(self.alpha_burg, "alpha_burg", lo=0.0, hi=50.0)
        _check_float(self.eps_anc_scale, "eps_anc_scale", lo=1e-4, hi=10.0)
        _check_float(self.gamma_mean, "gamma_mean", lo=0.0, hi=20.0)
        _check_float(self.eps_hist, "eps_hist", lo=1e-3, hi=100.0)
        _check_float(self.beta_hist, "beta_hist", lo=0.0, hi=5.0)
        _check_float(self.beta_in, "beta_in", lo=1e-4, hi=20.0)
        _check_float(self.eta_k, "eta_k", lo=0.0, hi=20.0)
        _check_float(self.r_coord, "r_coord", lo=4.05, hi=50.0)
        _check_float(self.k_nuc, "k_nuc", lo=0.0, hi=10.0)
        _check_float(self.k_cap, "k_cap", lo=0.1, hi=50.0)
        _check_float(self.d0_norm, "d0_norm", lo=1e-3, hi=100.0)
        _check_float(self.eta_a, "eta_a", lo=0.0, hi=20.0)
        _check_float(self.gamma_a, "gamma_a", lo=0.0, hi=5.0)
        _check_float(self.lambda_a, "lambda_a", lo=0.0, hi=10.0)
        _check_float(self.a_sat, "a_sat", lo=1e-3, hi=100.0)
        tf = _check_float(self.tau_fast, "tau_fast", lo=1e-3, hi=100.0)
        ts = _check_float(self.tau_slow, "tau_slow", lo=1e-3, hi=500.0)
        _require(tf < ts, f"Motion.lean requires tau_fast < tau_slow, got {tf} >= {ts}")
        _check_float(self.max_step_angle, "max_step_angle", lo=0.05, hi=0.5 * math.pi - 1e-3)
        _check_float(self.frontier_weight_sat, "frontier_weight_sat", lo=1e-6, hi=100.0)
        _check_float(self.gate_mass_min, "gate_mass_min", lo=0.0, hi=100.0)
        _check_float(self.gate_power_ratio_min, "gate_power_ratio_min", lo=4.0, hi=100.0)
        _check_float(self.cue_exposure_min, "cue_exposure_min", lo=0.0, hi=100.0)
        _check_bool(self.living_k, "living_k")
        _check_bool(self.living_a, "living_a")
        _check_bool(self.use_meta_alignment, "use_meta_alignment")
        _require(self.coupling_norm_mode in _ALLOWED_NORM_MODES, f"Bad coupling_norm_mode: {self.coupling_norm_mode}")
        _require(self.chiral_norm_mode in _ALLOWED_NORM_MODES, f"Bad chiral_norm_mode: {self.chiral_norm_mode}")

    @property
    def c_crit(self) -> float:
        """Exact `U(1)` CliffordCLR critical alignment threshold `4 / r_coord`."""
        return 4.0 / float(self.r_coord)


@dataclass(frozen=True)
class PerturbationTransientReadout:
    """
    Complete matched no-input sibling differential readout separating:
      1. Raw token identity (`onset_raw_token`),
      2. History-conditioned signed distributed transient (`bivector_integral`,
         `probe_tangent_vector`, `site_transient_integral`),
      3. TWO exploratory gates reported independently (NEVER conflated, and neither claiming exact
         equivalence to DO-11's `MotionGate.lean:8-23` local-exposure / recent-vs-saved semantics):
         - Exploratory bivector matrix gate (`current_power`, `noise_power`, `power_noise_ratio`,
           `transient_mass`, `matrix_gate_open`),
         - Exploratory DO-11-inspired cue-response gate on `v_k = T_k @ q_hat` using the exact
           `Motion.lean` cue-power inequality + Burg subspace exposure (`cue_current_power`,
           `cue_noise_power`, `cue_power_noise_ratio`, `cue_transient_mass`, `cue_exposure_mass`,
           `cue_power_gate_open`, `cue_response_gate_open`),
      4. Explicit clock, saturation, and Burg subspace-familiarity telemetry.
    """

    onset_raw_token: TwoViewOnsetReadout
    bivector_integral: np.ndarray            # (D, D) skew-symmetric Clifford grade-2 transient in so(D)
    probe_tangent_vector: np.ndarray         # (D,) signed tangent transient T_int @ q_hat perp q_hat
    site_transient_integral: np.ndarray      # (N, D) distributed per-site lateral transient
    site_weights: np.ndarray                 # (N,) readout site weights
    # Exploratory bivector matrix gate
    current_power: float                     # ||T_int||_F^2
    noise_power: float                       # dt * sum_k ||T_k||_F^2
    power_noise_ratio: float                 # current_power / noise_power (<= T_probe by Cauchy)
    transient_mass: float                    # dt * sum_k ||T_k||_F
    matrix_gate_open: bool                   # onset valid & mass >= gate_mass_min & current_power > 4 * noise_power
    # Exploratory DO-11-inspired cue-response gate on v_k = T_k @ q_hat
    cue_current_power: float                 # ||dt * sum_k (T_k @ q_hat)||^2
    cue_noise_power: float                   # dt * sum_k ||T_k @ q_hat||^2
    cue_power_noise_ratio: float             # cue_current_power / cue_noise_power (<= T_probe by Cauchy)
    cue_transient_mass: float                # dt * sum_k ||T_k @ q_hat||
    cue_exposure_mass: float                 # dt * sum_k (phi_Burg^2 * mean_i max(0, <z_i^sib, q_hat>)^2 * D)
    cue_power_gate_open: bool                # onset valid & cue_current_power > 4 * cue_noise_power & cue_transient_mass >= 0.05
    cue_response_gate_open: bool             # onset valid & cue_exposure_mass >= cue_exposure_min & cue_transient_mass >= 0.05 & cue_current_power > 4 * cue_noise_power
    # Burg precision & clock telemetry
    burg_familiarity: float
    burg_surprise: float
    probe_dt: float
    probe_steps: int
    probe_duration: float
    parent_sim_time: float
    step_cap_activations: int
    readout_mode: str


@dataclass(frozen=True)
class PairedReadoutResult:
    """
    Unconfounded readout-only non-smearing comparison evaluated on the EXACT SAME evolved state
    and EXACT SAME matched-sibling trajectory `(sib, drv)`:
      - `frontier`: local phase-mismatch frontier-weighted readout (`w_m92`)
      - `flat_gain_matched`: uniform `1/N` readout rescaled to match the L1 weight sum of
        `frontier` within floating-point tolerance (`<= 1e-13`), isolating pure smearing geometry
        with zero amplitude or upstream-dynamics confound.
    """

    frontier: PerturbationTransientReadout
    flat_gain_matched: PerturbationTransientReadout
    weight_sum_l1: float


# ---------------------------------------------------------------------------
# Main Living ZeroNN Perturbation Sensor (Wave 36 Drop-In Interface)
# ---------------------------------------------------------------------------


class LivingZeroNNPerturbationSensor:
    """
    Warm-Start Living ZeroNN Perturbation Sensor (`dK/dt != 0`).

    Never resets across streaming windows. Calling `probe_perturbation(q)` or
    `probe_perturbation_paired_readouts(q)` is strictly read-only (`0`-bit parent mutation).
    """

    def __init__(
        self,
        Z_anchors: Sequence[Sequence[float]] | np.ndarray,
        K_init: Sequence[Sequence[float]] | np.ndarray,
        config: Optional[LivingSensorConfig] = None,
        *,
        _exact_copy: bool = False,
    ) -> None:
        self.config: LivingSensorConfig = LivingSensorConfig() if config is None else config
        if not isinstance(self.config, LivingSensorConfig):
            raise TypeError(f"config must be LivingSensorConfig, got {type(self.config).__name__}")

        if _exact_copy:
            Z_arr = np.array(Z_anchors, dtype=np.float64, copy=True)
            K_sym = np.array(K_init, dtype=np.float64, copy=True)
            n_anc, dim = int(Z_arr.shape[0]), int(Z_arr.shape[1])
        else:
            Z_arr = _check_nonzero_rows_unit(Z_anchors, "Z_anchors")
            n_anc, dim = int(Z_arr.shape[0]), int(Z_arr.shape[1])
            _require(n_anc >= 4 and dim >= 3, f"Need N >= 4 and D >= 3, got ({n_anc}, {dim})")
            K_arr = _check_f64_array(K_init, "K_init", ndim=2, allow_zero=True)
            _require(K_arr.shape == (n_anc, n_anc), f"K_init shape {K_arr.shape} != ({n_anc}, {n_anc})")
            K_sym = np.maximum(0.5 * (K_arr + K_arr.T), 0.0)
            np.fill_diagonal(K_sym, 0.0)

        self.N: int = n_anc
        self.D: int = dim
        self.Z: np.ndarray = np.ascontiguousarray(Z_arr, dtype=np.float64)
        self.K: np.ndarray = np.ascontiguousarray(K_sym, dtype=np.float64)
        self.A: np.ndarray = np.zeros((n_anc, n_anc), dtype=np.float64)
        self.P_hist: np.ndarray = np.eye(dim, dtype=np.float64) / float(self.config.eps_hist)
        self.f_site: np.ndarray = np.zeros(n_anc, dtype=np.float64)
        self.s_site: np.ndarray = np.zeros(n_anc, dtype=np.float64)
        self.eps_anc: float = float(self.config.eps_anc_scale) / float(dim)
        self.sim_time: float = 0.0
        self.ticks: int = 0
        self.total_info_gain: float = 0.0
        self.total_step_caps: int = 0

    @classmethod
    def from_birth_graph(
        cls,
        K0: Sequence[Sequence[float]] | np.ndarray,
        *,
        dim: int = 12,
        config: Optional[LivingSensorConfig] = None,
        birth_steps: int = 1000,
        birth_tol: float = 1e-6,
        require_converged: bool = True,
        seed: int = 42,
    ) -> "LivingZeroNNPerturbationSensor":
        """Initialize a settled birth manifold from a symmetric base coupling graph `K0`."""
        cfg = LivingSensorConfig() if config is None else config
        Z0, binfo = solve_burg_anchors_pure_np(
            np.asarray(K0, dtype=np.float64),
            dim=dim,
            alpha_burg=cfg.alpha_burg,
            eps_anc_scale=cfg.eps_anc_scale,
            gamma_mean=cfg.gamma_mean,
            d0_norm=cfg.d0_norm,
            coupling_norm_mode=cfg.coupling_norm_mode,
            steps=birth_steps,
            tol=birth_tol,
            seed=seed,
        )
        if require_converged:
            _require(
                bool(binfo["converged"]),
                f"Birth solver failed to converge: max_endogenous_tangent={binfo['max_endogenous_tangent']:.3e} >= {birth_tol:.3e}",
            )
        obj = cls(Z0, K0, config=cfg)
        if require_converged:
            res = obj.endogenous_equilibrium_residual()
            _require(res < birth_tol * 2.0, f"Post-construction streaming equilibrium residual too high: {res:.3e}")
        return obj

    @classmethod
    def from_anchor_embeddings(
        cls,
        Z_anchors: Sequence[Sequence[float]] | np.ndarray,
        *,
        dormant_scale: float = 0.02,
        config: Optional[LivingSensorConfig] = None,
        settle_birth: bool = True,
        birth_steps: int = 1000,
        birth_tol: float = 1e-6,
        require_converged: bool = True,
    ) -> "LivingZeroNNPerturbationSensor":
        """
        Wave 36 docking entry point: build a poised living manifold directly from an existing
        `(N, D)` anchor atlas on `(S^{D-1})^N` with dormant subcritical birth bonds `K0`.
        """
        cfg = LivingSensorConfig() if config is None else config
        Z_in = _check_nonzero_rows_unit(Z_anchors, "Z_anchors")
        d_sc = _check_float(dormant_scale, "dormant_scale", lo=0.0, hi=10.0)
        K0 = np.maximum(Z_in @ Z_in.T, 0.0) * d_sc
        np.fill_diagonal(K0, 0.0)
        if settle_birth:
            Z0, binfo = solve_burg_anchors_pure_np(
                K0,
                dim=Z_in.shape[1],
                alpha_burg=cfg.alpha_burg,
                eps_anc_scale=cfg.eps_anc_scale,
                gamma_mean=cfg.gamma_mean,
                d0_norm=cfg.d0_norm,
                coupling_norm_mode=cfg.coupling_norm_mode,
                steps=birth_steps,
                tol=birth_tol,
                Z_init=Z_in,
            )
            if require_converged:
                _require(
                    bool(binfo["converged"]),
                    f"Birth solver failed to converge: max_endogenous_tangent={binfo['max_endogenous_tangent']:.3e} >= {birth_tol:.3e}",
                )
        else:
            Z0 = Z_in
        obj = cls(Z0, K0, config=cfg)
        if settle_birth and require_converged:
            res = obj.endogenous_equilibrium_residual()
            _require(res < birth_tol * 2.0, f"Post-construction streaming equilibrium residual too high: {res:.3e}")
        return obj

    def endogenous_equilibrium_residual(self) -> float:
        """Maximum anchor-wise norm of the actual streaming `endogenous_tangent()` field."""
        return float(np.max(np.linalg.norm(self.endogenous_tangent(), axis=1)))

    def clone(self) -> "LivingZeroNNPerturbationSensor":
        """Create a bit-exact isolated clone (`clone().state_digest() == self.state_digest()`)."""
        obj = LivingZeroNNPerturbationSensor(self.Z, self.K, config=self.config, _exact_copy=True)
        obj.A[:, :] = self.A
        obj.P_hist[:, :] = self.P_hist
        obj.f_site[:] = self.f_site
        obj.s_site[:] = self.s_site
        obj.eps_anc = float(self.eps_anc)
        obj.sim_time = float(self.sim_time)
        obj.ticks = int(self.ticks)
        obj.total_info_gain = float(self.total_info_gain)
        obj.total_step_caps = int(self.total_step_caps)
        return obj

    def state_digest(self) -> str:
        """Cryptographic SHA-256 digest of every mutable tensor, scalar, and configuration field."""
        h = hashlib.sha256()
        for arr in (self.Z, self.K, self.A, self.P_hist, self.f_site, self.s_site):
            h.update(np.ascontiguousarray(arr, dtype=np.float64).tobytes())
        meta = (
            f"{self.N}|{self.D}|{self.ticks}|{self.total_step_caps}|"
            f"{self.eps_anc:.17g}|{self.sim_time:.17g}|{self.total_info_gain:.17g}|"
            + json.dumps(asdict(self.config), sort_keys=True, separators=(",", ":"))
        )
        h.update(meta.encode("ascii"))
        return h.hexdigest()

    def apply_orthogonal_frame(self, Q: Sequence[Sequence[float]] | np.ndarray) -> None:
        """
        Exact `O(D)` frame transformation (including improper reflections `det(Q) = -1`):
          `Z -> Z Q^T`, `P_hist -> Q P_hist Q^T`, while `(K, A, f_site, s_site)` are invariant.
        """
        qm = _check_f64_array(Q, "Q", ndim=2, allow_zero=False)
        _require(qm.shape == (self.D, self.D), f"Q shape {qm.shape} != ({self.D}, {self.D})")
        orth_err = float(np.linalg.norm(qm.T @ qm - np.eye(self.D), ord="fro"))
        _require(orth_err <= 1e-8, f"Q must be orthogonal, got ||Q^T Q - I||_F = {orth_err:.3e}")
        self.Z = np.ascontiguousarray(_check_nonzero_rows_unit(self.Z @ qm.T, "Z_rot"), dtype=np.float64)
        p_rot = qm @ self.P_hist @ qm.T
        self.P_hist = np.ascontiguousarray(0.5 * (p_rot + p_rot.T), dtype=np.float64)

    def _effective_k(self, K_mat: Optional[np.ndarray] = None) -> np.ndarray:
        K_use = self.K if K_mat is None else K_mat
        return _compute_effective_k(
            K_use,
            norm_mode=self.config.coupling_norm_mode,
            d0_norm=self.config.d0_norm,
        )

    def _effective_a(self) -> np.ndarray:
        if not self.config.living_a:
            return np.zeros_like(self.A)
        mode = self.config.chiral_norm_mode
        if mode == "regularized_degree":
            a_deg = np.sum(np.abs(self.A), axis=1)
            inv_s = 1.0 / np.sqrt(a_deg + float(self.config.a_sat))
            return (self.A * inv_s[:, None]) * inv_s[None, :]
        if mode == "extensive_unnorm":
            return self.A / max(float(self.N), 1.0)
        if mode == "gain_matched_extensive":
            raw_n = float(np.linalg.norm(self.A, ord="fro"))
            a_deg = np.sum(np.abs(self.A), axis=1)
            inv_s = 1.0 / np.sqrt(a_deg + float(self.config.a_sat))
            a_reg = (self.A * inv_s[:, None]) * inv_s[None, :]
            reg_n = float(np.linalg.norm(a_reg, ord="fro"))
            return self.A * (reg_n / raw_n) if raw_n > _EPS else np.zeros_like(self.A)
        raise ValueError(f"Unknown chiral_norm_mode '{mode}'")

    def _site_readiness(self, K_mat: Optional[np.ndarray] = None) -> np.ndarray:
        K_use = self.K if K_mat is None else K_mat
        deg = np.sum(K_use, axis=1)
        return deg / (deg + float(self.config.d0_norm))

    def _site_resonance(self, x_unit: np.ndarray) -> np.ndarray:
        dots = np.maximum(self.Z @ x_unit, 0.0)
        return np.tanh(math.sqrt(float(self.D)) * dots)

    def burg_familiarity_and_surprise(self, q: Sequence[float] | np.ndarray) -> tuple[float, float]:
        """
        Exact `CausalBurgShermanMorrison.lean` subspace familiarity and predictive surprise:
          `quad = q^T P_hist q in (0, 1 / eps_hist]`,
          `phi_Burg(q) = 1 - eps_hist * quad in [0, 1)`,
          `surprise(q) = log(1 + quad) >= 0`.
        """
        qv = _unit_vec(_check_f64_array(q, "q", ndim=1, allow_zero=False))
        _require(qv.shape == (self.D,), f"q dim {qv.shape[0]} != sensor dim {self.D}")
        quad = max(float(qv @ (self.P_hist @ qv)), 0.0)
        phi = max(0.0, min(1.0, 1.0 - float(self.config.eps_hist) * quad))
        surp = math.log1p(quad)
        return float(phi), float(surp)

    def verify_sherman_morrison_telescoping(self) -> float:
        """Verify `|-log det(P_hist) - D * log(eps_hist) - total_info_gain|`."""
        sign, logdet_p = np.linalg.slogdet(0.5 * (self.P_hist + self.P_hist.T))
        _require(sign > 0.0 and math.isfinite(float(logdet_p)), "P_hist is not strictly SPD")
        exact_gain = -float(logdet_p) - float(self.D) * math.log(float(self.config.eps_hist))
        return abs(exact_gain - float(self.total_info_gain))

    def coherence_capital(self) -> dict[str, float]:
        """Compute live Coherence Capital `C_p = I_phi * PR^p`, living bond norms, and local frontier stats."""
        gram = self.Z @ self.Z.T
        tr_g = float(np.trace(gram))
        frob_sq = float(np.sum(gram * gram))
        pr = (tr_g * tr_g) / max(frob_sq, _EPS)
        k_sum = float(np.sum(self.K))
        if k_sum > _EPS:
            i_phi = float(np.sum(self.K * gram)) / k_sum
        else:
            off = ~np.eye(self.N, dtype=bool)
            i_phi = float(np.mean(gram[off]))
        i_pos = max(i_phi, 0.0)
        deg = np.sum(self.K, axis=1)
        m_loc = (self.K @ self.Z) / (deg[:, None] + float(self.config.d0_norm))
        r_loc = np.linalg.norm(m_loc, axis=1)
        tilt = np.linalg.norm(self.Z - m_loc, axis=1)
        dispersion = np.maximum(0.0, 1.0 - r_loc * r_loc)
        mismatch = np.maximum(0.0, 1.0 - np.sum(self.Z * m_loc, axis=1))
        return {
            "i_phi": float(i_phi),
            "participation_ratio": float(pr),
            "coherence_capital_p05": float(i_pos * math.sqrt(pr)),
            "coherence_capital_p10": float(i_pos * pr),
            "k_max": float(np.max(self.K)),
            "k_frob": float(np.linalg.norm(self.K, ord="fro")),
            "k_eff_frob": float(np.linalg.norm(self._effective_k(), ord="fro")),
            "a_frob": float(np.linalg.norm(self.A, ord="fro")),
            "mean_local_coherence": float(np.mean(r_loc)),
            "mean_boundary_tilt": float(np.mean(tilt)),
            "mean_dispersion": float(np.mean(dispersion)),
            "mean_phase_mismatch": float(np.mean(mismatch)),
            "total_info_gain": float(self.total_info_gain),
            "sim_time": float(self.sim_time),
        }

    def endogenous_tangent(self) -> np.ndarray:
        """Exact instantaneous endogenous tangent velocity field `F_end(Z, K, A, P_hist)` on `(S^{D-1})^N`."""
        cfg = self.config
        C = (self.Z.T @ self.Z) / float(self.N)
        C_inv = _spd_inv_cholesky(C + self.eps_anc * np.eye(self.D, dtype=np.float64))
        m = np.mean(self.Z, axis=0, keepdims=True)
        K_eff = self._effective_k()
        A_eff = self._effective_a()
        G = (
            (K_eff @ self.Z)
            + float(cfg.lambda_a) * (A_eff @ self.Z)
            + (float(cfg.alpha_burg) / float(self.D)) * (self.Z @ C_inv)
            - float(cfg.gamma_mean) * m
            + float(cfg.beta_hist) * float(cfg.eps_hist) * (self.Z @ self.P_hist)
        )
        return G - np.sum(G * self.Z, axis=1, keepdims=True) * self.Z

    def stream_step(
        self,
        x_input: Optional[Sequence[float] | np.ndarray] = None,
        *,
        dt: float = 0.1,
        update_p_hist: bool = True,
        update_couplings: bool = True,
    ) -> dict[str, Any]:
        """
        Advance the living manifold by one continuous warm-start step of duration `dt`.
        Sensory fast/slow traces `(f_site, s_site)` update independently of `living_a`.
        """
        cfg = self.config
        dt_v = _check_float(dt, "dt", lo=1e-6, hi=1.0)
        _check_bool(update_p_hist, "update_p_hist")
        _check_bool(update_couplings, "update_couplings")
        if cfg.living_k and update_couplings:
            stab = dt_v * (2.0 * float(cfg.eta_k) / float(cfg.r_coord))
            _require(stab < 1.0, f"CLR Euler stability violated: dt*2*eta_k/r_coord={stab:.4f} >= 1")

        F_end = self.endogenous_tangent()
        if x_input is not None:
            x_arr = _check_f64_array(x_input, "x_input", ndim=1, allow_zero=False)
            _require(x_arr.shape == (self.D,), f"x_input dim {x_arr.shape[0]} != {self.D}")
            x = _unit_vec(x_arr)
            dots_signed = self.Z @ x
            dots_pos = np.maximum(dots_signed, 0.0)
            gains = dots_pos * dots_pos
            F_ext = float(cfg.beta_in) * gains[:, None] * (x[None, :] - dots_signed[:, None] * self.Z)
            e_site = self._site_resonance(x)
        else:
            x = None
            F_ext = np.zeros_like(self.Z)
            e_site = np.zeros(self.N, dtype=np.float64)

        Z_next, n_caps, capped_mask = sphere_exp_map(
            self.Z, F_end + F_ext, dt_v, max_angle=cfg.max_step_angle
        )

        # Pre-step fast-slow sensory trace increments (updated independently of `living_a`!)
        a_rate = -math.expm1(-dt_v / float(cfg.tau_fast))
        b_rate = -math.expm1(-dt_v / float(cfg.tau_slow))
        u_trace = e_site - self.f_site
        v_trace = self.f_site - self.s_site

        # 1. Living Symmetric Extended `CliffordCLR` Coupling Plasticity (`dK/dt != 0`)
        if update_couplings and cfg.living_k:
            g_zz = np.tanh(0.8 * math.sqrt(float(self.D)) * np.maximum(self.Z @ self.Z.T, 0.0))
            c_geo = 0.25 * g_zz
            if cfg.use_meta_alignment:
                deg = np.sum(self.K, axis=1, keepdims=True)
                m_loc = (self.K @ self.Z) / (deg + float(cfg.d0_norm))
                meta_align = np.maximum(m_loc @ m_loc.T, 0.0)
                c_geo = c_geo + 0.35 * meta_align
            if x is not None:
                co_res = np.outer(e_site, e_site)
                recent_act = np.maximum(self.s_site, 0.0)
                bridge_res = 0.5 * (np.outer(e_site, recent_act) + np.outer(recent_act, e_site))
                c_mat = np.clip(c_geo + 0.85 * np.maximum(co_res, bridge_res), 0.0, 1.0)
            else:
                c_mat = np.clip(c_geo, 0.0, 1.0)
            np.fill_diagonal(c_mat, 0.0)
            r_u1 = bessel_ratio_u1_vec(self.K)
            nuc = float(cfg.k_nuc) * np.maximum(c_mat - cfg.c_crit, 0.0)
            dK = float(cfg.eta_k) * (c_mat * r_u1 - (2.0 / float(cfg.r_coord)) * self.K + nuc)
            K_next = np.clip(self.K + dt_v * dK, 0.0, float(cfg.k_cap))
            K_next = 0.5 * (K_next + K_next.T)
            np.fill_diagonal(K_next, 0.0)
        else:
            K_next = self.K

        # 2. Living Chiral Causal Lag Bonds (`dA/dt != 0`, skew-symmetric)
        if update_couplings and cfg.living_a:
            omega = np.outer(u_trace, v_trace) - np.outer(v_trace, u_trace)
            decay = math.exp(-float(cfg.gamma_a) * dt_v)
            r_site = self._site_readiness(K_next)
            gate_ij = np.sqrt(np.outer(r_site, r_site))
            A_next = decay * self.A + dt_v * float(cfg.eta_a) * (gate_ij * omega)
            A_next = 0.5 * (A_next - A_next.T)
            np.fill_diagonal(A_next, 0.0)
        else:
            A_next = self.A

        # Update sensory fast/slow traces whenever couplings step (independent of `living_a`!)
        if update_couplings:
            self.f_site = self.f_site + a_rate * u_trace
            self.s_site = self.s_site + b_rate * (e_site - self.s_site)

        # 3. Exact Continuous-Time Causal Burg / Sherman-Morrison Precision Update
        step_info_gain = 0.0
        if x is not None and update_p_hist:
            u_p = self.P_hist @ x
            q_p = max(float(np.dot(x, u_p)), 0.0)
            denom = 1.0 + dt_v * q_p
            p_upd = self.P_hist - (dt_v * np.outer(u_p, u_p)) / denom
            self.P_hist = 0.5 * (p_upd + p_upd.T)
            step_info_gain = math.log(denom)
            self.total_info_gain += step_info_gain

        self.Z = Z_next
        self.K = K_next
        self.A = A_next
        self.sim_time += dt_v
        self.ticks += 1
        self.total_step_caps += n_caps
        return {
            "endogenous_tangent": F_end,
            "step_caps": n_caps,
            "capped_mask": capped_mask,
            "step_info_gain": float(step_info_gain),
            "sim_time": float(self.sim_time),
        }

    def stream_sequence(
        self,
        vectors: Sequence[Sequence[float] | np.ndarray],
        *,
        steps_per_item: int = 6,
        dt: float = 0.1,
    ) -> dict[str, Any]:
        """Continuously stream an ordered sequence of unit cues without resetting manifold state."""
        n_sub = _check_int(steps_per_item, "steps_per_item", lo=1, hi=500)
        dt_v = _check_float(dt, "dt", lo=1e-6, hi=1.0)
        total_caps = 0
        total_gain = 0.0
        for vec in vectors:
            for _ in range(n_sub):
                info = self.stream_step(vec, dt=dt_v, update_p_hist=True, update_couplings=True)
                total_caps += int(info["step_caps"])
                total_gain += float(info["step_info_gain"])
        return {
            "items_streamed": len(vectors),
            "steps_per_item": n_sub,
            "total_steps": len(vectors) * n_sub,
            "total_step_caps": total_caps,
            "sequence_info_gain": total_gain,
            "sim_time": float(self.sim_time),
        }

    def static_endpoint_readout(self, q: Sequence[float] | np.ndarray) -> np.ndarray:
        """Single-shot static anchor pull on frozen `Z(T_probe)` alone."""
        qv = _unit_vec(_check_f64_array(q, "q", ndim=1, allow_zero=False))
        _require(qv.shape == (self.D,), f"q dim {qv.shape[0]} != {self.D}")
        dots = np.maximum(self.Z @ qv, 0.0)
        return _unit_vec(dots @ self.Z)

    def static_full_endpoint_state(self) -> tuple[np.ndarray, np.ndarray]:
        """Lossless static endpoint observables: full anchor array `Z` and `O(D)`-invariant Gram `Z Z^T`."""
        z_copy = self.Z.copy()
        return z_copy, z_copy @ z_copy.T

    def _build_readout_from_trajectory(
        self,
        *,
        onset_dec: TwoViewOnsetReadout,
        q_hat: np.ndarray,
        phi_burg: float,
        surp_burg: float,
        w: np.ndarray,
        sib_traj: list[np.ndarray],
        xi_lat_traj: list[np.ndarray],
        dt_v: float,
        steps_v: int,
        total_caps: int,
        readout_mode: str,
    ) -> PerturbationTransientReadout:
        cfg = self.config
        q_valid_vec = float(np.linalg.norm(q_hat)) > _EPS
        T_int = np.zeros((self.D, self.D), dtype=np.float64)
        xi_int = np.zeros((self.N, self.D), dtype=np.float64)
        v_int = np.zeros(self.D, dtype=np.float64)
        noise_pow = 0.0
        mass = 0.0
        cue_noise_pow = 0.0
        cue_mass = 0.0
        cue_exp_mass = 0.0
        phi_sq = phi_burg * phi_burg

        for sib_z, xi_lat in zip(sib_traj, xi_lat_traj):
            m_mat = (sib_z * w[:, None]).T @ xi_lat
            T_k = m_mat - m_mat.T
            frob_sq_k = float(np.sum(T_k * T_k))
            T_int = T_int + dt_v * T_k
            xi_int = xi_int + dt_v * xi_lat
            noise_pow += dt_v * frob_sq_k
            mass += dt_v * math.sqrt(max(frob_sq_k, 0.0))

            if q_valid_vec:
                v_k = T_k @ q_hat
                v_sq = float(np.dot(v_k, v_k))
                v_int = v_int + dt_v * v_k
                cue_noise_pow += dt_v * v_sq
                cue_mass += dt_v * math.sqrt(max(v_sq, 0.0))
                # DO-11 dimensionless cue exposure mass over probe duration
                dots_q = np.maximum(sib_z @ q_hat, 0.0)
                cue_exp_mass += dt_v * phi_sq * float(np.mean(dots_q * dots_q)) * float(self.D)

        T_int = 0.5 * (T_int - T_int.T)
        cur_pow = float(np.sum(T_int * T_int))
        ratio = cur_pow / max(noise_pow, 1e-30) if noise_pow > 1e-30 else 0.0
        cue_cur_pow = float(np.dot(v_int, v_int))
        cue_ratio = cue_cur_pow / max(cue_noise_pow, 1e-30) if cue_noise_pow > 1e-30 else 0.0
        v_hist = T_int @ q_hat if q_valid_vec else np.zeros(self.D, dtype=np.float64)

        matrix_gate_open = bool(
            onset_dec.valid
            and (mass >= float(cfg.gate_mass_min))
            and (cur_pow > float(cfg.gate_power_ratio_min) * max(0.0, noise_pow))
        )
        cue_power_gate_open = bool(
            onset_dec.valid
            and (cue_mass >= 0.05)
            and (cue_cur_pow > float(cfg.gate_power_ratio_min) * max(0.0, cue_noise_pow))
        )
        cue_response_gate_open = bool(
            onset_dec.valid
            and (cue_exp_mass >= float(cfg.cue_exposure_min))
            and (cue_mass >= 0.05)
            and (cue_cur_pow > float(cfg.gate_power_ratio_min) * max(0.0, cue_noise_pow))
        )

        return PerturbationTransientReadout(
            onset_raw_token=onset_dec,
            bivector_integral=T_int,
            probe_tangent_vector=v_hist,
            site_transient_integral=xi_int,
            site_weights=w.copy(),
            current_power=float(cur_pow),
            noise_power=float(noise_pow),
            power_noise_ratio=float(ratio),
            transient_mass=float(mass),
            matrix_gate_open=matrix_gate_open,
            cue_current_power=float(cue_cur_pow),
            cue_noise_power=float(cue_noise_pow),
            cue_power_noise_ratio=float(cue_ratio),
            cue_transient_mass=float(cue_mass),
            cue_exposure_mass=float(cue_exp_mass),
            cue_power_gate_open=cue_power_gate_open,
            cue_response_gate_open=cue_response_gate_open,
            burg_familiarity=float(phi_burg),
            burg_surprise=float(surp_burg),
            probe_dt=float(dt_v),
            probe_steps=int(steps_v),
            probe_duration=float(dt_v * steps_v),
            parent_sim_time=float(self.sim_time),
            step_cap_activations=int(total_caps),
            readout_mode=readout_mode,
        )

    def _run_matched_sibling_trajectory(
        self,
        qv: np.ndarray,
        *,
        dt_v: float,
        steps_v: int,
        use_burg_gate: bool,
        require_third_site_cv: bool,
        measurement_noise_std: float,
        noise_rng: Optional[np.random.Generator],
    ) -> dict[str, Any]:
        cfg = self.config
        sib = self.clone()
        drv = self.clone()
        Z_pre = self.Z.copy()

        info_sib_1 = sib.stream_step(None, dt=dt_v, update_p_hist=False, update_couplings=True)
        info_drv_1 = drv.stream_step(qv, dt=dt_v, update_p_hist=False, update_couplings=True)
        total_caps = int(info_sib_1["step_caps"]) + int(info_drv_1["step_caps"])

        rng_use = (np.random.default_rng(0) if noise_rng is None else noise_rng) if measurement_noise_std > 0.0 else None

        def _observe(z_true: np.ndarray) -> np.ndarray:
            if measurement_noise_std <= 0.0:
                return z_true
            return _check_nonzero_rows_unit(
                z_true + measurement_noise_std * rng_use.standard_normal(z_true.shape), "z_obs"
            )

        Z_sib_1_obs = _observe(sib.Z)
        Z_drv_1_obs = _observe(drv.Z)

        inv_1 = invert_sphere_exp_map_motion(
            Z_pre,
            Z_drv_1_obs,
            info_sib_1["endogenous_tangent"],
            dt=dt_v,
            max_step_angle=cfg.max_step_angle,
            capped_mask=info_drv_1["capped_mask"],
        )
        onset_dec = decode_covariant_two_view_motion(
            Z_pre,
            inv_1["residuals"],
            eligible_mask=inv_1["eligible_mask"],
            saturated_mask=inv_1["saturated_mask"],
            near_zero_mask=inv_1["near_zero_mask"],
            below_dose_floor_mask=inv_1["below_dose_floor_mask"],
            require_third_site_cv=require_third_site_cv,
        )
        q_hat = onset_dec.u_recovered if onset_dec.valid else onset_dec.mean_fallback
        phi_burg, surp_burg = (
            self.burg_familiarity_and_surprise(q_hat) if float(np.linalg.norm(q_hat)) > _EPS else (0.0, 0.0)
        )
        gate_scale = (phi_burg * phi_burg) if (use_burg_gate and onset_dec.valid) else (1.0 if not use_burg_gate else 0.0)

        xi_1, _ = sphere_log_map(Z_sib_1_obs, Z_drv_1_obs, return_antipodal_mask=True)
        v_onset = np.linalg.norm(xi_1, axis=1) / dt_v

        # Local phase-mismatch frontier weighting (non-redundant: 1 - <z_i, M_i> + 0.1)
        K_eff_0 = self._effective_k()
        A_eff_0 = self._effective_a()
        deg = np.sum(self.K, axis=1)
        m_loc = (self.K @ self.Z) / (deg[:, None] + float(cfg.d0_norm))
        phase_mismatch = np.maximum(0.0, 1.0 - np.sum(self.Z * m_loc, axis=1))
        link_prop = (K_eff_0 + float(cfg.lambda_a) * np.abs(A_eff_0)) @ v_onset
        raw_w = link_prop * (phase_mismatch + 0.1)
        w_frontier = (gate_scale * raw_w) / (float(np.sum(raw_w)) + float(cfg.frontier_weight_sat))
        w_flat_matched = np.full(self.N, float(np.sum(w_frontier)) / float(self.N), dtype=np.float64)
        w_flat_unmatched = np.full(self.N, gate_scale / float(self.N), dtype=np.float64)

        sib_traj: list[np.ndarray] = []
        xi_lat_traj: list[np.ndarray] = []

        def _record_step(sib_z: np.ndarray, drv_z: np.ndarray) -> None:
            xi, anti = sphere_log_map(sib_z, drv_z, return_antipodal_mask=True)
            if float(np.linalg.norm(q_hat)) > _EPS:
                e_raw = q_hat[None, :] - (sib_z @ q_hat)[:, None] * sib_z
                en = np.linalg.norm(e_raw, axis=1, keepdims=True)
                e_hat = np.where(en > _EPS, e_raw / np.maximum(en, _EPS), 0.0)
                xi_lat = xi - np.sum(xi * e_hat, axis=1, keepdims=True) * e_hat
            else:
                xi_lat = np.zeros_like(xi)
            xi_lat[anti] = 0.0
            sib_traj.append(sib_z)
            xi_lat_traj.append(xi_lat)

        _record_step(Z_sib_1_obs, Z_drv_1_obs)
        for _ in range(1, steps_v):
            isib = sib.stream_step(None, dt=dt_v, update_p_hist=False, update_couplings=True)
            idrv = drv.stream_step(qv, dt=dt_v, update_p_hist=False, update_couplings=True)
            total_caps += int(isib["step_caps"]) + int(idrv["step_caps"])
            _record_step(_observe(sib.Z), _observe(drv.Z))

        return {
            "onset_dec": onset_dec,
            "q_hat": q_hat,
            "phi_burg": phi_burg,
            "surp_burg": surp_burg,
            "w_frontier": w_frontier,
            "w_flat_matched": w_flat_matched,
            "w_flat_unmatched": w_flat_unmatched,
            "sib_traj": sib_traj,
            "xi_lat_traj": xi_lat_traj,
            "total_caps": total_caps,
        }

    def probe_perturbation(
        self,
        q: Sequence[float] | np.ndarray,
        *,
        dt: float = 0.1,
        n_steps: int = 80,
        readout_mode: str = "module92",
        use_burg_gate: bool = True,
        require_third_site_cv: bool = True,
        measurement_noise_std: float = 0.0,
        noise_rng: Optional[np.random.Generator] = None,
    ) -> PerturbationTransientReadout:
        """
        Read-only matched no-input sibling differential sensor (`0`-bit parent mutation!).
        `readout_mode` in `{"module92", "flat_gain_matched", "flat"}`.
        """
        qv = _unit_vec(_check_f64_array(q, "q", ndim=1, allow_zero=False))
        _require(qv.shape == (self.D,), f"q dim {qv.shape[0]} != {self.D}")
        dt_v = _check_float(dt, "dt", lo=1e-6, hi=1.0)
        steps_v = _check_int(n_steps, "n_steps", lo=2, hi=4000)
        _require(readout_mode in ("module92", "flat_gain_matched", "flat"), f"Unknown readout_mode '{readout_mode}'")
        _check_bool(use_burg_gate, "use_burg_gate")
        _check_bool(require_third_site_cv, "require_third_site_cv")
        noise_sd = _check_float(measurement_noise_std, "measurement_noise_std", lo=0.0, hi=1.0)

        traj = self._run_matched_sibling_trajectory(
            qv,
            dt_v=dt_v,
            steps_v=steps_v,
            use_burg_gate=use_burg_gate,
            require_third_site_cv=require_third_site_cv,
            measurement_noise_std=noise_sd,
            noise_rng=noise_rng,
        )
        if readout_mode == "module92":
            w = traj["w_frontier"]
        elif readout_mode == "flat_gain_matched":
            w = traj["w_flat_matched"]
        else:
            w = traj["w_flat_unmatched"]

        return self._build_readout_from_trajectory(
            onset_dec=traj["onset_dec"],
            q_hat=traj["q_hat"],
            phi_burg=traj["phi_burg"],
            surp_burg=traj["surp_burg"],
            w=w,
            sib_traj=traj["sib_traj"],
            xi_lat_traj=traj["xi_lat_traj"],
            dt_v=dt_v,
            steps_v=steps_v,
            total_caps=traj["total_caps"],
            readout_mode=readout_mode,
        )

    def verify_onset_lean_reference_bound(
        self,
        q: Sequence[float] | np.ndarray,
        *,
        dt: float = 0.1,
        measurement_noise_std: float = 0.0,
        noise_rng: Optional[np.random.Generator] = None,
    ) -> dict[str, Any]:
        """
        Read-only known-input audit (`0`-bit parent mutation): runs step 1 of the matched sibling
        differential and verifies `Motion.lean:151-175` directly against the exact oracle reference
        coefficient `a_ref = <z_i, q> / ||tangent(z_i, q)||`.
        """
        qv = _unit_vec(_check_f64_array(q, "q", ndim=1, allow_zero=False))
        _require(qv.shape == (self.D,), f"q dim {qv.shape[0]} != {self.D}")
        dt_v = _check_float(dt, "dt", lo=1e-6, hi=1.0)
        noise_sd = _check_float(measurement_noise_std, "measurement_noise_std", lo=0.0, hi=1.0)
        sib = self.clone()
        drv = self.clone()
        Z_pre = self.Z.copy()
        info_sib = sib.stream_step(None, dt=dt_v, update_p_hist=False, update_couplings=True)
        info_drv = drv.stream_step(qv, dt=dt_v, update_p_hist=False, update_couplings=True)
        z_obs = drv.Z
        if noise_sd > 0.0:
            rng_u = np.random.default_rng(0) if noise_rng is None else noise_rng
            z_obs = _check_nonzero_rows_unit(z_obs + noise_sd * rng_u.standard_normal(z_obs.shape), "z_obs")
        inv_1 = invert_sphere_exp_map_motion(
            Z_pre,
            z_obs,
            info_sib["endogenous_tangent"],
            dt=dt_v,
            max_step_angle=self.config.max_step_angle,
            capped_mask=info_drv["capped_mask"],
        )
        return compute_motion_lean_reference_bound(
            Z_pre,
            inv_1["residuals"],
            qv,
            eligible_mask=inv_1["eligible_mask"] & (~inv_1["below_dose_floor_mask"]),
        )

    def probe_perturbation_paired_readouts(
        self,
        q: Sequence[float] | np.ndarray,
        *,
        dt: float = 0.1,
        n_steps: int = 80,
        use_burg_gate: bool = True,
        require_third_site_cv: bool = True,
        measurement_noise_std: float = 0.0,
        noise_rng: Optional[np.random.Generator] = None,
    ) -> PairedReadoutResult:
        """
        Compute BOTH frontier-weighted (`module92`) and gain-matched uniform (`flat_gain_matched`)
        readouts on the EXACT SAME matched-sibling trajectory, matching total L1 weight sum
        within floating-point tolerance (`<= 1e-13`) with zero upstream-dynamics confounding.
        """
        qv = _unit_vec(_check_f64_array(q, "q", ndim=1, allow_zero=False))
        _require(qv.shape == (self.D,), f"q dim {qv.shape[0]} != {self.D}")
        dt_v = _check_float(dt, "dt", lo=1e-6, hi=1.0)
        steps_v = _check_int(n_steps, "n_steps", lo=2, hi=4000)
        _check_bool(use_burg_gate, "use_burg_gate")
        _check_bool(require_third_site_cv, "require_third_site_cv")
        noise_sd = _check_float(measurement_noise_std, "measurement_noise_std", lo=0.0, hi=1.0)

        traj = self._run_matched_sibling_trajectory(
            qv,
            dt_v=dt_v,
            steps_v=steps_v,
            use_burg_gate=use_burg_gate,
            require_third_site_cv=require_third_site_cv,
            measurement_noise_std=noise_sd,
            noise_rng=noise_rng,
        )
        r_front = self._build_readout_from_trajectory(
            onset_dec=traj["onset_dec"],
            q_hat=traj["q_hat"],
            phi_burg=traj["phi_burg"],
            surp_burg=traj["surp_burg"],
            w=traj["w_frontier"],
            sib_traj=traj["sib_traj"],
            xi_lat_traj=traj["xi_lat_traj"],
            dt_v=dt_v,
            steps_v=steps_v,
            total_caps=traj["total_caps"],
            readout_mode="module92",
        )
        r_flat = self._build_readout_from_trajectory(
            onset_dec=traj["onset_dec"],
            q_hat=traj["q_hat"],
            phi_burg=traj["phi_burg"],
            surp_burg=traj["surp_burg"],
            w=traj["w_flat_matched"],
            sib_traj=traj["sib_traj"],
            xi_lat_traj=traj["xi_lat_traj"],
            dt_v=dt_v,
            steps_v=steps_v,
            total_caps=traj["total_caps"],
            readout_mode="flat_gain_matched",
        )
        return PairedReadoutResult(
            frontier=r_front,
            flat_gain_matched=r_flat,
            weight_sum_l1=float(np.sum(traj["w_frontier"])),
        )
