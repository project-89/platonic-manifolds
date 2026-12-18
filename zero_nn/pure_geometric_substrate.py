"""
Phase 9 Pure Continuous Geometric ZeroNN Substrate (`zero_nn.pure_geometric_substrate`).

Core Philosophy:
  "No AI, No Neural Networks — All Physics, Math & Geometry — Always a Living Lattice (dK/dt != 0, dA/dt != 0)."
  "ZERO pair-count tables, ZERO `W_dir`, ZERO `bi_cnt`/`tri_cnt`/`uni_cnt`, ZERO discrete n-gram caches,
   ZERO ad-hoc probability/logit blending, ZERO frozen corpus priors!"

Architecture (1-to-1 Reference Mapping onto the 8 Minimal `no_std` Rust FP Kernel Primitives for `U7`):
  1. Continuous 2-Hop Shared-Context Echoes (`L, R in R^{V x D}`, ZERO Pair Counts!):
       - On each external transition `u -> v`, leaky continuous field echoes update in `O(D)`:
           `L_v <- (1 - lambda_c) L_v + lambda_c z_u`
           `R_u <- (1 - lambda_c) R_u + lambda_c z_v`
       - Two-hop shared-context resonance is the pure inner product:
           `S^(2)_{uv} = 0.5 * (<L_hat_u, L_hat_v> + <R_hat_u, R_hat_v>)`
         grouping words that share geometrically similar contexts on `S^{D-1}` without ANY discrete
         pair-count table and without ANY 1-hop adjacency collapse!
  2. Conserved Living `CliffordCLR` Bonds `(K_fast, K_slow)` + Chiral `(A_fast, A_slow)` + Polar `O(D)` Transport:
       - Symmetric semantic couplings `(K_fast, K_slow)` evolve under alignment-coupled `CliffordCLR`
         with **exact zero-sum conservation** (`sum_{i<j} Delta K_{ij} == 0`, `[Riemann Fork]` `R-V2`).
       - Antisymmetric causal lag bonds `(A_fast, A_slow)` (`A^T = -A`) and outer-product orthogonal
         transport accumulators `(M_fast, M_slow)` projected via `U = Polar(M + eps I) in O(D)` carry
         1-hop directed sequence order & reversal plasticity completely decoupled from 2-hop clustering.
       - Surprise-gated two-way `Fast <-> Slow` reciprocal coupling sustains directional memory across
         long quiet silence (`gate_s2f = 1.0`) while smoothly attenuating `Slow -> Fast` lock-in when
         coordinate-free directional contradiction + inverse-Burg surprise spike on a causal reversal!
  3. One Unified Hamiltonian Resonant Readout & Blank-Slate Growth (`V = 0`):
       - Boots strictly empty (`V = 0`, `Q_frame = I_D`, zero preloaded anchors).
       - Single continuous geometric target field `F_t in R^D` combines unit-normalized live channels
         `(U_eff z_u, f_A, f_K, f_R, psi_t)` — no channel can shout 1000x louder than another!
       - Single Boltzmann energy functional `E(w | S_t) = -<z_w, F_t>`, `p(w) ~ exp(-beta E(w | S_t))`.
  4. Strict Invariants (Mapped 1-to-1 to Lean 4 `coherence-core` `U7` Specification):
       - Exact `O(D)` + improper-reflection (`det(Q) = -1`) covariance before, between, and after births.
       - Exact zero-sum bond conservation (`|sum Delta K| <= 1e-12`).
       - Exact `0`-bit `ReafferentCut` self-echo clamp (`is_self_emitted=True`).
       - Exact `0`-bit disposable-clone active perturbation sensing (`R-X3b`, `R-X4`, `R-P9`).
       - Automated AST + runtime-state purity gate (`audit_pure_geometric_substrate_purity`).

Runtime Purity:
  - Python stdlib + NumPy ONLY (ZERO `scipy`, ZERO ML/DL, ZERO `pickle`, ZERO bare `assert`).
  - Identical deterministic behavior under `python3` and `python3 -O` (`workers=1`).
"""

from __future__ import annotations

import ast
from dataclasses import dataclass
import hashlib
import json
import math
from pathlib import Path
from typing import Any, Mapping, Optional, Sequence

import numpy as np

from zero_nn.living_perturbation_sensor import bessel_ratio_u1_vec

__all__ = [
    "RUST_U7_FP_KERNEL_SPEC",
    "PureGeometricConfig",
    "PureGeometricReadout",
    "fp_dot_norm",
    "fp_spmv_sym_skew",
    "fp_sphere_exp_retract",
    "fp_clr_zerosum_step",
    "fp_sherman_morrison_burg",
    "fp_polar_orth_project",
    "fp_clone_betti_onsager_probe",
    "fp_gibbs_field_readout",
    "PureGeometricZeroNNSubstrate",
    "audit_pure_geometric_substrate_purity",
]

_EPS: float = 1e-12

# Exact 1-to-1 Specification Mapping onto the 8 Minimal `no_std` Rust FP Primitives for `U7` (`coherence-core`)
RUST_U7_FP_KERNEL_SPEC: dict[str, Any] = {
    "schema": "cartan.phase9.u7_rust_fp_kernel_spec.v1",
    "count_tables_permitted": False,
    "lean_authority_owns": [
        "transition_commit_authority_and_deterministic_ledger",
        "single_use_tickets_and_budget_exhaustion_rollback",
        "reafferent_cut_self_echo_zero_bit_hold",
        "disposable_clone_readonly_probe_discard_isolation",
        "cross_process_reflected_save_wake_continuity",
    ],
    "minimal_rust_fp_primitives": [
        {
            "id": 1,
            "python_ref": "fp_dot_norm",
            "rust_fn": "fp_dot_norm(x: &[f64], y: &[f64]) -> (f64, f64)",
            "lean_invariants": ["O(D) & det(Q)=-1 scalar invariance", "unit norm ||z||_2 = 1", "finite deterministic sum"],
        },
        {
            "id": 2,
            "python_ref": "fp_spmv_sym_skew",
            "rust_fn": "fp_spmv_sym_skew(k_sym: &CsrMat, a_skew: &CsrMat, z: &[f64], lam_a: f64, out: &mut [f64])",
            "lean_invariants": ["O(D) & det(Q)=-1 vector covariance", "fixed canonical index reduction order"],
        },
        {
            "id": 3,
            "python_ref": "fp_sphere_exp_retract",
            "rust_fn": "fp_sphere_exp_retract(z: &mut [f64], v_tan: &[f64], max_angle: f64)",
            "lean_invariants": ["geodesic preservation ||exp_z(v)||_2 = 1", "O(D) & det(Q)=-1 covariance"],
        },
        {
            "id": 4,
            "python_ref": "fp_clr_zerosum_step",
            "rust_fn": "fp_clr_zerosum_step(k: &mut [f64], align: &[f64], eta: f64, r_coord: f64, k_cap: f64, is_self: bool)",
            "lean_invariants": ["exact zero-sum conservation sum(Delta K) = 0 (R-V2)", "0 <= K_e <= k_cap", "ReafferentCut 0-bit clamp"],
        },
        {
            "id": 5,
            "python_ref": "fp_sherman_morrison_burg",
            "rust_fn": "fp_sherman_morrison_burg(p_burg: &mut [f64], z: &[f64], decay: f64, weight: f64) -> f64",
            "lean_invariants": ["SPD preservation P = P^T > 0", "O(D) & det(Q)=-1 covariance P -> Q P Q^T", "O(D^2) work"],
        },
        {
            "id": 6,
            "python_ref": "fp_polar_orth_project",
            "rust_fn": "fp_polar_orth_project(m_mat: &[f64], reg: f64, u_out: &mut [f64])",
            "lean_invariants": ["U^T U = I_D", "unique Polar(Q M Q^T) = Q Polar(M) Q^T for det(Q) = +/-1"],
        },
        {
            "id": 7,
            "python_ref": "fp_clone_betti_onsager_probe",
            "rust_fn": "fp_clone_betti_onsager_probe(state: &SubstrateView, qa: &[f64], qb: &[f64], qv: &[f64], dt: f64, steps: usize) -> f64",
            "lean_invariants": ["0-bit parent immutability", "exact qa <-> qb antisymmetry", "det(Q)=-1 invariance", "R-X3b/R-X4/R-P9 ready"],
        },
        {
            "id": 8,
            "python_ref": "fp_gibbs_field_readout",
            "rust_fn": "fp_gibbs_field_readout(z_vocab: &[f64], field_vec: &[f64], beta: f64, probs_out: &mut [f64])",
            "lean_invariants": ["single Hamiltonian E(w) = -<z_w, F_t>", "simplex sum(p) = 1, p_w > 0", "O(D) & det(Q)=-1 invariance"],
        },
    ],
}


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
    if (not math.isfinite(fv)) or fv < lo or fv > hi:
        raise ValueError(f"{name}={fv} out of finite bounds [{lo}, {hi}]")
    return fv


def _check_orth(Q: Any, dim: int, name: str = "Q") -> np.ndarray:
    qm = np.asarray(Q, dtype=np.float64)
    _require(qm.ndim == 2 and qm.shape == (dim, dim), f"{name} shape {qm.shape} != ({dim}, {dim})")
    _require(bool(np.all(np.isfinite(qm))), f"{name} contains non-finite values")
    err = float(np.linalg.norm(qm.T @ qm - np.eye(dim), ord="fro"))
    _require(err <= 1e-8, f"{name} must be orthogonal, got ||Q^T Q - I||_F = {err:.3e}")
    return np.ascontiguousarray(qm, dtype=np.float64)


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _canonical_json_sha256(obj: Any) -> str:
    return _sha256_bytes(json.dumps(obj, sort_keys=True, separators=(",", ":")).encode("utf-8"))


# ---------------------------------------------------------------------------
# The 8 Minimal `no_std`-Compatible Floating-Point Kernel Primitives (`U7`)
# ---------------------------------------------------------------------------


def fp_dot_norm(x: np.ndarray, y: Optional[np.ndarray] = None) -> tuple[float, float, np.ndarray]:
    """Primitive 1 (`fp_dot_norm`): exact inner product, L2 norm, and unit vector on `S^{D-1}`."""
    xv = np.asarray(x, dtype=np.float64)
    nrm = float(np.linalg.norm(xv))
    if y is None:
        unit = xv / nrm if nrm > _EPS else np.zeros_like(xv)
        return nrm * nrm, nrm, np.ascontiguousarray(unit, dtype=np.float64)
    yv = np.asarray(y, dtype=np.float64)
    dot = float(np.dot(xv, yv))
    unit = xv / nrm if nrm > _EPS else np.zeros_like(xv)
    return dot, nrm, np.ascontiguousarray(unit, dtype=np.float64)


def fp_spmv_sym_skew(
    k_sym: np.ndarray,
    a_skew: np.ndarray,
    z_mat: np.ndarray,
    *,
    lam_a: float = 1.0,
) -> np.ndarray:
    """Primitive 2 (`fp_spmv_sym_skew`): coupled symmetric + skew-symmetric oscillator field `(K + lam_a A) Z`."""
    return np.ascontiguousarray((k_sym @ z_mat) + float(lam_a) * (a_skew @ z_mat), dtype=np.float64)


def fp_sphere_exp_retract(z_mat: np.ndarray, v_raw: np.ndarray, *, max_angle: float = 0.25) -> np.ndarray:
    """
    Primitive 3 (`fp_sphere_exp_retract`): tangent projection + exact geodesic retraction on `S^{D-1}`:
      `v_tan = v_raw - <z, v_raw> z`, `theta = min(||v_tan||, max_angle)`,
      `exp_z(v_tan) = cos(theta) z + sin(theta) (v_tan / ||v_tan||)`.
    Exact `O(D)` + `det(Q) = -1` covariance and unit-sphere preservation (`||z_new|| == 1`).
    """
    z = np.asarray(z_mat, dtype=np.float64)
    v = np.asarray(v_raw, dtype=np.float64)
    dots = np.sum(z * v, axis=1, keepdims=True)
    v_tan = v - dots * z
    norms = np.linalg.norm(v_tan, axis=1, keepdims=True)
    theta = np.minimum(norms, float(max_angle))
    safe = np.maximum(norms, _EPS)
    z_new = np.cos(theta) * z + np.sin(theta) * (v_tan / safe)
    z_new = np.where(norms > _EPS, z_new, z)
    z_new /= np.maximum(np.linalg.norm(z_new, axis=1, keepdims=True), _EPS)
    return np.ascontiguousarray(z_new, dtype=np.float64)


def fp_clr_zerosum_step(
    k_sym: np.ndarray,
    align_sym: np.ndarray,
    *,
    eta: float,
    r_coord: float,
    k_cap: float,
    dt: float = 0.1,
    is_self_emitted: bool = False,
) -> tuple[np.ndarray, float]:
    """
    Primitive 4 (`fp_clr_zerosum_step`): alignment-coupled `CliffordCLR` update on symmetric `K`
    with **exact zero-sum conservation** (`sum_{i<j} (K_new - K_old) == 0.0`, `[Riemann Fork]` `R-V2`)
    via bounded water-filling projection onto `[0, k_cap]`, plus hard `0`-bit `ReafferentCut`!
    Returns `(K_new, abs_sum_delta)`.
    """
    k_old = np.asarray(k_sym, dtype=np.float64)
    n = int(k_old.shape[0])
    if bool(is_self_emitted) or n < 2 or float(eta) <= 0.0:
        return np.ascontiguousarray(k_old.copy(), dtype=np.float64), 0.0

    iu, ju = np.triu_indices(n, k=1)
    k_vec = k_old[iu, ju].copy()
    c_vec = np.asarray(align_sym, dtype=np.float64)[iu, ju]
    target_sum = float(np.sum(k_vec))

    # Living alignment-coupled CliffordCLR rate: K_dot_e = eta * [c_e * R_G(K_e) - 2 K_e / r_coord]
    r_g = bessel_ratio_u1_vec(k_vec)
    dk_raw = float(eta) * float(dt) * (c_vec * r_g - (2.0 / float(r_coord)) * k_vec)

    # Exact zero-sum projection onto the bounded simplex {x in [0, k_cap]^E : sum(x) == target_sum}
    y = k_vec + dk_raw - float(np.mean(dk_raw))
    cap = float(k_cap)
    # Exact water-filling bisection for lambda so sum(clip(y - lam, 0, cap)) == target_sum
    if float(np.sum(np.clip(y, 0.0, cap))) != target_sum:
        lo = float(np.min(y)) - cap - 1.0
        hi = float(np.max(y)) + 1.0
        for _ in range(64):
            mid = 0.5 * (lo + hi)
            s_mid = float(np.sum(np.clip(y - mid, 0.0, cap)))
            if s_mid > target_sum:
                lo = mid
            else:
                hi = mid
        k_new_vec = np.clip(y - 0.5 * (lo + hi), 0.0, cap)
    else:
        k_new_vec = np.clip(y, 0.0, cap)

    k_new = np.zeros((n, n), dtype=np.float64)
    k_new[iu, ju] = k_new_vec
    k_new[ju, iu] = k_new_vec
    abs_sum_delta = abs(float(np.sum(k_new_vec)) - target_sum)
    return np.ascontiguousarray(k_new, dtype=np.float64), abs_sum_delta


def fp_sherman_morrison_burg(
    p_burg: np.ndarray,
    z_vec: np.ndarray,
    *,
    decay: float = 0.99,
    weight: float = 0.25,
    alpha_floor: float = 0.10,
) -> tuple[np.ndarray, float]:
    """
    Primitive 5 (`fp_sherman_morrison_burg`): `O(D^2)` coordinate-free Burg precision update
    `P <- (decay * P^{-1} + weight * z z^T)^{-1}` via exact Sherman-Morrison, returning
    `(P_new, inverse_burg_surprise)` where `surprise = z^T P_old z > 0`.
    Exact `O(D)` + `det(Q) = -1` covariance (`P -> Q P Q^T`, `surprise` invariant!).
    """
    p_old = np.asarray(p_burg, dtype=np.float64)
    z = np.asarray(z_vec, dtype=np.float64).reshape(-1)
    pz = p_old @ z
    surprise = max(0.0, float(np.dot(z, pz)))

    # Scaled precision before rank-1 update: P_dec = (1 / decay) * P_old, capped to keep SPD conditioning
    inv_dec = 1.0 / max(float(decay), 0.5)
    p_dec = p_old * inv_dec
    p_z = p_dec @ z
    denom = 1.0 + float(weight) * float(np.dot(z, p_z))
    p_upd = p_dec - (float(weight) / max(denom, _EPS)) * np.outer(p_z, p_z)
    p_upd = 0.5 * (p_upd + p_upd.T)
    # Gentle isotropic ridge pull keeps eigenvalues cleanly bounded without breaking O(D) covariance!
    d = p_old.shape[0]
    p_cap = 1.0 / max(float(alpha_floor), 1e-4)
    tr_mean = float(np.trace(p_upd)) / float(d)
    if tr_mean > p_cap:
        p_upd = p_upd * (p_cap / tr_mean)
    return np.ascontiguousarray(p_upd, dtype=np.float64), surprise


def fp_polar_orth_project(m_mat: np.ndarray, *, reg: float = 1e-3) -> np.ndarray:
    """
    Primitive 6 (`fp_polar_orth_project`): unique sign-invariant, `O(D)` + improper-reflection
    (`det(Q) = -1`) covariant polar factor `Polar(M + reg I) = U V^T in O(D)`.
    Satisfies `Polar(Q M Q^T) == Q Polar(M) Q^T` to float64 precision!
    """
    m = np.asarray(m_mat, dtype=np.float64)
    d = int(m.shape[0])
    m_reg = m + float(reg) * np.eye(d, dtype=np.float64)
    u, _, vt = np.linalg.svd(m_reg, full_matrices=True)
    return np.ascontiguousarray(u @ vt, dtype=np.float64)


def fp_clone_betti_onsager_probe(
    z_mat: np.ndarray,
    k_sym: np.ndarray,
    a_skew: np.ndarray,
    cue_a: np.ndarray,
    cue_b: np.ndarray,
    pivot_cue: np.ndarray,
    *,
    dt: float = 0.1,
    n_free_steps: int = 3,
    eps_kick: float = 0.08,
) -> float:
    """
    Primitive 7 (`fp_clone_betti_onsager_probe`): disposable read-only clone `±eps` shared-tangent
    Betti-Onsager chiral handedness probe (`0`-bit parent immutability, exact `cue_a <-> cue_b`
    antisymmetry, exact `O(D)` + `det(Q) = -1` invariance!).
    """
    z0 = np.asarray(z_mat, dtype=np.float64)
    k0 = np.asarray(k_sym, dtype=np.float64)
    a0 = np.asarray(a_skew, dtype=np.float64)
    if z0.shape[0] < 2:
        return 0.0

    # Orthonormalize (qa, qb, qv) deterministically with exact cue_a <-> cue_b symmetry
    _, _, qa = fp_dot_norm(cue_a)
    _, _, qb = fp_dot_norm(cue_b)
    qv_raw = np.asarray(pivot_cue, dtype=np.float64)
    # Remove projections onto span(qa, qb) to keep pivot orthogonal when possible
    e_plus = qa + qb
    e_minus = qa - qb
    _, n_p, u_p = fp_dot_norm(e_plus)
    _, n_m, u_m = fp_dot_norm(e_minus)
    if n_p <= _EPS or n_m <= _EPS:
        return 0.0
    qa_o = (u_p + u_m) / math.sqrt(2.0)
    qb_o = (u_p - u_m) / math.sqrt(2.0)
    qv_p = qv_raw - float(np.dot(qv_raw, qa_o)) * qa_o - float(np.dot(qv_raw, qb_o)) * qb_o
    _, n_v, qv_o = fp_dot_norm(qv_p)
    if n_v <= _EPS:
        return 0.0

    def _rollout_displacement(kick_dir: np.ndarray) -> np.ndarray:
        z_p = fp_sphere_exp_retract(z0, np.broadcast_to(float(eps_kick) * kick_dir, z0.shape), max_angle=0.25)
        z_m = fp_sphere_exp_retract(z0, np.broadcast_to(-float(eps_kick) * kick_dir, z0.shape), max_angle=0.25)
        for _ in range(int(n_free_steps)):
            f_p = fp_spmv_sym_skew(k0, a0, z_p, lam_a=1.0)
            f_m = fp_spmv_sym_skew(k0, a0, z_m, lam_a=1.0)
            z_p = fp_sphere_exp_retract(z_p, float(dt) * f_p, max_angle=0.25)
            z_m = fp_sphere_exp_retract(z_m, float(dt) * f_m, max_angle=0.25)
        return 0.5 * (z_p - z_m)

    # First-order linearized Betti-Onsager chiral circulation on S^{D-1}:
    # Because tangent kick P_{T_{z_i}}(q_k) vanishes on z_i = q_k and peaks on orthogonal sites z_j,
    # kicking along q_a perturbs site v -> induces A[a, v] = -A[v, a] torque on site a, so the
    # positive forward (a -> v -> b, A[v, a] > 0 & A[b, v] > 0) circulation is:
    #   resp_av = dot(w_a, d_v @ qv) - dot(w_v, d_a @ qa) > 0
    #   resp_vb = dot(w_v, d_b @ qb) - dot(w_b, d_v @ qv) > 0
    d_a = _rollout_displacement(qa_o)
    d_b = _rollout_displacement(qb_o)
    d_v = _rollout_displacement(qv_o)
    w_a = z0 @ qa_o
    w_b = z0 @ qb_o
    w_v = z0 @ qv_o

    resp_av = float(np.dot(w_a, d_v @ qv_o) - np.dot(w_v, d_a @ qa_o))
    resp_vb = float(np.dot(w_v, d_b @ qb_o) - np.dot(w_b, d_v @ qv_o))
    return float(0.5 * (resp_av + resp_vb))


def fp_gibbs_field_readout(
    z_vocab: np.ndarray,
    field_vec: np.ndarray,
    *,
    beta: float = 6.0,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Primitive 8 (`fp_gibbs_field_readout`): SINGLE unified Hamiltonian resonant readout:
      `E(w) = -<z_w, F_t>`, `p(w) = exp(-beta E(w)) / sum_j exp(-beta E(j))`.
    Zero count tables, zero ad-hoc probability blending, exact `O(D)` + `det(Q) = -1` invariance!
    """
    z = np.asarray(z_vocab, dtype=np.float64)
    f = np.asarray(field_vec, dtype=np.float64).reshape(-1)
    energies = -(z @ f)
    scaled = -float(beta) * energies
    scaled = scaled - float(np.max(scaled))
    ex = np.exp(scaled)
    probs = ex / max(float(np.sum(ex)), 1e-300)
    return np.ascontiguousarray(probs, dtype=np.float64), np.ascontiguousarray(energies, dtype=np.float64)


# ---------------------------------------------------------------------------
# Pure Continuous Geometric ZeroNN Substrate (`V = 0` Blank-Slate Ready!)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class PureGeometricConfig:
    """Configuration for the Phase 9 Pure Continuous Geometric ZeroNN Substrate."""

    dim: int = 16
    # Continuous 2-hop left/right context echoes (ZERO pair counts!)
    lambda_ctx_sem: float = 0.25
    lambda_ctx_fast: float = 0.55
    lambda_ctx_slow: float = 0.04
    # Conserved living CliffordCLR symmetric bonds K (`sum Delta K == 0`)
    k_init_budget_per_node: float = 1.2
    eta_k: float = 0.70
    r_coord: float = 4.0
    k_cap: float = 2.5
    dt_settle: float = 0.12
    settle_steps_per_step: int = 2
    sleep_settle_steps: int = 8
    alpha_burg: float = 0.20
    beta_burg_repel: float = 0.55
    gamma_anchor_silence: float = 0.45
    # Living chiral antisymmetric A + orthogonal transport M (Fast <-> Slow two-way!)
    eta_a_fast: float = 0.45
    gamma_a_fast: float = 0.14
    gamma_a_slow: float = 0.004
    eta_m_fast: float = 0.55
    gamma_m_fast: float = 0.14
    gamma_m_slow: float = 0.004
    gamma_r_fast: float = 0.14
    gamma_r_slow: float = 0.004
    # Surprise-gated two-way reciprocal coupling (`[Caelum]` `CB-003R` + `R-U4` cure)
    alpha_f2s: float = 0.16
    alpha_s2f: float = 0.24
    surprise_half_scale: float = 0.35
    surprise_attenuation_power: float = 3.0
    use_surprise_gate_on_s2f: bool = True
    # Strike Depression resource dynamics (`StrikeDepression.lean`)
    strike_depletion_u: float = 0.35
    strike_recovery_rate: float = 0.08
    strike_resource_floor: float = 0.20
    # Living cavity oscillator field `psi_t`
    cavity_decay: float = 0.55
    # Single unified Hamiltonian field weights (all physically saturated vectors in R^D!)
    packet_temp: float = 7.0
    w_transport_u: float = 1.00
    w_chiral_a: float = 0.95
    w_symmetric_k: float = 0.85
    w_context_r: float = 1.88
    w_cavity_psi: float = 1.00
    field_sat_scale: float = 0.20
    transport_sat_scale: float = 0.35
    readout_beta: float = 5.2
    # Ablation & frozen controls (for strict Gates A/B/C falsification!)
    frozen_body: bool = False
    use_two_hop_settling: bool = True
    use_burg_dispersion: bool = True

    def __post_init__(self) -> None:
        _check_int(self.dim, "dim", lo=4, hi=128)
        _check_float(self.lambda_ctx_sem, "lambda_ctx_sem", lo=1e-4, hi=1.0)
        _check_float(self.lambda_ctx_fast, "lambda_ctx_fast", lo=1e-4, hi=1.0)
        _check_float(self.lambda_ctx_slow, "lambda_ctx_slow", lo=1e-4, hi=1.0)
        _check_float(self.k_init_budget_per_node, "k_init_budget_per_node", lo=0.0, hi=10.0)
        _check_float(self.eta_k, "eta_k", lo=0.0, hi=5.0)
        _check_float(self.r_coord, "r_coord", lo=0.5, hi=100.0)
        _check_float(self.k_cap, "k_cap", lo=0.1, hi=20.0)
        _check_float(self.dt_settle, "dt_settle", lo=1e-4, hi=0.5)
        _check_int(self.settle_steps_per_step, "settle_steps_per_step", lo=0, hi=50)
        _check_int(self.sleep_settle_steps, "sleep_settle_steps", lo=0, hi=100)
        _check_float(self.alpha_burg, "alpha_burg", lo=1e-3, hi=10.0)
        _check_float(self.beta_burg_repel, "beta_burg_repel", lo=0.0, hi=5.0)
        _check_float(self.gamma_anchor_silence, "gamma_anchor_silence", lo=0.0, hi=5.0)
        _check_float(self.eta_a_fast, "eta_a_fast", lo=0.0, hi=5.0)
        _check_float(self.gamma_a_fast, "gamma_a_fast", lo=0.0, hi=0.95)
        _check_float(self.gamma_a_slow, "gamma_a_slow", lo=0.0, hi=0.5)
        _check_float(self.eta_m_fast, "eta_m_fast", lo=0.0, hi=5.0)
        _check_float(self.gamma_m_fast, "gamma_m_fast", lo=0.0, hi=0.95)
        _check_float(self.gamma_m_slow, "gamma_m_slow", lo=0.0, hi=0.5)
        _check_float(self.gamma_r_fast, "gamma_r_fast", lo=0.0, hi=0.95)
        _check_float(self.gamma_r_slow, "gamma_r_slow", lo=0.0, hi=0.5)
        _check_float(self.alpha_f2s, "alpha_f2s", lo=0.0, hi=1.0)
        _check_float(self.alpha_s2f, "alpha_s2f", lo=0.0, hi=1.0)
        _check_float(self.surprise_half_scale, "surprise_half_scale", lo=1e-4, hi=20.0)
        _check_float(self.surprise_attenuation_power, "surprise_attenuation_power", lo=0.5, hi=10.0)
        _check_bool(self.use_surprise_gate_on_s2f, "use_surprise_gate_on_s2f")
        _check_float(self.strike_depletion_u, "strike_depletion_u", lo=0.0, hi=0.95)
        _check_float(self.strike_recovery_rate, "strike_recovery_rate", lo=0.0, hi=1.0)
        _check_float(self.strike_resource_floor, "strike_resource_floor", lo=0.01, hi=1.0)
        _check_float(self.cavity_decay, "cavity_decay", lo=0.0, hi=0.999)
        _check_float(self.packet_temp, "packet_temp", lo=0.1, hi=40.0)
        _check_float(self.w_transport_u, "w_transport_u", lo=0.0, hi=10.0)
        _check_float(self.w_chiral_a, "w_chiral_a", lo=0.0, hi=10.0)
        _check_float(self.w_symmetric_k, "w_symmetric_k", lo=0.0, hi=10.0)
        _check_float(self.w_context_r, "w_context_r", lo=0.0, hi=10.0)
        _check_float(self.w_cavity_psi, "w_cavity_psi", lo=0.0, hi=10.0)
        _check_float(self.field_sat_scale, "field_sat_scale", lo=1e-4, hi=10.0)
        _check_float(self.transport_sat_scale, "transport_sat_scale", lo=1e-4, hi=10.0)
        _check_float(self.readout_beta, "readout_beta", lo=0.1, hi=50.0)
        _check_bool(self.frozen_body, "frozen_body")
        _check_bool(self.use_two_hop_settling, "use_two_hop_settling")
        _check_bool(self.use_burg_dispersion, "use_burg_dispersion")


@dataclass(frozen=True)
class PureGeometricReadout:
    """Pre-reveal Boltzmann readout from the single unified Hamiltonian field `E(w) = -<z_w, F_t>`."""

    probs_by_token: dict[str, float]
    energies_by_token: dict[str, float]
    top_token: Optional[str]
    field_norm: float
    channel_norms: dict[str, float]
    target_label_accessed: bool = False


class PureGeometricZeroNNSubstrate:
    """
    Phase 9 Unified Pure Continuous Geometric ZeroNN Substrate:
      - ZERO pair-count tables, ZERO `W_dir`, ZERO `bi_cnt`/`tri_cnt`/`uni_cnt`, ZERO logit blending!
      - Boots strictly empty (`V = 0`, isotropic `Q_frame`-covariant birth).
      - Uses EXCLUSIVELY the 8 minimal `no_std`-compatible Rust FP primitives (`fp_*`).
      - Clean `attach_blank_slate_ear()` compatibility (`snapshot`, `restore`, `predict_pre_reveal`,
        `observe_blank_slate_token`, `export_u6_sparse_drives`, `same_birth_receipt`).
    """

    def __init__(
        self,
        *,
        config: Optional[PureGeometricConfig] = None,
        seed: int = 0,
        opaque_salt_seed: int = 90001,
    ) -> None:
        self.config = PureGeometricConfig() if config is None else config
        self.dim: int = int(self.config.dim)
        self._birth_seed: int = _check_int(seed, "seed", lo=0, hi=2**31 - 1)
        self._opaque_salt_seed: int = _check_int(opaque_salt_seed, "opaque_salt_seed", lo=0, hi=2**31 - 1)
        self._birth_rng = np.random.default_rng(self._birth_seed)
        self._opaque_rng = np.random.default_rng(self._opaque_salt_seed)

        # Accumulated orthogonal birth frame Q_frame in O(D) (`det(Q) = +/-1` pathwise covariance!)
        self.Q_frame: np.ndarray = np.eye(self.dim, dtype=np.float64)

        # External <-> opaque symbol registry (purely symbol-to-slot indexing; ZERO counts!)
        self.tokens: list[str] = []
        self.tok2idx: dict[str, int] = {}
        self._external_to_opaque: dict[str, str] = {}
        self._opaque_to_external: dict[str, str] = {}
        self._prev_idx: Optional[int] = None

        # Continuous geometric state arrays ONLY (strictly ZERO count tables!)
        self.Z: np.ndarray = np.zeros((0, self.dim), dtype=np.float64)
        self.Z_anchor: np.ndarray = np.zeros((0, self.dim), dtype=np.float64)
        self.L_sem: np.ndarray = np.zeros((0, self.dim), dtype=np.float64)
        self.R_sem: np.ndarray = np.zeros((0, self.dim), dtype=np.float64)
        self.R_fast: np.ndarray = np.zeros((0, self.dim), dtype=np.float64)
        self.R_slow: np.ndarray = np.zeros((0, self.dim), dtype=np.float64)
        self.x_strike: np.ndarray = np.zeros((0,), dtype=np.float64)

        # Conserved living symmetric K & chiral skew-symmetric A (Fast <-> Slow)
        self.K_fast: np.ndarray = np.zeros((0, 0), dtype=np.float64)
        self.K_slow: np.ndarray = np.zeros((0, 0), dtype=np.float64)
        self.A_fast: np.ndarray = np.zeros((0, 0), dtype=np.float64)
        self.A_slow: np.ndarray = np.zeros((0, 0), dtype=np.float64)

        # Global orthogonal transport accumulators (Fast <-> Slow) & Polar O(D) operators
        self.M_fast: np.ndarray = np.zeros((self.dim, self.dim), dtype=np.float64)
        self.M_slow: np.ndarray = np.zeros((self.dim, self.dim), dtype=np.float64)
        self.U_fast: np.ndarray = np.eye(self.dim, dtype=np.float64)
        self.U_slow: np.ndarray = np.eye(self.dim, dtype=np.float64)

        # Coordinate-free Burg precision metric P_burg & living cavity oscillator vector psi_t
        self.P_burg: np.ndarray = np.eye(self.dim, dtype=np.float64) / float(self.config.alpha_burg)
        self.psi: np.ndarray = np.zeros((self.dim,), dtype=np.float64)

        # Birth vectors for O(D)/det(Q)=-1-invariant same_birth_receipt()
        self._birth_vectors: list[np.ndarray] = []
        self._birth_order_records: list[tuple[int, str, str]] = []

        # Scalar diagnostics (no count dicts!)
        self.total_external_steps: int = 0
        self.self_echo_clamped: int = 0
        self.last_contra_surprise: float = 0.0
        self.last_s2f_gate: float = 1.0
        self.max_k_conservation_err: float = 0.0

    @property
    def vocab_size(self) -> int:
        return len(self.tokens)

    def state_digest(self) -> str:
        """Exact `0`-bit SHA-256 digest of all continuous geometric state arrays & registries."""
        h = hashlib.sha256()
        for arr in (
            self.Q_frame,
            self.Z,
            self.Z_anchor,
            self.L_sem,
            self.R_sem,
            self.R_fast,
            self.R_slow,
            self.x_strike,
            self.K_fast,
            self.K_slow,
            self.A_fast,
            self.A_slow,
            self.M_fast,
            self.M_slow,
            self.U_fast,
            self.U_slow,
            self.P_burg,
            self.psi,
        ):
            h.update(np.ascontiguousarray(arr, dtype=np.float64).tobytes())
        meta = {
            "tokens": self.tokens,
            "ext": sorted(self._external_to_opaque.items()),
            "prev": self._prev_idx,
            "steps": self.total_external_steps,
            "clamped": self.self_echo_clamped,
        }
        h.update(json.dumps(meta, sort_keys=True, separators=(",", ":")).encode("utf-8"))
        return h.hexdigest()

    def snapshot(self) -> dict[str, Any]:
        """Exact `0`-bit host snapshot (compatible with `LiveCompiledU6OrganismSession`)."""
        return {
            "Q_frame": self.Q_frame.copy(),
            "tokens": list(self.tokens),
            "tok2idx": dict(self.tok2idx),
            "ext_to_opq": dict(self._external_to_opaque),
            "opq_to_ext": dict(self._opaque_to_external),
            "prev_idx": self._prev_idx,
            "Z": self.Z.copy(),
            "Z_anchor": self.Z_anchor.copy(),
            "L_sem": self.L_sem.copy(),
            "R_sem": self.R_sem.copy(),
            "R_fast": self.R_fast.copy(),
            "R_slow": self.R_slow.copy(),
            "x_strike": self.x_strike.copy(),
            "K_fast": self.K_fast.copy(),
            "K_slow": self.K_slow.copy(),
            "A_fast": self.A_fast.copy(),
            "A_slow": self.A_slow.copy(),
            "M_fast": self.M_fast.copy(),
            "M_slow": self.M_slow.copy(),
            "U_fast": self.U_fast.copy(),
            "U_slow": self.U_slow.copy(),
            "P_burg": self.P_burg.copy(),
            "psi": self.psi.copy(),
            "birth_vectors": [v.copy() for v in self._birth_vectors],
            "birth_order_records": list(self._birth_order_records),
            "birth_rng_state": dict(self._birth_rng.bit_generator.state),
            "opaque_rng_state": dict(self._opaque_rng.bit_generator.state),
            "total_external_steps": int(self.total_external_steps),
            "self_echo_clamped": int(self.self_echo_clamped),
            "last_contra_surprise": float(self.last_contra_surprise),
            "last_s2f_gate": float(self.last_s2f_gate),
            "max_k_conservation_err": float(self.max_k_conservation_err),
        }

    def restore(self, snap: Mapping[str, Any]) -> None:
        """Exact `0`-bit restore from `snapshot()`."""
        self.Q_frame = snap["Q_frame"].copy()
        self.tokens = list(snap["tokens"])
        self.tok2idx = dict(snap["tok2idx"])
        self._external_to_opaque = dict(snap["ext_to_opq"])
        self._opaque_to_external = dict(snap["opq_to_ext"])
        self._prev_idx = snap["prev_idx"]
        self.Z = snap["Z"].copy()
        self.Z_anchor = snap["Z_anchor"].copy()
        self.L_sem = snap["L_sem"].copy()
        self.R_sem = snap["R_sem"].copy()
        self.R_fast = snap["R_fast"].copy()
        self.R_slow = snap["R_slow"].copy()
        self.x_strike = snap["x_strike"].copy()
        self.K_fast = snap["K_fast"].copy()
        self.K_slow = snap["K_slow"].copy()
        self.A_fast = snap["A_fast"].copy()
        self.A_slow = snap["A_slow"].copy()
        self.M_fast = snap["M_fast"].copy()
        self.M_slow = snap["M_slow"].copy()
        self.U_fast = snap["U_fast"].copy()
        self.U_slow = snap["U_slow"].copy()
        self.P_burg = snap["P_burg"].copy()
        self.psi = snap["psi"].copy()
        self._birth_vectors = [v.copy() for v in snap["birth_vectors"]]
        self._birth_order_records = list(snap["birth_order_records"])
        self._birth_rng.bit_generator.state = dict(snap["birth_rng_state"])
        self._opaque_rng.bit_generator.state = dict(snap["opaque_rng_state"])
        self.total_external_steps = int(snap["total_external_steps"])
        self.self_echo_clamped = int(snap["self_echo_clamped"])
        self.last_contra_surprise = float(snap["last_contra_surprise"])
        self.last_s2f_gate = float(snap["last_s2f_gate"])
        self.max_k_conservation_err = float(snap["max_k_conservation_err"])

    def clone(self) -> "PureGeometricZeroNNSubstrate":
        """Create an isolated `0`-bit deep copy."""
        out = PureGeometricZeroNNSubstrate(
            config=self.config,
            seed=self._birth_seed,
            opaque_salt_seed=self._opaque_salt_seed,
        )
        out.restore(self.snapshot())
        return out

    def transplant_living_state_from(self, donor: "PureGeometricZeroNNSubstrate") -> None:
        """
        Live state transplant (`0`-bit donor preservation): copies donor's continuous living geometric
        state `(Z, Z_anchor, L, R, K, A, M, U, P_burg, psi, x_strike, Q_frame)` and symbol indexing
        into `self` without touching `donor`.
        """
        donor_dig = donor.state_digest()
        self.restore(donor.snapshot())
        _require(donor.state_digest() == donor_dig, "State transplant mutated donor!")

    def apply_orthogonal_frame(self, Q: Sequence[Sequence[float]] | np.ndarray) -> None:
        """
        Exact `O(D)` + improper-reflection (`det(Q) = -1`) frame transformation across ALL continuous
        state tensors and the accumulated birth frame `Q_frame` (pathwise exact BEFORE, BETWEEN,
        and AFTER new blank-slate births!).
        """
        qm = _check_orth(Q, self.dim, "Q")
        self.Q_frame = np.ascontiguousarray(qm @ self.Q_frame, dtype=np.float64)
        if self.vocab_size > 0:
            self.Z = np.ascontiguousarray(self.Z @ qm.T, dtype=np.float64)
            self.Z_anchor = np.ascontiguousarray(self.Z_anchor @ qm.T, dtype=np.float64)
            self.L_sem = np.ascontiguousarray(self.L_sem @ qm.T, dtype=np.float64)
            self.R_sem = np.ascontiguousarray(self.R_sem @ qm.T, dtype=np.float64)
            self.R_fast = np.ascontiguousarray(self.R_fast @ qm.T, dtype=np.float64)
            self.R_slow = np.ascontiguousarray(self.R_slow @ qm.T, dtype=np.float64)
        self.M_fast = np.ascontiguousarray(qm @ self.M_fast @ qm.T, dtype=np.float64)
        self.M_slow = np.ascontiguousarray(qm @ self.M_slow @ qm.T, dtype=np.float64)
        self.U_fast = np.ascontiguousarray(qm @ self.U_fast @ qm.T, dtype=np.float64)
        self.U_slow = np.ascontiguousarray(qm @ self.U_slow @ qm.T, dtype=np.float64)
        p_rot = qm @ self.P_burg @ qm.T
        self.P_burg = np.ascontiguousarray(0.5 * (p_rot + p_rot.T), dtype=np.float64)
        self.psi = np.ascontiguousarray(qm @ self.psi, dtype=np.float64)
        self._birth_vectors = [np.ascontiguousarray(qm @ v, dtype=np.float64) for v in self._birth_vectors]

    def register_isotropic_token(self, external_token: str | int) -> tuple[str, int]:
        """
        Blank-slate isotropic birth (`V = 0` start): assigns randomized opaque ID on first reveal
        and places a unit vector `z_new = Q_frame @ g / ||g||` on `S^{D-1}` with zero initial
        context echoes and uniform conserved initial symmetric coupling budget.
        """
        ext_key = str(external_token)
        if ext_key in self._external_to_opaque:
            opq = self._external_to_opaque[ext_key]
            return opq, int(self.tok2idx[opq])

        tag = int(self._opaque_rng.integers(0, 2**31 - 1))
        opq = f"pgz_opq_{tag:010d}"
        while opq in self._opaque_to_external:
            tag = int(self._opaque_rng.integers(0, 2**31 - 1))
            opq = f"pgz_opq_{tag:010d}"

        idx = self.vocab_size
        self._external_to_opaque[ext_key] = opq
        self._opaque_to_external[opq] = ext_key
        self.tokens.append(opq)
        self.tok2idx[opq] = idx

        # Isotropic Gaussian birth transformed through accumulated Q_frame (`det(Q) = +/-1` covariant!)
        g_raw = self._birth_rng.standard_normal(self.dim)
        _, _, g_u = fp_dot_norm(g_raw)
        z_new = np.ascontiguousarray(self.Q_frame @ g_u, dtype=np.float64)
        _, _, z_new = fp_dot_norm(z_new)

        self._birth_order_records.append((idx, ext_key, opq))
        self._birth_vectors.append(z_new.copy())

        zeros_row = np.zeros((1, self.dim), dtype=np.float64)
        if idx == 0:
            self.Z = z_new[None, :].copy()
            self.Z_anchor = z_new[None, :].copy()
            self.L_sem = zeros_row.copy()
            self.R_sem = zeros_row.copy()
            self.R_fast = zeros_row.copy()
            self.R_slow = zeros_row.copy()
            self.x_strike = np.ones((1,), dtype=np.float64)
            self.K_fast = np.zeros((1, 1), dtype=np.float64)
            self.K_slow = np.zeros((1, 1), dtype=np.float64)
            self.A_fast = np.zeros((1, 1), dtype=np.float64)
            self.A_slow = np.zeros((1, 1), dtype=np.float64)
        else:
            self.Z = np.vstack([self.Z, z_new[None, :]])
            self.Z_anchor = np.vstack([self.Z_anchor, z_new[None, :]])
            self.L_sem = np.vstack([self.L_sem, zeros_row])
            self.R_sem = np.vstack([self.R_sem, zeros_row])
            self.R_fast = np.vstack([self.R_fast, zeros_row])
            self.R_slow = np.vstack([self.R_slow, zeros_row])
            self.x_strike = np.concatenate([self.x_strike, np.ones((1,), dtype=np.float64)])

            v_new = idx + 1
            k_init = min(
                float(self.config.k_cap) * 0.5,
                float(self.config.k_init_budget_per_node) / float(max(idx, 1)),
            )
            for attr, fill_val in (("K_fast", k_init), ("K_slow", k_init), ("A_fast", 0.0), ("A_slow", 0.0)):
                old_m = getattr(self, attr)
                new_m = np.zeros((v_new, v_new), dtype=np.float64)
                new_m[:idx, :idx] = old_m
                if fill_val != 0.0:
                    new_m[idx, :idx] = fill_val
                    new_m[:idx, idx] = fill_val
                setattr(self, attr, np.ascontiguousarray(new_m, dtype=np.float64))

        return opq, idx

    def _compute_two_hop_resonance_matrix(self) -> np.ndarray:
        """
        Compute pure continuous 2-hop shared-context resonance `S^(2)` from `(L_sem, R_sem)` (ZERO pair counts!):
          - When both left and right context echoes exist for a pair `(u, v)`, uses the exact
            geometric mean `sqrt(max(0, <L_hat_u, L_hat_v>) * max(0, <R_hat_u, R_hat_v>))` so two
            roles that share only one side cannot collapse together!
          - When only one side has been populated yet (early birth), falls back to that populated side.
        """
        v = self.vocab_size
        if v < 2:
            return np.zeros((v, v), dtype=np.float64)
        ln = np.linalg.norm(self.L_sem, axis=1, keepdims=True)
        rn = np.linalg.norm(self.R_sem, axis=1, keepdims=True)
        l_hat = np.where(ln > _EPS, self.L_sem / np.maximum(ln, _EPS), 0.0)
        r_hat = np.where(rn > _EPS, self.R_sem / np.maximum(rn, _EPS), 0.0)
        has_l = (ln[:, 0] > _EPS).astype(np.float64)
        has_r = (rn[:, 0] > _EPS).astype(np.float64)
        both_l = np.outer(has_l, has_l)
        both_r = np.outer(has_r, has_r)
        sim_l = np.maximum(l_hat @ l_hat.T, 0.0) * both_l
        sim_r = np.maximum(r_hat @ r_hat.T, 0.0) * both_r
        both_sides = (both_l > 0.5) & (both_r > 0.5)
        only_l = (both_l > 0.5) & (~both_sides)
        only_r = (both_r > 0.5) & (~both_sides)
        s2 = np.where(
            both_sides,
            np.sqrt(np.maximum(sim_l * sim_r, 0.0)),
            np.where(only_l, sim_l, np.where(only_r, sim_r, 0.0)),
        )
        s2 = 0.5 * (s2 + s2.T)
        np.fill_diagonal(s2, 0.0)
        return np.ascontiguousarray(s2, dtype=np.float64)

    def step_two_hop_geodesic_settle(self, n_steps: int) -> dict[str, float]:
        """
        Evolve conserved `K_fast` (exact `sum Delta K == 0` via `fp_clr_zerosum_step`) and
        word coordinates `Z in (S^{D-1})^V` via `fp_sphere_exp_retract` driven strictly by continuous
        2-hop shared-context resonance `S^(2)` and coordinate-free Burg angular dispersion!
        """
        steps_v = _check_int(n_steps, "n_steps", lo=0, hi=200)
        v = self.vocab_size
        if steps_v == 0 or v < 2 or self.config.frozen_body or (not self.config.use_two_hop_settling):
            return {"steps": 0.0, "max_k_cons_err": 0.0, "mean_k": float(np.mean(self.K_fast)) if v >= 2 else 0.0}

        cfg = self.config
        max_cons_err = 0.0
        for _ in range(steps_v):
            s2 = self._compute_two_hop_resonance_matrix()
            # 1. Exact zero-sum conserved CliffordCLR update on K_fast (`sum Delta K == 0`, R-V2!)
            align_pos = np.clip(s2, -0.5, 1.0)
            self.K_fast, cons_err = fp_clr_zerosum_step(
                self.K_fast,
                align_pos,
                eta=cfg.eta_k,
                r_coord=cfg.r_coord,
                k_cap=cfg.k_cap,
                dt=cfg.dt_settle,
                is_self_emitted=False,
            )
            max_cons_err = max(max_cons_err, cons_err)
            self.max_k_conservation_err = max(self.max_k_conservation_err, cons_err)

            # 2. Pure 2-hop attractive semantic force + Nematic-Lohe / Burg orthogonal dispersion on S^{D-1}:
            #    - Synonyms sharing continuous (L_sem, R_sem) contexts (S^(2) > 0, excess conserved K_fast)
            #      condense into tight role clusters on S^{D-1}.
            #    - Unrelated roles (low S^(2)) repel via exact mean-centered Nematic Lohe `-(G_non_syn @ Z)/V`
            #      + coordinate-free Burg log-det dispersion, driving distinct roles mutually orthogonal!
            k_mean = float(np.mean(self.K_fast))
            k_excess = np.maximum(self.K_fast - 1.05 * k_mean, 0.0)
            s2_pos = np.maximum(s2, 0.0)
            w_attr = (k_excess + 0.45 * np.maximum(s2 - 0.30, 0.0)) * s2_pos
            f_attr = w_attr @ self.Z

            gram = self.Z @ self.Z.T
            np.fill_diagonal(gram, 0.0)
            # Nematic repulsion between non-shared-context tokens prevents ferromagnetic collapse!
            f_nem_rep = -((gram * (1.0 - np.clip(s2_pos, 0.0, 1.0))) @ self.Z) / float(v)

            if cfg.use_burg_dispersion:
                cov = (self.Z.T @ self.Z) / float(v) + float(cfg.alpha_burg) * np.eye(self.dim, dtype=np.float64)
                p_inv = np.linalg.inv(cov)
                f_disp = float(cfg.beta_burg_repel) * 0.45 * (self.Z @ p_inv) + 1.60 * f_nem_rep
            else:
                f_disp = 1.60 * f_nem_rep

            f_tot = float(cfg.dt_settle) * (3.2 * f_attr + f_disp)
            self.Z = fp_sphere_exp_retract(self.Z, f_tot, max_angle=0.22)
            # Slow anchor follows settled manifold gently during active settling (keeps O(D) covariance!)
            self.Z_anchor = fp_sphere_exp_retract(
                self.Z_anchor,
                0.25 * (self.Z - self.Z_anchor),
                max_angle=0.22,
            )

        return {
            "steps": float(steps_v),
            "max_k_cons_err": float(max_cons_err),
            "mean_k": float(np.mean(self.K_fast)),
        }

    def _compute_packet_weights(self, z_u: np.ndarray) -> np.ndarray:
        """Coordinate-free continuous excitation packet on `S^{D-1}` around `z_u` (`O(D)` + `det=-1` invariant)."""
        cos_u = self.Z @ z_u
        sh = float(self.config.packet_temp) * (cos_u - float(np.max(cos_u)))
        w = np.exp(sh)
        return np.ascontiguousarray(w / max(float(np.sum(w)), _EPS), dtype=np.float64)

    def _apply_two_way_fast_slow_exchange(self, *, gate_f2s: float, gate_s2f: float) -> None:
        """
        Surprise-gated two-way `Fast <-> Slow` exchange across conserved `(K_fast, K_slow)`,
        chiral `(A_fast, A_slow)`, orthogonal transport `(M_fast, M_slow)`, and outgoing echo
        `(R_fast, R_slow)` — preserving exact zero-sum on `K` (`sum K_fast == sum K_slow` invariant!).
        """
        cfg = self.config
        w_f2s = float(cfg.alpha_f2s) * float(gate_f2s)
        w_s2f = float(cfg.alpha_s2f) * float(gate_s2f)

        # 1. Conserved K_fast <-> K_slow (convex linear blend preserves exact sum(K) because both hold same sum!)
        kf_old = self.K_fast.copy()
        ks_old = self.K_slow.copy()
        self.K_slow = np.ascontiguousarray(ks_old + w_f2s * (kf_old - ks_old), dtype=np.float64)
        self.K_fast = np.ascontiguousarray(kf_old + w_s2f * (ks_old - kf_old), dtype=np.float64)

        # 2. Chiral A_fast <-> A_slow (preserves exact skew-symmetry!)
        af_old = self.A_fast.copy()
        as_old = self.A_slow.copy()
        a_s_new = as_old + w_f2s * (af_old - as_old)
        a_f_new = af_old + w_s2f * (as_old - af_old)
        self.A_slow = np.ascontiguousarray(0.5 * (a_s_new - a_s_new.T), dtype=np.float64)
        self.A_fast = np.ascontiguousarray(0.5 * (a_f_new - a_f_new.T), dtype=np.float64)

        # 3. Orthogonal transport M_fast <-> M_slow & Polar factors U_fast, U_slow in O(D)
        mf_old = self.M_fast.copy()
        ms_old = self.M_slow.copy()
        self.M_slow = np.ascontiguousarray(ms_old + w_f2s * (mf_old - ms_old), dtype=np.float64)
        self.M_fast = np.ascontiguousarray(mf_old + w_s2f * (ms_old - mf_old), dtype=np.float64)
        self.U_fast = fp_polar_orth_project(self.M_fast, reg=1e-3)
        self.U_slow = fp_polar_orth_project(self.M_slow, reg=1e-3)

        # 4. Outgoing context echo R_fast <-> R_slow
        rf_old = self.R_fast.copy()
        rs_old = self.R_slow.copy()
        self.R_slow = np.ascontiguousarray(rs_old + w_f2s * (rf_old - rs_old), dtype=np.float64)
        self.R_fast = np.ascontiguousarray(rf_old + w_s2f * (rs_old - rf_old), dtype=np.float64)

    def step_quiet_silence(self, n_steps: int) -> dict[str, Any]:
        """
        Advance `n_steps` of quiet silence (ZERO tokens injected!):
          - Fast directional channels (`A_fast`, `M_fast`, `R_fast`) decay on the fast timescale,
            while `Slow -> Fast` reciprocal restoring torque (`gate_s2f = 1.0`, `gate_f2s = 0.0`)
            sustains fast memory across silence (`[Caelum]` `CB-003R`!).
          - Living cavity oscillators remain gently anchored to `Z_anchor` to prevent collapse.
          - `Strike Depression` synaptic resources recover exponentially toward `1.0`.
        """
        n_v = _check_int(n_steps, "n_steps", lo=0, hi=500)
        if n_v == 0 or self.vocab_size == 0 or self.config.frozen_body:
            return {"steps": 0, "a_fast_norm": float(np.linalg.norm(self.A_fast)), "m_fast_norm": float(np.linalg.norm(self.M_fast))}

        cfg = self.config
        for _ in range(n_v):
            self.A_fast *= (1.0 - float(cfg.gamma_a_fast))
            self.A_slow *= (1.0 - float(cfg.gamma_a_slow))
            self.M_fast *= (1.0 - float(cfg.gamma_m_fast))
            self.M_slow *= (1.0 - float(cfg.gamma_m_slow))
            self.R_fast *= (1.0 - float(cfg.gamma_r_fast))
            self.R_slow *= (1.0 - float(cfg.gamma_r_slow))
            self._apply_two_way_fast_slow_exchange(gate_f2s=0.0, gate_s2f=1.0)

            # Anchored Lohe stabilization during silence
            if float(cfg.gamma_anchor_silence) > 0.0:
                self.Z = fp_sphere_exp_retract(
                    self.Z,
                    float(cfg.gamma_anchor_silence) * float(cfg.dt_settle) * (self.Z_anchor - self.Z),
                    max_angle=0.15,
                )
            # Recover Strike Depression resource toward 1.0
            self.x_strike = np.clip(
                self.x_strike + float(cfg.strike_recovery_rate) * (1.0 - self.x_strike),
                float(cfg.strike_resource_floor),
                1.0,
            )
            self.psi *= float(cfg.cavity_decay)

        self.last_contra_surprise = 0.0
        self.last_s2f_gate = 1.0
        return {
            "steps": n_v,
            "a_fast_norm": float(np.linalg.norm(self.A_fast)),
            "m_fast_norm": float(np.linalg.norm(self.M_fast)),
            "mean_strike_resource": float(np.mean(self.x_strike)),
        }

    def observe_blank_slate_token(
        self,
        external_token: str | int,
        *,
        is_self_emitted: bool = False,
        settle_steps: Optional[int] = None,
    ) -> dict[str, Any]:
        """
        Observe ONE external token after prediction commitment (compatible with `attach_blank_slate_ear()`):
          - Hard `ReafferentCut`: `is_self_emitted=True` clamps ALL plastic updates to exact `0.0`!
          - `frozen_body=True`: registers token isotropically if unseen (for fair same-vocab scoring),
            but freezes ALL coordinates `Z` and ALL living couplings `K, A, M, U, L, R` (`dK/dt = dA/dt = 0`)!
        """
        _check_bool(is_self_emitted, "is_self_emitted")
        if is_self_emitted:
            self.self_echo_clamped += 1
            return {"committed": False, "reafferent_clamped": True, "vocab_size": self.vocab_size}

        cfg = self.config
        opq_cur, cur_idx = self.register_isotropic_token(external_token)
        self.total_external_steps += 1
        z_cur = self.Z[cur_idx]

        if cfg.frozen_body:
            self._prev_idx = cur_idx
            return {
                "committed": True,
                "reafferent_clamped": False,
                "opaque_token": opq_cur,
                "vocab_size": self.vocab_size,
                "frozen_body": True,
            }

        # Update coordinate-free Burg precision & inverse-Burg novelty (`O(D^2)`)
        self.P_burg, inv_burg_surp = fp_sherman_morrison_burg(
            self.P_burg,
            z_cur,
            decay=0.985,
            weight=0.22,
            alpha_floor=cfg.alpha_burg,
        )

        contra_surp = 0.0
        gate_s2f = 1.0
        gate_f2s = 0.5
        if self._prev_idx is not None and self._prev_idx != cur_idx:
            u = int(self._prev_idx)
            v = int(cur_idx)
            z_u = self.Z[u]
            z_v = self.Z[v]

            # 1. Coordinate-free directional reversal surprise against slow memory (O(D) & det=-1 invariant!)
            slow_m_norm = float(np.linalg.norm(self.M_slow))
            if slow_m_norm > 1e-4:
                pred_fwd_align = float(np.dot(z_v, self.U_slow @ z_u))
                pred_rev_align = float(np.dot(z_u, self.U_slow @ z_v))
                # If slow transport predicts the OPPOSITE arrow (z_u ~ U_slow z_v) better than forward,
                # or slow chiral bond A_slow[v, u] opposes u -> v, directional contradiction spikes!
                transport_contra = max(0.0, pred_rev_align - pred_fwd_align)
                # Packet-pooled slow chiral alignment so unseen synonyms trigger reversal surprise too!
                pkt_u = self._compute_packet_weights(z_u)
                pkt_v = self._compute_packet_weights(z_v)
                slow_chiral_uv = float(pkt_v @ (self.A_slow @ pkt_u))
                chiral_contra = max(0.0, -2.5 * slow_chiral_uv)
                contra_surp = transport_contra + chiral_contra

            g_surp = contra_surp / (contra_surp + float(cfg.surprise_half_scale))
            gate_s2f = (
                ((1.0 - g_surp) ** float(cfg.surprise_attenuation_power))
                if cfg.use_surprise_gate_on_s2f
                else 1.0
            )
            eff_res = float(self.x_strike[u])
            nov_frac = inv_burg_surp / (1.0 + inv_burg_surp)
            gate_f2s = (0.25 + 0.75 * nov_frac) * eff_res

            # 2. Continuous leaky 2-hop left/right context echoes (ZERO pair counts!)
            #    Surprise-gated against causal arrow reversal (2-hop mirror protection!): when directional
            #    contradiction spikes, preserve settled semantic role clusters while reversing the arrow!
            lam_s = float(cfg.lambda_ctx_sem) * (gate_s2f if cfg.use_surprise_gate_on_s2f else 1.0)
            self.L_sem[v] = (1.0 - lam_s) * self.L_sem[v] + lam_s * z_u
            self.R_sem[u] = (1.0 - lam_s) * self.R_sem[u] + lam_s * z_v

            # Fast/slow outgoing echoes for continuous readout (strictly O(D) local site update, ZERO pair counts!)
            extra_flush = 0.55 * g_surp if cfg.use_surprise_gate_on_s2f else 0.0
            r_flush = 0.72 * g_surp if cfg.use_surprise_gate_on_s2f else 0.0
            self.R_fast *= (1.0 - min(0.90, float(cfg.gamma_r_fast) * 0.25 + r_flush))
            self.R_slow *= (1.0 - float(cfg.gamma_r_slow) * 0.25)
            lam_rf = float(cfg.lambda_ctx_fast) * (1.0 + (0.65 * g_surp if cfg.use_surprise_gate_on_s2f else 0.0))
            lam_rf = min(0.95, lam_rf)
            self.R_fast[u] = (1.0 - lam_rf) * self.R_fast[u] + lam_rf * z_v
            self.R_slow[u] = (1.0 - float(cfg.lambda_ctx_slow)) * self.R_slow[u] + float(cfg.lambda_ctx_slow) * z_v

            # 3. Living chiral antisymmetric lag A_fast (A[v, u] > 0 encodes u -> v arrow!)
            #    When reversal surprise is high, suppress stale fast inertia faster so reversal flips cleanly!
            self.A_fast *= (1.0 - min(0.85, float(cfg.gamma_a_fast) * 0.30 + extra_flush))
            self.A_slow *= (1.0 - float(cfg.gamma_a_slow) * 0.25)
            d_a = float(cfg.eta_a_fast) * (1.0 + (2.0 * g_surp if cfg.use_surprise_gate_on_s2f else 0.0))
            self.A_fast[v, u] += d_a
            self.A_fast[u, v] -= d_a
            self.A_fast = np.ascontiguousarray(0.5 * (self.A_fast - self.A_fast.T), dtype=np.float64)
            np.fill_diagonal(self.A_fast, 0.0)

            # 4. Continuous outer-product orthogonal transport accumulator M_fast (ZERO pair counts!)
            self.M_fast *= (1.0 - min(0.85, float(cfg.gamma_m_fast) * 0.30 + extra_flush))
            self.M_slow *= (1.0 - float(cfg.gamma_m_slow) * 0.25)
            d_m = float(cfg.eta_m_fast) * (1.0 + (2.0 * g_surp if cfg.use_surprise_gate_on_s2f else 0.0))
            self.M_fast += d_m * np.outer(z_v, z_u)

            # 5. Two-way surprise-gated Fast <-> Slow exchange + Polar O(D) update
            self._apply_two_way_fast_slow_exchange(gate_f2s=gate_f2s, gate_s2f=gate_s2f)

            # 6. Strike Depression depletion on struck site & global recovery
            self.x_strike = self.x_strike + float(cfg.strike_recovery_rate) * (1.0 - self.x_strike)
            self.x_strike[u] *= (1.0 - float(cfg.strike_depletion_u))
            self.x_strike = np.clip(self.x_strike, float(cfg.strike_resource_floor), 1.0)

            # 7. Living cavity field update (rotates with U_fast + current token)
            psi_next = float(cfg.cavity_decay) * (self.U_fast @ self.psi) + (1.0 - float(cfg.cavity_decay)) * z_v
            _, n_psi, psi_u = fp_dot_norm(psi_next)
            self.psi = psi_u if n_psi > _EPS else z_v.copy()
        else:
            # First token in an episode initializes living cavity field along z_cur
            self.psi = z_cur.copy()

        self._prev_idx = cur_idx
        self.last_contra_surprise = float(contra_surp)
        self.last_s2f_gate = float(gate_s2f)

        st_n = cfg.settle_steps_per_step if settle_steps is None else _check_int(settle_steps, "settle_steps", lo=0, hi=100)
        settle_info = self.step_two_hop_geodesic_settle(st_n) if st_n > 0 else {"steps": 0.0, "max_k_cons_err": 0.0}
        return {
            "committed": True,
            "reafferent_clamped": False,
            "opaque_token": opq_cur,
            "vocab_size": self.vocab_size,
            "contra_surprise": float(contra_surp),
            "gate_s2f": float(gate_s2f),
            "settle_info": settle_info,
        }

    def reset_episode_boundary(self) -> None:
        """Break 1-hop chaining between disjoint episodes without touching learned geometry."""
        self._prev_idx = None
        self.psi = np.zeros((self.dim,), dtype=np.float64)

    def predict_pre_reveal(
        self,
        prev_external_token: Optional[str | int] = None,
        *,
        cut_transport_u: bool = False,
        cut_chiral_a: bool = False,
        cut_symmetric_k: bool = False,
        cut_context_r: bool = False,
        cut_cavity_psi: bool = False,
    ) -> PureGeometricReadout:
        """
        Strictly pre-reveal, `0`-bit read-only unified Hamiltonian resonant readout (`E(w) = -<z_w, F_t>`).
        NEVER takes a target label! Supports isolated individual channel cuts with exact `0`-bit
        state preservation for Gate-B causal participation tests!
        """
        dig_before = self.state_digest()
        v = self.vocab_size
        if v == 0:
            return PureGeometricReadout({}, {}, None, 0.0, {}, target_label_accessed=False)

        if prev_external_token is None:
            u = self._prev_idx
        else:
            opq = self._external_to_opaque.get(str(prev_external_token))
            u = None if opq is None else self.tok2idx.get(opq)

        if u is None or self.config.frozen_body:
            # Frozen body (`dK/dt = dA/dt = 0`) or unknown context has zero learned directional field -> uniform!
            p_unif = np.full(v, 1.0 / float(v), dtype=np.float64)
            probs = {self._opaque_to_external[self.tokens[i]]: float(p_unif[i]) for i in range(v)}
            energies = {self._opaque_to_external[self.tokens[i]]: 0.0 for i in range(v)}
            top_ext = min(probs.keys())
            _require(self.state_digest() == dig_before, "predict_pre_reveal mutated substrate!")
            return PureGeometricReadout(
                probs_by_token=probs,
                energies_by_token=energies,
                top_token=top_ext,
                field_norm=0.0,
                channel_norms={"transport_u": 0.0, "chiral_a": 0.0, "symmetric_k": 0.0, "context_r": 0.0, "cavity_psi": 0.0},
                target_label_accessed=False,
            )

        cfg = self.config
        z_u = self.Z[u]
        pkt = self._compute_packet_weights(z_u)
        f_sat = float(cfg.field_sat_scale)
        m_sat = float(cfg.transport_sat_scale)

        def _phys_sat(vec: np.ndarray, sat_scale: float) -> tuple[float, np.ndarray]:
            _, nrm, unit = fp_dot_norm(vec)
            if nrm <= _EPS:
                return 0.0, np.zeros(self.dim, dtype=np.float64)
            gain = nrm / (nrm + sat_scale)
            return nrm, np.ascontiguousarray(gain * unit, dtype=np.float64)

        # Channel 1: Polar O(D) orthogonal transport field `U_fast z_u` weighted by physical M_fast amplitude!
        m_norm = float(np.linalg.norm(self.M_fast))
        if (not cut_transport_u) and m_norm > 1e-8:
            _, _, u_dir = fp_dot_norm(self.U_fast @ z_u)
            n_u = m_norm
            f_u = np.ascontiguousarray((m_norm / (m_norm + m_sat)) * u_dir, dtype=np.float64)
        else:
            n_u, f_u = 0.0, np.zeros(self.dim, dtype=np.float64)

        # Channel 2: Living chiral antisymmetric bond field `Z^T (A_fast pkt)` (physically amplitude-saturated!)
        if (not cut_chiral_a) and float(np.linalg.norm(self.A_fast)) > 1e-8:
            q_a = self.A_fast @ pkt
            n_a, f_a = _phys_sat(self.Z.T @ q_a, f_sat)
        else:
            n_a, f_a = 0.0, np.zeros(self.dim, dtype=np.float64)

        # Channel 4: Continuous leaky right-context echo field `0.72 * R_fast[u] + 0.28 * (R_fast^T pkt)` (ZERO pair counts!)
        if (not cut_context_r) and float(np.linalg.norm(self.R_fast)) > 1e-8:
            r_field = 0.72 * self.R_fast[u] + 0.28 * (self.R_fast.T @ pkt)
            n_r, f_r = _phys_sat(r_field, f_sat)
        else:
            n_r, f_r = 0.0, np.zeros(self.dim, dtype=np.float64)

        # Channel 5: Living cavity trajectory oscillator field `U_fast psi_t` (weighted by M_fast & psi amplitude!)
        psi_norm = float(np.linalg.norm(self.psi))
        if (not cut_cavity_psi) and psi_norm > 1e-8 and m_norm > 1e-8:
            n_psi, f_psi = _phys_sat((m_norm / (m_norm + m_sat)) * (self.U_fast @ self.psi), f_sat)
        else:
            n_psi, f_psi = 0.0, np.zeros(self.dim, dtype=np.float64)

        # Channel 3: Conserved living symmetric semantic bond resonance `Z^T (K_fast (Z f_seed))`
        f_seed = (
            float(cfg.w_transport_u) * f_u
            + float(cfg.w_chiral_a) * f_a
            + float(cfg.w_context_r) * f_r
            + float(cfg.w_cavity_psi) * f_psi
        )
        seed_norm = float(np.linalg.norm(f_seed))
        if (not cut_symmetric_k) and seed_norm > 1e-8 and float(np.linalg.norm(self.K_fast)) > 1e-8:
            k_target_act = np.maximum(self.Z @ f_seed, 0.0)
            n_k, f_k = _phys_sat(self.Z.T @ (self.K_fast @ k_target_act), f_sat)
        else:
            n_k, f_k = 0.0, np.zeros(self.dim, dtype=np.float64)

        # ONE single unified resonant target field vector F_t in R^D (physically bounded — zero 1000x shouting!)
        field_vec = (
            float(cfg.w_transport_u) * f_u
            + float(cfg.w_chiral_a) * f_a
            + float(cfg.w_symmetric_k) * f_k
            + float(cfg.w_context_r) * f_r
            + float(cfg.w_cavity_psi) * f_psi
        )
        _, f_norm, f_hat = fp_dot_norm(field_vec)
        # Physical amplitude scaling: faded fields naturally relax to uniform Boltzmann distribution!
        eff_beta = float(cfg.readout_beta) * (f_norm / (f_norm + 0.85)) if f_norm > _EPS else 0.0
        probs_arr, energies_arr = fp_gibbs_field_readout(self.Z, f_hat if f_norm > _EPS else field_vec, beta=eff_beta)

        probs = {self._opaque_to_external[self.tokens[i]]: float(probs_arr[i]) for i in range(v)}
        energies = {self._opaque_to_external[self.tokens[i]]: float(energies_arr[i]) for i in range(v)}
        top_idx = min(range(v), key=lambda i: (-float(probs_arr[i]), self._opaque_to_external[self.tokens[i]]))
        top_ext = self._opaque_to_external[self.tokens[top_idx]]

        _require(self.state_digest() == dig_before, "predict_pre_reveal mutated substrate!")
        return PureGeometricReadout(
            probs_by_token=probs,
            energies_by_token=energies,
            top_token=top_ext,
            field_norm=float(f_norm),
            channel_norms={
                "transport_u": float(n_u),
                "chiral_a": float(n_a),
                "symmetric_k": float(n_k),
                "context_r": float(n_r),
                "cavity_psi": float(n_psi),
            },
            target_label_accessed=False,
        )

    def probe_order_handedness_clone(
        self,
        token_a: str | int,
        token_b: str | int,
        pivot_token: str | int,
        *,
        dt: float = 0.1,
        n_free_steps: int = 3,
    ) -> float:
        """
        `0`-bit read-only disposable-clone Betti-Onsager chiral handedness probe via Primitive 7
        (`fp_clone_betti_onsager_probe`), querying directional order purely from `(Z, K_fast, A_fast)`.
        """
        dig_before = self.state_digest()
        oa = self._external_to_opaque.get(str(token_a))
        ob = self._external_to_opaque.get(str(token_b))
        ov = self._external_to_opaque.get(str(pivot_token))
        if oa is None or ob is None or ov is None:
            return 0.0
        score = fp_clone_betti_onsager_probe(
            self.Z,
            self.K_fast,
            self.A_fast,
            self.Z[self.tok2idx[oa]],
            self.Z[self.tok2idx[ob]],
            self.Z[self.tok2idx[ov]],
            dt=dt,
            n_free_steps=n_free_steps,
        )
        _require(self.state_digest() == dig_before, "probe_order_handedness_clone mutated substrate!")
        return float(score)

    def export_u6_sparse_drives(self, max_edges: int = 6) -> list[tuple[int, int, float, float]]:
        """
        Native hook compatible with `LiveCompiledU6OrganismSession._extract_blank_slate_ear_sparse_drives()`:
        exports bounded active `(u_ext, v_ext, align, torque)` drives strictly from living `(K_fast, A_fast)`
        (ZERO `W_dir`, ZERO pair-count tables!).
        """
        cap = _check_int(max_edges, "max_edges", lo=1, hi=64)
        v = self.vocab_size
        if v < 2:
            return []
        cands: list[tuple[float, int, int, float, float]] = []
        for i in range(v):
            for j in range(i + 1, v):
                k_ij = float(self.K_fast[i, j])
                a_ij = float(self.A_fast[j, i])  # positive => i -> j
                act = k_ij + abs(a_ij)
                if act <= _EPS:
                    continue
                try:
                    u_ext = int(self._opaque_to_external[self.tokens[i]])
                    v_ext = int(self._opaque_to_external[self.tokens[j]])
                except (TypeError, ValueError, KeyError):
                    continue
                if u_ext == v_ext:
                    continue
                al = max(0.10, min(0.95, 0.35 + 0.55 * math.tanh(0.6 * act)))
                tq = max(-0.90, min(0.90, math.tanh(0.8 * a_ij)))
                cands.append((act, u_ext, v_ext, al, tq))
        cands.sort(key=lambda r: (-r[0], r[1], r[2]))
        return [(u, w, al, tq) for (_, u, w, al, tq) in cands[:cap]]

    def same_birth_receipt(self) -> dict[str, Any]:
        """Emit an `O(D)` + `det(Q) = -1` invariant same-birth receipt ready for Phase 8.2B / Phase 9."""
        n_b = len(self._birth_vectors)
        if n_b > 0:
            z_b = np.stack(self._birth_vectors, axis=0)
            norms_ok = bool(np.all(np.abs(np.linalg.norm(z_b, axis=1) - 1.0) <= 1e-10))
            gram = z_b @ z_b.T
            gram_q = [[int(round(float(x) * 1e11)) for x in row] for row in gram]
            birth_gram_sha = _canonical_json_sha256(gram_q)
            birth_z_sha = _sha256_bytes(np.ascontiguousarray(z_b, dtype=np.float64).tobytes())
        else:
            norms_ok = True
            birth_gram_sha = _canonical_json_sha256([])
            birth_z_sha = _sha256_bytes(b"")
        core = {
            "schema": "cartan.phase9.pure_geometric.same_birth_receipt.v1",
            "initial_vocab_size": 0,
            "zero_frozen_priors": True,
            "zero_pair_count_tables": True,
            "dim": int(self.dim),
            "birth_seed": int(self._birth_seed),
            "opaque_salt_seed": int(self._opaque_salt_seed),
            "birth_count": int(n_b),
            "all_birth_vectors_unit_norm": bool(norms_ok),
            "birth_order_opaque_sha256": _canonical_json_sha256(self._birth_order_records),
            "birth_gram_sha256": birth_gram_sha,
            "birth_z_sha256": birth_z_sha,
        }
        return {**core, "birth_receipt_sha256": _canonical_json_sha256(core)}


# ---------------------------------------------------------------------------
# Gate A: Automated AST + Live Runtime State Purity Auditor (Zero Count Crutches!)
# ---------------------------------------------------------------------------

_FORBIDDEN_IMPORTS: frozenset[str] = frozenset({"scipy", "torch", "sklearn", "tensorflow", "jax", "keras", "pickle"})
_FORBIDDEN_COUNT_IDENTIFIERS: frozenset[str] = frozenset(
    {
        "W_dir",
        "uni_cnt",
        "bi_cnt",
        "tri_cnt",
        "quad_cnt",
        "online_manifold_edge_counts",
        "pair_counts",
        "edge_counts",
        "ngram_counts",
        "cusps_1",
        "cusps_2",
        "cusps_3",
        "Counter",
        "defaultdict",
        "bincount",
    }
)


def audit_pure_geometric_substrate_purity(
    substrate: Optional[PureGeometricZeroNNSubstrate] = None,
    *,
    source_path: Optional[Path] = None,
) -> dict[str, Any]:
    """
    Gate A automated AST + live-instance purity verification proving:
      1. Zero forbidden imports (`scipy`, ML/DL, `pickle`), zero bare `assert` statements.
      2. Zero count-table identifiers (`W_dir`, `bi_cnt`, `tri_cnt`, `Counter`, `bincount`, etc.)
         anywhere in executable AST nodes (outside this allowlist definition itself).
      3. On any live `PureGeometricZeroNNSubstrate` instance, zero dict-of-tuple or dict-of-int/float
         count maps exist on `vars(substrate)` (only `tok2idx` / opaque symbol maps!).
    """
    src_p = Path(__file__).resolve() if source_path is None else Path(source_path).resolve()
    src = src_p.read_text(encoding="utf-8")
    tree = ast.parse(src)

    assert_lines = [n.lineno for n in ast.walk(tree) if isinstance(n, ast.Assert)]
    bad_imports: list[str] = []
    bad_idents: list[tuple[int, str]] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                root = alias.name.split(".")[0]
                if root in _FORBIDDEN_IMPORTS:
                    bad_imports.append(root)
        elif isinstance(node, ast.ImportFrom) and node.module:
            root = node.module.split(".")[0]
            if root in _FORBIDDEN_IMPORTS:
                bad_imports.append(root)
            for alias in node.names:
                if alias.name in _FORBIDDEN_COUNT_IDENTIFIERS:
                    bad_idents.append((node.lineno, alias.name))
        elif isinstance(node, ast.Name) and node.id in _FORBIDDEN_COUNT_IDENTIFIERS:
            bad_idents.append((node.lineno, node.id))
        elif isinstance(node, ast.Attribute) and node.attr in _FORBIDDEN_COUNT_IDENTIFIERS:
            bad_idents.append((node.lineno, node.attr))

    live_state_violations: list[str] = []
    allowed_symbol_dicts = {"tok2idx", "_external_to_opaque", "_opaque_to_external"}
    if substrate is not None:
        for attr_name, val in vars(substrate).items():
            if attr_name in _FORBIDDEN_COUNT_IDENTIFIERS:
                live_state_violations.append(f"forbidden_attr:{attr_name}")
            if isinstance(val, dict) and attr_name not in allowed_symbol_dicts:
                live_state_violations.append(f"unexpected_dict_attr:{attr_name}")
            if isinstance(val, dict):
                for k in val.keys():
                    if isinstance(k, tuple):
                        live_state_violations.append(f"tuple_keyed_dict:{attr_name}")
                        break

    passed = (not assert_lines) and (not bad_imports) and (not bad_idents) and (not live_state_violations)
    return {
        "purity_gate_a_passed": bool(passed),
        "bare_assert_lines": assert_lines,
        "forbidden_imports": sorted(set(bad_imports)),
        "forbidden_count_identifiers": bad_idents,
        "live_state_violations": live_state_violations,
        "rust_u7_primitives_count": len(RUST_U7_FP_KERNEL_SPEC["minimal_rust_fp_primitives"]),
    }
