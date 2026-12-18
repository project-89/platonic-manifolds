"""
Phase 9B Layer 1 — Living Non-Abelian Matter (+) Gauge ZeroNN Substrate
(`zero_nn.living_nonabelian_gauge_substrate`).

Core Philosophy:
  "No AI, No Neural Networks — All Physics, Math & Geometry — Always a Living Lattice
   (dK_mat/dt != 0, dK_gauge/dt != 0, dA/dt != 0, dH/dt != 0, dU/dt != 0)."
  "ZERO pair-count tables, ZERO n-gram lookup dicts, ZERO backpropagation, ZERO SGD,
   ZERO hardcoded token roles, ZERO frozen corpus priors!"

What Layer 1 Adds on Top of Locked Phase 9 (`zero_nn.pure_geometric_substrate`):
  1. **Living Centered Hankel / Gauge Operator Fiber (`H_fast, H_slow, H_sem in R^{V x D x D}`):**
       - Every token `i` born from blank slate (`V = 0`) maintains continuous fast/slow/semantic
         centered Hankel cross-covariance moments `(C_i, mu_out_i, mu_in_i, w_i)` yielding:
           `H_i = w_i * (C_i / w_i - mu_out_i (mu_in_i)^T)`
         which algebraically annihilates constant/uncorrelated rank-1 neighbors (`Cov(const, X) = 0`)
         while recovering exact orthogonal non-Abelian transformations `U_i = Polar_{O(D)}(H_pool_i + reg I)`.
       - Purely from continuous centered Hankel effective rank `PR(H_sem_i)` and norm `||H_sem_i||_F`
         (100% `O(D)` + `det(Q) = -1` invariant, ZERO hardcoded roles!), the organism spontaneously
         separates **Matter tokens** (`PR ~ 0..1`, `gamma_i -> 0`, seeding holonomy state `h_t`)
         from **Gauge / Routing operators** (`PR > 1.5`, `gamma_i -> 1`, parallel-transporting
         `h_t <- U_i @ h_{t-1}`)!
  2. **Conserved Zero-Sum Gauge `CliffordCLR` (`K_gauge_fast, K_gauge_slow`, `sum Delta K_gauge == 0`):**
       - Tokens whose continuous `D x D` operator actions resonate under the Module 25 Gauge Gram
         `G^gauge_{ij} = <H_sem_i, H_sem_j>_F / (||H_sem_i||_F ||H_sem_j||_F)` grow conserved zero-sum
         Gauge `CliffordCLR` bonds (`R-V2`), pooling operator evidence seamlessly across opaque synonyms
         even when two operator synonyms have 100% identical marginal left/right `(L, R)` contexts!
  3. **Zero-Backprop Isometric Inverse Parallel-Transport Plasticity (Wave 12 Thm 4a Alive!):**
       - Because every gauge operator `U_k in O(D)` is orthogonal (`U_k^{-1} = U_k^T`), an arriving
         matter state `z_t` pulls back isometrically across a short fixed-depth continuous delay line
         (`y_{k-1} = U_k^T y_k`) with ZERO autograd, ZERO chain-rule derivatives, and ZERO token-ID
         n-gram buffers — enabling **zero-shot multi-word non-Abelian composition**
         (`U_B U_A z_s != U_A U_B z_s`) AND **surprise-gated two-way reversal plasticity**!
  4. **Disposable-Clone Non-Abelian Holonomy Commutator Probe (`0`-Bit Parent Mutation):**
       - Extends `RUST_U7_FP_KERNEL_SPEC` cleanly with Primitives 9 & 10
         (`fp_gauge_centered_hankel_step`, `fp_clone_holonomy_commutator_probe`), measuring external
         path-order curvature `||U_B U_A q - U_A U_B q||_2` and antisymmetric handedness on disposable
         clones with exact `O(D)` + improper-reflection (`det(Q) = -1`) invariance.
  5. **Matched Scientific Controls Built Directly Into Physics:**
       - `frozen_body=True`: freezes ALL living dynamics (`dK_mat = dK_gauge = dA = dH = dU = 0`).
       - `single_global_u_only=True`: Phase 9 single-transport control (disables per-token non-Abelian fiber).
       - `commuting_abelian_mode=True`: projects ALL living gauge operators onto a shared commuting
         maximal torus `Q_ab^T SO(2)^{floor(D/2)} Q_ab` (`||[U_a, U_b]||_F <= 1e-13`, pure NumPy, ZERO `scipy`!).

Runtime Purity:
  - Python stdlib + NumPy ONLY (ZERO `scipy`, ZERO ML/DL, ZERO `pickle`, ZERO bare `assert`).
  - Identical deterministic behavior under `python3` and `python3 -O` (`workers=1`).
"""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
import math
from pathlib import Path
from typing import Any, Mapping, Optional, Sequence

import numpy as np

from zero_nn.pure_geometric_substrate import (
    RUST_U7_FP_KERNEL_SPEC,
    _canonical_json_sha256,
    _check_bool,
    _check_float,
    _check_int,
    _check_orth,
    _require,
    _sha256_bytes,
    audit_pure_geometric_substrate_purity,
    fp_clone_betti_onsager_probe,
    fp_clr_zerosum_step,
    fp_dot_norm,
    fp_gibbs_field_readout,
    fp_polar_orth_project,
    fp_sherman_morrison_burg,
    fp_sphere_exp_retract,
)

__all__ = [
    "RUST_U7_LAYER1_GAUGE_SPEC",
    "LivingNonAbelianGaugeConfig",
    "LivingNonAbelianReadout",
    "fp_gauge_centered_hankel_step",
    "fp_abelian_torus_project",
    "fp_clone_holonomy_commutator_probe",
    "LivingNonAbelianGaugeSubstrate",
    "audit_living_nonabelian_gauge_purity",
]

_EPS: float = 1e-12

RUST_U7_LAYER1_GAUGE_SPEC: dict[str, Any] = {
    "schema": "cartan.phase9b.layer1_nonabelian_gauge_fp_kernel_spec.v1",
    "extends": RUST_U7_FP_KERNEL_SPEC["schema"],
    "count_tables_permitted": False,
    "base_primitives_count": len(RUST_U7_FP_KERNEL_SPEC["minimal_rust_fp_primitives"]),
    "layer1_primitives": [
        {
            "id": 9,
            "python_ref": "fp_gauge_centered_hankel_step",
            "rust_fn": (
                "fp_gauge_centered_hankel_step(c_mat: &mut [f64], mu_o: &mut [f64], mu_i: &mut [f64], "
                "w_ema: &mut f64, y: &[f64], h: &[f64], alpha: f64, h_out: &mut [f64]) -> (f64, f64)"
            ),
            "lean_invariants": [
                "O(D) & det(Q)=-1 covariance H -> Q H Q^T",
                "exact rank-1 constant annihilation Cov(const, X) = 0",
                "O(D) & det(Q)=-1 invariant PR(H) and ||H||_F (Module 25 Thm 3/4)",
            ],
        },
        {
            "id": 10,
            "python_ref": "fp_clone_holonomy_commutator_probe",
            "rust_fn": (
                "fp_clone_holonomy_commutator_probe(u_a: &[f64], u_b: &[f64], q_state: &[f64], "
                "q_ref: &[f64]) -> (f64, f64)"
            ),
            "lean_invariants": [
                "0-bit parent immutability",
                "exact u_a <-> u_b antisymmetry on signed holonomy",
                "exact zero curvature on commuting torus [U_a, U_b] = 0",
                "O(D) & det(Q)=-1 invariance",
            ],
        },
    ],
}


# ---------------------------------------------------------------------------
# Layer 1 Minimal `no_std`-Compatible Floating-Point Kernel Primitives (9 & 10)
# ---------------------------------------------------------------------------


def fp_gauge_centered_hankel_step(
    c_mat: np.ndarray,
    mu_out: np.ndarray,
    mu_in: np.ndarray,
    w_ema: float,
    y_vec: np.ndarray,
    h_vec: np.ndarray,
    *,
    alpha: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, float, np.ndarray, float, float]:
    """
    Primitive 9 (`fp_gauge_centered_hankel_step`): continuous bias-corrected centered Hankel
    cross-covariance update (`O(D^2)` work, ZERO integer counts, ZERO lookup tables!):
      `C <- (1 - alpha) C + alpha (y h^T)`
      `mu_out <- (1 - alpha) mu_out + alpha y`
      `mu_in  <- (1 - alpha) mu_in  + alpha h`
      `w <- (1 - alpha) w + alpha`
      `H = w * (C / w - (mu_out / w) (mu_in / w)^T)`
    Returns `(C_new, mu_out_new, mu_in_new, w_new, H_centered, frob_norm, pr_rank)`.
    Exact `O(D)` + improper-reflection (`det(Q) = -1`) covariance: `H' = Q H Q^T`!
    """
    a = max(0.0, min(1.0, float(alpha)))
    c_old = np.asarray(c_mat, dtype=np.float64)
    mo_old = np.asarray(mu_out, dtype=np.float64).reshape(-1)
    mi_old = np.asarray(mu_in, dtype=np.float64).reshape(-1)
    y = np.asarray(y_vec, dtype=np.float64).reshape(-1)
    h = np.asarray(h_vec, dtype=np.float64).reshape(-1)

    one_m = 1.0 - a
    c_new = one_m * c_old + a * np.outer(y, h)
    mo_new = one_m * mo_old + a * y
    mi_new = one_m * mi_old + a * h
    w_new = one_m * float(w_ema) + a

    h_mat, frob, pr = _centered_hankel_observables(c_new, mo_new, mi_new, w_new)
    return (
        np.ascontiguousarray(c_new, dtype=np.float64),
        np.ascontiguousarray(mo_new, dtype=np.float64),
        np.ascontiguousarray(mi_new, dtype=np.float64),
        float(w_new),
        h_mat,
        frob,
        pr,
    )


def _centered_hankel_observables(
    c_mat: np.ndarray,
    mu_out: np.ndarray,
    mu_in: np.ndarray,
    w_ema: float,
) -> tuple[np.ndarray, float, float]:
    """Compute centered Hankel matrix `H`, Frobenius norm `||H||_F`, and Participation Ratio `PR(H)`."""
    w = float(w_ema)
    d = int(c_mat.shape[0])
    if w <= 1e-10:
        return np.zeros((d, d), dtype=np.float64), 0.0, 0.0
    inv_w = 1.0 / w
    h_mat = c_mat - inv_w * np.outer(mu_out, mu_in)
    gram = h_mat.T @ h_mat
    tr_g = float(np.trace(gram))
    if tr_g <= 1e-24:
        return np.ascontiguousarray(h_mat, dtype=np.float64), 0.0, 0.0
    frob = math.sqrt(max(tr_g, 0.0))
    sq_gram = float(np.sum(gram * gram))
    pr = (tr_g * tr_g) / max(sq_gram, 1e-30)
    return np.ascontiguousarray(h_mat, dtype=np.float64), float(frob), float(pr)


def fp_abelian_torus_project(
    m_mat: np.ndarray,
    q_torus_basis: np.ndarray,
    *,
    reg: float = 1e-3,
) -> np.ndarray:
    """
    Pure-NumPy (ZERO `scipy`!) closed-form projection onto a shared commuting maximal torus
    `Q_ab^T SO(2)^{floor(D/2)} Q_ab` maximizing `Tr(U^T (M + reg I))`.
    Any two operators projected using the same `q_torus_basis` satisfy `||[U_a, U_b]||_F <= 1e-13`!
    """
    m = np.asarray(m_mat, dtype=np.float64)
    q = np.asarray(q_torus_basis, dtype=np.float64)
    d = int(m.shape[0])
    m_reg = m + float(reg) * np.eye(d, dtype=np.float64)
    mq = q @ m_reg @ q.T
    d_blk = np.eye(d, dtype=np.float64)
    for j in range(0, d - 1, 2):
        a = float(mq[j, j] + mq[j + 1, j + 1])
        b = float(mq[j, j + 1] - mq[j + 1, j])
        nrm = math.hypot(a, b)
        if nrm <= _EPS:
            c_v, s_v = 1.0, 0.0
        else:
            c_v, s_v = a / nrm, b / nrm
        d_blk[j, j] = c_v
        d_blk[j, j + 1] = s_v
        d_blk[j + 1, j] = -s_v
        d_blk[j + 1, j + 1] = c_v
    return np.ascontiguousarray(q.T @ d_blk @ q, dtype=np.float64)


def fp_clone_holonomy_commutator_probe(
    u_a: np.ndarray,
    u_b: np.ndarray,
    q_state: np.ndarray,
    q_ref: Optional[np.ndarray] = None,
) -> tuple[float, float]:
    """
    Primitive 10 (`fp_clone_holonomy_commutator_probe`): `0`-bit read-only disposable-clone
    non-Abelian path-order holonomy probe!
      - Applies both opposite perturbation paths on `S^{D-1}`:
          `h_ab = U_b @ (U_a @ q_state)`  (order `A` then `B`)
          `h_ba = U_a @ (U_b @ q_state)`  (order `B` then `A`)
      - Returns `(commutator_displacement, signed_handedness)` where:
          `commutator_displacement = ||h_ab - h_ba||_2 >= 0` (exact `0.0` on any commuting torus!),
          `signed_handedness = <q_ref_unit, h_ab - h_ba>` (exact antisymmetry under `A <-> B`!).
      - Exact `O(D)` + improper-reflection (`det(Q) = -1`) invariance!
    """
    ua = np.asarray(u_a, dtype=np.float64)
    ub = np.asarray(u_b, dtype=np.float64)
    _, n_s, qs = fp_dot_norm(q_state)
    if n_s <= _EPS:
        return 0.0, 0.0
    h_ab = ub @ (ua @ qs)
    h_ba = ua @ (ub @ qs)
    diff = h_ab - h_ba
    disp = float(np.linalg.norm(diff))
    if q_ref is None:
        return disp, 0.0
    _, n_r, qr = fp_dot_norm(q_ref)
    if n_r <= _EPS:
        return disp, 0.0
    return disp, float(np.dot(qr, diff))


# ---------------------------------------------------------------------------
# Layer 1 Configuration & Readout Dataclasses
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class LivingNonAbelianGaugeConfig:
    """Configuration for Layer 1 Living Non-Abelian Matter (+) Gauge ZeroNN Substrate."""

    dim: int = 16
    # Matter sector 2-hop continuous echoes & conserved CliffordCLR
    lambda_ctx_sem: float = 0.25
    lambda_ctx_fast: float = 0.50
    lambda_ctx_slow: float = 0.05
    k_mat_init_budget_per_node: float = 1.2
    eta_k_mat: float = 0.70
    r_coord_mat: float = 4.0
    k_cap_mat: float = 2.5
    dt_settle: float = 0.12
    settle_steps_per_step: int = 2
    sleep_settle_steps: int = 8
    alpha_burg: float = 0.20
    beta_burg_repel: float = 0.55
    gamma_anchor_silence: float = 0.45
    # Matter chiral A & global 1-hop transport M
    eta_a_fast: float = 0.40
    gamma_a_fast: float = 0.12
    gamma_a_slow: float = 0.004
    eta_m_fast: float = 0.45
    gamma_m_fast: float = 0.12
    gamma_m_slow: float = 0.004
    gamma_r_fast: float = 0.12
    gamma_r_slow: float = 0.004
    # Layer 1 Living Non-Abelian Gauge Fiber (Centered Hankel + Conserved Gauge CliffordCLR)
    max_backtransport_depth: int = 3
    lambda_h_sem: float = 0.10
    lambda_h_fast: float = 0.18
    lambda_h_slow: float = 0.022
    gamma_h_fast: float = 0.10
    gamma_h_slow: float = 0.002
    k_gauge_init_budget_per_node: float = 1.0
    eta_k_gauge: float = 1.50
    r_coord_gauge: float = 14.0
    k_cap_gauge: float = 2.5
    gauge_pool_strength: float = 6.0
    gauge_polar_reg: float = 0.008
    gauge_pr_threshold: float = 1.40
    gauge_pr_width: float = 0.45
    gauge_norm_threshold: float = 0.16
    gauge_norm_width: float = 0.09
    gauge_bootstrap_mix: float = 0.55
    gauge_arousal_decay: float = 0.94
    # Surprise-gated two-way Fast <-> Slow exchange:
    # Mature slow backbone (~200-tick time constant) sustains 50-tick silence cleanly while
    # creating true lock-in if ungated during a sudden mid-stream algebra reversal!
    alpha_f2s: float = 0.16
    alpha_s2f: float = 0.28
    alpha_gauge_f2s: float = 0.0045
    alpha_gauge_s2f: float = 0.16
    surprise_half_scale: float = 0.14
    surprise_attenuation_power: float = 5.0
    use_surprise_gate_on_s2f: bool = True
    # Strike Depression resource dynamics & cavity
    strike_depletion_u: float = 0.30
    strike_recovery_rate: float = 0.08
    strike_resource_floor: float = 0.20
    cavity_decay: float = 0.55
    # Single unified Hamiltonian field weights (all physically saturated in R^D!)
    packet_temp: float = 8.0
    gauge_write_packet_temp: float = 14.0
    w_holo_gauge: float = 2.40
    w_transport_u: float = 0.70
    w_chiral_a: float = 0.75
    w_symmetric_k: float = 0.85
    w_context_r: float = 0.85
    w_cavity_psi: float = 0.70
    field_sat_scale: float = 0.20
    transport_sat_scale: float = 0.25
    holo_sat_scale: float = 0.18
    readout_beta: float = 6.0
    # Matched scientific controls (Gate B falsification!)
    frozen_body: bool = False
    single_global_u_only: bool = False
    commuting_abelian_mode: bool = False
    use_two_hop_settling: bool = True
    use_burg_dispersion: bool = True

    def __post_init__(self) -> None:
        _check_int(self.dim, "dim", lo=4, hi=128)
        _check_int(self.max_backtransport_depth, "max_backtransport_depth", lo=1, hi=8)
        _check_float(self.lambda_ctx_sem, "lambda_ctx_sem", lo=1e-4, hi=1.0)
        _check_float(self.lambda_ctx_fast, "lambda_ctx_fast", lo=1e-4, hi=1.0)
        _check_float(self.lambda_ctx_slow, "lambda_ctx_slow", lo=1e-4, hi=1.0)
        _check_float(self.k_mat_init_budget_per_node, "k_mat_init_budget_per_node", lo=0.0, hi=10.0)
        _check_float(self.eta_k_mat, "eta_k_mat", lo=0.0, hi=5.0)
        _check_float(self.r_coord_mat, "r_coord_mat", lo=0.5, hi=100.0)
        _check_float(self.k_cap_mat, "k_cap_mat", lo=0.1, hi=20.0)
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
        _check_float(self.lambda_h_sem, "lambda_h_sem", lo=1e-4, hi=1.0)
        _check_float(self.lambda_h_fast, "lambda_h_fast", lo=1e-4, hi=1.0)
        _check_float(self.lambda_h_slow, "lambda_h_slow", lo=1e-4, hi=1.0)
        _check_float(self.gamma_h_fast, "gamma_h_fast", lo=0.0, hi=0.95)
        _check_float(self.gamma_h_slow, "gamma_h_slow", lo=0.0, hi=0.5)
        _check_float(self.k_gauge_init_budget_per_node, "k_gauge_init_budget_per_node", lo=0.0, hi=10.0)
        _check_float(self.eta_k_gauge, "eta_k_gauge", lo=0.0, hi=5.0)
        _check_float(self.r_coord_gauge, "r_coord_gauge", lo=0.5, hi=100.0)
        _check_float(self.k_cap_gauge, "k_cap_gauge", lo=0.1, hi=20.0)
        _check_float(self.gauge_pool_strength, "gauge_pool_strength", lo=0.0, hi=20.0)
        _check_float(self.gauge_polar_reg, "gauge_polar_reg", lo=1e-6, hi=1.0)
        _check_float(self.gauge_pr_threshold, "gauge_pr_threshold", lo=0.5, hi=32.0)
        _check_float(self.gauge_pr_width, "gauge_pr_width", lo=0.05, hi=16.0)
        _check_float(self.gauge_norm_threshold, "gauge_norm_threshold", lo=1e-4, hi=5.0)
        _check_float(self.gauge_norm_width, "gauge_norm_width", lo=1e-4, hi=5.0)
        _check_float(self.gauge_bootstrap_mix, "gauge_bootstrap_mix", lo=0.0, hi=1.0)
        _check_float(self.gauge_arousal_decay, "gauge_arousal_decay", lo=0.0, hi=0.999)
        _check_float(self.alpha_f2s, "alpha_f2s", lo=0.0, hi=1.0)
        _check_float(self.alpha_s2f, "alpha_s2f", lo=0.0, hi=1.0)
        _check_float(self.alpha_gauge_f2s, "alpha_gauge_f2s", lo=0.0, hi=1.0)
        _check_float(self.alpha_gauge_s2f, "alpha_gauge_s2f", lo=0.0, hi=1.0)
        _check_float(self.surprise_half_scale, "surprise_half_scale", lo=1e-4, hi=20.0)
        _check_float(self.surprise_attenuation_power, "surprise_attenuation_power", lo=0.5, hi=10.0)
        _check_bool(self.use_surprise_gate_on_s2f, "use_surprise_gate_on_s2f")
        _check_float(self.strike_depletion_u, "strike_depletion_u", lo=0.0, hi=0.95)
        _check_float(self.strike_recovery_rate, "strike_recovery_rate", lo=0.0, hi=1.0)
        _check_float(self.strike_resource_floor, "strike_resource_floor", lo=0.01, hi=1.0)
        _check_float(self.cavity_decay, "cavity_decay", lo=0.0, hi=0.999)
        _check_float(self.packet_temp, "packet_temp", lo=0.1, hi=40.0)
        _check_float(self.gauge_write_packet_temp, "gauge_write_packet_temp", lo=0.1, hi=60.0)
        _check_float(self.w_holo_gauge, "w_holo_gauge", lo=0.0, hi=10.0)
        _check_float(self.w_transport_u, "w_transport_u", lo=0.0, hi=10.0)
        _check_float(self.w_chiral_a, "w_chiral_a", lo=0.0, hi=10.0)
        _check_float(self.w_symmetric_k, "w_symmetric_k", lo=0.0, hi=10.0)
        _check_float(self.w_context_r, "w_context_r", lo=0.0, hi=10.0)
        _check_float(self.w_cavity_psi, "w_cavity_psi", lo=0.0, hi=10.0)
        _check_float(self.field_sat_scale, "field_sat_scale", lo=1e-4, hi=10.0)
        _check_float(self.transport_sat_scale, "transport_sat_scale", lo=1e-4, hi=10.0)
        _check_float(self.holo_sat_scale, "holo_sat_scale", lo=1e-4, hi=10.0)
        _check_float(self.readout_beta, "readout_beta", lo=0.1, hi=50.0)
        _check_bool(self.frozen_body, "frozen_body")
        _check_bool(self.single_global_u_only, "single_global_u_only")
        _check_bool(self.commuting_abelian_mode, "commuting_abelian_mode")
        _check_bool(self.use_two_hop_settling, "use_two_hop_settling")
        _check_bool(self.use_burg_dispersion, "use_burg_dispersion")


@dataclass(frozen=True)
class LivingNonAbelianReadout:
    """Pre-reveal Boltzmann readout from the unified Matter (+) Non-Abelian Gauge field."""

    probs_by_token: dict[str, float]
    energies_by_token: dict[str, float]
    top_token: Optional[str]
    field_norm: float
    channel_norms: dict[str, float]
    holo_strength: float
    target_label_accessed: bool = False


# ---------------------------------------------------------------------------
# Layer 1 Living Non-Abelian Matter (+) Gauge ZeroNN Substrate (`V = 0` Birth!)
# ---------------------------------------------------------------------------


class LivingNonAbelianGaugeSubstrate:
    """
    Phase 9B Layer 1 Pure Continuous Geometric Matter (+) Non-Abelian Gauge Organism:
      - Boots strictly empty (`V = 0`, isotropic `Q_frame`-covariant birth).
      - ZERO pair-count tables, ZERO n-gram lookup dicts, ZERO backpropagation, ZERO hardcoded roles!
      - Conserved zero-sum `CliffordCLR` on BOTH Matter (`sum Delta K_mat == 0`) AND Gauge
        (`sum Delta K_gauge == 0`) sectors!
      - Centered Hankel cross-covariance `H_i = Cov(y, h)` spontaneously discovers Matter vs. Gauge
        tokens (`PR(H_i)`), pools synonymous operators via `K_gauge`, learns non-commuting `U_i in O(D)`
        via isometric inverse parallel transport (`U^T y`), and predicts multi-word order holonomy!
    """

    def __init__(
        self,
        *,
        config: Optional[LivingNonAbelianGaugeConfig] = None,
        seed: int = 0,
        opaque_salt_seed: int = 91001,
    ) -> None:
        self.config = LivingNonAbelianGaugeConfig() if config is None else config
        self.dim: int = int(self.config.dim)
        self._birth_seed: int = _check_int(seed, "seed", lo=0, hi=2**31 - 1)
        self._opaque_salt_seed: int = _check_int(opaque_salt_seed, "opaque_salt_seed", lo=0, hi=2**31 - 1)
        self._birth_rng = np.random.default_rng(self._birth_seed)
        self._opaque_rng = np.random.default_rng(self._opaque_salt_seed)

        # Accumulated orthogonal frame Q_frame in O(D) (`det(Q) = +/-1` pathwise covariance!)
        self.Q_frame: np.ndarray = np.eye(self.dim, dtype=np.float64)
        # Fixed canonical torus basis (rotates covariantly with Q_frame when commuting_abelian_mode=True)
        q_raw = np.random.default_rng(self._birth_seed + 7919).standard_normal((self.dim, self.dim))
        q_tor, r_tor = np.linalg.qr(q_raw)
        signs = np.sign(np.diag(r_tor))
        signs = np.where(signs == 0.0, 1.0, signs)
        self.Q_torus: np.ndarray = np.ascontiguousarray(q_tor * signs[None, :], dtype=np.float64)

        # External <-> opaque symbol indexing ONLY (ZERO counts!)
        self.tokens: list[str] = []
        self.tok2idx: dict[str, int] = {}
        self._external_to_opaque: dict[str, str] = {}
        self._opaque_to_external: dict[str, str] = {}
        self._prev_idx: Optional[int] = None

        # Matter Sector continuous state tensors
        self.Z: np.ndarray = np.zeros((0, self.dim), dtype=np.float64)
        self.Z_anchor: np.ndarray = np.zeros((0, self.dim), dtype=np.float64)
        self.L_sem: np.ndarray = np.zeros((0, self.dim), dtype=np.float64)
        self.R_sem: np.ndarray = np.zeros((0, self.dim), dtype=np.float64)
        self.R_fast: np.ndarray = np.zeros((0, self.dim), dtype=np.float64)
        self.R_slow: np.ndarray = np.zeros((0, self.dim), dtype=np.float64)
        self.x_strike: np.ndarray = np.zeros((0,), dtype=np.float64)
        self.K_mat_fast: np.ndarray = np.zeros((0, 0), dtype=np.float64)
        self.K_mat_slow: np.ndarray = np.zeros((0, 0), dtype=np.float64)
        self.A_fast: np.ndarray = np.zeros((0, 0), dtype=np.float64)
        self.A_slow: np.ndarray = np.zeros((0, 0), dtype=np.float64)
        self.M_fast: np.ndarray = np.zeros((self.dim, self.dim), dtype=np.float64)
        self.M_slow: np.ndarray = np.zeros((self.dim, self.dim), dtype=np.float64)
        self.U_global_fast: np.ndarray = np.eye(self.dim, dtype=np.float64)
        self.U_global_slow: np.ndarray = np.eye(self.dim, dtype=np.float64)
        self.P_burg: np.ndarray = np.eye(self.dim, dtype=np.float64) / float(self.config.alpha_burg)
        self.psi: np.ndarray = np.zeros((self.dim,), dtype=np.float64)

        # Layer 1 Gauge Sector continuous centered-Hankel moments & conserved Gauge CliffordCLR
        self.C_sem: np.ndarray = np.zeros((0, self.dim, self.dim), dtype=np.float64)
        self.C_fast: np.ndarray = np.zeros((0, self.dim, self.dim), dtype=np.float64)
        self.C_slow: np.ndarray = np.zeros((0, self.dim, self.dim), dtype=np.float64)
        self.mu_out_sem: np.ndarray = np.zeros((0, self.dim), dtype=np.float64)
        self.mu_out_fast: np.ndarray = np.zeros((0, self.dim), dtype=np.float64)
        self.mu_out_slow: np.ndarray = np.zeros((0, self.dim), dtype=np.float64)
        self.mu_in_sem: np.ndarray = np.zeros((0, self.dim), dtype=np.float64)
        self.mu_in_fast: np.ndarray = np.zeros((0, self.dim), dtype=np.float64)
        self.mu_in_slow: np.ndarray = np.zeros((0, self.dim), dtype=np.float64)
        self.w_ema_sem: np.ndarray = np.zeros((0,), dtype=np.float64)
        self.w_ema_fast: np.ndarray = np.zeros((0,), dtype=np.float64)
        self.w_ema_slow: np.ndarray = np.zeros((0,), dtype=np.float64)
        self.K_gauge_fast: np.ndarray = np.zeros((0, 0), dtype=np.float64)
        self.K_gauge_slow: np.ndarray = np.zeros((0, 0), dtype=np.float64)
        self.U_eff: np.ndarray = np.zeros((0, self.dim, self.dim), dtype=np.float64)
        self.U_slow_eff: np.ndarray = np.zeros((0, self.dim, self.dim), dtype=np.float64)
        self.gamma_gauge: np.ndarray = np.zeros((0,), dtype=np.float64)
        self.h_frob_sem: np.ndarray = np.zeros((0,), dtype=np.float64)
        self.h_pr_sem: np.ndarray = np.zeros((0,), dtype=np.float64)

        # Continuous live episode holonomy trajectory & short fixed-depth delay line (max 3 steps!)
        self.h_holo: np.ndarray = np.zeros((self.dim,), dtype=np.float64)
        self.h_holo_slow: np.ndarray = np.zeros((self.dim,), dtype=np.float64)
        self.holo_strength: float = 0.0
        self.holo_fast_maturity: float = 0.0
        self.holo_slow_maturity: float = 0.0
        self._holo_has_op: bool = False
        self._delay_sites: list[int] = []
        self._delay_z: list[np.ndarray] = []
        self._delay_h_before: list[np.ndarray] = []
        self._delay_h_slow_before: list[np.ndarray] = []
        self._delay_u_fast: list[np.ndarray] = []
        self._delay_u_slow: list[np.ndarray] = []
        self._delay_matter_w: list[float] = []

        # Birth vectors for O(D)/det(Q)=-1-invariant same_birth_receipt()
        self._birth_vectors: list[np.ndarray] = []
        self._birth_order_records: list[tuple[int, str, str]] = []

        # Scalar diagnostics (ZERO count dicts!)
        self.total_external_steps: int = 0
        self.self_echo_clamped: int = 0
        self.last_contra_surprise: float = 0.0
        self.last_holo_surprise: float = 0.0
        self.gauge_arousal: float = 0.0
        self.last_s2f_gate: float = 1.0
        self.last_gauge_s2f_gate: float = 1.0
        self.max_k_mat_conservation_err: float = 0.0
        self.max_k_gauge_conservation_err: float = 0.0

    @property
    def vocab_size(self) -> int:
        return len(self.tokens)

    def state_digest(self) -> str:
        """Exact `0`-bit SHA-256 digest of all continuous Matter & Gauge tensors and registries."""
        h = hashlib.sha256()
        for arr in (
            self.Q_frame,
            self.Q_torus,
            self.Z,
            self.Z_anchor,
            self.L_sem,
            self.R_sem,
            self.R_fast,
            self.R_slow,
            self.x_strike,
            self.K_mat_fast,
            self.K_mat_slow,
            self.A_fast,
            self.A_slow,
            self.M_fast,
            self.M_slow,
            self.U_global_fast,
            self.U_global_slow,
            self.P_burg,
            self.psi,
            self.C_sem,
            self.C_fast,
            self.C_slow,
            self.mu_out_sem,
            self.mu_out_fast,
            self.mu_out_slow,
            self.mu_in_sem,
            self.mu_in_fast,
            self.mu_in_slow,
            self.w_ema_sem,
            self.w_ema_fast,
            self.w_ema_slow,
            self.K_gauge_fast,
            self.K_gauge_slow,
            self.U_eff,
            self.U_slow_eff,
            self.gamma_gauge,
            self.h_frob_sem,
            self.h_pr_sem,
            self.h_holo,
            self.h_holo_slow,
        ):
            h.update(np.ascontiguousarray(arr, dtype=np.float64).tobytes())
        for seq in (
            self._delay_z,
            self._delay_h_before,
            self._delay_h_slow_before,
            self._delay_u_fast,
            self._delay_u_slow,
        ):
            h.update(len(seq).to_bytes(4, "little"))
            for item in seq:
                h.update(np.ascontiguousarray(item, dtype=np.float64).tobytes())
        meta = {
            "tokens": self.tokens,
            "ext": sorted(self._external_to_opaque.items()),
            "prev": self._prev_idx,
            "steps": self.total_external_steps,
            "clamped": self.self_echo_clamped,
            "holo_strength": round(self.holo_strength, 14),
            "holo_fast_maturity": round(self.holo_fast_maturity, 14),
            "holo_slow_maturity": round(self.holo_slow_maturity, 14),
            "holo_has_op": bool(self._holo_has_op),
            "gauge_arousal": round(self.gauge_arousal, 14),
            "delay_sites": list(self._delay_sites),
            "delay_mw": [round(float(x), 14) for x in self._delay_matter_w],
        }
        h.update(json.dumps(meta, sort_keys=True, separators=(",", ":")).encode("utf-8"))
        return h.hexdigest()

    def snapshot(self) -> dict[str, Any]:
        """Exact `0`-bit host snapshot."""
        return {
            "Q_frame": self.Q_frame.copy(),
            "Q_torus": self.Q_torus.copy(),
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
            "K_mat_fast": self.K_mat_fast.copy(),
            "K_mat_slow": self.K_mat_slow.copy(),
            "A_fast": self.A_fast.copy(),
            "A_slow": self.A_slow.copy(),
            "M_fast": self.M_fast.copy(),
            "M_slow": self.M_slow.copy(),
            "U_global_fast": self.U_global_fast.copy(),
            "U_global_slow": self.U_global_slow.copy(),
            "P_burg": self.P_burg.copy(),
            "psi": self.psi.copy(),
            "C_sem": self.C_sem.copy(),
            "C_fast": self.C_fast.copy(),
            "C_slow": self.C_slow.copy(),
            "mu_out_sem": self.mu_out_sem.copy(),
            "mu_out_fast": self.mu_out_fast.copy(),
            "mu_out_slow": self.mu_out_slow.copy(),
            "mu_in_sem": self.mu_in_sem.copy(),
            "mu_in_fast": self.mu_in_fast.copy(),
            "mu_in_slow": self.mu_in_slow.copy(),
            "w_ema_sem": self.w_ema_sem.copy(),
            "w_ema_fast": self.w_ema_fast.copy(),
            "w_ema_slow": self.w_ema_slow.copy(),
            "K_gauge_fast": self.K_gauge_fast.copy(),
            "K_gauge_slow": self.K_gauge_slow.copy(),
            "U_eff": self.U_eff.copy(),
            "U_slow_eff": self.U_slow_eff.copy(),
            "gamma_gauge": self.gamma_gauge.copy(),
            "h_frob_sem": self.h_frob_sem.copy(),
            "h_pr_sem": self.h_pr_sem.copy(),
            "h_holo": self.h_holo.copy(),
            "h_holo_slow": self.h_holo_slow.copy(),
            "holo_strength": float(self.holo_strength),
            "holo_fast_maturity": float(self.holo_fast_maturity),
            "holo_slow_maturity": float(self.holo_slow_maturity),
            "holo_has_op": bool(self._holo_has_op),
            "delay_sites": list(self._delay_sites),
            "delay_z": [x.copy() for x in self._delay_z],
            "delay_h_before": [x.copy() for x in self._delay_h_before],
            "delay_h_slow_before": [x.copy() for x in self._delay_h_slow_before],
            "delay_u_fast": [x.copy() for x in self._delay_u_fast],
            "delay_u_slow": [x.copy() for x in self._delay_u_slow],
            "delay_matter_w": list(self._delay_matter_w),
            "birth_vectors": [v.copy() for v in self._birth_vectors],
            "birth_order_records": list(self._birth_order_records),
            "birth_rng_state": dict(self._birth_rng.bit_generator.state),
            "opaque_rng_state": dict(self._opaque_rng.bit_generator.state),
            "total_external_steps": int(self.total_external_steps),
            "self_echo_clamped": int(self.self_echo_clamped),
            "last_contra_surprise": float(self.last_contra_surprise),
            "last_holo_surprise": float(self.last_holo_surprise),
            "gauge_arousal": float(self.gauge_arousal),
            "last_s2f_gate": float(self.last_s2f_gate),
            "last_gauge_s2f_gate": float(self.last_gauge_s2f_gate),
            "max_k_mat_conservation_err": float(self.max_k_mat_conservation_err),
            "max_k_gauge_conservation_err": float(self.max_k_gauge_conservation_err),
        }

    def restore(self, snap: Mapping[str, Any]) -> None:
        """Exact `0`-bit restore from `snapshot()`."""
        self.Q_frame = snap["Q_frame"].copy()
        self.Q_torus = snap["Q_torus"].copy()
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
        self.K_mat_fast = snap["K_mat_fast"].copy()
        self.K_mat_slow = snap["K_mat_slow"].copy()
        self.A_fast = snap["A_fast"].copy()
        self.A_slow = snap["A_slow"].copy()
        self.M_fast = snap["M_fast"].copy()
        self.M_slow = snap["M_slow"].copy()
        self.U_global_fast = snap["U_global_fast"].copy()
        self.U_global_slow = snap["U_global_slow"].copy()
        self.P_burg = snap["P_burg"].copy()
        self.psi = snap["psi"].copy()
        self.C_sem = snap["C_sem"].copy()
        self.C_fast = snap["C_fast"].copy()
        self.C_slow = snap["C_slow"].copy()
        self.mu_out_sem = snap["mu_out_sem"].copy()
        self.mu_out_fast = snap["mu_out_fast"].copy()
        self.mu_out_slow = snap["mu_out_slow"].copy()
        self.mu_in_sem = snap["mu_in_sem"].copy()
        self.mu_in_fast = snap["mu_in_fast"].copy()
        self.mu_in_slow = snap["mu_in_slow"].copy()
        self.w_ema_sem = snap["w_ema_sem"].copy()
        self.w_ema_fast = snap["w_ema_fast"].copy()
        self.w_ema_slow = snap["w_ema_slow"].copy()
        self.K_gauge_fast = snap["K_gauge_fast"].copy()
        self.K_gauge_slow = snap["K_gauge_slow"].copy()
        self.U_eff = snap["U_eff"].copy()
        self.U_slow_eff = snap["U_slow_eff"].copy()
        self.gamma_gauge = snap["gamma_gauge"].copy()
        self.h_frob_sem = snap["h_frob_sem"].copy()
        self.h_pr_sem = snap["h_pr_sem"].copy()
        self.h_holo = snap["h_holo"].copy()
        self.h_holo_slow = snap["h_holo_slow"].copy()
        self.holo_strength = float(snap["holo_strength"])
        self.holo_fast_maturity = float(snap["holo_fast_maturity"])
        self.holo_slow_maturity = float(snap["holo_slow_maturity"])
        self._holo_has_op = bool(snap["holo_has_op"])
        self._delay_sites = list(snap["delay_sites"])
        self._delay_z = [x.copy() for x in snap["delay_z"]]
        self._delay_h_before = [x.copy() for x in snap["delay_h_before"]]
        self._delay_h_slow_before = [x.copy() for x in snap["delay_h_slow_before"]]
        self._delay_u_fast = [x.copy() for x in snap["delay_u_fast"]]
        self._delay_u_slow = [x.copy() for x in snap["delay_u_slow"]]
        self._delay_matter_w = list(snap["delay_matter_w"])
        self._birth_vectors = [v.copy() for v in snap["birth_vectors"]]
        self._birth_order_records = list(snap["birth_order_records"])
        self._birth_rng.bit_generator.state = dict(snap["birth_rng_state"])
        self._opaque_rng.bit_generator.state = dict(snap["opaque_rng_state"])
        self.total_external_steps = int(snap["total_external_steps"])
        self.self_echo_clamped = int(snap["self_echo_clamped"])
        self.last_contra_surprise = float(snap["last_contra_surprise"])
        self.last_holo_surprise = float(snap["last_holo_surprise"])
        self.gauge_arousal = float(snap["gauge_arousal"])
        self.last_s2f_gate = float(snap["last_s2f_gate"])
        self.last_gauge_s2f_gate = float(snap["last_gauge_s2f_gate"])
        self.max_k_mat_conservation_err = float(snap["max_k_mat_conservation_err"])
        self.max_k_gauge_conservation_err = float(snap["max_k_gauge_conservation_err"])

    def clone(self) -> "LivingNonAbelianGaugeSubstrate":
        """Create an isolated `0`-bit deep copy."""
        out = LivingNonAbelianGaugeSubstrate(
            config=self.config,
            seed=self._birth_seed,
            opaque_salt_seed=self._opaque_salt_seed,
        )
        out.restore(self.snapshot())
        return out

    def transplant_living_state_from(self, donor: "LivingNonAbelianGaugeSubstrate") -> None:
        """Live state transplant with exact `0`-bit donor preservation."""
        donor_dig = donor.state_digest()
        self.restore(donor.snapshot())
        _require(donor.state_digest() == donor_dig, "State transplant mutated donor!")

    def apply_orthogonal_frame(self, Q: Sequence[Sequence[float]] | np.ndarray) -> None:
        """
        Exact `O(D)` + improper-reflection (`det(Q) = -1`) frame transformation across ALL Matter
        and Gauge tensors, centered Hankel matrices `H -> Q H Q^T`, orthogonal operators `U -> Q U Q^T`,
        holonomy state `h -> Q h`, continuous delay line, and accumulated birth frame `Q_frame`!
        """
        qm = _check_orth(Q, self.dim, "Q")
        self.Q_frame = np.ascontiguousarray(qm @ self.Q_frame, dtype=np.float64)
        self.Q_torus = np.ascontiguousarray(self.Q_torus @ qm.T, dtype=np.float64)
        if self.vocab_size > 0:
            self.Z = np.ascontiguousarray(self.Z @ qm.T, dtype=np.float64)
            self.Z_anchor = np.ascontiguousarray(self.Z_anchor @ qm.T, dtype=np.float64)
            self.L_sem = np.ascontiguousarray(self.L_sem @ qm.T, dtype=np.float64)
            self.R_sem = np.ascontiguousarray(self.R_sem @ qm.T, dtype=np.float64)
            self.R_fast = np.ascontiguousarray(self.R_fast @ qm.T, dtype=np.float64)
            self.R_slow = np.ascontiguousarray(self.R_slow @ qm.T, dtype=np.float64)
            self.mu_out_sem = np.ascontiguousarray(self.mu_out_sem @ qm.T, dtype=np.float64)
            self.mu_out_fast = np.ascontiguousarray(self.mu_out_fast @ qm.T, dtype=np.float64)
            self.mu_out_slow = np.ascontiguousarray(self.mu_out_slow @ qm.T, dtype=np.float64)
            self.mu_in_sem = np.ascontiguousarray(self.mu_in_sem @ qm.T, dtype=np.float64)
            self.mu_in_fast = np.ascontiguousarray(self.mu_in_fast @ qm.T, dtype=np.float64)
            self.mu_in_slow = np.ascontiguousarray(self.mu_in_slow @ qm.T, dtype=np.float64)
            for attr in ("C_sem", "C_fast", "C_slow", "U_eff", "U_slow_eff"):
                tens = getattr(self, attr)
                rot = np.einsum("ij,njk,lk->nil", qm, tens, qm, optimize=True)
                setattr(self, attr, np.ascontiguousarray(rot, dtype=np.float64))

        self.M_fast = np.ascontiguousarray(qm @ self.M_fast @ qm.T, dtype=np.float64)
        self.M_slow = np.ascontiguousarray(qm @ self.M_slow @ qm.T, dtype=np.float64)
        self.U_global_fast = np.ascontiguousarray(qm @ self.U_global_fast @ qm.T, dtype=np.float64)
        self.U_global_slow = np.ascontiguousarray(qm @ self.U_global_slow @ qm.T, dtype=np.float64)
        p_rot = qm @ self.P_burg @ qm.T
        self.P_burg = np.ascontiguousarray(0.5 * (p_rot + p_rot.T), dtype=np.float64)
        self.psi = np.ascontiguousarray(qm @ self.psi, dtype=np.float64)
        self.h_holo = np.ascontiguousarray(qm @ self.h_holo, dtype=np.float64)
        self.h_holo_slow = np.ascontiguousarray(qm @ self.h_holo_slow, dtype=np.float64)
        self._delay_z = [np.ascontiguousarray(qm @ v, dtype=np.float64) for v in self._delay_z]
        self._delay_h_before = [np.ascontiguousarray(qm @ v, dtype=np.float64) for v in self._delay_h_before]
        self._delay_h_slow_before = [np.ascontiguousarray(qm @ v, dtype=np.float64) for v in self._delay_h_slow_before]
        self._delay_u_fast = [np.ascontiguousarray(qm @ u @ qm.T, dtype=np.float64) for u in self._delay_u_fast]
        self._delay_u_slow = [np.ascontiguousarray(qm @ u @ qm.T, dtype=np.float64) for u in self._delay_u_slow]
        self._birth_vectors = [np.ascontiguousarray(qm @ v, dtype=np.float64) for v in self._birth_vectors]

    def register_isotropic_token(self, external_token: str | int) -> tuple[str, int]:
        """Blank-slate isotropic birth (`V = 0` start) with flat initial gauge operator `U = I_D`."""
        ext_key = str(external_token)
        if ext_key in self._external_to_opaque:
            opq = self._external_to_opaque[ext_key]
            return opq, int(self.tok2idx[opq])

        tag = int(self._opaque_rng.integers(0, 2**31 - 1))
        opq = f"lng_opq_{tag:010d}"
        while opq in self._opaque_to_external:
            tag = int(self._opaque_rng.integers(0, 2**31 - 1))
            opq = f"lng_opq_{tag:010d}"

        idx = self.vocab_size
        self._external_to_opaque[ext_key] = opq
        self._opaque_to_external[opq] = ext_key
        self.tokens.append(opq)
        self.tok2idx[opq] = idx

        g_raw = self._birth_rng.standard_normal(self.dim)
        _, _, g_u = fp_dot_norm(g_raw)
        z_new = np.ascontiguousarray(self.Q_frame @ g_u, dtype=np.float64)
        _, _, z_new = fp_dot_norm(z_new)

        self._birth_order_records.append((idx, ext_key, opq))
        self._birth_vectors.append(z_new.copy())

        zeros_row = np.zeros((1, self.dim), dtype=np.float64)
        zeros_mat = np.zeros((1, self.dim, self.dim), dtype=np.float64)
        eye_mat = np.eye(self.dim, dtype=np.float64)[None, :, :]
        zero_s = np.zeros((1,), dtype=np.float64)

        if idx == 0:
            self.Z = z_new[None, :].copy()
            self.Z_anchor = z_new[None, :].copy()
            self.L_sem = zeros_row.copy()
            self.R_sem = zeros_row.copy()
            self.R_fast = zeros_row.copy()
            self.R_slow = zeros_row.copy()
            self.x_strike = np.ones((1,), dtype=np.float64)
            self.K_mat_fast = np.zeros((1, 1), dtype=np.float64)
            self.K_mat_slow = np.zeros((1, 1), dtype=np.float64)
            self.A_fast = np.zeros((1, 1), dtype=np.float64)
            self.A_slow = np.zeros((1, 1), dtype=np.float64)
            self.C_sem = zeros_mat.copy()
            self.C_fast = zeros_mat.copy()
            self.C_slow = zeros_mat.copy()
            self.mu_out_sem = zeros_row.copy()
            self.mu_out_fast = zeros_row.copy()
            self.mu_out_slow = zeros_row.copy()
            self.mu_in_sem = zeros_row.copy()
            self.mu_in_fast = zeros_row.copy()
            self.mu_in_slow = zeros_row.copy()
            self.w_ema_sem = zero_s.copy()
            self.w_ema_fast = zero_s.copy()
            self.w_ema_slow = zero_s.copy()
            self.K_gauge_fast = np.zeros((1, 1), dtype=np.float64)
            self.K_gauge_slow = np.zeros((1, 1), dtype=np.float64)
            self.U_eff = eye_mat.copy()
            self.U_slow_eff = eye_mat.copy()
            self.gamma_gauge = zero_s.copy()
            self.h_frob_sem = zero_s.copy()
            self.h_pr_sem = zero_s.copy()
        else:
            self.Z = np.vstack([self.Z, z_new[None, :]])
            self.Z_anchor = np.vstack([self.Z_anchor, z_new[None, :]])
            self.L_sem = np.vstack([self.L_sem, zeros_row])
            self.R_sem = np.vstack([self.R_sem, zeros_row])
            self.R_fast = np.vstack([self.R_fast, zeros_row])
            self.R_slow = np.vstack([self.R_slow, zeros_row])
            self.x_strike = np.concatenate([self.x_strike, np.ones((1,), dtype=np.float64)])

            self.C_sem = np.concatenate([self.C_sem, zeros_mat], axis=0)
            self.C_fast = np.concatenate([self.C_fast, zeros_mat], axis=0)
            self.C_slow = np.concatenate([self.C_slow, zeros_mat], axis=0)
            self.mu_out_sem = np.vstack([self.mu_out_sem, zeros_row])
            self.mu_out_fast = np.vstack([self.mu_out_fast, zeros_row])
            self.mu_out_slow = np.vstack([self.mu_out_slow, zeros_row])
            self.mu_in_sem = np.vstack([self.mu_in_sem, zeros_row])
            self.mu_in_fast = np.vstack([self.mu_in_fast, zeros_row])
            self.mu_in_slow = np.vstack([self.mu_in_slow, zeros_row])
            self.w_ema_sem = np.concatenate([self.w_ema_sem, zero_s])
            self.w_ema_fast = np.concatenate([self.w_ema_fast, zero_s])
            self.w_ema_slow = np.concatenate([self.w_ema_slow, zero_s])
            self.U_eff = np.concatenate([self.U_eff, eye_mat], axis=0)
            self.U_slow_eff = np.concatenate([self.U_slow_eff, eye_mat], axis=0)
            self.gamma_gauge = np.concatenate([self.gamma_gauge, zero_s])
            self.h_frob_sem = np.concatenate([self.h_frob_sem, zero_s])
            self.h_pr_sem = np.concatenate([self.h_pr_sem, zero_s])

            v_new = idx + 1
            # Uniform birth-order-invariant initial coupling per edge (ZERO early-birth privilege!)
            k_mat_init = min(float(self.config.k_cap_mat) * 0.25, 0.08)
            k_g_init = min(float(self.config.k_cap_gauge) * 0.25, 0.08)
            for attr, fill_val in (
                ("K_mat_fast", k_mat_init),
                ("K_mat_slow", k_mat_init),
                ("K_gauge_fast", k_g_init),
                ("K_gauge_slow", k_g_init),
                ("A_fast", 0.0),
                ("A_slow", 0.0),
            ):
                old_m = getattr(self, attr)
                new_m = np.zeros((v_new, v_new), dtype=np.float64)
                new_m[:idx, :idx] = old_m
                if fill_val != 0.0:
                    new_m[idx, :idx] = fill_val
                    new_m[:idx, idx] = fill_val
                setattr(self, attr, np.ascontiguousarray(new_m, dtype=np.float64))

        return opq, idx

    def _project_gauge_operator(self, m_mat: np.ndarray) -> np.ndarray:
        """Project centered Hankel operator onto `O(D)` (or shared commuting torus `SO(2)^{D/2}`)."""
        reg = float(self.config.gauge_polar_reg)
        if self.config.commuting_abelian_mode:
            return fp_abelian_torus_project(m_mat, self.Q_torus, reg=reg)
        return fp_polar_orth_project(m_mat, reg=reg)

    def _all_centered_hankel(
        self,
        c_arr: np.ndarray,
        mo_arr: np.ndarray,
        mi_arr: np.ndarray,
        w_arr: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Vectorized `(H, frob, pr)` across all `V` sites (exact `O(V D^2)` continuous moments)."""
        v = self.vocab_size
        if v == 0:
            return (
                np.zeros((0, self.dim, self.dim), dtype=np.float64),
                np.zeros((0,), dtype=np.float64),
                np.zeros((0,), dtype=np.float64),
            )
        valid = w_arr > 1e-10
        inv_w = np.where(valid, 1.0 / np.maximum(w_arr, 1e-10), 0.0)
        outer_mu = mo_arr[:, :, None] * mi_arr[:, None, :]
        h_all = np.where(valid[:, None, None], c_arr - inv_w[:, None, None] * outer_mu, 0.0)
        gram = np.matmul(np.swapaxes(h_all, 1, 2), h_all)
        tr_g = np.trace(gram, axis1=1, axis2=2)
        sq_g = np.sum(gram * gram, axis=(1, 2))
        pos = tr_g > 1e-24
        frobs = np.where(pos, np.sqrt(np.maximum(tr_g, 0.0)), 0.0)
        prs = np.where(pos, (tr_g * tr_g) / np.maximum(sq_g, 1e-30), 0.0)
        return (
            np.ascontiguousarray(h_all, dtype=np.float64),
            np.ascontiguousarray(frobs, dtype=np.float64),
            np.ascontiguousarray(prs, dtype=np.float64),
        )

    def _refresh_gauge_operators_and_gates(
        self,
        *,
        use_gauge_clr_pooling: bool = True,
        sites: Optional[Sequence[int]] = None,
    ) -> None:
        """
        Recompute:
          1. Continuous Matter-vs-Gauge curvature gate `gamma_gauge[i] in [0, 1]` strictly from
             centered Hankel effective rank `PR(H_sem[i])` & Frobenius norm `||H_sem[i]||_F`.
          2. Pooled live orthogonal operators `U_eff[i], U_slow_eff[i] in O(D)` using conserved
             `K_gauge` synonym couplings (pooling operator actions across opaque synonyms!).
        """
        v = self.vocab_size
        if v == 0:
            return
        cfg = self.config
        h_sem, frob_s_raw, _ = self._all_centered_hankel(
            self.C_sem, self.mu_out_sem, self.mu_in_sem, self.w_ema_sem
        )
        h_fast, frob_f_raw, _ = self._all_centered_hankel(
            self.C_fast, self.mu_out_fast, self.mu_in_fast, self.w_ema_fast
        )
        h_slow, _, _ = self._all_centered_hankel(
            self.C_slow, self.mu_out_slow, self.mu_in_slow, self.w_ema_slow
        )

        # Pool semantic H_sem & fast/slow strictly among genuine Gauge-eligible sites (`frob > threshold`)
        # so low-norm Matter tokens NEVER absorb Gauge operators via K_gauge!
        gauge_eligible = (np.maximum(frob_s_raw, frob_f_raw) > float(cfg.gauge_norm_threshold)).astype(np.float64)
        if use_gauge_clr_pooling and v >= 2 and float(cfg.gauge_pool_strength) > 0.0:
            kg_mean = float(np.mean(self.K_gauge_fast))
            kg_ex = np.maximum(self.K_gauge_fast - 1.05 * kg_mean, 0.0) * np.outer(gauge_eligible, gauge_eligible)
            np.fill_diagonal(kg_ex, 0.0)
            row_sum = np.sum(kg_ex, axis=1)
            scale = float(cfg.gauge_pool_strength)
            w_pool = kg_ex / np.maximum(0.15 + row_sum[:, None], _EPS)
            h_fast_pool = h_fast + scale * np.einsum("ij,jab->iab", w_pool, h_fast, optimize=True)
            h_slow_pool = h_slow + scale * np.einsum("ij,jab->iab", w_pool, h_slow, optimize=True)
            h_sem_pool = h_sem + scale * np.einsum("ij,jab->iab", w_pool, h_sem, optimize=True)
        else:
            h_fast_pool = h_fast
            h_slow_pool = h_slow
            h_sem_pool = h_sem

        target_sites = range(v) if sites is None else sites
        for i in target_sites:
            # Evaluate BOTH semantic & fast pooled Hankel rank/norm so an operator reversing its
            # action (`0.5 FWD + 0.5 REV` transient dip in one channel) never loses Gauge identity!
            gram_s = h_sem_pool[i].T @ h_sem_pool[i]
            tr_s = float(np.trace(gram_s))
            fi_s = math.sqrt(max(tr_s, 0.0)) if tr_s > 1e-24 else 0.0
            pi_s = (tr_s * tr_s) / max(float(np.sum(gram_s * gram_s)), 1e-30) if tr_s > 1e-24 else 0.0

            gram_f = h_fast_pool[i].T @ h_fast_pool[i]
            tr_f = float(np.trace(gram_f))
            fi_f = math.sqrt(max(tr_f, 0.0)) if tr_f > 1e-24 else 0.0
            pi_f = (tr_f * tr_f) / max(float(np.sum(gram_f * gram_f)), 1e-30) if tr_f > 1e-24 else 0.0

            fi = max(fi_s, fi_f)
            pi = pi_s if fi_s >= fi_f else pi_f
            self.h_frob_sem[i] = fi
            self.h_pr_sem[i] = pi

            # Smooth coordinate-free Matter-vs-Gauge curvature gate in [0, 1]:
            # cleanly separates low-norm/rank-1 Matter tokens (`frob <= norm_thr`) from genuine
            # Gauge/Bridge operators (`PR >= pr_thr + pr_w` & `frob >= norm_thr + norm_w`)!
            pr_gate = max(0.0, min(1.0, (pi - float(cfg.gauge_pr_threshold)) / float(cfg.gauge_pr_width)))
            norm_gate = max(0.0, min(1.0, (fi - float(cfg.gauge_norm_threshold)) / float(cfg.gauge_norm_width)))
            gi = pr_gate * norm_gate
            self.gamma_gauge[i] = gi

            if cfg.single_global_u_only or gi <= 0.02:
                self.U_eff[i] = np.eye(self.dim, dtype=np.float64)
                self.U_slow_eff[i] = np.eye(self.dim, dtype=np.float64)
            else:
                # Weight H_fast / H_slow by gauge gate gi so unformed tokens stay cleanly near I_D!
                if float(np.sum(h_fast_pool[i] * h_fast_pool[i])) > 1e-12:
                    self.U_eff[i] = self._project_gauge_operator(gi * h_fast_pool[i])
                else:
                    self.U_eff[i] = np.eye(self.dim, dtype=np.float64)
                if float(np.sum(h_slow_pool[i] * h_slow_pool[i])) > 1e-12:
                    self.U_slow_eff[i] = self._project_gauge_operator(gi * h_slow_pool[i])
                else:
                    self.U_slow_eff[i] = np.eye(self.dim, dtype=np.float64)

    def _compute_two_hop_resonance_matrix(self) -> np.ndarray:
        """
        Pure continuous Mahalanobis/Burg-whitened 2-hop shared-context resonance `S^(2)` from
        `(L_sem, R_sem)` (Wave 14-A symmetric whitening, ZERO pair counts, ZERO SIF tables!):
          - Mean-centering + symmetric covariance whitening `Sigma^{-1/2}` on the `D x D` context
            echoes suppresses high-variance universal grammatical glue directions ("the", "of",
            bridges, universal operators) while preserving exact `O(D)` + `det(Q) = -1` invariance!
        """
        v = self.vocab_size
        if v < 2:
            return np.zeros((v, v), dtype=np.float64)

        def _whiten_unit(mat: np.ndarray, reg: float = 0.015) -> tuple[np.ndarray, np.ndarray]:
            nrms = np.linalg.norm(mat, axis=1)
            active = nrms > _EPS
            n_act = int(np.sum(active))
            if n_act < 2:
                return np.zeros_like(mat), np.zeros((v,), dtype=np.float64)
            # Normalize rows before centering so frequent & infrequent roles contribute equally
            unit_m = np.where(active[:, None], mat / np.maximum(nrms[:, None], _EPS), 0.0)
            if n_act >= 3:
                mu = np.mean(unit_m[active], axis=0, keepdims=True)
                cent = np.where(active[:, None], unit_m - mu, 0.0)
                cov = (cent[active].T @ cent[active]) / float(n_act)
                cov = 0.5 * (cov + cov.T) + float(reg) * np.eye(self.dim, dtype=np.float64)
                ev, evec = np.linalg.eigh(cov)
                inv_sqrt = (evec * (1.0 / np.sqrt(np.maximum(ev, 1e-9)))[None, :]) @ evec.T
                whit = cent @ inv_sqrt
            else:
                whit = unit_m
            wn = np.linalg.norm(whit, axis=1, keepdims=True)
            out_u = np.where((wn > _EPS) & active[:, None], whit / np.maximum(wn, _EPS), 0.0)
            has_u = ((wn[:, 0] > _EPS) & active).astype(np.float64)
            return out_u, has_u

        l_hat, has_lc = _whiten_unit(self.L_sem)
        r_hat, has_rc = _whiten_unit(self.R_sem)
        both_l = np.outer(has_lc, has_lc)
        both_r = np.outer(has_rc, has_rc)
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

    def _compute_gauge_gram_resonance_matrix(self) -> np.ndarray:
        """
        Module 25 Gauge Gram cosine modulated by exact `O(D)` + `det(Q) = -1` invariant
        Group Character `chi_i = Tr(H_i) / ||H_i||_F`:
          `G^gauge_{ij} = (<H_sem[i], H_sem[j]>_F / (||H_i||_F ||H_j||_F)) * exp(-((chi_i - chi_j) / 0.55)^2)`
        Gated by maturity (`w_ema_sem > 0.30`) and centered Hankel norm (`frob > gauge_norm_threshold`)
        so flat identity bridges (`chi ~ +sqrt(3)`) NEVER cross-contaminate curved swaps (`chi ~ +1/sqrt(3)`)
        while full and rare synonyms of the same operator (`Delta chi ~ 0`) bond cleanly in `K_gauge`!
        """
        v = self.vocab_size
        if v < 2:
            return np.zeros((v, v), dtype=np.float64)
        h_sem, frobs, _ = self._all_centered_hankel(
            self.C_sem, self.mu_out_sem, self.mu_in_sem, self.w_ema_sem
        )
        flat = h_sem.reshape(v, -1)
        valid = (frobs > float(self.config.gauge_norm_threshold)) & (self.w_ema_sem > 0.30)
        norms = np.where(valid, frobs, 1.0)
        unit_flat = np.where(valid[:, None], flat / norms[:, None], 0.0)
        g_cos = unit_flat @ unit_flat.T

        # Exact O(D) & det(Q)=-1 invariant normalized group character chi_i = Tr(H_i) / ||H_i||_F
        traces = np.trace(h_sem, axis1=1, axis2=2)
        chi = np.where(valid, traces / norms, 0.0)
        d_chi = chi[:, None] - chi[None, :]
        char_gate = np.exp(-((d_chi / 0.55) ** 2))

        # Centered & rescaled operator alignment: incompatible operators (G1 vs G2, G2 vs BR)
        # receive STRICTLY NEGATIVE alignment and drain to 0 under sparse zero-sum CliffordCLR,
        # while BOTH full twins (~+0.97) and 3/4-state rare synonyms (~+0.35) are strictly supercritical!
        g_res = np.clip((g_cos * char_gate - 0.30) * 1.4, -0.5, 1.0)
        mask = np.outer(valid.astype(np.float64), valid.astype(np.float64))
        g_res = g_res * mask
        g_res = 0.5 * (g_res + g_res.T)
        np.fill_diagonal(g_res, 0.0)
        return np.ascontiguousarray(g_res, dtype=np.float64)

    def step_geodesic_settle(self, n_steps: int) -> dict[str, float]:
        """
        Jointly settle:
          1. Matter conserved `K_mat_fast` (`sum Delta K_mat == 0`) & sphere coordinates `Z in (S^{D-1})^V`
             driven by continuous 2-hop echoes `(L_sem, R_sem)` + Nematic/Burg dispersion.
          2. Gauge conserved `K_gauge_fast` (`sum Delta K_gauge == 0`) driven by Module 25 Gauge Gram
             `<H_sem[i], H_sem[j]>_F`, pooling synonymous operators into shared non-Abelian fibers!
        """
        steps_v = _check_int(n_steps, "n_steps", lo=0, hi=200)
        v = self.vocab_size
        if steps_v == 0 or v < 2 or self.config.frozen_body or (not self.config.use_two_hop_settling):
            return {"steps": 0.0, "max_k_mat_err": 0.0, "max_k_gauge_err": 0.0}

        cfg = self.config
        max_mat_err = 0.0
        max_g_err = 0.0
        for _ in range(steps_v):
            s2 = self._compute_two_hop_resonance_matrix()
            g_res = self._compute_gauge_gram_resonance_matrix()

            # 1. Conserved zero-sum Matter CliffordCLR (`sum Delta K_mat == 0`)
            self.K_mat_fast, err_m = fp_clr_zerosum_step(
                self.K_mat_fast,
                np.clip(s2, -0.5, 1.0),
                eta=cfg.eta_k_mat,
                r_coord=cfg.r_coord_mat,
                k_cap=cfg.k_cap_mat,
                dt=cfg.dt_settle,
                is_self_emitted=False,
            )
            max_mat_err = max(max_mat_err, err_m)
            self.max_k_mat_conservation_err = max(self.max_k_mat_conservation_err, err_m)

            # 2. Conserved zero-sum Gauge CliffordCLR (`sum Delta K_gauge == 0`)
            if not cfg.single_global_u_only:
                self.K_gauge_fast, err_g = fp_clr_zerosum_step(
                    self.K_gauge_fast,
                    g_res,
                    eta=cfg.eta_k_gauge,
                    r_coord=cfg.r_coord_gauge,
                    k_cap=cfg.k_cap_gauge,
                    dt=cfg.dt_settle,
                    is_self_emitted=False,
                )
                max_g_err = max(max_g_err, err_g)
                self.max_k_gauge_conservation_err = max(self.max_k_gauge_conservation_err, err_g)

            # 3. Unified Matter + Gauge Synonym Condensation on S^{D-1}:
            #    - Matter synonyms condense via excess K_mat & S^(2).
            #    - Gauge-like sites (`frob > threshold` or `gamma > 0.2`) disable raw `(L, R)` S^(2)
            #      between each other so distinct operators (`G0, G1, G2, BR`) NEVER merge on S^{D-1}
            #      and instead condense strictly by conserved Module 25 Gauge-CLR `K_gauge`!
            _, f_s_cur, _ = self._all_centered_hankel(
                self.C_sem, self.mu_out_sem, self.mu_in_sem, self.w_ema_sem
            )
            is_g_like = np.clip(
                np.maximum(
                    self.gamma_gauge,
                    (f_s_cur > float(cfg.gauge_norm_threshold)).astype(np.float64),
                ),
                0.0,
                1.0,
            )
            g_gate_pair = np.outer(is_g_like, is_g_like)
            s2_eff = np.maximum(s2, 0.0) * (1.0 - g_gate_pair)
            g_pos = np.maximum(g_res, 0.0)

            km_mean = float(np.mean(self.K_mat_fast))
            km_ex = np.maximum(self.K_mat_fast - 1.05 * km_mean, 0.0)
            kg_mean = float(np.mean(self.K_gauge_fast))
            kg_ex = np.maximum(self.K_gauge_fast - 1.10 * kg_mean, 0.0)

            w_attr_mat = (km_ex + 0.45 * np.maximum(s2_eff - 0.30, 0.0)) * s2_eff
            w_attr_gauge = (kg_ex + 0.40 * np.maximum(g_pos - 0.35, 0.0)) * g_pos
            syn_affinity = np.clip(np.maximum(s2_eff, g_pos), 0.0, 1.0)
            f_attr = (w_attr_mat + w_attr_gauge) @ self.Z

            gram = self.Z @ self.Z.T
            np.fill_diagonal(gram, 0.0)
            f_nem_rep = -((gram * (1.0 - syn_affinity)) @ self.Z) / float(v)

            if cfg.use_burg_dispersion:
                cov = (self.Z.T @ self.Z) / float(v) + float(cfg.alpha_burg) * np.eye(self.dim, dtype=np.float64)
                p_inv = np.linalg.inv(cov)
                f_disp = float(cfg.beta_burg_repel) * 0.45 * (self.Z @ p_inv) + 1.60 * f_nem_rep
            else:
                f_disp = 1.60 * f_nem_rep

            f_tot = float(cfg.dt_settle) * (3.2 * f_attr + f_disp)
            self.Z = fp_sphere_exp_retract(self.Z, f_tot, max_angle=0.22)
            self.Z_anchor = fp_sphere_exp_retract(
                self.Z_anchor,
                0.25 * (self.Z - self.Z_anchor),
                max_angle=0.22,
            )

        self._refresh_gauge_operators_and_gates(use_gauge_clr_pooling=True)
        return {
            "steps": float(steps_v),
            "max_k_mat_err": float(max_mat_err),
            "max_k_gauge_err": float(max_g_err),
        }

    def _compute_packet_weights(self, z_u: np.ndarray, *, temp: Optional[float] = None) -> np.ndarray:
        """Coordinate-free continuous excitation packet on `S^{D-1}` around `z_u` (`O(D)` + `det=-1` invariant)."""
        t_val = float(self.config.packet_temp) if temp is None else float(temp)
        cos_u = self.Z @ z_u
        sh = t_val * (cos_u - float(np.max(cos_u)))
        w = np.exp(sh)
        return np.ascontiguousarray(w / max(float(np.sum(w)), _EPS), dtype=np.float64)

    def _apply_two_way_fast_slow_exchange(
        self,
        *,
        gate_f2s: float,
        gate_s2f: float,
        gate_gauge_f2s: float,
        gate_gauge_s2f: float,
    ) -> None:
        """Surprise-gated two-way `Fast <-> Slow` exchange across BOTH Matter and Gauge sectors."""
        cfg = self.config
        w_f2s = float(cfg.alpha_f2s) * float(gate_f2s)
        w_s2f = float(cfg.alpha_s2f) * float(gate_s2f)
        wg_f2s = float(cfg.alpha_gauge_f2s) * float(gate_gauge_f2s)
        wg_s2f = float(cfg.alpha_gauge_s2f) * float(gate_gauge_s2f)

        # Matter conserved K_mat_fast <-> K_mat_slow
        kmf = self.K_mat_fast.copy()
        kms = self.K_mat_slow.copy()
        self.K_mat_slow = np.ascontiguousarray(kms + w_f2s * (kmf - kms), dtype=np.float64)
        self.K_mat_fast = np.ascontiguousarray(kmf + w_s2f * (kms - kmf), dtype=np.float64)

        # Gauge conserved K_gauge_fast <-> K_gauge_slow
        kgf = self.K_gauge_fast.copy()
        kgs = self.K_gauge_slow.copy()
        self.K_gauge_slow = np.ascontiguousarray(kgs + wg_f2s * (kgf - kgs), dtype=np.float64)
        self.K_gauge_fast = np.ascontiguousarray(kgf + wg_s2f * (kgs - kgf), dtype=np.float64)

        # Matter chiral A_fast <-> A_slow
        af = self.A_fast.copy()
        asl = self.A_slow.copy()
        a_s_new = asl + w_f2s * (af - asl)
        a_f_new = af + w_s2f * (asl - af)
        self.A_slow = np.ascontiguousarray(0.5 * (a_s_new - a_s_new.T), dtype=np.float64)
        self.A_fast = np.ascontiguousarray(0.5 * (a_f_new - a_f_new.T), dtype=np.float64)

        # Matter global transport M_fast <-> M_slow
        mf = self.M_fast.copy()
        ms = self.M_slow.copy()
        self.M_slow = np.ascontiguousarray(ms + w_f2s * (mf - ms), dtype=np.float64)
        self.M_fast = np.ascontiguousarray(mf + w_s2f * (ms - mf), dtype=np.float64)
        self.U_global_fast = fp_polar_orth_project(self.M_fast, reg=1e-3)
        self.U_global_slow = fp_polar_orth_project(self.M_slow, reg=1e-3)

        # Matter outgoing echo R_fast <-> R_slow
        rf = self.R_fast.copy()
        rs = self.R_slow.copy()
        self.R_slow = np.ascontiguousarray(rs + w_f2s * (rf - rs), dtype=np.float64)
        self.R_fast = np.ascontiguousarray(rf + w_s2f * (rs - rf), dtype=np.float64)

        # Layer 1 Gauge centered-Hankel moments Fast <-> Slow (surprise-gated!)
        for f_attr, s_attr in (
            ("C_fast", "C_slow"),
            ("mu_out_fast", "mu_out_slow"),
            ("mu_in_fast", "mu_in_slow"),
            ("w_ema_fast", "w_ema_slow"),
        ):
            fa = getattr(self, f_attr).copy()
            sa = getattr(self, s_attr).copy()
            setattr(self, s_attr, np.ascontiguousarray(sa + wg_f2s * (fa - sa), dtype=np.float64))
            setattr(self, f_attr, np.ascontiguousarray(fa + wg_s2f * (sa - fa), dtype=np.float64))

    def step_quiet_silence(self, n_steps: int) -> dict[str, Any]:
        """Advance `n_steps` of quiet silence (ZERO tokens injected!) with two-way Fast <-> Slow support."""
        n_v = _check_int(n_steps, "n_steps", lo=0, hi=500)
        if n_v == 0 or self.vocab_size == 0 or self.config.frozen_body:
            return {"steps": 0, "h_fast_norm": 0.0, "a_fast_norm": 0.0}

        cfg = self.config
        for _ in range(n_v):
            self.A_fast *= (1.0 - float(cfg.gamma_a_fast))
            self.A_slow *= (1.0 - float(cfg.gamma_a_slow))
            self.M_fast *= (1.0 - float(cfg.gamma_m_fast))
            self.M_slow *= (1.0 - float(cfg.gamma_m_slow))
            self.R_fast *= (1.0 - float(cfg.gamma_r_fast))
            self.R_slow *= (1.0 - float(cfg.gamma_r_slow))

            dec_hf = 1.0 - float(cfg.gamma_h_fast)
            dec_hs = 1.0 - float(cfg.gamma_h_slow)
            self.C_fast *= dec_hf
            self.mu_out_fast *= dec_hf
            self.mu_in_fast *= dec_hf
            self.w_ema_fast *= dec_hf
            self.C_slow *= dec_hs
            self.mu_out_slow *= dec_hs
            self.mu_in_slow *= dec_hs
            self.w_ema_slow *= dec_hs

            self._apply_two_way_fast_slow_exchange(
                gate_f2s=0.0,
                gate_s2f=1.0,
                gate_gauge_f2s=0.0,
                gate_gauge_s2f=1.0,
            )

            if float(cfg.gamma_anchor_silence) > 0.0:
                self.Z = fp_sphere_exp_retract(
                    self.Z,
                    float(cfg.gamma_anchor_silence) * float(cfg.dt_settle) * (self.Z_anchor - self.Z),
                    max_angle=0.15,
                )
            self.x_strike = np.clip(
                self.x_strike + float(cfg.strike_recovery_rate) * (1.0 - self.x_strike),
                float(cfg.strike_resource_floor),
                1.0,
            )
            self.psi *= float(cfg.cavity_decay)
            self.gauge_arousal *= float(cfg.gauge_arousal_decay)

        self._refresh_gauge_operators_and_gates(use_gauge_clr_pooling=True)
        h_fast, frob_f, _ = self._all_centered_hankel(
            self.C_fast, self.mu_out_fast, self.mu_in_fast, self.w_ema_fast
        )
        self.last_contra_surprise = 0.0
        self.last_holo_surprise = 0.0
        self.last_s2f_gate = 1.0
        self.last_gauge_s2f_gate = 1.0
        return {
            "steps": n_v,
            "h_fast_norm": float(np.linalg.norm(frob_f)),
            "a_fast_norm": float(np.linalg.norm(self.A_fast)),
        }

    def reset_episode_boundary(self) -> None:
        """Reset episode trajectory (cavity, holonomy fiber, continuous delay line) without touching memory."""
        self._prev_idx = None
        self.psi = np.zeros((self.dim,), dtype=np.float64)
        self.h_holo = np.zeros((self.dim,), dtype=np.float64)
        self.h_holo_slow = np.zeros((self.dim,), dtype=np.float64)
        self.holo_strength = 0.0
        self.holo_fast_maturity = 0.0
        self.holo_slow_maturity = 0.0
        self._holo_has_op = False
        self._delay_sites = []
        self._delay_z = []
        self._delay_h_before = []
        self._delay_h_slow_before = []
        self._delay_u_fast = []
        self._delay_u_slow = []
        self._delay_matter_w = []

    def observe_blank_slate_token(
        self,
        external_token: str | int,
        *,
        is_self_emitted: bool = False,
        settle_steps: Optional[int] = None,
        update_plasticity: bool = True,
    ) -> dict[str, Any]:
        """
        Observe ONE external token after prediction commitment:
          - `is_self_emitted=True`: hard `0`-bit `ReafferentCut` clamp!
          - `update_plasticity=False`: advances ONLY episode trajectory `(h_holo, psi, _prev_idx)`
            with ZERO modification to learned memory `(Z, K, A, M, H, U)` — ideal for clean
            multi-token test-clause context feeding!
        """
        _check_bool(is_self_emitted, "is_self_emitted")
        _check_bool(update_plasticity, "update_plasticity")
        if is_self_emitted:
            self.self_echo_clamped += 1
            return {"committed": False, "reafferent_clamped": True, "vocab_size": self.vocab_size}

        cfg = self.config
        opq_cur, cur_idx = self.register_isotropic_token(external_token)
        if update_plasticity:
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

        # Effective Matter-vs-Gauge mix for current token:
        #   - Before a token has matured (`w_ema_sem < 0.35`), keep `gauge_bootstrap_mix` floor
        #     so state signal flows cleanly across novel operators during tick-0 blank-slate bootstrap!
        #   - Once matured, `gamma_gauge -> 1` for discovered Gauge/Bridge tokens and `-> 0` for Matter!
        mat_maturity = min(1.0, float(self.w_ema_sem[cur_idx]) / 0.35)
        g_cur = float(self.gamma_gauge[cur_idx])
        eff_g_cur = mat_maturity * g_cur + (1.0 - mat_maturity) * float(cfg.gauge_bootstrap_mix)
        m_cur = 1.0 - eff_g_cur

        u_fast_cur = self.U_eff[cur_idx].copy()
        u_slow_cur = self.U_slow_eff[cur_idx].copy()
        h_before_cur = self.h_holo.copy()
        h_slow_before_cur = self.h_holo_slow.copy()

        # 1. Holonomy reversal surprise & isometric inverse parallel-transport update (`dH/dt != 0`)!
        holo_contra_surp = 0.0
        gate_gauge_s2f = 1.0
        gate_gauge_f2s = 0.65

        if update_plasticity:
            self.P_burg, inv_burg_surp = fp_sherman_morrison_burg(
                self.P_burg,
                z_cur,
                decay=0.985,
                weight=0.22,
                alpha_floor=cfg.alpha_burg,
            )

            # Separate slow-backbone contradiction (closes `gate_gauge_s2f` & shields `H_sem/K_gauge`)
            # from fast-channel contradiction (triggers targeted `flush_path` ONLY until `H_fast` flips!)
            h_slow_norm = float(np.linalg.norm(h_slow_before_cur))
            h_fast_norm = float(np.linalg.norm(h_before_cur))
            fast_contra_surp = 0.0
            if (
                (not cfg.single_global_u_only)
                and len(self._delay_z) >= 1
                and m_cur > 0.35
                and self._holo_has_op
            ):
                if h_slow_norm > 0.25 and self.holo_slow_maturity > 0.35:
                    _, _, hs_u = fp_dot_norm(h_slow_before_cur)
                    slow_align = float(np.dot(z_cur, hs_u))
                    holo_contra_surp = max(0.0, 0.55 - slow_align) * float(self.holo_slow_maturity)
                if h_fast_norm > 0.25 and self.holo_fast_maturity > 0.35:
                    _, _, hf_u = fp_dot_norm(h_before_cur)
                    fast_align = float(np.dot(z_cur, hf_u))
                    fast_contra_surp = max(0.0, 0.55 - fast_align) * float(self.holo_fast_maturity)

            # Leaky surprise/arousal trace (`gauge_arousal`): stays elevated across intermediate
            # episode steps during algebra reversal (blocking Slow -> Fast lock-in on ALL steps!),
            # and decays smoothly to 0 during quiet silence so Slow -> Fast retention restores!
            if holo_contra_surp > 0.0:
                self.gauge_arousal = max(
                    float(cfg.gauge_arousal_decay) * self.gauge_arousal,
                    min(1.0, holo_contra_surp / (holo_contra_surp + float(cfg.surprise_half_scale))),
                )
            else:
                self.gauge_arousal *= float(cfg.gauge_arousal_decay)

            g_h_surp = float(self.gauge_arousal)
            g_f_surp = fast_contra_surp / (fast_contra_surp + float(cfg.surprise_half_scale))
            gate_gauge_s2f = (
                ((1.0 - g_h_surp) ** float(cfg.surprise_attenuation_power))
                if cfg.use_surprise_gate_on_s2f
                else 1.0
            )
            nov_frac = inv_burg_surp / (1.0 + inv_burg_surp)
            # Slow backbone absorbs gently when consistent; pauses completely during high reversal surprise!
            gate_gauge_f2s = (0.25 + 0.75 * nov_frac) * float(self.x_strike[cur_idx]) * (
                gate_gauge_s2f if cfg.use_surprise_gate_on_s2f else 1.0
            )

            # Gentle living active-tick decay on H_fast during reversal arousal only (0.8%/tick max):
            # untouched stale fast traces (like rare synonym v2) fade cleanly across cycles without
            # hurting actively refreshed operators, enabling K_gauge zero-shot reversal transfer!
            if cfg.use_surprise_gate_on_s2f and g_h_surp > 0.20:
                dec_hf_active = 1.0 - min(0.010, 0.012 * g_h_surp)
                self.C_fast *= dec_hf_active
                self.mu_out_fast *= dec_hf_active
                self.mu_in_fast *= dec_hf_active
                self.w_ema_fast *= dec_hf_active

            # Isometric inverse parallel transport across the continuous delay line (ZERO backprop!)
            if (not cfg.single_global_u_only) and len(self._delay_z) >= 1 and m_cur > 0.20:
                y_fast = z_cur.copy()
                y_slow = z_cur.copy()
                y_sem = z_cur.copy()

                lam_hf = min(
                    0.34,
                    float(cfg.lambda_h_fast) * (1.0 + (1.2 * g_f_surp if cfg.use_surprise_gate_on_s2f else 0.0)),
                )
                lam_hs = float(cfg.lambda_h_slow) * (gate_gauge_s2f if cfg.use_surprise_gate_on_s2f else 1.0)
                # Shield H_sem during sudden algebra reversal so K_gauge synonym clusters stay intact!
                lam_hsem = float(cfg.lambda_h_sem) * (gate_gauge_s2f if cfg.use_surprise_gate_on_s2f else 1.0)
                flush_path = 0.0

                for k in range(len(self._delay_z) - 1, -1, -1):
                    hb_k = self._delay_h_before[k]
                    hsb_k = self._delay_h_slow_before[k]
                    _, nhb, hb_u = fp_dot_norm(hb_k)
                    _, nhsb, hsb_u = fp_dot_norm(hsb_k)
                    if nhb <= 0.15:
                        break
                    idx_s = int(self._delay_sites[k])
                    depth_decay = 0.88 ** (len(self._delay_z) - 1 - k)
                    pw = m_cur * depth_decay

                    # Update the struck site's own continuous centered-Hankel moments (`O(D^2)` work,
                    # ZERO cross-operator Z-smearing; all synonym sharing goes strictly through K_gauge!)
                    if flush_path > 0.0:
                        fl = 1.0 - flush_path
                        self.C_fast[idx_s] *= fl
                        self.mu_out_fast[idx_s] *= fl
                        self.mu_in_fast[idx_s] *= fl
                        self.w_ema_fast[idx_s] *= fl
                    (
                        self.C_fast[idx_s],
                        self.mu_out_fast[idx_s],
                        self.mu_in_fast[idx_s],
                        self.w_ema_fast[idx_s],
                        _,
                        _,
                        _,
                    ) = fp_gauge_centered_hankel_step(
                        self.C_fast[idx_s],
                        self.mu_out_fast[idx_s],
                        self.mu_in_fast[idx_s],
                        float(self.w_ema_fast[idx_s]),
                        y_fast,
                        hb_u,
                        alpha=lam_hf * pw,
                    )
                    if nhsb > 0.15:
                        (
                            self.C_slow[idx_s],
                            self.mu_out_slow[idx_s],
                            self.mu_in_slow[idx_s],
                            self.w_ema_slow[idx_s],
                            _,
                            _,
                            _,
                        ) = fp_gauge_centered_hankel_step(
                            self.C_slow[idx_s],
                            self.mu_out_slow[idx_s],
                            self.mu_in_slow[idx_s],
                            float(self.w_ema_slow[idx_s]),
                            y_slow,
                            hsb_u,
                            alpha=lam_hs * pw,
                        )
                    if lam_hsem > 1e-6:
                        (
                            self.C_sem[idx_s],
                            self.mu_out_sem[idx_s],
                            self.mu_in_sem[idx_s],
                            self.w_ema_sem[idx_s],
                            _,
                            _,
                            _,
                        ) = fp_gauge_centered_hankel_step(
                            self.C_sem[idx_s],
                            self.mu_out_sem[idx_s],
                            self.mu_in_sem[idx_s],
                            float(self.w_ema_sem[idx_s]),
                            y_sem,
                            hb_u,
                            alpha=lam_hsem * pw,
                        )

                    # Isometric inverse parallel transport (`U^{-1} = U^T`, ZERO backprop!)
                    y_fast = self._delay_u_fast[k].T @ y_fast
                    y_slow = self._delay_u_slow[k].T @ y_slow
                    y_sem = self._delay_u_fast[k].T @ y_sem

                    # Stop pulling back once we cross a strong Matter seed that initiated this holonomy chain!
                    if self._delay_matter_w[k] > 0.78:
                        break

        # 2. Matter sector 1-hop plastic updates (identical pure-geometry laws to Phase 9!)
        contra_surp = 0.0
        gate_s2f = 1.0
        gate_f2s = 0.5
        if update_plasticity and self._prev_idx is not None and self._prev_idx != cur_idx:
            u = int(self._prev_idx)
            v_i = int(cur_idx)
            z_u = self.Z[u]
            z_v = self.Z[v_i]

            if float(np.linalg.norm(self.M_slow)) > 1e-4:
                pred_fwd = float(np.dot(z_v, self.U_global_slow @ z_u))
                pred_rev = float(np.dot(z_u, self.U_global_slow @ z_v))
                pkt_u = self._compute_packet_weights(z_u)
                pkt_v = self._compute_packet_weights(z_v)
                chiral_contra = max(0.0, -2.5 * float(pkt_v @ (self.A_slow @ pkt_u)))
                contra_surp = max(0.0, pred_rev - pred_fwd) + chiral_contra

            g_surp = contra_surp / (contra_surp + float(cfg.surprise_half_scale))
            gate_s2f = (
                ((1.0 - g_surp) ** float(cfg.surprise_attenuation_power))
                if cfg.use_surprise_gate_on_s2f
                else 1.0
            )
            eff_res = float(self.x_strike[u])
            nov_frac_m = inv_burg_surp / (1.0 + inv_burg_surp)
            gate_f2s = (0.25 + 0.75 * nov_frac_m) * eff_res

            # Decouple Matter semantic echoes from Gauge routing glue (`1 - gamma_gauge`)
            # so universal grammatical operators/bridges never blur distinct Matter state roles!
            lam_s_base = float(cfg.lambda_ctx_sem) * (gate_s2f if cfg.use_surprise_gate_on_s2f else 1.0)
            lam_l = lam_s_base * (1.0 - float(self.gamma_gauge[u]))
            lam_r = lam_s_base * (1.0 - float(self.gamma_gauge[v_i]))
            self.L_sem[v_i] = (1.0 - lam_l) * self.L_sem[v_i] + lam_l * z_u
            self.R_sem[u] = (1.0 - lam_r) * self.R_sem[u] + lam_r * z_v

            extra_flush = 0.50 * g_surp if cfg.use_surprise_gate_on_s2f else 0.0
            self.R_fast *= (1.0 - min(0.85, float(cfg.gamma_r_fast) * 0.25 + 0.65 * g_surp))
            self.R_slow *= (1.0 - float(cfg.gamma_r_slow) * 0.25)
            lam_rf = min(0.95, float(cfg.lambda_ctx_fast) * (1.0 + (0.60 * g_surp if cfg.use_surprise_gate_on_s2f else 0.0)))
            self.R_fast[u] = (1.0 - lam_rf) * self.R_fast[u] + lam_rf * z_v
            self.R_slow[u] = (1.0 - float(cfg.lambda_ctx_slow)) * self.R_slow[u] + float(cfg.lambda_ctx_slow) * z_v

            self.A_fast *= (1.0 - min(0.85, float(cfg.gamma_a_fast) * 0.30 + extra_flush))
            self.A_slow *= (1.0 - float(cfg.gamma_a_slow) * 0.25)
            d_a = float(cfg.eta_a_fast) * (1.0 + (1.8 * g_surp if cfg.use_surprise_gate_on_s2f else 0.0))
            self.A_fast[v_i, u] += d_a
            self.A_fast[u, v_i] -= d_a
            self.A_fast = np.ascontiguousarray(0.5 * (self.A_fast - self.A_fast.T), dtype=np.float64)
            np.fill_diagonal(self.A_fast, 0.0)

            self.M_fast *= (1.0 - min(0.85, float(cfg.gamma_m_fast) * 0.30 + extra_flush))
            self.M_slow *= (1.0 - float(cfg.gamma_m_slow) * 0.25)
            d_m = float(cfg.eta_m_fast) * (1.0 + (1.8 * g_surp if cfg.use_surprise_gate_on_s2f else 0.0))
            self.M_fast += d_m * np.outer(z_v, z_u)

            self._apply_two_way_fast_slow_exchange(
                gate_f2s=gate_f2s,
                gate_s2f=gate_s2f,
                gate_gauge_f2s=gate_gauge_f2s,
                gate_gauge_s2f=gate_gauge_s2f,
            )

            self.x_strike = self.x_strike + float(cfg.strike_recovery_rate) * (1.0 - self.x_strike)
            self.x_strike[u] *= (1.0 - float(cfg.strike_depletion_u))
            self.x_strike = np.clip(self.x_strike, float(cfg.strike_resource_floor), 1.0)
        elif update_plasticity:
            self._apply_two_way_fast_slow_exchange(
                gate_f2s=0.0,
                gate_s2f=1.0,
                gate_gauge_f2s=gate_gauge_f2s,
                gate_gauge_s2f=gate_gauge_s2f,
            )

        # 3. Advance continuous path-ordered holonomy fiber `h_holo` & cavity `psi`!
        if self._prev_idx is not None:
            psi_next = float(cfg.cavity_decay) * (self.U_global_fast @ self.psi) + (1.0 - float(cfg.cavity_decay)) * z_cur
            _, n_psi, psi_u = fp_dot_norm(psi_next)
            self.psi = psi_u if n_psi > _EPS else z_cur.copy()
        else:
            self.psi = z_cur.copy()

        # Refresh only touched active sites + their K_gauge neighbors on token ticks (100% exact, ~10x faster!)
        touched_sites: set[int] = set()
        if update_plasticity and (not cfg.single_global_u_only) and len(self._delay_z) >= 1 and m_cur > 0.20:
            for s_i in self._delay_sites:
                touched_sites.add(int(s_i))
            if touched_sites and self.vocab_size >= 2:
                kg_thr = 1.05 * float(np.mean(self.K_gauge_fast))
                extra = set()
                for s_i in touched_sites:
                    for nb in np.flatnonzero(self.K_gauge_fast[:, s_i] > kg_thr):
                        extra.add(int(nb))
                touched_sites.update(extra)
            touched_sites.add(cur_idx)
            self._refresh_gauge_operators_and_gates(use_gauge_clr_pooling=True, sites=sorted(touched_sites))
            u_fast_step = self.U_eff[cur_idx]
            u_slow_step = self.U_slow_eff[cur_idx]
        else:
            u_fast_step = u_fast_cur
            u_slow_step = u_slow_cur

        # Path-ordered parallel transport:
        #   - If h_before is empty (episode start): seed with z_cur!
        #   - Else: rotate `h_before` by `U_eff[cur_idx]` weighted by gauge gate `eff_g_cur`,
        #     blended with matter injection `(1 - eff_g_cur) * z_cur`!
        _, n_hb, hb_u = fp_dot_norm(h_before_cur)
        _, n_hsb, hsb_u = fp_dot_norm(h_slow_before_cur)
        if n_hb <= 1e-6:
            self.h_holo = z_cur.copy()
            self.h_holo_slow = z_cur.copy()
            self.holo_strength = 0.0
            self.holo_fast_maturity = 0.0
            self.holo_slow_maturity = 0.0
            self._holo_has_op = False
        else:
            if cfg.single_global_u_only:
                h_trans = self.U_global_fast @ hb_u
                hs_trans = self.U_global_slow @ (hsb_u if n_hsb > 1e-6 else hb_u)
            else:
                h_trans = u_fast_step @ hb_u
                hs_trans = u_slow_step @ (hsb_u if n_hsb > 1e-6 else hb_u)
            h_mix = eff_g_cur * h_trans + (1.0 - eff_g_cur) * z_cur
            hs_mix = eff_g_cur * hs_trans + (1.0 - eff_g_cur) * z_cur
            _, nh_new, h_u = fp_dot_norm(h_mix)
            _, nhs_new, hs_u = fp_dot_norm(hs_mix)
            self.h_holo = h_u if nh_new > _EPS else z_cur.copy()
            self.h_holo_slow = hs_u if nhs_new > _EPS else z_cur.copy()
            op_amp = float(self.w_ema_fast[cur_idx]) * float(self.h_frob_sem[cur_idx])
            if eff_g_cur > 0.35 and (not cfg.single_global_u_only):
                self.holo_strength = min(1.0, 0.45 * self.holo_strength + 0.85 * eff_g_cur * (op_amp / (op_amp + 0.08)))
                _, frob_fast_cur, pr_fast_cur = _centered_hankel_observables(
                    self.C_fast[cur_idx],
                    self.mu_out_fast[cur_idx],
                    self.mu_in_fast[cur_idx],
                    float(self.w_ema_fast[cur_idx]),
                )
                _, frob_slow_cur, pr_slow_cur = _centered_hankel_observables(
                    self.C_slow[cur_idx],
                    self.mu_out_slow[cur_idx],
                    self.mu_in_slow[cur_idx],
                    float(self.w_ema_slow[cur_idx]),
                )
                m_fast_cur = (frob_fast_cur / (frob_fast_cur + 0.14)) * (1.0 if pr_fast_cur > 1.35 else 0.0)
                m_slow_cur = (frob_slow_cur / (frob_slow_cur + 0.14)) * (1.0 if pr_slow_cur > 1.35 else 0.0)
                if not self._holo_has_op:
                    self.holo_fast_maturity = m_fast_cur
                    self.holo_slow_maturity = m_slow_cur
                else:
                    self.holo_fast_maturity = min(self.holo_fast_maturity, m_fast_cur)
                    self.holo_slow_maturity = min(self.holo_slow_maturity, m_slow_cur)
                self._holo_has_op = True
            else:
                self.holo_strength *= 0.25
                self.holo_fast_maturity = 0.0
                self.holo_slow_maturity = 0.0
                self._holo_has_op = False

        # Push onto fixed-depth episode delay line (max 3 steps, ZERO counts!)
        self._delay_sites.append(int(cur_idx))
        self._delay_z.append(z_cur.copy())
        self._delay_h_before.append(h_before_cur)
        self._delay_h_slow_before.append(h_slow_before_cur)
        self._delay_u_fast.append(u_fast_step.copy())
        self._delay_u_slow.append(u_slow_step.copy())
        self._delay_matter_w.append(float(m_cur))
        max_d = int(cfg.max_backtransport_depth)
        if len(self._delay_z) > max_d:
            self._delay_sites.pop(0)
            self._delay_z.pop(0)
            self._delay_h_before.pop(0)
            self._delay_h_slow_before.pop(0)
            self._delay_u_fast.pop(0)
            self._delay_u_slow.pop(0)
            self._delay_matter_w.pop(0)

        self._prev_idx = cur_idx
        self.last_contra_surprise = float(contra_surp)
        self.last_holo_surprise = float(holo_contra_surp)
        self.last_s2f_gate = float(gate_s2f)
        self.last_gauge_s2f_gate = float(gate_gauge_s2f)

        settle_info: dict[str, float] = {"steps": 0.0, "max_k_mat_err": 0.0, "max_k_gauge_err": 0.0}
        if update_plasticity:
            st_n = (
                cfg.settle_steps_per_step
                if settle_steps is None
                else _check_int(settle_steps, "settle_steps", lo=0, hi=100)
            )
            if st_n > 0:
                settle_info = self.step_geodesic_settle(st_n)

        return {
            "committed": True,
            "reafferent_clamped": False,
            "opaque_token": opq_cur,
            "vocab_size": self.vocab_size,
            "gamma_gauge": float(self.gamma_gauge[cur_idx]),
            "contra_surprise": float(contra_surp),
            "holo_surprise": float(holo_contra_surp),
            "gate_gauge_s2f": float(gate_gauge_s2f),
            "settle_info": settle_info,
        }

    def predict_pre_reveal(
        self,
        prev_external_token: Optional[str | int] = None,
        *,
        context_tokens: Optional[Sequence[str | int]] = None,
        cut_holo_gauge: bool = False,
        cut_gauge_clr_pooling: bool = False,
        cut_transport_u: bool = False,
        cut_chiral_a: bool = False,
        cut_symmetric_k: bool = False,
        cut_context_r: bool = False,
        cut_cavity_psi: bool = False,
    ) -> LivingNonAbelianReadout:
        """
        Strictly pre-reveal, `0`-bit read-only unified Hamiltonian readout (`E(w) = -<z_w, F_t>`).
        When `context_tokens` is provided, rolls a disposable read-only clone along `context_tokens`
        with `update_plasticity=False` (exact `0`-bit parent immutability!), optionally with
        `cut_gauge_clr_pooling=True` to ablate `K_gauge` synonym pooling cleanly!
        """
        dig_before = self.state_digest()
        v = self.vocab_size
        if v == 0:
            return LivingNonAbelianReadout({}, {}, None, 0.0, {}, 0.0, target_label_accessed=False)

        if context_tokens is not None:
            cl = self.clone()
            if cut_gauge_clr_pooling:
                cl._refresh_gauge_operators_and_gates(use_gauge_clr_pooling=False)
            cl.reset_episode_boundary()
            for tok in context_tokens:
                if str(tok) not in cl._external_to_opaque:
                    # Unknown token in read-only probe -> uniform fallback without mutating parent
                    p_unif = np.full(v, 1.0 / float(v), dtype=np.float64)
                    probs = {self._opaque_to_external[self.tokens[i]]: float(p_unif[i]) for i in range(v)}
                    energies = {self._opaque_to_external[self.tokens[i]]: 0.0 for i in range(v)}
                    _require(self.state_digest() == dig_before, "predict_pre_reveal mutated substrate!")
                    return LivingNonAbelianReadout(probs, energies, min(probs.keys()), 0.0, {}, 0.0, False)
                cl.observe_blank_slate_token(tok, update_plasticity=False)
            out = cl.predict_pre_reveal(
                cut_holo_gauge=cut_holo_gauge,
                cut_gauge_clr_pooling=False,
                cut_transport_u=cut_transport_u,
                cut_chiral_a=cut_chiral_a,
                cut_symmetric_k=cut_symmetric_k,
                cut_context_r=cut_context_r,
                cut_cavity_psi=cut_cavity_psi,
            )
            _require(self.state_digest() == dig_before, "predict_pre_reveal mutated substrate!")
            return out

        if prev_external_token is None:
            u = self._prev_idx
        else:
            opq = self._external_to_opaque.get(str(prev_external_token))
            u = None if opq is None else self.tok2idx.get(opq)

        if u is None or self.config.frozen_body:
            p_unif = np.full(v, 1.0 / float(v), dtype=np.float64)
            probs = {self._opaque_to_external[self.tokens[i]]: float(p_unif[i]) for i in range(v)}
            energies = {self._opaque_to_external[self.tokens[i]]: 0.0 for i in range(v)}
            _require(self.state_digest() == dig_before, "predict_pre_reveal mutated substrate!")
            return LivingNonAbelianReadout(
                probs_by_token=probs,
                energies_by_token=energies,
                top_token=min(probs.keys()),
                field_norm=0.0,
                channel_norms={
                    "holo_gauge": 0.0,
                    "transport_u": 0.0,
                    "chiral_a": 0.0,
                    "symmetric_k": 0.0,
                    "context_r": 0.0,
                    "cavity_psi": 0.0,
                },
                holo_strength=0.0,
                target_label_accessed=False,
            )

        cfg = self.config
        z_u = self.Z[u]
        pkt = self._compute_packet_weights(z_u)
        f_sat = float(cfg.field_sat_scale)
        m_sat = float(cfg.transport_sat_scale)
        h_sat = float(cfg.holo_sat_scale)

        def _phys_sat(vec: np.ndarray, sat_scale: float) -> tuple[float, np.ndarray]:
            _, nrm, unit = fp_dot_norm(vec)
            if nrm <= _EPS:
                return 0.0, np.zeros(self.dim, dtype=np.float64)
            gain = nrm / (nrm + sat_scale)
            return nrm, np.ascontiguousarray(gain * unit, dtype=np.float64)

        # Channel 0 (NEW Layer 1): Living Non-Abelian Path-Ordered Holonomy field `h_holo`!
        _, h_nrm, h_unit = fp_dot_norm(self.h_holo)
        if (not cut_holo_gauge) and (not cfg.single_global_u_only) and h_nrm > 1e-8 and self.holo_strength > 1e-6:
            hs = float(self.holo_strength)
            n_holo = hs * h_nrm
            f_holo = np.ascontiguousarray((n_holo / (n_holo + h_sat)) * h_unit, dtype=np.float64)
        else:
            n_holo, f_holo = 0.0, np.zeros(self.dim, dtype=np.float64)

        # Channel 1: Global Polar O(D) 1-hop transport `U_global_fast z_u`
        m_norm = float(np.linalg.norm(self.M_fast))
        if (not cut_transport_u) and m_norm > 1e-8:
            _, _, u_dir = fp_dot_norm(self.U_global_fast @ z_u)
            n_u = m_norm
            f_u = np.ascontiguousarray((m_norm / (m_norm + m_sat)) * u_dir, dtype=np.float64)
        else:
            n_u, f_u = 0.0, np.zeros(self.dim, dtype=np.float64)

        # Channel 2: Living chiral antisymmetric bond field `Z^T (A_fast pkt)`
        if (not cut_chiral_a) and float(np.linalg.norm(self.A_fast)) > 1e-8:
            n_a, f_a = _phys_sat(self.Z.T @ (self.A_fast @ pkt), f_sat)
        else:
            n_a, f_a = 0.0, np.zeros(self.dim, dtype=np.float64)

        # Channel 4: Continuous leaky right-context echo `R_fast`
        if (not cut_context_r) and float(np.linalg.norm(self.R_fast)) > 1e-8:
            r_field = 0.72 * self.R_fast[u] + 0.28 * (self.R_fast.T @ pkt)
            n_r, f_r = _phys_sat(r_field, f_sat)
        else:
            n_r, f_r = 0.0, np.zeros(self.dim, dtype=np.float64)

        # Channel 5: Living cavity trajectory field `U_global_fast psi_t`
        psi_norm = float(np.linalg.norm(self.psi))
        if (not cut_cavity_psi) and psi_norm > 1e-8 and m_norm > 1e-8:
            n_psi, f_psi = _phys_sat((m_norm / (m_norm + m_sat)) * (self.U_global_fast @ self.psi), f_sat)
        else:
            n_psi, f_psi = 0.0, np.zeros(self.dim, dtype=np.float64)

        # Channel 3: Conserved living symmetric semantic bond resonance `Z^T (K_mat_fast (Z f_seed))`
        f_seed = (
            float(cfg.w_holo_gauge) * f_holo
            + float(cfg.w_transport_u) * f_u
            + float(cfg.w_chiral_a) * f_a
            + float(cfg.w_context_r) * f_r
            + float(cfg.w_cavity_psi) * f_psi
        )
        if (not cut_symmetric_k) and float(np.linalg.norm(f_seed)) > 1e-8 and float(np.linalg.norm(self.K_mat_fast)) > 1e-8:
            k_act = np.maximum(self.Z @ f_seed, 0.0)
            n_k, f_k = _phys_sat(self.Z.T @ (self.K_mat_fast @ k_act), f_sat)
        else:
            n_k, f_k = 0.0, np.zeros(self.dim, dtype=np.float64)

        field_vec = (
            float(cfg.w_holo_gauge) * f_holo
            + float(cfg.w_transport_u) * f_u
            + float(cfg.w_chiral_a) * f_a
            + float(cfg.w_symmetric_k) * f_k
            + float(cfg.w_context_r) * f_r
            + float(cfg.w_cavity_psi) * f_psi
        )
        _, f_norm, f_hat = fp_dot_norm(field_vec)
        eff_beta = float(cfg.readout_beta) * (f_norm / (f_norm + 0.70)) if f_norm > _EPS else 0.0
        probs_arr, energies_arr = fp_gibbs_field_readout(self.Z, f_hat if f_norm > _EPS else field_vec, beta=eff_beta)

        probs = {self._opaque_to_external[self.tokens[i]]: float(probs_arr[i]) for i in range(v)}
        energies = {self._opaque_to_external[self.tokens[i]]: float(energies_arr[i]) for i in range(v)}
        top_idx = min(range(v), key=lambda i: (-float(probs_arr[i]), self._opaque_to_external[self.tokens[i]]))
        top_ext = self._opaque_to_external[self.tokens[top_idx]]

        _require(self.state_digest() == dig_before, "predict_pre_reveal mutated substrate!")
        return LivingNonAbelianReadout(
            probs_by_token=probs,
            energies_by_token=energies,
            top_token=top_ext,
            field_norm=float(f_norm),
            channel_norms={
                "holo_gauge": float(n_holo),
                "transport_u": float(n_u),
                "chiral_a": float(n_a),
                "symmetric_k": float(n_k),
                "context_r": float(n_r),
                "cavity_psi": float(n_psi),
            },
            holo_strength=float(self.holo_strength),
            target_label_accessed=False,
        )

    def probe_nonabelian_holonomy_clone(
        self,
        state_token: str | int,
        op_a_token: str | int,
        op_b_token: str | int,
        ref_token: Optional[str | int] = None,
    ) -> dict[str, float]:
        """
        `0`-bit read-only disposable-clone non-Abelian path-order holonomy perturbation probe:
          - Applies opposite operator paths `(op_a -> op_b)` vs `(op_b -> op_a)` to `state_token`
            using Primitive 10 (`fp_clone_holonomy_commutator_probe`).
          - Also returns exact Yang-Mills matrix commutator norm `||[U_a, U_b]||_F`!
        """
        dig_before = self.state_digest()
        os_ = self._external_to_opaque.get(str(state_token))
        oa = self._external_to_opaque.get(str(op_a_token))
        ob = self._external_to_opaque.get(str(op_b_token))
        if os_ is None or oa is None or ob is None:
            return {"commutator_displacement": 0.0, "signed_handedness": 0.0, "matrix_commutator_frob": 0.0}
        ia = self.tok2idx[oa]
        ib = self.tok2idx[ob]
        is_ = self.tok2idx[os_]
        q_ref = None
        if ref_token is not None:
            or_ = self._external_to_opaque.get(str(ref_token))
            if or_ is not None:
                q_ref = self.Z[self.tok2idx[or_]]
        ua = self.U_eff[ia]
        ub = self.U_eff[ib]
        disp, signed = fp_clone_holonomy_commutator_probe(ua, ub, self.Z[is_], q_ref)
        comm_frob = float(np.linalg.norm(ua @ ub - ub @ ua, ord="fro"))
        _require(self.state_digest() == dig_before, "probe_nonabelian_holonomy_clone mutated substrate!")
        return {
            "commutator_displacement": float(disp),
            "signed_handedness": float(signed),
            "matrix_commutator_frob": float(comm_frob),
        }

    def probe_order_handedness_clone(
        self,
        token_a: str | int,
        token_b: str | int,
        pivot_token: str | int,
        *,
        dt: float = 0.1,
        n_free_steps: int = 3,
    ) -> float:
        """`0`-bit read-only disposable-clone Betti-Onsager chiral probe via Primitive 7."""
        dig_before = self.state_digest()
        oa = self._external_to_opaque.get(str(token_a))
        ob = self._external_to_opaque.get(str(token_b))
        ov = self._external_to_opaque.get(str(pivot_token))
        if oa is None or ob is None or ov is None:
            return 0.0
        score = fp_clone_betti_onsager_probe(
            self.Z,
            self.K_mat_fast,
            self.A_fast,
            self.Z[self.tok2idx[oa]],
            self.Z[self.tok2idx[ob]],
            self.Z[self.tok2idx[ov]],
            dt=dt,
            n_free_steps=n_free_steps,
        )
        _require(self.state_digest() == dig_before, "probe_order_handedness_clone mutated substrate!")
        return float(score)

    def same_birth_receipt(self) -> dict[str, Any]:
        """Emit an `O(D)` + `det(Q) = -1` invariant same-birth receipt."""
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
            "schema": "cartan.phase9b.layer1_nonabelian_gauge.same_birth_receipt.v1",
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


def audit_living_nonabelian_gauge_purity(
    substrate: Optional[LivingNonAbelianGaugeSubstrate] = None,
) -> dict[str, Any]:
    """Gate A automated AST + live-state purity audit reusing Phase 9's zero-count auditor."""
    res = audit_pure_geometric_substrate_purity(
        substrate=substrate,  # type: ignore[arg-type]
        source_path=Path(__file__).resolve(),
    )
    res["layer1_primitives_count"] = (
        RUST_U7_LAYER1_GAUGE_SPEC["base_primitives_count"]
        + len(RUST_U7_LAYER1_GAUGE_SPEC["layer1_primitives"])
    )
    return res
