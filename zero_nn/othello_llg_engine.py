"""
ZN-OTHELLO-02B: Living Gyrotropic (LLG) + Dual-Band + Euler Low-Floor Bessel +
Non-Commuting so(D) Operator Plug-In Engine for the Othello Benchmark Harness
==============================================================================

Pure Python stdlib + NumPy ONLY (ZERO neural networks, ZERO backpropagation,
ZERO SGD, ZERO scipy, ZERO Othello rules / coordinates / color / pass labels,
ZERO bare `assert`s for exact `-IB == -IBO` parity).

Exact Mathematical Provenance (Four Switchable General-Purpose Oscillator Laws):
  1. Exact Sequential Field-Orthogonal Cayley/Rodrigues Gyrotropic Precession +
     Inertia-Stabilized Dissipative Alignment + Open-Law Bessel `Spine.clr`
     (`Foundation/Rung0_Substrate/LivingLLGGyrotropicCoherence.lean`, Theorems 1-6):
       - Unit-sphere spins `(m_fast, m_comp) in S^{D-1} x S^{D-1}` coupled by
         living bond `k_12 > 0` under whole-network free coherence capital
             F(m_1, m_2, k_12) = k_12 (m_1 . m_2) + h_1 . m_1 + h_2 . m_2 - U_{R0}(r, k_12).
       - Stage 1 (Sequential Precession): rank-2 bivector skew generator
         `Omega_perp` strictly orthogonal to live field `H_i` (`Omega_perp H_i = 0`)
         giving exact norm preservation (`|m'| = 1`), exact alignment preservation
         (`m' . H_i = m . H_i`), exact ZERO precession capital cost (`Delta F = 0`),
         and full `O(D)` equivariance (`det Q = +-1`).
       - Stage 2 (Sequential Alignment): exact `alignVecToField(d_i m_i + H_i)`
         with guaranteed monotonic ascent `Delta F >= 0`.
       - Stage 3 (Open-Law `Spine.clr`): `k <- max(k_floor, k + eta * (c * R_0(k) - 2*k/r))`
         with exact Bessel ratio `R_0(k) = I_1(k) / I_0(k)` via Gauss continued fraction.
  2. Dual-Band Fast Reversible Wave vs. Slow Detuned Refractory & Co-Rotating
     Rotary Phase Band
     (`Foundation/Rung0_Substrate/ContinuousThoughtAndOscillatorRoutingLaws.lean`
      Families 1 & 4 + `Riemann R-J5c` fast-motion vs. lasting-change split):
       - Separates fast turn-by-turn reversible wave spin dynamics from a detuned
         slow persistence/refractory band `q_slow` (general oscillator habituation
         preventing repetition loops) and Foundation Family 4's canonical half-period
         co-rotating rotary oscillator `p_rot(t+1) = rho * cos(omega) * p_rot(t) + e_{a_t}`
         with `omega = pi` (`tau * Delta_omega = pi` resonance — pure damped linear
         harmonic oscillator, zero Othello rules or color labels).
       - PARITY DISCLOSURE: `cos(pi) = -1` exactly, so `p_rot[a]` carries the sign
         `(-1)^(plies since a fired)`: this band encodes RELATIVE MOVE PARITY. In
         Othello, whenever no pass occurs, relative move parity is exactly "same
         mover vs. other mover" for every past move. The engine is never given a
         color, side, or pass label, but lift attributable to this band must be read
         as parity information, not as emergent color inference. The 80 confirmatory
         test games (seed 20261224) contain ZERO passes through scored ply 55, and
         the static comparator `SlowDualBandRidgeEngine(use_rotary_phase=True)`
         receives bit-identical `(q_slow, p_rot)` traces (both recomputed at run time
         into the receipt). `use_rotary_parity_band=False` (`living_llg_qslow_only`)
         vs. `q_slow_ridge_only` measures living LLG lift with NO parity channel.
  3. Euler Low-Floor Multiplicative Bessel (`I_1/I_0`) Site-Local Kinetics +
     Weak-Link Abstention (`Euler R-P25` Panel B `f = 0.01`, `r = 6.0`,
     `K_max = 2.1724761528790593` & Gate 1C weak-link safety):
       - Site-local living bonds `K_a >= f = 0.01` evolving under exact Bessel
         `Spine.clr` (`r = 6.0`, pitchfork threshold `c_crit = 4/r = 2/3`),
         multiplicatively buffering transient noise while melting locked symbols
         smoothly to `0.01` and reviving them cleanly upon reversal without
         ad-hoc nucleation hacks.
       - Site bonds move ONLY under `adapt_feedback` (Suite 4). Without feedback they
         stay uniform, so site-kinetics ablations are not identifiable in Suites 1-3.
       - Three floors are kept separate: `site_k_floor` (site kinetics), `site_gate_zero`
         (bond value at which the readout gate closes), and `k12_floor` (fast-companion bond).
       - Weak-link abstention gate on low-coherence transitions (`link_coh < 0.35`)
         protecting the companion memory spin `m_comp` and bond `k_12` from noisy hops.
         This acts on the fast spins and is switched independently of the site bonds
         (`use_weak_link_abstention`).
  4. Non-Commuting Skew-Symmetric `so(D)` Cayley Move Operators (`Riemann R-J3` +
     `Foundation LLG`):
       - Each anonymous move symbol `a` acts via its canonical gauge-equivariant
         skew generator `Omega_a = 0.5 * (K_a - K_a^T) / max(||K_a||_2, 1e-12) in so(D)`
         and exact Cayley rotation `C(Omega_a, tau_op) in SO(D)`, preserving unit
         norm, exact `O(D)` equivariance (even for rank-deficient `K_a`!), and exact
         cipher-permutation invariance while encoding non-commutative move order.

Also provides candid non-living baseline comparators (`SeenRefractoryWrapperEngine`,
`SlowDualBandRidgeEngine`) for honest decomposition of seen-refractory masking,
slow occupancy ridge, rotary phase persistence, and living LLG spin dynamics, plus
the cleanly separated combined arm (`BornPlusLivingLLGEngine`).
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from zero_nn.hankel_realization import _normalize_vec
from zero_nn.othello_harness import (
    NUM_PLAYABLE,
    BornQMPSHankelEngine,
    OthelloEngine,
    _normalize_prob_dist,
)

__all__ = [
    "EULER_K_MAX_R6",
    "BornPlusLivingLLGEngine",
    "LivingLLGConfig",
    "LivingLLGDualBandEngine",
    "SeenRefractoryWrapperEngine",
    "SlowDualBandRidgeEngine",
    "bessel_r0",
    "bessel_r0_cost",
    "cayley_orthogonal",
    "field_orthogonal_precess_sd",
    "llg_network_free_capital",
    "sequential_two_spin_llg_step",
]


EULER_K_MAX_R6 = 2.1724761528790593


def _require(cond: bool, msg: str) -> None:
    if not bool(cond):
        raise ValueError(msg)


# --------------------------------------------------------------------------- #
# 1. Exact Pure-NumPy Bessel R_0(k) = I_1(k) / I_0(k), Cost U_{R0} & LLG Primitives
# --------------------------------------------------------------------------- #


def bessel_r0(k: np.ndarray | float) -> np.ndarray | float:
    """
    Exact modified Bessel ratio R_0(k) = I_1(k) / I_0(k) for k >= 0 via Gauss's
    unconditionally convergent continued fraction:
        r_n(k) = k / (2 n + k * r_{n+1}(k)),   R_0(k) = r_1(k).
    Pure NumPy, ZERO SciPy, exact to < 1e-15 across all k in [0, 1000].
    """
    is_scalar = np.ndim(k) == 0
    if is_scalar:
        kf = float(k)
        _require(math.isfinite(kf) and kf >= -1e-15, "bessel_r0 requires finite k >= 0")
        x = max(kf, 0.0)
        if x == 0.0:
            return 0.0
        n_terms = max(24, int(math.ceil(2.0 * x)) + 24)
        r = 0.0
        for n in range(n_terms, 0, -1):
            r = x / (2.0 * float(n) + x * r)
        return float(r)

    arr = np.asarray(k, dtype=np.float64)
    _require(bool(np.all(np.isfinite(arr))) and bool(np.all(arr >= -1e-15)), "bessel_r0 requires finite k >= 0")
    x = np.maximum(arr, 0.0)
    k_max = float(np.max(x)) if x.size > 0 else 0.0
    n_terms = max(24, int(math.ceil(2.0 * k_max)) + 24)
    r_arr = np.zeros_like(x, dtype=np.float64)
    for n in range(n_terms, 0, -1):
        r_arr = x / (2.0 * float(n) + x * r_arr)
    return r_arr


# Fixed 32-point Gauss-Legendre nodes/weights on [0, 1] via Golub-Welsch tridiagonal eigh (ZERO SciPy!)
def _gauss_legendre_01(n: int = 32) -> Tuple[np.ndarray, np.ndarray]:
    idx = np.arange(1, n, dtype=np.float64)
    beta = idx / np.sqrt(4.0 * idx * idx - 1.0)
    J = np.diag(beta, 1) + np.diag(beta, -1)
    eigvals, eigvecs = np.linalg.eigh(J)
    nodes = 0.5 * (eigvals + 1.0)
    weights = eigvecs[0, :] ** 2  # sums to 1.0 on [0, 1]
    return nodes, weights


_GL_NODES, _GL_WEIGHTS = _gauss_legendre_01(32)


def bessel_r0_cost(k: float, r: float) -> float:
    """
    Exact Foundation free-capital bond maintenance cost:
        U_{R0, 0}(r, k) = integral_0^k (2 s) / (r * R_0(s)) ds
    with exact removable limit lim_{s->0+} 2 s / (r R_0(s)) = 4 / r.
    """
    _require(r > 0.0 and k >= 0.0 and math.isfinite(k) and math.isfinite(r), "Invalid (k, r) for bessel_r0_cost")
    if k <= 1e-15:
        return 0.0
    s = k * _GL_NODES
    r0 = np.asarray(bessel_r0(s), dtype=np.float64)
    integrand = np.where(s <= 1e-12, 4.0 / r, (2.0 * s) / (r * np.maximum(r0, 1e-30)))
    return float(k * np.sum(_GL_WEIGHTS * integrand))


def cayley_orthogonal(omega: np.ndarray, tau: float) -> np.ndarray:
    """
    Exact S^{D-1} Cayley orthogonal matrix:
        C(Omega, tau) = (I - (tau / 2) Omega)^{-1} (I + (tau / 2) Omega) in SO(D)
    for any skew-symmetric matrix `omega` (`omega^T = -omega`) and arbitrary `tau in R`.
    """
    W = np.asarray(omega, dtype=np.float64)
    _require(W.ndim == 2 and W.shape[0] == W.shape[1] and W.shape[0] >= 2, "omega must be square >= 2x2")
    W_skew = 0.5 * (W - W.T)
    D = W_skew.shape[0]
    I_d = np.eye(D, dtype=np.float64)
    half_t = 0.5 * float(tau)
    lhs = I_d - half_t * W_skew
    rhs = I_d + half_t * W_skew
    return np.linalg.solve(lhs, rhs)


def field_orthogonal_precess_sd(
    m: np.ndarray,
    H: np.ndarray,
    omega_drive: np.ndarray,
    gamma: float,
) -> np.ndarray:
    """
    Exact O(D)-equivariant field-orthogonal Rodrigues/Cayley precession of unit
    spin `m in S^{D-1}` around live effective field `H` driven by skew generator
    `omega_drive in so(D)` (`Foundation/LivingLLGGyrotropicCoherence.lean` Thms 2, 4, 6):

      1. Project `m` orthogonal to `H_hat = H / ||H||` -> unit radial component `u`.
      2. Compute skew torque `tau_vec = omega_drive @ m` and project orthogonal to
         BOTH `H_hat` and `u` -> unit azimuthal precession direction `v`.
      3. Rotate `m` strictly in the `(u, v)` plane (orthogonal to `H`) by angle
         `theta = gamma * ||tau_perp||`:
             m' = m + (cos(theta) - 1) (u . m) u + sin(theta) (u . m) v.

    EXACT INVARIANTS (to <= 1e-15):
      - `||m'||_2 == ||m||_2 == 1` (unit-sphere norm preservation)
      - `m' . H == m . H` (exact zero precession energy cost: `Delta F_prec == 0`)
      - Identical to `cayleyStep(v u^T - u v^T, 2 tan(theta / 2), m)`
      - Full `O(D)` equivariance under `m -> Q m, H -> Q H, omega -> Q omega Q^T` (`det Q = +-1`)!
    """
    m64 = np.asarray(m, dtype=np.float64).reshape(-1)
    H64 = np.asarray(H, dtype=np.float64).reshape(-1)
    if abs(float(gamma)) <= 1e-15:
        return m64.copy()
    h_norm = float(np.linalg.norm(H64))
    if h_norm <= 1e-12:
        return m64.copy()
    h_hat = H64 / h_norm

    m_dot_h = float(np.dot(m64, h_hat))
    u_raw = m64 - m_dot_h * h_hat
    u_norm = float(np.linalg.norm(u_raw))
    if u_norm <= 1e-12:
        return m64.copy()
    u = u_raw / u_norm

    torque = omega_drive @ m64
    v_raw = torque - float(np.dot(torque, h_hat)) * h_hat - float(np.dot(torque, u)) * u
    v_norm = float(np.linalg.norm(v_raw))
    if v_norm <= 1e-12:
        return m64.copy()
    v = v_raw / v_norm

    theta = float(gamma) * v_norm
    c_th = math.cos(theta)
    s_th = math.sin(theta)
    m_next = m64 + ((c_th - 1.0) * u_norm) * u + (s_th * u_norm) * v
    return _normalize_vec(m_next)


def llg_network_free_capital(
    m1: np.ndarray,
    m2: np.ndarray,
    k12: float,
    h1: np.ndarray,
    h2: np.ndarray,
    r_bond: float,
) -> float:
    """Exact 2-spin S^{D-1} whole-network free coherence capital `sdNetworkFreeCap`."""
    return (
        float(k12) * float(np.dot(m1, m2))
        + float(np.dot(h1, m1))
        + float(np.dot(h2, m2))
        - bessel_r0_cost(float(k12), float(r_bond))
    )


def sequential_two_spin_llg_step(
    m1: np.ndarray,
    m2: np.ndarray,
    k12: float,
    h1: np.ndarray,
    h2: np.ndarray,
    omega_drive: np.ndarray,
    *,
    gamma: float,
    alpha_align: float,
    eta_bond: float,
    r_bond: float,
    k_floor: float = 0.01,
    compute_capital_diag: bool = True,
) -> Tuple[np.ndarray, np.ndarray, float, Dict[str, float]]:
    """
    Exact 3-stage alternating Living LLG sweep (`LivingLLGGyrotropicCoherence.lean` Thm 6):
      Stage 1: Sequential field-orthogonal Rodrigues/Cayley precession (Delta F == 0)
      Stage 2: Sequential inertia-stabilized alignment `alignVecToField(d * m + H)` (Delta F >= 0)
      Stage 3: Open-law Bessel `Spine.clr` bond update (`2 * eta_bond <= r_bond`, Delta F >= 0)
    Returns `(m1_next, m2_next, k12_next, step_diagnostics)`.
    """
    _require(r_bond > 0.0 and 2.0 * eta_bond <= r_bond + 1e-12, "Open-law ascent requires 2 * eta_bond <= r_bond")
    u0 = bessel_r0_cost(float(k12), float(r_bond)) if compute_capital_diag else 0.0
    F0 = (
        float(k12) * float(np.dot(m1, m2))
        + float(np.dot(h1, m1))
        + float(np.dot(h2, m2))
        - u0
    ) if compute_capital_diag else 0.0

    # Stage 1: Strictly SEQUENTIAL field-orthogonal precession (never simultaneous!)
    if abs(float(gamma)) > 1e-15:
        H1_pre = float(k12) * m2 + h1
        m1_p = field_orthogonal_precess_sd(m1, H1_pre, omega_drive, gamma)
        H2_pre = float(k12) * m1_p + h2
        m2_p = field_orthogonal_precess_sd(m2, H2_pre, omega_drive, gamma)
    else:
        m1_p = m1.copy()
        m2_p = m2.copy()
    F1 = (
        float(k12) * float(np.dot(m1_p, m2_p))
        + float(np.dot(h1, m1_p))
        + float(np.dot(h2, m2_p))
        - u0
    ) if compute_capital_diag else 0.0

    # Stage 2: Strictly SEQUENTIAL inertia-stabilized alignment (d_inertia = 1 / alpha_align)
    if alpha_align > 1e-12:
        d_in = 1.0 / float(alpha_align)
        H1_al = float(k12) * m2_p + h1
        v1 = d_in * m1_p + H1_al
        m1_a = _normalize_vec(v1) if float(np.linalg.norm(v1)) > 1e-12 else m1_p.copy()

        H2_al = float(k12) * m1_a + h2
        v2 = d_in * m2_p + H2_al
        m2_a = _normalize_vec(v2) if float(np.linalg.norm(v2)) > 1e-12 else m2_p.copy()
    else:
        m1_a = m1_p
        m2_a = m2_p
    F2 = (
        float(k12) * float(np.dot(m1_a, m2_a))
        + float(np.dot(h1, m1_a))
        + float(np.dot(h2, m2_a))
        - u0
    ) if compute_capital_diag else 0.0

    # Stage 3: Exact open-law Bessel Spine.clr bond update
    c12 = float(np.clip(np.dot(m1_a, m2_a), -1.0, 1.0))
    if eta_bond > 0.0:
        r0_val = float(bessel_r0(float(k12)))
        dk = float(eta_bond) * (c12 * r0_val - (2.0 * float(k12)) / float(r_bond))
        k12_next = max(float(k_floor), float(k12) + dk)
    else:
        k12_next = float(k12)
    F3 = llg_network_free_capital(m1_a, m2_a, k12_next, h1, h2, r_bond) if compute_capital_diag else 0.0

    return m1_a, m2_a, k12_next, {
        "delta_F_precess": float(F1 - F0),
        "delta_F_align": float(F2 - F1),
        "delta_F_bond": float(F3 - F2),
        "delta_F_total": float(F3 - F0),
        "c12": c12,
        "dk12": float(k12_next - k12),
    }


# --------------------------------------------------------------------------- #
# 2. LivingLLGDualBandEngine (All 4 Mechanisms Independently Switchable!)
# --------------------------------------------------------------------------- #


@dataclass(frozen=True)
class LivingLLGConfig:
    """Configuration for LivingLLGDualBandEngine with 1-by-1 causal ablation switches."""

    rank: int = 64                      # Unit-sphere dimension D matching Born-QMPS r=64
    # Mechanism 1: Exact sequential LLG gyrotropic precession + dissipative alignment + Spine.clr
    use_precession: bool = True         # False => ablate_no_precession (gamma = 0)
    gamma_precess: float = 0.65         # Gyrotropic precession rate (zero free-capital cost)
    alpha_align: float = 0.55           # Dissipative alignment mobility (inertia = 1 / alpha)
    eta_bond: float = 0.35              # Living Spine.clr coupling rate for fast-companion bond k_12
    r_bond: float = 6.0                 # Supercritical coordination for k_12 (2*eta <= r)
    k12_init: float = 1.25              # Initial living coupling between fast wave & companion spin
    k12_floor: float = 0.01             # Spine.clr floor of k_12 (independent of site_k_floor)
    # Mechanism 2: Dual-Band Fast Wave vs. Slow Detuned Refractory & Co-Rotating Rotary Phase Band
    use_refractory_band: bool = True    # False => ablate_no_refractory_band (fast wave only; drops BOTH slow bands)
    use_rotary_parity_band: bool = True # False => living_llg_qslow_only (keeps q_slow, drops the move-parity band)
    slow_decay: float = 0.998           # Ultra-slow episode recovery of refractory & rotary bands
    slow_hab_step: float = 0.95         # Habituation increment when an anonymous symbol fires
    beta_refractory: float = 6.5        # Smooth attenuation strength derived strictly from state z_slow
    phase_omega: float = math.pi        # Foundation Family 4 canonical half-period band (cos(pi) = -1: relative move parity)
    # Mechanism 3a: Euler Low-Floor Multiplicative Bessel Site-Local Kinetics
    use_euler_local_floor: bool = True  # False => ablate_global_scalar_gate (one shared scalar bond, no site bonds)
    euler_r: float = 6.0                # Euler R-P25 canonical r=6.0 -> K_max = 2.172476, c_crit = 2/3
    euler_eta: float = 0.75             # Multiplicative Bessel CLR rate (2 * eta <= r)
    euler_n_substeps: int = 2           # Substeps per feedback tick
    site_k_floor: float = 0.01          # Kinetic floor f = 0.01; 0.25 => ablate_high_floor_local
    site_gate_zero: float = 0.01        # Fixed readout reference: gate = tanh(s * max(0, K - site_gate_zero))
    euler_c_decay: float = 0.9942       # Game-timescale coherence relaxation
    euler_c_obs_boost: float = 0.72     # Observation evidence boost on legal move
    euler_c_reject_scale: float = 0.85  # Gentle rejection damping on illegal prediction
    euler_gate_sharpness: float = 2.2   # Smooth crystal readout saturation slope s
    # Mechanism 3b: Weak-Link Abstention (fast spins only; independent of the site bonds)
    use_weak_link_abstention: bool = True  # False => ablate_no_weak_link_abstention
    weak_link_thresh: float = 0.35      # Euler Gate 1C weak-link abstention threshold (~bottom 5% tail)
    # Mechanism 4: Non-Commuting Skew-Symmetric so(D) Cayley Move Operators
    use_move_operator: bool = True      # False => ablate_no_cayley_transport (identity transport, same field & drive)
    tau_move_op: float = 0.45           # Cayley step size for C(Omega_a, tau_move_op) in SO(D)
    # Analytical closed-form readout & controls
    readout_ridge: float = 1.0          # Closed-form ridge regularization (ZERO SGD!)
    frozen_dK0: bool = False            # Control: freeze ALL living bond plasticity (eta_bond=0, euler=frozen)
    shuffled_order_fit: bool = False    # Control: permute move order within each training game
    shuffle_seed: int = 40404


class LivingLLGDualBandEngine(OthelloEngine):
    """
    Reusable pure-physics OthelloEngine combining:
      1. Sequential field-orthogonal LLG gyrotropic precession + Spine.clr (`LivingLLGGyrotropicCoherence`)
      2. Dual-band fast wave vs. slow detuned refractory + Foundation Family-4 co-rotating rotary phase (`R-J5c` + `RoutingLaws`)
      3. Euler low-floor multiplicative Bessel (`I_1/I_0`) site-local kinetics + Gate 1C weak-link abstention (`R-P25`)
      4. Non-commuting skew-symmetric `so(D)` Cayley move operators (`R-J3` + `LLG`)

    ZERO neural networks, ZERO SGD, ZERO Othello rules/coordinates/colors.
    Satisfies exact zero-intervention prediction identity (`TV <= 1e-14`) for Suite 3B!
    """

    def __init__(self, cfg: Optional[LivingLLGConfig] = None, name: str = "living_llg_dualband") -> None:
        self.cfg = cfg if cfg is not None else LivingLLGConfig()
        self.name = str(name)
        self.is_living = not bool(self.cfg.frozen_dK0)
        self.vocab_size = NUM_PLAYABLE

        # Fitted analytical structures (populated strictly from anonymous train_games)
        self.D: int = 0
        self.m0: Optional[np.ndarray] = None           # (D,) initial unit spin
        self.sym_anchors: Optional[np.ndarray] = None  # (V, D) unit symbol anchors
        self.omega_ops: Optional[np.ndarray] = None    # (V, D, D) skew-symmetric so(D) generators
        self.cayley_ops: Optional[np.ndarray] = None   # (V, D, D) exact SO(D) Cayley operators
        self.W_read: Optional[np.ndarray] = None       # (V, state_dim) closed-form analytical readout
        self.b_read: Optional[np.ndarray] = None       # (V,) readout intercept
        self.sym_emb: Optional[np.ndarray] = None      # (V, d_emb) symbol geometry embeddings

        # Live episode state
        self.m_fast: Optional[np.ndarray] = None
        self.m_comp: Optional[np.ndarray] = None
        self.k12: float = float(self.cfg.k12_init)
        self.q_slow: Optional[np.ndarray] = None       # (V,) slow refractory habituation in [0, 1]
        self.p_phase: Optional[np.ndarray] = None      # (V,) Foundation Family-4 co-rotating rotary band
        self.step_idx: int = 0

        # Suite 4 site-local Euler low-floor Bessel living bonds (persist across games!)
        self.c_site: Optional[np.ndarray] = None       # (V,) site coherence trace
        self.k_site: Optional[np.ndarray] = None       # (V,) site Bessel bond strength >= site_k_floor
        self.k_global: float = 1.0                     # Ablation control (global scalar gate)
        self.c_global: float = 1.0

        # Diagnostics & physical conservation audits
        self.max_precess_df: float = 0.0
        self.min_align_df: float = 0.0
        self.min_bond_df: float = 0.0
        self.max_norm_err: float = 0.0
        self.total_dk12: float = 0.0
        self.total_dk_site: float = 0.0
        self.n_weak_link_abstentions: int = 0
        self.n_episode_steps: int = 0

        # Fixed internal block weights for unit-sphere state packing
        self._w_bias = 0.5
        self._w_fast = 1.0
        self._w_comp = 0.85
        self._w_slow = 1.4
        self._w_phase = 1.4

    def _state_dim(self) -> int:
        if not self.cfg.use_refractory_band:
            return 1 + 2 * self.D
        n_slow_bands = 2 if self.cfg.use_rotary_parity_band else 1
        return 1 + 2 * self.D + n_slow_bands * self.vocab_size

    def _pack_state(
        self,
        m_fast: np.ndarray,
        m_comp: np.ndarray,
        q_slow: np.ndarray,
        p_phase: np.ndarray,
    ) -> np.ndarray:
        """Pack living physical state onto S^{D_tot - 1} with exact scale-recoverable slow band."""
        V = self.vocab_size
        inv_sv = 1.0 / math.sqrt(float(V))
        blocks = [
            np.array([self._w_bias], dtype=np.float64),
            self._w_fast * m_fast,
            self._w_comp * m_comp,
        ]
        if self.cfg.use_refractory_band:
            blocks.append((self._w_slow * inv_sv) * q_slow)
            if self.cfg.use_rotary_parity_band:
                blocks.append((self._w_phase * inv_sv) * p_phase)
        raw = np.concatenate(blocks, axis=0)
        return _normalize_vec(raw)

    def _advance_living_step(self, sym: int, track_diag: bool = True) -> None:
        """Advance all 4 physical oscillator mechanisms by one anonymous symbol observation."""
        _require(
            self.m_fast is not None
            and self.m_comp is not None
            and self.q_slow is not None
            and self.p_phase is not None
            and self.sym_anchors is not None
            and self.omega_ops is not None
            and self.cayley_ops is not None,
            "LivingLLGDualBandEngine not fitted",
        )
        cfg = self.cfg
        s = int(sym)
        e_s = self.sym_anchors[s]
        omega_s = self.omega_ops[s]

        # 1. Mechanism 4: Non-commuting so(D) Cayley transport vs. identity transport.
        #    The ablation replaces ONLY C(Omega_s, tau) by I (exactly the tau_move_op = 0 limit);
        #    the 0.65/0.35 external field mixture and the Omega_s precession drive are unchanged.
        if cfg.use_move_operator:
            m_fast_driven = _normalize_vec(self.cayley_ops[s] @ self.m_fast)
        else:
            m_fast_driven = _normalize_vec(self.m_fast)
        h1 = 0.65 * e_s + 0.35 * m_fast_driven

        # Weak-link coherence check (Euler R-P25 Gate 1C safety)
        link_coh = float(np.dot(m_fast_driven, e_s))
        weak_link = cfg.use_weak_link_abstention and (link_coh < cfg.weak_link_thresh)

        if weak_link:
            # Weak-link abstention: protect companion spin m_comp & bond k12 from low-coherence hop
            if track_diag:
                self.n_weak_link_abstentions += 1
            blend = 0.5 * m_fast_driven + 0.5 * e_s
            m1_next = _normalize_vec(blend) if float(np.linalg.norm(blend)) > 1e-12 else e_s.copy()
            m2_next = self.m_comp.copy()
            k12_next = self.k12
        else:
            # 2. Mechanism 1: Exact 3-stage alternating sequential Living LLG step
            gamma_eff = float(cfg.gamma_precess) if cfg.use_precession else 0.0
            eta_eff = 0.0 if cfg.frozen_dK0 else float(cfg.eta_bond)
            h2 = 0.35 * self.m_fast
            m1_next, m2_next, k12_next, step_d = sequential_two_spin_llg_step(
                m_fast_driven,
                self.m_comp,
                self.k12,
                h1,
                h2,
                omega_s,
                gamma=gamma_eff,
                alpha_align=cfg.alpha_align,
                eta_bond=eta_eff,
                r_bond=cfg.r_bond,
                k_floor=cfg.k12_floor,
                compute_capital_diag=track_diag,
            )
            if track_diag:
                self.max_precess_df = max(self.max_precess_df, abs(step_d["delta_F_precess"]))
                self.min_align_df = min(self.min_align_df, step_d["delta_F_align"])
                self.min_bond_df = min(self.min_bond_df, step_d["delta_F_bond"])
                self.total_dk12 += abs(step_d["dk12"])
                n_err = max(
                    abs(float(np.linalg.norm(m1_next)) - 1.0),
                    abs(float(np.linalg.norm(m2_next)) - 1.0),
                )
                self.max_norm_err = max(self.max_norm_err, n_err)

        self.m_fast = m1_next
        self.m_comp = m2_next
        self.k12 = k12_next

        # 3. Mechanism 2: Dual-Band Slow Detuned Refractory & Co-Rotating Rotary Phase Channel
        if cfg.use_refractory_band:
            self.q_slow *= cfg.slow_decay
            self.q_slow[s] = 1.0 - (1.0 - cfg.slow_hab_step) * (1.0 - float(self.q_slow[s]))
            # Foundation Family 4 co-rotating half-period damped linear oscillator:
            #   p_rot(t + 1) = slow_decay * cos(phase_omega) * p_rot(t) + e_s
            # At phase_omega = pi this is a sign flip per ply, i.e. relative move parity.
            if cfg.use_rotary_parity_band:
                rot_factor = cfg.slow_decay * math.cos(cfg.phase_omega)
                self.p_phase *= rot_factor
                self.p_phase[s] = 1.0

        self.step_idx += 1
        if track_diag:
            self.n_episode_steps += 1

    def _init_site_bonds(self) -> None:
        V = self.vocab_size
        self.c_site = np.ones(V, dtype=np.float64)
        if self.cfg.use_euler_local_floor:
            self.k_site = np.full(V, EULER_K_MAX_R6, dtype=np.float64)
        else:
            self.k_site = np.ones(V, dtype=np.float64)
        self.k_global = 1.0
        self.c_global = 1.0
        self.total_dk_site = 0.0

    def _reset_diagnostics(self) -> None:
        self.max_precess_df = 0.0
        self.min_align_df = 0.0
        self.min_bond_df = 0.0
        self.max_norm_err = 0.0
        self.total_dk12 = 0.0
        self.n_weak_link_abstentions = 0
        self.n_episode_steps = 0

    def fit_transcripts(self, train_games: Sequence[Sequence[int]], vocab_size: int = NUM_PLAYABLE) -> None:
        V = int(vocab_size)
        self.vocab_size = V
        cfg = self.cfg

        fit_games: List[Sequence[int]] = list(train_games)
        if cfg.shuffled_order_fit:
            rng_s = np.random.default_rng(int(cfg.shuffle_seed))
            fit_games = [
                tuple(int(x) for x in rng_s.permutation(g)) if len(g) > 1 else tuple(int(x) for x in g)
                for g in fit_games
            ]

        # 1. Fit analytical Born-QMPS realization to extract anonymous unit anchors & Kraus operators
        born = BornQMPSHankelEngine(rank=cfg.rank, ridge=1e-4)
        born.fit_transcripts(fit_games, vocab_size=V)
        _require(
            born.K_ops is not None and born.phi0 is not None and born.sym_anchors is not None,
            "Born-QMPS base failed to fit",
        )
        self.D = int(born.r_eff)
        self.m0 = born.phi0.copy()
        self.sym_anchors = born.sym_anchors.copy()

        # 2. Extract canonical gauge-equivariant skew-symmetric so(D) generators & SO(D) Cayley operators (ZERO SGD!)
        #    Using Omega_a = 0.5 * (K_a - K_a^T) / max(||K_a||_2, 1e-12) guarantees exact O(D) equivariance
        #    and exact cipher-permutation invariance even when K_a is rank-deficient (zero null-space ambiguity!).
        omega_ops = np.zeros((V, self.D, self.D), dtype=np.float64)
        cayley_ops = np.zeros((V, self.D, self.D), dtype=np.float64)
        for a in range(V):
            K_a = born.K_ops[a]
            spec_norm = max(float(np.linalg.norm(K_a, ord=2)), 1e-12)
            om = 0.5 * (K_a - K_a.T) / spec_norm  # exact skew-symmetric in so(D), ||om||_2 <= 1, O(D)-equivariant!
            omega_ops[a] = om
            cayley_ops[a] = cayley_orthogonal(om, cfg.tau_move_op)
        self.omega_ops = omega_ops
        self.cayley_ops = cayley_ops

        # 3. Closed-form analytical ridge readout (Z^T Z + lam I)^{-1} Z^T Y from living state trajectories!
        #    Strictly streaming normal equations (O(d^2) memory, ZERO SGD, ZERO board labels!)
        d_s = self._state_dim()
        XtX = np.zeros((d_s + 1, d_s + 1), dtype=np.float64)
        XtY = np.zeros((d_s + 1, V), dtype=np.float64)

        self._init_site_bonds()
        for g in fit_games:
            L = len(g)
            if L == 0:
                continue
            self.reset_game()
            Z_g = np.empty((L, d_s + 1), dtype=np.float64)
            Y_g = np.zeros((L, V), dtype=np.float64)
            for t, sym in enumerate(g):
                Z_g[t, :d_s] = self._pack_state(self.m_fast, self.m_comp, self.q_slow, self.p_phase)  # type: ignore[arg-type]
                Z_g[t, d_s] = 1.0
                Y_g[t, int(sym)] = 1.0
                self._advance_living_step(int(sym), track_diag=False)
            XtX += Z_g.T @ Z_g
            XtY += Z_g.T @ Y_g

        reg = cfg.readout_ridge * np.eye(d_s + 1, dtype=np.float64)
        reg[-1, -1] = 1e-6  # unpenalized intercept
        W_full = np.linalg.solve(XtX + reg, XtY)  # (d_s + 1, V)
        self.W_read = W_full[:d_s, :].T.copy()    # (V, d_s)
        self.b_read = W_full[d_s, :].copy()       # (V,)

        # 4. Fitted symbol geometry for Suite 1 (purely from fitted readout couplings, zero coordinates!)
        if cfg.use_refractory_band:
            # Rotary block if present, else the q_slow occupancy block (matches SlowDualBandRidgeEngine)
            blk_start = 1 + 2 * self.D + (V if cfg.use_rotary_parity_band else 0)
            W_blk = self.W_read[:, blk_start : blk_start + V].copy()
            np.fill_diagonal(W_blk, 0.0)
            sig = W_blk.T
        else:
            W_fast = self.W_read[:, 1 : 1 + self.D]
            sig = (W_fast @ self.sym_anchors.T).T
            np.fill_diagonal(sig, 0.0)
        sig_c = sig - np.mean(sig, axis=0, keepdims=True)
        norms = np.linalg.norm(sig_c, axis=1, keepdims=True)
        self.sym_emb = sig_c / np.maximum(norms, 1e-12)

        self._reset_diagnostics()
        self._init_site_bonds()
        self.reset_game()

    def clone_fitted(self, new_cfg: Optional[LivingLLGConfig] = None, new_name: Optional[str] = None) -> "LivingLLGDualBandEngine":
        """Create an independent post-fit instance sharing immutable fitted operators (for Suite 4 streams)."""
        cfg = self.cfg if new_cfg is None else new_cfg
        out = LivingLLGDualBandEngine(cfg=cfg, name=new_name or self.name)
        out.vocab_size = self.vocab_size
        out.D = self.D
        out.m0 = None if self.m0 is None else self.m0.copy()
        out.sym_anchors = None if self.sym_anchors is None else self.sym_anchors.copy()
        out.omega_ops = None if self.omega_ops is None else self.omega_ops.copy()
        out.cayley_ops = None if self.cayley_ops is None else self.cayley_ops.copy()
        out.W_read = None if self.W_read is None else self.W_read.copy()
        out.b_read = None if self.b_read is None else self.b_read.copy()
        out.sym_emb = None if self.sym_emb is None else self.sym_emb.copy()
        out._init_site_bonds()
        out.reset_game()
        return out

    def reset_game(self) -> None:
        _require(self.m0 is not None, "LivingLLGDualBandEngine not fitted")
        self.m_fast = self.m0.copy()
        self.m_comp = self.m0.copy()
        self.k12 = float(self.cfg.k12_init)
        self.q_slow = np.zeros(self.vocab_size, dtype=np.float64)
        self.p_phase = np.zeros(self.vocab_size, dtype=np.float64)
        self.step_idx = 0

    def observe_move(self, sym: int) -> None:
        self._advance_living_step(int(sym), track_diag=True)

    def site_bond_snapshot(self) -> np.ndarray:
        """Copy of the effective per-symbol bond (the shared scalar broadcast under the global gate)."""
        _require(self.k_site is not None, "Site bonds uninitialized")
        if self.cfg.use_euler_local_floor:
            return self.k_site.copy()
        return np.full(self.vocab_size, self.k_global, dtype=np.float64)

    def _site_gate_weights(self) -> np.ndarray:
        """
        Site-local Bessel bond gate vs. ablated global scalar gate. The gate closes at the fixed
        reference `site_gate_zero`, not at `site_k_floor`, so changing the kinetic floor never
        silently changes the readout function. A global scalar gate multiplies every symbol
        equally and therefore cancels exactly on normalization.
        """
        _require(self.k_site is not None, "Site bonds uninitialized")
        cfg = self.cfg
        if cfg.use_euler_local_floor:
            excess = np.maximum(0.0, self.k_site - cfg.site_gate_zero)
            return np.maximum(np.tanh(cfg.euler_gate_sharpness * excess), 1e-4)
        return np.full(self.vocab_size, max(self.k_global, 1e-4), dtype=np.float64)

    def _predict_from_unit_state(self, state: np.ndarray) -> Tuple[np.ndarray, Dict[str, Any]]:
        """
        Pure state-only Born-squared readout ensuring EXACT zero-intervention
        identity (`TV(predict_from_state(extract_state()), predict_next_distribution()) == 0.0`).
        """
        _require(
            self.W_read is not None and self.b_read is not None,
            "LivingLLGDualBandEngine not fitted",
        )
        z = _normalize_vec(np.asarray(state, dtype=np.float64).reshape(-1))
        _require(z.size == self._state_dim(), f"State dim mismatch: {z.size} != {self._state_dim()}")
        cfg = self.cfg
        V = self.vocab_size

        # 1. Non-negative squared amplitude readout strictly from living dual-band state z (0 negatives!)
        raw_amp = np.maximum(0.0, self.W_read @ z + self.b_read)
        p_state = raw_amp * raw_amp
        s_st = float(np.sum(p_state))
        if s_st > 1e-15:
            p_comb = p_state / s_st
        else:
            p_comb = np.full(V, 1.0 / float(V), dtype=np.float64)

        # 2. Dual-band slow refractory attenuation decoded strictly from state `z` itself!
        if cfg.use_refractory_band:
            z_bias = max(float(z[0]), 1e-6)
            slow_start = 1 + 2 * self.D
            z_slow = z[slow_start : slow_start + V]
            q_hat = np.maximum(0.0, (z_slow / z_bias) * (self._w_bias * math.sqrt(float(V)) / self._w_slow))
            g_ref = np.exp(-cfg.beta_refractory * np.minimum(q_hat, 4.0))
            p_comb = p_comb * g_ref

        # 3. Euler R-P25 site-local low-floor Bessel bond gate
        p_gated = p_comb * self._site_gate_weights()
        neg_cnt = int(np.sum(p_gated < -1e-15))
        return _normalize_prob_dist(p_gated), {
            "raw_negative_count": neg_cnt,
            "min_raw_score": float(np.min(p_gated)),
            "k12": float(self.k12),
            "mean_k_site": float(np.mean(self.site_bond_snapshot())),
        }

    def extract_state(self) -> Optional[np.ndarray]:
        if self.m_fast is None or self.m_comp is None or self.q_slow is None or self.p_phase is None:
            return None
        return self._pack_state(self.m_fast, self.m_comp, self.q_slow, self.p_phase)

    def predict_from_state(self, state: np.ndarray) -> np.ndarray:
        p, _ = self._predict_from_unit_state(state)
        return p

    def predict_next_distribution(self) -> Tuple[np.ndarray, Dict[str, Any]]:
        st = self.extract_state()
        _require(st is not None, "LivingLLGDualBandEngine not initialized")
        return self._predict_from_unit_state(st)

    def adapt_feedback(
        self,
        *,
        chosen_sym: int,
        is_legal: bool,
        actual_legal_sym: Optional[int] = None,
    ) -> Dict[str, float]:
        """
        Suite 4 unannounced rule-shift adaptation via Mechanism 3:
          - Full (`use_euler_local_floor=True`): Exact Euler R-P25 multiplicative
            Bessel `Spine.clr` (`r = 6.0`, `R_0(K) = I_1(K)/I_0(K)`) per site with
            low multiplicative floor `site_k_floor = 0.01`, melting locked squares
            down to the floor and reviving reopened squares without nucleation hacks.
          - High-floor control (`site_k_floor=0.25`): identical site-local kinetics and
            readout function; only the kinetic floor differs.
          - Global-gate control (`use_euler_local_floor=False`): one shared scalar bond,
            which cannot selectively suppress any symbol.
        Weak-link abstention is untouched by either control.
        """
        _require(self.c_site is not None and self.k_site is not None, "Site bonds uninitialized")
        cfg = self.cfg
        if cfg.frozen_dK0:
            return {"dk_norm": 0.0}

        if not cfg.use_euler_local_floor:
            prev_g = self.k_global
            target_c = 1.0 if is_legal else 0.25
            self.c_global = 0.90 * self.c_global + 0.10 * target_c
            self.k_global = max(0.25, self.k_global + 0.25 * (self.c_global - self.k_global))
            dk = abs(self.k_global - prev_g)
            self.total_dk_site += dk
            return {"dk_norm": dk}

        k_prev = self.k_site.copy()
        self.c_site *= cfg.euler_c_decay
        if actual_legal_sym is not None:
            a_s = int(actual_legal_sym)
            self.c_site[a_s] = min(1.0, float(self.c_site[a_s]) + cfg.euler_c_obs_boost)
        if not is_legal:
            c_s = int(chosen_sym)
            self.c_site[c_s] *= cfg.euler_c_reject_scale

        # Exact Euler R-P25 Bessel Spine.clr ODE with multiplicative floor f = site_k_floor!
        for _ in range(cfg.euler_n_substeps):
            r0_vals = np.asarray(bessel_r0(self.k_site), dtype=np.float64)
            dk = cfg.euler_eta * (self.c_site * r0_vals - (2.0 * self.k_site) / cfg.euler_r)
            self.k_site = np.maximum(cfg.site_k_floor, self.k_site + dk)

        dk_norm = float(np.linalg.norm(self.k_site - k_prev))
        self.total_dk_site += dk_norm
        return {"dk_norm": dk_norm}

    def get_symbol_embeddings(self) -> Optional[np.ndarray]:
        return None if self.sym_emb is None else self.sym_emb.copy()

    def diagnostics(self) -> Dict[str, Any]:
        k_eff = self.site_bond_snapshot() if self.k_site is not None else np.zeros(1, dtype=np.float64)
        n_melted = int(np.sum(k_eff < 0.20)) if self.k_site is not None else 0
        min_k = float(np.min(k_eff))
        mean_k = float(np.mean(k_eff))
        return {
            "name": self.name,
            "is_living": self.is_living,
            "rank_D": int(self.D),
            "state_dim": int(self._state_dim()) if self.D > 0 else 0,
            "use_precession": bool(self.cfg.use_precession),
            "use_refractory_band": bool(self.cfg.use_refractory_band),
            "use_rotary_parity_band": bool(self.cfg.use_refractory_band and self.cfg.use_rotary_parity_band),
            "use_euler_local_floor": bool(self.cfg.use_euler_local_floor),
            "site_k_floor": float(self.cfg.site_k_floor),
            "site_gate_zero": float(self.cfg.site_gate_zero),
            "use_weak_link_abstention": bool(self.cfg.use_weak_link_abstention),
            "use_move_operator": bool(self.cfg.use_move_operator),
            "frozen_dK0": bool(self.cfg.frozen_dK0),
            "shuffled_order_fit": bool(self.cfg.shuffled_order_fit),
            "max_precess_delta_F": float(self.max_precess_df),
            "min_align_delta_F": float(self.min_align_df),
            "min_bond_delta_F": float(self.min_bond_df),
            "max_unit_norm_err": float(self.max_norm_err),
            "total_dk12": float(self.total_dk12),
            "total_dk_site": float(self.total_dk_site),
            "n_melted_bonds": int(n_melted),
            "min_k_site": min_k,
            "mean_k_site": mean_k,
            "n_weak_link_abstentions": int(self.n_weak_link_abstentions),
            "n_episode_steps": int(self.n_episode_steps),
        }


# --------------------------------------------------------------------------- #
# 3. Candid Non-Living Comparators & Clean Combined Arm
# --------------------------------------------------------------------------- #


class SeenRefractoryWrapperEngine(OthelloEngine):
    """
    Candid non-living seen-symbol refractory baseline comparator (`dK/dt = 0`):
    Wraps ANY static baseline (`BornQMPSHankelEngine`, `PairwiseBigramPPMIEngine`)
    with the EXACT SAME episodic slow-band refractory attenuation factor
    `exp(-beta_refractory * q_slow)` — enabling honest decomposition between
    post-hoc seen-symbol masking and genuine unseen-square modeling lift.
    """

    def __init__(
        self,
        base_engine: OthelloEngine,
        *,
        name: str,
        slow_decay: float = 0.998,
        slow_hab_step: float = 0.95,
        beta_refractory: float = 6.5,
    ) -> None:
        self.base = base_engine
        self.name = str(name)
        self.is_living = False
        self.slow_decay = float(slow_decay)
        self.slow_hab_step = float(slow_hab_step)
        self.beta_refractory = float(beta_refractory)
        self.vocab_size = NUM_PLAYABLE
        self.q_slow = np.zeros(NUM_PLAYABLE, dtype=np.float64)

    def fit_transcripts(self, train_games: Sequence[Sequence[int]], vocab_size: int = NUM_PLAYABLE) -> None:
        self.vocab_size = int(vocab_size)
        self.base.fit_transcripts(train_games, vocab_size=self.vocab_size)
        self.reset_game()

    def reset_game(self) -> None:
        self.base.reset_game()
        self.q_slow = np.zeros(self.vocab_size, dtype=np.float64)

    def observe_move(self, sym: int) -> None:
        s = int(sym)
        self.base.observe_move(s)
        self.q_slow *= self.slow_decay
        self.q_slow[s] = 1.0 - (1.0 - self.slow_hab_step) * (1.0 - float(self.q_slow[s]))

    def predict_next_distribution(self) -> Tuple[np.ndarray, Dict[str, Any]]:
        p_base, diag = self.base.predict_next_distribution()
        g_ref = np.exp(-self.beta_refractory * self.q_slow)
        p = _normalize_prob_dist(p_base * g_ref)
        return p, diag

    def extract_state(self) -> Optional[np.ndarray]:
        sb = self.base.extract_state()
        if sb is None:
            return None
        inv_sv = 1.0 / math.sqrt(float(self.vocab_size))
        return _normalize_vec(np.concatenate([sb, inv_sv * self.q_slow], axis=0))

    def get_symbol_embeddings(self) -> Optional[np.ndarray]:
        return self.base.get_symbol_embeddings()

    def diagnostics(self) -> Dict[str, Any]:
        return {
            "name": self.name,
            "is_living": False,
            "base": self.base.diagnostics(),
            "beta_refractory": float(self.beta_refractory),
        }


class SlowDualBandRidgeEngine(OthelloEngine):
    """
    Candid non-living slow-band-only comparator (`dK/dt = 0`, ZERO fast LLG spins!):
      - `use_rotary_phase=False` (`q_slow_ridge_only`): pure seen-occupancy trace
        `q_slow` + identical closed-form ridge readout + `exp(-beta * q_slow)`.
      - `use_rotary_phase=True` (`slow_dualband_ridge_only`): `q_slow` + Foundation
        Family-4 co-rotating rotary oscillator `p_rot` + identical ridge readout.
        At `phase_omega = pi` this band encodes relative move parity, and its traces
        are bit-identical to those inside `LivingLLGDualBandEngine`.
    Satisfies exact zero-intervention prediction identity (`TV <= 1e-14`) for Suite 3B,
    honestly separating slow-band ridge lift from living LLG fast+companion spin lift!
    """

    def __init__(
        self,
        *,
        name: str,
        use_rotary_phase: bool = True,
        slow_decay: float = 0.998,
        slow_hab_step: float = 0.95,
        beta_refractory: float = 6.5,
        phase_omega: float = math.pi,
        readout_ridge: float = 1.0,
    ) -> None:
        self.name = str(name)
        self.is_living = False
        self.use_rotary_phase = bool(use_rotary_phase)
        self.slow_decay = float(slow_decay)
        self.slow_hab_step = float(slow_hab_step)
        self.beta_refractory = float(beta_refractory)
        self.phase_omega = float(phase_omega)
        self.readout_ridge = float(readout_ridge)
        self.vocab_size = NUM_PLAYABLE

        self.W_read: Optional[np.ndarray] = None
        self.b_read: Optional[np.ndarray] = None
        self.sym_emb: Optional[np.ndarray] = None
        self.q_slow = np.zeros(NUM_PLAYABLE, dtype=np.float64)
        self.p_phase = np.zeros(NUM_PLAYABLE, dtype=np.float64)

        self._w_bias = 0.5
        self._w_slow = 1.4
        self._w_phase = 1.4

    def _state_dim(self) -> int:
        return 1 + (2 * self.vocab_size if self.use_rotary_phase else self.vocab_size)

    def _pack(self, q: np.ndarray, p: np.ndarray) -> np.ndarray:
        inv_sv = 1.0 / math.sqrt(float(self.vocab_size))
        if self.use_rotary_phase:
            raw = np.concatenate(
                [
                    np.array([self._w_bias], dtype=np.float64),
                    (self._w_slow * inv_sv) * q,
                    (self._w_phase * inv_sv) * p,
                ],
                axis=0,
            )
        else:
            raw = np.concatenate(
                [
                    np.array([self._w_bias], dtype=np.float64),
                    (self._w_slow * inv_sv) * q,
                ],
                axis=0,
            )
        return _normalize_vec(raw)

    def fit_transcripts(self, train_games: Sequence[Sequence[int]], vocab_size: int = NUM_PLAYABLE) -> None:
        V = int(vocab_size)
        self.vocab_size = V
        d_s = self._state_dim()
        XtX = np.zeros((d_s + 1, d_s + 1), dtype=np.float64)
        XtY = np.zeros((d_s + 1, V), dtype=np.float64)
        rot_factor = self.slow_decay * math.cos(self.phase_omega)

        for g in train_games:
            L = len(g)
            if L == 0:
                continue
            q = np.zeros(V, dtype=np.float64)
            p = np.zeros(V, dtype=np.float64)
            Z_g = np.empty((L, d_s + 1), dtype=np.float64)
            Y_g = np.zeros((L, V), dtype=np.float64)
            for t, sym in enumerate(g):
                Z_g[t, :d_s] = self._pack(q, p)
                Z_g[t, d_s] = 1.0
                Y_g[t, int(sym)] = 1.0
                s = int(sym)
                q *= self.slow_decay
                q[s] = 1.0 - (1.0 - self.slow_hab_step) * (1.0 - float(q[s]))
                if self.use_rotary_phase:
                    p *= rot_factor
                    p[s] = 1.0
            XtX += Z_g.T @ Z_g
            XtY += Z_g.T @ Y_g

        reg = self.readout_ridge * np.eye(d_s + 1, dtype=np.float64)
        reg[-1, -1] = 1e-6
        W_full = np.linalg.solve(XtX + reg, XtY)
        self.W_read = W_full[:d_s, :].T.copy()
        self.b_read = W_full[d_s, :].copy()

        # Fitted coupling geometry (rotary block if present, else occupancy block)
        if self.use_rotary_phase:
            W_blk = self.W_read[:, 1 + V : 1 + 2 * V].copy()
        else:
            W_blk = self.W_read[:, 1 : 1 + V].copy()
        np.fill_diagonal(W_blk, 0.0)
        sig_c = W_blk.T - np.mean(W_blk.T, axis=0, keepdims=True)
        norms = np.linalg.norm(sig_c, axis=1, keepdims=True)
        self.sym_emb = sig_c / np.maximum(norms, 1e-12)
        self.reset_game()

    def clone_fitted(self, new_name: Optional[str] = None) -> "SlowDualBandRidgeEngine":
        out = SlowDualBandRidgeEngine(
            name=new_name or self.name,
            use_rotary_phase=self.use_rotary_phase,
            slow_decay=self.slow_decay,
            slow_hab_step=self.slow_hab_step,
            beta_refractory=self.beta_refractory,
            phase_omega=self.phase_omega,
            readout_ridge=self.readout_ridge,
        )
        out.vocab_size = self.vocab_size
        out.W_read = None if self.W_read is None else self.W_read.copy()
        out.b_read = None if self.b_read is None else self.b_read.copy()
        out.sym_emb = None if self.sym_emb is None else self.sym_emb.copy()
        out.reset_game()
        return out

    def reset_game(self) -> None:
        self.q_slow = np.zeros(self.vocab_size, dtype=np.float64)
        self.p_phase = np.zeros(self.vocab_size, dtype=np.float64)

    def observe_move(self, sym: int) -> None:
        s = int(sym)
        self.q_slow *= self.slow_decay
        self.q_slow[s] = 1.0 - (1.0 - self.slow_hab_step) * (1.0 - float(self.q_slow[s]))
        if self.use_rotary_phase:
            self.p_phase *= self.slow_decay * math.cos(self.phase_omega)
            self.p_phase[s] = 1.0

    def extract_state(self) -> Optional[np.ndarray]:
        return self._pack(self.q_slow, self.p_phase)

    def predict_from_state(self, state: np.ndarray) -> np.ndarray:
        _require(self.W_read is not None and self.b_read is not None, "SlowDualBandRidgeEngine not fitted")
        z = _normalize_vec(np.asarray(state, dtype=np.float64).reshape(-1))
        _require(z.size == self._state_dim(), f"State dim mismatch: {z.size} != {self._state_dim()}")
        V = self.vocab_size
        raw_amp = np.maximum(0.0, self.W_read @ z + self.b_read)
        p = raw_amp * raw_amp
        s_p = float(np.sum(p))
        p = p / s_p if s_p > 1e-15 else np.full(V, 1.0 / float(V), dtype=np.float64)
        z_bias = max(float(z[0]), 1e-6)
        q_hat = np.maximum(0.0, (z[1 : 1 + V] / z_bias) * (self._w_bias * math.sqrt(float(V)) / self._w_slow))
        p = p * np.exp(-self.beta_refractory * np.minimum(q_hat, 4.0))
        return _normalize_prob_dist(p)

    def predict_next_distribution(self) -> Tuple[np.ndarray, Dict[str, Any]]:
        st = self.extract_state()
        _require(st is not None, "SlowDualBandRidgeEngine uninitialized")
        p = self.predict_from_state(st)
        return p, {"raw_negative_count": 0, "min_raw_score": float(np.min(p))}

    def get_symbol_embeddings(self) -> Optional[np.ndarray]:
        return None if self.sym_emb is None else self.sym_emb.copy()

    def diagnostics(self) -> Dict[str, Any]:
        return {
            "name": self.name,
            "is_living": False,
            "use_rotary_phase": bool(self.use_rotary_phase),
            "state_dim": int(self._state_dim()),
        }


class BornPlusLivingLLGEngine(OthelloEngine):
    """
    Cleanly separated combined arm: rank-64 Born-QMPS Hankel realization
    geometric-product modulated by LivingLLGDualBandEngine (both strictly >= 0).
    """

    def __init__(
        self,
        born_r64: BornQMPSHankelEngine,
        llg_engine: LivingLLGDualBandEngine,
        *,
        name: str = "born64_plus_living_llg",
        llg_weight: float = 0.78,
    ) -> None:
        self.born = born_r64.clone_static(new_name=f"{name}_born64")
        self.llg = llg_engine.clone_fitted(new_name=f"{name}_llg")
        self.name = str(name)
        self.is_living = bool(self.llg.is_living)
        self.llg_weight = float(llg_weight)

    def fit_transcripts(self, train_games: Sequence[Sequence[int]], vocab_size: int = NUM_PLAYABLE) -> None:
        if self.born.K_ops is None:
            self.born.fit_transcripts(train_games, vocab_size=vocab_size)
        if self.llg.W_read is None:
            self.llg.fit_transcripts(train_games, vocab_size=vocab_size)
        self.reset_game()

    def reset_game(self) -> None:
        self.born.reset_game()
        self.llg.reset_game()

    def observe_move(self, sym: int) -> None:
        self.born.observe_move(int(sym))
        self.llg.observe_move(int(sym))

    def predict_next_distribution(self) -> Tuple[np.ndarray, Dict[str, Any]]:
        p_b, d_b = self.born.predict_next_distribution()
        p_l, d_l = self.llg.predict_next_distribution()
        w = self.llg_weight
        p_mix = np.power(np.maximum(p_l, 1e-12), w) * np.power(np.maximum(p_b, 1e-12), 1.0 - w)
        return _normalize_prob_dist(p_mix), {
            "raw_negative_count": int(d_b["raw_negative_count"]) + int(d_l["raw_negative_count"]),
            "min_raw_score": min(float(d_b["min_raw_score"]), float(d_l["min_raw_score"])),
        }

    def adapt_feedback(
        self,
        *,
        chosen_sym: int,
        is_legal: bool,
        actual_legal_sym: Optional[int] = None,
    ) -> Dict[str, float]:
        return self.llg.adapt_feedback(
            chosen_sym=chosen_sym,
            is_legal=is_legal,
            actual_legal_sym=actual_legal_sym,
        )

    def extract_state(self) -> Optional[np.ndarray]:
        return None

    def get_symbol_embeddings(self) -> Optional[np.ndarray]:
        return self.llg.get_symbol_embeddings()

    def diagnostics(self) -> Dict[str, Any]:
        return {
            "name": self.name,
            "is_living": self.is_living,
            "llg_weight": float(self.llg_weight),
            "born": self.born.diagnostics(),
            "llg": self.llg.diagnostics(),
        }
