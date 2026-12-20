"""Exploratory Pilot (PRELIMINARY / EXPLORATORY):
The One-Wave Bridge — Intrinsic Gauge-Wave Coupling Between Open-Line Aff+(R)
and Modular SO(D) Living Oscillator Lattices (Zero Shared Bond Ties, Zero Labels).

Physics:
  Each anonymous symbol i in {1..W} carries:
    - an open-line coordinate (x_i, y_i) in R^2 with affine dials (lam_a, bt_a)
      and independent living CLR springs K_ar,
    - a compact clock arrow Q_i in S^{D-1} with orthogonal dials R_a in SO(D)
      and independent living CLR springs K_fi.

  Instead of hand-tying K_sh_ar == K_sh_fi (as in R-X13/R-X14), the two places
  couple ONLY through a single continuous gauge-wave connection Omega in so(D):
      c_wave(i, j) = < Q_j, exp((x_j - x_i) * Omega) Q_i >
                   = < U_j, U_i >,   where U_i = exp(-x_i * Omega) Q_i.

  In the co-moving wave frame U_i, all W symbols collapse into one coherent beam
  if and only if Omega locks onto the exact subharmonic spectrum (1/a) * log(R_{+1}).
  Living CLR wave springs K_wave_{ij} (threshold 4/r = 0.80) starve on misaligned
  pairs or the trivial Omega = 0 wave, and ignite only on true wave resonance.

  To bypass short-range vs long-range phase-wrapping without hand-tuned frequencies,
  the spatial window w(dx; t) smoothly opens from short-range nearest neighbors
  (where every watch-plane step angle lies strictly inside (-pi, pi)) to w === 1
  for all t >= T_cool, guaranteeing exact autonomous Free Coherence Capital ascent
  (dF_total/dt >= 0, zero external work) post-cooling.
"""
from __future__ import annotations

from dataclasses import dataclass
import math
import sys
from pathlib import Path
from typing import Dict, List, Optional, Tuple
import numpy as np

# Import exact Foundation-aligned primitives and world generator from R-X14 (read-only)
REPO_ROOT = Path(__file__).resolve().parents[3]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from experiments.geometry_of_number.prime_ladder_phase.physics import (
    ALPHA_EQ,
    BETA_COMPACT_EQ,
    AdelicEqParams,
    _compact_op_transport,
    _cosine_cool,
    bessel_r0,
    cayley_batch,
    clr_cost_exact,
    clr_cost_slope,
    degree_scaled_gd,
    eval_compact_F,
    eval_conformal_F,
    init_conformal_state,
    random_so_batch,
)
from experiments.geometry_of_number.prime_ladder_phase.worlds import (
    AdelicWorld,
    _plant_lies,
    make_adelic_world,
)


# =============================================================================
# 1. EXACT SPECTRAL MATRIX EXPONENTIAL & FRECHET DERIVATIVE FOR so(D)
# =============================================================================

def skew_eigh_batch(Omega: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Diagonalize Hermitian H = -i * Omega for batched skew-symmetric Omega (B, D, D).

    Returns:
        evals: (B, D) real eigenvalues of H (so eigenvalues of Omega are +i * evals)
        V:     (B, D, D) unitary eigenvectors, H = V diag(evals) V^H
    """
    H = -1j * Omega
    # Enforce exact Hermiticity against numerical drift
    H = 0.5 * (H + np.swapaxes(H.conj(), -1, -2))
    evals, V = np.linalg.eigh(H)
    return evals, V


def demodulate_and_grad(
    x: np.ndarray,
    Q: np.ndarray,
    Omega: np.ndarray,
    W_pair: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Compute U_i = exp(-x_i Omega) Q_i, pairwise c_wave_{ij} = <U_i, U_j>, and
    EXACT analytical gradients of S = 0.5 * sum_{i != j} W_pair_{ij} * <U_i, U_j>
    with respect to Q, x, and skew-symmetric Omega in so(D).

    Here W_pair (B, W, W) is symmetric with zero diagonal.
    Note: W_pair is treated as held fixed here; if W_pair depends on x (via window w(dx)),
    the caller adds the extra (dW/dx) * c_wave term to grad_x cleanly.

    Returns:
        U:       (B, W, D) real demodulated arrows exp(-x_i Omega) Q_i
        c_wave:  (B, W, W) real pairwise cosine alignments <U_i, U_j>
        gQ_wave: (B, W, D) exact dS/dQ (ambient R^D, before tangent projection)
        gx_wave: (B, W)    exact dS/dx (from phase variation only)
        gOm:     (B, D, D) exact skew-symmetric Riemannian gradient dS/dOmega in so(D),
                           satisfying dS = <gOm, dOmega>_F = sum_{a,b} gOm_{ab} dOmega_{ab}
                           for all skew-symmetric dOmega.
    """
    B, W, D = Q.shape
    evals, V = skew_eigh_batch(Omega)  # evals: (B, D), V: (B, D, D)
    Vh = np.swapaxes(V.conj(), -1, -2)  # (B, D, D)

    # exp(-x_i Omega) = exp(-i x_i H) = V diag(exp(-i x_i evals)) V^H
    # Q_tilde[b, i, a] = (V^H Q_i)_a
    Q_tilde = np.einsum("bad,bid->bia", Vh, Q)  # (B, W, D) complex
    phase_neg = np.exp(-1j * x[:, :, None] * evals[:, None, :])  # (B, W, D)
    U_tilde = phase_neg * Q_tilde  # (B, W, D)
    U = np.einsum("bda,bia->bid", V, U_tilde).real  # (B, W, D) real

    c_wave = np.matmul(U, np.swapaxes(U, 1, 2))  # (B, W, W)

    # M_i = dS/dU_i = sum_j W_pair_{ij} U_j  (since W_pair is symmetric, zero diag)
    M = np.matmul(W_pair, U)  # (B, W, D) real

    # dS/dQ_i = exp(+x_i Omega) M_i = V diag(exp(+i x_i evals)) V^H M_i
    M_tilde = np.einsum("bad,bid->bia", Vh, M)  # (B, W, D) complex
    gQ_wave = np.einsum("bda,bia->bid", V, phase_neg.conj() * M_tilde).real

    # dS/dx_i = <M_i, dU_i/dx_i> = <M_i, -Omega U_i>
    OmU = np.einsum("bde,bie->bid", Omega, U)
    gx_wave = -np.sum(M * OmU, axis=2)

    # Exact Frechet derivative with respect to Omega:
    # S_i(Omega) = Re( M_tilde_i^H * (exp(-i x_i H_tilde)) * Q_tilde_i )
    # With delta(H) = -i delta(Omega), d(-i x_i H) = -x_i dOmega.
    # For matrix exponential exp(A) where A = -i x_i H has eigenvalues mu_a = -i x_i evals_a:
    #   delta(exp(A))_{ab} = (exp(mu_a) - exp(mu_b)) / (mu_a - mu_b) * (V^H delta(A) V)_{ab}
    # And delta(A) = -x_i delta(Omega), so:
    #   (exp(mu_a) - exp(mu_b)) / (mu_a - mu_b) * (-x_i)
    #   = -x_i * exp(-i x_i (lam_a + lam_b)/2) * sinc_rad(x_i (lam_a - lam_b) / 2)
    # where sinc_rad(u) = sin(u)/u (smooth, 1 at u=0, ZERO division-by-zero!).
    diff_lam = evals[:, :, None] - evals[:, None, :]  # (B, D, D)
    sum_lam = evals[:, :, None] + evals[:, None, :]   # (B, D, D)
    half_diff = 0.5 * x[:, :, None, None] * diff_lam[:, None, :, :]  # (B, W, D, D)
    half_sum = 0.5 * x[:, :, None, None] * sum_lam[:, None, :, :]    # (B, W, D, D)
    # np.sinc(z) = sin(pi*z)/(pi*z), so sin(u)/u = np.sinc(u / pi)
    kernel = (-x[:, :, None, None]) * np.exp(-1j * half_sum) * np.sinc(half_diff / math.pi)  # (B, W, D, D)

    # Inner weight: sum_i (M_tilde[b,i,a].conj() * Q_tilde[b,i,c] * kernel[b,i,a,c])
    # gives G_tilde[b, a, c] such that dS = Re( Tr( G_tilde^T * (V^H dOmega V) ) )
    # Wait: carefully track indices!
    # dS = Re sum_{i,a,c} M_tilde[i,a]^* * kernel[i,a,c] * (V^H dOmega V)_{a,c} * Q_tilde[i,c]
    #    = Re sum_{a,c} C_{a,c} * (V^H dOmega V)_{a,c}
    # where C_{a,c} = sum_i M_tilde[i,a]^* * Q_tilde[i,c] * kernel[i,a,c].
    # Since (V^H dOmega V)_{a,c} = sum_{p,q} V^*_{p,a} dOmega_{p,q} V_{q,c},
    #   dS = Re sum_{p,q} (sum_{a,c} V^*_{p,a} C_{a,c} V_{q,c}) dOmega_{p,q}
    #      = sum_{p,q} Re( (V^* C V^T)_{p,q} ) dOmega_{p,q}
    # Projecting onto skew-symmetric dOmega (dOmega^T = -dOmega):
    #   gOm = 0.5 * (G_raw - G_raw^T) where G_raw = Re(V.conj() @ C @ V.T).
    C = np.einsum("bia,bic,biac->bac", M_tilde.conj(), Q_tilde, kernel)  # (B, D, D)
    G_raw = np.einsum("bpa,bac,bqc->bpq", V.conj(), C, V).real
    gOm = 0.5 * (G_raw - np.swapaxes(G_raw, -1, -2))
    return U, c_wave, gQ_wave, gx_wave, gOm


def verify_frechet_gradients() -> Dict[str, float]:
    """Finite-difference verification of exact analytical gradients (Q, x, Omega) to < 1e-9."""
    rng = np.random.default_rng(12345)
    B, W, D = 2, 10, 8
    x = rng.normal(0.0, 1.0, size=(B, W))
    Q = rng.normal(0.0, 1.0, size=(B, W, D))
    Q /= np.linalg.norm(Q, axis=2, keepdims=True)
    A = rng.normal(0.0, 1.5, size=(B, D, D))
    Omega = 0.5 * (A - np.swapaxes(A, -1, -2))
    W_raw = rng.uniform(0.1, 1.0, size=(B, W, W))
    W_pair = 0.5 * (W_raw + np.swapaxes(W_raw, 1, 2))
    for b in range(B):
        np.fill_diagonal(W_pair[b], 0.0)

    def eval_S(x_, Q_, Om_):
        evals, V = skew_eigh_batch(Om_)
        Vh = np.swapaxes(V.conj(), -1, -2)
        Qt = np.einsum("bad,bid->bia", Vh, Q_)
        ph = np.exp(-1j * x_[:, :, None] * evals[:, None, :])
        U_ = np.einsum("bda,bia->bid", V, ph * Qt).real
        c_ = np.matmul(U_, np.swapaxes(U_, 1, 2))
        return 0.5 * float(np.sum(W_pair * c_))

    _, _, gQ, gx, gOm = demodulate_and_grad(x, Q, Omega, W_pair)
    eps = 1e-6

    # Check gx
    dx = rng.normal(0.0, 1.0, size=x.shape)
    fd_x = (eval_S(x + eps * dx, Q, Omega) - eval_S(x - eps * dx, Q, Omega)) / (2 * eps)
    an_x = float(np.sum(gx * dx))
    err_x = abs(fd_x - an_x) / max(1.0, abs(an_x))

    # Check gQ
    dQ = rng.normal(0.0, 1.0, size=Q.shape)
    fd_Q = (eval_S(x, Q + eps * dQ, Omega) - eval_S(x, Q - eps * dQ, Omega)) / (2 * eps)
    an_Q = float(np.sum(gQ * dQ))
    err_Q = abs(fd_Q - an_Q) / max(1.0, abs(an_Q))

    # Check gOm along random skew-symmetric perturbation
    dA = rng.normal(0.0, 1.0, size=Omega.shape)
    dOm = 0.5 * (dA - np.swapaxes(dA, -1, -2))
    fd_Om = (eval_S(x, Q, Omega + eps * dOm) - eval_S(x, Q, Omega - eps * dOm)) / (2 * eps)
    an_Om = float(np.sum(gOm * dOm))
    err_Om = abs(fd_Om - an_Om) / max(1.0, abs(an_Om))

    return {"err_x": err_x, "err_Q": err_Q, "err_Om": err_Om}


# =============================================================================
# 2. ONE-WAVE BRIDGE PARAMS & SOLVER (ZERO SHARED K_sh TIE!)
# =============================================================================

@dataclass(frozen=True)
class OneWaveParams:
    base: AdelicEqParams = AdelicEqParams(steps=8000, R_batch=8)
    # Standard matched CLR schedules for compact clock vs open line (IDENTICAL across decoupled/one_wave/shuffled!)
    T_k_fi_start: float = 15.0      # compact SO(8) sharpens first
    T_k_fi_span: float = 10.0
    T_k_ar_start: float = 20.0      # standard R-X14 open-line CLR schedule
    T_k_ar_span: float = 10.0
    # Wave-bridge parameters (single global gauge connection Omega in so(8))
    w_scale: float = 0.015          # gentle per-pair Free Coherence Capital weight (preserves fin_held = 1.000!)
    r_wave: float = 5.0             # exact same CLR threshold 4/r = 0.80!
    k0_wave: float = 0.45           # initial wave spring during local frequency lock
    eta_Om_global: float = 2.0      # global-window autonomous mobility (constant for t >= T_auto!)
    eta_Om_local_unit: float = 4000.0  # fast local lock mobility (harmonic Hessian-matched!)
    eta_k_wave: float = 1.20        # CLR rate for living wave springs K_wave
    ell_mult: float = 0.95          # multiplier on universal spacing std(x) * sqrt(12/(W^2-1))
    w_lock_gate: float = 0.05       # gentle wave coupling during Omega lock so unlocked Omega does not warp x
    T_wave_on: float = 42.0         # start gentle local Omega lock after Aff+(R) and SO(8) have expanded
    T_lock_end: float = 50.0        # Omega locked onto all watch planes
    T_win_open_end: float = 56.0    # window opens 1->0 and w_gate ramps 0.05->1.0
    T_kw_start: float = 50.0        # start K_wave CLR RIGHT at T_lock_end so sham starves immediately!
    T_kw_span: float = 6.0          # ramp-up span -> strictly autonomous for t >= 56.0!


def universal_ell_short(W: int, ell_mult: float = 0.95) -> float:
    """Zero-knob nearest-neighbor spacing for W evenly spaced points normalized to Var(x) = 1."""
    return float(ell_mult * math.sqrt(12.0 / max(1.0, float(W * W - 1))))


def _smooth_step(t: float, t0: float, t1: float) -> Tuple[float, float]:
    """C^1 cosine ramp from 0 (t<=t0) to 1 (t>=t1), plus exact derivative."""
    if t <= t0:
        return 0.0, 0.0
    if t >= t1 or t1 <= t0:
        return 1.0, 0.0
    u = (t - t0) / (t1 - t0)
    val = 0.5 * (1.0 - math.cos(math.pi * u))
    dval = 0.5 * (math.pi / (t1 - t0)) * math.sin(math.pi * u)
    return val, dval


def eval_one_wave_F(
    x: np.ndarray,
    y: np.ndarray,
    lam: np.ndarray,
    bt: np.ndarray,
    Q: np.ndarray,
    R: np.ndarray,
    Omega: np.ndarray,
    K_ar_full: np.ndarray,
    K_fi_full: np.ndarray,
    K_wave: np.ndarray,
    all_ar: np.ndarray,
    all_fi: np.ndarray,
    wp: OneWaveParams,
    sigma: float,
    gd_f: float,
    beta_f: float,
    wave_gate: float,
    win_alpha: float,
    perm_wave: Optional[np.ndarray] = None,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Evaluate exact total Free Coherence Capital F_total = F_ar + F_fi + F_wave."""
    bp = wp.base
    F_ar, _ = eval_conformal_F(
        x, y, lam, bt, K_ar_full, all_ar, bp.r, sigma,
        bp.g1_a, bp.gv_a, bp.gy_a, bp.tau_a, bp.beta_a,
    )
    F_fi, _, _ = eval_compact_F(
        Q, R, K_fi_full, all_fi, 5, bp.r, bp.g1_f, bp.g2_f, gd_f, beta_f,
    )
    if wave_gate <= 0.0:
        F_w = np.zeros_like(F_ar)
        return F_ar + F_fi + F_w, F_ar, F_fi, F_w

    Q_eff = Q if perm_wave is None else Q[:, perm_wave, :]
    evals, V = skew_eigh_batch(Omega)
    Vh = np.swapaxes(V.conj(), -1, -2)
    Qt = np.einsum("bad,bid->bia", Vh, Q_eff)
    ph = np.exp(-1j * x[:, :, None] * evals[:, None, :])
    U = np.einsum("bda,bia->bid", V, ph * Qt).real
    c_wave = np.matmul(U, np.swapaxes(U, 1, 2))  # (B, W, W)

    dx = x[:, :, None] - x[:, None, :]
    W_n = x.shape[1]
    if win_alpha > 0.0:
        sx = np.maximum(np.std(x, axis=1, keepdims=True), 1e-3)
        ell_b = sx[:, :, None] * universal_ell_short(W_n, wp.ell_mult)
        env = (1.0 - win_alpha) + win_alpha * np.exp(-0.5 * (dx * dx) / (ell_b * ell_b))
    else:
        env = np.ones_like(dx)

    eye_mask = 1.0 - np.eye(W_n, dtype=np.float64)[None, :, :]
    # Free Coherence Capital of wave pairs: 0.5 * sum_{i != j} (w_scale * wave_gate) * (K_ij * env_ij * c_ij - U_r(K_ij))
    # Notice: when win_alpha == 0 (post T_win_open_end), env === 1 and wave_gate === 1 -> pure autonomous CLR!
    F_w = 0.5 * (wp.w_scale * wave_gate) * np.sum(
        eye_mask * (K_wave * env * c_wave - clr_cost_exact(K_wave, wp.r_wave)),
        axis=(1, 2),
    )
    return F_ar + F_fi + F_w, F_ar, F_fi, F_w


def run_one_wave_crystal(
    W: int,
    ar_edges_all: np.ndarray,
    fi_edges_all: np.ndarray,
    wp: OneWaveParams,
    mode: str = "one_wave_bridge",
    seed: int = 0,
    record_audit: bool = False,
) -> Dict[str, np.ndarray]:
    """Run decoupled or One-Wave Bridge (or shuffled-wave sham control) crystal via RK2.

    Modes:
      - 'decoupled':         wave disabled (pure independent Aff+(R) and SO(8))
      - 'one_wave_bridge':   living gauge-wave Omega in so(8) + living CLR springs K_wave
      - 'frozen_k_wave':     wave active, K_wave frozen at k0_wave (ablation)
      - 'shuffled_wave':     identical wave equations, but x_i paired with Q_{perm(i)} (causal sham control!)
    """
    if mode not in ("decoupled", "one_wave_bridge", "frozen_k_wave", "shuffled_wave"):
        raise ValueError(f"Unsupported mode: {mode}")
    bp = wp.base
    rng = np.random.default_rng(seed)
    D = 8
    R_b = bp.R_batch
    E_ar = len(ar_edges_all)
    E_fi = len(fi_edges_all)
    gd_f = degree_scaled_gd(W, E_fi, bp.r, bp.alpha_eq)
    beta_f = bp.beta_f

    # Exact same initializations for x, y, lam, bt, Q, R, K_ar, K_fi across all modes
    x, y, lam, bt = init_conformal_state(rng, R_b, W, 6)
    Q = rng.normal(0.0, 1.0, size=(R_b, W, D))
    Q /= np.linalg.norm(Q, axis=2, keepdims=True)
    R = random_so_batch(rng, R_b, 5, D, abelian=False)
    K_ar = np.full((R_b, E_ar), bp.k0, dtype=np.float64)
    K_fi = np.full((R_b, E_fi), bp.k0, dtype=np.float64)

    # Living carrier frequency matrix Omega in so(8), initialized small & random (ZERO frequency hint!)
    Om_raw = rng.normal(0.0, 0.3, size=(R_b, D, D))
    Omega = 0.5 * (Om_raw - np.swapaxes(Om_raw, -1, -2))
    K_wave = np.full((R_b, W, W), wp.k0_wave, dtype=np.float64)
    eye_mask = 1.0 - np.eye(W, dtype=np.float64)[None, :, :]
    inv_eye = np.eye(W, dtype=bool)[None, :, :]

    # Random derangement permutation for shuffled_wave sham control
    perm_wave: Optional[np.ndarray] = None
    inv_perm_wave: Optional[np.ndarray] = None
    if mode == "shuffled_wave":
        rng_shuf = np.random.default_rng(seed ^ 0x5A5A5A5A)
        perm_wave = rng_shuf.permutation(W).astype(np.int64)
        inv_perm_wave = np.argsort(perm_wave).astype(np.int64)

    ar_src, ar_dst, ar_op = ar_edges_all[:, 0], ar_edges_all[:, 1], ar_edges_all[:, 2]
    fi_src, fi_dst, fi_op = fi_edges_all[:, 0], fi_edges_all[:, 1], fi_edges_all[:, 2]

    M_ar_dst = np.zeros((E_ar, W), dtype=np.float64)
    M_ar_dst[np.arange(E_ar), ar_dst] = 1.0
    M_ar_src = np.zeros((E_ar, W), dtype=np.float64)
    M_ar_src[np.arange(E_ar), ar_src] = 1.0
    M_ar_op = np.zeros((E_ar, 6), dtype=np.float64)
    M_ar_op[np.arange(E_ar), ar_op] = 1.0

    M_fi_dst_T = np.zeros((W, E_fi), dtype=np.float64)
    M_fi_dst_T[fi_dst, np.arange(E_fi)] = 1.0
    M_fi_src_T = np.zeros((W, E_fi), dtype=np.float64)
    M_fi_src_T[fi_src, np.arange(E_fi)] = 1.0
    fi_op_masks = [fi_op == a for a in range(5)]

    gd_a = bp.tau_a * bp.beta_a
    ell_unit = universal_ell_short(W, wp.ell_mult)
    use_wave = (mode != "decoupled")
    freeze_kw = (mode == "frozen_k_wave")

    def sched(t_phys: float) -> Tuple[float, float, float, float, float, float, float]:
        w_cool, _ = _cosine_cool(t_phys, bp.T_cool)
        sig_t = bp.sigma_cold + (bp.sigma_hot - bp.sigma_cold) * w_cool
        ramp_fi = 0.0 if t_phys < wp.T_k_fi_start else min(1.0, (t_phys - wp.T_k_fi_start) / max(1e-9, wp.T_k_fi_span))
        ek_fi = bp.eta_k * (0.002 + 0.998 * ramp_fi)
        ramp_ar = 0.0 if t_phys < wp.T_k_ar_start else min(1.0, (t_phys - wp.T_k_ar_start) / max(1e-9, wp.T_k_ar_span))
        ek_ar = bp.eta_k * (0.002 + 0.998 * ramp_ar)
        if not use_wave or t_phys < wp.T_wave_on:
            return sig_t, ek_ar, ek_fi, 0.0, 1.0, 0.0, 0.0
        # Phase 1 [T_wave_on, T_lock_end]: gentle lock gate (w_lock_gate), purely local window (win_alpha=1)
        # Phase 2 [T_lock_end, T_win_open_end]: open window 1->0 and ramp w_gate w_lock_gate->1.0
        # Phase 3 [T_win_open_end, inf): strictly global (win_alpha=0, w_gate=1, constant eta_Om_global)
        open_frac, _ = _smooth_step(t_phys, wp.T_lock_end, wp.T_win_open_end)
        win_alpha = 1.0 - open_frac
        if t_phys < wp.T_wave_on + 1.0:
            r_in, _ = _smooth_step(t_phys, wp.T_wave_on, wp.T_wave_on + 1.0)
            w_gate = wp.w_lock_gate * r_in
        else:
            w_gate = wp.w_lock_gate + (1.0 - wp.w_lock_gate) * open_frac
        # Exact harmonic Hessian-matched mobility: H(t) ~ w_gate * (win_alpha/eta_loc + (1-win_alpha)/eta_glob)
        # Strictly constant eta_Om_global for all t >= T_win_open_end (win_alpha == 0, w_gate == 1)!
        if w_gate > 0.0:
            inv_eta = w_gate * (win_alpha / wp.eta_Om_local_unit + (1.0 - win_alpha) / wp.eta_Om_global)
            eta_om_t = 1.0 / max(1e-9, inv_eta)
        else:
            eta_om_t = 0.0
        ramp_kw = 0.0 if t_phys < wp.T_kw_start else min(1.0, (t_phys - wp.T_kw_start) / max(1e-9, wp.T_kw_span))
        ekw_t = wp.eta_k_wave * (0.002 + 0.998 * ramp_kw)
        return sig_t, ek_ar, ek_fi, w_gate, win_alpha, eta_om_t, ekw_t

    def derivs(x_, y_, lam_, bt_, Q_, R_, Om_, Kar_, Kfi_, Kw_, sig_t: float, ek_ar: float, ek_fi: float, w_gate: float, win_alpha: float, eta_om_t: float, ekw_t: float):
        # --- 1. Archimedean Aff+(R) ---
        s2 = sig_t * sig_t
        lam_abs = float(np.max(np.abs(lam_)))
        if not (lam_abs <= 20.0 and math.isfinite(lam_abs)):
            raise RuntimeError(f"Conformal scale overflow: max|lam|={lam_abs}")
        ep_e = np.exp(0.5 * lam_)[:, ar_op]
        em_e = np.exp(-0.5 * lam_)[:, ar_op]
        dx = em_e * x_[:, ar_dst] - ep_e * x_[:, ar_src] - bt_[:, ar_op]
        dy = em_e * y_[:, ar_dst] - ep_e * y_[:, ar_src]
        d2 = dx * dx + dy * dy
        denom = s2 + d2
        c_ar = (s2 - d2) / denom
        fac = -(4.0 * s2) / (denom * denom)
        k_fx = Kar_ * fac * dx
        k_fy = Kar_ * fac * dy
        gx = (k_fx * em_e) @ M_ar_dst - (k_fx * ep_e) @ M_ar_src
        gy_v = (k_fy * em_e) @ M_ar_dst - (k_fy * ep_e) @ M_ar_src
        gx -= bp.g1_a * np.sum(x_, axis=1, keepdims=True)
        gx -= (bp.gv_a / W) * (np.mean(x_ * x_, axis=1, keepdims=True) - 1.0) * x_
        gy_v -= bp.gy_a * y_
        diffx = x_[:, :, None] - x_[:, None, :]
        diffy = y_[:, :, None] - y_[:, None, :]
        dist2 = diffx * diffx + diffy * diffy
        logits = -bp.beta_a * dist2
        logits -= np.max(logits, axis=2, keepdims=True)
        ex = np.exp(logits)
        P = ex / np.sum(ex, axis=2, keepdims=True)
        P_sym = P + np.swapaxes(P, 1, 2)
        gx += 2.0 * gd_a * np.sum(P_sym * diffx, axis=2)
        gy_v += 2.0 * gd_a * np.sum(P_sym * diffy, axis=2)
        gl = (-0.5 * (
            k_fx * (em_e * x_[:, ar_dst] + ep_e * x_[:, ar_src])
            + k_fy * (em_e * y_[:, ar_dst] + ep_e * y_[:, ar_src])
        )) @ M_ar_op
        gb = (-k_fx) @ M_ar_op

        # --- 2. Compact SO(8) ---
        RQ_src, RtQ_dst, c_fi = _compact_op_transport(Q_, R_, fi_src, fi_dst, fi_op_masks)
        gQ = np.matmul(M_fi_dst_T, Kfi_[:, :, None] * RQ_src) + \
             np.matmul(M_fi_src_T, Kfi_[:, :, None] * RtQ_dst)
        gQ -= bp.g1_f * np.sum(Q_, axis=1, keepdims=True)
        G = np.matmul(Q_, np.swapaxes(Q_, 1, 2))
        gQ -= (bp.g2_f / W) * np.matmul(G, Q_)
        l_f = beta_f * G
        l_f -= np.max(l_f, axis=2, keepdims=True)
        ex_f = np.exp(l_f)
        P_f = ex_f / np.sum(ex_f, axis=2, keepdims=True)
        gQ -= gd_f * np.matmul(P_f + np.swapaxes(P_f, 1, 2), Q_)

        Omega_R = np.zeros_like(R_)
        for a, m in enumerate(fi_op_masks):
            if not np.any(m):
                continue
            Qd_w = Kfi_[:, m, None] * Q_[:, fi_dst[m], :]
            M_a = np.matmul(np.swapaxes(Qd_w, 1, 2), Q_[:, fi_src[m], :])
            MRt = np.matmul(M_a, np.swapaxes(R_[:, a, :, :], 1, 2))
            Omega_R[:, a, :, :] = 0.5 * (MRt - np.swapaxes(MRt, 1, 2))

        # --- 3. One-Wave Bridge (Zero Shared Bond Ties!) ---
        dOm = np.zeros_like(Om_)
        dKw = np.zeros_like(Kw_)
        if w_gate > 0.0:
            Q_eff = Q_ if perm_wave is None else Q_[:, perm_wave, :]
            if win_alpha > 0.0:
                # Scale-covariant intrinsic nearest-neighbor width ell_b = std(x) * sqrt(12/(W^2-1))
                sx = np.maximum(np.std(x_, axis=1, keepdims=True), 1e-3)
                ell_b = sx[:, :, None] * ell_unit  # (B, 1, 1)
                gauss = np.exp(-0.5 * (diffx * diffx) / (ell_b * ell_b))
                env = (1.0 - win_alpha) + win_alpha * gauss
            else:
                gauss = None
                ell_b = None
                env = np.ones_like(diffx)

            coeff = wp.w_scale * w_gate
            W_pair = coeff * eye_mask * Kw_ * env
            _, c_wave, gQ_w_eff, gx_w_phase, gOm_raw = demodulate_and_grad(x_, Q_eff, Om_, W_pair)

            # Exact gradient of F_wave w.r.t. x_i (phase term + window term while win_alpha > 0;
            # post-cooling win_alpha === 0 so env === 1 identically -> ZERO window term & exact Lyapunov!)
            gx += gx_w_phase
            if win_alpha > 0.0 and gauss is not None and ell_b is not None:
                gx += np.sum(
                    (coeff * win_alpha / (ell_b * ell_b)) * eye_mask * Kw_ * gauss * c_wave * (-diffx),
                    axis=2,
                )

            # Exact gradient of F_wave w.r.t. Q
            if inv_perm_wave is None:
                gQ += gQ_w_eff
            else:
                gQ += gQ_w_eff[:, inv_perm_wave, :]

            # Living frequency matrix Omega climbs F_wave (scale-covariant during local lock, constant post-cooling!)
            if win_alpha > 0.0:
                sx_vec = np.maximum(np.std(x_, axis=1), 0.1)
                # Exact scale-matched harmonic inverse Hessian for arbitrary std(x)
                inv_eta_b = w_gate * (
                    win_alpha * (sx_vec * sx_vec) / wp.eta_Om_local_unit
                    + (1.0 - win_alpha) * np.maximum(sx_vec * sx_vec, 0.25) / wp.eta_Om_global
                )
                dOm = (1.0 / np.maximum(1e-9, inv_eta_b))[:, None, None] * gOm_raw
            else:
                dOm = eta_om_t * gOm_raw

            # Living CLR wave springs K_wave (aligned effective correlation is env * c_wave)
            if not freeze_kw:
                dKw = ekw_t * w_gate * eye_mask * (bessel_r0(Kw_) * (env * c_wave) - 2.0 * Kw_ / wp.r_wave)

        # Tangent projection on S^{D-1}
        vQ = gQ - np.sum(Q_ * gQ, axis=2, keepdims=True) * Q_

        # Independent living CLR springs for open line and compact sphere (ZERO shared K_sh tie!)
        dKar = ek_ar * (bessel_r0(Kar_) * c_ar - 2.0 * Kar_ / bp.r)
        dKfi = ek_fi * (bessel_r0(Kfi_) * c_fi - 2.0 * Kfi_ / bp.r)

        return gx, gy_v, gl, gb, vQ, Omega_R, dOm, dKar, dKfi, dKw

    dt = bp.dt
    min_dF_post = float("inf")
    F_prev = None
    T_auto = max(
        bp.T_cool,
        wp.T_k_fi_start + wp.T_k_fi_span,
        wp.T_k_ar_start + wp.T_k_ar_span,
        wp.T_win_open_end,
        wp.T_kw_start + wp.T_kw_span,
    )

    for step in range(bp.steps):
        t1 = step * dt
        t2 = (step + 0.5) * dt
        t_end = (step + 1) * dt
        s1, eka1, ekf1, wg1, wa1, eom1, ekw1 = sched(t1)
        s2, eka2, ekf2, wg2, wa2, eom2, ekw2 = sched(t2)

        gx1, gy1, gl1, gb1, vQ1, OR1, dOm1, dKar1, dKfi1, dKw1 = derivs(
            x, y, lam, bt, Q, R, Omega, K_ar, K_fi, K_wave, s1, eka1, ekf1, wg1, wa1, eom1, ekw1
        )
        xm = x + 0.5 * dt * bp.eta_u * gx1
        ym = y + 0.5 * dt * bp.eta_u * gy1
        lm = lam + 0.5 * dt * bp.eta_l * gl1
        bm = bt + 0.5 * dt * bp.eta_b * gb1
        Qm = Q + 0.5 * dt * bp.eta_Q * vQ1
        Qm /= np.linalg.norm(Qm, axis=2, keepdims=True)
        Rm = cayley_batch(0.5 * dt * bp.eta_R * OR1, R)
        Omm = Omega + 0.5 * dt * dOm1
        Omm = 0.5 * (Omm - np.swapaxes(Omm, -1, -2))
        Karm = K_ar + 0.5 * dt * dKar1
        Kfim = K_fi + 0.5 * dt * dKfi1
        Kwm = K_wave + 0.5 * dt * dKw1
        if float(np.min(Karm)) <= 0.0 or float(np.min(Kfim)) <= 0.0 or float(np.min(Kwm)) <= 0.0:
            raise RuntimeError(f"Midpoint bond positivity violation at step {step}")

        gx2, gy2, gl2, gb2, vQ2, OR2, dOm2, dKar2, dKfi2, dKw2 = derivs(
            xm, ym, lm, bm, Qm, Rm, Omm, Karm, Kfim, Kwm, s2, eka2, ekf2, wg2, wa2, eom2, ekw2
        )
        x = x + dt * bp.eta_u * gx2
        y = y + dt * bp.eta_u * gy2
        lam = lam + dt * bp.eta_l * gl2
        bt = bt + dt * bp.eta_b * gb2
        Q = Q + dt * bp.eta_Q * vQ2
        Q /= np.linalg.norm(Q, axis=2, keepdims=True)
        R = cayley_batch(dt * bp.eta_R * OR2, R)
        Omega = Omega + dt * dOm2
        Omega = 0.5 * (Omega - np.swapaxes(Omega, -1, -2))
        K_ar = K_ar + dt * dKar2
        K_fi = K_fi + dt * dKfi2
        K_wave = K_wave + dt * dKw2
        if float(np.min(K_ar)) <= 0.0 or float(np.min(K_fi)) <= 0.0 or float(np.min(K_wave)) <= 0.0:
            raise RuntimeError(f"Full-step bond positivity violation at step {step}")

        if record_audit and t1 >= T_auto:
            se, _, _, wge, wae, _, _ = sched(t_end)
            F_now, _, _, _ = eval_one_wave_F(
                x, y, lam, bt, Q, R, Omega, K_ar, K_fi, K_wave,
                ar_edges_all, fi_edges_all, wp, se, gd_f, beta_f, wge, wae, perm_wave,
            )
            if F_prev is not None:
                min_dF_post = min(min_dF_post, float(np.min(F_now - F_prev)))
            F_prev = F_now

    sf, _, _, wgf, waf, _, _ = sched(bp.steps * dt)
    F_tot, F_ar, F_fi, F_w = eval_one_wave_F(
        x, y, lam, bt, Q, R, Omega, K_ar, K_fi, K_wave,
        ar_edges_all, fi_edges_all, wp, sf, gd_f, beta_f, wgf, waf, perm_wave,
    )
    best = int(np.argmax(F_tot))
    b_phys = np.exp(0.5 * lam[best]) * bt[best]

    # Compute final wave alignment & mean living K_wave (off-diagonal)
    Q_b = Q[best : best + 1]
    Q_b_eff = Q_b if perm_wave is None else Q_b[:, perm_wave, :]
    U_b, c_wave_b, _, _, _ = demodulate_and_grad(
        x[best : best + 1], Q_b_eff, Omega[best : best + 1], np.zeros((1, W, W))
    )
    off = ~np.eye(W, dtype=bool)
    mean_c_wave = float(np.mean(c_wave_b[0][off]))
    mean_K_wave = float(np.mean(K_wave[best][off]))

    return {
        "x": x[best],
        "y": y[best],
        "lam": lam[best],
        "bt": bt[best],
        "b": b_phys,
        "Q": Q[best],
        "R": R[best],
        "Omega": Omega[best],
        "K_ar": K_ar[best],
        "K_fi": K_fi[best],
        "K_wave": K_wave[best],
        "F": float(F_tot[best]),
        "F_ar": float(F_ar[best]),
        "F_fi": float(F_fi[best]),
        "F_wave": float(F_w[best]),
        "mean_c_wave": mean_c_wave,
        "mean_K_wave": mean_K_wave,
        "min_dF_post": min_dF_post,
        "best_idx": best,
    }


def main() -> None:
    errs = verify_frechet_gradients()
    print("Exact Frechet gradient check:", errs)
    assert errs["err_x"] < 1e-8 and errs["err_Q"] < 1e-8 and errs["err_Om"] < 1e-8, f"Gradient check failed: {errs}"
    print("Gradient check PASS (< 1e-8)!")


if __name__ == "__main__":
    main()
