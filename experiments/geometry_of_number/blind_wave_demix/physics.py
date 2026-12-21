"""Exact zero-clamp living-lattice physics & variational env-gated blind de-mixing for Experiment R-J1 Panel 1.

Zero neural networks, ZERO spring clamps anywhere on [0, T_end] (R-X17's discrete t=34 K_ar >= 0.35
floor is completely removed; smooth post-cooling K_ar CLR starts at T_k_ar_start = 26.0 > T_cool = 24.0),
exact unified variational envelope-gated Foundation CLR:
    F_wave^{gated} = 0.5 * w_s * w_gate(t) * sum_{i != j} pair_mask_{ij} * env_{ij}(x, t) * (K_{ij} c_{ij} - Phi_r(K_{ij}))
    dK_{ij}/dt     = eta_K(t) * env_{ij}(x, t) * (R_0(K_{ij}) * c_{ij} - 2 * K_{ij} / r_wave)
exact spectral Frechet derivatives on so(D), exact training-site-only variational (K*c - Phi_r(K))
Gaussian-window chain rule, exact Phase-1 local carrier lock + Phase-2 uniform-observer 50/50 blind
two-wave de-mixing (live_single, live_pool, discrete_pool, frozen), strictly continuous-time zero-clamp
zero-work autonomous Lyapunov audits on BOTH the co-evolving bridge and blind de-mixing ODEs, and
bit-exact snapshot/restore parity.
"""
from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Dict, Optional, Tuple
import numpy as np

from experiments.geometry_of_number.prime_ladder_phase.physics import (
    ALPHA_EQ,
    BETA_COMPACT_EQ,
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


def skew_eigh_batch(Omega: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Diagonalize Hermitian H = -i * Omega for batched skew-symmetric Omega (B, D, D)."""
    H = -1j * Omega
    H = 0.5 * (H + np.swapaxes(H.conj(), -1, -2))
    return np.linalg.eigh(H)


def demodulate_and_grad(
    x: np.ndarray,
    Q: np.ndarray,
    Omega: np.ndarray,
    W_pair: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Compute U_i = exp(-x_i Omega) Q_i, c_wave_{ij} = <U_i, U_j>, and exact analytical
    gradients of S = 0.5 * sum_{i != j} W_pair_{ij} <U_i, U_j> w.r.t. (Q, x, Omega in so(D))."""
    evals, V = skew_eigh_batch(Omega)
    Vh = np.swapaxes(V.conj(), -1, -2)
    Vh_T = np.swapaxes(Vh, -1, -2)
    V_T = np.swapaxes(V, -1, -2)

    Q_tilde = np.matmul(Q, Vh_T)
    phase_neg = np.exp(-1j * x[:, :, None] * evals[:, None, :])
    U_tilde = phase_neg * Q_tilde
    U = np.matmul(U_tilde, V_T).real

    c_wave = np.matmul(U, np.swapaxes(U, 1, 2))
    M = np.matmul(W_pair, U)

    M_tilde = np.matmul(M, Vh_T)
    M_tilde_pos = phase_neg.conj() * M_tilde
    gQ_wave = np.matmul(M_tilde_pos, V_T).real

    OmU = np.matmul(U, np.swapaxes(Omega, -1, -2))
    gx_wave = -np.sum(M * OmU, axis=2)

    diff_lam = evals[:, :, None] - evals[:, None, :]
    near_deg = np.abs(diff_lam) <= 1e-7
    safe_denom = np.where(near_deg, 1.0, 1j * diff_lam)

    term1 = np.matmul(np.swapaxes(M_tilde_pos.conj(), -1, -2), Q_tilde)
    term2 = np.matmul(np.swapaxes(M_tilde.conj(), -1, -2), U_tilde)
    C = (term1 - term2) / safe_denom

    idx_d = np.arange(Omega.shape[-1])
    C[:, idx_d, idx_d] = -np.sum(x[:, :, None] * M_tilde.conj() * U_tilde, axis=1)

    off_deg = near_deg.copy()
    off_deg[:, idx_d, idx_d] = False
    if np.any(off_deg):
        bs, a_s, c_s = np.nonzero(off_deg)
        xb = x[bs]
        la = evals[bs, a_s][:, None]
        lc = evals[bs, c_s][:, None]
        k_vec = (-xb) * np.exp(-0.5j * xb * (la + lc)) * np.sinc(0.5 * xb * (la - lc) / math.pi)
        C[bs, a_s, c_s] = np.sum(M_tilde[bs, :, a_s].conj() * Q_tilde[bs, :, c_s] * k_vec, axis=1)

    G_raw = np.matmul(np.matmul(V.conj(), C), V_T).real
    gOm = 0.5 * (G_raw - np.swapaxes(G_raw, -1, -2))
    return U, c_wave, gQ_wave, gx_wave, gOm


def verify_frechet_gradients(D: int = 8, W: int = 10) -> Dict[str, float]:
    """Central finite-difference audit of exact analytical gradients (Q, x, Omega) on so(D)."""
    rng = np.random.default_rng(22345 + D)
    B = 2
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
        ev, V = skew_eigh_batch(Om_)
        Vh = np.swapaxes(V.conj(), -1, -2)
        Qt = np.einsum("bad,bid->bia", Vh, Q_)
        ph = np.exp(-1j * x_[:, :, None] * ev[:, None, :])
        U_ = np.einsum("bda,bia->bid", V, ph * Qt).real
        c_ = np.matmul(U_, np.swapaxes(U_, 1, 2))
        return 0.5 * float(np.sum(W_pair * c_))

    _, _, gQ, gx, gOm = demodulate_and_grad(x, Q, Omega, W_pair)
    eps = 1e-6

    dx = rng.normal(0.0, 1.0, size=x.shape)
    err_x = abs((eval_S(x + eps * dx, Q, Omega) - eval_S(x - eps * dx, Q, Omega)) / (2 * eps) - float(np.sum(gx * dx))) / max(1.0, abs(float(np.sum(gx * dx))))

    dQ = rng.normal(0.0, 1.0, size=Q.shape)
    err_Q = abs((eval_S(x, Q + eps * dQ, Omega) - eval_S(x, Q - eps * dQ, Omega)) / (2 * eps) - float(np.sum(gQ * dQ))) / max(1.0, abs(float(np.sum(gQ * dQ))))

    dA = rng.normal(0.0, 1.0, size=Omega.shape)
    dOm = 0.5 * (dA - np.swapaxes(dA, -1, -2))
    err_Om = abs((eval_S(x, Q, Omega + eps * dOm) - eval_S(x, Q, Omega - eps * dOm)) / (2 * eps) - float(np.sum(gOm * dOm))) / max(1.0, abs(float(np.sum(gOm * dOm))))
    return {"err_x": float(err_x), "err_Q": float(err_Q), "err_Om": float(err_Om)}


def verify_mirror_and_galois_laws() -> Dict[str, float]:
    """Exact numerical check of the analytical mirror & Galois identities proven in BlindWaveDemix.lean
    on an ideal faithful Z_30 (SO(8)) and Z_42 (SO(12)) crystal (strictly Gate 1 First Laws only)."""
    def _build_ideal_crystal(W: int, coprime_classes: Tuple[int, ...]) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        D = 2 * len(coprime_classes)
        A = np.zeros((D, D), dtype=np.float64)
        for p, k in enumerate(coprime_classes):
            th = 2.0 * math.pi * float(k) / float(W)
            A[2 * p, 2 * p + 1] = -th
            A[2 * p + 1, 2 * p] = th
        q0 = np.zeros(D, dtype=np.float64)
        for p in range(len(coprime_classes)):
            q0[2 * p] = 1.0 / math.sqrt(float(len(coprime_classes)))
        n = np.arange(1, W + 1, dtype=np.float64)
        a_step = math.sqrt(12.0 / float(W * W - 1))
        x = a_step * (n - 0.5 * float(W + 1))
        ev, V = skew_eigh_batch(A[None, :, :])
        ev, V = ev[0], V[0]
        Vh = V.conj().T
        Q = ((np.exp(1j * n[:, None] * ev[None, :]) * (Vh @ q0)[None, :]) @ V.T).real
        return x, Q, A / a_step

    # Z_30: phi(30)=8, coprime classes {1, 7, 11, 13}
    x30, Q30, Om30 = _build_ideal_crystal(30, (1, 7, 11, 13))
    Q30_mir = Q30[::-1].copy()
    Q30_gal11 = np.array([Q30[((11 * n + 5) % 30 or 30) - 1] for n in range(1, 31)], dtype=np.float64)

    # 1. Exact mirror Omega -> -Omega equivariance: c_mir(-Omega) == c_fwd(+Omega) for arbitrary commuting Omega
    rng = np.random.default_rng(20261221)
    Om_comm = np.zeros((8, 8), dtype=np.float64)
    for p in range(4):
        w_p = float(rng.uniform(-1.5, 1.5))
        Om_comm[2 * p, 2 * p + 1] = -w_p
        Om_comm[2 * p + 1, 2 * p] = w_p
    _, c_fwd, _, _, _ = demodulate_and_grad(x30[None, :], Q30[None, :, :], Om_comm[None, :, :], np.zeros((1, 30, 30)))
    _, c_mir, _, _, _ = demodulate_and_grad(x30[None, :], Q30_mir[None, :, :], (-Om_comm)[None, :, :], np.zeros((1, 30, 30)))
    mirror_equiv_err = float(np.max(np.abs(c_mir - c_fwd)))

    # 2. Exact zero gradient of symmetric mirror union at Omega = 0
    x_sym = np.concatenate([x30, x30])[None, :]
    Q_sym = np.concatenate([Q30, Q30_mir], axis=0)[None, :, :]
    pm_sym = np.ones((1, 60, 60), dtype=np.float64) - np.eye(60, dtype=np.float64)[None, :, :]
    for k in range(30):
        pm_sym[0, k, 30 + k] = 0.0
        pm_sym[0, 30 + k, k] = 0.0
    _, _, _, _, gOm_zero = demodulate_and_grad(x_sym, Q_sym, np.zeros((1, 8, 8)), pm_sym)
    mirror_zero_grad_err = float(np.max(np.abs(gOm_zero)))

    # 3. Exact Galois-11 lock on Z_30 (Omega_11 = 11 * Om30) and Galois-5 lock on Z_42 (Omega_5 = 5 * Om42)
    _, c_g11, _, _, _ = demodulate_and_grad(x30[None, :], Q30_gal11[None, :, :], (11.0 * Om30)[None, :, :], np.zeros((1, 30, 30)))
    galois11_lock_err = float(np.max(np.abs(c_g11 - 1.0)))

    x42, Q42, Om42 = _build_ideal_crystal(42, (1, 5, 11, 13, 17, 19))
    Q42_gal = np.array([Q42[((5 * n + 1) % 42 or 42) - 1] for n in range(1, 43)], dtype=np.float64)
    _, c_g5, _, _, _ = demodulate_and_grad(x42[None, :], Q42_gal[None, :, :], (5.0 * Om42)[None, :, :], np.zeros((1, 42, 42)))
    galois5_lock_err = float(np.max(np.abs(c_g5 - 1.0)))

    return {
        "mirror_equiv_err": mirror_equiv_err,
        "mirror_zero_grad_err": mirror_zero_grad_err,
        "galois11_lock_err": galois11_lock_err,
        "galois5_lock_err": galois5_lock_err,
    }


def universal_ell_unit(W: int, ell_mult: float = 0.95) -> float:
    """Zero-knob nearest-neighbor spacing for W evenly spaced unit-variance points."""
    return float(ell_mult * math.sqrt(12.0 / max(1.0, float(W * W - 1))))


def _smooth_step(t: float, t0: float, t1: float) -> Tuple[float, float]:
    if t <= t0:
        return 0.0, 0.0
    if t >= t1 or t1 <= t0:
        return 1.0, 0.0
    u = (t - t0) / (t1 - t0)
    val = 0.5 * (1.0 - math.cos(math.pi * u))
    dval = 0.5 * (math.pi / (t1 - t0)) * math.sin(math.pi * u)
    return val, dval


@dataclass(frozen=True)
class ZeroClampBridgeParams:
    """Universal ZERO-CLAMP R-J1 Panel 1 parameters (zero modulus-specific knobs across W=30 and W=42)."""
    r: float = 5.0
    sigma_hot: float = 1.40
    sigma_cold: float = 0.30
    tau_a: float = 0.40
    beta_a: float = 350.0
    g1_a: float = 0.20
    gv_a: float = 8.0
    gy_a: float = 1.8
    g1_f: float = 0.05
    g2_f: float = 0.25
    alpha_eq: float = ALPHA_EQ
    beta_f: float = BETA_COMPACT_EQ
    eta_u: float = 0.10
    eta_l: float = 0.10
    eta_b: float = 0.10
    eta_Q: float = 3.0
    eta_R: float = 1.5
    eta_k: float = 1.20
    k0: float = 0.35
    dt: float = 0.010
    T_end: float = 102.0
    steps: Optional[int] = None
    R_batch: int = 8
    T_cool: float = 24.0
    T_k_fi_start: float = 15.0
    T_k_fi_span: float = 10.0
    # ZERO-CLAMP smooth post-cooling open-line CLR (gentle 0.002*eta_k drift during cooling;
    # full-mobility ramp 0.002 -> 1.0 begins at T_k_ar_start = 26.0 > T_cool = 24.0; NO t=34 floor!)
    T_k_ar_start: float = 26.0
    T_k_ar_span: float = 10.0
    # Unified variational env-gated one-wave bridge schedule
    w_site_budget: float = 0.54
    r_wave: float = 5.0
    k0_wave: float = 0.45
    eta_Om_global: float = 1.8
    local_mob_coeff: float = 120.0
    eta_k_wave: float = 1.20
    ell_mult: float = 0.95
    w_lock_gate: float = 0.05
    T_wave_on: float = 54.0
    T_lock_end: float = 62.0
    T_win_open_end: float = 78.0
    T_gate_open_start: float = 62.0
    T_gate_open_end: float = 78.0
    T_kw_start: float = 78.0
    T_kw_span: float = 4.0
    # Phase-1 / Phase-2 blind de-mixing parameters
    baseline_R_batch: int = 16      # decoupled baseline replicates for Gates 3 & 4 (zero clamps, 15% lies)
    S_seed: int = 7                 # strictly rank-deficient D - 1 = 7 on Z_30 (SO(8))
    phase1_R_batch: int = 12
    phase1_T_end: float = 26.0
    demix_R_batch: int = 8
    demix_n_rounds: int = 2
    demix_eta_k_wave: float = 1.0
    demix_sig_j0: float = 0.12
    demix_sig_j1: float = 0.30
    demix_T_lock_end: float = 6.0
    demix_T_rg_end: float = 24.0
    demix_T_blend_end: float = 28.0
    demix_T_end: float = 38.0       # strictly autonomous zero-work regime on [28.0, 38.0]

    def spacing_ratio_for(self, W: int) -> float:
        return math.sqrt(899.0 / max(1.0, float(W * W - 1)))

    def sigma_cold_for(self, W: int) -> float:
        return float(self.sigma_cold) * self.spacing_ratio_for(W)

    def beta_a_for(self, W: int) -> float:
        sr = self.spacing_ratio_for(W)
        return float(self.beta_a) / (sr * sr)

    def dt_for(self, W: int) -> float:
        sr2 = self.spacing_ratio_for(W) ** 2
        sub = max(1, int(math.ceil(1.0 / sr2 - 1e-12)))
        return float(self.dt) / float(sub)

    def steps_for(self, W: int) -> int:
        if self.steps is not None:
            return int(self.steps)
        return int(round(self.T_end / self.dt_for(W)))

    def w_scale_for(self, W: int) -> float:
        return float(self.w_site_budget) / float(W)

    def eta_u_for(self, W: int) -> float:
        return float(self.eta_u) * (30.0 / float(W))

    def eta_l_for(self, W: int) -> float:
        return float(self.eta_l) * (30.0 / float(W))

    def eta_b_for(self, W: int) -> float:
        return float(self.eta_b) * (30.0 / float(W))

    def eta_om_global_for(self, W: int) -> float:
        return float(self.eta_Om_global) * (30.0 / float(W))

    def eta_om_local_unit_for(self, W: int) -> float:
        sr = self.spacing_ratio_for(W)
        return (float(self.local_mob_coeff) / max(1e-6, float(self.w_site_budget) / 30.0)) / (sr * sr)

    def t_auto(self) -> float:
        return float(max(
            self.T_cool,
            self.T_k_fi_start + self.T_k_fi_span,
            self.T_k_ar_start + self.T_k_ar_span,
            self.T_win_open_end,
            self.T_gate_open_end,
            self.T_kw_start + self.T_kw_span,
        ))


def eval_total_F(
    x: np.ndarray,
    y: np.ndarray,
    lam: np.ndarray,
    bt: np.ndarray,
    Q: np.ndarray,
    R: np.ndarray,
    Omega: np.ndarray,
    K_ar: np.ndarray,
    K_fi: np.ndarray,
    K_wave: np.ndarray,
    ar_edges: np.ndarray,
    fi_edges: np.ndarray,
    M_fi: int,
    params: ZeroClampBridgeParams,
    sigma: float,
    gd_f: float,
    wave_gate: float,
    win_alpha: float,
    perm_wave: Optional[np.ndarray] = None,
    m_rg: float = 1.0,
    wave_site_mask: Optional[np.ndarray] = None,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Evaluate exact total Free Coherence Capital F_total = F_ar + F_fi + F_wave^{gated},
    using the exact variational env-gated wave functional env_{ij} * (K_{ij} c_{ij} - Phi_r(K_{ij}))."""
    W = x.shape[1]
    beta_a_eff = params.beta_a_for(W)
    F_ar, _ = eval_conformal_F(
        x, y, lam, bt, K_ar, ar_edges, params.r, sigma,
        params.g1_a, params.gv_a, params.gy_a, params.tau_a, beta_a_eff,
    )
    F_fi, _, _ = eval_compact_F(
        Q, R, K_fi, fi_edges, M_fi, params.r, params.g1_f, params.g2_f, gd_f, params.beta_f,
    )
    if wave_gate <= 0.0:
        F_w = np.zeros_like(F_ar)
        return F_ar + F_fi + F_w, F_ar, F_fi, F_w

    Q_eff = Q if perm_wave is None else Q[:, perm_wave, :]
    ev, V = skew_eigh_batch(Omega)
    Vh = np.swapaxes(V.conj(), -1, -2)
    Qt = np.einsum("bad,bid->bia", Vh, Q_eff)
    ph = np.exp(-1j * x[:, :, None] * ev[:, None, :])
    U = np.einsum("bda,bia->bid", V, ph * Qt).real
    c_wave = np.matmul(U, np.swapaxes(U, 1, 2))

    pair_mask = 1.0 - np.eye(W, dtype=np.float64)[None, :, :]
    if wave_site_mask is not None:
        sm_bool = np.asarray(wave_site_mask, dtype=bool)
        if sm_bool.shape != (W,) or not np.any(sm_bool):
            raise ValueError(f"Invalid wave_site_mask for W={W}: shape={sm_bool.shape}")
        sm = sm_bool.astype(np.float64)
        train_idx = np.flatnonzero(sm_bool)
        pair_mask = pair_mask * (sm[None, :, None] * sm[None, None, :])
    else:
        train_idx = np.arange(W, dtype=np.int64)

    if win_alpha > 0.0:
        dx = x[:, :, None] - x[:, None, :]
        sx = np.maximum(np.std(x[:, train_idx], axis=1, keepdims=True), 1e-3)
        ell_b = sx[:, :, None] * universal_ell_unit(W, params.ell_mult) * m_rg
        env = (1.0 - win_alpha) + win_alpha * np.exp(-0.5 * (dx * dx) / (ell_b * ell_b))
    else:
        env = 1.0
    w_s = params.w_scale_for(W)
    val_w = K_wave * c_wave - clr_cost_exact(K_wave, params.r_wave)
    F_w = 0.5 * (w_s * wave_gate) * np.sum(pair_mask * env * val_w, axis=(1, 2))
    return F_ar + F_fi + F_w, F_ar, F_fi, F_w


def make_init_bundle(
    rng: np.random.Generator,
    R_batch: int,
    W: int,
    D: int,
    M_ar: int,
    M_fi: int,
    E_ar: int,
    E_fi: int,
    params: ZeroClampBridgeParams,
) -> Dict[str, np.ndarray]:
    x, y, lam, bt = init_conformal_state(rng, R_batch, W, M_ar)
    Q = rng.normal(0.0, 1.0, size=(R_batch, W, D))
    Q /= np.linalg.norm(Q, axis=2, keepdims=True)
    R = random_so_batch(rng, R_batch, M_fi, D, abelian=False)
    K_ar = np.full((R_batch, E_ar), params.k0, dtype=np.float64)
    K_fi = np.full((R_batch, E_fi), params.k0, dtype=np.float64)
    Om_raw = rng.normal(0.0, 0.3, size=(R_batch, D, D))
    Omega = 0.5 * (Om_raw - np.swapaxes(Om_raw, -1, -2))
    K_wave = np.full((R_batch, W, W), params.k0_wave, dtype=np.float64)
    return {
        "x": x, "y": y, "lam": lam, "bt": bt,
        "Q": Q, "R": R, "Omega": Omega,
        "K_ar": K_ar, "K_fi": K_fi, "K_wave": K_wave,
    }


def run_zero_clamp_bridge(
    W: int,
    D: int,
    M_ar: int,
    M_fi: int,
    ar_edges: np.ndarray,
    fi_edges: np.ndarray,
    params: ZeroClampBridgeParams,
    mode: str = "one_wave",
    seed: int = 0,
    init_bundle: Optional[Dict[str, np.ndarray]] = None,
    start_time: float = 0.0,
    n_steps: Optional[int] = None,
    dt_override: Optional[float] = None,
    record_audit: bool = False,
    wave_site_mask: Optional[np.ndarray] = None,
) -> Dict[str, np.ndarray]:
    """Run strictly zero-clamp continuous-time living-lattice ODE via RK2:
      - 'decoupled' : independent open line + compact clock (zero clamps on [0, T_end])
      - 'one_wave'  : zero-clamp co-evolving adiabatic one-wave bridge with variational env-gated F_wave
      - 'shuffled'  : identical wave dynamics on training-only permuted pairing (CAUSAL SHAM)
    """
    valid_modes = ("decoupled", "one_wave", "shuffled")
    if mode not in valid_modes:
        raise ValueError(f"Unsupported mode: {mode}")

    rng = np.random.default_rng(seed)
    E_ar, E_fi = len(ar_edges), len(fi_edges)
    gd_f = degree_scaled_gd(W, E_fi, params.r, params.alpha_eq)

    if init_bundle is not None:
        x = np.array(init_bundle["x"], dtype=np.float64, copy=True)
        y = np.array(init_bundle["y"], dtype=np.float64, copy=True)
        lam = np.array(init_bundle["lam"], dtype=np.float64, copy=True)
        bt = np.array(init_bundle["bt"], dtype=np.float64, copy=True)
        Q = np.array(init_bundle["Q"], dtype=np.float64, copy=True)
        R = np.array(init_bundle["R"], dtype=np.float64, copy=True)
        Omega = np.array(init_bundle["Omega"], dtype=np.float64, copy=True)
        K_ar = np.array(init_bundle["K_ar"], dtype=np.float64, copy=True)
        K_fi = np.array(init_bundle["K_fi"], dtype=np.float64, copy=True)
        K_wave = np.array(init_bundle["K_wave"], dtype=np.float64, copy=True)
        R_b = x.shape[0]
    else:
        R_b = params.R_batch
        ib = make_init_bundle(rng, R_b, W, D, M_ar, M_fi, E_ar, E_fi, params)
        x, y, lam, bt = ib["x"], ib["y"], ib["lam"], ib["bt"]
        Q, R, Omega = ib["Q"], ib["R"], ib["Omega"]
        K_ar, K_fi, K_wave = ib["K_ar"], ib["K_fi"], ib["K_wave"]

    use_wave = mode in ("one_wave", "shuffled")
    is_shuffled = (mode == "shuffled")

    perm_wave: Optional[np.ndarray] = None
    inv_perm_wave: Optional[np.ndarray] = None
    if is_shuffled:
        rng_shuf = np.random.default_rng(seed ^ 0x5A5A5A5A)
        if wave_site_mask is not None:
            tr_idx = np.flatnonzero(np.asarray(wave_site_mask, dtype=bool))
            perm_wave = np.arange(W, dtype=np.int64)
            perm_wave[tr_idx] = rng_shuf.permutation(tr_idx).astype(np.int64)
        else:
            perm_wave = rng_shuf.permutation(W).astype(np.int64)
        inv_perm_wave = np.argsort(perm_wave).astype(np.int64)

    ar_src, ar_dst, ar_op = ar_edges[:, 0], ar_edges[:, 1], ar_edges[:, 2]
    fi_src, fi_dst, fi_op = fi_edges[:, 0], fi_edges[:, 1], fi_edges[:, 2]

    M_ar_dst = np.zeros((E_ar, W), dtype=np.float64); M_ar_dst[np.arange(E_ar), ar_dst] = 1.0
    M_ar_src = np.zeros((E_ar, W), dtype=np.float64); M_ar_src[np.arange(E_ar), ar_src] = 1.0
    M_ar_op = np.zeros((E_ar, M_ar), dtype=np.float64); M_ar_op[np.arange(E_ar), ar_op] = 1.0
    M_fi_dst_T = np.zeros((W, E_fi), dtype=np.float64); M_fi_dst_T[fi_dst, np.arange(E_fi)] = 1.0
    M_fi_src_T = np.zeros((W, E_fi), dtype=np.float64); M_fi_src_T[fi_src, np.arange(E_fi)] = 1.0
    fi_op_masks = [fi_op == a for a in range(M_fi)]

    pair_mask = 1.0 - np.eye(W, dtype=np.float64)[None, :, :]
    if wave_site_mask is not None:
        sm_bool = np.asarray(wave_site_mask, dtype=bool)
        if sm_bool.shape != (W,) or not np.any(sm_bool):
            raise ValueError(f"Invalid wave_site_mask for W={W}: shape={sm_bool.shape}")
        sm = sm_bool.astype(np.float64)
        train_idx = np.flatnonzero(sm_bool)
        pair_mask = pair_mask * (sm[None, :, None] * sm[None, None, :])
    else:
        sm = np.ones(W, dtype=np.float64)
        train_idx = np.arange(W, dtype=np.int64)
    n_tr = float(len(train_idx))
    pair_bool = pair_mask[0] > 0.5
    triu_all_i, triu_all_j = np.triu_indices(W, k=1)
    active_u = pair_bool[triu_all_i, triu_all_j]
    triu_i, triu_j = triu_all_i[active_u], triu_all_j[active_u]

    sig_cold_eff = params.sigma_cold_for(W)
    beta_a_eff = params.beta_a_for(W)
    eta_u_eff = params.eta_u_for(W)
    eta_l_eff = params.eta_l_for(W)
    eta_b_eff = params.eta_b_for(W)
    eta_om_glob_eff = params.eta_om_global_for(W)
    gd_a = params.tau_a * beta_a_eff
    ell_unit = universal_ell_unit(W, params.ell_mult)
    w_s = params.w_scale_for(W)
    eta_Om_local_unit = params.eta_om_local_unit_for(W)
    T_rg_end = params.T_lock_end + 0.75 * max(0.0, params.T_win_open_end - params.T_lock_end)

    def sched(t_phys: float) -> Tuple[float, float, float, float, float, float, float, float]:
        w_cool, _ = _cosine_cool(t_phys, params.T_cool)
        sig_t = sig_cold_eff + (params.sigma_hot - sig_cold_eff) * w_cool
        ramp_fi = 0.0 if t_phys < params.T_k_fi_start else min(1.0, (t_phys - params.T_k_fi_start) / max(1e-9, params.T_k_fi_span))
        ek_fi = params.eta_k * (0.002 + 0.998 * ramp_fi)
        ramp_ar = 0.0 if t_phys < params.T_k_ar_start else min(1.0, (t_phys - params.T_k_ar_start) / max(1e-9, params.T_k_ar_span))
        ek_ar = params.eta_k * (0.002 + 0.998 * ramp_ar)
        if not use_wave or t_phys < params.T_wave_on:
            return sig_t, ek_ar, ek_fi, 0.0, 1.0, 1.0, 0.0, 0.0
        u_rg, _ = _smooth_step(t_phys, params.T_lock_end, T_rg_end)
        m_rg = float(W) ** u_rg
        bl_frac, _ = _smooth_step(t_phys, T_rg_end, params.T_win_open_end)
        win_alpha = 1.0 - bl_frac
        if t_phys < params.T_wave_on + 1.0:
            r_in, _ = _smooth_step(t_phys, params.T_wave_on, params.T_wave_on + 1.0)
            w_gate = params.w_lock_gate * r_in
        else:
            gate_open, _ = _smooth_step(t_phys, params.T_gate_open_start, params.T_gate_open_end)
            w_gate = params.w_lock_gate + (1.0 - params.w_lock_gate) * gate_open
        if w_gate > 0.0:
            f_glob = min(1.0, (m_rg * m_rg - 1.0) / max(1.0, float(W * W - 1)))
            inv_eta = w_gate * ((1.0 - f_glob) * (m_rg * m_rg) / eta_Om_local_unit + f_glob / eta_om_glob_eff)
            eta_om_t = 1.0 / max(1e-9, inv_eta)
        else:
            eta_om_t = 0.0
        if t_phys < params.T_kw_start:
            ekw_t = 0.0
        else:
            ramp_kw = min(1.0, (t_phys - params.T_kw_start) / max(1e-9, params.T_kw_span))
            ekw_t = params.eta_k_wave * (0.002 + 0.998 * ramp_kw)
        return sig_t, ek_ar, ek_fi, w_gate, win_alpha, m_rg, eta_om_t, ekw_t

    def derivs(x_, y_, lam_, bt_, Q_, R_, Om_, Kar_, Kfi_, Kw_, sig_t, ek_ar, ek_fi, w_gate, win_alpha, m_rg, eta_om_t, ekw_t):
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
        gx -= params.g1_a * np.sum(x_, axis=1, keepdims=True)
        gx -= (params.gv_a / W) * (np.mean(x_ * x_, axis=1, keepdims=True) - 1.0) * x_
        gy_v -= params.gy_a * y_
        diffx = x_[:, :, None] - x_[:, None, :]
        diffy = y_[:, :, None] - y_[:, None, :]
        dist2 = diffx * diffx + diffy * diffy
        logits = -beta_a_eff * dist2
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

        RQ_src, RtQ_dst, c_fi = _compact_op_transport(Q_, R_, fi_src, fi_dst, fi_op_masks)
        gQ = np.matmul(M_fi_dst_T, Kfi_[:, :, None] * RQ_src) + np.matmul(M_fi_src_T, Kfi_[:, :, None] * RtQ_dst)
        gQ -= params.g1_f * np.sum(Q_, axis=1, keepdims=True)
        G = np.matmul(Q_, np.swapaxes(Q_, 1, 2))
        gQ -= (params.g2_f / W) * np.matmul(G, Q_)
        l_f = params.beta_f * G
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

        dOm = np.zeros_like(Om_)
        gOm_raw = np.zeros_like(Om_)
        dKw = np.zeros_like(Kw_)
        c_wave = np.zeros((R_b, W, W), dtype=np.float64)
        if w_gate > 0.0:
            Q_eff = Q_ if perm_wave is None else Q_[:, perm_wave, :]
            if win_alpha > 0.0:
                x_tr = x_[:, train_idx]
                mu_tr = np.mean(x_tr, axis=1, keepdims=True)
                sx_raw = np.std(x_tr, axis=1, keepdims=True)
                sx = np.maximum(sx_raw, 1e-3)
                ell_b = sx[:, :, None] * ell_unit * m_rg
                gauss = np.exp(-0.5 * (diffx * diffx) / (ell_b * ell_b))
                env = (1.0 - win_alpha) + win_alpha * gauss
            else:
                mu_tr = sx_raw = sx = gauss = ell_b = None
                env = np.ones_like(diffx)

            coeff = w_s * w_gate
            W_pair = coeff * pair_mask * Kw_ * env
            _, c_wave, gQ_w_eff, gx_w_phase, gOm_raw = demodulate_and_grad(x_, Q_eff, Om_, W_pair)

            gx += gx_w_phase
            if (
                win_alpha > 0.0
                and gauss is not None
                and ell_b is not None
                and mu_tr is not None
                and sx_raw is not None
                and sx is not None
            ):
                # EXACT variational env-gated x-gradient of env_{ij}(x) * (K_{ij} c_{ij} - Phi_r(K_{ij}))!
                val_w = Kw_ * c_wave - clr_cost_exact(Kw_, params.r_wave)
                gx += np.sum(
                    (coeff * win_alpha / (ell_b * ell_b)) * pair_mask * val_w * gauss * (-diffx),
                    axis=2,
                )
                active_s = (sx_raw > 1e-3).astype(np.float64)
                x_centered_tr = (x_ - mu_tr) * sm[None, :]
                sum_term = np.sum(
                    pair_mask * val_w * gauss * ((diffx * diffx) / (ell_b * ell_b)),
                    axis=(1, 2),
                )[:, None]
                gx += active_s * (coeff * win_alpha / (2.0 * n_tr * (sx * sx))) * x_centered_tr * sum_term
            if inv_perm_wave is None:
                gQ += gQ_w_eff
            else:
                gQ += gQ_w_eff[:, inv_perm_wave, :]

            if win_alpha > 0.0 and sx_raw is not None:
                sx_vec = np.maximum(sx_raw[:, 0], 0.1)
                sx2 = np.maximum(sx_vec * sx_vec, 0.25)
                f_glob = min(1.0, (m_rg * m_rg - 1.0) / max(1.0, float(W * W - 1)))
                inv_eta_b = w_gate * (
                    (1.0 - f_glob) * (m_rg * m_rg) * (sx_vec * sx_vec) / eta_Om_local_unit
                    + f_glob * sx2 / eta_om_glob_eff
                )
                dOm = (1.0 / np.maximum(1e-9, inv_eta_b))[:, None, None] * gOm_raw
            else:
                dOm = eta_om_t * gOm_raw

            if ekw_t > 0.0 and len(triu_i) > 0:
                kw_u = Kw_[:, triu_i, triu_j]
                cw_u = c_wave[:, triu_i, triu_j]
                env_u = env[:, triu_i, triu_j] if win_alpha > 0.0 else 1.0
                dkw_u = ekw_t * env_u * (bessel_r0(kw_u) * cw_u - 2.0 * kw_u / params.r_wave)
                dKw[:, triu_i, triu_j] = dkw_u
                dKw[:, triu_j, triu_i] = dkw_u

        vQ = gQ - np.sum(Q_ * gQ, axis=2, keepdims=True) * Q_
        dKar = ek_ar * (bessel_r0(Kar_) * c_ar - 2.0 * Kar_ / params.r)
        dKfi = ek_fi * (bessel_r0(Kfi_) * c_fi - 2.0 * Kfi_ / params.r)
        return gx, gy_v, gl, gb, vQ, Omega_R, dOm, gOm_raw, dKar, dKfi, dKw, c_ar, c_fi, c_wave

    def compute_autonomous_Fdot(
        gx, gy_v, gl, gb, vQ, Omega_R, gOm_raw, Kar_, Kfi_, Kw_,
        c_ar, c_fi, c_wave, ek_ar, ek_fi, w_gate, eta_om_t, ekw_t,
    ) -> np.ndarray:
        D_ar_geom = (
            eta_u_eff * np.sum(gx * gx, axis=1)
            + eta_u_eff * np.sum(gy_v * gy_v, axis=1)
            + eta_l_eff * np.sum(gl * gl, axis=1)
            + eta_b_eff * np.sum(gb * gb, axis=1)
        )
        D_fi_geom = (
            params.eta_Q * np.sum(vQ * vQ, axis=(1, 2))
            + params.eta_R * np.sum(Omega_R * Omega_R, axis=(1, 2, 3))
        )
        D_Om = eta_om_t * np.sum(gOm_raw * gOm_raw, axis=(1, 2)) if w_gate > 0.0 else np.zeros(R_b)
        D_Kar = np.sum(ek_ar * bessel_r0(Kar_) * ((clr_cost_slope(Kar_, params.r) - c_ar) ** 2), axis=1)
        D_Kfi = np.sum(ek_fi * bessel_r0(Kfi_) * ((clr_cost_slope(Kfi_, params.r) - c_fi) ** 2), axis=1)
        if w_gate > 0.0 and ekw_t > 0.0:
            D_Kw = 0.5 * w_s * w_gate * np.sum(
                pair_mask * ekw_t * bessel_r0(Kw_) * ((clr_cost_slope(Kw_, params.r_wave) - c_wave) ** 2),
                axis=(1, 2),
            )
        else:
            D_Kw = np.zeros(R_b)
        return D_ar_geom + D_fi_geom + D_Om + D_Kar + D_Kfi + D_Kw

    dt = params.dt_for(W) if dt_override is None else float(dt_override)
    total_steps = params.steps_for(W) if n_steps is None else int(n_steps)
    T_auto = params.t_auto()

    K_min = min(float(np.min(K_ar)), float(np.min(K_fi)), float(np.min(K_wave)))
    max_abs_lam = float(np.max(np.abs(lam)))
    min_dF_post = float("inf")
    F_auto_start: Optional[np.ndarray] = None
    F_prev: Optional[np.ndarray] = None
    auto_sched_ref: Optional[Tuple[float, ...]] = None
    auto_sched_drift = 0.0
    auto_start_snap_all: Optional[Dict[str, np.ndarray]] = None
    int_Fdot_auto = np.zeros(R_b, dtype=np.float64)

    for step in range(total_steps):
        t1 = start_time + step * dt
        t2 = t1 + 0.5 * dt
        t_end = t1 + dt

        s1, eka1, ekf1, wg1, wa1, mrg1, eom1, ekw1 = sched(t1)
        s2, eka2, ekf2, wg2, wa2, mrg2, eom2, ekw2 = sched(t2)

        if record_audit and F_auto_start is None and t1 >= T_auto - 1e-12:
            F_auto_start, _, _, _ = eval_total_F(
                x, y, lam, bt, Q, R, Omega, K_ar, K_fi, K_wave,
                ar_edges, fi_edges, M_fi, params, s1, gd_f, wg1, wa1, perm_wave, mrg1, wave_site_mask,
            )
            F_prev = F_auto_start.copy()
            auto_sched_ref = (s1, eka1, ekf1, wg1, wa1, mrg1, eom1, ekw1)
            auto_start_snap_all = {
                "x": x.copy(), "y": y.copy(), "lam": lam.copy(), "bt": bt.copy(),
                "Q": Q.copy(), "R": R.copy(), "Omega": Omega.copy(),
                "K_ar": K_ar.copy(), "K_fi": K_fi.copy(), "K_wave": K_wave.copy(),
            }
        if record_audit and auto_sched_ref is not None:
            for sc in ((s1, eka1, ekf1, wg1, wa1, mrg1, eom1, ekw1), (s2, eka2, ekf2, wg2, wa2, mrg2, eom2, ekw2)):
                auto_sched_drift = max(auto_sched_drift, max(abs(a - b) for a, b in zip(sc, auto_sched_ref)))
            auto_sched_drift = max(auto_sched_drift, abs(wa1), abs(wa2))

        gx1, gy1, gl1, gb1, vQ1, OR1, dOm1, _, dKar1, dKfi1, dKw1, _, _, _ = derivs(
            x, y, lam, bt, Q, R, Omega, K_ar, K_fi, K_wave, s1, eka1, ekf1, wg1, wa1, mrg1, eom1, ekw1
        )
        xm = x + 0.5 * dt * eta_u_eff * gx1
        ym = y + 0.5 * dt * eta_u_eff * gy1
        lm = lam + 0.5 * dt * eta_l_eff * gl1
        bm = bt + 0.5 * dt * eta_b_eff * gb1
        Qm = Q + 0.5 * dt * params.eta_Q * vQ1
        Qm /= np.linalg.norm(Qm, axis=2, keepdims=True)
        Rm = cayley_batch(0.5 * dt * params.eta_R * OR1, R)
        Omm = Omega + 0.5 * dt * dOm1
        Omm = 0.5 * (Omm - np.swapaxes(Omm, -1, -2))
        Karm = K_ar + 0.5 * dt * dKar1
        Kfim = K_fi + 0.5 * dt * dKfi1
        Kwm = K_wave + 0.5 * dt * dKw1
        km_min = min(float(np.min(Karm)), float(np.min(Kfim)), float(np.min(Kwm)))
        if not (km_min > 0.0 and math.isfinite(km_min)):
            raise RuntimeError(f"Midpoint bond positivity violation at step {step}: min_K={km_min}")

        gx2, gy2, gl2, gb2, vQ2, OR2, dOm2, gOm2, dKar2, dKfi2, dKw2, car2, cfi2, cw2 = derivs(
            xm, ym, lm, bm, Qm, Rm, Omm, Karm, Kfim, Kwm, s2, eka2, ekf2, wg2, wa2, mrg2, eom2, ekw2
        )
        if record_audit and F_auto_start is not None:
            int_Fdot_auto += dt * compute_autonomous_Fdot(
                gx2, gy2, gl2, gb2, vQ2, OR2, gOm2, Karm, Kfim, Kwm,
                car2, cfi2, cw2, eka2, ekf2, wg2, eom2, ekw2,
            )

        x = x + dt * eta_u_eff * gx2
        y = y + dt * eta_u_eff * gy2
        lam = lam + dt * eta_l_eff * gl2
        bt = bt + dt * eta_b_eff * gb2
        Q = Q + dt * params.eta_Q * vQ2
        Q /= np.linalg.norm(Q, axis=2, keepdims=True)
        R = cayley_batch(dt * params.eta_R * OR2, R)
        Omega = Omega + dt * dOm2
        Omega = 0.5 * (Omega - np.swapaxes(Omega, -1, -2))
        K_ar = K_ar + dt * dKar2
        K_fi = K_fi + dt * dKfi2
        K_wave = K_wave + dt * dKw2
        k_now = min(km_min, float(np.min(K_ar)), float(np.min(K_fi)), float(np.min(K_wave)))
        if not (k_now > 0.0 and math.isfinite(k_now)):
            raise RuntimeError(f"Full-step bond positivity violation at step {step}: min_K={k_now}")
        K_min = min(K_min, k_now)
        max_abs_lam = max(max_abs_lam, float(np.max(np.abs(lm))), float(np.max(np.abs(lam))))

        if record_audit and F_auto_start is not None:
            se, ekae, ekfe, wge, wae, mrge, eome, ekwe = sched(t_end)
            if auto_sched_ref is not None:
                auto_sched_drift = max(
                    auto_sched_drift,
                    max(abs(a - b) for a, b in zip((se, ekae, ekfe, wge, wae, mrge, eome, ekwe), auto_sched_ref)),
                    abs(wae),
                )
            F_now, _, _, _ = eval_total_F(
                x, y, lam, bt, Q, R, Omega, K_ar, K_fi, K_wave,
                ar_edges, fi_edges, M_fi, params, se, gd_f, wge, wae, perm_wave, mrge, wave_site_mask,
            )
            min_dF_post = min(min_dF_post, float(np.min(F_now - F_prev)))
            F_prev = F_now

    t_fin = start_time + total_steps * dt
    sf, _, _, wgf, waf, mrgf, _, _ = sched(t_fin)
    F_tot, F_ar, F_fi, F_w = eval_total_F(
        x, y, lam, bt, Q, R, Omega, K_ar, K_fi, K_wave,
        ar_edges, fi_edges, M_fi, params, sf, gd_f, wgf, waf, perm_wave, mrgf, wave_site_mask,
    )
    best = int(np.argmax(F_tot))
    b_phys = np.exp(0.5 * lam[best]) * bt[best]

    Q_b = Q[best : best + 1]
    Q_b_eff = Q_b if perm_wave is None else Q_b[:, perm_wave, :]
    _, c_wave_b, _, _, _ = demodulate_and_grad(
        x[best : best + 1], Q_b_eff, Omega[best : best + 1], np.zeros((1, W, W))
    )

    out: Dict[str, np.ndarray] = {
        "x_all": x, "y_all": y, "lam_all": lam, "bt_all": bt,
        "Q_all": Q, "R_all": R, "Omega_all": Omega,
        "K_ar_all": K_ar, "K_fi_all": K_fi, "K_wave_all": K_wave,
        "F_all": F_tot,
        "x": x[best], "y": y[best], "lam": lam[best], "bt": bt[best], "b": b_phys,
        "Q": Q[best], "R": R[best], "Omega": Omega[best],
        "K_ar": K_ar[best], "K_fi": K_fi[best], "K_wave": K_wave[best],
        "F": float(F_tot[best]), "F_ar": float(F_ar[best]), "F_fi": float(F_fi[best]), "F_wave": float(F_w[best]),
        "mean_c_wave": float(np.mean(c_wave_b[0][pair_bool])) if np.any(pair_bool) else 0.0,
        "mean_K_wave": float(np.mean(K_wave[best][pair_bool])) if np.any(pair_bool) else 0.0,
        "best_idx": best,
    }
    if record_audit:
        I_D = np.eye(D, dtype=np.float64)[None, None, :, :]
        RtR = np.matmul(np.swapaxes(R, 2, 3), R)
        ortho_err = float(np.max(np.abs(RtR - I_D)))
        det_err = float(np.max(np.abs(np.linalg.det(R) - 1.0)))
        norm_err = float(np.max(np.abs(np.linalg.norm(Q, axis=2) - 1.0)))
        skew_err = float(np.max(np.abs(Omega + np.swapaxes(Omega, 1, 2))))
        dF_auto = (F_tot - F_auto_start) if F_auto_start is not None else np.zeros(R_b)
        bal_err = float(np.max(np.abs(dF_auto - int_Fdot_auto) / (np.abs(dF_auto) + 1.0)))
        out["audit"] = {
            "F_auto_start": float(F_auto_start[best]) if F_auto_start is not None else float(F_tot[best]),
            "F_final": float(F_tot[best]),
            "work_auto": float(auto_sched_drift),
            "min_dF_post": float(min_dF_post),
            "K_min": float(K_min),
            "max_abs_lam": float(max_abs_lam),
            "ortho_err": ortho_err,
            "det_err": det_err,
            "norm_err": norm_err,
            "skew_err": skew_err,
            "balance_err": bal_err,
        }
        if auto_start_snap_all is not None:
            out["auto_start_snap_best"] = {
                k: v[best : best + 1].copy() for k, v in auto_start_snap_all.items()
            }
    return out


def fit_wave_fixed_state(
    x_sub: np.ndarray,
    Q_sub: np.ndarray,
    D: int,
    W_orig: int,
    params: ZeroClampBridgeParams,
    rng: np.random.Generator,
    sx_ref: Optional[float] = None,
    R_b: Optional[int] = None,
    T_end: Optional[float] = None,
) -> Dict[str, np.ndarray]:
    """Adiabatic RG carrier-only fit on fixed (x_sub, Q_sub) with K_wave === 1.0.
    Used BOTH for Gate 2's independent fixed-geometry post_hoc carrier diagnostic (on settled
    decoupled training sites) AND for Gates 3 & 4's strictly seed-only Phase-1 local carrier lock
    (where sx_ref=None derives the step scale exclusively from x_sub with ZERO access to new or held sites)."""
    S = len(x_sub)
    if sx_ref is None:
        xs = np.sort(np.asarray(x_sub, dtype=np.float64))
        diffs = np.diff(xs)
        a_local = float(np.median(diffs)) if len(diffs) > 0 else 1.0
        a_unit = math.sqrt(12.0 / max(1.0, float(W_orig * W_orig - 1)))
        sx_eff = max(a_local / max(a_unit, 1e-9), 1e-3)
    else:
        sx_eff = max(float(sx_ref), 1e-3)
    R_eff = int(params.phase1_R_batch if R_b is None else R_b)
    T_eff = float(params.phase1_T_end if T_end is None else T_end)
    x = np.broadcast_to(x_sub[None, :], (R_eff, S)).copy()
    Q = np.broadcast_to(Q_sub[None, :, :], (R_eff, S, D)).copy()
    pm = (1.0 - np.eye(S, dtype=np.float64))[None, :, :]

    w_s = params.w_site_budget / float(S)
    ell_unit = universal_ell_unit(W_orig, params.ell_mult)
    eta_om_glob_eff = params.eta_om_global_for(W_orig) * (float(W_orig) / float(S))
    eta_Om_local_unit = params.eta_om_local_unit_for(W_orig) * (float(W_orig) / float(S))
    diffx = x[:, :, None] - x[:, None, :]
    sx_vec = max(sx_eff, 0.1)
    sx2 = max(sx_vec * sx_vec, 0.25)

    Om_raw = rng.normal(0.0, 0.3, size=(R_eff, D, D))
    Omega = 0.5 * (Om_raw - np.swapaxes(Om_raw, -1, -2))
    dt = params.dt_for(W_orig)
    n_steps = int(round(T_eff / dt))
    t_lock = 6.0
    t_rg_end = 17.0
    t_bl_end = 20.0

    for step in range(n_steps):
        t1 = step * dt
        t2 = t1 + 0.5 * dt

        def _om_deriv(Om_: np.ndarray, t_p: float) -> np.ndarray:
            u, _ = _smooth_step(t_p, t_lock, t_rg_end)
            m_rg = float(S) ** u
            bl, _ = _smooth_step(t_p, t_rg_end, t_bl_end)
            win_alpha = 1.0 - bl
            if win_alpha > 0.0:
                ell_b = sx_eff * ell_unit * m_rg
                env = (1.0 - win_alpha) + win_alpha * np.exp(-0.5 * (diffx * diffx) / (ell_b * ell_b))
            else:
                env = np.ones_like(diffx)
            W_pair = w_s * pm * env
            f_g = min(1.0, (m_rg * m_rg - 1.0) / max(1.0, float(W_orig * W_orig - 1)))
            eta = 1.0 / max(
                1e-9,
                (1.0 - f_g) * (m_rg * m_rg) * (sx_vec * sx_vec) / eta_Om_local_unit
                + f_g * sx2 / eta_om_glob_eff,
            )
            _, _, _, _, gOm = demodulate_and_grad(x, Q, Om_, W_pair)
            return eta * gOm

        dOm1 = _om_deriv(Omega, t1)
        Omm = Omega + 0.5 * dt * dOm1
        Omm = 0.5 * (Omm - np.swapaxes(Omm, -1, -2))
        dOm2 = _om_deriv(Omm, t2)
        Omega = Omega + dt * dOm2
        Omega = 0.5 * (Omega - np.swapaxes(Omega, -1, -2))

    _, c_fin, _, _, _ = demodulate_and_grad(x, Q, Omega, np.zeros((R_eff, S, S)))
    scores = np.sum(pm * c_fin, axis=(1, 2))
    best = int(np.argmax(scores))
    return {
        "Omega": Omega[best].copy(),
        "mean_c": float(scores[best] / max(1.0, float(S * (S - 1)))),
    }


def eval_demix_F(
    x_cand: np.ndarray,
    Q_cand: np.ndarray,
    Omega: np.ndarray,
    K_wave: np.ndarray,
    pair_mask: np.ndarray,
    sx_full: float,
    W_orig: int,
    params: ZeroClampBridgeParams,
    win_alpha: float,
    m_rg: float,
) -> np.ndarray:
    """Exact variational env-gated Free Coherence Capital for the Phase-2 blind de-mixing ODE."""
    R_b, M = Omega.shape[0], len(x_cand)
    x = np.broadcast_to(x_cand[None, :], (R_b, M))
    Q = np.broadcast_to(Q_cand[None, :, :], (R_b, M, Q_cand.shape[1]))
    _, c_wave, _, _, _ = demodulate_and_grad(x, Q, Omega, np.zeros((R_b, M, M)))
    if win_alpha > 0.0:
        diffx = x[:, :, None] - x[:, None, :]
        ell_b = sx_full * universal_ell_unit(W_orig, params.ell_mult) * m_rg
        env = (1.0 - win_alpha) + win_alpha * np.exp(-0.5 * (diffx * diffx) / (ell_b * ell_b))
    else:
        env = 1.0
    w_s = params.w_scale_for(W_orig) * 0.5
    return 0.5 * w_s * np.sum(
        pair_mask[None, :, :] * env * (K_wave * c_wave - clr_cost_exact(K_wave, params.r_wave)),
        axis=(1, 2),
    )


def run_blind_demix(
    x_cand: np.ndarray,
    Q_cand: np.ndarray,
    Omega_1: np.ndarray,
    sx_full: float,
    D: int,
    W_orig: int,
    params: ZeroClampBridgeParams,
    mode: str,
    rng: np.random.Generator,
    init_override: Optional[Dict[str, np.ndarray]] = None,
    start_time: float = 0.0,
    n_steps_override: Optional[int] = None,
    dt_override: Optional[float] = None,
    record_audit: bool = False,
) -> Dict[str, Any]:
    """Uniform-observer Phase-2 blind 50/50 two-wave de-mixing ODE on exact 1:1 union P_0 U P_1.

    Supported modes:
      - 'live_single'   : single-pass continuous variational env-gated Foundation CLR (MAIN ARM)
      - 'live_pool'     : 2-round continuous variational env-gated CLR with top-attractor K_wave pooling
      - 'discrete_pool' : HEADLINE VILLAIN (frozen K_wave inside each round; passive env-gated CLR pooled between rounds)
      - 'frozen'        : static K_wave === 1.0 throughout (dK/dt === 0)
    """
    valid_modes = ("live_single", "live_pool", "discrete_pool", "frozen")
    if mode not in valid_modes:
        raise ValueError(f"Unsupported demix mode: {mode}")

    M = len(x_cand)
    n_tr = M // 2
    R_b = int(init_override["Omega"].shape[0]) if init_override is not None else int(params.demix_R_batch)
    x = np.broadcast_to(x_cand[None, :], (R_b, M)).copy()
    Q = np.broadcast_to(Q_cand[None, :, :], (R_b, M, D)).copy()

    pair_mask = np.ones((M, M), dtype=np.float64) - np.eye(M, dtype=np.float64)
    for k in range(n_tr):
        pair_mask[2 * k, 2 * k + 1] = 0.0
        pair_mask[2 * k + 1, 2 * k] = 0.0
    pair_mask3 = pair_mask[None, :, :]
    ti, tj = np.triu_indices(M, k=1)
    act = pair_mask[ti, tj] > 0.5
    triu_i, triu_j = ti[act], tj[act]

    w_s = params.w_scale_for(W_orig) * 0.5
    ell_unit = universal_ell_unit(W_orig, params.ell_mult)
    eta_om_glob_eff = params.eta_om_global_for(W_orig)
    eta_Om_local_unit = params.eta_om_local_unit_for(W_orig)
    diffx = x[:, :, None] - x[:, None, :]
    sx_vec = max(float(sx_full), 0.1)
    sx2 = max(sx_vec * sx_vec, 0.25)
    dt = params.dt_for(W_orig) if dt_override is None else float(dt_override)

    Kw_pool = np.full((M, M), 1.0, dtype=np.float64)
    rounds = 1 if (mode in ("live_single", "frozen") or init_override is not None) else int(params.demix_n_rounds)
    best_Om = Omega_1.copy()
    best_Kw = Kw_pool.copy()
    T_auto = float(params.demix_T_blend_end)

    audit_out: Optional[Dict[str, Any]] = None
    auto_start_snap_best: Optional[Dict[str, np.ndarray]] = None
    Omega = np.zeros((R_b, D, D), dtype=np.float64)
    Kw_phys = np.ones((R_b, M, M), dtype=np.float64)

    for rd in range(rounds):
        if init_override is not None:
            Omega = np.array(init_override["Omega"], dtype=np.float64, copy=True)
            Kw_phys = np.array(init_override["K_wave"], dtype=np.float64, copy=True)
            Kw_rec = Kw_phys.copy()
        else:
            sig_j = float(params.demix_sig_j0 if rd == 0 else params.demix_sig_j1)
            jitter = rng.normal(0.0, sig_j, size=(R_b, D, D))
            jitter = 0.5 * (jitter - np.swapaxes(jitter, -1, -2))
            Omega = Omega_1[None, :, :] + jitter
            Kw_phys = np.broadcast_to(Kw_pool[None, :, :], (R_b, M, M)).copy()
            Kw_rec = Kw_phys.copy()

        total_steps = int(round((params.demix_T_end - start_time) / dt)) if n_steps_override is None else int(n_steps_override)

        def sched(t_p: float) -> Tuple[float, float, float, float]:
            u_rg, _ = _smooth_step(t_p, params.demix_T_lock_end, params.demix_T_rg_end)
            m_rg = float(W_orig) ** u_rg
            bl, _ = _smooth_step(t_p, params.demix_T_rg_end, params.demix_T_blend_end)
            win_alpha = 1.0 - bl
            f_g = min(1.0, (m_rg * m_rg - 1.0) / max(1.0, float(W_orig * W_orig - 1)))
            inv_eta = max(1e-9, (1.0 - f_g) * (m_rg * m_rg) / eta_Om_local_unit + f_g / eta_om_glob_eff)
            return win_alpha, m_rg, 1.0 / inv_eta, float(params.demix_eta_k_wave)

        def derivs_m(Om_, Kw_p, Kw_r, win_alpha, m_rg, eta_om_t, ekw_t):
            if win_alpha > 0.0:
                ell_b = sx_full * ell_unit * m_rg
                env = (1.0 - win_alpha) + win_alpha * np.exp(-0.5 * (diffx * diffx) / (ell_b * ell_b))
            else:
                env = np.ones_like(diffx)
            W_pair = w_s * pair_mask3 * Kw_p * env
            _, c_wave, _, _, gOm_raw = demodulate_and_grad(x, Q, Om_, W_pair)
            if win_alpha > 0.0:
                f_g = min(1.0, (m_rg * m_rg - 1.0) / max(1.0, float(W_orig * W_orig - 1)))
                inv_eta_b = (
                    (1.0 - f_g) * (m_rg * m_rg) * (sx_vec * sx_vec) / eta_Om_local_unit
                    + f_g * sx2 / eta_om_glob_eff
                )
                dOm = (1.0 / max(1e-9, inv_eta_b)) * gOm_raw
            else:
                dOm = eta_om_t * gOm_raw
            dKp = np.zeros_like(Kw_p)
            dKr = np.zeros_like(Kw_r)
            if ekw_t > 0.0 and mode != "frozen":
                cw_u = c_wave[:, triu_i, triu_j]
                env_u = env[:, triu_i, triu_j]
                if mode in ("live_pool", "live_single"):
                    kw_u = Kw_p[:, triu_i, triu_j]
                    dk = ekw_t * env_u * (bessel_r0(kw_u) * cw_u - 2.0 * kw_u / params.r_wave)
                    dKp[:, triu_i, triu_j] = dk
                    dKp[:, triu_j, triu_i] = dk
                elif mode == "discrete_pool":
                    kw_u = Kw_r[:, triu_i, triu_j]
                    dk = ekw_t * env_u * (bessel_r0(kw_u) * cw_u - 2.0 * kw_u / params.r_wave)
                    dKr[:, triu_i, triu_j] = dk
                    dKr[:, triu_j, triu_i] = dk
            return dOm, gOm_raw, dKp, dKr, c_wave

        K_min = float(np.min(Kw_phys))
        min_dF_post = float("inf")
        F_auto_start: Optional[np.ndarray] = None
        F_prev: Optional[np.ndarray] = None
        auto_sched_ref: Optional[Tuple[float, ...]] = None
        auto_sched_drift = 0.0
        auto_snap_all: Optional[Dict[str, np.ndarray]] = None
        int_Fdot_auto = np.zeros(R_b, dtype=np.float64)

        for step in range(total_steps):
            t1 = start_time + step * dt
            t2 = t1 + 0.5 * dt
            t_end = t1 + dt
            wa1, mrg1, eom1, ekw1 = sched(t1)
            wa2, mrg2, eom2, ekw2 = sched(t2)

            if record_audit and F_auto_start is None and t1 >= T_auto - 1e-12:
                F_auto_start = eval_demix_F(x_cand, Q_cand, Omega, Kw_phys, pair_mask, sx_full, W_orig, params, wa1, mrg1)
                F_prev = F_auto_start.copy()
                auto_sched_ref = (wa1, mrg1, eom1, ekw1)
                auto_snap_all = {"Omega": Omega.copy(), "K_wave": Kw_phys.copy()}
            if record_audit and auto_sched_ref is not None:
                for sc in ((wa1, mrg1, eom1, ekw1), (wa2, mrg2, eom2, ekw2)):
                    auto_sched_drift = max(auto_sched_drift, max(abs(a - b) for a, b in zip(sc, auto_sched_ref)))
                auto_sched_drift = max(auto_sched_drift, abs(wa1), abs(wa2))

            dOm1, _, dKp1, dKr1, _ = derivs_m(Omega, Kw_phys, Kw_rec, wa1, mrg1, eom1, ekw1)
            Omm = Omega + 0.5 * dt * dOm1
            Omm = 0.5 * (Omm - np.swapaxes(Omm, -1, -2))
            Kpm = Kw_phys + 0.5 * dt * dKp1
            Krm = Kw_rec + 0.5 * dt * dKr1
            km_min = min(float(np.min(Kpm)), float(np.min(Krm)))
            if not (km_min > 0.0 and math.isfinite(km_min)):
                raise RuntimeError(f"Demix midpoint bond positivity violation at step {step}: min_K={km_min}")

            dOm2, gOm2, dKp2, dKr2, cw2 = derivs_m(Omm, Kpm, Krm, wa2, mrg2, eom2, ekw2)
            if record_audit and F_auto_start is not None:
                D_Om = eom2 * np.sum(gOm2 * gOm2, axis=(1, 2))
                if mode in ("live_single", "live_pool") and ekw2 > 0.0:
                    D_Kw = 0.5 * w_s * np.sum(
                        pair_mask3 * ekw2 * bessel_r0(Kpm) * ((clr_cost_slope(Kpm, params.r_wave) - cw2) ** 2),
                        axis=(1, 2),
                    )
                else:
                    D_Kw = np.zeros(R_b)
                int_Fdot_auto += dt * (D_Om + D_Kw)

            Omega = Omega + dt * dOm2
            Omega = 0.5 * (Omega - np.swapaxes(Omega, -1, -2))
            Kw_phys = Kw_phys + dt * dKp2
            Kw_rec = Kw_rec + dt * dKr2
            k_now = min(km_min, float(np.min(Kw_phys)), float(np.min(Kw_rec)))
            if not (k_now > 0.0 and math.isfinite(k_now)):
                raise RuntimeError(f"Demix full-step bond positivity violation at step {step}: min_K={k_now}")
            K_min = min(K_min, k_now)

            if record_audit and F_auto_start is not None:
                wae, mrge, eome, ekwe = sched(t_end)
                if auto_sched_ref is not None:
                    auto_sched_drift = max(
                        auto_sched_drift,
                        max(abs(a - b) for a, b in zip((wae, mrge, eome, ekwe), auto_sched_ref)),
                        abs(wae),
                    )
                F_now = eval_demix_F(x_cand, Q_cand, Omega, Kw_phys, pair_mask, sx_full, W_orig, params, wae, mrge)
                min_dF_post = min(min_dF_post, float(np.min(F_now - F_prev)))
                F_prev = F_now

        Kw_eff = Kw_rec if mode == "discrete_pool" else Kw_phys
        _, c_fin, _, _, _ = demodulate_and_grad(x, Q, Omega, np.zeros((R_b, M, M)))
        F_w = 0.5 * w_s * np.sum(pair_mask3 * (Kw_eff * c_fin - clr_cost_exact(Kw_eff, params.r_wave)), axis=(1, 2))
        b_idx = int(np.argmax(F_w))
        best_Om = Omega[b_idx].copy()
        best_Kw = Kw_eff[b_idx].copy()
        top_mask = F_w >= (0.90 * F_w[b_idx]) if F_w[b_idx] > 0.0 else (np.arange(R_b) == b_idx)
        Kw_pool = np.mean(Kw_eff[top_mask], axis=0)

        if record_audit and rd == rounds - 1:
            t_fin = start_time + total_steps * dt
            waf, mrgf, _, _ = sched(t_fin)
            F_fin = eval_demix_F(x_cand, Q_cand, Omega, Kw_phys, pair_mask, sx_full, W_orig, params, waf, mrgf)
            dF_auto = (F_fin - F_auto_start) if F_auto_start is not None else np.zeros(R_b)
            bal_err = float(np.max(np.abs(dF_auto - int_Fdot_auto) / (np.abs(dF_auto) + 1.0)))
            skew_err = float(np.max(np.abs(Omega + np.swapaxes(Omega, 1, 2))))
            audit_out = {
                "work_auto": float(auto_sched_drift),
                "min_dF_post": float(min_dF_post),
                "K_min": float(K_min),
                "skew_err": skew_err,
                "balance_err": bal_err,
            }
            if auto_snap_all is not None:
                auto_start_snap_best = {
                    "Omega": auto_snap_all["Omega"][b_idx : b_idx + 1].copy(),
                    "K_wave": auto_snap_all["K_wave"][b_idx : b_idx + 1].copy(),
                }

    _, c_b, _, _, _ = demodulate_and_grad(x_cand[None, :], Q_cand[None, :, :], best_Om[None, :, :], np.zeros((1, M, M)))
    cand_score = np.sum(pair_mask * c_b[0], axis=1) if mode == "frozen" else np.sum(pair_mask * best_Kw, axis=1)
    res: Dict[str, Any] = {
        "Omega": best_Om,
        "K_wave": best_Kw,
        "Omega_all": Omega,
        "K_wave_all": Kw_phys,
        "cand_score": cand_score,
    }
    if audit_out is not None:
        res["audit"] = audit_out
    if auto_start_snap_best is not None:
        res["auto_start_snap_best"] = auto_start_snap_best
    return res
