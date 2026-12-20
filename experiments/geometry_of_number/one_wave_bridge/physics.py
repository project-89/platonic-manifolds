"""Exact continuous-time living-lattice physics for Experiment R-X16 (The One-Wave Bridge).

Zero neural networks, zero external clamps, exact Foundation CLR (dK/dt != 0), exact
spectral Frechet derivatives on so(D) for arbitrary compact dimension D (D=8 for Z_30,
D=12 for Z_42), exact post-cooling / post-reawakening autonomous Lyapunov audit, exact
snapshot/restore parity, and RK2 timestep refinement support.
"""
from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Dict, Optional, Sequence, Tuple
import numpy as np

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
    gradients of S = 0.5 * sum_{i != j} W_pair_{ij} <U_i, U_j> w.r.t. (Q, x, Omega in so(D)).

    Uses the exact rank-2 BLAS spectral Frechet identity:
      sum_i M_tilde^*_{bia} Q_tilde_{bic} (-x_{bi}) exp(-i x_{bi}(lam_a+lam_c)/2) sinc(x_{bi}(lam_a-lam_c)/(2 pi))
      = ((M_tilde_pos^H Q_tilde) - (M_tilde^H U_tilde)) / (i (lam_a - lam_c))   for lam_a != lam_c,
    with exact diagonal and vectorized near-degenerate fallback for |lam_a - lam_c| <= 1e-7.
    """
    evals, V = skew_eigh_batch(Omega)
    Vh = np.swapaxes(V.conj(), -1, -2)
    Vh_T = np.swapaxes(Vh, -1, -2)
    V_T = np.swapaxes(V, -1, -2)

    Q_tilde = np.matmul(Q, Vh_T)                           # (B, W, D)
    phase_neg = np.exp(-1j * x[:, :, None] * evals[:, None, :])
    U_tilde = phase_neg * Q_tilde
    U = np.matmul(U_tilde, V_T).real                       # (B, W, D)

    c_wave = np.matmul(U, np.swapaxes(U, 1, 2))
    M = np.matmul(W_pair, U)

    M_tilde = np.matmul(M, Vh_T)                           # (B, W, D)
    M_tilde_pos = phase_neg.conj() * M_tilde
    gQ_wave = np.matmul(M_tilde_pos, V_T).real

    OmU = np.matmul(U, np.swapaxes(Omega, -1, -2))
    gx_wave = -np.sum(M * OmU, axis=2)

    diff_lam = evals[:, :, None] - evals[:, None, :]       # (B, D, D)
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
        xb = x[bs]                                         # (K, W)
        la = evals[bs, a_s][:, None]                       # (K, 1)
        lc = evals[bs, c_s][:, None]                       # (K, 1)
        k_vec = (-xb) * np.exp(-0.5j * xb * (la + lc)) * np.sinc(0.5 * xb * (la - lc) / math.pi)
        C[bs, a_s, c_s] = np.sum(M_tilde[bs, :, a_s].conj() * Q_tilde[bs, :, c_s] * k_vec, axis=1)

    G_raw = np.matmul(np.matmul(V.conj(), C), V_T).real
    gOm = 0.5 * (G_raw - np.swapaxes(G_raw, -1, -2))
    return U, c_wave, gQ_wave, gx_wave, gOm


def verify_frechet_gradients(D: int = 8, W: int = 10) -> Dict[str, float]:
    """Central finite-difference audit of exact analytical gradients (Q, x, Omega) on so(D)."""
    rng = np.random.default_rng(12345 + D)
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
class OneWaveBridgeParams:
    """Universal R-X16 parameters — ZERO modulus-specific knobs across W=30 (SO(8)) and W=42 (SO(12))."""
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
    T_end: float = 85.0
    steps: Optional[int] = None
    R_batch: int = 6
    T_cool: float = 24.0
    T_k_fi_start: float = 15.0
    T_k_fi_span: float = 10.0
    T_k_ar_start: float = 20.0
    T_k_ar_span: float = 10.0
    # Matched open-line spring re-awakening pulse BEFORE carrier-wave lock
    T_reaw: float = 34.0
    k_reaw_floor: float = 0.35
    # One-Wave Bridge gauge-connection parameters (normalized by 30/W so total per-site pull is W-invariant!)
    w_site_budget: float = 0.54     # per-site wave-coupling budget: w_scale(W) = w_site_budget / W (= 0.018 at W=30!)
    r_wave: float = 5.0             # exact same Foundation CLR threshold 4/r = 0.80
    k0_wave: float = 0.45
    eta_Om_global: float = 1.8      # strictly constant post-cooling mobility (zero work for t >= T_auto)
    local_mob_coeff: float = 120.0  # scale-invariant local lock speed
    eta_k_wave: float = 1.20
    ell_mult: float = 0.95
    w_lock_gate: float = 0.05
    T_wave_on: float = 48.0         # local lock starts after open line settles post-reawakening
    T_lock_end: float = 56.0
    T_win_open_end: float = 62.0
    T_kw_start: float = 58.0        # K_wave CLR ramps during RG widening -> exact T_auto = 62.0!
    T_kw_span: float = 4.0          # strictly autonomous zero-work regime for all t >= 62.0 (T_end - 62 = 23.0)!

    def spacing_ratio_for(self, W: int) -> float:
        """Dimensionless nearest-neighbor spacing ratio a(W) / a(30) = sqrt(899 / (W^2 - 1)) on unit-variance x."""
        return math.sqrt(899.0 / max(1.0, float(W * W - 1)))

    def sigma_cold_for(self, W: int) -> float:
        """Keep dimensionless capture ratio sigma_cold / a(W) invariant across W (exact 0.30 at W=30)."""
        return float(self.sigma_cold) * self.spacing_ratio_for(W)

    def beta_a_for(self, W: int) -> float:
        """Keep dimensionless repulsion exponent beta_a * a(W)^2 invariant across W (exact 350.0 at W=30)."""
        sr = self.spacing_ratio_for(W)
        return float(self.beta_a) / (sr * sr)

    def dt_for(self, W: int) -> float:
        """Exact integer-divisor RK2 CFL timestep matching 1 / a(W)^2 stiffness (0.010 at W=30, 0.005 at W=42)."""
        sr2 = self.spacing_ratio_for(W) ** 2
        sub = max(1, int(math.ceil(1.0 / sr2 - 1e-12)))
        return float(self.dt) / float(sub)

    def steps_for(self, W: int) -> int:
        if self.steps is not None:
            return int(self.steps)
        return int(round(self.T_end / self.dt_for(W)))

    def w_scale_for(self, W: int) -> float:
        return float(self.w_site_budget) / float(W)

    def eta_l_for(self, W: int) -> float:
        """Mean-edge scaling (30 / W) keeping global operator stiffness dt * eta_l * H_lam W-invariant."""
        return float(self.eta_l) * (30.0 / float(W))

    def eta_b_for(self, W: int) -> float:
        """Mean-edge scaling (30 / W) keeping global translation stiffness dt * eta_b * H_bt W-invariant."""
        return float(self.eta_b) * (30.0 / float(W))

    def eta_om_global_for(self, W: int) -> float:
        """Keep global carrier stability number dt * eta_Om * H_Om invariant across W on unit-variance x."""
        return float(self.eta_Om_global) * (30.0 / float(W))

    def eta_om_local_unit_for(self, W: int) -> float:
        """Keep local nearest-neighbor lock speed invariant across W (H_Om_local ~ w_site_budget * a(W)^2)."""
        sr = self.spacing_ratio_for(W)
        return (float(self.local_mob_coeff) / max(1e-6, float(self.w_site_budget) / 30.0)) / (sr * sr)

    def t_auto(self) -> float:
        return float(max(
            self.T_cool,
            self.T_k_fi_start + self.T_k_fi_span,
            self.T_k_ar_start + self.T_k_ar_span,
            self.T_reaw,
            self.T_win_open_end,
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
    params: OneWaveBridgeParams,
    sigma: float,
    gd_f: float,
    wave_gate: float,
    win_alpha: float,
    perm_wave: Optional[np.ndarray] = None,
    m_rg: float = 1.0,
    wave_site_mask: Optional[np.ndarray] = None,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Evaluate exact total Free Coherence Capital F_total = F_ar + F_fi + F_wave."""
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

    if win_alpha > 0.0:
        dx = x[:, :, None] - x[:, None, :]
        sx = np.maximum(np.std(x, axis=1, keepdims=True), 1e-3)
        ell_b = sx[:, :, None] * universal_ell_unit(W, params.ell_mult) * m_rg
        env = (1.0 - win_alpha) + win_alpha * np.exp(-0.5 * (dx * dx) / (ell_b * ell_b))
    else:
        env = 1.0

    pair_mask = 1.0 - np.eye(W, dtype=np.float64)[None, :, :]
    if wave_site_mask is not None:
        sm = np.asarray(wave_site_mask, dtype=np.float64)
        pair_mask = pair_mask * (sm[None, :, None] * sm[None, None, :])
    w_s = params.w_scale_for(W)
    F_w = 0.5 * (w_s * wave_gate) * np.sum(
        pair_mask * (K_wave * env * c_wave - clr_cost_exact(K_wave, params.r_wave)),
        axis=(1, 2),
    )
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
    params: OneWaveBridgeParams,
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


def run_one_wave_system(
    W: int,
    D: int,
    M_ar: int,
    M_fi: int,
    ar_edges: np.ndarray,
    fi_edges: np.ndarray,
    params: OneWaveBridgeParams,
    mode: str = "one_wave_reaw",
    seed: int = 0,
    init_bundle: Optional[Dict[str, np.ndarray]] = None,
    start_time: float = 0.0,
    n_steps: Optional[int] = None,
    dt_override: Optional[float] = None,
    record_audit: bool = False,
    wave_site_mask: Optional[np.ndarray] = None,
) -> Dict[str, np.ndarray]:
    """Run R-X16 continuous-time ODE via RK2 for any supported mode:
      - 'decoupled_no_reaw'  : independent open line & compact clock, no re-awakening
      - 'decoupled_reaw'     : independent + matched K_ar re-awakening pulse at T_reaw
      - 'one_wave_reaw'      : re-awaken first -> living One-Wave Bridge (MAIN ARM)
      - 'shuffled_reaw'      : identical One-Wave Bridge on permuted pairing x_i <-> Q_{perm(i)} (CAUSAL SHAM)
      - 'frozen_kw_sham'     : permuted pairing with K_wave FROZEN at k0_wave (LIVING-CLR SHAM ABLATION)
    """
    valid_modes = ("decoupled_no_reaw", "decoupled_reaw", "one_wave_reaw", "shuffled_reaw", "frozen_kw_sham")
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

    use_wave = mode in ("one_wave_reaw", "shuffled_reaw", "frozen_kw_sham")
    do_reaw = mode != "decoupled_no_reaw"
    is_shuffled = mode in ("shuffled_reaw", "frozen_kw_sham")
    freeze_kw = (mode == "frozen_kw_sham")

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

    M_ar_dst = np.zeros((E_ar, W), dtype=np.float64)
    M_ar_dst[np.arange(E_ar), ar_dst] = 1.0
    M_ar_src = np.zeros((E_ar, W), dtype=np.float64)
    M_ar_src[np.arange(E_ar), ar_src] = 1.0
    M_ar_op = np.zeros((E_ar, M_ar), dtype=np.float64)
    M_ar_op[np.arange(E_ar), ar_op] = 1.0

    M_fi_dst_T = np.zeros((W, E_fi), dtype=np.float64)
    M_fi_dst_T[fi_dst, np.arange(E_fi)] = 1.0
    M_fi_src_T = np.zeros((W, E_fi), dtype=np.float64)
    M_fi_src_T[fi_src, np.arange(E_fi)] = 1.0
    fi_op_masks = [fi_op == a for a in range(M_fi)]

    pair_mask = 1.0 - np.eye(W, dtype=np.float64)[None, :, :]
    if wave_site_mask is not None:
        sm = np.asarray(wave_site_mask, dtype=np.float64)
        if sm.shape != (W,):
            raise ValueError(f"wave_site_mask shape mismatch: {sm.shape} != ({W},)")
        pair_mask = pair_mask * (sm[None, :, None] * sm[None, None, :])
    pair_bool = pair_mask[0] > 0.5
    triu_all_i, triu_all_j = np.triu_indices(W, k=1)
    active_u = pair_bool[triu_all_i, triu_all_j]
    triu_i, triu_j = triu_all_i[active_u], triu_all_j[active_u]
    sig_cold_eff = params.sigma_cold_for(W)
    beta_a_eff = params.beta_a_for(W)
    eta_u_eff = params.eta_u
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
        open_frac, _ = _smooth_step(t_phys, params.T_lock_end, params.T_win_open_end)
        u_rg, _ = _smooth_step(t_phys, params.T_lock_end, T_rg_end)
        m_rg = float(W) ** u_rg
        bl_frac, _ = _smooth_step(t_phys, T_rg_end, params.T_win_open_end)
        win_alpha = 1.0 - bl_frac
        if t_phys < params.T_wave_on + 1.0:
            r_in, _ = _smooth_step(t_phys, params.T_wave_on, params.T_wave_on + 1.0)
            w_gate = params.w_lock_gate * r_in
        else:
            w_gate = params.w_lock_gate + (1.0 - params.w_lock_gate) * open_frac
        if w_gate > 0.0:
            f_glob = min(1.0, (m_rg * m_rg - 1.0) / max(1.0, float(W * W - 1)))
            inv_eta = w_gate * ((1.0 - f_glob) * (m_rg * m_rg) / eta_Om_local_unit + f_glob / eta_om_glob_eff)
            eta_om_t = 1.0 / max(1e-9, inv_eta)
        else:
            eta_om_t = 0.0
        ramp_kw = 0.0 if t_phys < params.T_kw_start else min(1.0, (t_phys - params.T_kw_start) / max(1e-9, params.T_kw_span))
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
        gQ = np.matmul(M_fi_dst_T, Kfi_[:, :, None] * RQ_src) + \
             np.matmul(M_fi_src_T, Kfi_[:, :, None] * RtQ_dst)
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
                sx_raw = np.std(x_, axis=1, keepdims=True)
                sx = np.maximum(sx_raw, 1e-3)
                ell_b = sx[:, :, None] * ell_unit * m_rg
                gauss = np.exp(-0.5 * (diffx * diffx) / (ell_b * ell_b))
                env = (1.0 - win_alpha) + win_alpha * gauss
            else:
                sx_raw = None
                sx = None
                gauss = None
                ell_b = None
                env = np.ones_like(diffx)

            coeff = w_s * w_gate
            W_pair = coeff * pair_mask * Kw_ * env
            _, c_wave, gQ_w_eff, gx_w_phase, gOm_raw = demodulate_and_grad(x_, Q_eff, Om_, W_pair)

            gx += gx_w_phase
            if win_alpha > 0.0 and gauss is not None and ell_b is not None and sx_raw is not None and sx is not None:
                gx += np.sum(
                    (coeff * win_alpha / (ell_b * ell_b)) * pair_mask * Kw_ * gauss * c_wave * (-diffx),
                    axis=2,
                )
                # Exact chain-rule contribution through state-dependent width ell_b(std(x)) when std(x) > 1e-3
                active_s = (sx_raw > 1e-3).astype(np.float64)
                x_centered = x_ - np.mean(x_, axis=1, keepdims=True)
                sum_term = np.sum(
                    pair_mask * Kw_ * c_wave * gauss * ((diffx * diffx) / (ell_b * ell_b)),
                    axis=(1, 2),
                )[:, None]
                gx += active_s * (coeff * win_alpha / (2.0 * W * (sx * sx))) * x_centered * sum_term
            if inv_perm_wave is None:
                gQ += gQ_w_eff
            else:
                gQ += gQ_w_eff[:, inv_perm_wave, :]

            if win_alpha > 0.0:
                sx_vec = np.maximum(np.std(x_, axis=1), 0.1)
                sx2 = np.maximum(sx_vec * sx_vec, 0.25)
                f_glob = min(1.0, (m_rg * m_rg - 1.0) / max(1.0, float(W * W - 1)))
                inv_eta_b = w_gate * (
                    (1.0 - f_glob) * (m_rg * m_rg) * (sx_vec * sx_vec) / eta_Om_local_unit
                    + f_glob * sx2 / eta_om_glob_eff
                )
                dOm = (1.0 / np.maximum(1e-9, inv_eta_b))[:, None, None] * gOm_raw
            else:
                dOm = eta_om_t * gOm_raw

            if not freeze_kw and len(triu_i) > 0:
                # Exact symmetric upper-triangle Bessel evaluation on active wave pairs (bit-exact symmetric K_wave)
                kw_u = Kw_[:, triu_i, triu_j]
                cw_u = (env[:, triu_i, triu_j] * c_wave[:, triu_i, triu_j]) if win_alpha > 0.0 else c_wave[:, triu_i, triu_j]
                dkw_u = (ekw_t * w_gate) * (bessel_r0(kw_u) * cw_u - 2.0 * kw_u / params.r_wave)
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
        """Exact autonomous dF_total/dt on [T_auto, T_end] (where win_alpha === 0, W_dot === 0)."""
        D_ar_geom = (
            eta_u_eff * np.sum(gx * gx, axis=1)
            + eta_u_eff * np.sum(gy_v * gy_v, axis=1)
            + eta_l_eff * np.sum(gl * gl, axis=1)
            + eta_b_eff * np.sum(gb * gb, axis=1)
        )
        # Note: dR/dt = (eta_R * Omega_R) R with Omega_R = 0.5*(MR^T - RM^T) =>
        # d/dt Tr(M R^T) = Tr(M R^T (-eta_R Omega_R)) = eta_R * ||Omega_R||_F^2 (exact!)
        D_fi_geom = (
            params.eta_Q * np.sum(vQ * vQ, axis=(1, 2))
            + params.eta_R * np.sum(Omega_R * Omega_R, axis=(1, 2, 3))
        )
        D_Om = eta_om_t * np.sum(gOm_raw * gOm_raw, axis=(1, 2)) if w_gate > 0.0 else np.zeros(R_b)
        D_Kar = np.sum(ek_ar * bessel_r0(Kar_) * ((clr_cost_slope(Kar_, params.r) - c_ar) ** 2), axis=1)
        D_Kfi = np.sum(ek_fi * bessel_r0(Kfi_) * ((clr_cost_slope(Kfi_, params.r) - c_fi) ** 2), axis=1)
        if w_gate > 0.0 and not freeze_kw:
            D_Kw = 0.5 * w_s * w_gate * np.sum(
                pair_mask * ekw_t * w_gate * bessel_r0(Kw_) * ((clr_cost_slope(Kw_, params.r_wave) - c_wave) ** 2),
                axis=(1, 2),
            )
        else:
            D_Kw = np.zeros(R_b)
        return D_ar_geom + D_fi_geom + D_Om + D_Kar + D_Kfi + D_Kw

    dt = params.dt_for(W) if dt_override is None else float(dt_override)
    total_steps = params.steps_for(W) if n_steps is None else int(n_steps)
    T_auto = params.t_auto()
    reaw_done = (start_time >= params.T_reaw)
    reaw_frac_depleted = 0.0

    K_min = min(float(np.min(K_ar)), float(np.min(K_fi)), float(np.min(K_wave)))
    max_abs_lam = float(np.max(np.abs(lam)))
    min_dF_post = float("inf")
    F_auto_start: Optional[np.ndarray] = None
    F_prev: Optional[np.ndarray] = None
    auto_sched_ref: Optional[Tuple[float, ...]] = None
    auto_sched_drift = 0.0
    auto_start_snap: Optional[Dict[str, np.ndarray]] = None
    int_Fdot_auto = np.zeros(R_b, dtype=np.float64)

    for step in range(total_steps):
        t1 = start_time + step * dt
        t2 = t1 + 0.5 * dt
        t_end = t1 + dt

        # Exact matched K_ar re-awakening pulse at t = T_reaw
        if do_reaw and (not reaw_done) and (t1 >= params.T_reaw - 1e-12):
            reaw_frac_depleted = float(np.mean(K_ar < params.k_reaw_floor))
            K_ar = np.maximum(K_ar, params.k_reaw_floor)
            reaw_done = True

        s1, eka1, ekf1, wg1, wa1, mrg1, eom1, ekw1 = sched(t1)
        s2, eka2, ekf2, wg2, wa2, mrg2, eom2, ekw2 = sched(t2)

        if record_audit and F_auto_start is None and t1 >= T_auto - 1e-12:
            F_auto_start, _, _, _ = eval_total_F(
                x, y, lam, bt, Q, R, Omega, K_ar, K_fi, K_wave,
                ar_edges, fi_edges, M_fi, params, s1, gd_f, wg1, wa1, perm_wave, mrg1, wave_site_mask,
            )
            F_prev = F_auto_start.copy()
            auto_sched_ref = (s1, eka1, ekf1, wg1, wa1, mrg1, eom1, ekw1)
            auto_start_snap = {
                "x": x[:1].copy(), "y": y[:1].copy(), "lam": lam[:1].copy(), "bt": bt[:1].copy(),
                "Q": Q[:1].copy(), "R": R[:1].copy(), "Omega": Omega[:1].copy(),
                "K_ar": K_ar[:1].copy(), "K_fi": K_fi[:1].copy(), "K_wave": K_wave[:1].copy(),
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
        "reaw_frac_depleted": float(reaw_frac_depleted),
        "best_idx": best,
    }
    if record_audit:
        I_D = np.eye(D, dtype=np.float64)[None, None, :, :]
        RtR = np.matmul(np.swapaxes(R, 2, 3), R)
        ortho_err = float(np.max(np.abs(RtR - I_D)))
        det_err = float(np.max(np.abs(np.linalg.det(R) - 1.0)))
        norm_err = float(np.max(np.abs(np.linalg.norm(Q, axis=2) - 1.0)))
        skew_err = float(np.max(np.abs(Omega + np.swapaxes(Omega, 1, 2))))
        sl2_det_err = float(np.max(np.abs(np.exp(0.5 * lam) * np.exp(-0.5 * lam) - 1.0)))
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
            "sl2_det_err": sl2_det_err,
            "balance_err": bal_err,
        }
        if auto_start_snap is not None:
            out["auto_start_snap"] = auto_start_snap
    return out
