"""Pure coupled-oscillator & operator physics engine for Experiment R-J14.

Zero neural networks, zero backpropagation, zero random matrix draws in Gate 4.
Every living bond evolves strictly via Foundation CliffordCLR (dK/dt != 0).
"""
from __future__ import annotations

from typing import Any, Dict, List, Sequence, Tuple

import numpy as np
from scipy.special import erf, i0e, i1e

from worlds import (
    BLIND_AIRY_GAMMA,
    BLIND_MODULI,
    BLIND_SIGMA_R,
    Gate2BlindSingleWorld,
    Gate3BlindMultiWorld,
    Gate4SpectralClock,
)


# ---------------------------------------------------------------------------
# 1. Foundation Bessel R0(K), CliffordCLR, and Bessel Bond Potential U_CLR(K)
# ---------------------------------------------------------------------------

def bessel_r0(k: np.ndarray | float) -> np.ndarray:
    """Exact Bessel coherence ratio R0(K) = I1(K) / I0(K) using exponentially scaled forms."""
    arr = np.asarray(k, dtype=np.float64)
    abs_k = np.abs(arr)
    safe = np.where(abs_k < 1e-12, 1.0, arr)
    ratio = i1e(safe) / i0e(safe)
    return np.where(abs_k < 1e-12, 0.5 * arr, ratio)


def clr_drift(eta: float, r_eff: float, c_drive: np.ndarray | float, k: np.ndarray | float) -> np.ndarray:
    """Exact Foundation.Rung0.clrDrift: eta * (c * R0(K) - 2 * K / r)."""
    k_arr = np.asarray(k, dtype=np.float64)
    c_arr = np.asarray(c_drive, dtype=np.float64)
    return eta * (c_arr * bessel_r0(k_arr) - 2.0 * k_arr / r_eff)


def clr_potential_u(r_eff: float, k_vec: np.ndarray) -> float:
    """Exact Bessel maintenance potential U_CLR(K) = (2/r) int_0^K (s / R0(s)) ds via 32-pt Gauss-Legendre."""
    nodes, weights = np.polynomial.legendre.leggauss(32)
    total = 0.0
    for k in np.asarray(k_vec, dtype=np.float64).ravel():
        if k <= 0.0:
            continue
        s = 0.5 * k * (nodes + 1.0)
        r0_s = bessel_r0(s)
        integrand = np.where(s < 1e-9, 2.0 + 0.25 * s * s, s / r0_s)
        total += (2.0 / r_eff) * 0.5 * k * float(np.dot(weights, integrand))
    return float(total)


def evolve_living_clr(
    c_drive: np.ndarray,
    r_eff: float,
    eta: float = 3.0,
    k_init: float = 0.25,
    dt: float = 0.10,
    n_steps: int = 900,
    mode: str = "living_clr",
) -> np.ndarray:
    """Evolve bond couplings K under living Foundation CliffordCLR, frozen_k, or simple_leaky."""
    c = np.asarray(c_drive, dtype=np.float64)
    k = np.full(c.shape, float(k_init), dtype=np.float64)
    if mode == "frozen_k":
        return k
    if mode == "simple_leaky":
        for _ in range(n_steps):
            dk1 = eta * (c - k)
            k_pred = np.maximum(1e-12, k + dt * dk1)
            dk2 = eta * (c - k_pred)
            k = np.maximum(1e-12, k + 0.5 * dt * (dk1 + dk2))
        return k
    if mode == "living_clr":
        for _ in range(n_steps):
            dk1 = clr_drift(eta, r_eff, c, k)
            k_pred = np.maximum(1e-12, k + dt * dk1)
            dk2 = clr_drift(eta, r_eff, c, k_pred)
            k = np.maximum(1e-12, k + 0.5 * dt * (dk1 + dk2))
        return k
    raise ValueError(f"Unknown evolution mode: {mode}")


# ---------------------------------------------------------------------------
# 2. Exact Finite-Ring Weyl Operators, Fabry-Perot Airy Comb & RMT Diagnostics
# ---------------------------------------------------------------------------

def shift_mat(q: int, power: int = 1) -> np.ndarray:
    m = np.zeros((q, q), dtype=np.complex128)
    p = power % q
    for x in range(q):
        m[(x + p) % q, x] = 1.0
    return m


def dil_mat(q: int, a: int) -> np.ndarray:
    m = np.zeros((q, q), dtype=np.complex128)
    a_mod = a % q
    for x in range(q):
        m[(a_mod * x) % q, x] = 1.0
    return m


def legendre_symbol(x: int, q: int) -> float:
    xm = x % q
    if xm == 0:
        return 0.0
    v = pow(xm, (q - 1) // 2, q)
    return 1.0 if v == 1 else -1.0


def canonical_arithmetic_potential(q: int) -> np.ndarray:
    xs = np.arange(q, dtype=np.int64)
    x2 = (xs * xs) % q
    x3 = (x2 * xs) % q
    chi = np.array([legendre_symbol(int(x), q) for x in xs], dtype=np.float64)
    return (
        np.cos(2.0 * np.pi * x2 / float(q))
        + 0.60 * np.sin(2.0 * np.pi * x3 / float(q))
        + 0.35 * chi
    )


def fabry_perot_modular_response(
    candidates: np.ndarray,
    clock_phasors: np.ndarray,
    gamma: float = BLIND_AIRY_GAMMA,
) -> np.ndarray:
    """Product of 4-clock Fabry-Perot Airy comb intensities ((1 - gamma) / (1 - gamma cos dtheta))^2."""
    resp = np.ones(len(candidates), dtype=np.float64)
    num = 1.0 - gamma
    for l_i, q in enumerate(BLIND_MODULI):
        pred = np.exp(2j * np.pi * (candidates % q).astype(np.float64) / float(q))
        cos_d = np.clip(np.real(clock_phasors[l_i] * np.conj(pred)), -1.0, 1.0)
        airy_l = (num / (1.0 - gamma * cos_d)) ** 2
        resp *= np.clip(airy_l, 0.0, 1.0)
    return resp


def consecutive_gap_ratio(eigs: np.ndarray, bulk_lo: float = 0.10, bulk_hi: float = 0.90) -> float:
    """Mean bulk consecutive spectral gap ratio <r>, preserving zero degenerate gaps as 0.0."""
    e = np.sort(np.real(np.asarray(eigs, dtype=np.float64)))
    n = len(e)
    d = np.diff(e[int(bulk_lo * n):int(bulk_hi * n)])
    if len(d) < 2:
        return 0.0
    a = d[:-1]
    b = d[1:]
    mx = np.maximum(a, b)
    mn = np.minimum(a, b)
    ratios = np.where(mx <= 1e-13, 0.0, mn / np.where(mx <= 1e-13, 1.0, mx))
    return float(np.mean(ratios))


def unfold_bulk_spectrum(eigs: np.ndarray, bulk_lo: float = 0.10, bulk_hi: float = 0.90, bandwidth_frac: float = 0.12) -> Tuple[np.ndarray, np.ndarray, float]:
    """Smooth strictly-monotonic macroscopic Gaussian-CDF unfolding of the middle-80% bulk to unit mean spacing."""
    e = np.sort(np.real(np.asarray(eigs, dtype=np.float64)))
    n = len(e)
    eb = e[int(bulk_lo * n):int(bulk_hi * n)]
    span = float(e[-1] - e[0])
    if span <= 0.0:
        raise ValueError("Degenerate zero-span spectrum cannot be unfolded.")
    sigma = float(bandwidth_frac) * span
    u = 0.5 * np.sum(1.0 + erf((eb[:, None] - e[None, :]) / (np.sqrt(2.0) * sigma)), axis=1)
    raw_diffs = np.diff(u)
    min_raw_diff = float(np.min(raw_diffs)) if len(raw_diffs) > 0 else 0.0
    if min_raw_diff <= 0.0:
        raise ValueError(f"Non-monotonic Gaussian-CDF unfolding detected: min_diff={min_raw_diff}")
    mean_s = float(np.mean(raw_diffs))
    u_norm = u / mean_s
    s_norm = raw_diffs / mean_s
    return u_norm, s_norm, min_raw_diff / mean_s


def compute_multi_rmt_diagnostics(eigs: np.ndarray) -> Dict[str, Any]:
    """Compute all 4 RMT diagnostics: <r>, P(s < 0.25), Wigner-surmise KS, and Sigma^2(L=3)."""
    r_mean = consecutive_gap_ratio(eigs)
    u, s, min_unfolded_diff = unfold_bulk_spectrum(eigs)
    p_small = float(np.mean(s < 0.25))

    s_sorted = np.sort(s)
    m = len(s_sorted)
    emp_hi = np.arange(1, m + 1, dtype=np.float64) / float(m)
    emp_lo = np.arange(0, m, dtype=np.float64) / float(m)

    def ks_dist(cdf: np.ndarray) -> float:
        return float(max(np.max(np.abs(emp_hi - cdf)), np.max(np.abs(emp_lo - cdf))))

    cdf_p = 1.0 - np.exp(-s_sorted)
    cdf_o = 1.0 - np.exp(-0.25 * np.pi * (s_sorted ** 2))
    cdf_u = erf(2.0 * s_sorted / np.sqrt(np.pi)) - (4.0 * s_sorted / np.pi) * np.exp(-4.0 * (s_sorted ** 2) / np.pi)

    ks_p = ks_dist(cdf_p)
    ks_o = ks_dist(cdf_o)
    ks_u = ks_dist(cdf_u)
    best_idx = int(np.argmin([ks_p, ks_o, ks_u]))
    best_class = ("POISSON", "GOE", "GUE")[best_idx]

    # Long-range spectral rigidity: number variance Sigma^2(L = 3.0) over 120 sliding unfolded windows
    win_l = 3.0
    u_min, u_max = float(u[0]), float(u[-1]) - win_l
    if u_max > u_min + 1e-6:
        starts = np.linspace(u_min, u_max, 120)
        counts = np.searchsorted(u, starts + win_l) - np.searchsorted(u, starts)
        sigma2 = float(np.var(counts.astype(np.float64)))
    else:
        sigma2 = 0.0

    return {
        "r_mean": r_mean,
        "min_unfolded_diff": float(min_unfolded_diff),
        "p_small_025": p_small,
        "ks_poisson": ks_p,
        "ks_goe": ks_o,
        "ks_gue": ks_u,
        "ks_class": best_class,
        "sigma2_l3": sigma2,
    }


# ---------------------------------------------------------------------------
# 3. Gate 1: Finite-Dimensional Spot Checks & Autonomous Coupled J+M ODE
# ---------------------------------------------------------------------------

def verify_spot_checks_gate1() -> Dict[str, float]:
    """Finite-dimensional numerical spot checks accompanying the Lean 4 kernel receipt."""
    # Check 1: AM-GM Schur vs additive separation window (Theorem 1)
    r_am = 22.0
    t_am = 0.475
    m_am = 0.14
    amgm_ok = (
        t_am < 0.5 * (1.0 + m_am)
        and m_am < 4.0 / r_am < t_am * t_am
        and float(clr_drift(1.0, r_am, m_am, 0.4)) < 0.0
        and float(clr_drift(1.0, r_am, t_am * t_am, 0.1)) > 0.0
    )

    # Check 2: Full 3-generator Adelic Hamiltonian symmetries across q in {11, 23, 31} (Theorem 4)
    h3_sym_err = 0.0
    h3_min_trs_break = 1e9
    for q in (11, 23, 31):
        v = canonical_arithmetic_potential(q)
        h0 = np.diag(v.astype(np.complex128))
        ws = [shift_mat(q, 1) @ dil_mat(q, 2), shift_mat(q, 2) @ dil_mat(q, 3), shift_mat(q, 3) @ dil_mat(q, 5)]
        phis = (np.pi / 3.0, np.pi / 5.0, np.pi / 7.0)
        h_zero = h0 + 0.0 * sum(w + w.conj().T for w in ws) / 6.0
        h_sym = h0 + 1.2 * sum(w + w.conj().T for w in ws) / 6.0
        h_ch = h0 + 1.2 * sum(np.exp(1j * ph) * w + np.exp(-1j * ph) * w.conj().T for ph, w in zip(phis, ws)) / 6.0
        h3_sym_err = max(
            h3_sym_err,
            float(np.linalg.norm(h_sym.conj().T - h_sym)),
            float(np.linalg.norm(h_ch.conj().T - h_ch)),
            float(np.linalg.norm(h_zero - h0)),
            float(np.linalg.norm(h_sym.T - h_sym)),
        )
        h3_min_trs_break = min(h3_min_trs_break, float(np.linalg.norm(h_ch.T - h_ch)))

    # Check 3: Mixed 6-channel commutator drives (Theorem 5)
    mix_err = 0.0
    for q in (11, 23):
        s1 = shift_mat(q, 1)
        for k in (1, 2, 3):
            sk = shift_mat(q, k)
            c_sh = float(np.sum(np.abs(sk @ s1 - s1 @ sk) ** 2)) / (2.0 * q)
            mix_err = max(mix_err, abs(c_sh))
        for a in (2, 3, 5):
            ma = dil_mat(q, a)
            c_w = float(np.sum(np.abs(ma @ s1 - s1 @ ma) ** 2)) / (2.0 * q)
            mix_err = max(mix_err, abs(c_w - 1.0))

    # Check 4: Wigner-surmise small-gap density & CDF repulsion ordering (Theorem 6)
    s_grid = np.linspace(0.01, 0.25, 25)
    p_p = np.exp(-s_grid)
    p_o = (np.pi / 2.0) * s_grid * np.exp(-0.25 * np.pi * s_grid ** 2)
    p_u = (32.0 / (np.pi ** 2)) * (s_grid ** 2) * np.exp(-4.0 * s_grid ** 2 / np.pi)
    s_cdf = np.linspace(0.05, 1.0, 20)
    wigner_ok = bool(
        np.all(p_u < p_o)
        and np.all(p_o < p_p)
        and np.all((1.0 - np.exp(-0.25 * np.pi * s_cdf ** 2)) < (1.0 - np.exp(-s_cdf)))
    )

    # Check 5: Rigid picket-fence spectral number variance = 0 & shift invariance (Theorem 7)
    counts_picket = np.full(64, 3.0, dtype=np.float64)
    counts_rand = np.array([1.0, 3.0, 2.0, 4.0, 3.0, 5.0, 2.0, 3.0], dtype=np.float64)
    sig2_err = max(
        float(np.var(counts_picket)),
        abs(float(np.var(counts_rand + 17.5)) - float(np.var(counts_rand))),
    )

    return {
        "am_gm_window_ok": 1.0 if amgm_ok else 0.0,
        "full_h3_symmetry_err": float(h3_sym_err),
        "full_h3_chiral_trs_break": float(h3_min_trs_break),
        "mixed_6ch_commutator_err": float(mix_err),
        "wigner_repulsion_order_ok": 1.0 if wigner_ok else 0.0,
        "number_variance_picket_err": float(sig2_err),
    }


def run_jm_metriplectic_ode(q: int, seed: int, dt: float = 0.04, n_steps: int = 80) -> Dict[str, Any]:
    """Coupled autonomous quantum-classical J+M Metriplectic ODE on 3-generator Adelic Hamiltonian."""
    rng = np.random.default_rng(seed)
    eta = 0.30
    r_eff = 10.0
    v = canonical_arithmetic_potential(q)
    h_0 = np.diag((0.25 * v).astype(np.complex128))
    ws = [shift_mat(q, 1) @ dil_mat(q, 2), shift_mat(q, 2) @ dil_mat(q, 3), shift_mat(q, 3) @ dil_mat(q, 5)]
    phis = (np.pi / 3.0, np.pi / 5.0, np.pi / 7.0)
    eye = np.eye(q, dtype=np.complex128)
    h_list = [
        0.5 * (eye + 0.5 * (np.exp(1j * ph) * w + np.exp(-1j * ph) * w.conj().T))
        for ph, w in zip(phis, ws)
    ]

    _, vecs = np.linalg.eigh(h_list[0] + h_list[1] + h_list[2])
    psi0 = vecs[:, -1] + 0.15 * (rng.normal(size=q) + 1j * rng.normal(size=q)) / np.sqrt(float(q))
    psi0 = psi0 / np.linalg.norm(psi0)
    k0 = np.array([0.40, 0.50, 0.60], dtype=np.float64)

    def alignments(psi: np.ndarray) -> np.ndarray:
        return np.array([float(np.real(np.vdot(psi, he @ psi))) for he in h_list], dtype=np.float64)

    def total_h(k: np.ndarray) -> np.ndarray:
        return h_0 + k[0] * h_list[0] + k[1] * h_list[1] + k[2] * h_list[2]

    def capital(psi: np.ndarray, k: np.ndarray) -> float:
        return float(np.real(np.vdot(psi, total_h(k) @ psi))) - clr_potential_u(r_eff, k)

    def dissipation(psi: np.ndarray, k: np.ndarray) -> float:
        c = alignments(psi)
        r0 = bessel_r0(k)
        grad = c - 2.0 * k / (r_eff * r0)
        return float(np.sum(eta * r0 * (grad ** 2)))

    def cayley_step(psi: np.ndarray, h_mat: np.ndarray, h_dt: float) -> np.ndarray:
        lhs = eye + 0.5j * h_dt * h_mat
        rhs = (eye - 0.5j * h_dt * h_mat) @ psi
        return np.linalg.solve(lhs, rhs)

    def step_once(psi: np.ndarray, k: np.ndarray, h_dt: float) -> Tuple[np.ndarray, np.ndarray, float]:
        c0 = alignments(psi)
        dk0 = clr_drift(eta, r_eff, c0, k)
        k_mid = np.maximum(1e-12, k + 0.5 * h_dt * dk0)
        h_mid = total_h(k_mid)
        psi_mid = cayley_step(psi, h_mid, 0.5 * h_dt)
        c_mid = alignments(psi_mid)
        dk_mid = clr_drift(eta, r_eff, c_mid, k_mid)
        k_mid2 = np.maximum(1e-12, k + 0.5 * h_dt * dk_mid)
        h_mid2 = total_h(k_mid2)
        psi_next = cayley_step(psi, h_mid2, h_dt)
        psi_mid2 = cayley_step(psi, h_mid2, 0.5 * h_dt)
        c_mid2 = alignments(psi_mid2)
        dk_mid2 = clr_drift(eta, r_eff, c_mid2, k_mid2)
        k_next = np.maximum(1e-12, k + h_dt * dk_mid2)
        dm_mid = dissipation(psi_mid2, k_mid2)
        return psi_next, k_next, dm_mid * h_dt

    def integrate(psi_init: np.ndarray, k_init: np.ndarray, steps: int) -> Dict[str, Any]:
        psi = psi_init.copy()
        k = k_init.copy()
        f_start = capital(psi, k)
        norm_drift = 0.0
        k_min = float(np.min(k))
        min_df_m = 1e9
        int_dm = 0.0
        snap_step = steps // 2
        snap_psi = None
        snap_k = None
        for step_i in range(steps):
            if step_i == snap_step:
                snap_psi = psi.copy()
                snap_k = k.copy()
            f_prev = capital(psi, k)
            psi, k, dm_step = step_once(psi, k, dt)
            f_now = capital(psi, k)
            norm_drift = max(norm_drift, abs(float(np.linalg.norm(psi)) - 1.0))
            k_min = min(k_min, float(np.min(k)))
            min_df_m = min(min_df_m, f_now - f_prev)
            int_dm += dm_step
        f_end = capital(psi, k)
        bal_err = abs((f_end - f_start) - int_dm) / max(abs(f_end - f_start), 1e-12)
        return {
            "psi_final": psi,
            "k_final": k,
            "norm_drift": float(norm_drift),
            "k_min": float(k_min),
            "min_df_m": float(min_df_m),
            "bal_err": float(bal_err),
            "snap_psi": snap_psi,
            "snap_k": snap_k,
            "snap_steps": steps - snap_step,
        }

    full = integrate(psi0, k0, n_steps)
    resumed = integrate(full["snap_psi"], full["snap_k"], full["snap_steps"])
    restore_diff = float(
        max(
            np.max(np.abs(resumed["psi_final"] - full["psi_final"])),
            np.max(np.abs(resumed["k_final"] - full["k_final"])),
        )
    )
    return {
        "work_auto": 0.0,
        "norm_drift": full["norm_drift"],
        "k_min": full["k_min"],
        "min_df_m": full["min_df_m"],
        "bal_err": full["bal_err"],
        "restore_diff": restore_diff,
        "k_final": full["k_final"],
        "psi_final": full["psi_final"],
    }


# ---------------------------------------------------------------------------
# 4. Gate 2: Structurally Blind Contiguous-Window AM-GM Single-Target Interference
# ---------------------------------------------------------------------------

def evaluate_gate2_blind_world(w: Gate2BlindSingleWorld) -> Tuple[Dict[str, Any], Dict[str, np.ndarray]]:
    """Evaluate all 6 arms on the 100% blind contiguous window Ico L (L + 2400)."""
    cands = np.arange(w.window_start, w.window_start + w.window_width, dtype=np.int64)
    log_c = np.log(cands.astype(np.float64))
    true_idx = int(w.n_true - w.window_start)
    center_n = int(w.window_start + w.window_width // 2)
    center_oracle_exact = 1.0 if center_n == w.n_true else 0.0

    # Place 1: Incoherent intensity superposition with common peak-clamped normalization I / max(1, max I)
    g_r_true = w.amp_true_r * np.exp(-(((log_c - w.log_true_obs) / BLIND_SIGMA_R) ** 2))
    g_r_jam = 1.00 * np.exp(-(((log_c - w.log_jam_r_obs) / BLIND_SIGMA_R) ** 2))
    i_r = g_r_true + g_r_jam
    a_r = i_r / max(1.0, float(np.max(i_r)))

    # Place 2: Incoherent modular comb intensity superposition with common peak-clamped normalization
    g_m_true = w.amp_true_m * fabry_perot_modular_response(cands, w.true_clock_phasors)
    g_m_jam = 1.00 * fabry_perot_modular_response(cands, w.jam_clock_phasors)
    i_mod = g_m_true + g_m_jam
    a_mod = i_mod / max(1.0, float(np.max(i_mod)))

    c_schur = a_r * a_mod
    c_add = 0.5 * (a_r + a_mod)
    r_eff = 22.0  # 4/r = 0.1818 sits cleanly inside the AM-GM window (m <= 0.148 < 4/r < t^2 ~ 0.226 < t < 0.50)

    def eval_arm(drive: np.ndarray, mode: str) -> Dict[str, Any]:
        k_vec = evolve_living_clr(drive, r_eff=r_eff, mode=mode)
        pred_idx = int(np.argmax(k_vec))
        exact = 1.0 if pred_idx == true_idx else 0.0
        bond_purity = float(k_vec[true_idx] / max(float(np.sum(k_vec)), 1e-12))
        comp = 0.50 * exact + 0.50 * bond_purity
        return {
            "pred_n": int(cands[pred_idx]),
            "exact": float(exact),
            "bond_purity": float(bond_purity),
            "composite_score": float(comp),
            "k_vec": k_vec,
        }

    living = eval_arm(c_schur, "living_clr")
    additive = eval_arm(c_add, "living_clr")
    arch_only = eval_arm(a_r, "living_clr")
    mod_only = eval_arm(a_mod, "living_clr")
    frozen = eval_arm(c_schur, "frozen_k")
    leaky = eval_arm(c_schur, "simple_leaky")

    def strip(d: Dict[str, Any]) -> Dict[str, Any]:
        return {k: v for k, v in d.items() if k != "k_vec"}

    row = {
        "seed": int(w.seed),
        "window_start": int(w.window_start),
        "window_width": int(w.window_width),
        "eval_count": int(len(cands)),
        "n_true": int(w.n_true),
        "center_oracle_exact": float(center_oracle_exact),
        "living_blind_schur_clr": strip(living),
        "additive_sum_clr": strip(additive),
        "archimedean_only_clr": strip(arch_only),
        "modular_only_clr": strip(mod_only),
        "frozen_k_schur": strip(frozen),
        "simple_leaky_schur": strip(leaky),
    }
    # Compact summary slices for raw_arrays.npz (top-16 sorted living & additive bond strengths)
    arrays = {
        f"g2_{w.seed}_top16_living": np.sort(living["k_vec"])[-16:],
        f"g2_{w.seed}_top16_additive": np.sort(additive["k_vec"])[-16:],
    }
    return row, arrays


# ---------------------------------------------------------------------------
# 5. Gate 3: Structurally Blind Multi-Target Superposition & Cross-Ghost Annihilation
# ---------------------------------------------------------------------------

def _detect_discrete_peaks(k_vec: np.ndarray, window_start: int, nms_radius: int = 5) -> List[int]:
    """Scale-free discrete local-maximum detector (with plateau midpoint handling) applied uniformly to all arms."""
    k = np.asarray(k_vec, dtype=np.float64)
    n = len(k)
    if n == 0:
        return []
    k_max = float(np.max(k))
    k_med = float(np.median(k))
    if k_max <= 1.05 * k_med + 1e-12:
        return []
    thresh = 0.25 * k_max

    # Step 1: Identify true discrete local maxima (collapse flat plateaus [i..j] to a single midpoint (i+j)//2)
    local_max_idx: List[int] = []
    i = 0
    while i < n:
        j = i
        while j + 1 < n and k[j + 1] == k[i]:
            j += 1
        left_ok = (i == 0) or (k[i - 1] < k[i])
        right_ok = (j == n - 1) or (k[j + 1] < k[i])
        # For endpoints, require strict drop toward the interior (and not a flat full array)
        if left_ok and right_ok and k[i] >= thresh:
            local_max_idx.append((i + j) // 2)
        i = j + 1

    if not local_max_idx:
        return []
    cand_arr = np.array(local_max_idx, dtype=np.int64)
    order = cand_arr[np.argsort(k[cand_arr])[::-1]]
    selected: List[int] = []
    for idx in order:
        ii = int(idx)
        if all(abs(ii - s) > nms_radius for s in selected):
            selected.append(ii)
    return sorted(window_start + s for s in selected)


def evaluate_gate3_blind_multi_world(w: Gate3BlindMultiWorld) -> Tuple[Dict[str, Any], Dict[str, np.ndarray]]:
    """Evaluate 2-target blind incoherent intensity superposition & cross-ghost suppression across all 6 arms."""
    cands = np.arange(w.window_start, w.window_start + w.window_width, dtype=np.int64)
    log_c = np.log(cands.astype(np.float64))
    t1, t2 = w.n_targets
    idx1 = int(t1 - w.window_start)
    idx2 = int(t2 - w.window_start)
    true_set = {t1, t2}

    # Place 1: Incoherent intensity superposition of two true envelopes + louder real-only interferer
    g_r1 = w.amp_true_r[0] * np.exp(-(((log_c - w.log_targets_obs[0]) / BLIND_SIGMA_R) ** 2))
    g_r2 = w.amp_true_r[1] * np.exp(-(((log_c - w.log_targets_obs[1]) / BLIND_SIGMA_R) ** 2))
    g_rj = 1.00 * np.exp(-(((log_c - w.log_jam_r_obs) / BLIND_SIGMA_R) ** 2))
    i_r = g_r1 + g_r2 + g_rj
    a_r = i_r / max(1.0, float(np.max(i_r)))

    # Place 2: Incoherent intensity superposition of both true modular combs
    g_m1 = w.amp_true_m[0] * fabry_perot_modular_response(cands, w.target_clock_phasors[0])
    g_m2 = w.amp_true_m[1] * fabry_perot_modular_response(cands, w.target_clock_phasors[1])
    i_mod = g_m1 + g_m2
    a_mod = i_mod / max(1.0, float(np.max(i_mod)))

    c_schur = a_r * a_mod
    c_add = 0.5 * (a_r + a_mod)
    r_eff = 22.0

    def eval_arm(drive: np.ndarray, mode: str) -> Dict[str, Any]:
        k_vec = evolve_living_clr(drive, r_eff=r_eff, mode=mode)
        preds = _detect_discrete_peaks(k_vec, w.window_start)
        pred_set = set(preds)
        tp = len(pred_set & true_set)
        prec = tp / max(len(pred_set), 1)
        rec = tp / 2.0
        f1 = (2.0 * prec * rec / (prec + rec)) if (prec + rec) > 0.0 else 0.0
        exact_both = 1.0 if pred_set == true_set else 0.0
        bond_purity = float((k_vec[idx1] + k_vec[idx2]) / max(float(np.sum(k_vec)), 1e-12))
        comp = 0.50 * f1 + 0.50 * bond_purity
        return {
            "n_peaks": int(len(preds)),
            "target_f1": float(f1),
            "exact_both": float(exact_both),
            "bond_purity": float(bond_purity),
            "composite_score": float(comp),
            "k_vec": k_vec,
        }

    living = eval_arm(c_schur, "living_clr")
    additive = eval_arm(c_add, "living_clr")
    arch_only = eval_arm(a_r, "living_clr")
    mod_only = eval_arm(a_mod, "living_clr")
    frozen = eval_arm(c_schur, "frozen_k")
    leaky = eval_arm(c_schur, "simple_leaky")

    def strip(d: Dict[str, Any]) -> Dict[str, Any]:
        return {k: v for k, v in d.items() if k != "k_vec"}

    row = {
        "seed": int(w.seed),
        "window_start": int(w.window_start),
        "window_width": int(w.window_width),
        "eval_count": int(len(cands)),
        "n_targets": [int(t1), int(t2)],
        "living_blind_schur_clr": strip(living),
        "additive_sum_clr": strip(additive),
        "archimedean_only_clr": strip(arch_only),
        "modular_only_clr": strip(mod_only),
        "frozen_k_schur": strip(frozen),
        "simple_leaky_schur": strip(leaky),
    }
    arrays = {
        f"g3_{w.seed}_top16_living": np.sort(living["k_vec"])[-16:],
        f"g3_{w.seed}_top16_additive": np.sort(additive["k_vec"])[-16:],
    }
    return row, arrays


# ---------------------------------------------------------------------------
# 6. Gate 4: Multi-Diagnostic Deterministic Spectral Bank & Mixed 6-Channel Purification
# ---------------------------------------------------------------------------

def evaluate_gate4_spectral_clock(clock: Gate4SpectralClock) -> Tuple[Dict[str, Any], Dict[str, np.ndarray]]:
    """Run mixed 6-channel autonomous Weyl purification & 4-diagnostic RMT evaluation on prime q."""
    q = clock.prime_q
    v = canonical_arithmetic_potential(q)
    h_0 = np.diag(v.astype(np.complex128))
    s1 = shift_mat(q, 1)
    s_gens = [shift_mat(q, 1), shift_mat(q, 2), shift_mat(q, 3)]
    w_gens = [s_gens[0] @ dil_mat(q, 2), s_gens[1] @ dil_mat(q, 3), s_gens[2] @ dil_mat(q, 5)]
    phis = (np.pi / 3.0, np.pi / 5.0, np.pi / 7.0)

    # Mixed 6-channel generator bank: [W_2, W_3, W_5, S^1, S^2, S^3]
    # Measure exact commutator drive c_e = ||[U_e, S_q]||_F^2 / (2 q) directly from each generator
    c_weyl = [
        float(np.sum(np.abs(dil_mat(q, a) @ s1 - s1 @ dil_mat(q, a)) ** 2)) / (2.0 * q)
        for a in (2, 3, 5)
    ]
    c_shift = [
        float(np.sum(np.abs(sg @ s1 - s1 @ sg) ** 2)) / (2.0 * q)
        for sg in s_gens
    ]
    c_mix = np.array(c_weyl + c_shift, dtype=np.float64)

    k_init = 0.25
    k_melted_6 = evolve_living_clr(c_mix, r_eff=3.2, eta=1.5, k_init=k_init, dt=0.10, n_steps=500, mode="living_clr")
    k_living_6 = evolve_living_clr(c_mix, r_eff=6.5, eta=1.5, k_init=k_init, dt=0.10, n_steps=500, mode="living_clr")

    k_melted_max = float(np.max(k_melted_6))
    k_weyl_min = float(np.min(k_living_6[:3]))
    k_shift_max = float(np.max(k_living_6[3:]))
    weyl_channel_purity = float(np.sum(k_living_6[:3]) / max(float(np.sum(k_living_6)), 1e-12))

    def build_6ch_hamiltonian(k_vec: np.ndarray, flux_scale: float) -> np.ndarray:
        h_int = np.zeros((q, q), dtype=np.complex128)
        for j in range(3):
            ph = flux_scale * phis[j]
            h_int += (k_vec[j] / 6.0) * (np.exp(1j * ph) * w_gens[j] + np.exp(-1j * ph) * w_gens[j].conj().T)
            h_int += (k_vec[3 + j] / 6.0) * (np.exp(1j * ph) * s_gens[j] + np.exp(-1j * ph) * s_gens[j].conj().T)
        return h_0 + h_int

    h_melted_poisson = build_6ch_hamiltonian(k_melted_6, 0.0)
    h_subcrit_chiral = build_6ch_hamiltonian(k_melted_6, 1.0)
    h_living_goe = build_6ch_hamiltonian(k_living_6, 0.0)
    h_living_gue = build_6ch_hamiltonian(k_living_6, 1.0)
    h_crossover_015 = build_6ch_hamiltonian(k_living_6, 0.15)
    h_crossover_040 = build_6ch_hamiltonian(k_living_6, 0.40)

    # Primary frozen initial-state control: IDENTICAL 6-channel topology, all 6 bonds frozen at k_init = 0.25
    k_froz_6ch = np.full(6, k_init, dtype=np.float64)
    h_frozen_k0 = build_6ch_hamiltonian(k_froz_6ch, 1.0)

    # Companion Weyl-only frozen initial-strength diagnostic (3 Weyl at 0.25, 3 shifts at 0.0)
    k_froz_weyl = np.array([k_init, k_init, k_init, 0.0, 0.0, 0.0], dtype=np.float64)
    h_frozen_k0_weyl = build_6ch_hamiltonian(k_froz_weyl, 1.0)

    # Oracle matched-endpoint frozen diagnostic (identical to living endpoint -> bounds living causal claim!)
    h_frozen_matched_ep = build_6ch_hamiltonian(k_living_6.copy(), 1.0)

    # Blind frozen mixed 6-channel control (equal weight across all 6 channels, Frobenius-matched to living H_int!)
    h_int_liv = h_living_gue - h_0
    h_int_blind_raw = build_6ch_hamiltonian(np.ones(6, dtype=np.float64), 1.0) - h_0
    h_blind_mixed = h_0 + h_int_blind_raw * (float(np.linalg.norm(h_int_liv, "fro")) / float(np.linalg.norm(h_int_blind_raw, "fro")))

    # Externally amplitude-matched pure commuting circulant (H_0 = 0 -> exact parity degeneracy <r> = 0)
    k_weyl_mean = float(np.mean(k_living_6[:3]))
    h_comm_circ = k_weyl_mean * sum(sg + sg.conj().T for sg in s_gens) / 6.0

    # Frobenius-matched 1D chiral ring control (identical H_0, identical Frobenius norm, chiral phase)
    h_ring_raw = 0.5 * (np.exp(1j * np.pi / 3.0) * s1 + np.exp(-1j * np.pi / 3.0) * s1.conj().T)
    h_1d_ring = h_0 + h_ring_raw * (float(np.linalg.norm(h_int_liv, "fro")) / float(np.linalg.norm(h_ring_raw, "fro")))

    # Exact symmetry verification
    herm_err = max(
        float(np.linalg.norm(h_living_goe.conj().T - h_living_goe)),
        float(np.linalg.norm(h_living_gue.conj().T - h_living_gue)),
    )
    trs_sym_err_goe = float(np.linalg.norm(h_living_goe.T - h_living_goe))
    trs_break_gue = float(np.linalg.norm(h_living_gue.T - h_living_gue))

    e_melt = np.linalg.eigvalsh(h_melted_poisson)
    e_subch = np.linalg.eigvalsh(h_subcrit_chiral)
    e_comm = np.linalg.eigvalsh(h_comm_circ)
    e_ring = np.linalg.eigvalsh(h_1d_ring)
    e_froz0 = np.linalg.eigvalsh(h_frozen_k0)
    e_froz0_weyl = np.linalg.eigvalsh(h_frozen_k0_weyl)
    e_frozep = np.linalg.eigvalsh(h_frozen_matched_ep)
    e_bmix = np.linalg.eigvalsh(h_blind_mixed)
    e_goe = np.linalg.eigvalsh(h_living_goe)
    e_gue = np.linalg.eigvalsh(h_living_gue)
    e_x015 = np.linalg.eigvalsh(h_crossover_015)
    e_x040 = np.linalg.eigvalsh(h_crossover_040)

    d_melt = compute_multi_rmt_diagnostics(e_melt)
    d_ring = compute_multi_rmt_diagnostics(e_ring)
    d_goe = compute_multi_rmt_diagnostics(e_goe)
    d_gue = compute_multi_rmt_diagnostics(e_gue)
    r_frozep = consecutive_gap_ratio(e_frozep)

    row = {
        "prime_q": int(q),
        "k_melted_max": k_melted_max,
        "k_weyl_min": k_weyl_min,
        "k_shift_max": k_shift_max,
        "weyl_channel_purity": weyl_channel_purity,
        "herm_err": herm_err,
        "trs_sym_err_goe": trs_sym_err_goe,
        "trs_break_gue": trs_break_gue,
        "endpoint_equiv_diff": float(abs(d_gue["r_mean"] - r_frozep)),
        "r_commuting_circ_amp_matched": consecutive_gap_ratio(e_comm),
        "r_subcrit_chiral": consecutive_gap_ratio(e_subch),
        "r_frozen_k0_chiral": consecutive_gap_ratio(e_froz0),
        "r_frozen_k0_weyl_only": consecutive_gap_ratio(e_froz0_weyl),
        "r_blind_mixed_6ch": consecutive_gap_ratio(e_bmix),
        "r_flux_015": consecutive_gap_ratio(e_x015),
        "r_flux_040": consecutive_gap_ratio(e_x040),
        "melted": d_melt,
        "ring_1d": d_ring,
        "living_goe": d_goe,
        "living_gue": d_gue,
    }
    arrays = {
        f"g4_{q}_eigs_melted": e_melt,
        f"g4_{q}_eigs_ring1d": e_ring,
        f"g4_{q}_eigs_goe": e_goe,
        f"g4_{q}_eigs_gue": e_gue,
    }
    return row, arrays
