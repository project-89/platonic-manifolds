"""Deterministic synthetic physical world generators for Experiment R-J12.

Strict split enforcement:
  - DEV / --smoke seeds: < 1900000
  - Confirmatory sealed seeds: >= 1900000
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Tuple

import numpy as np

from physics import VERNIER_MODULI, debye_waller_horizon

DEV_GATE1_SEEDS: Tuple[int, ...] = (1400000, 1400051, 1400052, 1400053)
DEV_GATE2_SEEDS: Tuple[int, ...] = tuple(range(1400101, 1400107))
DEV_GATE3_SEEDS: Tuple[int, ...] = tuple(range(1400201, 1400207))
DEV_GATE4_SEEDS: Tuple[int, ...] = tuple(range(1400301, 1400307))

CONFIRM_GATE1_SEEDS: Tuple[int, ...] = (1900000, 1900051, 1900052, 1900053)
CONFIRM_GATE2_SEEDS: Tuple[int, ...] = tuple(range(1900101, 1900125))  # n = 24
CONFIRM_GATE3_SEEDS: Tuple[int, ...] = tuple(range(1900201, 1900225))  # n = 24
CONFIRM_GATE4_SEEDS: Tuple[int, ...] = tuple(range(1900301, 1900317))  # n = 16


@dataclass(frozen=True)
class VernierByzantineWorld:
    seed: int
    moduli: Tuple[int, ...]
    n_true: int
    phi0: float
    jammed_comb: int
    n_evil: int
    k_ticks: Dict[int, np.ndarray]
    y_obs: Dict[int, np.ndarray]
    is_glitch: Dict[int, np.ndarray]
    t_direct: np.ndarray
    y_direct: np.ndarray


def generate_vernier_byzantine_world(
    seed: int,
    moduli: Tuple[int, ...] = VERNIER_MODULI,
    n_min: int = 100_000,
    n_max: int = 999_999,
    n_cycles: int = 6,
    drop_frac: float = 0.25,
    glitch_frac: float = 0.25,
    noise_std: float = 0.08,
) -> VernierByzantineWorld:
    """Million-scale Vernier multi-comb world with drops, adversarial glitches, and 1 jammed comb."""
    rng = np.random.default_rng(seed)
    n_true = int(rng.integers(n_min, n_max + 1))
    phi0 = float(rng.uniform(0.0, 2.0 * np.pi))
    L = len(moduli)
    jammed_comb = int(rng.integers(0, L))

    # Construct an adversarial colluding decoy frequency differing on the jammed comb
    shift_m = int(moduli[jammed_comb])
    offset = int(rng.integers(1, shift_m))
    n_evil = (n_true + offset) % 1_000_000
    if n_evil == n_true or (n_evil % shift_m) == (n_true % shift_m):
        n_evil = n_true + 1

    k_ticks: Dict[int, np.ndarray] = {}
    y_obs: Dict[int, np.ndarray] = {}
    is_glitch: Dict[int, np.ndarray] = {}

    for l_i, m in enumerate(moduli):
        n_raw = n_cycles * m
        all_k = np.arange(n_raw, dtype=np.int64)
        # Drop exact fraction of frames randomly (breaking uniform FFT periodicity)
        n_keep = max(int(round((1.0 - drop_frac) * n_raw)), m)
        keep_idx = np.sort(rng.choice(n_raw, size=n_keep, replace=False))
        ks = all_k[keep_idx]

        # True signal or adversarial jammed comb signal
        n_eff = n_evil if l_i == jammed_comb else n_true
        phi_eff = float(rng.uniform(0.0, 2.0 * np.pi)) if l_i == jammed_comb else phi0
        # Exact physical strobing: y(t_k) = exp(i (phi + 2 pi N k / m))
        # Compute mod m first in exact Python integer arithmetic so float64 phase never loses precision
        r_eff = int(n_eff % m)
        y_clean = np.exp(1j * (phi_eff + 2.0 * np.pi * ((r_eff * ks) % m) / float(m)))
        noise = (rng.normal(0.0, noise_std, size=n_keep) + 1j * rng.normal(0.0, noise_std, size=n_keep)) / np.sqrt(2.0)
        y = y_clean + noise

        # Plant large-amplitude / wrong-phase adversarial glitch bursts on glitch_frac of surviving frames
        n_gl = max(int(round(glitch_frac * n_keep)), 1)
        gl_mask = np.zeros(n_keep, dtype=bool)
        gl_idx = rng.choice(n_keep, size=n_gl, replace=False)
        gl_mask[gl_idx] = True
        # Coherent decoy-burst interference locked to a distinct decoy tooth q_decoy != r_eff
        q_decoy = (r_eff + int(rng.integers(1, m))) % m
        phi_decoy = float(rng.uniform(0.0, 2.0 * np.pi))
        gl_amp = rng.uniform(3.6, 5.2, size=n_gl)
        y[gl_idx] = gl_amp * np.exp(1j * (phi_decoy + 2.0 * np.pi * ((q_decoy * ks[gl_idx]) % m) / float(m)))

        k_ticks[l_i] = ks
        y_obs[l_i] = y
        is_glitch[l_i] = gl_mask

    # Also emit a matched-budget direct stream (143 irregular timestamps) for classical FFT control
    t_direct = np.sort(rng.uniform(0.0, 1.0, size=sum(moduli)))
    y_direct = np.exp(1j * (phi0 + 2.0 * np.pi * (n_true * t_direct))) + (
        rng.normal(0.0, noise_std, size=len(t_direct)) + 1j * rng.normal(0.0, noise_std, size=len(t_direct))
    ) / np.sqrt(2.0)

    return VernierByzantineWorld(
        seed=seed,
        moduli=moduli,
        n_true=n_true,
        phi0=phi0,
        jammed_comb=jammed_comb,
        n_evil=n_evil,
        k_ticks=k_ticks,
        y_obs=y_obs,
        is_glitch=is_glitch,
        t_direct=t_direct,
        y_direct=y_direct,
    )


@dataclass(frozen=True)
class MultiRhythmStretchWorld:
    seed: int
    # Sub-panel 3A: overlapping fundamentals + harmonic overtones
    f_true: Tuple[float, float, float]
    f_overtones: Tuple[float, float, float]
    t_multi: np.ndarray
    y_multi: np.ndarray
    is_glitch_multi: np.ndarray
    f_grid: np.ndarray
    # Sub-panel 3B: 1.37x abrupt medium stretch on million-scale Vernier multi-comb
    stretch_true: float
    n_true_ep2: int
    jammed_comb_ep2: int
    t_pilot: np.ndarray
    y_pilot: np.ndarray
    t_strobe_ep2: Dict[int, np.ndarray]
    y_strobe_ep2: Dict[int, np.ndarray]


def generate_multirhythm_stretch_world(seed: int) -> MultiRhythmStretchWorld:
    """Gate 3 world: 3 overlapping fundamentals + 3 overtones, plus 1.37x medium-stretch Vernier epoch."""
    rng = np.random.default_rng(seed)
    # Draw 3 well-separated non-harmonic fundamentals in [0.19, 0.92]
    for _ in range(800):
        fs = np.sort(rng.uniform(0.19, 0.92, size=3))
        if (fs[1] - fs[0] >= 0.14) and (fs[2] - fs[1] >= 0.14):
            # Ensure no fundamental is an integer multiple of a lower fundamental and no overtone collides (< 3.5/T)
            r10 = fs[1] / fs[0]
            r20 = fs[2] / fs[0]
            r21 = fs[2] / fs[1]
            ov_cand = (2.0 * fs[0], 3.0 * fs[0], 2.0 * fs[1])
            min_sep = min(abs(fo - ff) for fo in ov_cand for ff in fs)
            if all(abs(r - round(r)) > 0.14 for r in (r10, r20, r21)) and min_sep >= 0.055:
                f_true = (float(fs[0]), float(fs[1]), float(fs[2]))
                break
    else:
        f_true = (0.23, 0.51, 0.87)

    f_overtones = (2.0 * f_true[0], 3.0 * f_true[0], 2.0 * f_true[1])
    # Irregularly sampled stream over T = 65.0 with 20% drops & 20% large glitches
    t_all = np.linspace(0.0, 65.0, 320, endpoint=False)
    keep = np.sort(rng.choice(len(t_all), size=256, replace=False))
    t_multi = t_all[keep]
    y_clean = np.zeros(len(t_multi), dtype=np.complex128)
    for f_s in f_true:
        amp = float(rng.uniform(0.90, 1.15))
        ph = float(rng.uniform(0.0, 2.0 * np.pi))
        y_clean += amp * np.exp(1j * (2.0 * np.pi * f_s * t_multi + ph))
    for f_o in f_overtones:
        amp = float(rng.uniform(0.55, 0.72))
        ph = float(rng.uniform(0.0, 2.0 * np.pi))
        y_clean += amp * np.exp(1j * (2.0 * np.pi * f_o * t_multi + ph))
    noise = (rng.normal(0.0, 0.05, size=len(t_multi)) + 1j * rng.normal(0.0, 0.05, size=len(t_multi))) / np.sqrt(2.0)
    y_multi = y_clean + noise

    n_gl = int(round(0.20 * len(t_multi)))
    gl_mask = np.zeros(len(t_multi), dtype=bool)
    gl_idx = rng.choice(len(t_multi), size=n_gl, replace=False)
    gl_mask[gl_idx] = True
    y_multi[gl_idx] = rng.uniform(5.0, 9.0, size=n_gl) * np.exp(1j * rng.uniform(0.0, 2.0 * np.pi, size=n_gl))
    f_grid = np.linspace(0.15, 2.95, 180)

    # Sub-panel 3B: Abrupt 1.37x medium stretch on million-scale 7-comb Vernier
    stretch_true = 1.37
    n_true_ep2 = int(rng.integers(100_000, 999_999))
    phi2 = float(rng.uniform(0.0, 2.0 * np.pi))
    jammed_ep2 = int(rng.integers(0, len(VERNIER_MODULI)))
    n_evil_ep2 = n_true_ep2 + int(rng.integers(1, VERNIER_MODULI[jammed_ep2]))

    # Stretched pilot wave for continuous zero-DC Airy clock locking (with 20% glitches)
    t_pilot = np.sort(rng.uniform(0.0, 48.0, size=180))
    phi_p = float(rng.uniform(0.0, 2.0 * np.pi))
    y_pilot = np.exp(1j * (phi_p + 2.0 * np.pi * (1.0 / stretch_true) * t_pilot)) + (
        rng.normal(0.0, 0.05, size=len(t_pilot)) + 1j * rng.normal(0.0, 0.05, size=len(t_pilot))
    ) / np.sqrt(2.0)
    gl_p = rng.choice(len(t_pilot), size=36, replace=False)
    y_pilot[gl_p] = rng.uniform(3.5, 6.0, size=36) * np.exp(1j * rng.uniform(0.0, 2.0 * np.pi, size=36))

    # Stretched Vernier strobe pulses: actual physical timestamps t_k = k * stretch_true / m
    # Under untracked clock (assuming s=1), phase per tick is shifted by stretch_true;
    # once tracked to s_hat, resampled strobe index k_eff = t * m / s_hat aligns to exact integer residue!
    t_strobe_ep2: Dict[int, np.ndarray] = {}
    y_strobe_ep2: Dict[int, np.ndarray] = {}
    for l_i, m in enumerate(VERNIER_MODULI):
        n_raw = 6 * m
        n_keep = max(int(round(0.80 * n_raw)), m)
        ks = np.sort(rng.choice(n_raw, size=n_keep, replace=False))
        # Physical timestamps stretched by stretch_true so strobe rate is f_base / stretch_true
        t_k = ks.astype(np.float64) * stretch_true / float(m)
        n_eff = n_evil_ep2 if l_i == jammed_ep2 else n_true_ep2
        r_eff = int(n_eff % m)
        # In the stretched medium, signal phase at time t is 2 pi * (n_eff / stretch_true) * t
        # At t = k * stretch_true / m, (n_eff / stretch_true) * t = n_eff * k / m (exact integer folding!)
        # We store physical t_k so any untracked solver using k_untracked = t_k * m sees stretch_true * k!
        y_clean_s = np.exp(1j * (phi2 + 2.0 * np.pi * ((r_eff * ks) % m) / float(m)))
        y_s = y_clean_s + (rng.normal(0.0, 0.06, size=n_keep) + 1j * rng.normal(0.0, 0.06, size=n_keep)) / np.sqrt(2.0)
        gl_s = rng.choice(n_keep, size=max(int(round(0.20 * n_keep)), 1), replace=False)
        y_s[gl_s] = rng.uniform(3.0, 5.5, size=len(gl_s)) * np.exp(1j * rng.uniform(0.0, 2.0 * np.pi, size=len(gl_s)))
        t_strobe_ep2[l_i] = t_k
        y_strobe_ep2[l_i] = y_s

    return MultiRhythmStretchWorld(
        seed=seed,
        f_true=f_true,
        f_overtones=f_overtones,
        t_multi=t_multi,
        y_multi=y_multi,
        is_glitch_multi=gl_mask,
        f_grid=f_grid,
        stretch_true=stretch_true,
        n_true_ep2=n_true_ep2,
        jammed_comb_ep2=jammed_ep2,
        t_pilot=t_pilot,
        y_pilot=y_pilot,
        t_strobe_ep2=t_strobe_ep2,
        y_strobe_ep2=y_strobe_ep2,
    )


@dataclass(frozen=True)
class ResolutionWallWorld:
    seed: int
    # Sub-panel 4A: Debye-Waller Gaussian timing jitter wall + blind closed-loop pilot channel
    r_dw: float
    sigma_t: float
    n_max_theory: float
    kappa: float
    f_pilot_ref: float
    phi0: float
    n_sub: int
    n_super: int
    moduli: Tuple[int, ...]
    k_ticks: Dict[int, np.ndarray]
    y_sub: Dict[int, np.ndarray]
    dt_super_common_tot: Dict[int, np.ndarray]
    y_pilot_common: Dict[int, np.ndarray]
    dt_super_white_tot: Dict[int, np.ndarray]
    y_pilot_white: Dict[int, np.ndarray]
    # Sub-panel 4B: Rayleigh time-bandwidth limit & hierarchical comb zoom
    f1: float
    f2: float
    t_short: np.ndarray
    y_short: np.ndarray
    t_long: np.ndarray
    y_long: np.ndarray

    def sample_super_comb(self, l_i: int, dt_tot: np.ndarray, dt_actuation: np.ndarray) -> np.ndarray:
        """Physical optical/strobe sampler at actuated timing t_eff = t_nom + dt_tot - dt_actuation."""
        m = self.moduli[l_i]
        ks = self.k_ticks[l_i]
        r_sup = int(self.n_super % m)
        base_ph = self.phi0 + 2.0 * np.pi * ((r_sup * ks) % m) / float(m)
        dt_eff = dt_tot - dt_actuation
        return np.exp(1j * (base_ph + 2.0 * np.pi * self.n_super * dt_eff))


def generate_resolution_wall_world(seed: int) -> ResolutionWallWorld:
    """Gate 4 world: exact Debye-Waller timing-jitter wall (with blind pilot channel) + Rayleigh blur & zoom."""
    rng = np.random.default_rng(seed)
    r_dw = 6.92
    sigma_t = 3.33e-6
    kappa = 4.0
    # Sub-horizon pilot reference frequency (2*pi*f_pilot_ref*sigma_t = 0.251 rad -> linear, unwrap-free)
    f_pilot_ref = 0.04 / sigma_t
    n_max_theory = debye_waller_horizon(sigma_t, 1.0, r_dw)  # ~50,023.7
    n_sub = int(rng.integers(int(0.35 * n_max_theory), int(0.55 * n_max_theory)))
    n_super = int(rng.integers(int(1.60 * n_max_theory), int(2.00 * n_max_theory)))
    phi0 = float(rng.uniform(0.0, 2.0 * np.pi))

    # 5 coprime combs [17, 19, 23, 29, 31] -> 119 oscillators spanning 6,678,671 states
    moduli = (17, 19, 23, 29, 31)
    k_ticks: Dict[int, np.ndarray] = {}
    y_sub: Dict[int, np.ndarray] = {}
    dt_super_common_tot: Dict[int, np.ndarray] = {}
    y_pilot_common: Dict[int, np.ndarray] = {}
    dt_super_white_tot: Dict[int, np.ndarray] = {}
    y_pilot_white: Dict[int, np.ndarray] = {}

    sigma_common = sigma_t * np.sqrt(1.0 - 1.0 / (kappa * kappa))
    sigma_resid = sigma_t / kappa
    pilot_noise_std = 0.006  # induces ~2.4e-2 * sigma_t pilot estimation noise (strictly < sigma_resid/10)

    for l_i, m in enumerate(moduli):
        n_obs = 12 * m
        ks = np.arange(n_obs, dtype=np.int64)
        k_ticks[l_i] = ks

        # Sub-horizon with full raw jitter sigma_t
        dt_sub = rng.normal(0.0, sigma_t, size=n_obs)
        r_sub = int(n_sub % m)
        y_sub[l_i] = np.exp(1j * (phi0 + 2.0 * np.pi * ((r_sub * ks) % m) / float(m) + 2.0 * np.pi * n_sub * dt_sub))

        # Common-mode super-horizon channel: shared master-clock jitter dt_comm + residual sensor jitter dt_res
        # Exact total open-loop variance == sigma_t^2; pilot observes dt_comm blindly at f_pilot_ref
        dt_comm = rng.normal(0.0, sigma_common, size=n_obs)
        dt_res = rng.normal(0.0, sigma_resid, size=n_obs)
        dt_super_common_tot[l_i] = dt_comm + dt_res
        p_noise_c = (rng.normal(0.0, pilot_noise_std, size=n_obs) + 1j * rng.normal(0.0, pilot_noise_std, size=n_obs)) / np.sqrt(2.0)
        y_pilot_common[l_i] = np.exp(1j * (2.0 * np.pi * f_pilot_ref * dt_comm)) + p_noise_c

        # Uncorrelated white-jitter control: identical marginal signal variance sigma_t^2 AND identical pilot marginal stats,
        # but zero cross-correlation between signal clock jitter dt_white and pilot jitter dt_pilot_indep
        dt_super_white_tot[l_i] = rng.normal(0.0, sigma_t, size=n_obs)
        dt_pilot_indep = rng.normal(0.0, sigma_common, size=n_obs)
        p_noise_w = (rng.normal(0.0, pilot_noise_std, size=n_obs) + 1j * rng.normal(0.0, pilot_noise_std, size=n_obs)) / np.sqrt(2.0)
        y_pilot_white[l_i] = np.exp(1j * (2.0 * np.pi * f_pilot_ref * dt_pilot_indep)) + p_noise_w

    # Sub-panel 4B: Two closely spaced rhythms separated by df = 0.015
    df = 0.015
    f1 = float(rng.uniform(0.35, 1.75))
    f2 = f1 + df
    ph1 = float(rng.uniform(0.0, 2.0 * np.pi))
    ph2 = float(rng.uniform(0.0, 2.0 * np.pi))
    # Short window T_short = 9.5 < 1 / (6 * df) = 11.11 (strictly sub-Rayleigh!)
    t_short = np.linspace(0.0, 9.5, 120, endpoint=False)
    y_short = (
        np.exp(1j * (2.0 * np.pi * f1 * t_short + ph1))
        + 0.92 * np.exp(1j * (2.0 * np.pi * f2 * t_short + ph2))
        + (rng.normal(0.0, 0.04, size=120) + 1j * rng.normal(0.0, 0.04, size=120)) / np.sqrt(2.0)
    )
    # Long window T_long = 160.0 = 2.4 / df (cleanly super-Rayleigh)
    t_long = np.linspace(0.0, 160.0, 360, endpoint=False)
    y_long = (
        np.exp(1j * (2.0 * np.pi * f1 * t_long + ph1))
        + 0.92 * np.exp(1j * (2.0 * np.pi * f2 * t_long + ph2))
        + (rng.normal(0.0, 0.04, size=360) + 1j * rng.normal(0.0, 0.04, size=360)) / np.sqrt(2.0)
    )

    return ResolutionWallWorld(
        seed=seed,
        r_dw=r_dw,
        sigma_t=sigma_t,
        n_max_theory=n_max_theory,
        kappa=kappa,
        f_pilot_ref=f_pilot_ref,
        phi0=phi0,
        n_sub=n_sub,
        n_super=n_super,
        moduli=moduli,
        k_ticks=k_ticks,
        y_sub=y_sub,
        dt_super_common_tot=dt_super_common_tot,
        y_pilot_common=y_pilot_common,
        dt_super_white_tot=dt_super_white_tot,
        y_pilot_white=y_pilot_white,
        f1=f1,
        f2=f2,
        t_short=t_short,
        y_short=y_short,
        t_long=t_long,
        y_long=y_long,
    )
