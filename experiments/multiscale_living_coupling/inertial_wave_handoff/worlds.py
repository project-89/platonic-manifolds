"""Deterministic disjoint DEV_SMOKE and SEALED_CONFIRM world generators for Experiment MS-2.

All seed families (`4100001..` for DEV, `4200001..` for SEALED) are strictly disjoint from each
other and from Experiment MS-1 (`3100001..` / `3200001..`), and every derived RNG sub-stream uses
explicit domain separation `SeedSequence([seed, domain])`. Split disjointness inspects only
lightweight manifests and derived stream identities so DEV runs never sample SEALED worlds.
"""
from __future__ import annotations

from typing import Any, Dict, List, Tuple
import numpy as np

# Gate 2A: Four driven 2pi Josephson fluxon operating regimes (gamma in {0.05..4.00}, uniform dt = 0.05).
# Note: gamma = 4.00 strongly damps the plasma mode (gamma_crit_plasma ~ 1.61) while the 2D axial
# Nyquist mode (gamma_crit_axial ~ 8.80) remains underdamped; Gate 2B below provides the isolated
# single-parameter pure-damping intervention extending past the full 2D corner Nyquist threshold (12.44).
DAMPING_REGIMES: List[Dict[str, Any]] = [
    {"label": "g0p05", "gamma": 0.05, "tau_drive": 0.030, "dt": 0.050, "n_steps": 280},
    {"label": "g0p20", "gamma": 0.20, "tau_drive": 0.115, "dt": 0.050, "n_steps": 280},
    {"label": "g1p00", "gamma": 1.00, "tau_drive": 0.360, "dt": 0.050, "n_steps": 380},
    {"label": "g4p00", "gamma": 4.00, "tau_drive": 0.480, "dt": 0.050, "n_steps": 960},
]

# Gate 2B: Isolated single-parameter pure-damping intervention (identical initial state, h1 = 0,
# tau = 0, dt = 0.05, n_steps = 160, identical shared split mask; ONLY friction gamma changes,
# spanning lightly damped wave-carrying 0.02 through all-modes-overdamped 14.0 > 2*sqrt(8*J_eq) = 12.44).
ISOLATED_DAMPING_GAMMAS: Tuple[Tuple[str, float], ...] = (
    ("iso_g0p02", 0.02),
    ("iso_g0p25", 0.25),
    ("iso_g2p00", 2.00),
    ("iso_g14p0", 14.00),
)


# Explicit RNG domain tags ensuring every derived stream is cryptographically domain-separated.
DOMAIN_WORLD_PARAMS: int = 1
DOMAIN_SIM_INIT: int = 2
DOMAIN_GATE2B_ISO: int = 3

# Permanently retired SEALED Gate 2 seeds (exposed before PIN during Round 2 pre-run audit when
# DEV Gate 2B previously used `seed + 100000`; replaced by fresh untouched 4200109..4200124).
RETIRED_SEALED_SEEDS: Tuple[int, ...] = tuple(range(4200101, 4200109))
SPOT_AND_TEST_SEEDS: Tuple[int, ...] = (4100777, 4100999)


def rng_stream(seed: int, domain: int) -> np.random.Generator:
    """Construct a domain-separated deterministic RNG stream via SeedSequence([seed, domain])."""
    return np.random.default_rng(np.random.SeedSequence([int(seed), int(domain)]))


def _split_manifest(split: str) -> Dict[str, List[Tuple[str, int]]]:
    """Return lightweight (world_id, seed) manifests without invoking any RNG or building parameters."""
    if split not in ("dev", "sealed"):
        raise ValueError(f"Unknown split: {split}")
    if split == "dev":
        g1 = [(f"g1_ode_n{n}_{4100001 + i}", 4100001 + i) for i, n in enumerate((16, 36, 64))]
        g2 = [(f"g2_damp_{s}", s) for s in range(4100101, 4100109)]  # 8 worlds (4*2^-8 = 0.0156 < 0.05)
        g3 = [(f"g3_fluxon_{s}", s) for s in range(4100201, 4100205)] + [
            (f"g3_sgpulse_{s}", s) for s in range(4100251, 4100255)
        ]
        g4 = [(f"g4_packet_{s}", s) for s in range(4100301, 4100309)]  # 8 worlds
    else:
        g1 = [(f"g1_ode_n{n}_{4200001 + i}", 4200001 + i) for i, n in enumerate((16, 36, 64))]
        # 16 fresh Gate 2 SEALED worlds (4200101..4200108 permanently retired pre-PIN)
        g2 = [(f"g2_damp_{s}", s) for s in range(4200109, 4200125)]
        g3 = [(f"g3_fluxon_{s}", s) for s in range(4200201, 4200213)] + [
            (f"g3_sgpulse_{s}", s) for s in range(4200251, 4200263)
        ]
        g4 = [(f"g4_packet_{s}", s) for s in range(4200301, 4200319)]  # 18 worlds
    return {
        "gate1_ode": g1,
        "gate2_damping_crossover": g2,
        "gate3_inertial_zoo": g3,
        "gate4_wave_packet": g4,
    }


def stream_identities_for_split(split: str) -> List[Tuple[int, int]]:
    """Return every derived (seed, domain) RNG stream identity consumed by `split` (strictly RNG-free)."""
    m = _split_manifest(split)
    streams: List[Tuple[int, int]] = []
    for _, s in m["gate1_ode"]:
        streams.append((s, DOMAIN_SIM_INIT))
    for _, s in m["gate2_damping_crossover"]:
        streams.append((s, DOMAIN_WORLD_PARAMS))
        streams.append((s, DOMAIN_SIM_INIT))
        streams.append((s, DOMAIN_GATE2B_ISO))
    for _, s in m["gate3_inertial_zoo"]:
        streams.append((s, DOMAIN_WORLD_PARAMS))
        streams.append((s, DOMAIN_SIM_INIT))
    for _, s in m["gate4_wave_packet"]:
        streams.append((s, DOMAIN_WORLD_PARAMS))
        streams.append((s, DOMAIN_SIM_INIT))
    return streams


def verify_split_disjointness() -> Dict[str, Any]:
    """Verify strict DEV vs SEALED manifest, derived-stream, and retired-seed disjointness (RNG-free)."""
    dev_m = _split_manifest("dev")
    sealed_m = _split_manifest("sealed")
    dev_seeds = {s for lst in dev_m.values() for _, s in lst}
    sealed_seeds = {s for lst in sealed_m.values() for _, s in lst}
    dev_ids = {wid for lst in dev_m.values() for wid, _ in lst}
    sealed_ids = {wid for lst in sealed_m.values() for wid, _ in lst}
    dev_stream_list = stream_identities_for_split("dev")
    sealed_stream_list = stream_identities_for_split("sealed")
    dev_streams = set(dev_stream_list)
    sealed_streams = set(sealed_stream_list)
    retired_set = set(RETIRED_SEALED_SEEDS)
    spot_test_set = set(SPOT_AND_TEST_SEEDS)
    if len(dev_seeds & sealed_seeds) != 0:
        raise RuntimeError("DEV/SEALED seed overlap!")
    if len(dev_ids & sealed_ids) != 0:
        raise RuntimeError("DEV/SEALED world_id overlap!")
    if len(dev_stream_list) != len(dev_streams) or len(sealed_stream_list) != len(sealed_streams):
        raise RuntimeError("Duplicate derived RNG stream identity within split!")
    if len(dev_streams & sealed_streams) != 0:
        raise RuntimeError("DEV/SEALED derived RNG stream overlap!")
    if len((dev_seeds | sealed_seeds) & retired_set) != 0:
        raise RuntimeError("Retired pre-PIN seed reused!")
    if len(sealed_seeds & spot_test_set) != 0:
        raise RuntimeError("Spot/test seed collides with SEALED split!")
    return {
        "dev_count": len(dev_seeds),
        "sealed_count": len(sealed_seeds),
        "overlap_count": 0,
        "dev_stream_count": len(dev_streams),
        "sealed_stream_count": len(sealed_streams),
        "stream_overlap_count": 0,
        "retired_sealed_seeds_count": len(retired_set),
        "retired_overlap_count": 0,
    }


def build_gate1_worlds(split: str) -> List[Dict[str, Any]]:
    """Gate 1: 3 autonomous inertial living ODE scales N in {16, 36, 64}."""
    m = _split_manifest(split)["gate1_ode"]
    ns = (16, 36, 64)
    out: List[Dict[str, Any]] = []
    for (wid, seed), n_osc in zip(m, ns):
        out.append(
            {
                "world_id": wid,
                "gate": "gate1_ode",
                "split": split,
                "seed": seed,
                "n_osc": n_osc,
                "r_eff": 12.0,
                "mass": 1.0,
                "gamma": 0.25,
                "eta_k": 0.30,
                "dt": 0.02,
                "n_steps": 240,
            }
        )
    return out


def build_gate2_worlds(split: str) -> List[Dict[str, Any]]:
    """Gate 2: Driven fluxon operating-regime sweep (2A) + isolated pure-damping intervention (2B)."""
    m = _split_manifest(split)["gate2_damping_crossover"]
    out: List[Dict[str, Any]] = []
    for wid, seed in m:
        r = rng_stream(seed, DOMAIN_WORLD_PARAMS)
        x0 = float(r.uniform(5.0, 11.0))
        y_mod_amp = float(r.uniform(0.06, 0.16))
        y_mod_phase = float(r.uniform(0.0, 2.0 * np.pi))
        k_pert = float(r.uniform(0.03, 0.08))
        sign = 1 if int(r.integers(0, 2)) == 0 else -1
        # Independent isolated pure-damping packet parameters (Gate 2B, h1 = 0, tau = 0)
        iso_x0 = float(r.uniform(5.5, 11.5))
        iso_y0 = float(r.uniform(11.0, 21.0))
        iso_amp = float(r.uniform(1.10, 1.50))
        iso_sx = float(r.uniform(2.1, 2.6))
        iso_sy = float(r.uniform(3.2, 4.2))
        iso_kx0 = float(r.uniform(0.34, 0.46))
        iso_ky0 = float(r.uniform(-0.12, 0.12))
        out.append(
            {
                "world_id": wid,
                "gate": "gate2_damping_crossover",
                "split": split,
                "seed": seed,
                "side_l": 32,
                "block_b": 4,
                "mass": 1.0,
                "r_eff": 14.5,
                "eta_k": 0.28,
                "h1_pin": 0.65,
                "x0": x0,
                "sign": sign,
                "y_mod_amp": y_mod_amp,
                "y_mod_phase": y_mod_phase,
                "k_pert": k_pert,
                "regimes": DAMPING_REGIMES,
                "iso_gammas": ISOLATED_DAMPING_GAMMAS,
                "iso_x0": iso_x0,
                "iso_y0": iso_y0,
                "iso_amp": iso_amp,
                "iso_sx": iso_sx,
                "iso_sy": iso_sy,
                "iso_kx0": iso_kx0,
                "iso_ky0": iso_ky0,
                "iso_dt": 0.050,
                "iso_n_steps": 160,
            }
        )
    return out


def build_gate3_worlds(split: str) -> List[Dict[str, Any]]:
    """Gate 3: Lightly damped living topological & soliton zoo (driven 2pi fluxons + 2D Sine-Gordon pulses)."""
    m = _split_manifest(split)["gate3_inertial_zoo"]
    out: List[Dict[str, Any]] = []
    for wid, seed in m:
        r = rng_stream(seed, DOMAIN_WORLD_PARAMS)
        if wid.startswith("g3_fluxon_"):
            x0 = float(r.uniform(5.0, 11.0))
            y_mod_amp = float(r.uniform(0.06, 0.18))
            y_mod_phase = float(r.uniform(0.0, 2.0 * np.pi))
            tau_drive = float(r.uniform(0.068, 0.095))
            k_pert = float(r.uniform(0.03, 0.08))
            sign = 1 if int(r.integers(0, 2)) == 0 else -1
            out.append(
                {
                    "world_id": wid,
                    "gate": "gate3_inertial_zoo",
                    "subtype": "fluxon",
                    "split": split,
                    "seed": seed,
                    "side_l": 32,
                    "block_b": 4,
                    "mass": 1.0,
                    "gamma": 0.12,
                    "r_eff": 14.5,
                    "eta_k": 0.28,
                    "h1_pin": 0.65,
                    "tau_drive": tau_drive,
                    "a_y": 0.0,
                    "x0": x0,
                    "sign": sign,
                    "y_mod_amp": y_mod_amp,
                    "y_mod_phase": y_mod_phase,
                    "k_pert": k_pert,
                    "dt": 0.050,
                    "n_steps": 300,
                }
            )
        else:
            x0 = float(r.uniform(5.5, 11.5))
            y0 = float(r.uniform(11.0, 21.0))
            amp = float(r.uniform(1.85, 2.35))
            sigma_x = float(r.uniform(2.0, 2.6))
            sigma_y = float(r.uniform(3.0, 4.0))
            kx0 = float(r.uniform(0.38, 0.54))
            ky0 = float(r.uniform(-0.12, 0.12))
            k_pert = float(r.uniform(0.03, 0.08))
            out.append(
                {
                    "world_id": wid,
                    "gate": "gate3_inertial_zoo",
                    "subtype": "sg_pulse",
                    "split": split,
                    "seed": seed,
                    "side_l": 32,
                    "block_b": 4,
                    "mass": 1.0,
                    "gamma": 0.08,
                    "r_eff": 14.5,
                    "eta_k": 0.30,
                    "h1_pin": 0.65,
                    "tau_drive": 0.0,
                    "a_y": 0.0,
                    "x0": x0,
                    "y0": y0,
                    "amp": amp,
                    "sigma_x": sigma_x,
                    "sigma_y": sigma_y,
                    "kx0": kx0,
                    "ky0": ky0,
                    "k_pert": k_pert,
                    "dt": 0.050,
                    "n_steps": 280,
                }
            )
    return out


def build_gate4_worlds(split: str) -> List[Dict[str, Any]]:
    """Gate 4: Ultra-low-damping unidirectional Goldstone wave-packet echo chamber (gamma = 0.015)."""
    m = _split_manifest(split)["gate4_wave_packet"]
    out: List[Dict[str, Any]] = []
    for wid, seed in m:
        r = rng_stream(seed, DOMAIN_WORLD_PARAMS)
        x0 = float(r.uniform(5.5, 11.5))
        y0 = float(r.uniform(11.0, 21.0))
        amp = float(r.uniform(1.10, 1.55))
        sigma_x = float(r.uniform(2.1, 2.7))
        sigma_y = float(r.uniform(3.2, 4.4))
        kx0 = float(r.uniform(0.32, 0.48))
        ky0 = float(r.uniform(-0.14, 0.14))
        k_pert = float(r.uniform(0.03, 0.08))
        out.append(
            {
                "world_id": wid,
                "gate": "gate4_wave_packet",
                "split": split,
                "seed": seed,
                "side_l": 32,
                "block_b": 4,
                "mass": 1.0,
                "gamma": 0.015,
                "r_eff": 14.5,
                "eta_k": 0.32,
                "h1_pin": 0.0,
                "tau_drive": 0.0,
                "a_y": 0.0,
                "x0": x0,
                "y0": y0,
                "amp": amp,
                "sigma_x": sigma_x,
                "sigma_y": sigma_y,
                "kx0": kx0,
                "ky0": ky0,
                "k_pert": k_pert,
                "dt": 0.050,
                "n_steps": 260,
            }
        )
    return out


def build_all_worlds(split: str) -> Dict[str, List[Dict[str, Any]]]:
    if split not in ("dev", "sealed"):
        raise ValueError(f"Unknown split: {split}")
    return {
        "gate1_ode": build_gate1_worlds(split),
        "gate2_damping_crossover": build_gate2_worlds(split),
        "gate3_inertial_zoo": build_gate3_worlds(split),
        "gate4_wave_packet": build_gate4_worlds(split),
    }
