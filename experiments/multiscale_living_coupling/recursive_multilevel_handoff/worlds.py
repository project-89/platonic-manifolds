"""Deterministic disjoint DEV_SMOKE and SEALED_CONFIRM world generators for Experiment MS-3.

All seed families (`5100001..` for DEV, `5200001..` for SEALED) are strictly disjoint from each
other and from Experiments MS-1 (`3100xxx/3200xxx`) and MS-2 (`4100xxx/4200xxx`). Every derived
RNG sub-stream uses explicit domain separation `SeedSequence([seed, domain])`, and split
disjointness checks lightweight manifests and derived stream identities strictly RNG-free.
"""
from __future__ import annotations

from typing import Any, Dict, List, Tuple
import numpy as np

# Explicit RNG domain tags ensuring every derived stream is cryptographically domain-separated.
DOMAIN_WORLD_PARAMS: int = 1
DOMAIN_SIM_INIT: int = 2
SPOT_AND_TEST_SEEDS: Tuple[int, ...] = (5100701, 5100702, 5100703, 5100704, 5100705, 5100777, 5100999)


def rng_stream(seed: int, domain: int) -> np.random.Generator:
    """Construct a domain-separated deterministic RNG stream via SeedSequence([seed, domain])."""
    return np.random.default_rng(np.random.SeedSequence([int(seed), int(domain)]))


def _split_manifest(split: str) -> Dict[str, List[Tuple[str, int]]]:
    """Return lightweight (world_id, seed) manifests without invoking any RNG or building parameters."""
    if split not in ("dev", "sealed"):
        raise ValueError(f"Unknown split: {split}")
    if split == "dev":
        g1 = [(f"g1_tree_ode_{i}_{5100001 + i}", 5100001 + i) for i in range(3)]
        g2 = [(f"g2_rec3_{s}", s) for s in range(5100101, 5100109)]  # 8 worlds (5*2^-8 = 0.0195 < 0.05)
        g3 = [(f"g3_slab_{s}", s) for s in range(5100201, 5100205)] + [
            (f"g3_lens_{s}", s) for s in range(5100251, 5100255)
        ]  # 8 worlds (4 slab + 4 lens)
        g4 = [(f"g4_scale256_{s}", s) for s in range(5100301, 5100309)]  # 8 worlds (4*2^-8 = 0.0156 < 0.05)
    else:
        g1 = [(f"g1_tree_ode_{i}_{5200001 + i}", 5200001 + i) for i in range(3)]
        g2 = [(f"g2_rec3_{s}", s) for s in range(5200101, 5200117)]  # 16 worlds
        g3 = [(f"g3_slab_{s}", s) for s in range(5200201, 5200209)] + [
            (f"g3_lens_{s}", s) for s in range(5200251, 5200259)
        ]  # 16 worlds (8 slab + 8 lens)
        g4 = [(f"g4_scale256_{s}", s) for s in range(5200301, 5200313)]  # 12 worlds
    return {
        "gate1_ode": g1,
        "gate2_recursive_3lvl": g2,
        "gate3_heterogeneous_media": g3,
        "gate4_scale_and_speedup": g4,
    }


def stream_identities_for_split(split: str) -> List[Tuple[int, int]]:
    """Return every derived (seed, domain) RNG stream identity consumed by `split` (strictly RNG-free)."""
    m = _split_manifest(split)
    streams: List[Tuple[int, int]] = []
    for _, s in m["gate1_ode"]:
        streams.append((s, DOMAIN_SIM_INIT))
    for gate_key in ("gate2_recursive_3lvl", "gate3_heterogeneous_media", "gate4_scale_and_speedup"):
        for _, s in m[gate_key]:
            streams.append((s, DOMAIN_WORLD_PARAMS))
            streams.append((s, DOMAIN_SIM_INIT))
    return streams


def verify_split_disjointness() -> Dict[str, Any]:
    """Verify strict DEV vs SEALED manifest, derived-stream, and spot/test disjointness (RNG-free)."""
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
    spot_test_set = set(SPOT_AND_TEST_SEEDS)
    if len(dev_seeds & sealed_seeds) != 0:
        raise RuntimeError("DEV/SEALED seed overlap!")
    if len(dev_ids & sealed_ids) != 0:
        raise RuntimeError("DEV/SEALED world_id overlap!")
    if len(dev_stream_list) != len(dev_streams) or len(sealed_stream_list) != len(sealed_streams):
        raise RuntimeError("Duplicate derived RNG stream identity within split!")
    if len(dev_streams & sealed_streams) != 0:
        raise RuntimeError("DEV/SEALED derived RNG stream overlap!")
    if len(sealed_seeds & spot_test_set) != 0 or len(dev_seeds & spot_test_set) != 0:
        raise RuntimeError("Spot/test seed collides with DEV or SEALED split!")
    return {
        "dev_count": len(dev_seeds),
        "sealed_count": len(sealed_seeds),
        "overlap_count": 0,
        "dev_stream_count": len(dev_streams),
        "sealed_stream_count": len(sealed_streams),
        "stream_overlap_count": 0,
    }


def build_gate1_worlds(split: str) -> List[Dict[str, Any]]:
    """Gate 1: 3 heterogeneous multi-level living tree ODE scales (mixed L0/L1/L2 masses & r_eff)."""
    m = _split_manifest(split)["gate1_ode"]
    configs = (
        {"n_cells": 24, "r_fast": 20.0, "r_slow": 8.0},
        {"n_cells": 48, "r_fast": 22.0, "r_slow": 7.5},
        {"n_cells": 72, "r_fast": 24.0, "r_slow": 7.0},
    )
    out: List[Dict[str, Any]] = []
    for (wid, seed), cfg in zip(m, configs):
        out.append(
            {
                "world_id": wid,
                "gate": "gate1_ode",
                "split": split,
                "seed": seed,
                "n_cells": cfg["n_cells"],
                "r_fast": cfg["r_fast"],
                "r_slow": cfg["r_slow"],
                "mass": 1.0,
                "gamma": 0.10,
                "eta_k": 0.30,
                "dt": 0.005,
                "n_steps": 400,
            }
        )
    return out


def build_gate2_worlds(split: str) -> List[Dict[str, Any]]:
    """Gate 2: 128x128 3-level recursive living wave handoff & 2-stage kinetic-injection paradox."""
    m = _split_manifest(split)["gate2_recursive_3lvl"]
    out: List[Dict[str, Any]] = []
    for wid, seed in m:
        r = rng_stream(seed, DOMAIN_WORLD_PARAMS)
        x0 = float(r.uniform(22.0, 34.0))
        y0 = float(r.uniform(44.0, 84.0))
        amp = float(r.uniform(1.15, 1.50))
        sigma_x = float(r.uniform(4.2, 5.4))
        sigma_y = float(r.uniform(5.2, 6.8))
        kx0 = float(r.uniform(0.30, 0.44))
        ky0 = float(r.uniform(-0.10, 0.10))
        k_pert = float(r.uniform(0.03, 0.07))
        out.append(
            {
                "world_id": wid,
                "gate": "gate2_recursive_3lvl",
                "split": split,
                "seed": seed,
                "side_l": 128,
                "mass": 1.0,
                "gamma": 0.015,
                "r_eff": 14.5,
                "eta_k": 0.30,
                "x0": x0,
                "y0": y0,
                "amp": amp,
                "sigma_x": sigma_x,
                "sigma_y": sigma_y,
                "kx0": kx0,
                "ky0": ky0,
                "k_pert": k_pert,
                "dt": 0.050,
                "n_steps": 300,
            }
        )
    return out


def build_gate3_worlds(split: str) -> List[Dict[str, Any]]:
    """Gate 3: 128x128 heterogeneous living wave refraction (oblique planar slab & circular focusing lens)."""
    m = _split_manifest(split)["gate3_heterogeneous_media"]
    out: List[Dict[str, Any]] = []
    for wid, seed in m:
        r = rng_stream(seed, DOMAIN_WORLD_PARAMS)
        if wid.startswith("g3_slab_"):
            x0 = float(r.uniform(44.0, 50.0))
            y0 = float(r.uniform(42.0, 62.0))
            amp = float(r.uniform(1.15, 1.45))
            sigma_x = float(r.uniform(4.2, 5.2))
            sigma_y = float(r.uniform(5.8, 7.4))
            kx0 = float(r.uniform(0.26, 0.34))
            ky0 = float(r.uniform(0.10, 0.18))
            k_pert = float(r.uniform(0.02, 0.05))
            out.append(
                {
                    "world_id": wid,
                    "gate": "gate3_heterogeneous_media",
                    "subtype": "oblique_slab",
                    "split": split,
                    "seed": seed,
                    "side_l": 128,
                    "mass": 1.0,
                    "gamma": 0.020,
                    "r_fast": 22.0,
                    "r_slow": 7.5,
                    "interface_x": 66,
                    "eta_k": 0.30,
                    "x0": x0,
                    "y0": y0,
                    "amp": amp,
                    "sigma_x": sigma_x,
                    "sigma_y": sigma_y,
                    "kx0": kx0,
                    "ky0": ky0,
                    "k_pert": k_pert,
                    "dt": 0.040,
                    "n_steps": 240,
                }
            )
        else:
            x0 = float(r.uniform(34.0, 42.0))
            y0 = float(r.uniform(56.0, 72.0))
            amp = float(r.uniform(1.15, 1.45))
            sigma_x = float(r.uniform(4.2, 5.2))
            sigma_y = float(r.uniform(5.8, 7.2))
            kx0 = float(r.uniform(0.26, 0.34))
            ky0 = float(r.uniform(-0.06, 0.06))
            k_pert = float(r.uniform(0.02, 0.05))
            lens_r = float(r.uniform(18.0, 23.0))
            out.append(
                {
                    "world_id": wid,
                    "gate": "gate3_heterogeneous_media",
                    "subtype": "graded_lens",
                    "split": split,
                    "seed": seed,
                    "side_l": 128,
                    "mass": 1.0,
                    "gamma": 0.020,
                    "r_fast": 22.0,
                    "r_slow": 7.5,
                    "lens_cx": 76.0,
                    "lens_cy": 64.0,
                    "lens_r": lens_r,
                    "eta_k": 0.30,
                    "x0": x0,
                    "y0": y0,
                    "amp": amp,
                    "sigma_x": sigma_x,
                    "sigma_y": sigma_y,
                    "kx0": kx0,
                    "ky0": ky0,
                    "k_pert": k_pert,
                    "dt": 0.040,
                    "n_steps": 220,
                }
            )
    return out


def build_gate4_worlds(split: str) -> List[Dict[str, Any]]:
    """Gate 4: Large 256x256 (65,536-site) 3-level scaling, exact state memory & work-count benchmark."""
    m = _split_manifest(split)["gate4_scale_and_speedup"]
    out: List[Dict[str, Any]] = []
    for idx, (wid, seed) in enumerate(m):
        r = rng_stream(seed, DOMAIN_WORLD_PARAMS)
        heterogeneous = (idx % 2 == 1)
        x0 = float(r.uniform(76.0, 96.0)) if heterogeneous else float(r.uniform(52.0, 84.0))
        y0 = float(r.uniform(88.0, 168.0))
        amp = float(r.uniform(1.15, 1.48))
        sigma_x = float(r.uniform(4.4, 5.6))
        sigma_y = float(r.uniform(5.6, 7.0))
        kx0 = float(r.uniform(0.32, 0.44))
        ky0 = float(r.uniform(-0.10, 0.10))
        k_pert = float(r.uniform(0.02, 0.06))
        out.append(
            {
                "world_id": wid,
                "gate": "gate4_scale_and_speedup",
                "subtype": "het_slab_256" if heterogeneous else "uniform_256",
                "split": split,
                "seed": seed,
                "side_l": 256,
                "mass": 1.0,
                "gamma": 0.015,
                "r_fast": 22.0 if heterogeneous else 14.5,
                "r_slow": 7.5 if heterogeneous else 14.5,
                "interface_x": 130 if heterogeneous else -1,
                "eta_k": 0.30,
                "x0": x0,
                "y0": y0,
                "amp": amp,
                "sigma_x": sigma_x,
                "sigma_y": sigma_y,
                "kx0": kx0,
                "ky0": ky0,
                "k_pert": k_pert,
                "dt": 0.040 if heterogeneous else 0.050,
                "n_steps": 160,
            }
        )
    return out


def build_all_worlds(split: str) -> Dict[str, List[Dict[str, Any]]]:
    if split not in ("dev", "sealed"):
        raise ValueError(f"Unknown split: {split}")
    return {
        "gate1_ode": build_gate1_worlds(split),
        "gate2_recursive_3lvl": build_gate2_worlds(split),
        "gate3_heterogeneous_media": build_gate3_worlds(split),
        "gate4_scale_and_speedup": build_gate4_worlds(split),
    }
