"""Deterministic, split-disjoint, collision-free world generator for Experiment MS-4B.

Seed spaces are strictly disjoint across DEV / SEALED and disjoint from MS-1..MS-4:
  - DEV    : 6,300,000 .. 6,399,999
  - SEALED : 6,400,000 .. 6,499,999

All random streams use cryptographic domain-separated SHA-256 tuple hashing (`rng_stream_tuple`),
eliminating arithmetic seed collisions (closing MS-4 post-run audit finding P2-1).
"""
from __future__ import annotations

import hashlib
import json
from typing import Any, Dict, List, Set, Tuple
import numpy as np

DOMAIN_WORLD_GEN = "MS4B_WORLD_GEN_V1"
DOMAIN_SIM_INIT = "MS4B_SIM_INIT_V1"
DOMAIN_ODE_INIT = "MS4B_ODE_INIT_V1"
DOMAIN_REWIRE = "MS4B_REWIRE_TUPLE_V1"

DEV_BASE = 6_300_000
SEALED_BASE = 6_400_000


def rng_digest_hex(domain: str, *parts: Any) -> str:
    payload = json.dumps([domain, *parts], separators=(",", ":"), ensure_ascii=True).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def rng_stream_tuple(domain: str, *parts: Any) -> np.random.Generator:
    digest = bytes.fromhex(rng_digest_hex(domain, *parts))
    seed_int = int.from_bytes(digest[:16], byteorder="big", signed=False)
    return np.random.default_rng(np.random.SeedSequence(seed_int))


def _base_offset(split: str) -> int:
    if split == "dev":
        return DEV_BASE
    if split == "sealed":
        return SEALED_BASE
    raise ValueError(f"Unknown split: {split!r}")


def build_gate1_ode_worlds(split: str) -> List[Dict[str, Any]]:
    """Gate 1: Autonomous full-3-axis-gauge mixed-octree living Lyapunov & Hamiltonian worlds."""
    base = _base_offset(split) + 100
    specs = [
        (0, 0.40, 0.60, "damped_living_3axis_gauge_a"),
        (1, 0.65, 0.90, "damped_living_3axis_gauge_b"),
        (2, 0.00, 0.00, "hamiltonian_3axis_gauge"),
    ]
    out: List[Dict[str, Any]] = []
    for idx, gamma, eta_k, label in specs:
        seed = base + idx
        out.append({
            "world_id": f"g1_ode3axis_{seed}",
            "gate": "gate1_ode",
            "subfamily": label,
            "split": split,
            "seed": seed,
            "r_eff": 12.0,
            "gamma": gamma,
            "eta_k": eta_k,
            "dt_base": 0.010,
            "n_steps_base": 48,
        })
    return out


def build_gate2_extended_horizon_worlds(split: str) -> List[Dict[str, Any]]:
    """Gate 2: Extended-horizon MS-4 smooth pure-gauge healing (T=8.8 -> T=16.8) & mid-rollout fault tracking."""
    base = _base_offset(split) + 200
    n_worlds = 7 if split == "dev" else 8
    out: List[Dict[str, Any]] = []
    for i in range(n_worlds):
        seed = base + i
        rng = rng_stream_tuple(DOMAIN_WORLD_GEN, "gate2", seed)
        side_l = 32
        # Deliberately span fx in [12..18] including steepest-slope sin(2*pi*x/L) planes fx=15,16
        fx = int(rng.integers(12, 19))
        fy0 = int(rng.integers(10, 15))
        fz0 = int(rng.integers(10, 15))
        out.append({
            "world_id": f"g2_exthor_{seed}",
            "gate": "gate2_extended_horizon",
            "subfamily": "smooth_extended_healing",
            "split": split,
            "seed": seed,
            "side_l": side_l,
            "r_eff": 6.5,
            "fault_x": fx,
            "fault_y0": fy0,
            "fault_z0": fz0,
            "fault_size": 8,
            "fault_twist": float(rng.uniform(2.65, 3.05)),
            "decoy_twist": float(rng.uniform(2.65, 3.05)),
            "pre_bruise_ratio": 0.50,
            "gamma": 1.20,
            "eta_k": 3.20,
            "dt": 0.040,
            "mid_step": 32,
            "ms4_checkpoint_step": 220,
            "n_steps": 420,
        })
    return out


def build_gate3_matched_topology_worlds(split: str) -> List[Dict[str, Any]]:
    """Gate 3: Matched-local-mismatch (cos(delta_0) < 0) pure-topology isolation on 32^3."""
    base = _base_offset(split) + 300
    n_worlds = 7 if split == "dev" else 8
    out: List[Dict[str, Any]] = []
    for i in range(n_worlds):
        seed = base + i
        rng = rng_stream_tuple(DOMAIN_WORLD_GEN, "gate3", seed)
        side_l = 32
        fx = int(rng.integers(12, 18))
        fy0 = int(rng.integers(10, 15))
        fz0 = int(rng.integers(10, 15))
        # Strictly negative-cosine initial mismatch cos(delta_0) in [-0.323, -0.079] < 0!
        delta0 = float(rng.uniform(1.65, 1.90))
        out.append({
            "world_id": f"g3_matchtop_{seed}",
            "gate": "gate3_matched_topology",
            "subfamily": "matched_local_mismatch",
            "split": split,
            "seed": seed,
            "side_l": side_l,
            "r_eff": 6.5,
            "fault_x": fx,
            "fault_y0": fy0,
            "fault_z0": fz0,
            "fault_size": 8,
            "delta0": delta0,
            "pre_bruise_ratio": 0.50,
            "gamma": 1.20,
            "eta_k": 0.65,
            "dt": 0.040,
            "n_steps": 650,
        })
    return out


def build_gate4_self_pinning_and_horizon_worlds(split: str) -> List[Dict[str, Any]]:
    """Gate 4A: Living-lattice dynamical self-pinning & H^1(T^3) cohomology; Gate 4B: collision-free 3D horizon."""
    base = _base_offset(split) + 400
    n_pin = 7 if split == "dev" else 8
    n_hor = 2 if split == "dev" else 4
    out: List[Dict[str, Any]] = []
    for i in range(n_pin):
        seed = base + i
        rng = rng_stream_tuple(DOMAIN_WORLD_GEN, "gate4a", seed)
        side_l = 16
        fx = int(rng.integers(6, 10))
        fy0 = int(rng.integers(4, 7))
        fz0 = int(rng.integers(4, 7))
        delta0 = float(rng.uniform(1.85, 1.94))  # cos in [-0.36, -0.28] < 0
        out.append({
            "world_id": f"g4a_pin_{seed}",
            "gate": "gate4_self_pinning_horizon",
            "subfamily": "self_pinning_cohomology",
            "split": split,
            "seed": seed,
            "side_l": side_l,
            "r_eff": 6.5,
            "fault_x": fx,
            "fault_y0": fy0,
            "fault_z0": fz0,
            "fault_size": 6,
            "delta0": delta0,
            "pre_bruise_ratio": 0.50,
            "gamma": 1.20,
            "dt": 0.040,
            "eta_slow": 0.65,
            "n_steps_slow": 700,
            "eta_mid": 1.20,
            "n_steps_mid": 500,
            "eta_fast": 3.20,
            "n_steps_fast": 400,
        })
    for j in range(n_hor):
        seed = base + 50 + j
        rng = rng_stream_tuple(DOMAIN_WORLD_GEN, "gate4b", seed)
        out.append({
            "world_id": f"g4b_hor_{seed}",
            "gate": "gate4_self_pinning_horizon",
            "subfamily": "locality_horizon",
            "split": split,
            "seed": seed,
            "side_l": 32,
            "r_eff": 22.0,
            "x0": float(rng.uniform(14.5, 17.5)),
            "y0": float(rng.uniform(14.5, 17.5)),
            "z0": float(rng.uniform(14.5, 17.5)),
            "amp": 1.40,
            "sigma": 2.4,
            "k_wave": 0.35,
            "gamma": 0.015,
            "eta_k": 0.30,
            "dt": 0.050,
            "n_steps": 36,
            "p_rewire_grid": [0.0, 0.05, 0.20, 0.50],
        })
    return out


def build_all_worlds(split: str) -> Dict[str, List[Dict[str, Any]]]:
    return {
        "gate1_ode": build_gate1_ode_worlds(split),
        "gate2_extended_horizon": build_gate2_extended_horizon_worlds(split),
        "gate3_matched_topology": build_gate3_matched_topology_worlds(split),
        "gate4_self_pinning_horizon": build_gate4_self_pinning_and_horizon_worlds(split),
    }


def verify_split_disjointness() -> Dict[str, Any]:
    """Verify strict DEV vs SEALED disjointness AND zero cryptographic rewiring-seed collisions."""
    dev_all = build_all_worlds("dev")
    sealed_all = build_all_worlds("sealed")
    dev_flat = [w for lst in dev_all.values() for w in lst]
    sealed_flat = [w for lst in sealed_all.values() for w in lst]

    dev_ids = {w["world_id"] for w in dev_flat}
    sealed_ids = {w["world_id"] for w in sealed_flat}
    dev_seeds = {int(w["seed"]) for w in dev_flat}
    sealed_seeds = {int(w["seed"]) for w in sealed_flat}

    if len(dev_ids) != len(dev_flat) or len(sealed_ids) != len(sealed_flat):
        raise ValueError("Duplicate world_id within a split")
    if len(dev_seeds) != len(dev_flat) or len(sealed_seeds) != len(sealed_flat):
        raise ValueError("Duplicate seed within a split")
    if dev_ids & sealed_ids:
        raise ValueError(f"Overlapping world_ids between dev and sealed: {dev_ids & sealed_ids}")
    if dev_seeds & sealed_seeds:
        raise ValueError(f"Overlapping seeds between dev and sealed: {dev_seeds & sealed_seeds}")
    if not all(DEV_BASE <= s < DEV_BASE + 100_000 for s in dev_seeds):
        raise ValueError("DEV seed out of bounds [6300000, 6400000)")
    if not all(SEALED_BASE <= s < SEALED_BASE + 100_000 for s in sealed_seeds):
        raise ValueError("SEALED seed out of bounds [6400000, 6500000)")

    # Verify zero collisions in Gate 4B cryptographic rewiring RNG tuple hashes across BOTH splits!
    rewire_digests: Set[str] = set()
    rewire_pairs = 0
    for w in dev_flat + sealed_flat:
        if w["subfamily"] == "locality_horizon":
            for p_idx, p_rw in enumerate(w["p_rewire_grid"]):
                p_bps = int(round(float(p_rw) * 10_000))
                d = rng_digest_hex(DOMAIN_REWIRE, int(w["seed"]), p_idx, p_bps)
                rewire_digests.add(d)
                rewire_pairs += 1
    if len(rewire_digests) != rewire_pairs:
        raise ValueError(f"Rewiring RNG collision detected: {len(rewire_digests)} != {rewire_pairs}")

    return {
        "dev_count": len(dev_flat),
        "sealed_count": len(sealed_flat),
        "id_overlap": 0,
        "seed_overlap": 0,
        "rewire_tuple_total": rewire_pairs,
        "rewire_tuple_unique": len(rewire_digests),
        "rewire_collisions": 0,
    }
