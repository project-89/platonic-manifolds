"""Deterministic, split-disjoint, collision-free world generator for Experiment MS-5.

Seed spaces are strictly disjoint across DEV / SEALED and disjoint from MS-1..MS-4B (<= 6,499,999)
and pre-PIN exploratory calibration probes (6,500,000..6,599,999):
  - DEV    : 6,600,000 .. 6,699,999  (32 worlds + 1 formal 10-theorem spot panel)
  - SEALED : 6,700,000 .. 6,799,999  (32 unseen worlds + 1 formal 10-theorem spot panel)

All random streams use domain-separated SHA-256 tuple hashing (`rng_stream_tuple`).
"""
from __future__ import annotations

import hashlib
import json
from typing import Any, Dict, List, Set

import numpy as np

DOMAIN_WORLD_GEN = "MS5_WORLD_GEN_V1"
DOMAIN_SIM_INIT = "MS5_SIM_INIT_V1"
DOMAIN_ODE_INIT = "MS5_ODE_INIT_V1"
DOMAIN_REWIRE = "MS5_REWIRE_TUPLE_V1"

DEV_BASE = 6_600_000
SEALED_BASE = 6_700_000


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
    """Gate 1: Autonomous 3-axis-gauge mixed-octree living Lyapunov & relative-energy Hamiltonian worlds."""
    base = _base_offset(split) + 100
    specs = [
        (0, 12.0, 0.40, 0.60, "damped_living_3axis_gauge_a"),
        (1, 12.0, 0.65, 0.90, "damped_living_3axis_gauge_b"),
        (2, 12.0, 0.00, 0.00, "hamiltonian_3axis_gauge_a"),
        (3, 16.0, 0.00, 0.00, "hamiltonian_3axis_gauge_b"),
    ]
    out: List[Dict[str, Any]] = []
    for idx, r_eff, gamma, eta_k, label in specs:
        seed = base + idx
        out.append({
            "world_id": f"g1_ode3axis_{seed}",
            "gate": "gate1_ode",
            "subfamily": label,
            "split": split,
            "seed": seed,
            "r_eff": r_eff,
            "gamma": gamma,
            "eta_k": eta_k,
            "dt_base": 0.010,
            "n_steps_base": 48,
        })
    return out


def build_gate2_dynamic_remesh_worlds(split: str) -> List[Dict[str, Any]]:
    """Gate 2: Live four-way unpinned 3D dynamic octree remeshing vs matched static-mesh control (32^3)."""
    base = _base_offset(split) + 200
    n_worlds = 8
    out: List[Dict[str, Any]] = []
    for i in range(n_worlds):
        seed = base + i
        rng = rng_stream_tuple(DOMAIN_WORLD_GEN, "gate2", seed)
        out.append({
            "world_id": f"g2_remesh_{seed}",
            "gate": "gate2_dynamic_remesh",
            "subfamily": "traveling_3d_wave_remesh",
            "split": split,
            "seed": seed,
            "side_l": 32,
            "r_eff": 6.5,
            "x0": float(rng.uniform(8.5, 10.2)),
            "y0": float(rng.uniform(7.2, 9.2)),
            "z0": float(rng.uniform(7.2, 9.2)),
            "sigma_x": float(rng.uniform(2.5, 2.75)),
            "sigma_yz": float(rng.uniform(4.2, 4.6)),
            "amp": float(rng.uniform(1.95, 2.20)),
            "gamma": 0.35,
            "eta_k": 1.00,
            "dt": 0.040,
            "n_steps": 480,
            "init_grad_split": 0.16,
            "grad_split_l2": 0.12,
            "grad_merge_l2": 0.04,
            "grad_split_l1": 0.05,
            "grad_merge_l1": 0.02,
            "bruise_split": 0.08,
            "bruise_merge": 0.03,
        })
    return out


def build_gate3_goldilocks_worlds(split: str) -> List[Dict[str, Any]]:
    """Gate 3: Inverted-U Goldilocks living-plasticity window on matched-seam 16^3 RampPG walls (T=26.0)."""
    base = _base_offset(split) + 300
    n_worlds = 8
    out: List[Dict[str, Any]] = []
    for i in range(n_worlds):
        seed = base + i
        rng = rng_stream_tuple(DOMAIN_WORLD_GEN, "gate3", seed)
        out.append({
            "world_id": f"g3_gold_{seed}",
            "gate": "gate3_goldilocks_plasticity",
            "subfamily": "inverted_u_plasticity",
            "split": split,
            "seed": seed,
            "side_l": 16,
            "r_eff": 6.5,
            "fault_x": int(rng.integers(6, 10)),
            "fault_y0": int(rng.integers(4, 7)),
            "fault_z0": int(rng.integers(4, 7)),
            "fault_size": 6,
            "delta0": float(rng.uniform(1.86, 1.92)),
            "pre_bruise_ratio": 0.50,
            "gamma": 1.20,
            "dt": 0.040,
            "n_steps": 650,
            "eta_slow": 0.08,
            "eta_gold": 0.65,
            "eta_fast": 3.40,
        })
    return out


def build_gate4_lightcone_and_accounting_worlds(split: str) -> List[Dict[str, Any]]:
    """Gate 4A: Causal light-cone return-distance sweep vs FlatWilson; Gate 4B: Theorem-9 DOF accounting."""
    base = _base_offset(split) + 400
    n_cone = 8
    n_hor = 4
    out: List[Dict[str, Any]] = []
    for i in range(n_cone):
        seed = base + i
        rng = rng_stream_tuple(DOMAIN_WORLD_GEN, "gate4a", seed)
        out.append({
            "world_id": f"g4a_cone_{seed}",
            "gate": "gate4_causal_lightcone",
            "subfamily": "causal_return_distance",
            "split": split,
            "seed": seed,
            "side_l": 16,
            "r_eff": 6.5,
            "fault_x": int(rng.integers(6, 10)),
            "delta0": float(rng.uniform(1.80, 1.86)),
            "pre_bruise_ratio": 0.50,
            "gamma": 1.20,
            "eta_k": 0.65,
            "dt": 0.040,
            "n_steps": 600,
            "return_distances": [1, 2, 4, 6, 8],
        })
    for j in range(n_hor):
        seed = base + 50 + j
        rng = rng_stream_tuple(DOMAIN_WORLD_GEN, "gate4b", seed)
        out.append({
            "world_id": f"g4b_acct_{seed}",
            "gate": "gate4_causal_lightcone",
            "subfamily": "rewiring_dof_accounting",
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
        "gate2_dynamic_remesh": build_gate2_dynamic_remesh_worlds(split),
        "gate3_goldilocks_plasticity": build_gate3_goldilocks_worlds(split),
        "gate4_causal_lightcone": build_gate4_lightcone_and_accounting_worlds(split),
    }


def _split_schedule(split: str) -> Tuple[List[Tuple[str, int]], List[Tuple[int, List[float]]]]:
    """Deterministic ID/seed and rewiring-grid schedule for a split WITHOUT drawing random world parameters."""
    base = _base_offset(split)
    entries: List[Tuple[str, int]] = []
    rewire_specs: List[Tuple[int, List[float]]] = []
    for idx in range(4):
        s = base + 100 + idx
        entries.append((f"g1_ode3axis_{s}", s))
    for i in range(8):
        s = base + 200 + i
        entries.append((f"g2_remesh_{s}", s))
    for i in range(8):
        s = base + 300 + i
        entries.append((f"g3_gold_{s}", s))
    for i in range(8):
        s = base + 400 + i
        entries.append((f"g4a_cone_{s}", s))
    for j in range(4):
        s = base + 450 + j
        entries.append((f"g4b_acct_{s}", s))
        rewire_specs.append((s, [0.0, 0.05, 0.20, 0.50]))
    return entries, rewire_specs


def verify_split_disjointness() -> Dict[str, Any]:
    """Verify strict DEV vs SEALED schedule disjointness & zero rewiring-stream collisions without materializing sealed world parameters."""
    dev_entries, dev_rw = _split_schedule("dev")
    sealed_entries, sealed_rw = _split_schedule("sealed")

    dev_ids = {wid for wid, _ in dev_entries}
    sealed_ids = {wid for wid, _ in sealed_entries}
    dev_seeds = {s for _, s in dev_entries}
    sealed_seeds = {s for _, s in sealed_entries}

    if len(dev_ids) != len(dev_entries) or len(sealed_ids) != len(sealed_entries):
        raise ValueError("Duplicate world_id within a split")
    if len(dev_seeds) != len(dev_entries) or len(sealed_seeds) != len(sealed_entries):
        raise ValueError("Duplicate seed within a split")
    if dev_ids & sealed_ids:
        raise ValueError(f"Overlapping world_ids between dev and sealed: {dev_ids & sealed_ids}")
    if dev_seeds & sealed_seeds:
        raise ValueError(f"Overlapping seeds between dev and sealed: {dev_seeds & sealed_seeds}")
    if not all(DEV_BASE <= s < DEV_BASE + 100_000 for s in dev_seeds):
        raise ValueError("DEV seed out of bounds [6600000, 6700000)")
    if not all(SEALED_BASE <= s < SEALED_BASE + 100_000 for s in sealed_seeds):
        raise ValueError("SEALED seed out of bounds [6700000, 6800000)")

    rewire_digests: Set[str] = set()
    rewire_seeds: Set[int] = set()
    rewire_pairs = 0
    for seed, p_grid in dev_rw + sealed_rw:
        for p_idx, p_rw in enumerate(p_grid):
            p_bps = int(round(float(p_rw) * 10_000))
            d = rng_digest_hex(DOMAIN_REWIRE, int(seed), p_idx, p_bps)
            s128 = int.from_bytes(bytes.fromhex(d)[:16], byteorder="big", signed=False)
            rewire_digests.add(d)
            rewire_seeds.add(s128)
            rewire_pairs += 1
    if len(rewire_digests) != rewire_pairs or len(rewire_seeds) != rewire_pairs:
        raise ValueError(
            f"Rewiring RNG collision detected: digests={len(rewire_digests)} seeds={len(rewire_seeds)} expected={rewire_pairs}"
        )

    return {
        "dev_count": len(dev_entries),
        "sealed_count": len(sealed_entries),
        "id_overlap": 0,
        "seed_overlap": 0,
        "rewire_tuple_total": rewire_pairs,
        "rewire_tuple_unique": len(rewire_digests),
        "rewire_seed_unique": len(rewire_seeds),
        "rewire_collisions": 0,
    }
