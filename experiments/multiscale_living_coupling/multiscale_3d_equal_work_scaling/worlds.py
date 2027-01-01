"""Deterministic, split-disjoint world generator for Experiment MS-6.

Seed spaces are strictly disjoint across DEV / SEALED and disjoint from MS-1..MS-5 (<= 6,799,999):
  - DEV    : 6,800,000 .. 6,899,999  (28 worlds + 1 formal 8-theorem spot panel)
  - SEALED : 6,900,000 .. 6,999,999  (28 unseen worlds + 1 formal 8-theorem spot panel)

Split disjointness is checked purely from deterministic schedules (`_split_schedule`) without
drawing random parameters for unseen SEALED worlds.
"""
from __future__ import annotations

import hashlib
import json
from typing import Any, Dict, List, Set

import numpy as np

DOMAIN_WORLD_GEN = "MS6_WORLD_GEN_V1"
DOMAIN_SIM_INIT = "MS6_SIM_INIT_V1"

DEV_BASE = 6_800_000
SEALED_BASE = 6_900_000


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


def build_gate1_equiv_worlds(split: str) -> List[Dict[str, Any]]:
    """Gate 1: Packed SoA vs MS-5 Dict equivalence, FSAL invariance, symmetry & invariants (4 32^3 worlds)."""
    base = _base_offset(split) + 100
    out: List[Dict[str, Any]] = []
    for i in range(4):
        seed = base + i
        rng = rng_stream_tuple(DOMAIN_WORLD_GEN, "gate1", seed)
        out.append({
            "world_id": f"g1_equiv_{seed}",
            "gate": "gate1_soa_equivalence",
            "subfamily": "soa_vs_dict_and_fsal",
            "split": split,
            "seed": seed,
            "side_l": 32,
            "r_eff": 12.0,
            "x0": float(rng.uniform(7.5, 10.5)),
            "y0": float(rng.uniform(14.0, 18.0)),
            "z0": float(rng.uniform(14.0, 18.0)),
            "sigma_x": float(rng.uniform(2.4, 2.7)),
            "sigma_yz": float(rng.uniform(4.0, 4.4)),
            "amp": float(rng.uniform(1.90, 2.15)),
            "gamma": 0.45,
            "eta_k": 0.80,
            "dt": 0.040,
            "n_steps": 160,
            "adapt_every": 8,
            "init_grad_split": 0.16,
            "grad_split_l2": 0.12,
            "grad_merge_l2": 0.04,
            "grad_split_l1": 0.05,
            "grad_merge_l1": 0.02,
            "bruise_split": 0.08,
            "bruise_merge": 0.03,
        })
    return out


def build_gate2_equal_work_worlds(split: str) -> List[Dict[str, Any]]:
    """Gate 2: Equal-Work 5-Arm Battleground on 48^3 (110,592 living oscillators, 8 worlds)."""
    base = _base_offset(split) + 200
    out: List[Dict[str, Any]] = []
    for i in range(8):
        seed = base + i
        rng = rng_stream_tuple(DOMAIN_WORLD_GEN, "gate2", seed)
        out.append({
            "world_id": f"g2_eqwork_{seed}",
            "gate": "gate2_equal_work",
            "subfamily": "five_arm_48cube",
            "split": split,
            "seed": seed,
            "side_l": 48,
            "r_eff": 12.0,
            "x0": float(rng.uniform(8.0, 11.0)),
            "y0": float(rng.uniform(21.0, 27.0)),
            "z0": float(rng.uniform(21.0, 27.0)),
            "sigma_x": float(rng.uniform(2.40, 2.65)),
            "sigma_yz": float(rng.uniform(4.00, 4.35)),
            "amp": float(rng.uniform(1.95, 2.15)),
            "gamma": 0.50,
            "eta_k": 0.80,
            "dt": 0.040,
            "n_steps": 240,
            "adapt_every": 8,
            "init_grad_split": 0.16,
            "grad_split_l2": 0.12,
            "grad_merge_l2": 0.04,
            "grad_split_l1": 0.05,
            "grad_merge_l1": 0.02,
            "bruise_split": 0.08,
            "bruise_merge": 0.03,
            "in_timing_panel": bool(i < 4),
        })
    return out


def build_gate3_volume_scaling_worlds(split: str) -> List[Dict[str, Any]]:
    """Gate 3: Cubic Volume Scaling L in {32, 48, 64} (32,768 -> 262,144 living oscillators, 8 paired triples)."""
    base = _base_offset(split) + 300
    out: List[Dict[str, Any]] = []
    for i in range(8):
        seed = base + i
        rng = rng_stream_tuple(DOMAIN_WORLD_GEN, "gate3", seed)
        out.append({
            "world_id": f"g3_scale_{seed}",
            "gate": "gate3_volume_scaling",
            "subfamily": "cubic_scaling_32_48_64",
            "split": split,
            "seed": seed,
            "sizes": [32, 48, 64],
            "r_eff": 12.0,
            "x0_offset": float(rng.uniform(7.5, 10.5)),
            "y_jitter": float(rng.uniform(-1.5, 1.5)),
            "z_jitter": float(rng.uniform(-1.5, 1.5)),
            "sigma_x": float(rng.uniform(2.40, 2.65)),
            "sigma_yz": float(rng.uniform(3.90, 4.25)),
            "amp": float(rng.uniform(1.90, 2.15)),
            "gamma": 0.50,
            "eta_k": 0.80,
            "dt": 0.040,
            "n_steps": 128,
            "adapt_every": 8,
            "init_grad_split": 0.16,
            "grad_split_l2": 0.12,
            "grad_merge_l2": 0.04,
            "grad_split_l1": 0.05,
            "grad_merge_l1": 0.02,
            "bruise_split": 0.08,
            "bruise_merge": 0.03,
            "in_timing_panel": bool(i < 4),
        })
    return out


def build_gate4_multipacket_boundary_worlds(split: str) -> List[Dict[str, Any]]:
    """Gate 4: Honest Filling Boundary K in {1, 2, 4, 8} well-separated living packets on 48^3 (8 worlds)."""
    base = _base_offset(split) + 400
    # 8 well-separated octant centers inside 48^3 (spacing >= 20 lattice sites along each axis!)
    base_centers = [
        (8.0, 12.0, 12.0),
        (32.0, 36.0, 36.0),
        (8.0, 36.0, 36.0),
        (32.0, 12.0, 12.0),
        (8.0, 12.0, 36.0),
        (32.0, 36.0, 12.0),
        (8.0, 36.0, 12.0),
        (32.0, 12.0, 36.0),
    ]
    out: List[Dict[str, Any]] = []
    for i in range(8):
        seed = base + i
        rng = rng_stream_tuple(DOMAIN_WORLD_GEN, "gate4", seed)
        packets = []
        for idx, (cx, cy, cz) in enumerate(base_centers):
            packets.append({
                "x0": float((cx + rng.uniform(-1.5, 1.5)) % 48.0),
                "y0": float((cy + rng.uniform(-1.5, 1.5)) % 48.0),
                "z0": float((cz + rng.uniform(-1.5, 1.5)) % 48.0),
                "sigma_x": float(rng.uniform(2.35, 2.60)),
                "sigma_yz": float(rng.uniform(3.60, 4.00)),
                "amp": float(rng.uniform(1.85, 2.10)),
                "dir_sign": 1.0 if (idx % 2 == 0) else -1.0,
            })
        out.append({
            "world_id": f"g4_fill_{seed}",
            "gate": "gate4_filling_boundary",
            "subfamily": "multipacket_k1_2_4_8",
            "split": split,
            "seed": seed,
            "side_l": 48,
            "r_eff": 12.0,
            "packet_counts": [1, 2, 4, 8],
            "packets": packets,
            "gamma": 0.50,
            "eta_k": 0.80,
            "dt": 0.040,
            "n_steps": 128,
            "adapt_every": 8,
            "init_grad_split": 0.16,
            "grad_split_l2": 0.12,
            "grad_merge_l2": 0.04,
            "grad_split_l1": 0.05,
            "grad_merge_l1": 0.02,
            "bruise_split": 0.08,
            "bruise_merge": 0.03,
        })
    return out


def build_all_worlds(split: str) -> List[Dict[str, Any]]:
    return (
        build_gate1_equiv_worlds(split)
        + build_gate2_equal_work_worlds(split)
        + build_gate3_volume_scaling_worlds(split)
        + build_gate4_multipacket_boundary_worlds(split)
    )


def _split_schedule(split: str) -> List[Dict[str, Any]]:
    """Pure schedule metadata (world_id, seed, gate) without drawing random parameters for unseen splits."""
    base = _base_offset(split)
    sched: List[Dict[str, Any]] = []
    for i in range(4):
        s = base + 100 + i
        sched.append({"world_id": f"g1_equiv_{s}", "seed": s, "gate": "gate1_soa_equivalence"})
    for i in range(8):
        s = base + 200 + i
        sched.append({"world_id": f"g2_eqwork_{s}", "seed": s, "gate": "gate2_equal_work"})
    for i in range(8):
        s = base + 300 + i
        sched.append({"world_id": f"g3_scale_{s}", "seed": s, "gate": "gate3_volume_scaling"})
    for i in range(8):
        s = base + 400 + i
        sched.append({"world_id": f"g4_fill_{s}", "seed": s, "gate": "gate4_filling_boundary"})
    return sched


def verify_split_disjointness() -> Dict[str, Any]:
    """Verify strict DEV/SEALED ID and seed disjointness strictly from deterministic schedules."""
    dev_s = _split_schedule("dev")
    sea_s = _split_schedule("sealed")
    dev_ids = {w["world_id"] for w in dev_s}
    sea_ids = {w["world_id"] for w in sea_s}
    dev_seeds = {int(w["seed"]) for w in dev_s}
    sea_seeds = {int(w["seed"]) for w in sea_s}
    id_overlap = len(dev_ids & sea_ids)
    seed_overlap = len(dev_seeds & sea_seeds)
    if id_overlap != 0 or seed_overlap != 0:
        raise RuntimeError(f"DEV/SEALED overlap detected: id={id_overlap}, seed={seed_overlap}")
    if not all(DEV_BASE <= s < SEALED_BASE for s in dev_seeds):
        raise RuntimeError("DEV seed out of bounds [6,800,000, 6,900,000)")
    if not all(SEALED_BASE <= s < SEALED_BASE + 100_000 for s in sea_seeds):
        raise RuntimeError("SEALED seed out of bounds [6,900,000, 7,000,000)")
    if len(dev_ids) != len(dev_s) or len(sea_ids) != len(sea_s):
        raise RuntimeError("Duplicate world_id within split")
    return {
        "dev_count": len(dev_s),
        "sealed_count": len(sea_s),
        "id_overlap": id_overlap,
        "seed_overlap": seed_overlap,
    }
