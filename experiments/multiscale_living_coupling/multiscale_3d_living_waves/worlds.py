"""Pre-registered deterministic world generators and split-seal hygiene for Experiment MS-4.

Seed ranges are strictly disjoint from MS-1 (3100xxx/3200xxx), MS-2 (4100xxx/4200xxx),
MS-3 (5100xxx/5200xxx), and all R-J / R-X series:
    DEV:            6,100,000 .. 6,199,999
    SEALED_CONFIRM: 6,200,000 .. 6,299,999
"""
from __future__ import annotations

import hashlib
from typing import Any, Dict, List
import numpy as np

DEV_SEED_LO = 6_100_000
DEV_SEED_HI = 6_199_999
SEALED_SEED_LO = 6_200_000
SEALED_SEED_HI = 6_299_999

DOMAIN_WORLD_GEN = "ms4_world_gen_v1"
DOMAIN_SIM_INIT = "ms4_sim_init_v1"
DOMAIN_REWIRE = "ms4_rewire_v1"


def rng_stream(seed: int, domain: str) -> np.random.Generator:
    """Domain-separated deterministic PCG64 generator keyed by SHA-256."""
    digest = hashlib.sha256(f"{domain}:{int(seed)}".encode("utf-8")).digest()
    seed_int = int.from_bytes(digest[:16], "little")
    return np.random.default_rng(seed_int)


def _base_offset(split: str) -> int:
    if split == "dev":
        return DEV_SEED_LO
    if split == "sealed":
        return SEALED_SEED_LO
    raise ValueError(f"Unknown split: {split!r}")


def build_gate1_ode_worlds(split: str) -> List[Dict[str, Any]]:
    """3 autonomous 3D mixed-octree ODE worlds verifying Lean Thms 1, 2, 5, 9."""
    base = _base_offset(split) + 100
    specs = [
        ("g1_ode_uniform_damped", 16, "uniform", 14.5, 14.5, 0.25, 0.35),
        ("g1_ode_het_slab_damped", 16, "slab", 22.0, 7.5, 0.20, 0.35),
        ("g1_ode_het_lens_hamiltonian", 16, "spherical_lens", 22.0, 7.5, 0.0, 0.0),
    ]
    out: List[Dict[str, Any]] = []
    for i, (tag, side_l, kind, r_fast, r_slow, gamma, eta_k) in enumerate(specs):
        seed = base + i
        out.append({
            "world_id": f"{tag}_{seed}",
            "gate": "gate1_ode",
            "split": split,
            "seed": seed,
            "side_l": side_l,
            "medium_kind": kind,
            "r_fast": r_fast,
            "r_slow": r_slow,
            "interface_x": side_l // 2,
            "lens_cx": float(side_l // 2),
            "lens_cy": float(side_l // 2),
            "lens_cz": float(side_l // 2),
            "lens_r": 4.2,
            "gamma": gamma,
            "eta_k": eta_k,
            "dt_base": 0.020,
            "t_total": 0.40,
        })
    return out


def build_gate2_uniform_3d_worlds(split: str) -> List[Dict[str, Any]]:
    """Uniform 3D 64^3 (262,144 sites) wavepacket worlds + 3D critical damping crossover worlds."""
    base = _base_offset(split) + 200
    n_wave = 7 if split == "dev" else 12
    n_damp = 2 if split == "dev" else 4
    out: List[Dict[str, Any]] = []
    for i in range(n_wave):
        seed = base + i
        rng = rng_stream(seed, DOMAIN_WORLD_GEN)
        side_l = 64
        x0 = float(rng.uniform(18.0, 23.0))
        y0 = float(rng.uniform(28.0, 36.0))
        z0 = float(rng.uniform(28.0, 36.0))
        angle_xy = float(rng.uniform(-0.22, 0.22))
        angle_xz = float(rng.uniform(-0.22, 0.22))
        amp = float(rng.uniform(1.15, 1.40))
        sigma_par = float(rng.uniform(3.4, 4.2))
        sigma_perp = float(rng.uniform(3.6, 4.4))
        k_wave = float(rng.uniform(0.36, 0.44))
        out.append({
            "world_id": f"g2_wave3d_{seed}",
            "gate": "gate2_uniform_3d",
            "subfamily": "wave3d",
            "split": split,
            "seed": seed,
            "side_l": side_l,
            "medium_kind": "uniform",
            "r_eff": 14.5,
            "x0": x0,
            "y0": y0,
            "z0": z0,
            "angle_xy": angle_xy,
            "angle_xz": angle_xz,
            "amp": amp,
            "sigma_par": sigma_par,
            "sigma_perp": sigma_perp,
            "k_wave": k_wave,
            "gamma": 0.015,
            "eta_k": 0.30,
            "dt": 0.050,
            "n_steps": 132,
        })
    # Isolated 3D single-parameter damping sweep across Lean Thm 6 bound 4*sqrt(3*J_eq)
    for j in range(n_damp):
        seed = base + 50 + j
        rng = rng_stream(seed, DOMAIN_WORLD_GEN)
        out.append({
            "world_id": f"g2_damp3d_{seed}",
            "gate": "gate2_uniform_3d",
            "subfamily": "damping_crossover",
            "split": split,
            "seed": seed,
            "side_l": 32,
            "medium_kind": "uniform",
            "r_eff": 14.5,
            "x0": float(rng.uniform(10.0, 12.5)),
            "y0": float(rng.uniform(14.0, 18.0)),
            "z0": float(rng.uniform(14.0, 18.0)),
            "angle_xy": float(rng.uniform(-0.12, 0.12)),
            "angle_xz": float(rng.uniform(-0.12, 0.12)),
            "amp": float(rng.uniform(1.20, 1.35)),
            "sigma_par": 3.0,
            "sigma_perp": 3.4,
            "k_wave": 0.42,
            "gamma_grid": [0.02, 0.50, 2.50, 8.00, 20.00],
            "eta_k": 0.25,
            "dt": 0.030,
            "n_steps": 60,
        })
    return out


def build_gate3_het_3d_worlds(split: str) -> List[Dict[str, Any]]:
    """Heterogeneous 3D 64^3 worlds: oblique 3D slabs (Snell+Fresnel) & 3D spherical acoustic lenses."""
    base = _base_offset(split) + 300
    n_slab = 6 if split == "dev" else 8
    n_lens = 6 if split == "dev" else 8
    out: List[Dict[str, Any]] = []
    # 3A: Oblique 3D slabs (interface_x = 34 straddles L1 blocks x in [32..35] & L2 [32..47]!)
    for i in range(n_slab):
        seed = base + i
        rng = rng_stream(seed, DOMAIN_WORLD_GEN)
        side_l = 64
        if_x = 34
        theta_inc = float(rng.uniform(0.36, 0.52))  # ~20.6 deg to 29.8 deg
        sign_y = 1.0 if (i % 2 == 0) else -1.0
        out.append({
            "world_id": f"g3_slab3d_{seed}",
            "gate": "gate3_het_3d",
            "subfamily": "oblique_slab",
            "split": split,
            "seed": seed,
            "side_l": side_l,
            "medium_kind": "slab",
            "r_fast": 22.0,
            "r_slow": 7.5,
            "interface_x": if_x,
            "x0": float(rng.uniform(23.5, 25.0)),
            "y0": float(32.0 - sign_y * rng.uniform(5.5, 7.0)),
            "z0": float(rng.uniform(30.0, 34.0)),
            "theta_inc": sign_y * theta_inc,
            "amp": float(rng.uniform(1.20, 1.35)),
            "sigma_par": 3.6,
            "sigma_perp": 6.0,
            "sigma_z": 5.4,
            "k_wave": float(rng.uniform(0.26, 0.30)),
            "gamma": 0.012,
            "eta_k": 0.35,
            "dt": 0.050,
            "n_steps": 124,
        })
    # 3B: 3D spherical high-index focusing ball lenses (n = 1.465 -> crisp STRICTLY EXTERIOR 3D focal spot!)
    for j in range(n_lens):
        seed = base + 50 + j
        rng = rng_stream(seed, DOMAIN_WORLD_GEN)
        side_l = 64
        lens_r = float(rng.uniform(8.8, 9.6))
        lens_cx = 29.0
        lens_cy = float(rng.uniform(31.0, 33.0))
        lens_cz = float(rng.uniform(31.0, 33.0))
        out.append({
            "world_id": f"g3_lens3d_{seed}",
            "gate": "gate3_het_3d",
            "subfamily": "spherical_lens",
            "split": split,
            "seed": seed,
            "side_l": side_l,
            "medium_kind": "spherical_lens",
            "r_fast": 22.0,
            "r_slow": 12.5,
            "lens_cx": lens_cx,
            "lens_cy": lens_cy,
            "lens_cz": lens_cz,
            "lens_r": lens_r,
            "x0": 16.0,
            "y0": lens_cy,
            "z0": lens_cz,
            "amp": float(rng.uniform(0.90, 1.05)),
            "sigma_par": 3.0,
            "sigma_perp": 9.2,
            "k_wave": float(rng.uniform(0.50, 0.56)),
            "gamma": 0.010,
            "eta_k": 0.45,
            "dt": 0.050,
            "n_steps": 244,
            "focus_window_steps": [204, 212, 220, 228, 236, 244],
        })
    return out


def build_gate4_seam_and_horizon_worlds(split: str) -> List[Dict[str, Any]]:
    """3D frustrated seam tearing vs pure-gauge decoy healing + 3D nonlocal locality horizon."""
    base = _base_offset(split) + 400
    n_seam = 6 if split == "dev" else 8
    n_hor = 2 if split == "dev" else 4
    out: List[Dict[str, Any]] = []
    # 4A: 3D interior frustrated fault vs smooth pure-gauge decoy
    for i in range(n_seam):
        seed = base + i
        rng = rng_stream(seed, DOMAIN_WORLD_GEN)
        side_l = 32
        fx = int(rng.integers(12, 19))
        fy0 = int(rng.integers(10, 15))
        fz0 = int(rng.integers(10, 15))
        out.append({
            "world_id": f"g4_seam3d_{seed}",
            "gate": "gate4_seam_horizon",
            "subfamily": "seam_vs_decoy",
            "split": split,
            "seed": seed,
            "side_l": side_l,
            "r_eff": 6.5,  # sharp 4/r = 0.615 survival wall -> clean tearing (<0.05) & fast pure-gauge healing (>0.95)!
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
            "n_steps": 220,
        })
    # 4B: 3D nonlocal rewiring locality horizon
    for j in range(n_hor):
        seed = base + 50 + j
        rng = rng_stream(seed, DOMAIN_WORLD_GEN)
        out.append({
            "world_id": f"g4_horizon3d_{seed}",
            "gate": "gate4_seam_horizon",
            "subfamily": "locality_horizon",
            "split": split,
            "seed": seed,
            "side_l": 32,
            "r_eff": 14.5,
            "p_rewire_grid": [0.0, 0.05, 0.20, 0.50, 1.0],
            "x0": float(rng.uniform(11.0, 13.0)),
            "y0": float(rng.uniform(14.0, 18.0)),
            "z0": float(rng.uniform(14.0, 18.0)),
            "amp": 1.30,
            "sigma": 3.0,
            "k_wave": 0.42,
            "gamma": 0.05,
            "eta_k": 0.30,
            "dt": 0.040,
            "n_steps": 40,
        })
    return out


def build_all_worlds(split: str) -> Dict[str, List[Dict[str, Any]]]:
    return {
        "gate1_ode": build_gate1_ode_worlds(split),
        "gate2_uniform_3d": build_gate2_uniform_3d_worlds(split),
        "gate3_het_3d": build_gate3_het_3d_worlds(split),
        "gate4_seam_horizon": build_gate4_seam_and_horizon_worlds(split),
    }


def verify_split_disjointness() -> Dict[str, Any]:
    dev_all = build_all_worlds("dev")
    sealed_all = build_all_worlds("sealed")
    dev_seeds = [int(w["seed"]) for g in dev_all.values() for w in g]
    sealed_seeds = [int(w["seed"]) for g in sealed_all.values() for w in g]
    if len(dev_seeds) != len(set(dev_seeds)):
        raise RuntimeError("Duplicate DEV seeds!")
    if len(sealed_seeds) != len(set(sealed_seeds)):
        raise RuntimeError("Duplicate SEALED seeds!")
    if any(not (DEV_SEED_LO <= s <= DEV_SEED_HI) for s in dev_seeds):
        raise RuntimeError("DEV seed out of bounds!")
    if any(not (SEALED_SEED_LO <= s <= SEALED_SEED_HI) for s in sealed_seeds):
        raise RuntimeError("SEALED seed out of bounds!")
    overlap = set(dev_seeds).intersection(sealed_seeds)
    if overlap:
        raise RuntimeError(f"DEV/SEALED overlap: {sorted(overlap)}")
    return {
        "dev_count": len(dev_seeds),
        "sealed_count": len(sealed_seeds),
        "dev_min": min(dev_seeds),
        "dev_max": max(dev_seeds),
        "sealed_min": min(sealed_seeds),
        "sealed_max": max(sealed_seeds),
        "overlap_count": 0,
    }
