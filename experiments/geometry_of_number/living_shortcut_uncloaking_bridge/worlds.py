"""Deterministic world schedules and strict DEV / CONFIRM split sealing for Experiment R-J19.

All DEV seeds live strictly in [710_000, 749_999].
All CONFIRM seeds live strictly in [750_000, 799_999].
Zero overlap between DEV and CONFIRM seeds, and strictly disjoint from R-J17/R-J18 seed blocks.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Tuple

# Gate 1 seeds
SPOT_DEV_SEED = 710_001
SPOT_CONFIRM_SEED = 750_001

ODE_DEV_SEEDS: Tuple[Tuple[str, int, int], ...] = (
    ("2d_weyl", 16, 710_101),
    ("scrambled", 64, 710_102),
)
ODE_CONFIRM_SEEDS: Tuple[Tuple[str, int, int], ...] = (
    ("2d_weyl", 16, 750_101),
    ("2d_weyl", 16, 750_102),
    ("scrambled", 64, 750_103),
    ("scrambled", 64, 750_104),
)

# Canonical sweeps
G2A_L_GRID: Tuple[int, ...] = (32, 64, 128)
G2A_DEG_GRID: Tuple[float, ...] = (0.004, 0.04, 0.25, 0.45, 0.75, 1.05, 1.40, 2.00)
G2A_SUBCRIT_DEGS: Tuple[float, ...] = (0.04, 0.25, 0.45)
G2A_SUPERCRIT_DEGS: Tuple[float, ...] = (1.40, 2.00)
G2A_FROZEN_NE_GRID: Tuple[int, ...] = (1, 2, 4, 8, 16)

G2B_CAUSAL_DEG: float = 0.40
G2B_CAUSAL_MODES: Tuple[str, ...] = ("in_phase", "subcrit_decoy", "supercrit_living")
G2B_RATIO_GRID: Tuple[float, ...] = (1.5, 2.0, 3.0, 4.0)
G2B_SWEEP_DEGS: Tuple[float, ...] = (0.35, 0.55, 0.75, 1.00, 1.35, 1.75, 2.25, 2.80)

G3_N_GRID: Tuple[int, ...] = (256, 512)
G3_D_AVG: float = 12.0
G3_REGIMES: Tuple[Tuple[str, float, float, str], ...] = (
    ("mod_low", 0.25, 2.5, "fiedler"),
    ("mod_low_rand_init", 0.25, 2.5, "random_balanced"),
    ("mod_low_subcrit", 0.25, 0.45, "fiedler"),
    ("mod_wall", 1.50, 2.5, "fiedler"),
    ("er_null", 6.00, 2.5, "fiedler"),
)

# Gate 4A: (label, ell, T, eta_K, eta_th) — compares exact R-J18 slow-bond T=65 baseline vs unified R-J19 rates (1.0/0.5, T=80)
G4A_ELL_SPECS: Tuple[Tuple[str, int, float, float, float], ...] = (
    ("ell16_unified", 16, 80.0, 1.0, 0.5),
    ("ell32_unified", 32, 80.0, 1.0, 0.5),
    ("ell64_rj18_short", 64, 65.0, 0.5, 4.0),
    ("ell64_unified", 64, 80.0, 1.0, 0.5),
)

G4B_L_GRID: Tuple[int, ...] = (32, 64, 128)
G4B_NOISE_DRAWS_DEV: int = 10
G4B_NOISE_DRAWS_CONFIRM: int = 16
G4B_COARSE_DRAWS: int = 200

G4C_L_GRID: Tuple[int, ...] = (32, 64, 128)
G4C_U_GRID: Tuple[float, ...] = (0.5, 1.0, 2.0, 4.0, 6.0)


@dataclass(frozen=True)
class TaskSpec:
    gate: str
    world_id: str
    seed: int
    params: Dict[str, object]


def _build_tasks(smoke: bool) -> List[TaskSpec]:
    base = 711_000 if smoke else 751_000
    tasks: List[TaskSpec] = []
    idx = 0

    def next_seed() -> int:
        nonlocal idx
        idx += 1
        return base + idx

    # Gate 2A: Multi-scale living vs frozen Weyl-shortcut uncloaking (zero gauge A=0, unpinned, K(0)=K*)
    n_g2a = 2 if smoke else 6
    for L in G2A_L_GRID:
        for deg in G2A_DEG_GRID:
            for rep in range(n_g2a):
                sd = next_seed()
                tasks.append(
                    TaskSpec(
                        gate="gate2a",
                        world_id=f"g2a_L{L}_d{deg:.3f}_r{rep}",
                        seed=sd,
                        params={"L": L, "deg": deg, "rep": rep},
                    )
                )

    # Gate 2A-2: Empirical frozen-shortcut cloaking crossing sweep (n_e in {1, 2, 4, 8, 16})
    n_g2a_frz = 4 if smoke else 6
    for L in G2A_L_GRID:
        for rep in range(n_g2a_frz):
            sd = next_seed()
            tasks.append(
                TaskSpec(
                    gate="gate2a_frozen_cross",
                    world_id=f"g2a_frz_L{L}_r{rep}",
                    seed=sd,
                    params={"L": L, "ne_grid": G2A_FROZEN_NE_GRID, "rep": rep},
                )
            )

    # Gate 2B-1: Causal controls at L=64, deg=0.40
    n_g2b_c = 2 if smoke else 6
    for mode in G2B_CAUSAL_MODES:
        for rep in range(n_g2b_c):
            sd = next_seed()
            tasks.append(
                TaskSpec(
                    gate="gate2b_causal",
                    world_id=f"g2b_c_{mode}_r{rep}",
                    seed=sd,
                    params={"L": 64, "deg": G2B_CAUSAL_DEG, "mode": mode, "rep": rep},
                )
            )

    # Gate 2B-2: Timescale-ratio sweep at L=64
    n_g2b_s = 2 if smoke else 4
    for ratio in G2B_RATIO_GRID:
        for rep in range(n_g2b_s):
            sd = next_seed()
            tasks.append(
                TaskSpec(
                    gate="gate2b_ratio",
                    world_id=f"g2b_ratio_{ratio:.1f}_r{rep}",
                    seed=sd,
                    params={"L": 64, "ratio": ratio, "degs": G2B_SWEEP_DEGS, "rep": rep},
                )
            )

    # Gate 3: Label-free living amplification & self-verification of a spectral cut in scrambled graphs
    n_g3 = 5 if smoke else 12
    for N in G3_N_GRID:
        for reg_name, d_out, delta_phi, init_mode in G3_REGIMES:
            for rep in range(n_g3):
                sd = next_seed()
                tasks.append(
                    TaskSpec(
                        gate="gate3",
                        world_id=f"g3_N{N}_{reg_name}_r{rep}",
                        seed=sd,
                        params={
                            "N": N,
                            "regime": reg_name,
                            "d_avg": G3_D_AVG,
                            "d_out": d_out,
                            "delta_phi": delta_phi,
                            "init_mode": init_mode,
                            "rep": rep,
                        },
                    )
                )

    # Gate 4A: Complete tearing of open-sheet emergent slits on 128x128
    n_g4a = 2 if smoke else 4
    for rep in range(n_g4a):
        # Paired base seed for ell64_rj18_short vs ell64_unified so horizon/timescale comparison is paired world-for-world
        pair_seed = next_seed()
        for label, ell, T_horizon, eta_K, eta_th in G4A_ELL_SPECS:
            sd = pair_seed if label.startswith("ell64_") else next_seed()
            tasks.append(
                TaskSpec(
                    gate="gate4a",
                    world_id=f"g4a_{label}_r{rep}",
                    seed=sd,
                    params={
                        "L": 128,
                        "label": label,
                        "ell": ell,
                        "T": T_horizon,
                        "eta_K": eta_K,
                        "eta_th": eta_th,
                        "rep": rep,
                    },
                )
            )

    # Gate 4B: Three-regime noise-model phase map (coarse readout vs additive per-bond vs multiplicative per-bond)
    n_g4b = 2 if smoke else 6
    n_draws = G4B_NOISE_DRAWS_DEV if smoke else G4B_NOISE_DRAWS_CONFIRM
    for L in G4B_L_GRID:
        for rep in range(n_g4b):
            sd = next_seed()
            tasks.append(
                TaskSpec(
                    gate="gate4b",
                    world_id=f"g4b_L{L}_r{rep}",
                    seed=sd,
                    params={"L": L, "n_draws": n_draws, "rep": rep},
                )
            )

    # Gate 4C: High-sample 2D frozen Weyl screening collapse stability
    n_g4c = 4 if smoke else 16
    for L in G4C_L_GRID:
        for rep in range(n_g4c):
            sd = next_seed()
            tasks.append(
                TaskSpec(
                    gate="gate4c",
                    world_id=f"g4c_L{L}_r{rep}",
                    seed=sd,
                    params={"L": L, "u_grid": G4C_U_GRID, "rep": rep},
                )
            )

    return tasks


def get_tasks(smoke: bool) -> List[TaskSpec]:
    return _build_tasks(smoke=smoke)


def assert_disjoint_splits() -> Dict[str, int]:
    dev_tasks = _build_tasks(smoke=True)
    conf_tasks = _build_tasks(smoke=False)

    dev_seeds = {SPOT_DEV_SEED, *(s for _, _, s in ODE_DEV_SEEDS), *(t.seed for t in dev_tasks)}
    conf_seeds = {SPOT_CONFIRM_SEED, *(s for _, _, s in ODE_CONFIRM_SEEDS), *(t.seed for t in conf_tasks)}

    if any(not (710_000 <= s <= 719_999) for s in dev_seeds):
        raise ValueError("DEV primary seed out of [710_000, 719_999] range (derived seeds +30k stay <= 749_999)")
    if any(not (750_000 <= s <= 759_999) for s in conf_seeds):
        raise ValueError("CONFIRM primary seed out of [750_000, 759_999] range (derived seeds +30k stay <= 799_999)")
    overlap = dev_seeds.intersection(conf_seeds)
    if overlap:
        raise ValueError(f"DEV/CONFIRM seed overlap detected: {sorted(overlap)[:5]}")

    dev_ids = [t.world_id for t in dev_tasks]
    conf_ids = [t.world_id for t in conf_tasks]
    if len(dev_ids) != len(set(dev_ids)):
        raise ValueError("Duplicate world_id in DEV tasks")
    if len(conf_ids) != len(set(conf_ids)):
        raise ValueError("Duplicate world_id in CONFIRM tasks")

    return {
        "dev_task_count": len(dev_tasks),
        "confirm_task_count": len(conf_tasks),
        "dev_unique_seeds": len(dev_seeds),
        "confirm_unique_seeds": len(conf_seeds),
    }
