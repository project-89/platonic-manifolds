"""Strict seed-disjoint DEV vs CONFIRMATORY world registries for Experiment R-J18."""
from __future__ import annotations

from typing import Any, Dict, List, Tuple

# Gate 1 seeds (strictly disjoint across DEV 100k, retired v1 500k, and fresh CONFIRM 600k!)
SPOT_DEV_SEED = 100001
SPOT_CONFIRM_SEED = 600001

ODE_DEV_SEEDS: Tuple[Tuple[int, int], ...] = (
    (12, 100101),
    (18, 100102),
    (24, 100103),
)
ODE_CONFIRM_SEEDS: Tuple[Tuple[int, int], ...] = (
    (12, 600101),
    (18, 600102),
    (24, 600103),
)

# Permanently retired v1 seed range (used in pre-v0-fix archive 1f5d1bdd; never reused)
RETIRED_V1_SEED_MIN = 500000
RETIRED_V1_SEED_MAX = 599999

# Gate 2: Large emergent living 2D spanning sheets (K0=1.0*K* seam vs K0=0.35..0.45*K* pure-gauge decoy)
G2_DEV_CONFIG: Tuple[Tuple[int, int], ...] = (
    (16, 4),
    (32, 4),
    (64, 4),
)
G2_CONFIRM_CONFIG: Tuple[Tuple[int, int], ...] = (
    (32, 6),
    (64, 6),
    (128, 6),
    (256, 6),
)

# Number of preregistered independent noise draws per Gate 2 world (separates physical SNR from MC jitter)
G2_NOISE_DRAWS = 25

# Gate 3A: Competing-tile double-dissociation 3-level exact 2D square-lattice zoom
# (L, ell, n_worlds)
G3A_DEV_CONFIG: Tuple[int, int, int] = (64, 8, 8)
G3A_CONFIRM_CONFIG: Tuple[int, int, int] = (128, 16, 16)

# Gate 3B: Global multi-tile 2D Schur/DtN eigenvalue preservation
# (L, M_cols, n_worlds)
G3B_DEV_CONFIG: Tuple[int, int, int] = (32, 8, 4)
G3B_CONFIRM_CONFIG: Tuple[int, int, int] = (64, 8, 8)

# Gate 4A: Emergent conformal 2D crack-length law on open LxL sheets
G4A_DEV_L = 64
G4A_DEV_ELLS: Tuple[int, ...] = (4, 8, 16, 32)
G4A_DEV_REPS = 2

G4A_CONFIRM_L = 128
G4A_CONFIRM_ELLS: Tuple[int, ...] = (4, 8, 16, 32, 64)
G4A_CONFIRM_REPS = 4

# Gate 4B: 2D Weyl shortcut screening collapse on emergent severed living cylinders
G4B_DEV_LS: Tuple[int, ...] = (16, 32)
G4B_DEV_REPS = 2

G4B_CONFIRM_LS: Tuple[int, ...] = (32, 64, 128)
G4B_CONFIRM_REPS = 3

G4B_U_GRID: Tuple[float, ...] = (0.5, 1.0, 2.0, 4.0, 6.0)
G4B_INTERIOR_U: Tuple[float, ...] = (1.0, 2.0, 4.0)


def get_tasks(smoke: bool) -> List[Dict[str, Any]]:
    tasks: List[Dict[str, Any]] = []
    base = 110000 if smoke else 610000

    # Gate 2 tasks
    g2_cfg = G2_DEV_CONFIG if smoke else G2_CONFIRM_CONFIG
    s = base
    for L, n in g2_cfg:
        for k in range(n):
            tasks.append({"gate": "G2", "L": L, "rep": k, "seed": s})
            s += 1

    # Gate 3A tasks
    L3a, ell3a, n3a = G3A_DEV_CONFIG if smoke else G3A_CONFIRM_CONFIG
    s = (120000 if smoke else 620000)
    for k in range(n3a):
        tasks.append({"gate": "G3A", "L": L3a, "ell": ell3a, "rep": k, "seed": s})
        s += 1

    # Gate 3B tasks
    L3b, M3b, n3b = G3B_DEV_CONFIG if smoke else G3B_CONFIRM_CONFIG
    s = (130000 if smoke else 630000)
    for k in range(n3b):
        tasks.append({"gate": "G3B", "L": L3b, "M": M3b, "rep": k, "seed": s})
        s += 1

    # Gate 4A tasks
    L4a = G4A_DEV_L if smoke else G4A_CONFIRM_L
    ells4a = G4A_DEV_ELLS if smoke else G4A_CONFIRM_ELLS
    reps4a = G4A_DEV_REPS if smoke else G4A_CONFIRM_REPS
    s = (140000 if smoke else 640000)
    for ell in ells4a:
        for k in range(reps4a):
            tasks.append({"gate": "G4A", "L": L4a, "ell": ell, "rep": k, "seed": s})
            s += 1

    # Gate 4B tasks
    ls4b = G4B_DEV_LS if smoke else G4B_CONFIRM_LS
    reps4b = G4B_DEV_REPS if smoke else G4B_CONFIRM_REPS
    s = (150000 if smoke else 650000)
    for L in ls4b:
        for k in range(reps4b):
            tasks.append({"gate": "G4B", "L": L, "rep": k, "seed": s})
            s += 1

    return tasks


def assert_disjoint_splits() -> None:
    dev_tasks = get_tasks(smoke=True)
    cfm_tasks = get_tasks(smoke=False)
    dev_seeds = (
        {SPOT_DEV_SEED}
        | {sd for _, sd in ODE_DEV_SEEDS}
        | {t["seed"] for t in dev_tasks}
    )
    cfm_seeds = (
        {SPOT_CONFIRM_SEED}
        | {sd for _, sd in ODE_CONFIRM_SEEDS}
        | {t["seed"] for t in cfm_tasks}
    )
    if len(dev_seeds) != 1 + len(ODE_DEV_SEEDS) + len(dev_tasks):
        raise ValueError("Duplicate DEV seeds detected.")
    if len(cfm_seeds) != 1 + len(ODE_CONFIRM_SEEDS) + len(cfm_tasks):
        raise ValueError("Duplicate CONFIRM seeds detected.")
    overlap = dev_seeds & cfm_seeds
    if overlap:
        raise ValueError(f"DEV/CONFIRM seed overlap: {sorted(overlap)[:10]}")
    retired_hit = [sd for sd in (dev_seeds | cfm_seeds) if RETIRED_V1_SEED_MIN <= sd <= RETIRED_V1_SEED_MAX]
    if retired_hit:
        raise ValueError(f"Retired v1 seed reused: {sorted(retired_hit)[:10]}")
