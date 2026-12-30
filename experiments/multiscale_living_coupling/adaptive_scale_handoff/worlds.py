"""Strictly disjoint DEV vs. SEALED world specifications for Experiment MS-1 (adaptive_scale_handoff).

Seed ranges are dedicated exclusively to MS-1 (multi-scale living coupling):
  - DEV_SMOKE:      3100001..3100999
  - SEALED_CONFIRM: 3200001..3200999
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Tuple


@dataclass(frozen=True)
class Gate1OdeSpec:
    world_id: str
    seed: int
    side_l: int  # L x L periodic 2D living U(1) lattice


@dataclass(frozen=True)
class Gate2ScrambledSpec:
    world_id: str
    seed: int
    grid_blocks: int       # M_side x M_side domains (4 x 4 = 16 domains)
    block_size: int        # b x b fine sites per domain (3 x 3 = 9, N = 144)
    adversarial_frac: float
    wave_kx: int
    wave_ky: int


@dataclass(frozen=True)
class Gate3DefectSpec:
    world_id: str
    seed: int
    regime: str            # "vortex_pair" or "domain_wall"
    side_l: int            # L x L periodic lattice (32 x 32 -> 1024 sites)
    block_size: int        # b = 4 -> 8 x 8 = 64 coarse meta-oscillators
    init_offset_x: float   # randomized start position (in fine coordinates)
    init_offset_y: float
    drive_sign: int        # +1 or -1 driving direction


@dataclass(frozen=True)
class Gate4RewireSpec:
    world_id: str
    seed: int
    side_l: int            # 24 x 24 = 576 fine sites
    block_size: int        # b = 4 -> 6 x 6 = 36 coarse blocks
    rewire_probs: Tuple[float, ...]


REWIRING_GRID: Tuple[float, ...] = (0.00, 0.03, 0.10, 0.25, 0.60, 1.00)


def get_split_specs(split: str) -> Dict[str, object]:
    """Return strictly disjoint world specifications for DEV_SMOKE or SEALED_CONFIRM."""
    if split not in ("DEV_SMOKE", "SEALED_CONFIRM"):
        raise ValueError(f"Unsupported split: {split!r}")

    is_confirm = split == "SEALED_CONFIRM"
    base = 3200000 if is_confirm else 3100000

    # Gate 1: 3 autonomous living lattice scales (N = 16, 36, 64)
    g1_ode: List[Gate1OdeSpec] = [
        Gate1OdeSpec(world_id=f"{split}_g1_L4", seed=base + 1, side_l=4),
        Gate1OdeSpec(world_id=f"{split}_g1_L6", seed=base + 2, side_l=6),
        Gate1OdeSpec(world_id=f"{split}_g1_L8", seed=base + 3, side_l=8),
    ]

    # Gate 2: Coordinate-scrambled modular 2D physical lattices + 25% adversarial cross-links
    n_g2 = 24 if is_confirm else 8
    g2_worlds: List[Gate2ScrambledSpec] = []
    for idx in range(n_g2):
        # Diverse slow-mode wavevectors (non-zero fundamental & diagonal modes)
        kx = 1 if (idx % 3 != 2) else 0
        ky = 1 if (idx % 3 != 0) else 0
        g2_worlds.append(
            Gate2ScrambledSpec(
                world_id=f"{split}_g2_w{idx:02d}",
                seed=base + 101 + idx,
                grid_blocks=4,
                block_size=3,
                adversarial_frac=0.25,
                wave_kx=kx,
                wave_ky=ky,
            )
        )

    # Gate 3: Live bidirectional moving topological defects & propagating domain walls
    n_vortex = 12 if is_confirm else 4
    n_wall = 12 if is_confirm else 4
    g3_worlds: List[Gate3DefectSpec] = []
    for idx in range(n_vortex):
        # Place vortex-antivortex pair with varied starting columns & vertical offsets
        # so defects cross multiple 4x4 coarse block boundaries cleanly
        ox = 5.5 + (idx % 4) * 2.0
        oy = 7.5 + (idx % 3) * 2.0
        dsign = 1 if (idx % 2 == 0) else -1
        g3_worlds.append(
            Gate3DefectSpec(
                world_id=f"{split}_g3_vortex_w{idx:02d}",
                seed=base + 201 + idx,
                regime="vortex_pair",
                side_l=32,
                block_size=4,
                init_offset_x=ox,
                init_offset_y=oy,
                drive_sign=dsign,
            )
        )
    for idx in range(n_wall):
        ox = 5.5 + (idx % 4) * 1.5
        oy = 0.0
        dsign = 1 if (idx % 2 == 0) else -1
        g3_worlds.append(
            Gate3DefectSpec(
                world_id=f"{split}_g3_wall_w{idx:02d}",
                seed=base + 251 + idx,
                regime="domain_wall",
                side_l=32,
                block_size=4,
                init_offset_x=ox,
                init_offset_y=oy,
                drive_sign=dsign,
            )
        )

    # Gate 4: Locality-to-expander small-world rewiring sweep (6 rewiring levels per world)
    n_g4 = 18 if is_confirm else 8
    g4_worlds: List[Gate4RewireSpec] = [
        Gate4RewireSpec(
            world_id=f"{split}_g4_w{idx:02d}",
            seed=base + 301 + idx,
            side_l=24,
            block_size=4,
            rewire_probs=REWIRING_GRID,
        )
        for idx in range(n_g4)
    ]

    return {
        "split": split,
        "g1_ode": g1_ode,
        "g2_worlds": g2_worlds,
        "g3_worlds": g3_worlds,
        "g4_worlds": g4_worlds,
    }


def verify_split_disjointness() -> Dict[str, int]:
    """Assert 100% seed and world_id disjointness between DEV_SMOKE and SEALED_CONFIRM."""
    dev = get_split_specs("DEV_SMOKE")
    conf = get_split_specs("SEALED_CONFIRM")

    def _collect(bundle: Dict[str, object]) -> Tuple[set[int], set[str]]:
        seeds: set[int] = set()
        wids: set[str] = set()
        for key in ("g1_ode", "g2_worlds", "g3_worlds", "g4_worlds"):
            for item in bundle[key]:  # type: ignore[index]
                if item.seed in seeds:
                    raise AssertionError(f"Duplicate seed {item.seed} within split")
                if item.world_id in wids:
                    raise AssertionError(f"Duplicate world_id {item.world_id} within split")
                seeds.add(item.seed)
                wids.add(item.world_id)
        return seeds, wids

    dev_seeds, dev_wids = _collect(dev)
    conf_seeds, conf_wids = _collect(conf)
    if dev_seeds & conf_seeds:
        raise AssertionError(f"DEV/SEALED seed overlap: {sorted(dev_seeds & conf_seeds)}")
    if dev_wids & conf_wids:
        raise AssertionError(f"DEV/SEALED world_id overlap: {sorted(dev_wids & conf_wids)}")
    return {
        "dev_total_seeds": len(dev_seeds),
        "sealed_total_seeds": len(conf_seeds),
        "overlap": 0,
    }
