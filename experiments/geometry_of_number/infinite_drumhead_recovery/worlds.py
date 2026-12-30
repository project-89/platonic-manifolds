"""Deterministic, strictly disjoint DEV (--smoke) and CONFIRMATORY splits for Experiment R-J17."""
from __future__ import annotations

from typing import Dict, List, Tuple

# Gate 1: Autonomous coupled living (theta, K) + J+M metriplectic ODE scales (strictly disjoint)
ODE_DEV_SEEDS: Tuple[Tuple[int, int], ...] = (
    (10, 230001),
    (18, 230002),
    (26, 230003),
)
ODE_CONFIRM_SEEDS: Tuple[Tuple[int, int], ...] = (
    (12, 231001),
    (24, 231002),
    (36, 231003),
)

# Gate 2: 2D Living Drumhead scale-invariant emergence & pure-gauge decoy rejection
# DEV uses b in {4, 8, 12} (4 worlds/band = 12 worlds); CONFIRMATORY uses b in {6, 12, 24} (12 worlds/band = 36 worlds)
# Note: seeds are strictly disjoint across DEV (230101..230112) and CONFIRMATORY (231101..231136).
G2_DEV_BANDS: Tuple[Tuple[int, int, int], ...] = (
    (4, 230101, 4),
    (8, 230105, 4),
    (12, 230109, 4),
)
G2_CONFIRM_BANDS: Tuple[Tuple[int, int, int], ...] = (
    (6, 231101, 12),
    (12, 231113, 12),
    (24, 231125, 12),
)

# Gate 3A-1D: Million-site hierarchical living Kirchhoff tree (M = 16 fixed coarse roots, N = M * 2^depth)
G3A1D_DEV_BANDS: Tuple[Tuple[int, int, int], ...] = (
    (4, 230201, 6),
    (8, 230207, 6),
    (12, 230213, 6),
)
G3A1D_CONFIRM_BANDS: Tuple[Tuple[int, int, int], ...] = (
    (4, 231201, 16),
    (7, 231217, 16),
    (10, 231233, 16),
    (13, 231249, 16),
    (16, 231265, 16),
)

# Gate 3A-2D: 2D living quadtree recovery (M = 4x4 = 16 coarse roots, L = 4 * 2^depth)
G3A2D_DEV_BANDS: Tuple[Tuple[int, int, int], ...] = (
    (2, 230301, 4),
    (3, 230305, 4),
)
G3A2D_CONFIRM_BANDS: Tuple[Tuple[int, int, int], ...] = (
    (3, 231301, 12),
    (4, 231313, 12),
    (5, 231325, 12),
    (6, 231337, 12),
)

# Gate 3B: Strict zero-leakage Aharonov-Bohm Feshbach-Schur M=8 port spectroscopy
G3B_DEV_SPEC: Tuple[int, int, int, int] = (96, 8, 230401, 8)
G3B_CONFIRM_SPEC: Tuple[int, int, int, int] = (144, 8, 231401, 16)

# Gate 4A: Universal nonlocal screening-length collapse law xi(alpha) across power-of-2 N (coprime to 3, 5)
G4A_DEV_BANDS: Tuple[Tuple[int, int, int, int], ...] = (
    (8, 8, 230501, 4),
    (8, 16, 230505, 4),
)
G4A_CONFIRM_BANDS: Tuple[Tuple[int, int, int, int], ...] = (
    (16, 8, 231501, 6),
    (16, 16, 231507, 6),
    (16, 32, 231513, 6),
)

# Gate 4B: Direct R-J16 Weyl ring Feshbach-Schur boundary bridge (disjoint composite & prime clocks)
# Every composite satisfies B = (M-1)//2 < min(p1, p2) (R-J16 Theorem 6 strict Nyquist condition):
# DEV: M=15 (B=7 < 11), clocks 143..211; CONFIRMATORY: M=25 (B=12 < 13), clocks 299..563.
G4B_DEV_CLOCKS: Tuple[Tuple[int, str, Tuple[int, ...], int], ...] = (
    (143, "composite", (11, 13), 230601),
    (187, "composite", (11, 17), 230602),
    (209, "composite", (11, 19), 230603),
    (149, "prime", (149,), 230604),
    (191, "prime", (191,), 230605),
    (211, "prime", (211,), 230606),
)
G4B_CONFIRM_CLOCKS: Tuple[Tuple[int, str, Tuple[int, ...], int], ...] = (
    (299, "composite", (13, 23), 231601),
    (323, "composite", (17, 19), 231602),
    (377, "composite", (13, 29), 231603),
    (391, "composite", (17, 23), 231604),
    (403, "composite", (13, 31), 231605),
    (493, "composite", (17, 29), 231606),
    (527, "composite", (17, 31), 231607),
    (551, "composite", (19, 29), 231608),
    (307, "prime", (307,), 231609),
    (331, "prime", (331,), 231610),
    (379, "prime", (379,), 231611),
    (397, "prime", (397,), 231612),
    (409, "prime", (409,), 231613),
    (499, "prime", (499,), 231614),
    (541, "prime", (541,), 231615),
    (563, "prime", (563,), 231616),
)


def _all_seeds(smoke: bool) -> List[int]:
    seeds: List[int] = []
    for _, sd in (ODE_DEV_SEEDS if smoke else ODE_CONFIRM_SEEDS):
        seeds.append(sd)
    for _, s0, n in (G2_DEV_BANDS if smoke else G2_CONFIRM_BANDS):
        seeds.extend(range(s0, s0 + n))
    for _, s0, n in (G3A1D_DEV_BANDS if smoke else G3A1D_CONFIRM_BANDS):
        seeds.extend(range(s0, s0 + n))
    for _, s0, n in (G3A2D_DEV_BANDS if smoke else G3A2D_CONFIRM_BANDS):
        seeds.extend(range(s0, s0 + n))
    _, _, s0, n = G3B_DEV_SPEC if smoke else G3B_CONFIRM_SPEC
    seeds.extend(range(s0, s0 + n))
    for _, _, s0, n in (G4A_DEV_BANDS if smoke else G4A_CONFIRM_BANDS):
        seeds.extend(range(s0, s0 + n))
    for _, _, _, sd in (G4B_DEV_CLOCKS if smoke else G4B_CONFIRM_CLOCKS):
        seeds.append(sd)
    return seeds


def assert_disjoint_splits() -> None:
    dev_s = _all_seeds(smoke=True)
    conf_s = _all_seeds(smoke=False)
    if len(dev_s) != len(set(dev_s)):
        raise ValueError("Duplicate seed inside DEV split.")
    if len(conf_s) != len(set(conf_s)):
        raise ValueError("Duplicate seed inside CONFIRMATORY split.")
    overlap = set(dev_s) & set(conf_s)
    if overlap:
        raise ValueError(f"DEV/CONFIRMATORY seed overlap: {sorted(overlap)}")
    dev_clocks = {c[0] for c in G4B_DEV_CLOCKS}
    conf_clocks = {c[0] for c in G4B_CONFIRM_CLOCKS}
    if dev_clocks & conf_clocks:
        raise ValueError(f"DEV/CONFIRMATORY G4B clock overlap: {sorted(dev_clocks & conf_clocks)}")
    # Verify exact factorizations for G4B clocks
    for n, kind, fac, _ in G4B_DEV_CLOCKS + G4B_CONFIRM_CLOCKS:
        prod = 1
        for f in fac:
            prod *= f
        if prod != n:
            raise ValueError(f"Bad factorization for {n}: {fac}")
        if kind == "composite" and len(fac) != 2:
            raise ValueError(f"Expected semiprime for {n}: {fac}")
        if kind == "prime" and len(fac) != 1:
            raise ValueError(f"Expected prime for {n}: {fac}")


def get_tasks(smoke: bool) -> List[Dict[str, object]]:
    """Build deterministic list of independent evaluation tasks across Gates 2-4."""
    assert_disjoint_splits()
    tasks: List[Dict[str, object]] = []
    for b, s0, n in (G2_DEV_BANDS if smoke else G2_CONFIRM_BANDS):
        for k in range(n):
            tasks.append({"gate": "G2", "b": b, "seed": s0 + k, "smoke": smoke})
    for depth, s0, n in (G3A1D_DEV_BANDS if smoke else G3A1D_CONFIRM_BANDS):
        for k in range(n):
            tasks.append({"gate": "G3A_1D", "depth": depth, "M": 16, "seed": s0 + k, "smoke": smoke})
    for depth, s0, n in (G3A2D_DEV_BANDS if smoke else G3A2D_CONFIRM_BANDS):
        for k in range(n):
            tasks.append({"gate": "G3A_2D", "depth": depth, "m_side": 4, "seed": s0 + k, "smoke": smoke})
    n_ring, m_port, s0, n = G3B_DEV_SPEC if smoke else G3B_CONFIRM_SPEC
    for k in range(n):
        tasks.append({"gate": "G3B", "N": n_ring, "M": m_port, "seed": s0 + k, "smoke": smoke})
    for m_blk, b, s0, n in (G4A_DEV_BANDS if smoke else G4A_CONFIRM_BANDS):
        for k in range(n):
            tasks.append({"gate": "G4A", "M": m_blk, "b": b, "seed": s0 + k, "smoke": smoke})
    m_f = 15 if smoke else 25
    for n_clk, kind, fac, sd in (G4B_DEV_CLOCKS if smoke else G4B_CONFIRM_CLOCKS):
        tasks.append({"gate": "G4B", "N": n_clk, "kind": kind, "factors": list(fac), "M": m_f, "seed": sd, "smoke": smoke})
    return tasks
