"""Deterministic, strictly seed-disjoint world & task builders for Experiment R-J21.

Split architecture (zero overlap, verified by structural invariant):
  - DEV (--smoke):       seeds in [910_000, 949_999] (smoke uses [920_000, 949_999])
  - SEALED_CONFIRMATORY: seeds in [950_000, 999_999]

All derived RNG streams stay deterministic and strictly inside their owning split range.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any
import numpy as np
from scipy.linalg import expm

DEV_SEED_LO = 910_000
DEV_SEED_HI = 949_999
CONF_SEED_LO = 950_000
CONF_SEED_HI = 999_999

# Unified locked physical operating parameters (zero rate switching, zero permanent floor)
R_EFF = 5.0
K_FLOOR = 1e-12
D_SO = 8
ETA_U = 8.0                     # Frame rate = 1.0 * D
ETA_K = 0.30                    # Slow-K adiabatic rate (uniform across Stage 1 & Stage 2)
DT_PROD = 0.025                 # Finer production step (2x finer than R-J20)
DT_FINE = 0.0125                # Sealed fine-step convergence audit
T_STAGE1 = 120.0                # Autonomous Stage-1 settling
T_STAGE2 = 180.0                # Autonomous post-pulse settling (total T = 300.0)
T_TOTAL = T_STAGE1 + T_STAGE2
BETA_PULSE = 0.35               # Blind uniform re-nucleation pulse K <- max(K, 0.35 * K*)

# Legacy R-J20 comparator parameters (for direct Gate 2A comparison at matched T = 300)
LEGACY_ETA_K = 0.60
LEGACY_DT = 0.05

# Buried manifold geometry constants (all N = 256 sites)
L_2D = 16                       # 16x16 NN+NNN cylinder (d_bulk=8, d_rim=5, G_hom = (48/15) K*)
N_SITES = L_2D * L_2D           # 256
LX_3D, LY_3D, LZ_3D = 8, 8, 4   # 8x8x4 bipartite 3D NN cubic (d_bulk=6, d_rim=5, G_hom = (32/7) K*)


@dataclass(frozen=True)
class WorldTask:
    gate: str
    subgate: str
    name: str
    seed: int
    params: dict[str, Any]


def rand_so_batch(rng: np.random.Generator, count: int, D: int) -> np.ndarray:
    """Draw `count` Haar-random SO(D) orthogonal matrices via sign-fixed QR."""
    G = rng.standard_normal((count, D, D))
    Q, R = np.linalg.qr(G)
    diag_sign = np.sign(np.diagonal(R, axis1=1, axis2=2))
    diag_sign[diag_sign == 0.0] = 1.0
    Q = Q * diag_sign[:, None, :]
    dets = np.linalg.det(Q)
    neg = dets < 0.0
    if np.any(neg):
        Q[neg, :, 0] *= -1.0
    return Q


def add_so_gauge_noise(rng: np.random.Generator, R_base: np.ndarray, sigma: float) -> np.ndarray:
    """Right-multiply each R_e by exp(sigma * Omega_e) with E[||Omega_e||_F^2] = D."""
    if sigma <= 0.0:
        return R_base.copy()
    M, D, _ = R_base.shape
    A = rng.standard_normal((M, D, D))
    Om = 0.5 * (A - np.swapaxes(A, 1, 2))
    Om *= np.sqrt(2.0 / (D - 1.0)) * sigma
    out = np.empty_like(R_base)
    for i in range(M):
        out[i] = R_base[i] @ expm(Om[i])
    return out


def _finalize_scrambled_graph(
    rng: np.random.Generator,
    N: int,
    src_list: list[int],
    dst_list: list[int],
    R_arr: np.ndarray,
    kind_arr: np.ndarray,
    pin_sets: dict[str, list[int]],
) -> dict[str, Any]:
    """Randomly permute all vertex IDs and sort edges lexicographically (zero coordinate leaks)."""
    perm = rng.permutation(N)
    inv_perm = np.empty(N, dtype=np.int64)
    inv_perm[perm] = np.arange(N)

    src = np.asarray(src_list, dtype=np.int64)
    dst = np.asarray(dst_list, dtype=np.int64)
    su = inv_perm[src]
    dv = inv_perm[dst]
    flip = su > dv
    R_f = R_arr.copy()
    R_f[flip] = np.swapaxes(R_arr[flip], 1, 2)
    src_f = np.where(flip, dv, su)
    dst_f = np.where(flip, su, dv)
    order = np.lexsort((dst_f, src_f))

    pins_out = {k: np.sort(inv_perm[np.asarray(v, dtype=np.int64)]) for k, v in pin_sets.items()}
    return {
        "N": N,
        "src": src_f[order],
        "dst": dst_f[order],
        "R": np.ascontiguousarray(R_f[order]),
        "kind": kind_arr[order],
        **pins_out,
    }


def build_buried_2d_nnn_cylinder(
    L: int,
    d_clutter: int,
    D: int,
    seed: int,
    has_seam: bool = True,
    pure_expander: bool = False,
    noise_sigma: float = 0.0,
) -> dict[str, Any]:
    """Build scrambled LxL periodic-y 2D NN+NNN cylinder buried in `d_clutter` Haar SO(D) clutter.

    Returns both rim pins (`rim_left`: x=0, `rim_right`: x=L-1, d_s=5) and interior pins
    (`int_left`: x=3, `int_right`: x=L-4, d_s=8), with `kind`: 0=sheet, 1=seam, 2=clutter.
    """
    rng = np.random.default_rng(seed)
    N = L * L
    g_true = rand_so_batch(rng, N, D)
    src_list: list[int] = []
    dst_list: list[int] = []
    R_list: list[np.ndarray] = []
    kind_list: list[int] = []

    if not pure_expander:
        x_seam = L // 2 - 1
        for y in range(L):
            for x in range(L - 1):
                for dy in (0, 1, -1):
                    yn = (y + dy) % L
                    u = y * L + x
                    v = yn * L + (x + 1)
                    src_list.append(u)
                    dst_list.append(v)
                    if has_seam and x == x_seam:
                        W_e = rand_so_batch(rng, 1, D)[0]
                        R_list.append(g_true[u] @ W_e @ g_true[v].T)
                        kind_list.append(1)
                    else:
                        R_list.append(g_true[u] @ g_true[v].T)
                        kind_list.append(0)
        for y in range(L):
            yn = (y + 1) % L
            for x in range(L):
                u = y * L + x
                v = yn * L + x
                if u > v:
                    u, v = v, u
                src_list.append(u)
                dst_list.append(v)
                R_list.append(g_true[u] @ g_true[v].T)
                kind_list.append(0)

    if R_list:
        R_sheet = np.stack(R_list, axis=0)
        if noise_sigma > 0.0:
            sh_mask = np.asarray(kind_list, dtype=np.int64) == 0
            R_sheet[sh_mask] = add_so_gauge_noise(rng, R_sheet[sh_mask], noise_sigma)
    else:
        R_sheet = np.empty((0, D, D), dtype=np.float64)

    existing = set(zip(src_list, dst_list)) | set(zip(dst_list, src_list))
    n_clut = (N * d_clutter) // 2
    cu: list[int] = []
    cv: list[int] = []
    while len(cu) < n_clut:
        u = int(rng.integers(0, N))
        v = int(rng.integers(0, N))
        if u == v:
            continue
        a, b = (u, v) if u < v else (v, u)
        if (a, b) in existing:
            continue
        existing.add((a, b))
        existing.add((b, a))
        cu.append(a)
        cv.append(b)

    R_clut = rand_so_batch(rng, len(cu), D)
    R_all = np.concatenate([R_sheet, R_clut], axis=0)
    kind_all = np.asarray(kind_list + [2] * len(cu), dtype=np.int64)

    pin_sets = {
        "rim_left": [y * L + 0 for y in range(L)],
        "rim_right": [y * L + (L - 1) for y in range(L)],
        "int_left": [y * L + 3 for y in range(L)],
        "int_right": [y * L + (L - 4) for y in range(L)],
    }
    return _finalize_scrambled_graph(rng, N, src_list + cu, dst_list + cv, R_all, kind_all, pin_sets)


def build_buried_3d_bipartite_cubic(
    Lx: int,
    Ly: int,
    Lz: int,
    d_clutter: int,
    D: int,
    seed: int,
    has_seam: bool = True,
    noise_sigma: float = 0.0,
) -> dict[str, Any]:
    """Build scrambled Lx x Ly x Lz bipartite 3D NN cubic lattice (periodic y,z, open x, ZERO triangles)."""
    rng = np.random.default_rng(seed)
    N = Lx * Ly * Lz
    g_true = rand_so_batch(rng, N, D)

    def idx(x: int, y: int, z: int) -> int:
        return (z * Ly + y) * Lx + x

    src_list: list[int] = []
    dst_list: list[int] = []
    R_list: list[np.ndarray] = []
    kind_list: list[int] = []
    seen: set[tuple[int, int]] = set()
    x_seam = Lx // 2 - 1

    for z in range(Lz):
        for y in range(Ly):
            for x in range(Lx):
                u = idx(x, y, z)
                nbrs: list[tuple[int, bool]] = []
                if x + 1 < Lx:
                    nbrs.append((idx(x + 1, y, z), has_seam and (x == x_seam)))
                nbrs.append((idx(x, (y + 1) % Ly, z), False))
                nbrs.append((idx(x, y, (z + 1) % Lz), False))
                for v, is_seam in nbrs:
                    a, b = (u, v) if u < v else (v, u)
                    if (a, b) in seen:
                        continue
                    seen.add((a, b))
                    src_list.append(a)
                    dst_list.append(b)
                    if is_seam:
                        W_e = rand_so_batch(rng, 1, D)[0]
                        R_list.append(g_true[a] @ W_e @ g_true[b].T)
                        kind_list.append(1)
                    else:
                        R_list.append(g_true[a] @ g_true[b].T)
                        kind_list.append(0)

    R_sheet = np.stack(R_list, axis=0)
    if noise_sigma > 0.0:
        sh_mask = np.asarray(kind_list, dtype=np.int64) == 0
        R_sheet[sh_mask] = add_so_gauge_noise(rng, R_sheet[sh_mask], noise_sigma)

    existing = seen | {(b, a) for (a, b) in seen}
    n_clut = (N * d_clutter) // 2
    cu: list[int] = []
    cv: list[int] = []
    while len(cu) < n_clut:
        u = int(rng.integers(0, N))
        v = int(rng.integers(0, N))
        if u == v:
            continue
        a, b = (u, v) if u < v else (v, u)
        if (a, b) in existing:
            continue
        existing.add((a, b))
        existing.add((b, a))
        cu.append(a)
        cv.append(b)

    R_clut = rand_so_batch(rng, len(cu), D)
    R_all = np.concatenate([R_sheet, R_clut], axis=0)
    kind_all = np.asarray(kind_list + [2] * len(cu), dtype=np.int64)

    pin_sets = {
        "rim_left": [idx(0, y, z) for z in range(Lz) for y in range(Ly)],
        "rim_right": [idx(Lx - 1, y, z) for z in range(Lz) for y in range(Ly)],
        "int_left": [idx(1, y, z) for z in range(Lz) for y in range(Ly)],
        "int_right": [idx(Lx - 2, y, z) for z in range(Lz) for y in range(Ly)],
    }
    return _finalize_scrambled_graph(rng, N, src_list + cu, dst_list + cv, R_all, kind_all, pin_sets)


def build_task_list(mode: str) -> list[WorldTask]:
    """Build exact deterministic task list for `--smoke` (DEV) or `--confirm` (SEALED)."""
    if mode not in ("smoke", "confirm"):
        raise ValueError(f"Unknown mode: {mode}")
    is_conf = mode == "confirm"
    base = CONF_SEED_LO if is_conf else 920_000
    tasks: list[WorldTask] = []

    # Gate 1: Foundations & verification (1 world task encapsulating all 8 numerical checks)
    tasks.append(WorldTask("gate1", "foundations", "g1_foundations", base + 100, {"smoke": not is_conf}))

    # Gate 2: Closing 4x, sweeping 4x-6x, constant-floor no-go, causal pulse vs no-pulse, null & intact
    n_4x = 8 if is_conf else 2
    n_5x = 10 if is_conf else 2
    n_6x = 8 if is_conf else 2
    n_null = 6 if is_conf else 2
    n_intact = 6 if is_conf else 2
    T1 = T_STAGE1
    T2 = T_STAGE2

    for i in range(n_4x):
        tasks.append(WorldTask(
            "gate2", "g2_4x", f"g2_4x_r{i}", base + 1_000 + i * 10,
            {"dc": 32, "T1": T1, "T2": T2, "dt": DT_PROD, "run_legacy": True, "run_const_floor": True},
        ))
    for i in range(n_5x):
        tasks.append(WorldTask(
            "gate2", "g2_5x", f"g2_5x_r{i}", base + 2_000 + i * 10,
            {"dc": 40, "T1": T1, "T2": T2, "dt": DT_PROD, "run_slow_nopulse": True},
        ))
    for i in range(n_6x):
        tasks.append(WorldTask(
            "gate2", "g2_6x", f"g2_6x_r{i}", base + 3_000 + i * 10,
            {"dc": 48, "T1": T1, "T2": T2, "dt": DT_PROD, "run_slow_nopulse": True},
        ))
    for i in range(n_null):
        tasks.append(WorldTask(
            "gate2", "g2_pure_expander", f"g2_pure_exp_r{i}", base + 4_000 + i * 10,
            {"dc": 32, "T1": T1, "T2": T2, "dt": DT_PROD, "pure_expander": True},
        ))
    for i in range(n_intact):
        tasks.append(WorldTask(
            "gate2", "g2_intact_4x", f"g2_intact_4x_r{i}", base + 5_000 + i * 10,
            {"dc": 32, "T1": T1, "T2": T2, "dt": DT_PROD, "has_seam": False},
        ))

    # Gate 3: Bipartite 3D Cubic NN (8x8x4, d_s=6, ZERO buried triangles)
    n_3d_clean = 8 if is_conf else 2
    n_3d_noisy = 8 if is_conf else 2
    n_3d_intact = 6 if is_conf else 2
    for i in range(n_3d_clean):
        tasks.append(WorldTask(
            "gate3", "g3_3d_clean", f"g3_3d_clean_r{i}", base + 6_000 + i * 10,
            {"dc": 12, "sigma": 0.0, "has_seam": True, "T1": T1, "T2": T2, "dt": DT_PROD},
        ))
    for i in range(n_3d_noisy):
        tasks.append(WorldTask(
            "gate3", "g3_3d_noisy", f"g3_3d_noisy_r{i}", base + 7_000 + i * 10,
            {"dc": 12, "sigma": 0.30, "has_seam": True, "T1": T1, "T2": T2, "dt": DT_PROD},
        ))
    for i in range(n_3d_intact):
        tasks.append(WorldTask(
            "gate3", "g3_3d_intact", f"g3_3d_intact_r{i}", base + 8_000 + i * 10,
            {"dc": 12, "sigma": 0.0, "has_seam": False, "T1": T1, "T2": T2, "dt": DT_PROD},
        ))

    # Gate 4: Noisy/Curved 2D NN+NNN Sheet, Fine-dt 5x Audit, & Honest 3D 4x Breakdown Boundary
    n_nnn_noisy = 8 if is_conf else 2
    n_dt_fine = 3 if is_conf else 1
    n_break = 6 if is_conf else 2
    for i in range(n_nnn_noisy):
        tasks.append(WorldTask(
            "gate4", "g4_nnn_noisy", f"g4_nnn_noisy_r{i}", base + 9_000 + i * 10,
            {"dc": 24, "sigma": 0.35, "T1": T1, "T2": T2, "dt": DT_PROD},
        ))
    for i in range(n_dt_fine):
        # Paired directly with the first n_dt_fine worlds of g2_5x (same graph seed, dt = 0.0125!)
        tasks.append(WorldTask(
            "gate4", "g4_dt_fine_5x", f"g4_dt_fine_5x_r{i}", base + 2_000 + i * 10,
            {"dc": 40, "T1": T1, "T2": T2, "dt": DT_FINE, "paired_with": f"g2_5x_r{i}"},
        ))
    for i in range(n_break):
        tasks.append(WorldTask(
            "gate4", "g4_3d_breakdown_4x", f"g4_3d_break_4x_r{i}", base + 10_000 + i * 10,
            {"dc": 24, "sigma": 0.0, "has_seam": True, "T1": T1, "T2": T2, "dt": DT_PROD},
        ))

    return tasks
