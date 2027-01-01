"""Deterministic, strictly seed-disjoint world & task builders for Experiment R-J22.

Split architecture (zero overlap with R-J20 [810k..899k], R-J21 [910k..999k], retired pre-PIN
overlap band [1_050_000..1_109_999], or each other):
  - DEV (--smoke):       seeds in [1_010_000, 1_049_999] (calibration probes used [1_010_000, 1_019_999];
                         --smoke uses [1_020_000, 1_049_999])
  - RETIRED BAND:        [1_050_000, 1_109_999] (permanently retired after early DEV runs used
                         `seed + 50_000` for U0 and a pre-PIN unit test drew from 1_101_000)
  - SEALED_CONFIRMATORY: seeds in [1_110_000, 1_159_999] (completely untouched before PIN)

All derived RNG substreams use independent `np.random.SeedSequence([seed, stream_id])` streams.
All vertex IDs are randomly permuted and undirected edges sorted lexicographically (u < v),
eliminating all coordinate, manifold-ID, and layer-index leaks.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any
import numpy as np
from scipy.linalg import expm

from .physics import K_FLOOR, R_EFF

DEV_SEED_LO = 1_010_000
DEV_SEED_HI = 1_049_999
CONF_SEED_LO = 1_110_000
CONF_SEED_HI = 1_159_999
DERIVED_SEED_SCHEME = "SeedSequence([seed, stream_id])"


def derived_rng(seed: int, stream_id: int) -> np.random.Generator:
    """Independent substream RNG keyed by `(world_seed, stream_id)` via SeedSequence."""
    return np.random.default_rng(np.random.SeedSequence([int(seed), int(stream_id)]))

# Unified locked physical operating law across ALL scales, geometries & channel dimensions D
# (zero rate switching, zero permanent floor; frame rate scales as eta_U = 1.0 * D to hold eta_U/D = 1)
ETA_K = 0.30
DT_PROD = 0.025
DT_FINE = 0.0125
T_STAGE1 = 120.0
T_STAGE2 = 180.0
T_TOTAL = T_STAGE1 + T_STAGE2       # 300.0 (identical to R-J21!)
T_STAGE2_EXTRA = 180.0              # Extension T_2 = 180 -> 360 for Theorem 4 exponential decay arm
BETA_PULSE = 0.35                   # Blind uniform re-nucleation pulse K <- max(K, 0.35 K*)

# Standard geometry sizes
L_2D = 16                           # 16x16 2D NN+NNN cylinder (N=256, d_bulk=8, d_rim=5)
LX_3D, LY_3D, LZ_3D = 8, 8, 4       # 8x8x4 3D bipartite cubic (N=256, d_bulk=6, d_rim=5)
DIA111_LAYERS, DIA111_L1, DIA111_L2 = 8, 4, 4  # 8x4x4 (111)-cleavage Lonsdaleite diamond (N=256, girth=6)
DIA100_LX, DIA100_LY, DIA100_LZ = 4, 4, 2      # 4x4x2 (100)-cleavage cubic diamond (N=256, d_seam=2)


@dataclass(frozen=True)
class WorldTask:
    gate: str
    subgate: str
    name: str
    seed: int
    params: dict[str, Any]


def rand_so_batch(rng: np.random.Generator, count: int, D: int) -> np.ndarray:
    """Draw `count` Haar-random SO(D) orthogonal matrices via sign-fixed QR."""
    if count == 0:
        return np.empty((0, D, D), dtype=np.float64)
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
    if sigma <= 0.0 or len(R_base) == 0:
        return R_base.copy()
    M, D, _ = R_base.shape
    A = rng.standard_normal((M, D, D))
    Om = 0.5 * (A - np.swapaxes(A, 1, 2))
    Om *= np.sqrt(2.0 / (D - 1.0)) * sigma
    out = np.empty_like(R_base)
    for i in range(M):
        out[i] = R_base[i] @ expm(Om[i])
    return out


def sample_regular_clutter(
    N: int,
    d_clutter: int,
    existing: set[tuple[int, int]],
    rng: np.random.Generator,
) -> list[tuple[int, int]]:
    """Sample `(N * d_clutter) // 2` random d-regular pairing clutter edges disjoint from `existing`.

    Uses deterministic configuration-model random pairing with a simple-graph random-pair fallback
    for the residual duplicate/self-loop stubs (typically ~1-15% depending on d_clutter / N),
    giving static spectral projectors their cleanest Kesten-McKay bulk edge.
    """
    target = (N * d_clutter) // 2
    if target <= 0:
        return []
    stubs = np.repeat(np.arange(N, dtype=np.int64), d_clutter)
    rng.shuffle(stubs)
    out: list[tuple[int, int]] = []
    seen = set(existing)
    for idx in range(0, 2 * target, 2):
        u, v = int(stubs[idx]), int(stubs[idx + 1])
        if u == v:
            continue
        a, b = (u, v) if u < v else (v, u)
        if (a, b) in seen:
            continue
        seen.add((a, b))
        out.append((a, b))
    while len(out) < target:
        u = int(rng.integers(0, N))
        v = int(rng.integers(0, N))
        if u == v:
            continue
        a, b = (u, v) if u < v else (v, u)
        if (a, b) in seen:
            continue
        seen.add((a, b))
        out.append((a, b))
    return out


def _finalize_scrambled_graph(
    rng: np.random.Generator,
    N: int,
    edges: list[tuple[int, int]],
    kinds: list[int],
    D: int,
    noise_sigma: float,
    pin_sets: dict[str, list[int]],
    sub_kinds: list[int] | None = None,
) -> dict[str, Any]:
    """Attach hidden gauge twists + Haar seam/clutter frames, permute all vertex IDs, sort edges."""
    g_true = rand_so_batch(rng, N, D)
    M = len(edges)
    src = np.array([e[0] for e in edges], dtype=np.int64)
    dst = np.array([e[1] for e in edges], dtype=np.int64)
    kind_arr = np.array(kinds, dtype=np.int64)
    sub_arr = np.array(sub_kinds if sub_kinds is not None else kinds, dtype=np.int64)

    R = np.empty((M, D, D), dtype=np.float64)
    sh = kind_arr == 0
    if np.any(sh):
        R[sh] = g_true[src[sh]] @ np.swapaxes(g_true[dst[sh]], 1, 2)
        if noise_sigma > 0.0:
            R[sh] = add_so_gauge_noise(rng, R[sh], noise_sigma)
    non_sh = ~sh
    if np.any(non_sh):
        R[non_sh] = rand_so_batch(rng, int(np.sum(non_sh)), D)

    perm = rng.permutation(N)
    inv_perm = np.empty(N, dtype=np.int64)
    inv_perm[perm] = np.arange(N)

    su = inv_perm[src]
    dv = inv_perm[dst]
    flip = su > dv
    R_f = R.copy()
    R_f[flip] = np.swapaxes(R[flip], 1, 2)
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
        "sub": sub_arr[order],
        **pins_out,
    }


def build_heterogeneous_atlas(
    n_2d: int,
    L2d: int,
    n_3d: int,
    Lx: int,
    Ly: int,
    Lz: int,
    d_clutter: int,
    D: int,
    seed: int | np.random.SeedSequence,
    has_seam: bool = True,
    noise_sigma: float = 0.0,
) -> dict[str, Any]:
    """Co-embed `n_2d` 2D NN+NNN cylinders (d_bulk=8, sub=10) and `n_3d` bipartite 3D cubic crystals
    (d_bulk=6, zero triangles, sub=20) inside ONE completely scrambled `d_clutter`-regular Haar SO(D)
    expander sea.

    Because the two 2D NN+NNN sheets contribute 192 eigenvalues strictly above lambda = 6.0 (96 per
    sheet), fixed-rank spectral projectors (proj_32, proj_64, proj_128) suffer severe two-band
    spectral occlusion on the co-embedded 3D manifolds (Theorem 1), while triangle holonomy is blind
    to the 3D manifolds.
    """
    rng = np.random.default_rng(seed)
    n2 = L2d * L2d
    n3 = Lx * Ly * Lz
    N = n_2d * n2 + n_3d * n3
    edges: list[tuple[int, int]] = []
    kinds: list[int] = []
    subs: list[int] = []
    existing: set[tuple[int, int]] = set()
    pin_sets: dict[str, list[int]] = {}

    # Manifold A: n_2d cracked 2D NN+NNN cylinders (d_bulk = 8, sub = 10)
    x_seam_2 = L2d // 2 - 1
    for c in range(n_2d):
        base = c * n2
        for y in range(L2d):
            for x in range(L2d - 1):
                for dy in (0, 1, -1):
                    u = base + y * L2d + x
                    v = base + ((y + dy) % L2d) * L2d + (x + 1)
                    a, b = (u, v) if u < v else (v, u)
                    if (a, b) not in existing:
                        existing.add((a, b))
                        edges.append((a, b))
                        is_s = has_seam and (x == x_seam_2)
                        kinds.append(1 if is_s else 0)
                        subs.append(1 if is_s else 10)
        for y in range(L2d):
            yn = (y + 1) % L2d
            for x in range(L2d):
                u = base + y * L2d + x
                v = base + yn * L2d + x
                a, b = (u, v) if u < v else (v, u)
                if (a, b) not in existing:
                    existing.add((a, b))
                    edges.append((a, b))
                    kinds.append(0)
                    subs.append(10)
        pin_sets[f"a{c}_rim_l"] = [base + y * L2d + 0 for y in range(L2d)]
        pin_sets[f"a{c}_rim_r"] = [base + y * L2d + (L2d - 1) for y in range(L2d)]
        pin_sets[f"a{c}_int_l"] = [base + y * L2d + 3 for y in range(L2d)]
        pin_sets[f"a{c}_int_r"] = [base + y * L2d + (L2d - 4) for y in range(L2d)]

    # Manifold B: n_3d cracked 3D bipartite cubic crystals (d_bulk = 6, zero triangles, sub = 20)
    x_seam_3 = Lx // 2 - 1
    off3 = n_2d * n2
    for c in range(n_3d):
        base = off3 + c * n3
        for x in range(Lx):
            for y in range(Ly):
                for z in range(Lz):
                    u = base + (x * Ly + y) * Lz + z
                    for dx, dy, dz in ((1, 0, 0), (0, 1, 0), (0, 0, 1)):
                        nx = x + dx
                        if nx >= Lx:
                            continue
                        v = base + (nx * Ly + ((y + dy) % Ly)) * Lz + ((z + dz) % Lz)
                        a, b = (u, v) if u < v else (v, u)
                        if (a, b) not in existing:
                            existing.add((a, b))
                            edges.append((a, b))
                            is_s = has_seam and (dx == 1 and x == x_seam_3)
                            kinds.append(1 if is_s else 0)
                            subs.append(1 if is_s else 20)
        pin_sets[f"b{c}_rim_l"] = [base + (0 * Ly + y) * Lz + z for y in range(Ly) for z in range(Lz)]
        pin_sets[f"b{c}_rim_r"] = [base + ((Lx - 1) * Ly + y) * Lz + z for y in range(Ly) for z in range(Lz)]
        pin_sets[f"b{c}_int_l"] = [base + (1 * Ly + y) * Lz + z for y in range(Ly) for z in range(Lz)]
        pin_sets[f"b{c}_int_r"] = [base + ((Lx - 2) * Ly + y) * Lz + z for y in range(Ly) for z in range(Lz)]

    for a, b in sample_regular_clutter(N, d_clutter, existing, rng):
        edges.append((a, b))
        kinds.append(2)
        subs.append(2)

    g = _finalize_scrambled_graph(rng, N, edges, kinds, D, noise_sigma, pin_sets, sub_kinds=subs)
    g["n_2d"] = n_2d
    g["n_3d"] = n_3d
    return g


def build_buried_2d_nnn_cylinder(
    L: int,
    d_clutter: int,
    D: int,
    seed: int | np.random.SeedSequence,
    has_seam: bool = True,
    pure_expander: bool = False,
    noise_sigma: float = 0.0,
) -> dict[str, Any]:
    """Scrambled LxL periodic-y 2D NN+NNN cylinder (or pure expander when `pure_expander=True`)."""
    rng = np.random.default_rng(seed)
    N = L * L
    edges: list[tuple[int, int]] = []
    kinds: list[int] = []
    existing: set[tuple[int, int]] = set()

    if not pure_expander:
        x_seam = L // 2 - 1
        for y in range(L):
            for x in range(L - 1):
                for dy in (0, 1, -1):
                    u = y * L + x
                    v = ((y + dy) % L) * L + (x + 1)
                    a, b = (u, v) if u < v else (v, u)
                    if (a, b) not in existing:
                        existing.add((a, b))
                        edges.append((a, b))
                        kinds.append(1 if (has_seam and x == x_seam) else 0)
        for y in range(L):
            yn = (y + 1) % L
            for x in range(L):
                u = y * L + x
                v = yn * L + x
                a, b = (u, v) if u < v else (v, u)
                if (a, b) not in existing:
                    existing.add((a, b))
                    edges.append((a, b))
                    kinds.append(0)

    for a, b in sample_regular_clutter(N, d_clutter, existing, rng):
        edges.append((a, b))
        kinds.append(2)

    pin_sets = {
        "rim_left": [y * L + 0 for y in range(L)],
        "rim_right": [y * L + (L - 1) for y in range(L)],
        "int_left": [y * L + 3 for y in range(L)],
        "int_right": [y * L + (L - 4) for y in range(L)],
    }
    return _finalize_scrambled_graph(rng, N, edges, kinds, D, noise_sigma, pin_sets)


def build_buried_3d_cubic(
    Lx: int,
    Ly: int,
    Lz: int,
    d_clutter: int,
    D: int,
    seed: int | np.random.SeedSequence,
    has_seam: bool = True,
    noise_sigma: float = 0.0,
) -> dict[str, Any]:
    """Scrambled Lx x Ly x Lz bipartite 3D NN cubic lattice (periodic y,z, open x, ZERO triangles)."""
    rng = np.random.default_rng(seed)
    N = Lx * Ly * Lz
    edges: list[tuple[int, int]] = []
    kinds: list[int] = []
    existing: set[tuple[int, int]] = set()
    x_seam = Lx // 2 - 1

    def idx(x: int, y: int, z: int) -> int:
        return (x * Ly + (y % Ly)) * Lz + (z % Lz)

    for x in range(Lx):
        for y in range(Ly):
            for z in range(Lz):
                u = idx(x, y, z)
                for dx, dy, dz in ((1, 0, 0), (0, 1, 0), (0, 0, 1)):
                    nx = x + dx
                    if nx >= Lx:
                        continue
                    v = idx(nx, y + dy, z + dz)
                    a, b = (u, v) if u < v else (v, u)
                    if (a, b) not in existing:
                        existing.add((a, b))
                        edges.append((a, b))
                        kinds.append(1 if (has_seam and dx == 1 and x == x_seam) else 0)

    for a, b in sample_regular_clutter(N, d_clutter, existing, rng):
        edges.append((a, b))
        kinds.append(2)

    pin_sets = {
        "rim_left": [idx(0, y, z) for y in range(Ly) for z in range(Lz)],
        "rim_right": [idx(Lx - 1, y, z) for y in range(Ly) for z in range(Lz)],
        "int_left": [idx(1, y, z) for y in range(Ly) for z in range(Lz)],
        "int_right": [idx(Lx - 2, y, z) for y in range(Ly) for z in range(Lz)],
    }
    return _finalize_scrambled_graph(rng, N, edges, kinds, D, noise_sigma, pin_sets)


def build_buried_diamond_111(
    n_layers: int,
    L1: int,
    L2: int,
    d_clutter: int,
    D: int,
    seed: int | np.random.SeedSequence,
    has_seam: bool = True,
    noise_sigma: float = 0.0,
) -> dict[str, Any]:
    """Scrambled 3D (111)-cleavage Lonsdaleite diamond (girth = 6: n3 = n4 = n5 = 0; d_bulk=4, d_rim=d_seam=3).

    Matches Theorem 3 of LargeScaleSOUncloaking.lean verbatim:
      - Intra-bilayer honeycomb: A(k, i, j) connects to B(k, i, j), B(k, (i-1)%L1, j), B(k, i, (j-1)%L2)
      - Inter-bilayer vertical:  B(k, i, j) connects to A(k+1, i, j) (seam at k = n_layers // 2 - 1).
    """
    rng = np.random.default_rng(seed)
    N = 2 * n_layers * L1 * L2

    def idxA(k: int, i: int, j: int) -> int:
        return ((k * L1 + (i % L1)) * L2 + (j % L2)) * 2

    def idxB(k: int, i: int, j: int) -> int:
        return ((k * L1 + (i % L1)) * L2 + (j % L2)) * 2 + 1

    k_seam = n_layers // 2 - 1
    edges: list[tuple[int, int]] = []
    kinds: list[int] = []
    existing: set[tuple[int, int]] = set()

    for k in range(n_layers):
        for i in range(L1):
            for j in range(L2):
                uA = idxA(k, i, j)
                for di, dj in ((0, 0), (-1, 0), (0, -1)):
                    vB = idxB(k, i + di, j + dj)
                    a, b = (uA, vB) if uA < vB else (vB, uA)
                    if (a, b) not in existing:
                        existing.add((a, b))
                        edges.append((a, b))
                        kinds.append(0)
                if k + 1 < n_layers:
                    uB = idxB(k, i, j)
                    vA = idxA(k + 1, i, j)
                    a, b = (uB, vA) if uB < vA else (vA, uB)
                    if (a, b) not in existing:
                        existing.add((a, b))
                        edges.append((a, b))
                        kinds.append(1 if (has_seam and k == k_seam) else 0)

    for a, b in sample_regular_clutter(N, d_clutter, existing, rng):
        edges.append((a, b))
        kinds.append(2)

    pin_sets = {
        "rim_left": [idxA(0, i, j) for i in range(L1) for j in range(L2)],
        "rim_right": [idxB(n_layers - 1, i, j) for i in range(L1) for j in range(L2)],
        "int_left": [idxA(1, i, j) for i in range(L1) for j in range(L2)],
        "int_right": [idxB(n_layers - 2, i, j) for i in range(L1) for j in range(L2)],
    }
    return _finalize_scrambled_graph(rng, N, edges, kinds, D, noise_sigma, pin_sets)


def build_buried_diamond_100(
    Lx: int,
    Ly: int,
    Lz: int,
    d_clutter: int,
    D: int,
    seed: int | np.random.SeedSequence,
    has_seam: bool = True,
    noise_sigma: float = 0.0,
) -> dict[str, Any]:
    """Scrambled 3D (100)-cleavage cubic diamond (girth = 6, d_bulk = 4, d_rim = d_seam = 2).

    Each unit cell (x, y, z) has 8 sites in the standard diamond cubic crystal (open in x, periodic y, z).
    A (100) planar cut severs 2 bonds per atom leaving d_seam = 2 (2 * 0.35 = 0.70 < 1, Theorem 3(2)).
    """
    rng = np.random.default_rng(seed)
    basis_frac = [
        (0, 0, 0), (0, 2, 2), (2, 0, 2), (2, 2, 0),
        (1, 1, 1), (1, 3, 3), (3, 1, 3), (3, 3, 1),
    ]
    pos_to_id: dict[tuple[int, int, int], int] = {}
    id_to_x: list[int] = []
    for x in range(Lx):
        for y in range(Ly):
            for z in range(Lz):
                for bx, by, bz in basis_frac:
                    px, py, pz = 4 * x + bx, 4 * y + by, 4 * z + bz
                    vid = len(id_to_x)
                    pos_to_id[(px, py, pz)] = vid
                    id_to_x.append(px)
    N = len(id_to_x)
    Mx, My, Mz = 4 * Lx, 4 * Ly, 4 * Lz
    x_seam = Mx // 2 - 1

    edges: list[tuple[int, int]] = []
    kinds: list[int] = []
    existing: set[tuple[int, int]] = set()
    offsets = ((1, 1, 1), (1, -1, -1), (-1, 1, -1), (-1, -1, 1))
    for (px, py, pz), u in pos_to_id.items():
        if px % 2 == 0:
            for dx, dy, dz in offsets:
                nx = px + dx
                if nx < 0 or nx >= Mx:
                    continue
                ny = (py + dy) % My
                nz = (pz + dz) % Mz
                v = pos_to_id[(nx, ny, nz)]
                a, b = (u, v) if u < v else (v, u)
                if (a, b) not in existing:
                    existing.add((a, b))
                    edges.append((a, b))
                    is_s = has_seam and (min(px, nx) == x_seam and max(px, nx) == x_seam + 1)
                    kinds.append(1 if is_s else 0)

    for a, b in sample_regular_clutter(N, d_clutter, existing, rng):
        edges.append((a, b))
        kinds.append(2)

    xs = sorted(set(id_to_x))
    pin_sets = {
        "rim_left": [i for i, x in enumerate(id_to_x) if x == xs[0]],
        "rim_right": [i for i, x in enumerate(id_to_x) if x == xs[-1]],
        "int_left": [i for i, x in enumerate(id_to_x) if x == xs[2]],
        "int_right": [i for i, x in enumerate(id_to_x) if x == xs[-3]],
    }
    return _finalize_scrambled_graph(rng, N, edges, kinds, D, noise_sigma, pin_sets)


def build_task_list(mode: str) -> list[WorldTask]:
    """Build exact deterministic task list for `--smoke` (DEV) or `--confirm` (SEALED)."""
    if mode not in ("smoke", "confirm"):
        raise ValueError(f"Unknown mode: {mode}")
    is_conf = mode == "confirm"
    base = CONF_SEED_LO if is_conf else 1_020_000
    tasks: list[WorldTask] = []

    # Gate 1: Foundations, Lean check, C++ parity (D=8,16,20), RK2 ascent, girth-6 exact check (1 task)
    tasks.append(WorldTask("gate1", "foundations", "g1_foundations", base + 100, {"smoke": not is_conf}))

    # Gate 2: Multiscale Spectral-Occlusion Atlas (N=1,024) & Large-Scale 3D Sharding Ladder (1k -> 4k -> 8k)
    n_het = 8 if is_conf else 2
    for i in range(n_het):
        tasks.append(WorldTask("gate2", "g2_hetero_clean", f"g2_hetero_clean_r{i}", base + 1000 + i,
                               {"dc": 12, "D": 8, "sigma": 0.0}))
    for i in range(n_het):
        tasks.append(WorldTask("gate2", "g2_hetero_noisy", f"g2_hetero_noisy_r{i}", base + 1200 + i,
                               {"dc": 12, "D": 8, "sigma": 0.30}))
    n_int = 4 if is_conf else 1
    for i in range(n_int):
        tasks.append(WorldTask("gate2", "g2_intact_hetero", f"g2_intact_hetero_r{i}", base + 1400 + i,
                               {"dc": 12, "D": 8, "sigma": 0.0}))
    for i in range(n_int):
        tasks.append(WorldTask("gate2", "g2_pure_expander_1k", f"g2_pure_expander_1k_r{i}", base + 1600 + i,
                               {"L": 32, "dc": 12, "D": 8}))
    n_s1k = 8 if is_conf else 2
    for i in range(n_s1k):
        tasks.append(WorldTask("gate2", "g2_scale_1k_3d", f"g2_scale_1k_3d_r{i}", base + 1800 + i,
                               {"Lx": 16, "Ly": 8, "Lz": 8, "dc": 12, "D": 8, "sigma": 0.30}))
    n_s4k = 3 if is_conf else 1
    for i in range(n_s4k):
        tasks.append(WorldTask("gate2", "g2_scale_4k_3d", f"g2_scale_4k_3d_r{i}", base + 2000 + i,
                               {"Lx": 16, "Ly": 16, "Lz": 16, "dc": 12, "D": 8, "sigma": 0.30}))
    if is_conf:
        tasks.append(WorldTask("gate2", "g2_scale_8k_3d", "g2_scale_8k_3d_r0", base + 2200,
                               {"Lx": 32, "Ly": 16, "Lz": 16, "dc": 12, "D": 8, "sigma": 0.30}))

    # Gate 3: Cracking 3D 4x-5x via SO(D) Linear dc/D Scaling + R-J21 T2 Exponential Decay & Causal Follow-Ups
    n_g3 = 8 if is_conf else 2
    for i in range(n_g3):
        tasks.append(WorldTask("gate3", "g3_3d_4x_clean", f"g3_3d_4x_clean_r{i}", base + 3000 + i,
                               {"dc": 24, "D_hi": 16, "D_lo": 8, "sigma": 0.0}))
    for i in range(n_g3):
        tasks.append(WorldTask("gate3", "g3_3d_4x_noisy", f"g3_3d_4x_noisy_r{i}", base + 3200 + i,
                               {"dc": 24, "D": 16, "sigma": 0.25}))
    for i in range(n_g3):
        tasks.append(WorldTask("gate3", "g3_3d_5x_clean", f"g3_3d_5x_clean_r{i}", base + 3400 + i,
                               {"dc": 30, "D_hi": 20, "D_lo": 12, "sigma": 0.0}))
    for i in range(n_g3):
        tasks.append(WorldTask("gate3", "g3_t2_decay_4x", f"g3_t2_decay_4x_r{i}", base + 3600 + i,
                               {"dc": 32, "D": 8, "sigma": 0.0}))
    for i in range(n_g3):
        tasks.append(WorldTask("gate3", "g3_t2_decay_3d2x", f"g3_t2_decay_3d2x_r{i}", base + 3800 + i,
                               {"dc": 12, "D": 8, "sigma": 0.30}))

    # Gate 4: Girth-6 3D (111)-Diamond (n3=n4=n5=0), (100) Cleavage Control, Heavy dc=6 Breakdown/Lift & Fine-dt Audit
    n_g4 = 8 if is_conf else 2
    for i in range(n_g4):
        tasks.append(WorldTask("gate4", "g4_dia111_clean", f"g4_dia111_clean_r{i}", base + 4000 + i,
                               {"dc": 4, "D": 16, "sigma": 0.0}))
    for i in range(n_g4):
        tasks.append(WorldTask("gate4", "g4_dia111_noisy", f"g4_dia111_noisy_r{i}", base + 4200 + i,
                               {"dc": 4, "D": 16, "sigma": 0.25}))
    for i in range(n_int):
        tasks.append(WorldTask("gate4", "g4_dia111_intact", f"g4_dia111_intact_r{i}", base + 4400 + i,
                               {"dc": 4, "D": 16, "sigma": 0.0}))
    for i in range(n_g4):
        tasks.append(WorldTask("gate4", "g4_dia111_heavy", f"g4_dia111_heavy_r{i}", base + 4600 + i,
                               {"dc": 6, "D_hi": 20, "D_lo": 12, "sigma": 0.0}))
    for i in range(n_int):
        tasks.append(WorldTask("gate4", "g4_dia100_cleavage", f"g4_dia100_cleavage_r{i}", base + 4800 + i,
                               {"dc": 4, "D": 16, "sigma": 0.0}))
    # Paired fine-dt convergence check reusing exact seeds base + 3000 + i of g3_3d_4x_clean
    n_dt = 3 if is_conf else 1
    for i in range(n_dt):
        tasks.append(WorldTask("gate4", "g4_dt_fine_audit", f"g4_dt_fine_audit_r{i}", base + 3000 + i,
                               {"dc": 24, "D": 16, "sigma": 0.0, "dt": DT_FINE, "paired_with": f"g3_3d_4x_clean_r{i}"}))

    return tasks
