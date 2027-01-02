"""Deterministic, strictly seed-disjoint world & task builders for Experiment R-J23.

Split architecture (zero overlap with R-J20..R-J22 [810k..1_159_999] or each other):
  - DEV (--smoke):       seeds in [1_210_000, 1_249_999] (calibration probes used [1_210_000, 1_219_999];
                         --smoke uses [1_220_000, 1_249_999])
  - SEALED_CONFIRMATORY: seeds in [1_250_000, 1_299_999] (completely untouched before PIN)

All derived RNG substreams use independent `np.random.SeedSequence([seed, stream_id])` streams
with `stream_id >= 1` (preventing collision with `default_rng(seed)`).
All vertex IDs are randomly permuted and undirected edges sorted lexicographically (u < v),
eliminating all coordinate, manifold-ID, and layer-index leaks.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any
import numpy as np
from scipy.linalg import expm

DEV_SEED_LO = 1_210_000
DEV_SEED_HI = 1_249_999
CONF_SEED_LO = 1_250_000
CONF_SEED_HI = 1_299_999
DERIVED_SEED_SCHEME = "SeedSequence([seed, stream_id]) with stream_id >= 1"


def derived_rng(seed: int, stream_id: int) -> np.random.Generator:
    """Independent substream RNG keyed by `(world_seed, stream_id)` via SeedSequence (`stream_id >= 1`)."""
    sid = int(stream_id)
    if sid < 1:
        raise ValueError(f"stream_id must be >= 1 to prevent root-seed collision, got {sid}")
    return np.random.default_rng(np.random.SeedSequence([int(seed), sid]))


# Unified locked physical operating law across ALL scales, geometries & channel dimensions D:
#   - Zero rate switching, zero permanent floor, ZERO pulse hyperparameters (`K_e <- K*`).
#   - Frame rate scales as `eta_U = 1.0 * D` to keep `eta_U / D = 1`.
#   - Primary coordination `R_EFF_BASE = 5.0` (`c_crit = 4/5 = 0.80`); analytically derived
#     high-noise coordination `R_EFF_HIGH_NOISE = 7.0` (`c_crit = 4/7 ~ 0.571`) for `sigma = 0.85`.
ETA_K = 0.30
DT_PROD = 0.025
DT_FINE = 0.0125
T_STAGE1 = 120.0
T_STAGE2 = 180.0
T_TOTAL = T_STAGE1 + T_STAGE2       # 300.0
BETA_FLOOR_RJ22 = 0.35              # Matched R-J22 floor-pulse baseline for head-to-head ablation
R_EFF_BASE = 5.0
R_EFF_HIGH_NOISE = 7.0

# Standard geometry sizes
LX_3D, LY_3D, LZ_3D = 8, 8, 4
DIA111_LAYERS, DIA111_L1, DIA111_L2 = 8, 4, 4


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


def sample_approx_regular_clutter(
    N: int,
    d_clutter: int,
    existing: set[tuple[int, int]],
    rng: np.random.Generator,
) -> list[tuple[int, int]]:
    """Sample `(N * d_clutter) // 2` approximately `d_clutter`-regular clutter edges disjoint from `existing`.

    Uses a deterministic configuration-model random stub pairing followed by a simple-graph
    uniform random-pair fallback for residual duplicate/self-loop stubs (exact total edge count
    `(N * d_clutter) // 2`, mean clutter degree `d_clutter`, minor degree variance on fallback stubs).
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


# ==============================================================================
# 1. Buried 3D Cubic & Girth-6 (111)-Cleavage Diamond Crystals
# ==============================================================================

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
    """Scrambled Lx x Ly x Lz bipartite 3D NN cubic lattice (periodic y,z, open x, zero triangles)."""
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

    for a, b in sample_approx_regular_clutter(N, d_clutter, existing, rng):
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
    L_layers: int,
    L1: int,
    L2: int,
    d_clutter: int,
    D: int,
    seed: int | np.random.SeedSequence,
    has_seam: bool = True,
    noise_sigma: float = 0.0,
) -> dict[str, Any]:
    """Scrambled 3D (111)-cleavage Lonsdaleite diamond crystal (exact girth = 6, d_bulk = 4, d_rim = 3)."""
    rng = np.random.default_rng(seed)
    N = 2 * L_layers * L1 * L2
    edges: list[tuple[int, int]] = []
    kinds: list[int] = []
    existing: set[tuple[int, int]] = set()
    k_seam = L_layers // 2 - 1

    def vid(k: int, i: int, j: int, sub: int) -> int:
        return (((k * L1 + (i % L1)) * L2) + (j % L2)) * 2 + sub

    for k in range(L_layers):
        for i in range(L1):
            for j in range(L2):
                u_a = vid(k, i, j, 0)
                for di, dj in ((0, 0), (-1, 0), (0, -1)):
                    v_b = vid(k, i + di, j + dj, 1)
                    a, b = (u_a, v_b) if u_a < v_b else (v_b, u_a)
                    if (a, b) not in existing:
                        existing.add((a, b))
                        edges.append((a, b))
                        kinds.append(0)
                if k + 1 < L_layers:
                    u_b = vid(k, i, j, 1)
                    v_a = vid(k + 1, i, j, 0)
                    a, b = (u_b, v_a) if u_b < v_a else (v_a, u_b)
                    if (a, b) not in existing:
                        existing.add((a, b))
                        edges.append((a, b))
                        kinds.append(1 if (has_seam and k == k_seam) else 0)

    for a, b in sample_approx_regular_clutter(N, d_clutter, existing, rng):
        edges.append((a, b))
        kinds.append(2)

    pin_sets = {
        "rim_left": [vid(0, i, j, 0) for i in range(L1) for j in range(L2)],
        "rim_right": [vid(L_layers - 1, i, j, 1) for i in range(L1) for j in range(L2)],
        "int_left": [vid(1, i, j, 0) for i in range(L1) for j in range(L2)],
        "int_right": [vid(L_layers - 2, i, j, 1) for i in range(L1) for j in range(L2)],
    }
    return _finalize_scrambled_graph(rng, N, edges, kinds, D, noise_sigma, pin_sets)


# ==============================================================================
# 2. Exact Girth-8 Symplectic Generalized Quadrangles W(4) & W(5)
# ==============================================================================

_GF4_ADD = ((0, 1, 2, 3), (1, 0, 3, 2), (2, 3, 0, 1), (3, 2, 1, 0))
_GF4_MUL = ((0, 0, 0, 0), (0, 1, 2, 3), (0, 2, 3, 1), (0, 3, 1, 2))
_GF4_INV = (0, 1, 3, 2)

_W4_CACHE: tuple[int, list[tuple[int, int]]] | None = None
_W5_CACHE: tuple[int, list[tuple[int, int]]] | None = None


def symplectic_w4_base() -> tuple[int, list[tuple[int, int]]]:
    """Deterministic Levi incidence graph of symplectic generalized quadrangle W(4) over F_4.

    N = 2 * (4 + 1) * (4^2 + 1) = 170 vertices, 5-regular (425 edges), bipartite, exact girth = 8
    (zero 3-, 4-, 5-, 6-, and 7-cycles).
    """
    global _W4_CACHE
    if _W4_CACHE is not None:
        return _W4_CACHE
    pts: list[tuple[int, int, int, int]] = []
    for x0 in range(4):
        for x1 in range(4):
            for x2 in range(4):
                for x3 in range(4):
                    v = (x0, x1, x2, x3)
                    nz = next((c for c in v if c != 0), 0)
                    if nz == 1:
                        pts.append(v)

    def omega(a: tuple[int, int, int, int], b: tuple[int, int, int, int]) -> int:
        t = _GF4_ADD[_GF4_MUL[a[0]][b[1]]][_GF4_MUL[a[1]][b[0]]]
        t = _GF4_ADD[t][_GF4_MUL[a[2]][b[3]]]
        return _GF4_ADD[t][_GF4_MUL[a[3]][b[2]]]

    pt_idx = {p: i for i, p in enumerate(pts)}
    lines_set: set[frozenset[int]] = set()
    for i, a in enumerate(pts):
        for j in range(i + 1, len(pts)):
            b = pts[j]
            if omega(a, b) != 0:
                continue
            span: set[int] = set()
            for ca in range(4):
                for cb in range(4):
                    if ca == 0 and cb == 0:
                        continue
                    w = tuple(_GF4_ADD[_GF4_MUL[ca][a[k]]][_GF4_MUL[cb][b[k]]] for k in range(4))
                    nz = next(c for c in w if c != 0)
                    inv = _GF4_INV[nz]
                    span.add(pt_idx[tuple(_GF4_MUL[c][inv] for c in w)])
            lines_set.add(frozenset(span))
    lines = sorted(lines_set, key=lambda s: sorted(s))
    n_p = len(pts)
    edges = [(pi, n_p + li) for li, line in enumerate(lines) for pi in sorted(line)]
    _W4_CACHE = (n_p + len(lines), edges)
    return _W4_CACHE


def symplectic_w5_base() -> tuple[int, list[tuple[int, int]]]:
    """Deterministic Levi incidence graph of symplectic generalized quadrangle W(5) over prime F_5.

    N = 2 * (5 + 1) * (5^2 + 1) = 312 vertices, 6-regular (936 edges), bipartite, exact girth = 8
    (zero 3-, 4-, 5-, 6-, and 7-cycles).
    """
    global _W5_CACHE
    if _W5_CACHE is not None:
        return _W5_CACHE
    q = 5
    pts: list[tuple[int, int, int, int]] = []
    for x0 in range(q):
        for x1 in range(q):
            for x2 in range(q):
                for x3 in range(q):
                    v = (x0, x1, x2, x3)
                    nz = next((c for c in v if c != 0), 0)
                    if nz == 1:
                        pts.append(v)

    def omega(a: tuple[int, int, int, int], b: tuple[int, int, int, int]) -> int:
        return (a[0] * b[1] - a[1] * b[0] + a[2] * b[3] - a[3] * b[2]) % q

    pt_idx = {p: i for i, p in enumerate(pts)}
    lines_set: set[frozenset[int]] = set()
    for i, a in enumerate(pts):
        for j in range(i + 1, len(pts)):
            b = pts[j]
            if omega(a, b) != 0:
                continue
            span: set[int] = set()
            for ca in range(q):
                for cb in range(q):
                    if ca == 0 and cb == 0:
                        continue
                    w = tuple((ca * a[k] + cb * b[k]) % q for k in range(4))
                    nz = next(c for c in w if c != 0)
                    inv = pow(nz, q - 2, q)
                    span.add(pt_idx[tuple((c * inv) % q for c in w)])
            lines_set.add(frozenset(span))
    lines = sorted(lines_set, key=lambda s: sorted(s))
    n_p = len(pts)
    edges = [(pi, n_p + li) for li, line in enumerate(lines) for pi in sorted(line)]
    _W5_CACHE = (n_p + len(lines), edges)
    return _W5_CACHE


def build_symplectic_w4_cracked(
    d_clutter: int,
    D: int,
    seed: int | np.random.SeedSequence,
    has_seam: bool = True,
    noise_sigma: float = 0.0,
    n_seam_edges: int = 32,
) -> dict[str, Any]:
    """Two copies of girth-8 W(4) (N = 340, d_s = 5) linked by `n_seam_edges` seam bridges + clutter.

    When `has_seam=True`, the 32 inter-copy bridges are Haar-scrambled (`kind = 1`) and the signal
    subgraph (`kind = 0`) is the disjoint union of two exact girth-8 copies of W(4).
    When `has_seam=False` (intact control), the 32 bridges carry flat crystal gauge (`kind = 0`).
    """
    rng = np.random.default_rng(seed)
    n0, e0 = symplectic_w4_base()
    N = 2 * n0
    edges: list[tuple[int, int]] = list(e0) + [(u + n0, v + n0) for u, v in e0]
    kinds: list[int] = [0] * len(edges)
    for i in range(n_seam_edges):
        edges.append((i, n0 + i))
        kinds.append(1 if has_seam else 0)
    existing = set(edges)
    for a, b in sample_approx_regular_clutter(N, d_clutter, existing, rng):
        edges.append((a, b))
        kinds.append(2)
    pin_sets = {
        "port_left": list(range(n_seam_edges, n_seam_edges + 32)),
        "port_right": list(range(n0 + n_seam_edges, n0 + n_seam_edges + 32)),
    }
    return _finalize_scrambled_graph(rng, N, edges, kinds, D, noise_sigma, pin_sets)


def build_symplectic_w5_intact(
    d_clutter: int,
    D: int,
    seed: int | np.random.SeedSequence,
    noise_sigma: float = 0.0,
) -> dict[str, Any]:
    """Single intact prime-field girth-8 symplectic quadrangle W(5) (N = 312, d_s = 6) + clutter."""
    rng = np.random.default_rng(seed)
    N, e0 = symplectic_w5_base()
    edges = list(e0)
    kinds = [0] * len(edges)
    existing = set(edges)
    for a, b in sample_approx_regular_clutter(N, d_clutter, existing, rng):
        edges.append((a, b))
        kinds.append(2)
    pin_sets = {
        "port_left": list(range(0, 32)),
        "port_right": list(range(156, 188)),
    }
    return _finalize_scrambled_graph(rng, N, edges, kinds, D, noise_sigma, pin_sets)


# ==============================================================================
# 3. Dynamic Non-Stationary 3D Moving & Healing Crack (Epoch 1 -> Epoch 2)
# ==============================================================================

def build_nonstationary_3d_cubic(
    Lx: int,
    Ly: int,
    Lz: int,
    d_clutter: int,
    D: int,
    seed: int | np.random.SeedSequence,
    noise_sigma: float = 0.30,
    stationary_control: bool = False,
) -> dict[str, Any]:
    """Non-stationary 3D cubic crystal with two planar crack locations (Crack A: x=2->3, Crack B: x=5->6).

    Edge kinds:
      0 = persistent bulk signal crystal bond (intact in BOTH Epoch 1 and Epoch 2)
      1 = Crack A plane (x=2->3): Haar-scrambled in Epoch 1, HEALS to crystal in Epoch 2
          (unless `stationary_control=True`, in which case Epoch 2 keeps `R2 = R1`)
      2 = Crack B plane (x=5->6): intact crystal in Epoch 1, OPENS to Haar-scrambled in Epoch 2
          (unless `stationary_control=True`)
      3 = persistent approximately `d_clutter`-regular Haar-random clutter edges

    Both `R1` and `R2` share the exact same hidden vertex permutation and sorted edge table.
    """
    rng = np.random.default_rng(seed)
    N = Lx * Ly * Lz
    edges: list[tuple[int, int]] = []
    kinds: list[int] = []
    existing: set[tuple[int, int]] = set()
    x_a = 2
    x_b = Lx - 3  # x = 5 on Lx = 8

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
                        if dx == 1 and x == x_a:
                            kinds.append(1)
                        elif dx == 1 and x == x_b:
                            kinds.append(2)
                        else:
                            kinds.append(0)

    for a, b in sample_approx_regular_clutter(N, d_clutter, existing, rng):
        edges.append((a, b))
        kinds.append(3)

    M = len(edges)
    src = np.array([e[0] for e in edges], dtype=np.int64)
    dst = np.array([e[1] for e in edges], dtype=np.int64)
    kind_arr = np.array(kinds, dtype=np.int64)

    g_true = rand_so_batch(rng, N, D)
    R_crystal = g_true[src] @ np.swapaxes(g_true[dst], 1, 2)
    if noise_sigma > 0.0:
        R_crystal = add_so_gauge_noise(rng, R_crystal, noise_sigma)
    R_rand_a = rand_so_batch(rng, int(np.sum(kind_arr == 1)), D)
    R_rand_b = rand_so_batch(rng, int(np.sum(kind_arr == 2)), D)
    R_clut = rand_so_batch(rng, int(np.sum(kind_arr == 3)), D)

    R1 = R_crystal.copy()
    R1[kind_arr == 1] = R_rand_a
    R1[kind_arr == 3] = R_clut

    if stationary_control:
        R2 = R1.copy()
    else:
        R2 = R_crystal.copy()
        R2[kind_arr == 2] = R_rand_b
        R2[kind_arr == 3] = R_clut

    perm = rng.permutation(N)
    inv_perm = np.empty(N, dtype=np.int64)
    inv_perm[perm] = np.arange(N)

    su = inv_perm[src]
    dv = inv_perm[dst]
    flip = su > dv
    R1_f = R1.copy()
    R2_f = R2.copy()
    R1_f[flip] = np.swapaxes(R1[flip], 1, 2)
    R2_f[flip] = np.swapaxes(R2[flip], 1, 2)
    src_f = np.where(flip, dv, su)
    dst_f = np.where(flip, su, dv)
    order = np.lexsort((dst_f, src_f))

    pin_sets = {
        "plane_1": [idx(1, y, z) for y in range(Ly) for z in range(Lz)],
        "plane_4": [idx(4, y, z) for y in range(Ly) for z in range(Lz)],
        "plane_6": [idx(Lx - 2, y, z) for y in range(Ly) for z in range(Lz)],
    }
    pins_out = {k: np.sort(inv_perm[np.asarray(v, dtype=np.int64)]) for k, v in pin_sets.items()}
    return {
        "N": N,
        "src": src_f[order],
        "dst": dst_f[order],
        "R1": np.ascontiguousarray(R1_f[order]),
        "R2": np.ascontiguousarray(R2_f[order]),
        "kind": kind_arr[order],
        "stationary_control": stationary_control,
        **pins_out,
    }


# ==============================================================================
# 4. Pre-Registered Task Manifest (DEV --smoke vs SEALED_CONFIRMATORY --confirm)
# ==============================================================================

def build_tasks(mode: str) -> list[WorldTask]:
    """Build deterministic, strictly seed-disjoint task manifests for `smoke` or `confirm`."""
    if mode not in ("smoke", "confirm"):
        raise ValueError(f"Unknown mode {mode!r}; expected 'smoke' or 'confirm'")
    is_conf = mode == "confirm"
    base = 1_250_000 if is_conf else 1_220_000
    tasks: list[WorldTask] = []

    def add_group(gate: str, subgate: str, offset: int, count: int, params: dict[str, Any]) -> None:
        for i in range(count):
            tasks.append(
                WorldTask(
                    gate=gate,
                    subgate=subgate,
                    name=f"{subgate}_r{i}",
                    seed=base + offset + i,
                    params=dict(params),
                )
            )

    # Gate 1: Foundations & Hard Noisy Fine-dt Audit
    tasks.append(
        WorldTask(
            gate="gate1",
            subgate="foundations",
            name="g1_foundations",
            seed=base + 100,
            params={},
        )
    )
    add_group(
        "gate1", "g1_dt_fine_dia111_noisy", 200, 4 if is_conf else 2,
        {"dc": 4, "D": 16, "sigma": 0.25, "r_eff": R_EFF_BASE},
    )
    add_group(
        "gate1", "g1_dt_fine_3d_high_noise", 300, 4 if is_conf else 2,
        {"Lx": LX_3D, "Ly": LY_3D, "Lz": LZ_3D, "dc": 6, "D": 16, "sigma": 0.85, "r_eff": R_EFF_HIGH_NOISE},
    )

    # Gate 2: Zero-Knob Rim-Stabilized Uncloaking & Macro-Scale 4k / 8k Head-to-Head
    add_group(
        "gate2", "g2_3d_4x_noisy", 1000, 8 if is_conf else 2,
        {"Lx": LX_3D, "Ly": LY_3D, "Lz": LZ_3D, "dc": 24, "D": 16, "sigma": 0.25},
    )
    add_group(
        "gate2", "g2_dia111_noisy", 1100, 8 if is_conf else 2,
        {"dc": 4, "D": 16, "sigma": 0.25},
    )
    add_group(
        "gate2", "g2_dia111_heavy", 1200, 8 if is_conf else 2,
        {"dc": 6, "D": 20, "sigma": 0.0},
    )
    add_group(
        "gate2", "g2_scale_4k_3d", 1300, 4 if is_conf else 1,
        {"Lx": 16, "Ly": 16, "Lz": 16, "dc": 12, "D": 8, "sigma": 0.30},
    )
    if is_conf:
        add_group(
            "gate2", "g2_scale_8k_3d", 1400, 3,
            {"Lx": 32, "Ly": 16, "Lz": 16, "dc": 12, "D": 8, "sigma": 0.30},
        )

    # Gate 3: Total Collapse of ALL Short-Cycle Holonomy (tri3, sq4, hex6) & Spectral Projectors
    add_group(
        "gate3", "g3_girth8_w4_cracked", 2000, 8 if is_conf else 2,
        {"dc": 10, "D": 16, "sigma": 0.25, "has_seam": True},
    )
    add_group(
        "gate3", "g3_girth8_w4_intact", 2100, 4 if is_conf else 2,
        {"dc": 10, "D": 16, "sigma": 0.25, "has_seam": False},
    )
    add_group(
        "gate3", "g3_girth8_w5_intact", 2200, 8 if is_conf else 2,
        {"dc": 12, "D": 16, "sigma": 0.25},
    )
    add_group(
        "gate3", "g3_3d_high_noise", 2300, 8 if is_conf else 2,
        {"Lx": LX_3D, "Ly": LY_3D, "Lz": LZ_3D, "dc": 6, "D": 16, "sigma": 0.85, "r_eff": R_EFF_HIGH_NOISE},
    )

    # Gate 4: Dynamic Non-Stationary Topology Tracking (Crack A Heals + Crack B Opens)
    add_group(
        "gate4", "g4_nonstationary_3d_d8", 3000, 8 if is_conf else 2,
        {"Lx": LX_3D, "Ly": LY_3D, "Lz": LZ_3D, "dc": 12, "D": 8, "sigma": 0.30, "stationary_control": False},
    )
    add_group(
        "gate4", "g4_nonstationary_3d_d16", 3100, 8 if is_conf else 2,
        {"Lx": LX_3D, "Ly": LY_3D, "Lz": LZ_3D, "dc": 16, "D": 16, "sigma": 0.25, "stationary_control": False},
    )
    add_group(
        "gate4", "g4_stationary_control", 3200, 4 if is_conf else 2,
        {"Lx": LX_3D, "Ly": LY_3D, "Lz": LZ_3D, "dc": 12, "D": 8, "sigma": 0.30, "stationary_control": True},
    )

    # Sanity-check split bounds & uniqueness
    lo, hi = (CONF_SEED_LO, CONF_SEED_HI) if is_conf else (DEV_SEED_LO, DEV_SEED_HI)
    seen_seeds: set[int] = set()
    for t in tasks:
        if not (lo <= t.seed <= hi):
            raise RuntimeError(f"Task {t.name} seed {t.seed} outside [{lo}, {hi}]")
        if t.seed in seen_seeds:
            raise RuntimeError(f"Duplicate seed {t.seed} in {mode} manifest")
        seen_seeds.add(t.seed)
    return tasks
