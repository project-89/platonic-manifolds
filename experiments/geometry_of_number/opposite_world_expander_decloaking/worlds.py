"""Deterministic, strictly seed-disjoint world & task builders for Experiment R-J20.

Split architecture (zero overlap, verified by structural invariant):
  - DEV (--smoke):            seeds in [810_000, 849_999]
  - SEALED_CONFIRMATORY:      seeds in [850_000, 899_999]

All derived seeds stay strictly inside their owning split range.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any
import numpy as np

DEV_SEED_LO = 810_000
DEV_SEED_HI = 849_999
CONF_SEED_LO = 850_000
CONF_SEED_HI = 899_999

# Locked physical operating parameters
R_EFF = 5.0
K_FLOOR = 1e-12

# Gate 2: Dense Merger Wall & Degree-Heterogeneous Fiedler-Failure Arena (N = 256)
G2_N = 256
G2_GAMMA_BIFURC = 0.36          # Inside (lambda_2(L_sym^mod) ~ 0.19..0.31, lambda_2(L_sym^exp) ~ 0.52)
G2_GAMMA_SUBBIF = 0.16          # Sub-bifurcation Theorem-4 energetic window (< lambda_2(L_sym^hom_dense) ~ 0.25)
G2_T_RAND = 180.0               # Horizon from 100% random initial phases
G2_T_THM4 = 100.0               # Horizon for Theorem-4 separated-cut energetic stability test
G2_DT = 0.04
G2_ETA_TH = 0.80
G2_ETA_K = 0.12                 # Phase-led (random phases organize before slow bonds prune)
G2_THM4_ETA_TH = 0.50
G2_THM4_ETA_K = 1.00            # Bond-led for Theorem-4 antipodal stability test

# Gates 3 & 4: Non-Abelian SO(D) Expander De-Cloaking on Zero-Cut Scrambled Graphs (L = 16, N = 256)
G3_L = 16
G3_N = G3_L * G3_L              # 256 sites; NN+NNN 2D cylinder has d_true = 8 bulk degree
G3A_D_LIST = (2, 3, 4, 6, 8)    # Dimensionality phase transition (Abelian U(1) -> Non-Abelian SO(8))
G3A_D_CLUT = 16                 # 2x denser expander clutter than buried 2D sheet
G3B_D_CLUT = 24                 # 3x denser expander clutter for seam vs intact vs pure-expander controls
G4_D_CLUT_LIST = (16, 24, 32, 40, 48)  # 2x, 3x, 4x, 5x, 6x heavy clutter stress sweep at D = 8
SO_DT = 0.05
SO_T_G3A = 100.0
SO_T_G3B = 110.0
SO_T_G4 = 110.0
SO_ETA_K = 0.60                 # Phase-led bond rate; frame rate scales linearly with D (eta_U = 1.0 * D)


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


def rand_so2_block_batch(rng: np.random.Generator, count: int, D: int) -> np.ndarray:
    """Draw `count` Haar-random commuting block-diagonal SO(2)^(D/2) matrices inside SO(D)."""
    if D % 2 != 0:
        raise ValueError(f"SO(2)^(D/2) requires even D, got {D}")
    k = D // 2
    th = rng.uniform(-np.pi, np.pi, size=(count, k))
    c, s = np.cos(th), np.sin(th)
    M = np.zeros((count, D, D), dtype=np.float64)
    for b in range(k):
        p = 2 * b
        M[:, p, p] = c[:, b]
        M[:, p, p + 1] = -s[:, b]
        M[:, p + 1, p] = s[:, b]
        M[:, p + 1, p + 1] = c[:, b]
    return M


def make_dense_sbm(N: int, d_in: float, d_out: float, seed: int, het: bool = False):
    """Build a completely vertex-scrambled dense 2-community SBM (with optional heavy degree
    heterogeneity, min degree >= 4). Returns (src, dst, labels) with zero coordinate hints."""
    rng = np.random.default_rng(seed)
    half = N // 2
    labels = np.zeros(N, dtype=np.int64)
    labels[half:] = 1
    if not het:
        w = np.ones(N, dtype=np.float64)
    else:
        # 25% low-degree (~5), 55% mid (~14), 20% hubs (~40) -> breaks plain unnormalized Fiedler L
        w = np.ones(N, dtype=np.float64)
        for grp in (0, 1):
            idx = np.where(labels == grp)[0]
            m = len(idx)
            w[idx[:int(0.25 * m)]] = 0.30
            w[idx[int(0.25 * m):int(0.80 * m)]] = 0.80
            w[idx[int(0.80 * m):]] = 2.425
        w = w / np.mean(w)

    p_in_base = d_in / (half - 1)
    p_out_base = d_out / half
    W = np.outer(w, w)
    same = np.equal.outer(labels, labels)
    P = np.clip(np.where(same, p_in_base * W, p_out_base * W), 0.0, 0.95)
    np.fill_diagonal(P, 0.0)
    U = rng.random((N, N))
    iu, ju = np.triu_indices(N, 1)
    mask = U[iu, ju] < P[iu, ju]
    src = iu[mask]
    dst = ju[mask]
    deg = np.bincount(np.concatenate([src, dst]), minlength=N)
    # Enforce min degree >= 4 using within-community connections
    extra_s, extra_d = [], []
    existing = set(zip(src.tolist(), dst.tolist()))
    for i in range(N):
        while deg[i] < 4:
            cand = int(rng.integers(0, half)) + (half if labels[i] == 1 else 0)
            if cand == i:
                continue
            a, b = (i, cand) if i < cand else (cand, i)
            if (a, b) in existing:
                continue
            existing.add((a, b))
            extra_s.append(a)
            extra_d.append(b)
            deg[i] += 1
            deg[cand] += 1
    if extra_s:
        src = np.concatenate([src, np.array(extra_s, dtype=np.int64)])
        dst = np.concatenate([dst, np.array(extra_d, dtype=np.int64)])
    pairs = np.unique(np.stack([src, dst], axis=1), axis=0)

    # Completely scramble vertex indices
    perm = rng.permutation(N)
    inv_perm = np.empty(N, dtype=np.int64)
    inv_perm[perm] = np.arange(N)
    s2 = inv_perm[pairs[:, 0]]
    d2 = inv_perm[pairs[:, 1]]
    src_s = np.minimum(s2, d2)
    dst_s = np.maximum(s2, d2)
    order = np.lexsort((dst_s, src_s))
    return src_s[order], dst_s[order], labels[perm]


def make_deg_matched_expander(src: np.ndarray, dst: np.ndarray, N: int, seed: int):
    """Configuration-model rewiring preserving the degree sequence (zero communities)."""
    rng = np.random.default_rng(seed)
    deg = np.bincount(np.concatenate([src, dst]), minlength=N)
    stubs = np.repeat(np.arange(N, dtype=np.int64), deg)
    rng.shuffle(stubs)
    half = len(stubs) // 2
    a = stubs[:half]
    b = stubs[half:2 * half]
    keep = a != b
    a, b = a[keep], b[keep]
    u = np.minimum(a, b)
    v = np.maximum(a, b)
    pairs = np.unique(np.stack([u, v], axis=1), axis=0)
    # Guarantee no vertex lost edges below min deg 3 due to self-loop/multi-edge removal
    deg_new = np.bincount(np.concatenate([pairs[:, 0], pairs[:, 1]]), minlength=N)
    existing = set(zip(pairs[:, 0].tolist(), pairs[:, 1].tolist()))
    ex_u, ex_v = [], []
    for i in range(N):
        while deg_new[i] < 3:
            cand = int(rng.integers(0, N))
            if cand == i:
                continue
            p0, p1 = (i, cand) if i < cand else (cand, i)
            if (p0, p1) in existing:
                continue
            existing.add((p0, p1))
            ex_u.append(p0)
            ex_v.append(p1)
            deg_new[i] += 1
            deg_new[cand] += 1
    if ex_u:
        pairs = np.vstack([pairs, np.stack([np.array(ex_u, dtype=np.int64), np.array(ex_v, dtype=np.int64)], axis=1)])
    order = np.lexsort((pairs[:, 1], pairs[:, 0]))
    return pairs[order, 0], pairs[order, 1]


def build_buried_nnn_sheet_in_expander(
    L: int,
    d_clutter: int,
    D: int,
    seed: int,
    has_seam: bool = True,
    pure_expander: bool = False,
    commuting_torus: bool = False,
):
    """Build an LxL periodic-y 2D NN+NNN cylinder (bulk degree 8, left pins x=0, right pins x=L-1)
    with optional non-gaugeable Haar-random frustrated gauge fault seam (independent W_e ~ Haar(G)
    on every seam edge so no relative frame rotation g_L^T g_R can gauge away the seam),
    buried in `d_clutter` Haar-random G expander edges per vertex, with completely scrambled
    vertex IDs (zero coordinates, zero edge labels).

    Here G = SO(D) when commuting_torus=False, or the Abelian maximal torus SO(2)^(D/2) subset SO(D)
    when commuting_torus=True (disentangling dimension D=8 from non-Abelian concentration).

    Returns (src, dst, R, kind, left_pins, right_pins, g_true_scrambled) where:
      kind == 0: buried healthy sheet edge
      kind == 1: buried frustrated seam edge
      kind == 2: dense Haar-random expander clutter edge
    """
    rng = np.random.default_rng(seed)
    N = L * L
    draw_group = rand_so2_block_batch if commuting_torus else rand_so_batch
    g_true = draw_group(rng, N, D)

    src_list: list[int] = []
    dst_list: list[int] = []
    R_list: list[np.ndarray] = []
    kind_list: list[int] = []

    if not pure_expander:
        x_seam = L // 2 - 1
        # Horizontal NN (dx=1, dy=0) + diagonal NNN (dx=1, dy=±1)
        for y in range(L):
            for x in range(L - 1):
                for dy in (0, 1, -1):
                    yn = (y + dy) % L
                    u = y * L + x
                    v = yn * L + (x + 1)
                    src_list.append(u)
                    dst_list.append(v)
                    if has_seam and x == x_seam:
                        W_e = draw_group(rng, 1, D)[0]
                        R_list.append(g_true[u] @ W_e @ g_true[v].T)
                        kind_list.append(1)
                    else:
                        R_list.append(g_true[u] @ g_true[v].T)
                        kind_list.append(0)
        # Vertical NN (dx=0, dy=1)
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

    existing = set(zip(src_list, dst_list))
    existing |= set(zip(dst_list, src_list))
    n_clutter_target = (N * d_clutter) // 2
    clut_u: list[int] = []
    clut_v: list[int] = []
    while len(clut_u) < n_clutter_target:
        u = int(rng.integers(0, N))
        v = int(rng.integers(0, N))
        if u == v or (u, v) in existing:
            continue
        if u > v:
            u, v = v, u
        existing.add((u, v))
        existing.add((v, u))
        clut_u.append(u)
        clut_v.append(v)
    R_clut = draw_group(rng, len(clut_u), D)
    src_list.extend(clut_u)
    dst_list.extend(clut_v)
    R_list.extend(list(R_clut))
    kind_list.extend([2] * len(clut_u))

    src = np.array(src_list, dtype=np.int64)
    dst = np.array(dst_list, dtype=np.int64)
    R = np.stack(R_list, axis=0)
    kind = np.array(kind_list, dtype=np.int64)

    # Completely scramble vertex IDs (edge direction preserved to match R_e = g_src W g_dst^T)
    perm = rng.permutation(N)
    inv_perm = np.empty(N, dtype=np.int64)
    inv_perm[perm] = np.arange(N)
    src_s = inv_perm[src]
    dst_s = inv_perm[dst]
    # Also scramble edge order so simulator receives zero positional ordering hints!
    e_perm = rng.permutation(len(src_s))
    src_s = src_s[e_perm]
    dst_s = dst_s[e_perm]
    R = R[e_perm]
    kind = kind[e_perm]

    left_s = inv_perm[np.array([y * L for y in range(L)], dtype=np.int64)]
    right_s = inv_perm[np.array([y * L + (L - 1) for y in range(L)], dtype=np.int64)]
    return src_s, dst_s, R, kind, left_s, right_s, g_true[perm]


def build_tasks(mode: str, seed_offset: int = 0) -> list[WorldTask]:
    """Generate the complete ordered list of tasks for DEV (--smoke) or SEALED_CONFIRMATORY."""
    if mode == "DEV":
        base = DEV_SEED_LO + seed_offset
        n_g2 = 6
        n_g3a = 3
        n_g3b = 5
        n_g4 = 3
    elif mode == "SEALED_CONFIRMATORY":
        base = CONF_SEED_LO + seed_offset
        n_g2 = 12
        n_g3a = 6
        n_g3b = 6
        n_g4 = 6
    else:
        raise ValueError(f"Unknown mode: {mode}")

    tasks: list[WorldTask] = []

    # ---- Gate 1: Foundations & Formal-Law Audits (7 tasks) ----
    tasks.append(WorldTask("gate1", "spot", "g1_spot_checks", base + 1, {}))
    for i in range(2):
        tasks.append(WorldTask("gate1", "ode_u1_bal", f"g1_ode_u1_bal_{i}", base + 101 + i, {"N": 64}))
    for i in range(2):
        tasks.append(WorldTask("gate1", "ode_so8", f"g1_ode_so8_{i}", base + 111 + i, {"N": 16, "D": 8}))
    for i in range(2):
        tasks.append(WorldTask("gate1", "fixed_frust_ext", f"g1_fixed_frust_ext_{i}", base + 121 + i, {"N": 64, "D": 8, "d_clutter": 12}))

    # ---- Gate 2: Opposite World I — Dense Merger Wall & Degree-Heterogeneous SBM (5 regimes + Thm 4 sub-bifurc) ----
    g2_specs = [
        ("hom_wall",  10.5, 1.5, False, False, 1000),
        ("hom_dense", 14.0, 2.5, False, False, 1200),
        ("het_hard",  13.0, 3.0, True,  False, 1400),
        ("exp_hom",   14.0, 2.5, False, True,  1600),
        ("exp_het",   13.0, 3.0, True,  True,  1800),
    ]
    for rname, d_in, d_out, het, is_exp, off in g2_specs:
        for rep in range(n_g2):
            tasks.append(WorldTask(
                "gate2",
                "dense_balanced",
                f"g2_{rname}_r{rep}",
                base + off + rep * 10,
                {
                    "regime": rname,
                    "N": G2_N,
                    "d_in": d_in,
                    "d_out": d_out,
                    "het": het,
                    "is_expander": is_exp,
                    "init_seed": base + off + rep * 10 + 1,
                    "rewire_seed": base + off + rep * 10 + 2,
                },
            ))
    # Gate 2B: Theorem-4 Sub-Bifurcation Energetic Pruning Advantage on hom_dense at gamma/K* = 0.16
    for rep in range(n_g2):
        tasks.append(WorldTask(
            "gate2",
            "thm4_subbif",
            f"g2_thm4_subbif_r{rep}",
            base + 2000 + rep * 10,
            {
                "N": G2_N,
                "d_in": 14.0,
                "d_out": 2.5,
                "gamma_ratio": G2_GAMMA_SUBBIF,
                "jitter_seed": base + 2000 + rep * 10 + 1,
            },
        ))

    # ---- Gate 3A: Non-Abelian SO(D) Dimensionality Phase Transition (D = 2, 3, 4, 6, 8 at dc = 16) ----
    for di, D in enumerate(G3A_D_LIST):
        off = 4000 + di * 200
        for rep in range(n_g3a):
            tasks.append(WorldTask(
                "gate3",
                "dim_sweep",
                f"g3a_D{D}_r{rep}",
                base + off + rep * 10,
                {
                    "L": G3_L,
                    "D": D,
                    "d_clutter": G3A_D_CLUT,
                    "has_seam": True,
                    "pure_expander": False,
                    "init_seed": base + off + rep * 10 + 1,
                },
            ))

    # ---- Gate 3B: Causal Controls at D = 8, dc = 24 (Seam vs Intact vs Pure Expander NULL vs Commuting SO(2)^4) ----
    g3b_specs = [
        ("seam_sheet",         True,  False, False, 6000),
        ("intact_sheet",       False, False, False, 6200),
        ("pure_expander_null", False, True,  False, 6400),
        ("commuting_so2x4_D8", True,  False, True,  6600),
    ]
    for cname, has_seam, pure_exp, comm_torus, off in g3b_specs:
        for rep in range(n_g3b):
            tasks.append(WorldTask(
                "gate3",
                "controls",
                f"g3b_{cname}_r{rep}",
                base + off + rep * 10,
                {
                    "control": cname,
                    "L": G3_L,
                    "D": 8,
                    "d_clutter": G3B_D_CLUT,
                    "has_seam": has_seam,
                    "pure_expander": pure_exp,
                    "commuting_torus": comm_torus,
                    "init_seed": base + off + rep * 10 + 1,
                },
            ))

    # ---- Gate 4: Heavy-Clutter Stress (dc = 16, 24, 32, 40, 48) vs Frozen SO(8) & Static Spectral ----
    for ci, dc in enumerate(G4_D_CLUT_LIST):
        off = 8000 + ci * 200
        for rep in range(n_g4):
            tasks.append(WorldTask(
                "gate4",
                "heavy_clutter",
                f"g4_dc{dc}_r{rep}",
                base + off + rep * 10,
                {
                    "L": G3_L,
                    "D": 8,
                    "d_clutter": dc,
                    "has_seam": True,
                    "pure_expander": False,
                    "init_seed": base + off + rep * 10 + 1,
                },
            ))

    return tasks


def verify_split_disjointness() -> dict[str, int]:
    """Verify strict seed disjointness between DEV and SEALED_CONFIRMATORY splits."""
    dev_tasks = build_tasks("DEV")
    conf_tasks = build_tasks("SEALED_CONFIRMATORY")

    def collect_seeds(tlist: list[WorldTask], lo: int, hi: int) -> set[int]:
        out: set[int] = set()
        for t in tlist:
            for s in [t.seed] + [v for k, v in t.params.items() if k.endswith("_seed")]:
                if not (lo <= s <= hi):
                    raise ValueError(f"Seed {s} in {t.name} outside [{lo}, {hi}]")
                out.add(int(s))
        return out

    dev_seeds = collect_seeds(dev_tasks, DEV_SEED_LO, DEV_SEED_HI)
    conf_seeds = collect_seeds(conf_tasks, CONF_SEED_LO, CONF_SEED_HI)
    if dev_seeds & conf_seeds:
        raise ValueError(f"Seed overlap detected between DEV and CONFIRM: {dev_seeds & conf_seeds}")
    return {
        "dev_task_count": len(dev_tasks),
        "dev_unique_seeds": len(dev_seeds),
        "confirm_task_count": len(conf_tasks),
        "confirm_unique_seeds": len(conf_seeds),
    }
