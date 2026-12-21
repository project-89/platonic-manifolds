"""Pure-physics 3D cross-motif geometry, normal-bundle resolvent transport,
core-agnostic 3D-vs-2D metric distortion, living richness CLR cavity, and
exact finite-sample inference for M3D-23 (ring3d01).

Zero neural networks. Zero stereochemistry flags, CIP calls, cohort identifiers,
ground-truth indices, or partner molecules enter any feature extractor.

Three-Rung Zero-Recalibration Transfer Physics Ladder (Alkene A -> Saturated Ring B):
  Rung 1 (Global 3D Baseline): M3D-22 reflection-even channels (R3D_EffRes, Spec3D_BurgHeat,
      Shape3D_Fold) + Blind_2D + Chiral3D_Clifford + Rg_only + R3_shell3_only.
  Rung 2 (Core-Agnostic 3D-vs-2D Spectral/Metric Distortion, 86 features):
      Dimensionless bond length scale ell, Gaussian 3D Laplacians at sigma/ell in {1.5, 2.5, 4.0},
      mean-eigenvalue normalized Laplacians L_tilde = ((n-1)/Tr(L)) L, shell stats (2, 3, 4, >=5)
      of d_3D/(ell * d_2D) and R_3D/R_2D, heat & resolvent excesses Delta_H(beta) & Delta_R(gamma)
      at {0.2, 0.5, 1.5}, and 4 shell-presence indicators. Evaluated raw AND with mean-only
      unlabeled Cohort B anchor alignment (preserving raw paired ranking identically).
  Rung 3 (Unified Resolvent Normal-Bundle Transport, Lean 4 Proven in NormalBundleTransport.lean):
      Immutable stereo-blind graph input -> stereo-blind 2D rigid core enumeration (acyclic
      disubstituted C=C edges + chordless nonaromatic 5/6-rings with single ring bonds) ->
      ONE smooth analytic 3x3 resolvent solve b_u = (Sigma_S + tau I)^{-1} e_u (tau = 0.02 A^2,
      p = 2), kappa_perp = (b_u . b_v) / (||b_u|| ||b_v||), x = -kappa_perp (trans = +1, cis = -1).
      Equal-weight averaging across all eligible tuples (zero cherry-picking) and K=4 conformers.
"""
from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
from rdkit import Chem
from scipy.linalg import cho_factor, cho_solve, eigh, expm
from scipy.special import i0e, i1e

# Reuse M3D-22 exact audited low-level channel & spectral primitives
from .stereo3d_physics import (
    BURG_ALPHA,
    DOSE_GRID,
    DOSE_GRID_N,
    LAM_RIDGE,
    ODE_DT,
    ODE_STEPS,
    STATIC_WIDTH,
    _clr_mobility,
    _group_index_list,
    _rbf_kernel,
    build_channel_kernels,
    build_cross_channel_kernels,
    calibrate_and_score_binary,
    combine_channel_kernels,
    extract_conformer_3d_features,
    extract_molecule_averaged_features,
    fit_balanced_binary_ridge,
    fit_burg_resolvent_anchors,
    fit_cc_phalf_and_insert,
    fit_gamma_matched_static,
    fit_static_eigh_and_insert,
    grouped_press_and_grad,
    insert_queries_conditional_burg,
    integrate_living_richness_clr,
    predict_kernel_ridge_with_intercept,
    standardize_channel_from_anchors,
)

# Locked M3D-23 physics constants (Astra Stage-1 Co-Design Sec. 1)
NB_TAU = 0.02  # A^2 (locked p=2, tau=0.02)
METRIC_SIGMA_RATIOS = (1.5, 2.5, 4.0)
METRIC_OP_SCALES = (0.2, 0.5, 1.5)
METRIC_RATIO_DIM = 86  # 16 dist + 48 resistance + 18 op excess + 4 shell presence

LIVING_CHANNELS_M3D23 = (
    "Blind_2D",
    "Global_Spec3D",
    "Metric3D_2D_Ratio",
    "NormalBundle_Resolvent",
    "Chiral3D_Clifford",
)


# ---------------------------------------------------------------------------
# Immutable Stereo-Blind Graph Input (Zero Stereochemistry / Zero Labels)
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class StereoBlindGraph:
    """Immutable stereo-flag-blind molecular graph + 3D heavy-atom coordinates."""
    coords: np.ndarray               # (n, 3) float64 heavy-atom coordinates
    atomic_nums: Tuple[int, ...]     # length n
    explicit_h_counts: Tuple[int, ...]  # length n (total H attached to each heavy atom)
    is_aromatic: Tuple[bool, ...]    # length n (2D aromaticity from stereo-stripped graph)
    bonds: Tuple[Tuple[int, int, float, bool], ...]  # (i, j, bond_order, bond_is_aromatic), i < j
    adj_2d: np.ndarray               # (n, n) float64 unweighted 2D heavy-atom adjacency
    dist_2d: np.ndarray              # (n, n) int32 2D shortest-path distances


def build_stereo_blind_graph(mol_with_conf: Chem.Mol, conf_id: int) -> StereoBlindGraph:
    """Strip ALL stereochemistry metadata BEFORE extracting immutable graph + 3D coords."""
    # Extract 3D coordinates and heavy-atom hydrogen counts cleanly without touching stereo tags
    mol_no_h = Chem.RemoveHs(Chem.Mol(mol_with_conf))
    Chem.RemoveStereochemistry(mol_no_h)
    n = mol_no_h.GetNumAtoms()
    conf = mol_no_h.GetConformer(conf_id)
    coords = np.array(
        [[conf.GetAtomPosition(i).x, conf.GetAtomPosition(i).y, conf.GetAtomPosition(i).z] for i in range(n)],
        dtype=np.float64,
    )
    coords.setflags(write=False)

    atomic_nums = tuple(int(mol_no_h.GetAtomWithIdx(i).GetAtomicNum()) for i in range(n))
    explicit_h = tuple(int(mol_no_h.GetAtomWithIdx(i).GetTotalNumHs(includeNeighbors=True)) for i in range(n))
    is_arom = tuple(bool(mol_no_h.GetAtomWithIdx(i).GetIsAromatic()) for i in range(n))

    adj = np.zeros((n, n), dtype=np.float64)
    bonds_list: List[Tuple[int, int, float, bool]] = []
    for b in mol_no_h.GetBonds():
        i, j = int(b.GetBeginAtomIdx()), int(b.GetEndAtomIdx())
        if i > j:
            i, j = j, i
        bo = float(b.GetBondTypeAsDouble())
        ba = bool(b.GetIsAromatic())
        bonds_list.append((i, j, bo, ba))
        adj[i, j] = 1.0
        adj[j, i] = 1.0
    bonds_list.sort()
    adj.setflags(write=False)

    d2 = np.asarray(Chem.GetDistanceMatrix(mol_no_h), dtype=np.int32)
    d2.setflags(write=False)

    return StereoBlindGraph(
        coords=coords,
        atomic_nums=atomic_nums,
        explicit_h_counts=explicit_h,
        is_aromatic=is_arom,
        bonds=tuple(bonds_list),
        adj_2d=adj,
        dist_2d=d2,
    )


def build_stereo_blind_graph_2d(mol_in: Chem.Mol) -> StereoBlindGraph:
    """Build 2D-only StereoBlindGraph (zero coordinates) for stereo-blind core enumeration."""
    mol_no_h = Chem.RemoveHs(Chem.Mol(mol_in))
    Chem.RemoveStereochemistry(mol_no_h)
    n = mol_no_h.GetNumAtoms()
    coords = np.zeros((n, 3), dtype=np.float64)
    coords.setflags(write=False)

    atomic_nums = tuple(int(mol_no_h.GetAtomWithIdx(i).GetAtomicNum()) for i in range(n))
    explicit_h = tuple(int(mol_no_h.GetAtomWithIdx(i).GetTotalNumHs(includeNeighbors=True)) for i in range(n))
    is_arom = tuple(bool(mol_no_h.GetAtomWithIdx(i).GetIsAromatic()) for i in range(n))

    adj = np.zeros((n, n), dtype=np.float64)
    bonds_list: List[Tuple[int, int, float, bool]] = []
    for b in mol_no_h.GetBonds():
        i, j = int(b.GetBeginAtomIdx()), int(b.GetEndAtomIdx())
        if i > j:
            i, j = j, i
        bo = float(b.GetBondTypeAsDouble())
        ba = bool(b.GetIsAromatic())
        bonds_list.append((i, j, bo, ba))
        adj[i, j] = 1.0
        adj[j, i] = 1.0
    bonds_list.sort()
    adj.setflags(write=False)

    d2 = np.asarray(Chem.GetDistanceMatrix(mol_no_h), dtype=np.int32)
    d2.setflags(write=False)

    return StereoBlindGraph(
        coords=coords,
        atomic_nums=atomic_nums,
        explicit_h_counts=explicit_h,
        is_aromatic=is_arom,
        bonds=tuple(bonds_list),
        adj_2d=adj,
        dist_2d=d2,
    )


# ---------------------------------------------------------------------------
# Rung 2: Core-Agnostic 3D-vs-2D Spectral & Metric Distortion (86 Features)
# ---------------------------------------------------------------------------

def _normalized_laplacian_and_effres(W: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute mean-eigenvalue normalized Laplacian L_tilde = ((n-1)/Tr(L)) L,
    its eigenvalues, and exact pairwise effective resistance matrix R_ij = L_tilde^+_{ii}+L_tilde^+_{jj}-2 L_tilde^+_{ij}.
    """
    n = W.shape[0]
    W_sym = 0.5 * (W + W.T)
    np.fill_diagonal(W_sym, 0.0)
    deg = W_sym.sum(axis=1)
    L = np.diag(deg) - W_sym
    tr = float(np.trace(L))
    if n <= 1 or tr <= 1e-12:
        return np.zeros((n, n), dtype=np.float64), np.zeros(n, dtype=np.float64), np.zeros((n, n), dtype=np.float64)
    scale = float(n - 1) / tr
    L_tilde = scale * L
    L_tilde = 0.5 * (L_tilde + L_tilde.T)
    evals, evecs = eigh(L_tilde)
    # Exact pseudoinverse on nonzero eigenmodes (connected graph -> evals[0] ~ 0)
    mask = evals > 1e-10
    inv_ev = np.zeros_like(evals)
    inv_ev[mask] = 1.0 / evals[mask]
    L_pinv = (evecs * inv_ev[None, :]) @ evecs.T
    diag_p = np.diag(L_pinv)
    R = np.maximum(diag_p[:, None] + diag_p[None, :] - 2.0 * L_pinv, 0.0)
    np.fill_diagonal(R, 0.0)
    return L_tilde, evals, R


def _shell_stats_4(vals: np.ndarray) -> Tuple[float, float, float, float]:
    if vals.size == 0:
        return (0.0, 0.0, 0.0, 0.0)
    return (
        float(np.mean(vals)),
        float(np.std(vals)),
        float(np.min(vals)),
        float(np.max(vals)),
    )


def compute_metric_ratio_3d2d(g: StereoBlindGraph) -> np.ndarray:
    """Core-agnostic 86-feature 3D-vs-2D spectral & metric distortion channel.

    Uses ONLY heavy-atom coordinates and the unweighted stereo-stripped 2D bond graph.
    Zero ring membership, double-bond identification, or attachment selection enters!
    """
    coords = g.coords
    n = coords.shape[0]
    diff = coords[:, None, :] - coords[None, :, :]
    D3 = np.sqrt(np.maximum(np.sum(diff * diff, axis=-1), 0.0))
    D2 = g.dist_2d

    # Mean covalent bond length ell = (1/|E|) sum_{(i,j) in E} d3_{ij}
    edge_dists = [float(D3[i, j]) for (i, j, _bo, _ba) in g.bonds]
    ell = float(np.mean(edge_dists)) if edge_dists else 1.5
    ell = max(ell, 1e-6)

    # Normalized unweighted 2D bond Laplacian & effective resistance
    _, evals_2d, R2 = _normalized_laplacian_and_effres(g.adj_2d)

    # Precompute upper-triangle shell masks: shells 2, 3, 4, >=5
    iu, ju = np.triu_indices(n, k=1)
    d2_u = D2[iu, ju]
    d3_u = D3[iu, ju]
    r2_u = R2[iu, ju]
    shell_masks = [
        d2_u == 2,
        d2_u == 3,
        d2_u == 4,
        d2_u >= 5,
    ]
    presence = [1.0 if bool(np.any(m)) else 0.0 for m in shell_masks]

    feats: List[float] = []

    # 1. Dimensionless Euclidean-to-path distance ratios d3 / (ell * d2): 4 shells * 4 = 16
    dist_ratio_u = d3_u / (ell * np.maximum(d2_u.astype(np.float64), 1.0))
    for m in shell_masks:
        feats.extend(_shell_stats_4(dist_ratio_u[m]))

    # 2. Resistance ratios R3/R2 (3 scales * 4 shells * 4 = 48) + operator excesses (3 * 6 = 18)
    op_feats: List[float] = []
    for sr in METRIC_SIGMA_RATIOS:
        sig = sr * ell
        W3 = np.exp(-0.5 * (D3 / sig) ** 2)
        np.fill_diagonal(W3, 0.0)
        _, evals_3d, R3 = _normalized_laplacian_and_effres(W3)
        r3_u = R3[iu, ju]
        valid_r2 = r2_u > 1e-10
        ratio_r = np.zeros_like(r3_u)
        ratio_r[valid_r2] = r3_u[valid_r2] / r2_u[valid_r2]
        for m in shell_masks:
            mm = m & valid_r2
            feats.extend(_shell_stats_4(ratio_r[mm]))

        # Heat trace excess: (1/n) Tr(exp(-beta L_tilde_3D) - exp(-beta L_tilde_2D))
        for beta in METRIC_OP_SCALES:
            h3 = float(np.mean(np.exp(-beta * np.maximum(evals_3d, 0.0))))
            h2 = float(np.mean(np.exp(-beta * np.maximum(evals_2d, 0.0))))
            op_feats.append(h3 - h2)
        # Resolvent trace excess: (1/n) Tr((I + gamma L_tilde_3D)^{-1} - (I + gamma L_tilde_2D)^{-1})
        for gam in METRIC_OP_SCALES:
            res3 = float(np.mean(1.0 / (1.0 + gam * np.maximum(evals_3d, 0.0))))
            res2 = float(np.mean(1.0 / (1.0 + gam * np.maximum(evals_2d, 0.0))))
            op_feats.append(res3 - res2)

    feats.extend(op_feats)
    feats.extend(presence)
    arr = np.asarray(feats, dtype=np.float64)
    if arr.shape != (METRIC_RATIO_DIM,):
        raise RuntimeError(f"Expected {METRIC_RATIO_DIM} metric_ratio_3d2d features, got {arr.shape}")
    return arr


# ---------------------------------------------------------------------------
# Rung 3: Stereo-Blind Rigid Core Enumeration & Resolvent Normal-Bundle Transport
# ---------------------------------------------------------------------------

def _canonical_cycle(cyc: Sequence[int]) -> Tuple[int, ...]:
    """Deduplicate a cycle up to cyclic rotation and reversal (atom-order canonical)."""
    c = list(cyc)
    m = len(c)
    rots = [tuple(c[i:] + c[:i]) for i in range(m)]
    cr = list(reversed(c))
    rots.extend(tuple(cr[i:] + cr[:i]) for i in range(m))
    return min(rots)


def _find_chordless_cycles_up_to(
    g: StereoBlindGraph,
    max_len: int = 7,
    allowed_vertices: Optional[set] = None,
) -> List[Tuple[int, ...]]:
    """Enumerate ALL chordless (induced) cycles of length 3..max_len in the full 2D heavy-atom graph.
    Purely 2D graph topology, strictly atom-order invariant (zero stereo flags).
    """
    n = len(g.atomic_nums)
    adj_all: List[set] = [set() for _ in range(n)]
    for i, j, _bo, _ba in g.bonds:
        adj_all[i].add(j)
        adj_all[j].add(i)

    # Restrict search to biconnected / ring-capable vertices (degree >= 2) for speed with 100% identical output
    active = allowed_vertices if allowed_vertices is not None else {u for u in range(n) if len(adj_all[u]) >= 2}
    adj_sub: List[List[int]] = [sorted(w for w in adj_all[u] if w in active) for u in range(n)]

    found: set = set()

    def _dfs(start: int, cur: int, path: List[int]) -> None:
        plen = len(path)
        for nb in adj_sub[cur]:
            if nb == start and plen >= 3:
                pset = set(path)
                is_chordless = True
                for idx_a, u in enumerate(path):
                    u_prev = path[(idx_a - 1) % plen]
                    u_next = path[(idx_a + 1) % plen]
                    for w in adj_all[u]:
                        if w in pset and w != u_prev and w != u_next:
                            is_chordless = False
                            break
                    if not is_chordless:
                        break
                if is_chordless:
                    found.add(_canonical_cycle(path))
            elif nb > start and nb not in path and plen < max_len:
                has_early_chord = False
                for prev in path[1:-1]:
                    if prev in adj_all[nb]:
                        has_early_chord = True
                        break
                if not has_early_chord:
                    _dfs(start, nb, path + [nb])

    for s in sorted(active):
        if len(adj_sub[s]) >= 2:
            _dfs(s, s, [s])

    return sorted(found)


def _find_chordless_nonaromatic_rings(g: StereoBlindGraph) -> List[Tuple[int, ...]]:
    """Enumerate all chordless 5- and 6-cycles of nonaromatic atoms with single ring bonds,
    independent of atom ordering. Purely 2D graph topology (zero stereo flags).
    """
    n = len(g.atomic_nums)
    adj_all: List[set] = [set() for _ in range(n)]
    adj_sn: List[List[int]] = [[] for _ in range(n)]
    for i, j, bo, ba in g.bonds:
        adj_all[i].add(j)
        adj_all[j].add(i)
        if (not ba) and abs(bo - 1.0) < 1e-6 and (not g.is_aromatic[i]) and (not g.is_aromatic[j]):
            adj_sn[i].append(j)
            adj_sn[j].append(i)
    for u in range(n):
        adj_sn[u].sort()

    found: set = set()

    def _dfs(start: int, cur: int, path: List[int]) -> None:
        plen = len(path)
        for nb in adj_sn[cur]:
            if nb == start and plen in (5, 6):
                pset = set(path)
                is_chordless = True
                for idx_a, u in enumerate(path):
                    u_prev = path[(idx_a - 1) % plen]
                    u_next = path[(idx_a + 1) % plen]
                    for w in adj_all[u]:
                        if w in pset and w != u_prev and w != u_next:
                            is_chordless = False
                            break
                    if not is_chordless:
                        break
                if is_chordless:
                    found.add(_canonical_cycle(path))
            elif nb > start and nb not in path and plen < 6:
                has_early_chord = False
                for prev in path[1:-1]:
                    if prev in adj_all[nb]:
                        has_early_chord = True
                        break
                if not has_early_chord:
                    _dfs(start, nb, path + [nb])

    for s in range(n):
        if len(adj_sn[s]) >= 2:
            _dfs(s, s, [s])
    return sorted(found)


def extract_stereo_blind_cores(g: StereoBlindGraph) -> Dict[str, object]:
    """Extract all eligible rigid 2D-graph core tuples strictly stereo-flag-blind.

    Eligibility (Astra Stage-1 Co-Design Sec. 1):
      - Alkene core: acyclic C=C edge with exactly 1 H and 1 external heavy neighbor at each endpoint.
      - Ring core: chordless 5/6-cycle of nonaromatic atoms with single ring bonds (incl. heterocycles).
        Eligible ring attachment site: carbon (Z=6) with 1 H, exactly 1 external heavy neighbor,
        and NOT belonging to any other cycle (no shared-ring junction).
      - Candidate tuple: (kind, core_atoms_tuple, (a1, b1), (a2, b2)) with a1 < a2.
    """
    n = len(g.atomic_nums)
    adj_all: List[List[int]] = [[] for _ in range(n)]
    bond_map: Dict[Tuple[int, int], Tuple[float, bool]] = {}
    for i, j, bo, ba in g.bonds:
        adj_all[i].append(j)
        adj_all[j].append(i)
        bond_map[(i, j)] = (bo, ba)
        bond_map[(j, i)] = (bo, ba)

    # Identify all ring atoms & ring membership counts using pure 2D graph cycles (up to all cycles)
    # Specifically detect edges in any cycle via BFS removing that edge (exact bridge test!)
    in_any_ring_edge: Dict[Tuple[int, int], bool] = {}
    for i, j, _bo, _ba in g.bonds:
        # BFS from i to j without edge (i, j)
        vis = {i}
        queue = [i]
        reached = False
        while queue and not reached:
            u = queue.pop(0)
            for w in adj_all[u]:
                if (u == i and w == j) or (u == j and w == i):
                    continue
                if w == j:
                    reached = True
                    break
                if w not in vis:
                    vis.add(w)
                    queue.append(w)
        in_any_ring_edge[(i, j)] = reached
        in_any_ring_edge[(j, i)] = reached

    chordless_rings = _find_chordless_nonaromatic_rings(g)
    # Count ring-edge degree for each atom (bridge-filtered)
    ring_edge_deg = [sum(1 for w in adj_all[u] if in_any_ring_edge[(u, w)]) for u in range(n)]
    # Only compute full induced-cycle membership up to length 8 when at least one candidate 5/6-ring exists!
    chordless_membership = [0] * n
    if chordless_rings:
        ring_verts = {u for u in range(n) if ring_edge_deg[u] >= 2}
        all_chordless = _find_chordless_cycles_up_to(g, max_len=8, allowed_vertices=ring_verts)
        for cyc in all_chordless:
            for u in cyc:
                chordless_membership[u] += 1

    tuples_out: List[Dict[str, object]] = []

    # 1. Eligible acyclic C=C cores
    n_alkene_cores = 0
    for i, j, bo, ba in g.bonds:
        if ba or abs(bo - 2.0) > 1e-6:
            continue
        if in_any_ring_edge[(i, j)]:
            continue
        if g.atomic_nums[i] != 6 or g.atomic_nums[j] != 6:
            continue
        if g.explicit_h_counts[i] != 1 or g.explicit_h_counts[j] != 1:
            continue
        ext_i = [w for w in adj_all[i] if w != j]
        ext_j = [w for w in adj_all[j] if w != i]
        if len(ext_i) != 1 or len(ext_j) != 1:
            continue
        n_alkene_cores += 1
        tuples_out.append({
            "kind": "alkene",
            "core": (i, j),
            "site1": (i, ext_i[0]),
            "site2": (j, ext_j[0]),
        })

    # 2. Eligible chordless 5/6 non-aromatic ring cores
    n_ring_cores = 0
    for cyc in chordless_rings:
        cset = set(cyc)
        eligible_sites: List[Tuple[int, int]] = []
        for a in sorted(cyc):
            if g.atomic_nums[a] != 6:
                continue
            if g.explicit_h_counts[a] != 1:
                continue
            # Must belong ONLY to this cycle (neither fused/spiro junction nor bridged bicyclic atom!)
            if ring_edge_deg[a] != 2 or chordless_membership[a] != 1:
                continue
            ext = [w for w in adj_all[a] if w not in cset]
            if len(ext) != 1:
                continue
            eligible_sites.append((a, ext[0]))
        if len(eligible_sites) >= 2:
            n_ring_cores += 1
            for p_idx in range(len(eligible_sites)):
                for q_idx in range(p_idx + 1, len(eligible_sites)):
                    tuples_out.append({
                        "kind": "ring",
                        "core": cyc,
                        "site1": eligible_sites[p_idx],
                        "site2": eligible_sites[q_idx],
                    })

    # Count spectator rings / unsaturated bonds purely from 2D graph
    n_any_ring_edges = sum(1 for (i, j, _, _) in g.bonds if in_any_ring_edge[(i, j)])
    n_arom_atoms = sum(1 for a in g.is_aromatic if a)
    n_double_bonds = sum(1 for (_, _, bo, ba) in g.bonds if (not ba) and abs(bo - 2.0) < 1e-6)

    return {
        "tuples": tuples_out,
        "n_tuples": len(tuples_out),
        "n_alkene_cores": n_alkene_cores,
        "n_ring_cores": n_ring_cores,
        "n_chordless_56_rings": len(chordless_rings),
        "n_arom_atoms": n_arom_atoms,
        "n_double_bonds": n_double_bonds,
        "has_spectator_structure": bool(
            (n_arom_atoms > 0)
            or (len(chordless_rings) > n_ring_cores)
            or (n_double_bonds > n_alkene_cores)
            or (n_any_ring_edges > sum(len(c) for c in chordless_rings))
        ),
    }


def score_normal_bundle_tuple(
    coords: np.ndarray,
    core: Sequence[int],
    site1: Tuple[int, int],
    site2: Tuple[int, int],
    tau: float = NB_TAU,
) -> Dict[str, float]:
    """Compute exact p=2 resolvent normal-bundle transport score on ONE tuple.

    Uses two linear solves (NormalBundleTransport.lean Thm 6):
        Sigma_S = (1/|S|) sum_{i in S} (r_i - r_bar)(r_i - r_bar)^T
        b_u = (Sigma_S + tau I)^{-1} e_u,   b_v = (Sigma_S + tau I)^{-1} e_v
        kappa_perp = (b_u . b_v) / (||b_u|| ||b_v||),   x = -kappa_perp  (trans = +1, cis = -1).
    Also returns exact core eigenspectrum (l1 >= l2 >= l3) and finite-puckering sufficient margin
    (NormalBundleTransport.lean Thm 13): |a*b| - rho * sqrt(1 - a^2) * sqrt(1 - b^2).
    """
    X = coords[list(core)]
    Xc = X - X.mean(axis=0, keepdims=True)
    Sigma = (Xc.T @ Xc) / float(len(core))
    Sigma = 0.5 * (Sigma + Sigma.T)

    e_u = coords[site1[1]] - coords[site1[0]]
    e_v = coords[site2[1]] - coords[site2[0]]
    nu = float(np.linalg.norm(e_u))
    nv = float(np.linalg.norm(e_v))
    if nu < 1e-10 or nv < 1e-10:
        return {
            "x_score": 0.0,
            "kappa_perp": 0.0,
            "l1": 0.0,
            "l2": 0.0,
            "l3": 0.0,
            "suff_margin": 0.0,
            "local_plane_angle": 0.0,
        }
    e_u = e_u / nu
    e_v = e_v / nv

    # Exact linear solves on shifted SPD matrix A = Sigma + tau I
    A = Sigma + tau * np.eye(3, dtype=np.float64)
    b_u = np.linalg.solve(A, e_u)
    b_v = np.linalg.solve(A, e_v)
    nbu = float(np.linalg.norm(b_u))
    nbv = float(np.linalg.norm(b_v))
    kappa = float(np.clip(np.dot(b_u, b_v) / max(nbu * nbv, 1e-30), -1.0, 1.0))

    # Eigenspectrum l1 >= l2 >= l3 and finite-puckering sufficient-condition margin
    evals_asc, evecs_asc = eigh(Sigma)
    l3, l2, l1 = float(max(evals_asc[0], 0.0)), float(max(evals_asc[1], 0.0)), float(max(evals_asc[2], 0.0))
    n_vec = evecs_asc[:, 0]  # smallest-eigenvalue normal axis
    a_proj = float(np.clip(np.dot(n_vec, e_u), -1.0, 1.0))
    b_proj = float(np.clip(np.dot(n_vec, e_v), -1.0, 1.0))
    rho = ((l3 + tau) / (l2 + tau)) ** 2
    suff_margin = abs(a_proj * b_proj) - rho * math.sqrt(max(1.0 - a_proj * a_proj, 0.0)) * math.sqrt(
        max(1.0 - b_proj * b_proj, 0.0)
    )

    # Conventional local geometry comparator (separate explicit formulas for 1D axis vs 2D mean-plane)
    if len(core) == 2:
        # Alkene transverse cosine perpendicular to C=C axis (negated -> trans = +1, cis = -1)
        ax = coords[core[1]] - coords[core[0]]
        ax = ax / max(float(np.linalg.norm(ax)), 1e-12)
        u_p = e_u - np.dot(e_u, ax) * ax
        v_p = e_v - np.dot(e_v, ax) * ax
        den = float(np.linalg.norm(u_p) * np.linalg.norm(v_p))
        local_pa = -float(np.dot(u_p, v_p) / max(den, 1e-12))
    else:
        # Ring mean-plane normal sign product (negated -> trans = +1, cis = -1)
        local_pa = -float(np.sign(a_proj * b_proj)) if abs(a_proj * b_proj) > 1e-12 else 0.0

    return {
        "x_score": -kappa,
        "kappa_perp": kappa,
        "l1": l1,
        "l2": l2,
        "l3": l3,
        "suff_margin": float(suff_margin),
        "local_plane_angle": float(local_pa),
    }


def compute_normal_bundle_conformer(
    g: StereoBlindGraph,
    tau: float = NB_TAU,
    addressed_tuple: Optional[Tuple[Sequence[int], Tuple[int, int], Tuple[int, int]]] = None,
) -> Dict[str, object]:
    """Evaluate Rung-3 resolvent normal-bundle score equally across ALL stereo-blind eligible tuples.

    If `addressed_tuple` is provided (for the explicitly addressed-query secondary diagnostic
    on multi-core challenge molecules), also evaluates that specific tuple separately without
    altering the primary equal-average blind score.
    """
    core_info = extract_stereo_blind_cores(g)
    tuples = core_info["tuples"]
    if not tuples:
        res = {
            "x_score": 0.0,
            "local_plane_angle": 0.0,
            "n_tuples": 0,
            "l1": 0.0,
            "l2": 0.0,
            "l3": 0.0,
            "suff_margin": 0.0,
            "has_spectator_structure": core_info["has_spectator_structure"],
        }
    else:
        per_t = [
            score_normal_bundle_tuple(g.coords, t["core"], t["site1"], t["site2"], tau=tau)
            for t in tuples
        ]
        res = {
            "x_score": float(np.mean([d["x_score"] for d in per_t])),
            "local_plane_angle": float(np.mean([d["local_plane_angle"] for d in per_t])),
            "n_tuples": len(tuples),
            "l1": float(np.mean([d["l1"] for d in per_t])),
            "l2": float(np.mean([d["l2"] for d in per_t])),
            "l3": float(np.mean([d["l3"] for d in per_t])),
            "suff_margin": float(np.min([d["suff_margin"] for d in per_t])),
            "has_spectator_structure": core_info["has_spectator_structure"],
        }
    if addressed_tuple is not None:
        c_idx, s1, s2 = addressed_tuple
        ad = score_normal_bundle_tuple(g.coords, c_idx, s1, s2, tau=tau)
        res["addressed_x_score"] = ad["x_score"]
        res["addressed_local_plane_angle"] = ad["local_plane_angle"]
        res["addressed_suff_margin"] = ad["suff_margin"]
    return res


def extract_m3d23_molecule_features(
    mol_with_confs: Chem.Mol,
    conf_ids: Sequence[int],
    addressed_tuple: Optional[Tuple[Sequence[int], Tuple[int, int], Tuple[int, int]]] = None,
) -> Dict[str, np.ndarray | float | int | bool]:
    """Extract ALL M3D-23 channels averaged arithmetically across K conformers (100% stereo-flag-blind)."""
    # 1. Exact M3D-22 molecule-averaged channels (Blind_2D, R3D_EffRes, Spec3D_BurgHeat, Shape3D_Fold,
    #    Chiral3D_Clifford, desc15, Rg_only, R3_shell3_only, local_angle_ceiling)
    out: Dict[str, np.ndarray | float | int | bool] = dict(
        extract_molecule_averaged_features(mol_with_confs, list(conf_ids))
    )

    mr_list = []
    nb_scores, nb_lpa, nb_l1, nb_l2, nb_l3, nb_suff = [], [], [], [], [], []
    addr_scores, addr_lpa, addr_suff = [], [], []
    n_tuples_ref = 0
    has_spectator = False

    for cid in conf_ids:
        # M3D-23 immutable stereo-blind graph -> Rung 2 (86D) + Rung 3 (normal-bundle)
        g = build_stereo_blind_graph(mol_with_confs, int(cid))
        mr_list.append(compute_metric_ratio_3d2d(g))
        nb = compute_normal_bundle_conformer(g, tau=NB_TAU, addressed_tuple=addressed_tuple)
        nb_scores.append(float(nb["x_score"]))
        nb_lpa.append(float(nb["local_plane_angle"]))
        nb_l1.append(float(nb["l1"]))
        nb_l2.append(float(nb["l2"]))
        nb_l3.append(float(nb["l3"]))
        nb_suff.append(float(nb["suff_margin"]))
        n_tuples_ref = int(nb["n_tuples"])
        has_spectator = bool(nb["has_spectator_structure"])
        if addressed_tuple is not None:
            addr_scores.append(float(nb["addressed_x_score"]))
            addr_lpa.append(float(nb["addressed_local_plane_angle"]))
            addr_suff.append(float(nb["addressed_suff_margin"]))

    out["Metric3D_2D_Ratio"] = np.mean(np.stack(mr_list, axis=0), axis=0)
    out["NormalBundle_Resolvent"] = np.array([float(np.mean(nb_scores))], dtype=np.float64)
    out["local_plane_angle_baseline"] = np.array([float(np.mean(nb_lpa))], dtype=np.float64)
    out["nb_conf_std"] = float(np.std(nb_scores))
    out["nb_l1"] = float(np.mean(nb_l1))
    out["nb_l2"] = float(np.mean(nb_l2))
    out["nb_l3"] = float(np.mean(nb_l3))
    out["nb_suff_margin_min"] = float(np.min(nb_suff))
    out["nb_suff_margin_mean"] = float(np.mean(nb_suff))
    out["nb_n_tuples"] = n_tuples_ref
    out["nb_has_spectator"] = has_spectator
    if addressed_tuple is not None:
        out["addressed_normal_bundle"] = np.array([float(np.mean(addr_scores))], dtype=np.float64)
        out["addressed_local_plane_angle"] = np.array([float(np.mean(addr_lpa))], dtype=np.float64)
        out["addressed_suff_margin_min"] = float(np.min(addr_suff))
    else:
        out["addressed_normal_bundle"] = out["NormalBundle_Resolvent"].copy()
        out["addressed_local_plane_angle"] = out["local_plane_angle_baseline"].copy()
        out["addressed_suff_margin_min"] = float(out["nb_suff_margin_min"])
    return out


# ---------------------------------------------------------------------------
# Zero-Intercept Scalar Ridge (Rung 3) & Unlabeled Mean Alignment (Rung 2)
# ---------------------------------------------------------------------------

def fit_zero_intercept_scalar_ridge(
    x_cal_pos: np.ndarray,
    x_cal_neg: np.ndarray,
    lam: float = LAM_RIDGE,
) -> Dict[str, float]:
    """Fit zero-intercept scalar slope w on Cohort A calibration ONLY (y = +1 pos, -1 neg).

    Requires slope > 0 (orientation is supplied by normal-bundle geometry; calibration supplies
    the application scale for LLM dose transport). Also computes grouped-independent OOF c_rms.
    """
    x_all = np.concatenate([x_cal_pos.ravel(), x_cal_neg.ravel()]).astype(np.float64)
    y_all = np.concatenate([np.ones(len(x_cal_pos)), -np.ones(len(x_cal_neg))]).astype(np.float64)
    denom = float(np.dot(x_all, x_all)) + lam * float(len(x_all))
    w = float(np.dot(x_all, y_all) / max(denom, 1e-12))
    raw_cal = w * x_all
    c_rms = float(np.sqrt(np.mean(raw_cal * raw_cal)))
    return {"slope": w, "c_rms": max(c_rms, 1e-12), "slope_positive": bool(w > 0.0)}


def apply_unlabeled_anchor_alignment(
    X_B: np.ndarray,
    X_B_anchor_unlabeled: np.ndarray,
    X_A_anchor: np.ndarray,
) -> np.ndarray:
    """Exact mean-only zero-label target translation: x'_B = x_B - mean(B_anchor) + mean(A_anchor).

    No B-dependent variance adjustment, bandwidth selection, threshold fitting, or test centering.
    By NormalBundleTransport.lean Thm 15, preserves raw within-pair ranking identically!
    """
    shift = np.mean(X_A_anchor, axis=0, keepdims=True) - np.mean(X_B_anchor_unlabeled, axis=0, keepdims=True)
    return X_B + shift


# ---------------------------------------------------------------------------
# Shadow Predictive-Gradient Trajectory (Astra Stage-1 Co-Design Sec. 5)
# ---------------------------------------------------------------------------

def integrate_shadow_predictive_gradient_clr(
    K_list: Sequence[np.ndarray],
    y: np.ndarray,
    cal_groups: Sequence[int],
    lam: float = LAM_RIDGE,
    steps: int = ODE_STEPS,
    dt: float = ODE_DT,
    refine: bool = True,
) -> Dict[str, object]:
    """Control comparator: freeze the predictive gradient g_press(p0) at t=0, while STILL
    recomputing the Burg richness gradient eta / p_c dynamically along the trajectory.
    """
    C_dim = len(K_list)
    group_indices = _group_index_list(cal_groups)
    eta = 1.0 / float(len(group_indices))
    p0 = np.full(C_dim, 1.0 / float(C_dim), dtype=np.float64)

    _, press0, g0_total, _ = grouped_press_and_grad(K_list, p0, y, group_indices, lam=lam, eta_richness=eta)
    # Extract exact frozen predictive gradient: g_pred0 = g0_total - eta / p0
    g_pred0 = g0_total - eta / p0

    def _eval_rhs(p: np.ndarray) -> Tuple[np.ndarray, float]:
        p_safe = np.maximum(p, 1e-300)
        g = g_pred0 + eta / p_safe
        E_val = float(np.dot(g_pred0, p) + eta * np.sum(np.log(float(C_dim) * p_safe)))
        M = _clr_mobility(p)
        g_bar = float(np.dot(M, g) / max(float(np.sum(M)), 1e-30))
        return M * (g - g_bar), E_val

    def _run(n_steps: int, h_nom: float) -> Tuple[np.ndarray, float, int, float, float, float]:
        p = p0.copy()
        _, E_cur = _eval_rhs(p)
        bisects = 0
        min_p = float(p.min())
        max_cons_err = 0.0
        t_done = 0.0
        for _ in range(n_steps):
            rem = h_nom
            while rem > 1e-12:
                h = rem
                accepted = False
                for _b in range(25):
                    dp1, _ = _eval_rhs(p)
                    p_mid = p + 0.5 * h * dp1
                    if float(p_mid.min()) <= 1e-12:
                        h *= 0.5
                        bisects += 1
                        continue
                    dp_mid, _ = _eval_rhs(p_mid)
                    p_next = p + h * dp_mid
                    if float(p_next.min()) <= 1e-12:
                        h *= 0.5
                        bisects += 1
                        continue
                    _, E_next = _eval_rhs(p_next)
                    if E_next + 1e-13 < E_cur:
                        h *= 0.5
                        bisects += 1
                        continue
                    p = p_next
                    E_cur = E_next
                    min_p = min(min_p, float(p.min()))
                    max_cons_err = max(max_cons_err, abs(float(p.sum()) - 1.0))
                    t_done += h
                    rem -= h
                    accepted = True
                    break
                if not accepted:
                    break
        return p, E_cur, bisects, min_p, max_cons_err, t_done

    T_target = float(steps) * float(dt)
    p_end, E_end, bisects, min_p, max_cons, t_done = _run(steps, dt)
    _, press_end, _, _ = grouped_press_and_grad(K_list, p_end, y, group_indices, lam=lam, eta_richness=eta)

    refine_dx = 0.0
    refine_dE = 0.0
    max_cons_ref = max_cons
    t_done_ref = t_done
    if refine:
        p_ref, E_ref, _, _, max_cons_ref, t_done_ref = _run(steps * 2, dt * 0.5)
        refine_dx = float(np.max(np.abs(p_ref - p_end)))
        refine_dE = abs(float(E_ref - E_end))

    certified = (
        abs(t_done - T_target) <= 1e-9
        and abs(t_done_ref - T_target) <= 1e-9
        and max_cons <= 1e-12
        and max_cons_ref <= 1e-12
        and min_p > 0.0
        and refine_dx <= 1e-4
        and refine_dE <= 1e-7
    )
    return {
        "shadow_predictive_mode": True,
        "p_start": p0.tolist(),
        "p_end": p_end.tolist(),
        "press_start": float(press0),
        "press_end": float(press_end),
        "E_end": float(E_end),
        "bisections": int(bisects),
        "min_p": float(min_p),
        "horizon_target": T_target,
        "horizon_completed": float(t_done),
        "horizon_completed_refine": float(t_done_ref),
        "max_simplex_err": float(max_cons),
        "max_simplex_err_refine": float(max_cons_ref),
        "refine_dx_inf": float(refine_dx),
        "refine_dE": float(refine_dE),
        "certified": bool(certified),
    }


# ---------------------------------------------------------------------------
# Exact Finite-Sample Statistical Inference (Astra Stage-1 Co-Design Sec. 6)
# ---------------------------------------------------------------------------

def bernoulli_kl_upper_pvalue(mean_x: float, threshold_m: float, n_components: int) -> float:
    """Exact finite-sample one-sided Bernoulli-KL (Chernoff) concentration bound on G independent
    equal-weight component means X_g in [0, 1]:
        p_bound = exp(-G * D_KL(mean_x || m))  if mean_x > m,  else 1.0.
    Eliminates artificial p=0 certainty when empirical accuracy saturates at 100% (zero bootstrap variance).
    """
    if n_components <= 0 or mean_x <= threshold_m:
        return 1.0
    m = float(np.clip(threshold_m, 1e-15, 1.0 - 1e-15))
    x = float(np.clip(mean_x, 0.0, 1.0))
    if x >= 1.0:
        d_kl = -math.log(m)
    else:
        d_kl = x * math.log(x / m) + (1.0 - x) * math.log((1.0 - x) / (1.0 - m))
    return float(min(1.0, math.exp(-float(n_components) * max(d_kl, 0.0))))


def component_equal_weight_means(
    values_per_pair: np.ndarray,
    comp_ids: Sequence[int],
    cell_labels: Optional[Sequence[str]] = None,
) -> Tuple[np.ndarray, Optional[np.ndarray]]:
    """Aggregate pair-level values into independent structural-component means (equal weight per component)."""
    g_idxs = _group_index_list(comp_ids)
    comp_means = np.array([float(np.mean(values_per_pair[idx])) for idx in g_idxs], dtype=np.float64)
    if cell_labels is None:
        return comp_means, None
    comp_cells = np.array([str(cell_labels[int(idx[0])]) for idx in g_idxs])
    return comp_means, comp_cells


def matched_null_centered_bootstrap_pvalue(
    diffs_per_pair: np.ndarray,
    comp_ids: Sequence[int],
    threshold_delta: float = 0.0,
    n_boot: int = 9999,
    seed: int = 20261220,
    cell_labels: Optional[Sequence[str]] = None,
) -> Dict[str, object]:
    """One-sided null-centered structural-component bootstrap (stratified by cell when cell_labels given).

    Tests H0: E[diff] <= threshold_delta vs H1: E[diff] > threshold_delta.
    Uses exact plus-one correction (1 + count(boot_null >= obs_stat)) / (B + 1).
    """
    comp_means, comp_cells = component_equal_weight_means(diffs_per_pair, comp_ids, cell_labels=cell_labels)
    rng = np.random.default_rng(seed)

    if comp_cells is None:
        G = len(comp_means)
        obs = float(np.mean(comp_means))
        idx = rng.integers(0, G, size=(n_boot, G))
        boot_vals = comp_means[idx].mean(axis=1)
    else:
        uniq_cells = sorted(set(comp_cells.tolist()))
        cell_arrays = [comp_means[comp_cells == c] for c in uniq_cells]
        obs = float(np.mean([float(np.mean(a)) for a in cell_arrays]))
        boot_sum = np.zeros(n_boot, dtype=np.float64)
        for a in cell_arrays:
            gc = len(a)
            idx = rng.integers(0, gc, size=(n_boot, gc))
            boot_sum += a[idx].mean(axis=1)
        boot_vals = boot_sum / float(len(cell_arrays))

    # Null-centered statistic: shift bootstrap distribution to have mean == threshold_delta
    boot_null = boot_vals - obs + float(threshold_delta)
    p_val = float((1 + int(np.sum(boot_null >= obs - 1e-15))) / float(n_boot + 1))
    ci_lo, ci_hi = float(np.percentile(boot_vals, 2.5)), float(np.percentile(boot_vals, 97.5))
    return {
        "obs": obs,
        "threshold": float(threshold_delta),
        "p_value": p_val,
        "ci95": [ci_lo, ci_hi],
        "n_components": int(len(comp_means)),
    }
