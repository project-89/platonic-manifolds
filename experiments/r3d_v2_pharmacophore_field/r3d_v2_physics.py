#!/usr/bin/env python3
"""
R3D v2 Clean-Room Localized 3D Molecular Field & Pharmacophore Physics Engine
=============================================================================
100% Zero-NN, Pure Physics / Math / Geometry (Companion to Lean 4
`Foundation/Rung2_Matter_3D/MolecularFieldGeometry.lean` & `PREREGISTRATION_R3D_v2.md`):

Four Analytical 3D Signals (plus Exact Matched 2D Topological Control):
  1. `K_ROCS_Shape`, `K_ROCS_ESP`, `K_ROCS_Color`, `K_ROCS_Combo`:
     Exact closed-form 3D Gaussian molecular field overlap integrals (implementing
     Lean 4 `gaussian_product_factorization_R3`) across the 4 proper SO(3) inertial
     involution frames D_r in {(+1,+1,+1), (+1,-1,-1), (-1,+1,-1), (-1,-1,+1)}
     (det D_r = +1 -> chiral-preserving; D_r^2 = I -> exact symmetry K(A,B) = K(B,A)!).
     Accelerated on Apple Silicon MPS / vectorized NumPy with FP64 reference path.
  2. `P3D_3D` (`676D` = 210D 2-pt + 448D 3-pt triangles + 18D aromatic pi-normal)
     AND exact matched 2D topological control `P3D_2D_topo` (`658D` = 210D + 448D):
     Identical RDKit BaseFeatures atom typing & smooth binning, swapping ONLY
     3D Euclidean vs 2D shortest-path bond-length distances! Paired with exact
     Mercer Ruzicka (continuous Tanimoto) similarity kernel.
  3. `TDA_3D` (`72D`): Exact E(3)-invariant Vietoris-Rips persistent homology (H0 + H1
     via `ripser`) on all-heavy, polar/ionizable, and hydrophobic/aromatic 3D subclouds.
  4. `USRCAT_ES_3D` (`75D`): Exact RDKit 60D USRCAT + 15D 4D Electroshape moments.
"""

from __future__ import annotations

import math
import os
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
from rdkit import Chem, RDConfig, RDLogger
from rdkit.Chem import ChemicalFeatures, rdMolDescriptors
from ripser import ripser
from scipy.spatial.distance import cdist

RDLogger.DisableLog("rdApp.*")

HERE = Path(__file__).resolve().parent
R3D_V1_DIR = HERE.parent / "r3d_v1_molecular_resonance"
sys.path.insert(0, str(R3D_V1_DIR))

from r3d_v1_physics import build_bond_length_graph_matrix

# Grant & Pickup (1995) Bondi vdW radii (Angstrom) & Gaussian shape width constant
BONDI_VDW: Dict[int, float] = {
    1: 1.20,
    6: 1.70,
    7: 1.55,
    8: 1.52,
    9: 1.47,
    15: 1.80,
    16: 1.80,
    17: 1.75,
    35: 1.85,
    53: 1.98,
}
ATOMIC_MASS: Dict[int, float] = {
    1: 1.008,
    6: 12.011,
    7: 14.007,
    8: 15.999,
    9: 18.998,
    15: 30.974,
    16: 32.06,
    17: 35.45,
    35: 79.904,
    53: 126.904,
}
GRANT_PICKUP_K = 2.41798793  # alpha_i = GRANT_PICKUP_K / r_vdw^2
ESP_GAMMA = 0.50             # Angstrom^-2 Gaussian smoothing for 3D charge field overlap
COLOR_SIGMA = 1.40           # Angstrom Gaussian width for 3D pharmacophore overlap
COLOR_KAPPA = 1.0 / (2.0 * COLOR_SIGMA * COLOR_SIGMA)

PHARM_FAMILIES: Tuple[str, ...] = (
    "Donor",
    "Acceptor",
    "PosIonizable",
    "NegIonizable",
    "Aromatic",
    "Hydrophobe",
)
PHARM_FAM_TO_ID: Dict[str, int] = {f: i for i, f in enumerate(PHARM_FAMILIES)}
N_PHARM_TYPES = len(PHARM_FAMILIES)  # 6
AROMATIC_TYPE_ID = PHARM_FAM_TO_ID["Aromatic"]

# 4 proper SO(3) inertial involution diagonal sign flips (det = +1, D_r^2 = I!)
PROPER_SO3_FLIPS = np.array(
    [
        [1.0, 1.0, 1.0],
        [1.0, -1.0, -1.0],
        [-1.0, 1.0, -1.0],
        [-1.0, -1.0, 1.0],
    ],
    dtype=np.float64,
)

# Precomputed type-pair (21) and type-triple (56) indices
PAIR_INDEX: Dict[Tuple[int, int], int] = {}
_pi = 0
for _a in range(N_PHARM_TYPES):
    for _b in range(_a, N_PHARM_TYPES):
        PAIR_INDEX[(_a, _b)] = _pi
        _pi += 1
N_PHARM_PAIRS = _pi  # 21

TRIPLE_INDEX: Dict[Tuple[int, int, int], int] = {}
_ti = 0
for _a in range(N_PHARM_TYPES):
    for _b in range(_a, N_PHARM_TYPES):
        for _c in range(_b, N_PHARM_TYPES):
            TRIPLE_INDEX[(_a, _b, _c)] = _ti
            _ti += 1
N_PHARM_TRIPLES = _ti  # 56

P2_BIN_CENTERS = np.array([2.0, 3.2, 4.4, 5.6, 6.8, 8.0, 9.5, 11.0, 12.5, 14.0], dtype=np.float64)
P2_SIGMA = 0.75
ARO_BIN_CENTERS = np.array([3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0, 11.0], dtype=np.float64)
ARO_SIGMA = 0.75

# 8 canonical ordered triangle edge-scale bins (S=0, M=1, L=2)
# (0,0,2) folds into (0,0,1); (0,2,2) folds into (1,2,2) -> exact 8 bins summing to 1.0!
TRI_BIN_MAP: Dict[Tuple[int, int, int], int] = {
    (0, 0, 0): 0,  # (S,S,S)
    (0, 0, 1): 1,  # (S,S,M)
    (0, 0, 2): 1,  # fold rare (S,S,L) -> (S,S,M)
    (0, 1, 1): 2,  # (S,M,M)
    (0, 1, 2): 3,  # (S,M,L)
    (1, 1, 1): 4,  # (M,M,M)
    (1, 1, 2): 5,  # (M,M,L)
    (0, 2, 2): 6,  # fold (S,L,L) -> (M,L,L)
    (1, 2, 2): 6,  # (M,L,L)
    (2, 2, 2): 7,  # (L,L,L)
}
N_TRI_BINS = 8

_FEAT_FACTORY = None


def get_feature_factory() -> Any:
    global _FEAT_FACTORY
    if _FEAT_FACTORY is None:
        fdef = os.path.join(RDConfig.RDDataDir, "BaseFeatures.fdef")
        _FEAT_FACTORY = ChemicalFeatures.BuildFeatureFactory(fdef)
    return _FEAT_FACTORY


def attach_conformer_to_mol(mol_h: Chem.Mol, coords: np.ndarray) -> Chem.Mol:
    """Attach a 3D conformer coordinate array (N_atoms, 3) to an RDKit Mol copy."""
    m = Chem.Mol(mol_h)
    m.RemoveAllConformers()
    conf = Chem.Conformer(m.GetNumAtoms())
    for ai in range(m.GetNumAtoms()):
        conf.SetAtomPosition(ai, (float(coords[ai, 0]), float(coords[ai, 1]), float(coords[ai, 2])))
    m.AddConformer(conf, assignId=True)
    return m


def align_to_proper_inertial_frame(
    coords: np.ndarray,
    atomic_nums: np.ndarray,
    charges: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Canonical mass-weighted proper SO(3) principal-axes inertial frame.
    Returns: (aligned_coords (N,3), com (3,), R_to_frame (3,3) with det(R) = +1)
    such that `aligned_coords = (coords - com) @ R_to_frame`.
    Under any rigid SO(3) rotation + translation (coords' = coords @ Q + t, det Q = +1),
    for non-degenerate inertial spectra `aligned_coords` is identically invariant!
    """
    masses = np.array([ATOMIC_MASS.get(int(z), 12.0) for z in atomic_nums], dtype=np.float64)
    m_tot = float(masses.sum())
    com = (masses[:, None] * coords).sum(axis=0) / max(m_tot, 1e-12)
    xc = coords - com[None, :]

    # Mass-weighted covariance tensor (3x3 symmetric PSD)
    cov = (xc * masses[:, None]).T @ xc / max(m_tot, 1e-12)
    evals, evecs = np.linalg.eigh(cov)  # ascending: evals[0] <= evals[1] <= evals[2]
    # Order axes major -> mid -> minor: u0 = major, u1 = mid, u2 = minor
    u0 = evecs[:, 2].copy()
    u1 = evecs[:, 1].copy()

    # Deterministic orientation sign using 3rd central moment skewness (fallback: charge dipole)
    for u in (u0, u1):
        proj = xc @ u
        skew = float(np.sum(masses * (proj ** 3)))
        if abs(skew) > 1e-9:
            if skew < 0.0:
                u *= -1.0
        else:
            dip = float(np.sum(charges * proj))
            if dip < -1e-9:
                u *= -1.0

    # Strictly proper right-handed basis: det([u0, u1, u2]) = +1
    u2 = np.cross(u0, u1)
    n2 = float(np.linalg.norm(u2))
    if n2 < 1e-12:
        u2 = evecs[:, 0].copy()
        if np.linalg.det(np.column_stack([u0, u1, u2])) < 0.0:
            u2 *= -1.0
    else:
        u2 /= n2

    R = np.column_stack([u0, u1, u2])  # (3, 3), det(R) = +1
    assert np.linalg.det(R) > 0.999, f"Improper inertial frame det={np.linalg.det(R)}"
    return xc @ R, com, R


def extract_pharmacophore_centers(
    mol_h: Chem.Mol,
    coords: np.ndarray,
) -> Dict[str, Any]:
    """
    Extract RDKit BaseFeatures 6-family pharmacophore centers, atom IDs, 3D positions,
    and unit plane normals for Aromatic rings.
    """
    ff = get_feature_factory()
    m3d = attach_conformer_to_mol(mol_h, coords)
    feats = ff.GetFeaturesForMol(m3d)

    fam_ids: List[int] = []
    atom_id_sets: List[Tuple[int, ...]] = []
    positions: List[np.ndarray] = []
    normals: List[np.ndarray] = []

    for f in feats:
        fam = f.GetFamily()
        if fam not in PHARM_FAM_TO_ID:
            continue
        aids = tuple(sorted(int(a) for a in f.GetAtomIds()))
        if not aids:
            continue
        pts = coords[list(aids)]
        pos = pts.mean(axis=0)
        nrm = np.zeros(3, dtype=np.float64)
        if fam == "Aromatic" and len(aids) >= 3:
            pc = pts - pos[None, :]
            _, _, vt = np.linalg.svd(pc, full_matrices=False)
            nrm = vt[-1]
            nn = float(np.linalg.norm(nrm))
            if nn > 1e-12:
                nrm = nrm / nn
        fam_ids.append(PHARM_FAM_TO_ID[fam])
        atom_id_sets.append(aids)
        positions.append(pos)
        normals.append(nrm)

    n_f = len(fam_ids)
    pos_arr = np.array(positions, dtype=np.float64) if n_f > 0 else np.zeros((0, 3), dtype=np.float64)
    nrm_arr = np.array(normals, dtype=np.float64) if n_f > 0 else np.zeros((0, 3), dtype=np.float64)
    fam_arr = np.array(fam_ids, dtype=np.int64)
    return {
        "fam_ids": fam_arr,
        "atom_id_sets": atom_id_sets,
        "pos_3d": pos_arr,
        "normals_3d": nrm_arr,
    }


def _sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(x, -40.0, 40.0)))


def compute_pharmacophore_spectra_from_dist(
    fam_ids: np.ndarray,
    D_mat: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Identical mathematical encoder for BOTH 3D Euclidean `D_feat_3d` AND
    2D topological `D_feat_2d` (guarantees unconfounded `P3D_3D` vs `P3D_2D_topo`!).
    Returns:
      P2 (`210D`, non-negative): 21 unordered type pairs x 10 smooth Gaussian bins
      P3 (`448D`, non-negative): 56 unordered type triples x 8 smooth canonical triangle bins
    """
    n_f = len(fam_ids)
    p2 = np.zeros((N_PHARM_PAIRS, len(P2_BIN_CENTERS)), dtype=np.float64)
    p3 = np.zeros((N_PHARM_TRIPLES, N_TRI_BINS), dtype=np.float64)

    if n_f < 2:
        return p2.ravel(), p3.ravel()

    # 2-point smooth Gaussian distance spectra
    inv_2s2 = 1.0 / (2.0 * P2_SIGMA * P2_SIGMA)
    for i in range(n_f):
        ti = int(fam_ids[i])
        for j in range(i + 1, n_f):
            tj = int(fam_ids[j])
            d = float(D_mat[i, j])
            if d < 1e-6 or d > 20.0:
                continue
            key = (ti, tj) if ti <= tj else (tj, ti)
            pidx = PAIR_INDEX[key]
            p2[pidx] += np.exp(-((d - P2_BIN_CENTERS) ** 2) * inv_2s2)

    if n_f < 3:
        return p2.ravel(), p3.ravel()

    # 3-point canonical triangle-scale soft binning:
    # Precompute smooth 3-state membership [p_S, p_M, p_L] for every pair (i, j)
    D_clip = np.clip(D_mat, 0.0, 30.0)
    pS = _sigmoid((4.5 - D_clip) / 0.5)
    pL = _sigmoid((D_clip - 8.5) / 0.5)
    pM = np.maximum(0.0, 1.0 - pS - pL)
    # Exact partition of unity per edge
    s_tot = pS + pM + pL
    pS /= s_tot
    pM /= s_tot
    pL /= s_tot
    edge_probs = np.stack([pS, pM, pL], axis=-1)  # (n_f, n_f, 3)

    # Cap pathological giant feature sets (> 28 features -> keep all Ionizable/Donor/Acceptor/Aromatic + top Hydrophobes)
    idx_use = list(range(n_f))
    if n_f > 28:
        non_hyd = [i for i in range(n_f) if fam_ids[i] != PHARM_FAM_TO_ID["Hydrophobe"]]
        hyd = [i for i in range(n_f) if fam_ids[i] == PHARM_FAM_TO_ID["Hydrophobe"]]
        idx_use = (non_hyd + hyd)[:28]

    m = len(idx_use)
    for a_i in range(m):
        i = idx_use[a_i]
        ti = int(fam_ids[i])
        for a_j in range(a_i + 1, m):
            j = idx_use[a_j]
            tj = int(fam_ids[j])
            dij = float(D_mat[i, j])
            if dij < 1e-6:
                continue
            for a_k in range(a_j + 1, m):
                k = idx_use[a_k]
                dik = float(D_mat[i, k])
                djk = float(D_mat[j, k])
                if dik < 1e-6 or djk < 1e-6:
                    continue
                tk = int(fam_ids[k])
                tkey = tuple(sorted((ti, tj, tk)))
                tidx = TRIPLE_INDEX[tkey]

                # Sort the 3 edges ascending so triangle representation is canonical & permutation-invariant!
                edges = sorted(
                    [(dij, edge_probs[i, j]), (dik, edge_probs[i, k]), (djk, edge_probs[j, k])],
                    key=lambda x: x[0],
                )
                e0, e1, e2 = edges[0][1], edges[1][1], edges[2][1]
                # Exact 3x3x3 outer product mapped into canonical 8 bins
                for b0 in range(3):
                    w0 = float(e0[b0])
                    if w0 < 1e-6:
                        continue
                    for b1 in range(3):
                        w01 = w0 * float(e1[b1])
                        if w01 < 1e-6:
                            continue
                        for b2 in range(3):
                            w = w01 * float(e2[b2])
                            if w < 1e-6:
                                continue
                            bkey = tuple(sorted((b0, b1, b2)))
                            p3[tidx, TRI_BIN_MAP[bkey]] += w

    return p2.ravel(), p3.ravel()


def compute_aromatic_orientation_3d(
    fam_ids: np.ndarray,
    pos_3d: np.ndarray,
    normals_3d: np.ndarray,
) -> np.ndarray:
    """18D exact SE(3)-invariant 3D aromatic pair parallel vs T-shaped pi-stacking spectrum."""
    out = np.zeros((2, len(ARO_BIN_CENTERS)), dtype=np.float64)
    aro = np.where(fam_ids == AROMATIC_TYPE_ID)[0]
    if len(aro) < 2:
        return out.ravel()
    inv_2s2 = 1.0 / (2.0 * ARO_SIGMA * ARO_SIGMA)
    for ii in range(len(aro)):
        i = int(aro[ii])
        for jj in range(ii + 1, len(aro)):
            j = int(aro[jj])
            d = float(np.linalg.norm(pos_3d[i] - pos_3d[j]))
            if d < 1e-6 or d > 16.0:
                continue
            cos_a = min(1.0, abs(float(np.dot(normals_3d[i], normals_3d[j]))))
            ker = np.exp(-((d - ARO_BIN_CENTERS) ** 2) * inv_2s2)
            out[0] += cos_a * ker         # parallel pi-stacking
            out[1] += (1.0 - cos_a) * ker # T-shaped edge-to-face
    return out.ravel()


def _persistence_summary_12d(dgm: np.ndarray, betti_grid: np.ndarray) -> np.ndarray:
    """12D E(3)-invariant summary of one Ripser persistence diagram (H0 or H1)."""
    out = np.zeros(12, dtype=np.float64)
    if dgm is None or len(dgm) == 0:
        return out
    finite = dgm[np.isfinite(dgm[:, 1])]
    if len(finite) == 0:
        return out
    births = finite[:, 0]
    deaths = finite[:, 1]
    pers = np.maximum(0.0, deaths - births)
    keep = pers > 1e-9
    if not np.any(keep):
        return out
    births, deaths, pers = births[keep], deaths[keep], pers[keep]
    tot = float(pers.sum())
    probs = pers / max(tot, 1e-12)
    ent = float(-np.sum(probs * np.log(np.maximum(probs, 1e-15))))
    out[0] = math.log1p(len(pers))
    out[1] = math.log1p(tot)
    out[2] = float(pers.max())
    out[3] = float(pers.mean())
    out[4] = float(pers.std())
    out[5] = ent
    for bi, r in enumerate(betti_grid):
        out[6 + bi] = float(np.sum((births <= r) & (deaths > r)))
    return out


def compute_tda_3d(
    coords: np.ndarray,
    atomic_nums: np.ndarray,
    pharm_info: Dict[str, Any],
) -> np.ndarray:
    """
    72D exact E(3)-invariant Vietoris-Rips persistent homology (H0 + H1 via ripser)
    on 3 typed 3D point clouds:
      (1) all heavy atoms,
      (2) polar/ionizable atoms (Donor U Acceptor U Pos U Neg),
      (3) hydrophobic/aromatic atoms (Aromatic U Hydrophobe).
    """
    betti_grid = np.array([2.0, 3.0, 4.2, 5.5, 7.0, 8.8], dtype=np.float64)
    heavy_idx = np.where(atomic_nums > 1)[0]

    polar_fams = {PHARM_FAM_TO_ID["Donor"], PHARM_FAM_TO_ID["Acceptor"], PHARM_FAM_TO_ID["PosIonizable"], PHARM_FAM_TO_ID["NegIonizable"]}
    hydro_fams = {PHARM_FAM_TO_ID["Aromatic"], PHARM_FAM_TO_ID["Hydrophobe"]}

    polar_atoms = sorted({a for fid, aids in zip(pharm_info["fam_ids"], pharm_info["atom_id_sets"]) if int(fid) in polar_fams for a in aids})
    hydro_atoms = sorted({a for fid, aids in zip(pharm_info["fam_ids"], pharm_info["atom_id_sets"]) if int(fid) in hydro_fams for a in aids})

    clouds = [
        coords[heavy_idx],
        coords[polar_atoms] if len(polar_atoms) >= 2 else np.zeros((0, 3), dtype=np.float64),
        coords[hydro_atoms] if len(hydro_atoms) >= 2 else np.zeros((0, 3), dtype=np.float64),
    ]
    blocks: List[np.ndarray] = []
    for pts in clouds:
        if len(pts) < 2:
            blocks.append(np.zeros(24, dtype=np.float64))
            continue
        D = cdist(pts, pts, metric="euclidean")
        res = ripser(D, maxdim=1, distance_matrix=True, thresh=10.0)
        dgms = res["dgms"]
        h0 = _persistence_summary_12d(dgms[0], betti_grid)
        h1 = _persistence_summary_12d(dgms[1] if len(dgms) > 1 else np.zeros((0, 2)), betti_grid)
        blocks.append(np.concatenate([h0, h1]))
    return np.concatenate(blocks)


def compute_usrcat_electroshape_3d(
    mol_h: Chem.Mol,
    coords: np.ndarray,
    charges: np.ndarray,
    atomic_nums: np.ndarray,
) -> np.ndarray:
    """75D exact 3D shape + electrostatics moments: 60D RDKit USRCAT + 15D 4D Electroshape."""
    m3d = attach_conformer_to_mol(mol_h, coords)
    try:
        usrcat = np.array(rdMolDescriptors.GetUSRCAT(m3d), dtype=np.float64)
        if usrcat.shape != (60,) or not np.all(np.isfinite(usrcat)):
            usrcat = np.zeros(60, dtype=np.float64)
    except Exception:
        usrcat = np.zeros(60, dtype=np.float64)

    # 15D exact 4D Electroshape moments on heavy atoms with 4th coordinate s_q * q_i
    heavy = np.where(atomic_nums > 1)[0]
    pts4 = np.column_stack([coords[heavy], 5.0 * charges[heavy]])  # (n_h, 4)
    n_h = len(pts4)
    es = np.zeros(15, dtype=np.float64)
    if n_h >= 2:
        ctd = pts4.mean(axis=0)
        d_ctd = np.linalg.norm(pts4 - ctd[None, :], axis=1)
        cst = pts4[int(np.argmin(d_ctd))]
        fct = pts4[int(np.argmax(d_ctd))]
        d_fct = np.linalg.norm(pts4 - fct[None, :], axis=1)
        ftf = pts4[int(np.argmax(d_fct))]
        # 5th reference point: charge-weighted positive-pole extremum in 4D
        q_pos = pts4[int(np.argmax(charges[heavy]))]
        refs = (ctd, cst, fct, ftf, q_pos)
        for ri, ref in enumerate(refs):
            ds = np.linalg.norm(pts4 - ref[None, :], axis=1)
            mu = float(ds.mean())
            sd = float(ds.std())
            m3 = float(np.mean((ds - mu) ** 3))
            sk = math.copysign(abs(m3) ** (1.0 / 3.0), m3)
            es[3 * ri : 3 * ri + 3] = (mu, sd, sk)
    return np.concatenate([usrcat, es])


def compute_single_molecule_v2(
    mol_h: Chem.Mol,
    coords: np.ndarray,
    atomic_nums: np.ndarray,
    charges: np.ndarray,
) -> Dict[str, Any]:
    """Compute all R3D v2 per-molecule representations + aligned Gaussian cloud tensors."""
    coords = np.asarray(coords, dtype=np.float64)
    atomic_nums = np.asarray(atomic_nums, dtype=np.int64)
    charges = np.asarray(charges, dtype=np.float64)

    # 1. Extract pharmacophores & compute matched 3D vs 2D-topo spectra
    pharm = extract_pharmacophore_centers(mol_h, coords)
    n_f = len(pharm["fam_ids"])
    if n_f >= 2:
        D_feat_3d = cdist(pharm["pos_3d"], pharm["pos_3d"], metric="euclidean")
        _topo_hops, D_atom_2d = build_bond_length_graph_matrix(mol_h)
        D_feat_2d = np.zeros((n_f, n_f), dtype=np.float64)
        a_sets = pharm["atom_id_sets"]
        for i in range(n_f):
            si = list(a_sets[i])
            for j in range(i + 1, n_f):
                sj = list(a_sets[j])
                val = float(D_atom_2d[np.ix_(si, sj)].mean())
                D_feat_2d[i, j] = D_feat_2d[j, i] = val
    else:
        D_feat_3d = np.zeros((n_f, n_f), dtype=np.float64)
        D_feat_2d = np.zeros((n_f, n_f), dtype=np.float64)

    p2_3d, p3_3d = compute_pharmacophore_spectra_from_dist(pharm["fam_ids"], D_feat_3d)
    p2_2d, p3_2d = compute_pharmacophore_spectra_from_dist(pharm["fam_ids"], D_feat_2d)
    p_aro_3d = compute_aromatic_orientation_3d(pharm["fam_ids"], pharm["pos_3d"], pharm["normals_3d"])

    p3d_3d = np.concatenate([p2_3d, p3_3d, p_aro_3d])   # 676D (non-negative!)
    p3d_2d = np.concatenate([p2_2d, p3_2d])             # 658D (non-negative!)
    p3d_3d_noaro = np.concatenate([p2_3d, p3_3d])       # 658D exact matched dim vs p3d_2d!

    # 2. TDA + USRCAT/Electroshape
    tda_3d = compute_tda_3d(coords, atomic_nums, pharm)
    usrcat_es = compute_usrcat_electroshape_3d(mol_h, coords, charges, atomic_nums)

    # 3. Canonical proper SO(3) inertial-frame clouds for exact Gaussian field overlap
    aligned_coords, com, R_frame = align_to_proper_inertial_frame(coords, atomic_nums, charges)
    heavy_mask = atomic_nums > 1
    heavy_pos = aligned_coords[heavy_mask]
    heavy_alpha = np.array([GRANT_PICKUP_K / (BONDI_VDW.get(int(z), 1.70) ** 2) for z in atomic_nums[heavy_mask]], dtype=np.float64)

    pharm_pos_al = (pharm["pos_3d"] - com[None, :]) @ R_frame if n_f > 0 else np.zeros((0, 3), dtype=np.float64)
    pharm_nrm_al = pharm["normals_3d"] @ R_frame if n_f > 0 else np.zeros((0, 3), dtype=np.float64)

    return {
        "P3D_3D": p3d_3d,
        "P3D_3D_matched": p3d_3d_noaro,
        "P3D_2D_topo": p3d_2d,
        "TDA_3D": tda_3d,
        "USRCAT_ES_3D": usrcat_es,
        "heavy_pos": heavy_pos,
        "heavy_alpha": heavy_alpha,
        "all_pos": aligned_coords,
        "all_q": charges,
        "pharm_pos": pharm_pos_al,
        "pharm_nrm": pharm_nrm_al,
        "pharm_type": pharm["fam_ids"],
    }


def ruzicka_kernel(U: np.ndarray, V: Optional[np.ndarray] = None) -> np.ndarray:
    """
    Exact Mercer Ruzicka (continuous Tanimoto) similarity kernel for non-negative features:
      K(u, v) = sum min(u_d, v_d) / sum max(u_d, v_d)
              = (||u||_1 + ||v||_1 - ||u - v||_1) / (||u||_1 + ||v||_1 + ||u - v||_1)
    """
    U = np.maximum(0.0, np.asarray(U, dtype=np.float64))
    V = U if V is None else np.maximum(0.0, np.asarray(V, dtype=np.float64))
    su = U.sum(axis=1, keepdims=True)
    sv = V.sum(axis=1, keepdims=True).T
    l1 = cdist(U, V, metric="cityblock")
    num = np.maximum(0.0, su + sv - l1)
    den = su + sv + l1
    out = np.where(den > 1e-12, num / np.maximum(den, 1e-12), 1.0)
    return np.clip(out, 0.0, 1.0)


def gaussian_pair_overlap_fp64(
    cloud_a: Dict[str, Any],
    cloud_b: Dict[str, Any],
) -> Tuple[float, float, float, float]:
    """
    Exact FP64 reference implementation of the 4-proper-SO(3)-flip analytical 3D
    Gaussian Shape + ESP + Pharmacophore Color Overlap (used for CI gates V2-T1/T2/T3!).
    """
    xa, aa = cloud_a["heavy_pos"], cloud_a["heavy_alpha"]
    xb, ab = cloud_b["heavy_pos"], cloud_b["heavy_alpha"]

    def _shape_I(p1: np.ndarray, a1: np.ndarray, p2: np.ndarray, a2: np.ndarray) -> float:
        d2 = cdist(p1, p2, metric="sqeuclidean")
        asum = a1[:, None] + a2[None, :]
        ared = (a1[:, None] * a2[None, :]) / asum
        pref = (math.pi / asum) ** 1.5
        return float(np.sum(pref * np.exp(-ared * d2)))

    def _esp_I(p1: np.ndarray, q1: np.ndarray, p2: np.ndarray, q2: np.ndarray) -> float:
        d2 = cdist(p1, p2, metric="sqeuclidean")
        pref = (math.pi / (2.0 * ESP_GAMMA)) ** 1.5
        return float(pref * np.sum((q1[:, None] * q2[None, :]) * np.exp(-0.5 * ESP_GAMMA * d2)))

    def _color_I(
        p1: np.ndarray, n1: np.ndarray, t1: np.ndarray,
        p2: np.ndarray, n2: np.ndarray, t2: np.ndarray,
    ) -> float:
        if len(t1) == 0 or len(t2) == 0:
            return 0.0
        d2 = cdist(p1, p2, metric="sqeuclidean")
        same = (t1[:, None] == t2[None, :]).astype(np.float64)
        aro_mask = (t1[:, None] == AROMATIC_TYPE_ID) & (t2[None, :] == AROMATIC_TYPE_ID)
        w = same.copy()
        if np.any(aro_mask):
            dots = n1 @ n2.T
            w[aro_mask] = 0.5 * (1.0 + dots[aro_mask] ** 2)
        return float(np.sum(w * np.exp(-COLOR_KAPPA * d2)))

    s_aa = _shape_I(xa, aa, xa, aa)
    s_bb = _shape_I(xb, ab, xb, ab)
    e_aa = _esp_I(cloud_a["all_pos"], cloud_a["all_q"], cloud_a["all_pos"], cloud_a["all_q"])
    e_bb = _esp_I(cloud_b["all_pos"], cloud_b["all_q"], cloud_b["all_pos"], cloud_b["all_q"])
    c_aa = _color_I(cloud_a["pharm_pos"], cloud_a["pharm_nrm"], cloud_a["pharm_type"],
                    cloud_a["pharm_pos"], cloud_a["pharm_nrm"], cloud_a["pharm_type"])
    c_bb = _color_I(cloud_b["pharm_pos"], cloud_b["pharm_nrm"], cloud_b["pharm_type"],
                    cloud_b["pharm_pos"], cloud_b["pharm_nrm"], cloud_b["pharm_type"])

    best_s = best_e = best_c = best_combo = -1.0
    for flip in PROPER_SO3_FLIPS:
        xb_f = xb * flip[None, :]
        s_ab = _shape_I(xa, aa, xb_f, ab)
        t_s = s_ab / max(s_aa + s_bb - s_ab, 1e-12)

        e_ab = _esp_I(cloud_a["all_pos"], cloud_a["all_q"], cloud_b["all_pos"] * flip[None, :], cloud_b["all_q"])
        hodg = (2.0 * e_ab / (e_aa + e_bb)) if (e_aa + e_bb) > 1e-12 else 1.0
        t_e = 0.5 * (1.0 + max(-1.0, min(1.0, hodg)))

        c_ab = _color_I(
            cloud_a["pharm_pos"], cloud_a["pharm_nrm"], cloud_a["pharm_type"],
            cloud_b["pharm_pos"] * flip[None, :], cloud_b["pharm_nrm"] * flip[None, :], cloud_b["pharm_type"],
        )
        t_c = 1.0 if (c_aa + c_bb) < 1e-12 else (c_ab / max(c_aa + c_bb - c_ab, 1e-12))

        combo = 0.30 * t_s + 0.30 * t_e + 0.40 * t_c
        if t_s > best_s:
            best_s = t_s
        if t_e > best_e:
            best_e = t_e
        if t_c > best_c:
            best_c = t_c
        if combo > best_combo:
            best_combo = combo

    return best_s, best_e, best_c, best_combo


def compute_rocs_esp_color_matrices(
    clouds: Sequence[Dict[str, Any]],
    chunk_size: int = 16,
    use_mps: bool = True,
) -> Dict[str, np.ndarray]:
    """
    Exact batched computation of all N x N analytical 3D Gaussian field overlap kernels
    across the 4 proper SO(3) inertial flips (`PROPER_SO3_FLIPS`).
    Uses PyTorch Apple Silicon MPS when available (falls back cleanly to CPU).
    """
    import torch

    device = torch.device("mps" if (use_mps and torch.backends.mps.is_available()) else "cpu")
    N = len(clouds)
    max_h = max(len(c["heavy_pos"]) for c in clouds)
    max_a = max(len(c["all_pos"]) for c in clouds)
    max_p = max(1, max(len(c["pharm_pos"]) for c in clouds))

    # Pack padded tensors
    H_pos = np.zeros((N, max_h, 3), dtype=np.float32)
    H_alp = np.ones((N, max_h), dtype=np.float32)
    H_msk = np.zeros((N, max_h), dtype=np.float32)

    A_pos = np.zeros((N, max_a, 3), dtype=np.float32)
    A_q = np.zeros((N, max_a), dtype=np.float32)

    P_pos = np.zeros((N, max_p, 3), dtype=np.float32)
    P_nrm = np.zeros((N, max_p, 3), dtype=np.float32)
    P_typ = np.full((N, max_p), -1, dtype=np.int64)

    for i, c in enumerate(clouds):
        nh = len(c["heavy_pos"])
        H_pos[i, :nh] = c["heavy_pos"]
        H_alp[i, :nh] = c["heavy_alpha"]
        H_msk[i, :nh] = 1.0

        na = len(c["all_pos"])
        A_pos[i, :na] = c["all_pos"]
        A_q[i, :na] = c["all_q"]

        np_i = len(c["pharm_pos"])
        if np_i > 0:
            P_pos[i, :np_i] = c["pharm_pos"]
            P_nrm[i, :np_i] = c["pharm_nrm"]
            P_typ[i, :np_i] = c["pharm_type"]

    H_pos_t = torch.tensor(H_pos, device=device)
    H_alp_t = torch.tensor(H_alp, device=device)
    H_msk_t = torch.tensor(H_msk, device=device)
    H_n2_t = (H_pos_t ** 2).sum(dim=-1)  # (N, max_h)

    A_pos_t = torch.tensor(A_pos, device=device)
    A_q_t = torch.tensor(A_q, device=device)
    A_n2_t = (A_pos_t ** 2).sum(dim=-1)  # (N, max_a)

    P_pos_t = torch.tensor(P_pos, device=device)
    P_nrm_t = torch.tensor(P_nrm, device=device)
    P_typ_t = torch.tensor(P_typ, device=device)
    P_n2_t = (P_pos_t ** 2).sum(dim=-1)  # (N, max_p)

    pi_f = float(math.pi)
    esp_pref = float((math.pi / (2.0 * ESP_GAMMA)) ** 1.5)
    esp_half_g = float(0.5 * ESP_GAMMA)
    col_kap = float(COLOR_KAPPA)
    flips_t = torch.tensor(PROPER_SO3_FLIPS, dtype=torch.float32, device=device)

    with torch.no_grad():
        # Self-overlaps (N,)
        # Shape self
        d2_h_self = torch.clamp(H_n2_t.unsqueeze(2) + H_n2_t.unsqueeze(1) - 2.0 * torch.bmm(H_pos_t, H_pos_t.transpose(1, 2)), min=0.0)
        asum_self = H_alp_t.unsqueeze(2) + H_alp_t.unsqueeze(1)
        ared_self = (H_alp_t.unsqueeze(2) * H_alp_t.unsqueeze(1)) / asum_self
        ms_self = H_msk_t.unsqueeze(2) * H_msk_t.unsqueeze(1)
        S_self = (ms_self * ((pi_f / asum_self) ** 1.5) * torch.exp(-ared_self * d2_h_self)).sum(dim=(1, 2))  # (N,)

        # ESP self
        d2_a_self = torch.clamp(A_n2_t.unsqueeze(2) + A_n2_t.unsqueeze(1) - 2.0 * torch.bmm(A_pos_t, A_pos_t.transpose(1, 2)), min=0.0)
        qq_self = A_q_t.unsqueeze(2) * A_q_t.unsqueeze(1)
        E_self = esp_pref * (qq_self * torch.exp(-esp_half_g * d2_a_self)).sum(dim=(1, 2))  # (N,)

        # Color self
        d2_p_self = torch.clamp(P_n2_t.unsqueeze(2) + P_n2_t.unsqueeze(1) - 2.0 * torch.bmm(P_pos_t, P_pos_t.transpose(1, 2)), min=0.0)
        same_self = ((P_typ_t.unsqueeze(2) == P_typ_t.unsqueeze(1)) & (P_typ_t.unsqueeze(2) >= 0)).float()
        aro_self = ((P_typ_t.unsqueeze(2) == AROMATIC_TYPE_ID) & (P_typ_t.unsqueeze(1) == AROMATIC_TYPE_ID))
        dots_self = torch.bmm(P_nrm_t, P_nrm_t.transpose(1, 2))
        w_self = torch.where(aro_self, 0.5 * (1.0 + dots_self ** 2), same_self)
        C_self = (w_self * torch.exp(-col_kap * d2_p_self)).sum(dim=(1, 2))  # (N,)

        K_shape = np.zeros((N, N), dtype=np.float64)
        K_esp = np.zeros((N, N), dtype=np.float64)
        K_color = np.zeros((N, N), dtype=np.float64)
        K_combo = np.zeros((N, N), dtype=np.float64)

        # Precompute flipped B coordinates once per flip r in 0..3
        for r in range(4):
            fl = flips_t[r]  # (3,)
            H_pos_B = H_pos_t * fl.view(1, 1, 3)
            A_pos_B = A_pos_t * fl.view(1, 1, 3)
            P_pos_B = P_pos_t * fl.view(1, 1, 3)
            P_nrm_B = P_nrm_t * fl.view(1, 1, 3)

            S_r = np.zeros((N, N), dtype=np.float32)
            E_r = np.zeros((N, N), dtype=np.float32)
            C_r = np.zeros((N, N), dtype=np.float32)

            for i0 in range(0, N, chunk_size):
                i1 = min(N, i0 + chunk_size)
                # Chunked against J in blocks of 128 to keep peak VRAM < 250 MB
                for j0 in range(0, N, 128):
                    j1 = min(N, j0 + 128)
                    # Shape: (Bi, Bj, Mh, Mh)
                    hi = H_pos_t[i0:i1]      # (Bi, Mh, 3)
                    hj = H_pos_B[j0:j1]      # (Bj, Mh, 3)
                    d2_h = torch.clamp(
                        H_n2_t[i0:i1, None, :, None] + H_n2_t[None, j0:j1, None, :]
                        - 2.0 * torch.einsum("iad,jbd->ijab", hi, hj),
                        min=0.0,
                    )
                    asum = H_alp_t[i0:i1, None, :, None] + H_alp_t[None, j0:j1, None, :]
                    ared = (H_alp_t[i0:i1, None, :, None] * H_alp_t[None, j0:j1, None, :]) / asum
                    ms = H_msk_t[i0:i1, None, :, None] * H_msk_t[None, j0:j1, None, :]
                    s_ij = (ms * ((pi_f / asum) ** 1.5) * torch.exp(-ared * d2_h)).sum(dim=(2, 3))
                    s_den = torch.clamp(S_self[i0:i1, None] + S_self[None, j0:j1] - s_ij, min=1e-12)
                    t_s = torch.clamp(s_ij / s_den, 0.0, 1.0)
                    S_r[i0:i1, j0:j1] = t_s.cpu().numpy()

                    # ESP: (Bi, Bj, Ma, Ma)
                    ai = A_pos_t[i0:i1]
                    aj = A_pos_B[j0:j1]
                    d2_a = torch.clamp(
                        A_n2_t[i0:i1, None, :, None] + A_n2_t[None, j0:j1, None, :]
                        - 2.0 * torch.einsum("iad,jbd->ijab", ai, aj),
                        min=0.0,
                    )
                    qq = A_q_t[i0:i1, None, :, None] * A_q_t[None, j0:j1, None, :]
                    e_ij = esp_pref * (qq * torch.exp(-esp_half_g * d2_a)).sum(dim=(2, 3))
                    e_den = E_self[i0:i1, None] + E_self[None, j0:j1]
                    hodg = torch.where(e_den > 1e-12, 2.0 * e_ij / torch.clamp(e_den, min=1e-12), torch.ones_like(e_ij))
                    t_e = 0.5 * (1.0 + torch.clamp(hodg, -1.0, 1.0))
                    E_r[i0:i1, j0:j1] = t_e.cpu().numpy()

                    # Color: (Bi, Bj, Mp, Mp)
                    pi_p = P_pos_t[i0:i1]
                    pj_p = P_pos_B[j0:j1]
                    d2_p = torch.clamp(
                        P_n2_t[i0:i1, None, :, None] + P_n2_t[None, j0:j1, None, :]
                        - 2.0 * torch.einsum("iad,jbd->ijab", pi_p, pj_p),
                        min=0.0,
                    )
                    ti_p = P_typ_t[i0:i1, None, :, None]
                    tj_p = P_typ_t[None, j0:j1, None, :]
                    same_p = ((ti_p == tj_p) & (ti_p >= 0)).float()
                    aro_p = (ti_p == AROMATIC_TYPE_ID) & (tj_p == AROMATIC_TYPE_ID)
                    dots_p = torch.einsum("iad,jbd->ijab", P_nrm_t[i0:i1], P_nrm_B[j0:j1])
                    w_p = torch.where(aro_p, 0.5 * (1.0 + dots_p ** 2), same_p)
                    c_ij = (w_p * torch.exp(-col_kap * d2_p)).sum(dim=(2, 3))
                    c_sum = C_self[i0:i1, None] + C_self[None, j0:j1]
                    t_c = torch.where(
                        c_sum < 1e-12,
                        torch.ones_like(c_ij),
                        torch.clamp(c_ij / torch.clamp(c_sum - c_ij, min=1e-12), 0.0, 1.0),
                    )
                    C_r[i0:i1, j0:j1] = t_c.cpu().numpy()

            combo_r = 0.30 * S_r + 0.30 * E_r + 0.40 * C_r
            if r == 0:
                K_shape[:] = S_r
                K_esp[:] = E_r
                K_color[:] = C_r
                K_combo[:] = combo_r
            else:
                np.maximum(K_shape, S_r, out=K_shape)
                np.maximum(K_esp, E_r, out=K_esp)
                np.maximum(K_color, C_r, out=K_color)
                np.maximum(K_combo, combo_r, out=K_combo)

    # Exact symmetrization & diagonal=1.0 (handles 1e-7 FP32 rounding cleanly)
    for K in (K_shape, K_esp, K_color, K_combo):
        K[:] = 0.5 * (K + K.T)
        np.fill_diagonal(K, 1.0)

    return {
        "K_ROCS_Shape": K_shape,
        "K_ROCS_ESP": K_esp,
        "K_ROCS_Color": K_color,
        "K_ROCS_Combo": K_combo,
    }
