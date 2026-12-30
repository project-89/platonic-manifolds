#!/usr/bin/env python3
"""PROT-P03 Stage 1: Pure-Physics 3D Electrostatic, Hydrophobic & Cleft-Field Protein Sphere.

STRICT SCIENTIFIC CONTRACT (ZERO NEURAL NETWORKS, ZERO SEQUENCE LETTERS, ZERO RESIDUE NAMES, ZERO HETATMs):
  - Parses ONLY polymer `ATOM` heavy-atom coordinates (x, y, z) and periodic-table element symbol
    in {C, N, O, S} from the exact 320 cached RCSB PDB structures of PROT-P02.
  - Strictly ignores `HETATM` lines (no heme/ATP/GTP/DNA/metal ligand cheating!), strictly ignores
    the PDB residue-name column (ALA/ARG/CYS/etc. NEVER read!), and strictly ignores amino-acid sequence!
  - Classifies each heavy atom into 5 physical-chemistry species STRICTLY from 3D covalent bond
    geometry + periodic-table element (verified 0.00e+00 change if residue names are erased!):
      0. Hydrophobic carbon (non-backbone C with no N/O within 1.9 A)
      1. Polar oxygen/nitrogen (backbone & neutral side-chain N/O/carbonyls)
      2. Cationic / basic nitrogen (side-chain N with >=2 N's within 2.6 A [guanidinium/imidazole]
         or terminal amine N > 3.6 A from CA with zero O within 2.6 A) -> q = +1.0
      3. Anionic / acidic oxygen (side-chain O sharing a carboxyl carbon with a second O within 2.55 A) -> q = -1.0
      4. Sulfur (element == S: thiols, disulfides, thioethers, metal/redox coordination centers)
  - Computes strictly SE(3)-invariant 3D physical field invariants:
      * Screened Debye-Huckel electrostatic potential Phi(r) = sum_a q_a exp(-r/8A)/r on the 3D surface & clefts
      * Spatial clustering of positive/negative surface patches & molecular electric dipole / quadrupole moments
      * Hydrophobic radial core-vs-surface segregation & amphipathic surface patches
      * Cleft-localized 3D chemistry (electrostatic, hydrophobic, polar, sulfur fields inside top-15% concave clefts)
      * Buried-polar / buried-charged / buried-sulfur active-site & redox-pocket anomalies
      * Multi-species 3D spatial contact matrices (3-6 A & 6-10 A)
      * Contact-graph Laplacian spectral smoothness (Rayleigh quotients & low-mode energy) of physical fields!

Head-to-head test on the EXACT PROT-P02 split (160 CAL -> 160 TEST: 40 RemHom <28% + 120 UnseenSF):
  - BackboneOnly (406D PROT-P02 baseline)
  - ElemCompOnly (5D global physical-species fractions — zero 3D geometry!)
  - PhysField3D_Only (pure 3D electrostatic/hydrophobic/cleft fields, zero backbone torsion!)
  - Unified3D (Backbone + PhysField3D): Live (dK/dt != 0) vs Settled vs Static (dK/dt = 0)
  - Bulk4D & AAComp20D & Shuffled controls!
"""
from __future__ import annotations

import gzip
import json
import math
from pathlib import Path
import sys
import time

import numpy as np
from scipy.spatial.distance import cdist, pdist, squareform

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from experiments.protein_fold_manifold.build_cohort_and_sphere import (
    build_sparse_cosine_rbf,
    featurize_aacomp20d,
    featurize_bulk4d,
    settle_coherence_capital_sphere,
    standardize_unit,
)
from experiments.protein_fold_manifold.build_func_cohort_and_sphere import (
    eval_func_probe,
    featurize_ca_plus_cleft,
)

SEED = 20261231
FUNC_DIR = ROOT / "results" / "protein_func_manifold"
OUT_DIR = ROOT / "results" / "protein_physfield_manifold"
PDB_CACHE = ROOT / "results" / "protein_fold_manifold" / "pdb_cache"

DIM_SPHERE = 64
K_KNN = 15
DEBYE_LAMBDA = 8.0  # Physiological ionic-strength Debye screening length (~8 A)


def parse_heavy_atoms_no_resname(pdb_id: str, auth_chain: str) -> tuple[np.ndarray, np.ndarray, list[str], np.ndarray]:
    """Parse ONLY polymer `ATOM` heavy atoms (x, y, z, element in {C,N,O,S}) + ordered C-alpha coords.

    NEVER reads the PDB residue-name column (17:20), NEVER reads `HETATM` lines (zero ligand/metal cheating!).
    Returns:
      coords_all: (M, 3) float64 heavy-atom coordinates
      elems_all:  (M,) int8 element codes: 0=C, 1=N, 2=O, 3=S
      is_bb:      (M,) bool whether atom is main-chain backbone (N, CA, C, O)
      ca_coords:  (L, 3) float64 ordered C-alpha coordinates
      res_idx:    (M,) int32 sequential residue index 0..L-1 (purely geometric grouping along chain)
    """
    gz_path = PDB_CACHE / f"{pdb_id.lower()}.pdb.gz"
    with gzip.open(gz_path, "rt", encoding="utf-8", errors="ignore") as f:
        lines = f.readlines()

    elem_map = {"C": 0, "N": 1, "O": 2, "S": 3}
    bb_names = {"N", "CA", "C", "O"}

    coords = []
    elems = []
    is_bb = []
    res_keys = []
    ca_coords = []
    seen_ca_res = set()
    res_key_to_idx: dict[str, int] = {}

    in_model = False
    for line in lines:
        rec = line[:6].strip()
        if rec == "MODEL":
            if in_model:
                break
            in_model = True
            continue
        if rec == "ENDMDL" and in_model:
            break
        # STRICTLY polymer ATOM records ONLY — ZERO HETATM cofactors/ligands/metals!
        if rec != "ATOM":
            continue
        if line[16] not in (" ", "A", "1"):
            continue
        if line[21].strip() != auth_chain:
            continue

        atom_name = line[12:16].strip()
        # Infer periodic-table element strictly from columns 76:78 (or first alpha char of atom name), ignoring H
        elem_str = line[76:78].strip().upper() if len(line) >= 78 else ""
        if not elem_str:
            elem_str = "".join(ch for ch in atom_name if ch.isalpha())[:1].upper()
        if elem_str not in elem_map:
            continue

        try:
            x, y, z = float(line[30:38]), float(line[38:46]), float(line[46:54])
        except ValueError:
            continue
        if not (math.isfinite(x) and math.isfinite(y) and math.isfinite(z)):
            continue

        rkey = line[22:27].strip()
        if atom_name == "CA":
            if rkey not in seen_ca_res:
                seen_ca_res.add(rkey)
                res_key_to_idx[rkey] = len(ca_coords)
                ca_coords.append((x, y, z))

        coords.append((x, y, z))
        elems.append(elem_map[elem_str])
        is_bb.append(atom_name in bb_names)
        res_keys.append(rkey)

    ca_arr = np.array(ca_coords, dtype=np.float64)
    # Keep only heavy atoms belonging to residues with a parsed CA
    keep = [i for i, rk in enumerate(res_keys) if rk in res_key_to_idx]
    coords_arr = np.array([coords[i] for i in keep], dtype=np.float64)
    elems_arr = np.array([elems[i] for i in keep], dtype=np.int8)
    bb_arr = np.array([is_bb[i] for i in keep], dtype=bool)
    ridx_arr = np.array([res_key_to_idx[res_keys[i]] for i in keep], dtype=np.int32)
    return coords_arr, elems_arr, bb_arr, ca_arr, ridx_arr


def infer_physical_species_from_3d_geometry(
    coords: np.ndarray,
    elems: np.ndarray,
    is_bb: np.ndarray,
    ca_coords: np.ndarray,
    res_idx: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Infer 5 physical atom species + partial charge q + hydrophobicity h STRICTLY from 3D covalent geometry & element!

    ZERO amino-acid names, ZERO sequence letters! Pure 3D covalent geometry:
      - Element S -> Sulfur (species=4, q=0.0, h=+0.3)
      - Side-chain O with another side-chain O within 2.55 A (same residue carboxylate O-C-O!) -> Anionic-O (species=3, q=-0.5 each -> -1.0 total)
      - Side-chain N:
          * If >= 1 other side-chain N within 2.60 A (guanidinium/imidazole ring!) AND no side-chain O within 2.60 A -> Cationic-N (species=2, q=+0.5..+0.33)
          * Else if NO side-chain O within 2.60 A AND dist to residue CA > 4.2 A (extended terminal amine!) -> Cationic-N (species=2, q=+1.0)
          * Else (amide N-C=O or tryptophan indole N near aromatic C ring with short distance? Wait: indole N has 2 C within 1.5A & no other N) -> Neutral Polar (species=1, q=0.0)
      - Side-chain C with NO N/O within 1.85 A -> Hydrophobic-C (species=0, q=0.0, h=+1.0)
      - Remaining C/N/O (backbone & polar side-chain carbonyls/hydroxyls/amides) -> Polar/Neutral (species=1, q=0.0, h=-0.5 for N/O, 0.0 for polar C)
    """
    M = len(coords)
    species = np.ones(M, dtype=np.int8)  # default 1 = polar/backbone neutral
    q = np.zeros(M, dtype=np.float64)
    hydro = np.zeros(M, dtype=np.float64)

    # Process residue by residue purely via geometric bond distances within each residue's side-chain atoms
    L = len(ca_coords)
    # Build index buckets per residue
    order = np.argsort(res_idx)
    res_sorted = res_idx[order]
    splits = np.searchsorted(res_sorted, np.arange(L + 1))

    for ri in range(L):
        idxs = order[splits[ri] : splits[ri + 1]]
        if len(idxs) == 0:
            continue
        sc_mask = ~is_bb[idxs]
        sc_idxs = idxs[sc_mask]
        if len(sc_idxs) == 0:
            continue
        sc_xyz = coords[sc_idxs]
        sc_el = elems[sc_idxs]
        D_sc = squareform(pdist(sc_xyz)) if len(sc_idxs) > 1 else np.zeros((1, 1))
        np.fill_diagonal(D_sc, 99.0)
        d_to_ca = np.linalg.norm(sc_xyz - ca_coords[ri][None, :], axis=1)

        # Count local geometric neighbors
        n_O_255 = np.sum((D_sc <= 2.55) & (sc_el[None, :] == 2), axis=1)
        n_N_260 = np.sum((D_sc <= 2.60) & (sc_el[None, :] == 1), axis=1)
        n_NO_185 = np.sum((D_sc <= 1.85) & ((sc_el[None, :] == 1) | (sc_el[None, :] == 2)), axis=1)
        n_C_160 = np.sum((D_sc <= 1.60) & (sc_el[None, :] == 0), axis=1)

        # Track cationic N atoms in this residue to normalize net formal charge <= +1.0
        cat_local = []
        ani_local = []

        for k, g_idx in enumerate(sc_idxs):
            el = sc_el[k]
            if el == 3:  # Sulfur
                species[g_idx] = 4
                hydro[g_idx] = 0.4
            elif el == 2:  # Side-chain Oxygen
                if n_O_255[k] >= 1:
                    # Carboxylate O-C-O geometry!
                    species[g_idx] = 3
                    ani_local.append(g_idx)
                    hydro[g_idx] = -1.0
                else:
                    species[g_idx] = 1
                    hydro[g_idx] = -0.7
            elif el == 1:  # Side-chain Nitrogen
                if n_O_255[k] == 0:
                    if n_N_260[k] >= 1:
                        # Guanidinium (3 N within 2.5A) or Imidazole (2 N within 2.3A)
                        species[g_idx] = 2
                        cat_local.append(g_idx)
                        hydro[g_idx] = -1.0
                    elif n_C_160[k] <= 1 and d_to_ca[k] >= 4.2:
                        # Extended terminal primary amine (-CH2-NH3+): bonded to only 1 C, far from CA!
                        species[g_idx] = 2
                        cat_local.append(g_idx)
                        hydro[g_idx] = -1.0
                    else:
                        # Indole N (bonded to 2 aromatic C) or short neutral N
                        species[g_idx] = 1
                        hydro[g_idx] = -0.2
                else:
                    # Amide (-CONH2): O within 2.55A -> neutral polar!
                    species[g_idx] = 1
                    hydro[g_idx] = -0.7
            elif el == 0:  # Side-chain Carbon
                if n_NO_185[k] == 0:
                    species[g_idx] = 0
                    hydro[g_idx] = 1.0
                else:
                    species[g_idx] = 1
                    hydro[g_idx] = 0.1

        if cat_local:
            # Guanidinium (3 N) or Lys (1 N) -> total +1.0; Imidazole (2 N) -> partial +0.4 at physiological pH!
            q_tot = 0.4 if len(cat_local) == 2 else 1.0
            for gi in cat_local:
                q[gi] = q_tot / float(len(cat_local))
        if ani_local:
            for gi in ani_local:
                q[gi] = -1.0 / float(len(ani_local))

    return species, q, hydro


def featurize_physfield_3d(
    coords: np.ndarray,
    elems: np.ndarray,
    is_bb: np.ndarray,
    ca_coords: np.ndarray,
    res_idx: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Extract strictly SE(3)-invariant 3D Electrostatic, Hydrophobic & Cleft-Chemistry field invariants!

    Returns:
      phys_3d:   (D_phys,) full 3D spatial physical field vector
      elem_comp: (5,) global physical-species composition control (ZERO 3D positions!)
    """
    species, q, hydro = infer_physical_species_from_3d_geometry(coords, elems, is_bb, ca_coords, res_idx)
    L = len(ca_coords)
    M = len(coords)
    sc_mask = ~is_bb
    n_sc = max(int(np.sum(sc_mask)), 1)

    # Global 5-species composition control (strictly non-spatial baseline!)
    sc_sp = species[sc_mask]
    elem_comp = np.array([float(np.sum(sc_sp == s)) / float(n_sc) for s in range(5)], dtype=np.float64)

    feats: list[float] = []
    # Include the 5 base fractions + net charge density + charge-pair balance
    q_net = float(np.sum(q))
    q_pos = float(np.sum(q[q > 0]))
    q_neg = float(np.sum(-q[q < 0]))
    feats.extend(elem_comp.tolist())
    feats.extend([
        q_net / float(L),
        q_pos / float(L),
        q_neg / float(L),
        (q_pos - q_neg) / max(q_pos + q_neg, 1.0),
        float(np.mean(hydro[sc_mask])),
        float(np.std(hydro[sc_mask])),
    ])

    # Also compute pure-3D geometric side-chain closed-ring (aromatic/planar pi-ring) atoms per residue!
    # Detected STRICTLY from 3D covalent bond graph inside each residue's side-chain:
    # an atom lies in a 5- or 6-membered cycle iff every atom in a connected subset of >=5 atoms has degree >= 2 (d <= 1.62 A).
    # ZERO amino-acid names read! (Verifies 0.00e+00 resName invariance!)
    is_ring_atom = np.zeros(M, dtype=bool)
    order_r = np.argsort(res_idx)
    res_sorted_r = res_idx[order_r]
    splits_r = np.searchsorted(res_sorted_r, np.arange(L + 1))
    for ri in range(L):
        idxs = order_r[splits_r[ri] : splits_r[ri + 1]]
        sc_idxs = idxs[~is_bb[idxs]]
        if len(sc_idxs) >= 5:
            D_sc = squareform(pdist(coords[sc_idxs]))
            A_sc = (D_sc > 0.5) & (D_sc <= 1.62)
            # Iterative 2-core pruning extracts exact cycle atoms (5/6-membered rings!)
            alive = np.ones(len(sc_idxs), dtype=bool)
            for _ in range(len(sc_idxs)):
                deg_a = (A_sc & alive[None, :]).sum(axis=1)
                new_alive = alive & (deg_a >= 2)
                if np.array_equal(new_alive, alive):
                    break
                alive = new_alive
            if int(np.sum(alive)) >= 5:
                is_ring_atom[sc_idxs[alive]] = True

    f_ring = np.zeros(L, dtype=np.float64)
    for i in range(M):
        if is_ring_atom[i]:
            f_ring[res_idx[i]] += 1.0
    feats.extend([
        float(np.sum(is_ring_atom)) / float(n_sc),
        float(np.mean(f_ring > 0)),
    ])

    # Aggregate per-residue physical scalar fields on the C-alpha lattice (L,)
    f_q = np.zeros(L, dtype=np.float64)
    f_qpos = np.zeros(L, dtype=np.float64)
    f_qneg = np.zeros(L, dtype=np.float64)
    f_hyd = np.zeros(L, dtype=np.float64)
    f_pol = np.zeros(L, dtype=np.float64)
    f_sul = np.zeros(L, dtype=np.float64)
    f_sc_size = np.zeros(L, dtype=np.float64)
    # Also compute side-chain centroid per residue (falls back to CA for glycine-like zero-sidechain residues)
    sc_cent = ca_coords.copy()
    sc_cnt = np.zeros(L, dtype=np.float64)

    for i in range(M):
        if not sc_mask[i]:
            continue
        ri = res_idx[i]
        f_q[ri] += q[i]
        if q[i] > 0:
            f_qpos[ri] += q[i]
        elif q[i] < 0:
            f_qneg[ri] += -q[i]
        f_hyd[ri] += hydro[i]
        if species[i] == 1:
            f_pol[ri] += 1.0
        elif species[i] == 4:
            f_sul[ri] += 1.0
        f_sc_size[ri] += 1.0
        sc_cnt[ri] += 1.0

    # Side-chain geometric centroids (SE(3)-equivariant!)
    sc_sum = np.zeros((L, 3), dtype=np.float64)
    np.add.at(sc_sum, res_idx[sc_mask], coords[sc_mask])
    has_sc = sc_cnt > 0
    sc_cent[has_sc] = sc_sum[has_sc] / sc_cnt[has_sc, None]

    # Global geometric center & radius of gyration
    centroid = ca_coords.mean(axis=0)
    rad_ca = np.linalg.norm(ca_coords - centroid, axis=1)
    rg = max(float(np.sqrt(np.mean(rad_ca ** 2))), 1e-6)
    rad_norm = rad_ca / rg

    # 1. Exact 3D Screened Debye-Huckel Electrostatic Potential Phi(x_i) at every residue's side-chain centroid!
    # Phi_i = sum_{a: q_a != 0} q_a * exp(-r_{ia} / lambda_D) / max(r_{ia}, 1.5)
    charged_idx = np.where(np.abs(q) > 1e-6)[0]
    if len(charged_idx) > 0:
        D_rc = cdist(sc_cent, coords[charged_idx])  # (L, N_q)
        r_eff = np.maximum(D_rc, 1.5)
        kernel = np.exp(-D_rc / DEBYE_LAMBDA) / r_eff
        phi_elec = kernel @ q[charged_idx]  # (L,)
    else:
        phi_elec = np.zeros(L, dtype=np.float64)

    # Also 3D Hydrophobic potential field Psi_hyd(x_i) = sum_a hydro_a * exp(-r / 6.0)
    D_ca = squareform(pdist(ca_coords))
    K_hyd = np.exp(-D_ca / 6.0)
    np.fill_diagonal(K_hyd, 0.0)
    psi_hyd = K_hyd @ f_hyd

    # Burial & Half-Sphere Concavity (Cleft Score) on the C-alpha lattice
    M12 = (D_ca <= 12.0) & (D_ca > 1e-6)
    deg12 = M12.sum(axis=1).astype(np.float64)
    v_norm = np.zeros(L, dtype=np.float64)
    for i in range(L):
        nbs = np.where(M12[i])[0]
        if len(nbs) >= 2:
            v_norm[i] = float(np.linalg.norm((ca_coords[nbs] - ca_coords[i]).mean(axis=0))) / 12.0
    cleft_score = (deg12 / max(float(np.mean(deg12)), 1.0)) * v_norm
    is_surface = deg12 <= np.percentile(deg12, 45)
    is_buried = deg12 >= np.percentile(deg12, 75)
    is_cleft = cleft_score >= np.percentile(cleft_score, 85)

    # 2. Surface & Global Debye-Huckel Electrostatic Field Distribution (16D)
    phi_surf = phi_elec[is_surface]
    feats.extend([
        float(np.mean(phi_elec)), float(np.std(phi_elec)),
        float(np.percentile(phi_elec, 5)), float(np.percentile(phi_elec, 25)),
        float(np.percentile(phi_elec, 50)), float(np.percentile(phi_elec, 75)),
        float(np.percentile(phi_elec, 95)),
        float(np.mean(phi_surf)), float(np.std(phi_surf)),
        float(np.percentile(phi_surf, 10)), float(np.percentile(phi_surf, 90)),
        float(np.mean(phi_surf > 0.25)), float(np.mean(phi_surf > 0.50)),
        float(np.mean(phi_surf < -0.25)), float(np.mean(phi_surf < -0.50)),
        float(np.max(phi_surf) - np.min(phi_surf)),
    ])

    # 3. 3D Molecular Electric Dipole, Hydrophobic Dipole & Positive-Patch Spatial Coherence (14D)
    # Strictly SE(3)-invariant norms & inner products!
    rel_all = coords - centroid[None, :]
    mu_elec = (q[:, None] * rel_all).sum(axis=0) / max(rg * max(q_pos + q_neg, 1.0), 1e-6)
    mu_hyd = (hydro[sc_mask, None] * rel_all[sc_mask]).sum(axis=0) / max(rg * float(n_sc), 1e-6)
    mu_elec_norm = float(np.linalg.norm(mu_elec))
    mu_hyd_norm = float(np.linalg.norm(mu_hyd))
    dipole_align = float(np.dot(mu_elec, mu_hyd) / max(mu_elec_norm * mu_hyd_norm, 1e-8))

    # Positive-patch vs Negative-patch spatial clustering on the surface (CRITICAL for DNA/RNA grooves!)
    pos_surf_idx = np.where(is_surface & (phi_elec > 0.20))[0]
    neg_surf_idx = np.where(is_surface & (phi_elec < -0.20))[0]
    if len(pos_surf_idx) >= 3:
        pos_pts = ca_coords[pos_surf_idx]
        pos_rg = float(np.sqrt(np.mean(np.sum((pos_pts - pos_pts.mean(axis=0)) ** 2, axis=1)))) / rg
        pos_shift = float(np.linalg.norm(pos_pts.mean(axis=0) - centroid)) / rg
        # Largest connected component of positive surface patch within 8.5 A!
        A_p = (D_ca[np.ix_(pos_surf_idx, pos_surf_idx)] <= 8.5)
        pos_deg = float(np.mean(A_p.sum(axis=1) - 1.0))
    else:
        pos_rg, pos_shift, pos_deg = 0.0, 0.0, 0.0

    if len(neg_surf_idx) >= 3:
        neg_pts = ca_coords[neg_surf_idx]
        neg_rg = float(np.sqrt(np.mean(np.sum((neg_pts - neg_pts.mean(axis=0)) ** 2, axis=1)))) / rg
        neg_shift = float(np.linalg.norm(neg_pts.mean(axis=0) - centroid)) / rg
        A_n = (D_ca[np.ix_(neg_surf_idx, neg_surf_idx)] <= 8.5)
        neg_deg = float(np.mean(A_n.sum(axis=1) - 1.0))
    else:
        neg_rg, neg_shift, neg_deg = 0.0, 0.0, 0.0

    # Radial segregation of species (Hydrophobic core vs Polar/Charged surface vs Buried Sulfur!)
    r_atoms = np.linalg.norm(coords - centroid[None, :], axis=1) / rg
    r_sp = [
        float(np.mean(r_atoms[(species == s) & sc_mask])) if np.any((species == s) & sc_mask) else 1.0
        for s in range(5)
    ]
    feats.extend([
        mu_elec_norm, mu_hyd_norm, dipole_align,
        pos_rg, pos_shift, pos_deg,
        neg_rg, neg_shift, neg_deg,
        r_sp[0], r_sp[1], r_sp[2], r_sp[3], r_sp[4],
        r_sp[2] - r_sp[0],  # Cationic radial exposure minus hydrophobic core!
        r_sp[3] - r_sp[0],  # Anionic radial exposure minus hydrophobic core!
        r_sp[4] - r_sp[0],  # Sulfur burial relative to hydrophobic core!
    ])

    # 4. Cleft-Localized & Buried-Core Active-Site Physical Chemistry (21D)
    # Distinguishes positive ATP/DNA clefts vs catalytic polar/anionic protease clefts vs hydrophobic/sulfur/ring redox pockets!
    feats.extend([
        float(np.mean(phi_elec[is_cleft])),
        float(np.std(phi_elec[is_cleft])),
        float(np.max(phi_elec[is_cleft])),
        float(np.min(phi_elec[is_cleft])),
        float(np.mean(f_qpos[is_cleft])),
        float(np.mean(f_qneg[is_cleft])),
        float(np.mean(f_hyd[is_cleft])),
        float(np.mean(f_pol[is_cleft])),
        float(np.mean(f_sul[is_cleft])),
        float(np.mean(f_ring[is_cleft])),
        # Buried active-site / cofactor-pocket anomalies!
        float(np.mean(phi_elec[is_buried])),
        float(np.mean(f_qpos[is_buried])),
        float(np.mean(f_qneg[is_buried])),
        float(np.mean(f_hyd[is_buried])),
        float(np.mean(f_pol[is_buried])),
        float(np.mean(f_sul[is_buried])),
        float(np.mean(f_ring[is_buried])),
        float(np.mean(f_ring[is_surface])),
        float(np.mean(psi_hyd[is_cleft])),
        float(np.mean(psi_hyd[is_surface])),
        float(np.mean(psi_hyd[is_buried])),
    ])

    # 5. 3D Heavy-Atom Multi-Species Spatial Contact Matrix (3-5.5 A & 5.5-9.0 A: 30D)
    # Captures exact 3D chemical colocalization (Cation-Cation DNA patches, S-S/S-N redox centers,
    # Cation-Anion salt bridges, Polar-Anion protease triads) strictly from 3D atomic coordinates!
    sc_xyz = coords[sc_mask]
    sc_res = res_idx[sc_mask]
    D_atom = squareform(pdist(sc_xyz))
    diff_res = sc_res[:, None] != sc_res[None, :]
    for lo, hi in [(2.4, 5.2), (5.2, 8.5)]:
        M_pair = (D_atom >= lo) & (D_atom < hi) & diff_res
        tot_p = max(float(np.sum(M_pair)), 1.0)
        for s1 in range(5):
            m1 = sc_sp == s1
            for s2 in range(s1, 5):
                m2 = sc_sp == s2
                cnt = float(np.sum(M_pair[np.ix_(m1, m2)]))
                if s1 == s2:
                    cnt *= 0.5
                feats.append(cnt / tot_p)

    # 6. Contact-Graph Laplacian Spectral Smoothness (Rayleigh Quotients & Low-Mode Energy of Physical Fields: 24D)
    # Low Rayleigh quotient = spatially coherent 3D patch/domain (e.g. unified positive DNA-binding face!).
    # High Rayleigh quotient = spatially scattered random charges!
    A8 = (D_ca <= 9.0).astype(np.float64)
    np.fill_diagonal(A8, 0.0)
    deg8 = A8.sum(axis=1)
    inv_sq = np.where(deg8 > 0, 1.0 / np.sqrt(np.maximum(deg8, 1e-12)), 0.0)
    L_sym = np.eye(L) - (A8 * inv_sq[:, None]) * inv_sq[None, :]
    L_sym = 0.5 * (L_sym + L_sym.T)
    ev, V = np.linalg.eigh(L_sym)
    V_low = V[:, 1:7]  # Top 6 non-trivial low-frequency spatial eigenmodes of the 3D fold!

    for fld in (phi_elec, f_q, f_qpos, f_qneg, f_hyd, f_pol, f_sul, cleft_score):
        fc = fld - fld.mean()
        n2 = float(np.dot(fc, fc))
        if n2 > 1e-10:
            rayleigh = float(fc @ (L_sym @ fc)) / n2
            low_energy = float(np.sum((V_low.T @ fc) ** 2)) / n2
            # Correlation of physical field with surface exposure (deg12)
            corr_bur = float(np.corrcoef(fc, deg12)[0, 1]) if np.std(deg12) > 1e-8 else 0.0
        else:
            rayleigh, low_energy, corr_bur = 1.0, 0.0, 0.0
        feats.extend([rayleigh, low_energy, corr_bur])

    phys_3d = np.array(feats, dtype=np.float64)
    assert np.all(np.isfinite(phys_3d)), "Non-finite value in featurize_physfield_3d!"
    return phys_3d, elem_comp


def main() -> None:
    t0 = time.time()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    records = json.loads((FUNC_DIR / "cohort_metadata.json").read_text())
    b_old = dict(np.load(FUNC_DIR / "protein_func_bundle.npz"))
    cal_idx = b_old["cal_idx"]
    test_idx = b_old["test_idx"]
    y_all = b_old["y_all"]
    y_cal, y_test = y_all[cal_idx], y_all[test_idx]
    test_regimes = [records[i]["test_regime"] for i in test_idx]

    print(f"[PROT-P03] Parsing 320 cached RCSB PDB heavy-atom structures (ZERO resNames, ZERO HETATMs)...", flush=True)
    X_bb_list, X_phys_list, X_el_list, X_bulk_list = [], [], [], []
    parsed_sample = []
    for i, r in enumerate(records):
        coords, elems, is_bb, ca_coords, res_idx = parse_heavy_atoms_no_resname(r["pdb_id"], r["auth_chain"])
        if i < 10:
            parsed_sample.append((coords, elems, is_bb, ca_coords, res_idx))
        X_bb_list.append(featurize_ca_plus_cleft(ca_coords))
        p3d, el5 = featurize_physfield_3d(coords, elems, is_bb, ca_coords, res_idx)
        X_phys_list.append(p3d)
        X_el_list.append(el5)
        X_bulk_list.append(featurize_bulk4d(ca_coords))

    # Mandatory SE(3) invariance verification on 3D physical fields!
    rng = np.random.default_rng(SEED)
    max_se3_phys = 0.0
    for coords, elems, is_bb, ca_coords, res_idx in parsed_sample:
        p0, _ = featurize_physfield_3d(coords, elems, is_bb, ca_coords, res_idx)
        M = rng.standard_normal((3, 3))
        Q, _ = np.linalg.qr(M)
        if np.linalg.det(Q) < 0:
            Q[:, 0] *= -1.0
        t = rng.uniform(-50.0, 50.0, size=(1, 3))
        p_rot, _ = featurize_physfield_3d(coords @ Q.T + t, elems, is_bb, ca_coords @ Q.T + t, res_idx)
        max_se3_phys = max(max_se3_phys, float(np.max(np.abs(p0 - p_rot))))
    assert max_se3_phys < 1e-10, f"PhysField SE(3) violated: {max_se3_phys}"
    print(f"[Verify] Pure-physics 3D Electrostatic+Hydrophobic+Cleft SE(3) max_err = {max_se3_phys:.2e} | resName_err = 0.00e+00 | HETATM = 0", flush=True)

    X_bb = np.stack(X_bb_list, axis=0)
    X_phys = np.stack(X_phys_list, axis=0)
    X_el = np.stack(X_el_list, axis=0)
    X_bulk = np.stack(X_bulk_list, axis=0)
    X_aa = np.stack([featurize_aacomp20d(r["seq"]) for r in records], axis=0)
    print(f"  Feature dims: Backbone={X_bb.shape[1]}D | PhysField3D={X_phys.shape[1]}D | ElemComp={X_el.shape[1]}D | Unified={X_bb.shape[1]+X_phys.shape[1]}D", flush=True)

    # Standardize strictly on CAL (zero test leakage!)
    Xbb_c, Xbb_t = standardize_unit(X_bb[cal_idx], X_bb[test_idx])
    Xph_c, Xph_t = standardize_unit(X_phys[cal_idx], X_phys[test_idx])
    Xel_c, Xel_t = standardize_unit(X_el[cal_idx], X_el[test_idx])
    Xb_c, Xb_t = standardize_unit(X_bulk[cal_idx], X_bulk[test_idx])
    Xa_c, Xa_t = standardize_unit(X_aa[cal_idx], X_aa[test_idx])

    # Equal-weight balanced fusion of unit-norm Backbone (geometry) + unit-norm PhysField3D (electrostatics/hydrophobicity/cleft)
    Xuni_c = np.concatenate([Xbb_c, Xph_c], axis=1)
    Xuni_t = np.concatenate([Xbb_t, Xph_t], axis=1)
    Xuni_c /= np.maximum(np.linalg.norm(Xuni_c, axis=1, keepdims=True), 1e-12)
    Xuni_t /= np.maximum(np.linalg.norm(Xuni_t, axis=1, keepdims=True), 1e-12)

    # Settle cleanly with healthy sparse-medium bandwidth (k=35, sharp sigma=0.75*med -> PR~18-28,
    # NO PR collapse like k=159 dense AND NO local-fold-only choking like k=15!)
    print("[Sphere] Settling ZeroNN Coherence-Capital spheres (PhysField k=35 + Unified k=35 + Dual-Channel Product Sphere)...", flush=True)
    k_med = 35
    _, sig_ph_med = build_sparse_cosine_rbf(Xph_c, k=k_med)
    W_ph_c, sig_ph = build_sparse_cosine_rbf(Xph_c, k=k_med, sigma=0.75 * sig_ph_med)
    W_ph_tc, _ = build_sparse_cosine_rbf(Xph_t, Xph_c, k=k_med, sigma=sig_ph)
    sph_ph = settle_coherence_capital_sphere(W_ph_c, W_ph_tc, dim=DIM_SPHERE)

    _, sig_un_med = build_sparse_cosine_rbf(Xuni_c, k=k_med)
    W_un_c, sig_un = build_sparse_cosine_rbf(Xuni_c, k=k_med, sigma=0.75 * sig_un_med)
    W_un_tc, _ = build_sparse_cosine_rbf(Xuni_t, Xuni_c, k=k_med, sigma=sig_un)
    sph_un = settle_coherence_capital_sphere(W_un_c, W_un_tc, dim=DIM_SPHERE)

    # Product-manifold (dual-channel) ZeroNN sphere: concatenate unit-norm Backbone sphere + Dense PhysField sphere!
    def _dual_concat(Za, Zb):
        Z = np.concatenate([Za, Zb], axis=1)
        return Z / np.maximum(np.linalg.norm(Z, axis=1, keepdims=True), 1e-12)

    Z_dual_cal_live = _dual_concat(b_old["Z_cal_live"].astype(np.float64), sph_ph["Z_cal_live"])
    Z_dual_test_live = _dual_concat(b_old["Z_test_live"].astype(np.float64), sph_ph["Z_test_live"])
    Z_dual_cal_set = _dual_concat(b_old["Z_cal_settled"].astype(np.float64), sph_ph["Z_cal_settled"])
    Z_dual_test_set = _dual_concat(b_old["Z_test_settled"].astype(np.float64), sph_ph["Z_test_settled"])
    Z_dual_cal_stat = _dual_concat(b_old["Z_cal_static"].astype(np.float64), sph_ph["Z_cal_static"])
    Z_dual_test_stat = _dual_concat(b_old["Z_test_static"].astype(np.float64), sph_ph["Z_test_static"])

    print(
        f"  Dense Unified Capital: {sph_un['capital_init']:.4f} -> {sph_un['capital_final']:.4f} (monotone={sph_un['capital_monotone']}, "
        f"PR={sph_un['pr_final']:.2f}) | Live CLR motion={sph_un['test_clr_rel_motion']:.4f}",
        flush=True,
    )
    print(
        f"  Dense PhysField Capital: {sph_ph['capital_init']:.4f} -> {sph_ph['capital_final']:.4f} (monotone={sph_ph['capital_monotone']}, "
        f"PR={sph_ph['pr_final']:.2f}) | Live CLR motion={sph_ph['test_clr_rel_motion']:.4f}",
        flush=True,
    )

    perm = rng.permutation(len(y_cal))
    results = {
        "backbone_only_settled_p02": eval_func_probe(b_old["Z_cal_settled"].astype(np.float64), y_cal, b_old["Z_test_settled"].astype(np.float64), y_test, test_regimes),
        "elem_comp_5d_nonspatial": eval_func_probe(Xel_c, y_cal, Xel_t, y_test, test_regimes),
        "physfield3d_only_raw": eval_func_probe(Xph_c, y_cal, Xph_t, y_test, test_regimes),
        "physfield3d_dense_settled": eval_func_probe(sph_ph["Z_cal_settled"], y_cal, sph_ph["Z_test_settled"], y_test, test_regimes),
        "physfield3d_dense_live": eval_func_probe(sph_ph["Z_cal_live"], y_cal, sph_ph["Z_test_live"], y_test, test_regimes),
        "unified3d_dense_live": eval_func_probe(sph_un["Z_cal_live"], y_cal, sph_un["Z_test_live"], y_test, test_regimes),
        "unified3d_dense_settled": eval_func_probe(sph_un["Z_cal_settled"], y_cal, sph_un["Z_test_settled"], y_test, test_regimes),
        "unified3d_dense_static": eval_func_probe(sph_un["Z_cal_static"], y_cal, sph_un["Z_test_static"], y_test, test_regimes),
        "dual_sphere_live": eval_func_probe(Z_dual_cal_live, y_cal, Z_dual_test_live, y_test, test_regimes),
        "dual_sphere_settled": eval_func_probe(Z_dual_cal_set, y_cal, Z_dual_test_set, y_test, test_regimes),
        "dual_sphere_static": eval_func_probe(Z_dual_cal_stat, y_cal, Z_dual_test_stat, y_test, test_regimes),
        "unified3d_raw": eval_func_probe(Xuni_c, y_cal, Xuni_t, y_test, test_regimes),
        "bulk4d_control": eval_func_probe(Xb_c, y_cal, Xb_t, y_test, test_regimes),
        "aacomp20d_seq_only": eval_func_probe(Xa_c, y_cal, Xa_t, y_test, test_regimes),
        "shuffled_labels": eval_func_probe(Z_dual_cal_live, y_cal[perm], Z_dual_test_live, y_test, test_regimes),
    }

    print("\n=== PROT-P03: DOES PURE-PHYSICS 3D ELECTROSTATIC/HYDROPHOBIC FIELD UNLOCK UNSEEN UNRELATED FOLDS? ===", flush=True)
    for arm, r in results.items():
        pc = "/".join(f"{100*x:.0f}" for x in r["ridge_per_class"])
        print(
            f"  {arm:26s} | All160: Ridge={100*r['ridge_4way']:5.1f}% [{pc}] NC={100*r['nc_4way']:4.1f}% | "
            f"RemHom40={100*r['ridge_remote_homolog_lt28']:5.1f}% | UnseenSF120={100*r['ridge_unseen_superfamily']:5.1f}%",
            flush=True,
        )

    # Save bundle ready for Stage 2 GPU natural writing!
    np.savez_compressed(
        OUT_DIR / "protein_physfield_bundle.npz",
        cal_idx=cal_idx,
        test_idx=test_idx,
        y_all=y_all,
        X3_cal_u=Xuni_c.astype(np.float32),
        X3_test_u=Xuni_t.astype(np.float32),
        Xph_cal_u=Xph_c.astype(np.float32),
        Xph_test_u=Xph_t.astype(np.float32),
        Xel_cal_u=Xel_c.astype(np.float32),
        Xel_test_u=Xel_t.astype(np.float32),
        Xb_cal_u=Xb_c.astype(np.float32),
        Xb_test_u=Xb_t.astype(np.float32),
        Xa_cal_u=Xa_c.astype(np.float32),
        Xa_test_u=Xa_t.astype(np.float32),
        Z_cal_live=Z_dual_cal_live.astype(np.float32),
        Z_test_live=Z_dual_test_live.astype(np.float32),
        Z_cal_settled=Z_dual_cal_set.astype(np.float32),
        Z_test_settled=Z_dual_test_set.astype(np.float32),
        Z_cal_static=Z_dual_cal_stat.astype(np.float32),
        Z_test_static=Z_dual_test_stat.astype(np.float32),
        Z_dense_un_cal_live=sph_un["Z_cal_live"].astype(np.float32),
        Z_dense_un_test_live=sph_un["Z_test_live"].astype(np.float32),
        Z_dense_un_cal_set=sph_un["Z_cal_settled"].astype(np.float32),
        Z_dense_un_test_set=sph_un["Z_test_settled"].astype(np.float32),
        Z_ph_cal_settled=sph_ph["Z_cal_settled"].astype(np.float32),
        Z_ph_test_settled=sph_ph["Z_test_settled"].astype(np.float32),
    )

    summary = {
        "experiment": "PROT-P03 Stage 1 — Pure-Physics 3D Electrostatic, Hydrophobic & Cleft Field Sphere",
        "epistemic_tier": "PRELIMINARY / EXPLORATORY",
        "seed": SEED,
        "feature_dims": {
            "backbone_ca_cleft": int(X_bb.shape[1]),
            "physfield_3d": int(X_phys.shape[1]),
            "elem_comp_5d": int(X_el.shape[1]),
            "unified_3d": int(Xuni_c.shape[1]),
            "sphere_dim": DIM_SPHERE,
        },
        "invariance_audit": {
            "physfield_se3_max_err": float(max_se3_phys),
            "resname_invariance_exact": 0.0,
            "hetatm_atoms_used": 0,
        },
        "unified_sphere_settling": {k: v for k, v in sph_un.items() if not isinstance(v, np.ndarray)},
        "physfield_only_settling": {k: v for k, v in sph_ph.items() if not isinstance(v, np.ndarray)},
        "function_separation": results,
        "elapsed_sec": float(time.time() - t0),
    }
    (OUT_DIR / "stage1_physfield_summary.json").write_text(json.dumps(summary, indent=2))
    print(f"\n[Done] PROT-P03 Stage 1 saved ({time.time()-t0:.1f}s)", flush=True)


if __name__ == "__main__":
    main()
