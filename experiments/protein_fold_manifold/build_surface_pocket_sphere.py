#!/usr/bin/env python3
"""PROT-P08 Stage 1: Pure Surface-Chemistry & Localized 3D Active-Pocket Living Coherence-Capital Sphere.

MOTIVATION (FROM PROT-P07 FINDINGS):
  On 100% domain-verified catalytic single-domain proteins (PROT-P07: 448 CAL -> 120 TEST:
  33 RemHom <28% + 87 UnseenSF across 73 completely unseen catalytic superfamilies), pure 3D
  surface chemistry alone (121D, zero backbone torsion) beat amino-acid sequence composition by
  +14.2 pp overall (+13.8 pp on UnseenSF87) and beat the 527D unified living sphere on UnseenSF87
  because mixing 406D of fold-specific backbone descriptors into the same oscillator coupling graph
  diluted surface chemistry across unrelated folds.

PROT-P08 PURE-PHYSICS UPGRADE (ZERO NEURAL NETS, ZERO SEQUENCE, ZERO RESNAMES, ZERO HETATMs):
  1. Exact 3D Delaunay Alpha-Sphere Cavity & Active-Pocket Discovery (classical geometric biophysics):
       - Finds connected 3D inter-residue void cavities (3.0 <= R <= 6.6 A, >= 12 heavy atoms
         within 10 A, >= 3 distinct residues) ranked by void volume P1, P2, ...
       - Measures pocket volume dominance, depth, 3D shape anisotropy (elongated protease groove
         vs compact redox bowl vs bilobed nucleotide cleft), and mouth aperture.
  2. Exact Charge-Neutral Pauling/Hol Backbone Peptide Dipole Field (Phi_bb, E_bb):
       - Reconstructs virtual backbone amide N-H (+0.30/-0.30) and carbonyl C=O (+0.42/-0.42)
         dipoles STRICTLY from backbone atom element + 3D covalent bond geometry (identical across
         all amino acids -> 0.00e+00 residue-name dependence!).
       - Captures P-loop phosphate nests, helix N-cap macrodipoles, and protease oxyanion holes!
  3. Exact Electric Field Magnitude |E(x)| = |-grad Phi(x)|, Field Coherence & Inward Alignment
     evaluated DIRECTLY inside the empty active-pocket void centers!
  4. Pocket-Wall vs. Pocket-Mouth Chemical Partition, Bipolar Mg2+/Phosphate Signature
     (co-localized Carboxylate-O + Cationic-N + high backbone N-H dipole inside the same pocket),
     3D Geometric Catalytic Triads & Redox Sulfur/Imidazole Coordination Clusters, and
     Convex-Ridge vs. Concave-Pocket Electrostatic Contrast (separating DNA ridges from enzyme pockets).
  5. Dedicated Surface-Only & Surface+Pocket Living Coherence-Capital Spheres (dK/dt != 0) with
     matched Settled (fixed edges) and Static (dK/dt = 0) causal controls on the EXACT sealed
     PROT-P07 catalytic cohort!
"""
from __future__ import annotations

import concurrent.futures
import gzip
from hashlib import sha256
import json
import math
from pathlib import Path
import sys
import time

import numpy as np
from scipy.spatial import Delaunay
from scipy.spatial.distance import cdist, pdist, squareform

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from experiments.protein_fold_manifold.build_cohort_and_sphere import (
    build_sparse_cosine_rbf,
    standardize_unit,
)
from experiments.protein_fold_manifold.build_physfield_sphere import (
    DEBYE_LAMBDA,
    infer_physical_species_from_3d_geometry,
    parse_heavy_atoms_no_resname,
)
from experiments.protein_fold_manifold.build_scaled_physfield_pool import (
    eval_probes_extended,
    settle_coherence_capital_sphere_scaled,
)

SEED = 20261231
P07_DIR = ROOT / "results" / "protein_catalytic_domain"
OUT_DIR = ROOT / "results" / "protein_surface_pocket"
PDB_CACHE = ROOT / "results" / "protein_fold_manifold" / "pdb_cache"


def _parse_heavy_atoms_from_lines(lines: list[str], auth_chain: str):
    """Exact replica of parse_heavy_atoms_no_resname operating on PDB text lines (for resName-erasure audit)."""
    elem_map = {"C": 0, "N": 1, "O": 2, "S": 3}
    bb_names = {"N", "CA", "C", "O"}

    coords, elems, is_bb, res_keys, ca_coords = [], [], [], [], []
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
        if rec != "ATOM":
            continue
        if line[16] not in (" ", "A", "1"):
            continue
        if line[21].strip() != auth_chain:
            continue
        atom_name = line[12:16].strip()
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
    keep = [i for i, rk in enumerate(res_keys) if rk in res_key_to_idx]
    coords_arr = np.array([coords[i] for i in keep], dtype=np.float64)
    elems_arr = np.array([elems[i] for i in keep], dtype=np.int8)
    bb_arr = np.array([is_bb[i] for i in keep], dtype=bool)
    ridx_arr = np.array([res_key_to_idx[res_keys[i]] for i in keep], dtype=np.int32)
    return coords_arr, elems_arr, bb_arr, ca_arr, ridx_arr


def _build_backbone_dipoles_geometric(
    coords: np.ndarray,
    elems: np.ndarray,
    is_bb: np.ndarray,
    ca_coords: np.ndarray,
    res_idx: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Reconstruct charge-neutral Pauling/Hol backbone peptide dipoles STRICTLY from 3D geometry & element.

    Zero residue names read! Identifies backbone N (elem=1), O (elem=2), and carbonyl C (backbone elem=0
    bonded within 1.45 A of backbone O) purely from 3D geometry; reconstructs amide H along the exact
    geometric bisector of (N_i - CA_i) and (N_i - C_{i-1}) whenever N_i has <= 0 side-chain carbons
    within 1.65 A (excluding cyclic secondary-amine imides strictly by 3D covalent geometry!).

    Returns:
      dip_xyz: (K_dip, 3) float64 positions of dipole point charges
      dip_q:   (K_dip,) float64 partial charges (strictly neutral: sum(dip_q) == 0.0)
      nh_xyz:  (K_nh, 3) float64 amide-N donor positions (for 3D phosphate-nest motif detection)
    """
    L = len(ca_coords)
    order = np.argsort(res_idx)
    res_sorted = res_idx[order]
    splits = np.searchsorted(res_sorted, np.arange(L + 1))

    bb_N = np.full((L, 3), np.nan, dtype=np.float64)
    bb_C = np.full((L, 3), np.nan, dtype=np.float64)
    bb_O = np.full((L, 3), np.nan, dtype=np.float64)
    n_has_sc_bond = np.zeros(L, dtype=bool)

    for ri in range(L):
        idxs = order[splits[ri] : splits[ri + 1]]
        if len(idxs) == 0:
            continue
        bb_i = idxs[is_bb[idxs]]
        sc_i = idxs[~is_bb[idxs]]
        n_idx = bb_i[elems[bb_i] == 1]
        o_idx = bb_i[elems[bb_i] == 2]
        c_idx = bb_i[elems[bb_i] == 0]
        if len(n_idx) >= 1:
            bb_N[ri] = coords[n_idx[0]]
            if len(sc_i) > 0:
                d_n_sc = np.linalg.norm(coords[sc_i] - bb_N[ri][None, :], axis=1)
                if np.any((d_n_sc > 0.5) & (d_n_sc <= 1.65) & (elems[sc_i] == 0)):
                    n_has_sc_bond[ri] = True
        if len(o_idx) >= 1:
            # Pick backbone O closest to any backbone C (handles C-terminal OXT deterministically)
            if len(c_idx) >= 1:
                D_oc = cdist(coords[o_idx], coords[c_idx])
                oi, ci = np.unravel_index(int(np.argmin(D_oc)), D_oc.shape)
                if D_oc[oi, ci] <= 1.55:
                    bb_O[ri] = coords[o_idx[oi]]
                    bb_C[ri] = coords[c_idx[ci]]

    dip_xyz_list = []
    dip_q_list = []
    nh_xyz_list = []

    # Carbonyl dipoles: C (+0.42) = O (-0.42)
    for ri in range(L):
        if np.all(np.isfinite(bb_C[ri])) and np.all(np.isfinite(bb_O[ri])):
            dip_xyz_list.append(bb_C[ri])
            dip_q_list.append(0.42)
            dip_xyz_list.append(bb_O[ri])
            dip_q_list.append(-0.42)

    # Amide N-H dipoles: N (-0.30) - H (+0.30) along exact unit bisector
    for ri in range(1, L):
        if n_has_sc_bond[ri]:
            continue
        if not (np.all(np.isfinite(bb_N[ri])) and np.all(np.isfinite(bb_C[ri - 1]))):
            continue
        d_pep = float(np.linalg.norm(bb_N[ri] - bb_C[ri - 1]))
        if not (1.0 <= d_pep <= 1.85):
            continue
        v1 = bb_N[ri] - ca_coords[ri]
        v2 = bb_N[ri] - bb_C[ri - 1]
        n1, n2 = float(np.linalg.norm(v1)), float(np.linalg.norm(v2))
        if n1 < 0.8 or n2 < 0.8:
            continue
        bis = v1 / n1 + v2 / n2
        bn = float(np.linalg.norm(bis))
        if bn < 1e-6:
            continue
        h_pos = bb_N[ri] + 1.01 * (bis / bn)
        dip_xyz_list.append(bb_N[ri])
        dip_q_list.append(-0.30)
        dip_xyz_list.append(h_pos)
        dip_q_list.append(0.30)
        nh_xyz_list.append(h_pos)

    if not dip_xyz_list:
        return np.zeros((0, 3), dtype=np.float64), np.zeros((0,), dtype=np.float64), np.zeros((0, 3), dtype=np.float64)
    nh_arr = np.array(nh_xyz_list, dtype=np.float64) if nh_xyz_list else np.zeros((0, 3), dtype=np.float64)
    return np.array(dip_xyz_list, dtype=np.float64), np.array(dip_q_list, dtype=np.float64), nh_arr


def _eval_screened_phi_and_E(
    query_xyz: np.ndarray,
    src_xyz: np.ndarray,
    src_q: np.ndarray,
    lam: float,
    soft_r2: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Exact smooth screened Debye-Huckel potential Phi(x) and electric field E(x) = -grad Phi(x).

    Phi(x) = sum_a q_a * exp(-r_a / lam) / r_a, where r_a = sqrt(||x - x_a||^2 + soft_r2).
    E(x)   = -grad_x Phi(x) = sum_a q_a * exp(-r_a / lam) * (1/r_a^3 + 1/(lam * r_a^2)) * (x - x_a).
    Strictly SE(3)-equivariant for E(x) and strictly SE(3)-invariant for Phi(x) and ||E(x)||!
    """
    nq = len(query_xyz)
    if nq == 0 or len(src_xyz) == 0:
        return np.zeros(nq, dtype=np.float64), np.zeros((nq, 3), dtype=np.float64)

    # Chunked evaluation to keep memory small even on larger proteins
    phi = np.zeros(nq, dtype=np.float64)
    E = np.zeros((nq, 3), dtype=np.float64)
    inv_lam = 1.0 / lam
    bs = 128
    for st in range(0, nq, bs):
        q_blk = query_xyz[st : st + bs]  # (B, 3)
        diff = q_blk[:, None, :] - src_xyz[None, :, :]  # (B, S, 3)
        r2 = np.sum(diff * diff, axis=2) + soft_r2  # (B, S)
        r = np.sqrt(r2)
        exp_r = np.exp(-r * inv_lam)
        inv_r = 1.0 / r
        phi[st : st + bs] = (exp_r * inv_r) @ src_q
        # E_coeff = q_a * exp(-r/lam) * (1/r^3 + 1/(lam*r^2))
        coeff = (exp_r * (inv_r * inv_r * (inv_r + inv_lam))) * src_q[None, :]  # (B, S)
        E[st : st + bs] = np.einsum("bs,bsk->bk", coeff, diff)
    return phi, E


def _discover_alpha_pockets(
    coords: np.ndarray,
    res_idx: np.ndarray,
    ca_coords: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, list[np.ndarray]]:
    """Exact 3D Delaunay alpha-sphere void discovery & connected pocket clustering (SE(3)-invariant!).

    Finds empty interstitial circumspheres of the heavy-atom Delaunay tetrahedralization with:
      - 3.0 A <= R <= 6.6 A (physical ligand/substrate pocket cavity scale)
      - >= 3 distinct residues on the 4 defining atoms (true inter-residue pocket void)
      - >= 12 heavy atoms within 10.0 A of the circumcenter (enclosed pocket, not exterior bulk)
    Clusters alpha-spheres with center-to-center distance <= 4.5 A into pockets P_1, P_2, ...
    ranked strictly by cubic void-volume proxy sum(R^3).
    """
    M = len(coords)
    if M < 16:
        return np.zeros((0, 3), dtype=np.float64), np.zeros((0,), dtype=np.float64), []

    # Center coordinates before Delaunay for exact translation invariance & conditioning!
    c0 = coords.mean(axis=0)
    pts = coords - c0[None, :]
    tri = Delaunay(pts)
    simplices = tri.simplices  # (T, 4)

    # Filter to inter-residue tetrahedra (>= 3 distinct residues!) before solving circumspheres
    s_res = res_idx[simplices]  # (T, 4)
    # Count unique residues per row vectorized
    s_sort = np.sort(s_res, axis=1)
    n_uniq = 1 + np.sum(s_sort[:, 1:] != s_sort[:, :-1], axis=1)
    valid_t = n_uniq >= 3
    simplices = simplices[valid_t]
    if len(simplices) == 0:
        return np.zeros((0, 3), dtype=np.float64), np.zeros((0,), dtype=np.float64), []

    # Vectorized exact circumsphere solver for all candidate tetrahedra
    P0 = pts[simplices[:, 0]]
    A = pts[simplices[:, 1]] - P0
    B = pts[simplices[:, 2]] - P0
    C = pts[simplices[:, 3]] - P0

    # Matrix M_mat = [A, B, C] per tetrahedron (T, 3, 3)
    M_mat = np.stack([A, B, C], axis=1)
    det = np.linalg.det(M_mat)
    nondeg = np.abs(det) > 1e-4
    M_mat = M_mat[nondeg]
    P0 = P0[nondeg]
    A = A[nondeg]
    B = B[nondeg]
    C = C[nondeg]
    if len(M_mat) == 0:
        return np.zeros((0, 3), dtype=np.float64), np.zeros((0,), dtype=np.float64), []

    rhs = 0.5 * np.stack([np.sum(A * A, axis=1), np.sum(B * B, axis=1), np.sum(C * C, axis=1)], axis=1)  # (T, 3)
    u = np.linalg.solve(M_mat, rhs[..., None])[..., 0]  # (T, 3)
    R = np.linalg.norm(u, axis=1)
    r_ok = (R >= 3.0) & (R <= 6.6)
    centers = P0[r_ok] + u[r_ok] + c0[None, :]
    radii = R[r_ok]
    if len(centers) == 0:
        return np.zeros((0, 3), dtype=np.float64), np.zeros((0,), dtype=np.float64), []

    # Keep only enclosed pocket spheres (>= 12 heavy atoms within 10.0 A)
    D_ca_sph = cdist(centers, coords)
    n_enc = np.sum(D_ca_sph <= 10.0, axis=1)
    # Also enforce Delaunay empty-sphere sanity (min atom dist >= 2.75 A, guards numerical near-degenerate tets)
    d_min = np.min(D_ca_sph, axis=1)
    enc_ok = (n_enc >= 12) & (d_min >= 2.75)
    centers = centers[enc_ok]
    radii = radii[enc_ok]
    if len(centers) == 0:
        return np.zeros((0, 3), dtype=np.float64), np.zeros((0,), dtype=np.float64), []

    # Connected-component clustering (d <= 4.5 A) into discrete 3D pockets
    ns = len(centers)
    D_ss = squareform(pdist(centers)) if ns > 1 else np.zeros((1, 1))
    adj = D_ss <= 4.5
    visited = np.zeros(ns, dtype=bool)
    pockets: list[tuple[float, np.ndarray]] = []
    for i in range(ns):
        if visited[i]:
            continue
        stack = [i]
        visited[i] = True
        comp = []
        while stack:
            cur = stack.pop()
            comp.append(cur)
            for nb in np.where(adj[cur] & (~visited))[0]:
                visited[nb] = True
                stack.append(int(nb))
        arr = np.array(comp, dtype=np.int32)
        vol = float(np.sum(radii[arr] ** 3))
        pockets.append((vol, arr))

    pockets.sort(key=lambda x: (-x[0], -len(x[1])))
    return centers, radii, [arr for _, arr in pockets]


def featurize_pocket_field_3d(
    coords: np.ndarray,
    elems: np.ndarray,
    is_bb: np.ndarray,
    ca_coords: np.ndarray,
    res_idx: np.ndarray,
) -> np.ndarray:
    """Extract strictly SE(3)-invariant localized 3D active-pocket, electric-field & backbone-dipole physics!

    ZERO amino-acid names, ZERO sequence letters, ZERO HETATM atoms!
    """
    L = len(ca_coords)
    M = len(coords)
    sc_mask = ~is_bb
    species, q_sc, hydro = infer_physical_species_from_3d_geometry(coords, elems, is_bb, ca_coords, res_idx)

    # Pure-3D geometric side-chain subtypes (ZERO residue names!):
    #   - is_ring_atom: 5- or 6-membered closed covalent cycle (aromatic/histidine/proline)
    #   - is_imid_n:    2-N cationic ring (imidazole — 2 side-chain N within 2.6 A, no O within 2.55 A!)
    #   - is_hydrox_o:  single side-chain O with no other O or N within 2.55 A (Ser/Thr/Tyr OH!)
    is_ring_atom = np.zeros(M, dtype=bool)
    is_imid_n = np.zeros(M, dtype=bool)
    is_hydrox_o = np.zeros(M, dtype=bool)
    order_r = np.argsort(res_idx)
    res_sorted_r = res_idx[order_r]
    splits_r = np.searchsorted(res_sorted_r, np.arange(L + 1))

    for ri in range(L):
        idxs = order_r[splits_r[ri] : splits_r[ri + 1]]
        sc_idxs = idxs[~is_bb[idxs]]
        if len(sc_idxs) == 0:
            continue
        sc_xyz = coords[sc_idxs]
        sc_el = elems[sc_idxs]
        D_sc = squareform(pdist(sc_xyz)) if len(sc_idxs) > 1 else np.zeros((1, 1))
        np.fill_diagonal(D_sc, 99.0)

        # 2-core cycle detection for 5/6-membered rings
        if len(sc_idxs) >= 5:
            A_sc = (D_sc > 0.5) & (D_sc <= 1.62)
            alive = np.ones(len(sc_idxs), dtype=bool)
            for _ in range(len(sc_idxs)):
                deg_a = (A_sc & alive[None, :]).sum(axis=1)
                new_alive = alive & (deg_a >= 2)
                if np.array_equal(new_alive, alive):
                    break
                alive = new_alive
            if int(np.sum(alive)) >= 5:
                is_ring_atom[sc_idxs[alive]] = True

        # Imidazole 2-N & Hydroxyl O purely from 3D covalent bond neighborhood
        n_O_255 = np.sum((D_sc <= 2.55) & (sc_el[None, :] == 2), axis=1)
        n_N_260 = np.sum((D_sc <= 2.60) & (sc_el[None, :] == 1), axis=1)
        cat_n_idxs = []
        for k, gi in enumerate(sc_idxs):
            if sc_el[k] == 2 and n_O_255[k] == 0 and n_N_260[k] == 0:
                is_hydrox_o[gi] = True
            elif sc_el[k] == 1 and n_O_255[k] == 0 and n_N_260[k] >= 1:
                cat_n_idxs.append(gi)
        if len(cat_n_idxs) == 2:
            for gi in cat_n_idxs:
                is_imid_n[gi] = True

    # Build exact geometric charge-neutral Pauling/Hol backbone peptide dipoles (ZERO residue names!)
    dip_xyz, dip_q, nh_xyz = _build_backbone_dipoles_geometric(coords, elems, is_bb, ca_coords, res_idx)

    # Active side-chain charge sources
    q_idx = np.where(np.abs(q_sc) > 1e-6)[0]
    q_xyz = coords[q_idx]
    q_val = q_sc[q_idx]

    # Protein centroid, radius of gyration, and C-alpha burial/convexity geometry
    centroid = ca_coords.mean(axis=0)
    rad_ca = np.linalg.norm(ca_coords - centroid[None, :], axis=1)
    rg = max(float(np.sqrt(np.mean(rad_ca ** 2))), 1e-6)
    D_ca = squareform(pdist(ca_coords))
    M12 = (D_ca <= 12.0) & (D_ca > 1e-6)
    deg12 = M12.sum(axis=1).astype(np.float64)
    v_inward_ca = np.zeros((L, 3), dtype=np.float64)
    v_norm_ca = np.zeros(L, dtype=np.float64)
    for i in range(L):
        nbs = np.where(M12[i])[0]
        if len(nbs) >= 2:
            vec = (ca_coords[nbs] - ca_coords[i]).mean(axis=0)
            vn = float(np.linalg.norm(vec))
            v_norm_ca[i] = vn / 12.0
            if vn > 1e-8:
                v_inward_ca[i] = vec / vn

    # Discover 3D Delaunay alpha-sphere pockets!
    sph_xyz, sph_r, pockets = _discover_alpha_pockets(coords, res_idx, ca_coords)
    # Fallback cleanly if tiny structure has no alpha-spheres (never happens for >=65 aa globular domains, but safe!)
    if len(pockets) == 0:
        cleft_s = (deg12 / max(float(np.mean(deg12)), 1.0)) * v_norm_ca
        top_c = np.argsort(-cleft_s)[: max(5, L // 8)]
        sph_xyz = ca_coords[top_c]
        sph_r = np.full(len(top_c), 3.8, dtype=np.float64)
        pockets = [np.arange(len(top_c), dtype=np.int32)]

    # Evaluate exact physical fields (Phi_sc, E_sc, Phi_bb, E_bb) at ALL alpha-sphere pocket centers!
    phi_sc_s, E_sc_s = _eval_screened_phi_and_E(sph_xyz, q_xyz, q_val, lam=DEBYE_LAMBDA, soft_r2=2.25)
    phi_bb_s, E_bb_s = _eval_screened_phi_and_E(sph_xyz, dip_xyz, dip_q, lam=6.0, soft_r2=1.50)
    phi_tot_s = phi_sc_s + phi_bb_s
    E_tot_s = E_sc_s + E_bb_s
    Emag_sc_s = np.linalg.norm(E_sc_s, axis=1)
    Emag_bb_s = np.linalg.norm(E_bb_s, axis=1)
    Emag_tot_s = np.linalg.norm(E_tot_s, axis=1)

    # Sphere-level burial & directional aperture (measures buried cave vs open groove!)
    D_s_heavy = cdist(sph_xyz, coords)
    M10_s = D_s_heavy <= 10.0
    bur10_s = M10_s.sum(axis=1).astype(np.float64)
    inward_dir_s = np.zeros((len(sph_xyz), 3), dtype=np.float64)
    aperture_s = np.zeros(len(sph_xyz), dtype=np.float64)
    for si in range(len(sph_xyz)):
        nbs = np.where(M10_s[si])[0]
        if len(nbs) >= 3:
            vec = (coords[nbs] - sph_xyz[si]).mean(axis=0)
            vn = float(np.linalg.norm(vec))
            # Larger vn/10 means atoms lie mainly on ONE side -> open mouth; small vn/10 -> surrounded on all sides (deep buried cave)!
            aperture_s[si] = vn / 10.0
            if vn > 1e-8:
                inward_dir_s[si] = vec / vn

    feats: list[float] = []

    # =========================================================================
    # BLOCK A: POCKET VOID GEOMETRY & 3D MORPHOLOGY (16D)
    # =========================================================================
    p1 = pockets[0]
    p12 = np.concatenate(pockets[:2]) if len(pockets) >= 2 else p1
    vols = np.array([float(np.sum(sph_r[p] ** 3)) for p in pockets], dtype=np.float64)
    tot_vol = max(float(np.sum(vols)), 1e-6)
    n_sig_pockets = float(sum(1 for p in pockets if len(p) >= 5))

    p1_pts = sph_xyz[p1]
    p1_w = (sph_r[p1] ** 3)
    p1_w /= max(float(p1_w.sum()), 1e-12)
    p1_cent = (p1_w[:, None] * p1_pts).sum(axis=0)
    if len(p1) >= 3:
        rel_p1 = p1_pts - p1_cent[None, :]
        cov_p1 = (rel_p1.T * p1_w[None, :]) @ rel_p1
        cov_p1 = 0.5 * (cov_p1 + cov_p1.T)
        ev_p1 = np.sort(np.maximum(np.linalg.eigvalsh(cov_p1), 0.0))[::-1]
        s1, s2, s3 = math.sqrt(ev_p1[0]), math.sqrt(ev_p1[1]), math.sqrt(ev_p1[2])
        s1_safe = max(s1, 1e-6)
        p1_span = s1 / rg
        p1_r21 = s2 / s1_safe
        p1_r31 = s3 / s1_safe
        p1_lin = (s1 - s2) / s1_safe
        p1_plan = (s2 - s3) / s1_safe
    else:
        p1_span, p1_r21, p1_r31, p1_lin, p1_plan = 0.0, 1.0, 1.0, 0.0, 0.0

    p1_rad_depth = float(np.linalg.norm(p1_cent - centroid)) / rg
    feats.extend([
        float(len(sph_xyz)) / float(L),
        tot_vol / (float(L) * 100.0),
        n_sig_pockets / 10.0,
        float(vols[0] / tot_vol),
        float(np.sum(vols[:2]) / tot_vol),
        float(np.mean(sph_r[p1])),
        float(np.max(sph_r[p1])),
        p1_span,
        p1_r21,
        p1_r31,
        p1_lin,
        p1_plan,
        p1_rad_depth,
        float(np.mean(bur10_s[p1])) / 60.0,
        float(np.mean(aperture_s[p1])),
        float(np.mean(aperture_s[p1] < 0.22)),  # Fraction deeply enclosed cave spheres!
    ])

    # =========================================================================
    # BLOCK B: LOCALIZED VOID ELECTROSTATICS, BACKBONE-DIPOLE NEST & |E| (26D)
    # =========================================================================
    def _wmean(arr: np.ndarray, idx: np.ndarray) -> float:
        w = sph_r[idx] ** 3
        return float(np.sum(w * arr[idx]) / max(float(w.sum()), 1e-12))

    # Field coherence & inward alignment inside P1
    E_p1_mean_vec = (p1_w[:, None] * E_tot_s[p1]).sum(axis=0)
    E_p1_coherence = float(np.linalg.norm(E_p1_mean_vec) / max(_wmean(Emag_tot_s, p1), 1e-8))
    E_hat_p1 = E_tot_s[p1] / np.maximum(Emag_tot_s[p1, None], 1e-8)
    E_inward_align = float(np.sum(p1_w * np.sum(E_hat_p1 * inward_dir_s[p1], axis=1)))
    # Alignment of backbone-dipole E with side-chain E inside P1 (cooperative vs opposing catalysis!)
    E_bb_sc_cos = float(
        np.sum(
            p1_w
            * np.sum(
                (E_bb_s[p1] / np.maximum(Emag_bb_s[p1, None], 1e-8))
                * (E_sc_s[p1] / np.maximum(Emag_sc_s[p1, None], 1e-8)),
                axis=1,
            )
        )
    )

    # Max backbone-dipole nest across ALL pockets with >= 4 spheres (finds P-loop even if P2!)
    sig_pockets = [p for p in pockets if len(p) >= 4] or [p1]
    max_pkt_bb = max(_wmean(phi_bb_s, p) for p in sig_pockets)
    max_pkt_bb_p90 = max(float(np.percentile(phi_bb_s[p], 90)) for p in sig_pockets)
    max_pkt_Etot = max(_wmean(Emag_tot_s, p) for p in sig_pockets)

    feats.extend([
        _wmean(phi_sc_s, p1),
        float(np.std(phi_sc_s[p1])),
        float(np.max(phi_sc_s[p1])),
        float(np.min(phi_sc_s[p1])),
        float(np.mean(phi_sc_s[p1] > 0.25)),
        float(np.mean(phi_sc_s[p1] < -0.25)),
        _wmean(phi_bb_s, p1),
        float(np.max(phi_bb_s[p1])),
        float(np.min(phi_bb_s[p1])),
        float(np.percentile(phi_bb_s[p1], 90)),
        float(np.mean(phi_bb_s[p1] > 0.08)),
        max_pkt_bb,
        max_pkt_bb_p90,
        _wmean(phi_tot_s, p1),
        float(np.max(phi_tot_s[p1])),
        float(np.min(phi_tot_s[p1])),
        _wmean(Emag_sc_s, p1),
        _wmean(Emag_bb_s, p1),
        _wmean(Emag_tot_s, p1),
        float(np.percentile(Emag_tot_s[p1], 90)),
        max_pkt_Etot,
        E_p1_coherence,
        E_inward_align,
        E_bb_sc_cos,
        _wmean(phi_sc_s, p12),
        _wmean(phi_bb_s, p12),
    ])

    # =========================================================================
    # BLOCK C: POCKET WALL vs MOUTH CHEMISTRY & BIPOLAR KINASE/REDOX PEAKS (28D)
    # =========================================================================
    def _pocket_wall_profile(p_idx: np.ndarray) -> dict[str, float]:
        d_to_p = np.min(D_s_heavy[p_idx], axis=0)  # (M,)
        wall = sc_mask & (d_to_p <= 5.5)
        mouth = sc_mask & (d_to_p > 5.5) & (d_to_p <= 9.5)
        nw = max(int(np.sum(wall)), 1)
        nm = max(int(np.sum(mouth)), 1)
        f_sp = [float(np.sum(wall & (species == s))) / float(nw) for s in range(5)]
        f_ring_w = float(np.sum(wall & is_ring_atom)) / float(nw)
        f_oh_w = float(np.sum(wall & is_hydrox_o)) / float(nw)
        f_im_w = float(np.sum(wall & is_imid_n)) / float(nw)
        qpos_w = float(np.sum(q_sc[wall & (q_sc > 0)]))
        qneg_w = float(np.sum(-q_sc[wall & (q_sc < 0)]))
        bipolar_min = min(qpos_w, qneg_w) / math.sqrt(float(nw))
        bipolar_gm = math.sqrt(max(qpos_w * qneg_w, 0.0)) / math.sqrt(float(nw))
        # Intra-pocket hydrophobic-to-polar/charged dipole separation!
        hyd_w = wall & (species == 0)
        pol_w = wall & ((species == 2) | (species == 3) | is_hydrox_o | is_imid_n)
        if np.sum(hyd_w) >= 2 and np.sum(pol_w) >= 2:
            d_sep = float(np.linalg.norm(coords[hyd_w].mean(axis=0) - coords[pol_w].mean(axis=0))) / max(rg, 1e-6)
        else:
            d_sep = 0.0
        # Wall vs mouth contrasts
        hyd_m = float(np.sum(mouth & (species == 0))) / float(nm)
        pos_m = float(np.sum(mouth & (species == 2))) / float(nm)
        neg_m = float(np.sum(mouth & (species == 3))) / float(nm)
        sul_m = float(np.sum(mouth & (species == 4))) / float(nm)
        # Redox cavity score (buried S + imidazole/ring + low aperture)
        ap_mean = float(np.mean(aperture_s[p_idx]))
        redox_sig = (f_sp[4] * 3.0 + f_im_w * 2.0 + f_ring_w * 0.5) * max(0.0, 0.5 - ap_mean)
        # Elongated polar groove score (protease channel)
        pts_k = sph_xyz[p_idx]
        if len(p_idx) >= 4:
            rel_k = pts_k - pts_k.mean(axis=0)
            ev_k = np.sort(np.maximum(np.linalg.eigvalsh((rel_k.T @ rel_k) / len(p_idx)), 0.0))[::-1]
            lin_k = (math.sqrt(ev_k[0]) - math.sqrt(ev_k[1])) / max(math.sqrt(ev_k[0]), 1e-6)
        else:
            lin_k = 0.0
        groove_sig = lin_k * (f_oh_w + f_im_w + f_sp[3] + f_sp[1] * 0.3) * (0.2 + ap_mean)
        return {
            "f0": f_sp[0], "f1": f_sp[1], "f2": f_sp[2], "f3": f_sp[3], "f4": f_sp[4],
            "f_ring": f_ring_w, "f_oh": f_oh_w, "f_im": f_im_w,
            "qpos_n": qpos_w / math.sqrt(float(nw)), "qneg_n": qneg_w / math.sqrt(float(nw)),
            "bipolar_min": bipolar_min, "bipolar_gm": bipolar_gm, "d_sep": d_sep,
            "d_hyd_wm": f_sp[0] - hyd_m, "d_pos_wm": f_sp[2] - pos_m,
            "d_neg_wm": f_sp[3] - neg_m, "d_sul_wm": f_sp[4] - sul_m,
            "redox_sig": redox_sig, "groove_sig": groove_sig,
        }

    prof1 = _pocket_wall_profile(p1)
    prof_all = [_pocket_wall_profile(p) for p in sig_pockets[:6]]
    max_bipolar_gm = max(pr["bipolar_gm"] for pr in prof_all)
    max_bipolar_min = max(pr["bipolar_min"] for pr in prof_all)
    max_redox_sig = max(pr["redox_sig"] for pr in prof_all)
    max_groove_sig = max(pr["groove_sig"] for pr in prof_all)
    max_pkt_sul = max(pr["f4"] for pr in prof_all)
    max_pkt_im = max(pr["f_im"] for pr in prof_all)
    max_pkt_oh = max(pr["f_oh"] for pr in prof_all)
    max_pkt_ring = max(pr["f_ring"] for pr in prof_all)
    max_pkt_dsep = max(pr["d_sep"] for pr in prof_all)
    # Combined nucleotide-pocket score across pockets: bipolar + positive backbone nest!
    max_ntp_sig = max(
        prof_all[k]["bipolar_gm"] * max(_wmean(phi_bb_s, sig_pockets[k]), 0.0)
        for k in range(len(prof_all))
    )

    feats.extend([
        prof1["f0"], prof1["f1"], prof1["f2"], prof1["f3"], prof1["f4"],
        prof1["f_ring"], prof1["f_oh"], prof1["f_im"],
        prof1["qpos_n"], prof1["qneg_n"], prof1["bipolar_min"], prof1["bipolar_gm"],
        prof1["d_sep"],
        prof1["d_hyd_wm"], prof1["d_pos_wm"], prof1["d_neg_wm"], prof1["d_sul_wm"],
        prof1["redox_sig"], prof1["groove_sig"],
        max_bipolar_gm, max_bipolar_min, max_redox_sig, max_groove_sig,
        max_pkt_sul, max_pkt_im, max_pkt_oh, max_pkt_ring, max_ntp_sig,
    ])

    # =========================================================================
    # BLOCK D: 3D GEOMETRIC CATALYTIC MOTIFS & CONVEX-VS-CONCAVE CONTRAST (22D)
    # =========================================================================
    # Per-residue geometric centers of reactive chemical groups (ZERO residue names!)
    def _res_group_centers(atom_mask: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        idxs = np.where(atom_mask)[0]
        if len(idxs) == 0:
            return np.zeros((0, 3), dtype=np.float64), np.zeros((0,), dtype=np.int32)
        ur = np.unique(res_idx[idxs])
        pts_g = np.array([coords[idxs[res_idx[idxs] == r]].mean(axis=0) for r in ur], dtype=np.float64)
        return pts_g, ur.astype(np.int32)

    nuc_xyz, nuc_r = _res_group_centers(sc_mask & (is_hydrox_o | (species == 4)))
    im_xyz, im_r = _res_group_centers(sc_mask & is_imid_n)
    ani_xyz, ani_r = _res_group_centers(sc_mask & (species == 3))
    cat_xyz, cat_r = _res_group_centers(sc_mask & (species == 2) & (~is_imid_n))
    sul_xyz, sul_r = _res_group_centers(sc_mask & (species == 4))

    # 1. Catalytic Triad 3D Triangles: (Nucleophile O/S, Imidazole-2N, Carboxylate-O) all pairwise <= 6.5 A
    n_triads = 0.0
    n_triads_pkt = 0.0
    if len(nuc_xyz) > 0 and len(im_xyz) > 0 and len(ani_xyz) > 0:
        D_ni = cdist(nuc_xyz, im_xyz)
        D_ia = cdist(im_xyz, ani_xyz)
        D_na = cdist(nuc_xyz, ani_xyz)
        d_im_pkt = np.min(cdist(im_xyz, sph_xyz), axis=1)
        for j in range(len(im_xyz)):
            ns_ok = np.where((D_ni[:, j] <= 6.5) & (nuc_r != im_r[j]))[0]
            as_ok = np.where((D_ia[j, :] <= 6.5) & (ani_r != im_r[j]))[0]
            if len(ns_ok) > 0 and len(as_ok) > 0:
                sub = D_na[np.ix_(ns_ok, as_ok)]
                hits = int(np.sum(sub <= 7.5))
                if hits > 0:
                    n_triads += float(hits)
                    if d_im_pkt[j] <= 6.0:
                        n_triads_pkt += float(hits)

    # 2. Redox Sulfur & Imidazole Metal-Coordination Clusters (ZERO HETATM metals!)
    n_ss_disulf = 0.0
    n_ss_cluster = 0.0
    if len(sul_xyz) >= 2:
        D_ss = squareform(pdist(sul_xyz))
        tri_u = np.triu(np.ones_like(D_ss, dtype=bool), k=1)
        n_ss_disulf = float(np.sum((D_ss <= 2.6) & tri_u))
        n_ss_cluster = float(np.sum((D_ss > 2.6) & (D_ss <= 7.0) & tri_u))

    n_im_im = 0.0
    if len(im_xyz) >= 2:
        D_ii = squareform(pdist(im_xyz))
        n_im_im = float(np.sum((D_ii <= 7.0) & np.triu(np.ones_like(D_ii, dtype=bool), k=1)))

    n_sul_im = float(np.sum(cdist(sul_xyz, im_xyz) <= 6.5)) if (len(sul_xyz) > 0 and len(im_xyz) > 0) else 0.0

    # 3. Bipolar Mg2+/Phosphate 3D Motif: (Carboxylate, Basic-N, high-Phi_bb pocket sphere) within 7.0 A
    n_bipolar_triplets = 0.0
    high_bb_sph = sph_xyz[phi_bb_s > 0.06]
    if len(ani_xyz) > 0 and len(cat_xyz) > 0 and len(high_bb_sph) > 0:
        d_a_s = np.min(cdist(ani_xyz, high_bb_sph), axis=1)
        d_c_s = np.min(cdist(cat_xyz, high_bb_sph), axis=1)
        a_near = ani_xyz[d_a_s <= 6.5]
        c_near = cat_xyz[d_c_s <= 6.5]
        if len(a_near) > 0 and len(c_near) > 0:
            n_bipolar_triplets = float(np.sum(cdist(a_near, c_near) <= 8.5))

    # 4. Amide N-H Nest Density (3+ sequential backbone N-H dipoles pointing within 4.0 A of same pocket sphere!)
    max_nh_nest = 0.0
    frac_nh_nest = 0.0
    if len(nh_xyz) >= 3:
        D_s_nh = cdist(sph_xyz, nh_xyz)
        nh_cnt = np.sum(D_s_nh <= 4.2, axis=1)
        max_nh_nest = float(np.max(nh_cnt))
        frac_nh_nest = float(np.mean(nh_cnt >= 3))

    # 5. Convex Protruding Surface Ridge vs. Concave Pocket Electrostatic & Electric-Field Contrast!
    # Convex protruding residues: low neighbor count (deg12 <= 30th pct) AND strong outward exposure (v_norm_ca >= median)
    is_convex = (deg12 <= np.percentile(deg12, 30)) & (v_norm_ca >= np.percentile(v_norm_ca, 45))
    if not np.any(is_convex):
        is_convex = deg12 <= np.percentile(deg12, 35)
    conv_pts = ca_coords[is_convex]
    phi_sc_cv, E_sc_cv = _eval_screened_phi_and_E(conv_pts, q_xyz, q_val, lam=DEBYE_LAMBDA, soft_r2=2.25)
    phi_bb_cv, E_bb_cv = _eval_screened_phi_and_E(conv_pts, dip_xyz, dip_q, lam=6.0, soft_r2=1.50)
    Emag_cv = np.linalg.norm(E_sc_cv + E_bb_cv, axis=1)

    p1_phi_sc = _wmean(phi_sc_s, p1)
    p1_phi_bb = _wmean(phi_bb_s, p1)
    p1_Emag = _wmean(Emag_tot_s, p1)

    # Global backbone-dipole potential across all CA (helix macrodipole strength)
    phi_bb_all, E_bb_all = _eval_screened_phi_and_E(ca_coords, dip_xyz, dip_q, lam=6.0, soft_r2=1.50)
    Emag_bb_all = np.linalg.norm(E_bb_all, axis=1)

    feats.extend([
        math.log1p(n_triads) / 3.0,
        math.log1p(n_triads_pkt) / 3.0,
        math.log1p(n_ss_disulf) / 2.0,
        math.log1p(n_ss_cluster) / 3.0,
        math.log1p(n_im_im) / 2.5,
        math.log1p(n_sul_im) / 2.5,
        math.log1p(n_bipolar_triplets) / 3.0,
        max_nh_nest / 6.0,
        frac_nh_nest,
        max_pkt_dsep,
        float(np.mean(phi_sc_cv)),
        float(np.percentile(phi_sc_cv, 90)),
        float(np.mean(phi_sc_cv > 0.30)),
        float(np.mean(phi_sc_cv) - p1_phi_sc),      # Positive -> DNA/RNA convex ridge; Negative -> enzyme pocket!
        float(np.percentile(phi_sc_cv, 90) - float(np.max(phi_sc_s[p1]))),
        float(np.mean(phi_bb_cv)),
        float(p1_phi_bb - float(np.mean(phi_bb_cv))),  # Positive -> pocket backbone-dipole nest!
        float(np.mean(Emag_cv)),
        float(p1_Emag / max(float(np.mean(Emag_cv)), 1e-4)),  # Catalytic field focusing ratio!
        float(np.mean(phi_bb_all)),
        float(np.std(phi_bb_all)),
        float(np.mean(Emag_bb_all)),
    ])

    out = np.array(feats, dtype=np.float64)
    assert np.all(np.isfinite(out)), "Non-finite value in featurize_pocket_field_3d!"
    return out


def _extract_worker(task: tuple[int, str, str, str]) -> tuple[int, np.ndarray, bool]:
    idx, pdb_id, auth_chain, expected_sha = task
    gz_path = PDB_CACHE / f"{pdb_id.lower()}.pdb.gz"
    sha_ok = sha256(gz_path.read_bytes()).hexdigest() == expected_sha
    coords, elems, is_bb, ca_coords, res_idx = parse_heavy_atoms_no_resname(pdb_id, auth_chain)
    fp = featurize_pocket_field_3d(coords, elems, is_bb, ca_coords, res_idx)
    return idx, fp, sha_ok


def grouped_sf_cv5_ridge_acc(X: np.ndarray, y: np.ndarray, sf_ids: list[str], lams=(0.3, 1.0, 3.0, 10.0, 30.0)) -> tuple[float, float]:
    """Superfamily-grouped 5-fold CV strictly inside CAL (zero test data touched!)."""
    uniq_sf = sorted(set(sf_ids))
    # Deterministic balanced round-robin assignment of superfamilies to 5 folds sorted by size
    sf_to_idxs: dict[str, list[int]] = {s: [] for s in uniq_sf}
    for i, s in enumerate(sf_ids):
        sf_to_idxs[s].append(i)
    uniq_sf.sort(key=lambda s: (-len(sf_to_idxs[s]), s))
    folds: list[list[int]] = [[] for _ in range(5)]
    for k, s in enumerate(uniq_sf):
        # Assign to currently smallest fold
        tgt = int(np.argmin([len(f) for f in folds]))
        folds[tgt].extend(sf_to_idxs[s])

    n = len(y)
    Y = np.eye(4, dtype=np.float64)[y]
    best_lam, best_acc = 3.0, -1.0
    for lam in lams:
        correct = 0
        for f in range(5):
            va = np.array(folds[f], dtype=int)
            tr = np.setdiff1d(np.arange(n), va)
            Xtr, Ytr = X[tr], Y[tr]
            Xva, yva = X[va], y[va]
            W = np.linalg.solve(Xtr.T @ Xtr + lam * np.eye(X.shape[1]), Xtr.T @ Ytr)
            pred = np.argmax(Xva @ W, axis=1)
            correct += int(np.sum(pred == yva))
        acc = float(correct) / float(n)
        if acc > best_acc:
            best_acc = acc
            best_lam = float(lam)
    return best_lam, best_acc


def main() -> None:
    t0 = time.time()
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    meta = json.loads((P07_DIR / "catalytic_cohort_metadata.json").read_text())
    cal_recs = meta["cal_records"]
    test_recs = meta["test_records"]
    seal_audit = dict(meta["seal_audit"])
    raw_p07 = dict(np.load(P07_DIR / "catalytic_raw_features.npz"))
    y_cal = raw_p07["y_cal"].astype(int)
    y_test = raw_p07["y_test"].astype(int)
    test_regimes = [r["test_regime"] for r in test_recs]
    cal_sfs = [r["superfamily_id"] for r in cal_recs]

    all_recs = cal_recs + test_recs
    n_cal, n_test = len(cal_recs), len(test_recs)
    print(
        f"[PROT-P08 Stage 1] Extracting pure-physics localized 3D active-pocket + dipole + |E| fields "
        f"for {len(all_recs)} sealed catalytic domains ({n_cal} CAL + {n_test} TEST)...",
        flush=True,
    )

    # 1. Parallel extraction + SHA-256 verification of every cached PDB!
    tasks = [(i, r["pdb_id"], r["auth_chain"], r["pdb_gz_sha256"]) for i, r in enumerate(all_recs)]
    X_pkt_all = [None] * len(all_recs)
    n_sha_ok = 0
    with concurrent.futures.ProcessPoolExecutor(max_workers=8) as ex:
        for idx, fp, sha_ok in ex.map(_extract_worker, tasks):
            X_pkt_all[idx] = fp
            if sha_ok:
                n_sha_ok += 1
    assert n_sha_ok == len(all_recs), f"PDB SHA mismatch: {n_sha_ok}/{len(all_recs)}"
    X_pkt_mat = np.stack(X_pkt_all, axis=0)
    X_pkt_cal_raw = X_pkt_mat[:n_cal]
    X_pkt_test_raw = X_pkt_mat[n_cal:]
    d_pkt = X_pkt_mat.shape[1]
    print(f"  Extracted PocketField3D: {d_pkt}D | PDB SHA-256 verified: {n_sha_ok}/{len(all_recs)} (100%)", flush=True)

    # 2. Strict SE(3) invariance & EXACT residue-name-erasure audit on 10 real proteins!
    rng = np.random.default_rng(SEED)
    max_se3_err = 0.0
    max_resname_err = 0.0
    for r in cal_recs[:10]:
        gz_path = PDB_CACHE / f"{r['pdb_id'].lower()}.pdb.gz"
        with gzip.open(gz_path, "rt", encoding="utf-8", errors="ignore") as f:
            orig_lines = f.readlines()
        # Erase EVERY residue name (columns 17:20 -> "UNK") AND strip ALL HETATM lines!
        erased_lines = [
            (ln[:17] + "UNK" + ln[20:]) if ln.startswith("ATOM  ") else ln
            for ln in orig_lines
            if not ln.startswith("HETATM")
        ]
        c0, e0, b0, ca0, ri0 = parse_heavy_atoms_no_resname(r["pdb_id"], r["auth_chain"])
        c1, e1, b1, ca1, ri1 = _parse_heavy_atoms_from_lines(erased_lines, r["auth_chain"])
        f0 = featurize_pocket_field_3d(c0, e0, b0, ca0, ri0)
        f_erased = featurize_pocket_field_3d(c1, e1, b1, ca1, ri1)
        max_resname_err = max(max_resname_err, float(np.max(np.abs(f0 - f_erased))))

        Q, _ = np.linalg.qr(rng.standard_normal((3, 3)))
        if np.linalg.det(Q) < 0:
            Q[:, 0] *= -1.0
        t = rng.uniform(-75.0, 75.0, size=(1, 3))
        f_rot = featurize_pocket_field_3d(c0 @ Q.T + t, e0, b0, ca0 @ Q.T + t, ri0)
        max_se3_err = max(max_se3_err, float(np.max(np.abs(f0 - f_rot))))

    assert max_resname_err == 0.0, f"Residue-name leakage detected: {max_resname_err}"
    assert max_se3_err < 1e-10, f"SE(3) invariance violated: {max_se3_err}"
    print(
        f"[Verify] PocketField3D ({d_pkt}D): SE(3) max_abs_err = {max_se3_err:.2e} | "
        f"resName-erased max_abs_err = {max_resname_err:.2e} | HETATM = 0",
        flush=True,
    )

    # 3. Standardize strictly on CAL (zero test leakage!)
    Xbb_c, Xbb_t = standardize_unit(raw_p07["X_bb_cal"], raw_p07["X_bb_test"])
    Xph_c, Xph_t = standardize_unit(raw_p07["X_ph_cal"], raw_p07["X_ph_test"])
    Xpk_c, Xpk_t = standardize_unit(X_pkt_cal_raw, X_pkt_test_raw)
    Xel_c, Xel_t = standardize_unit(raw_p07["X_el_cal"], raw_p07["X_el_test"])
    Xbk_c, Xbk_t = standardize_unit(raw_p07["X_bk_cal"], raw_p07["X_bk_test"])
    Xaa_c, Xaa_t = standardize_unit(raw_p07["X_aa_cal"], raw_p07["X_aa_test"])

    # Pure Surface+Pocket balanced unit-norm fusion (ZERO backbone torsion!)
    Xsp_c = np.concatenate([Xph_c, Xpk_c], axis=1)
    Xsp_t = np.concatenate([Xph_t, Xpk_t], axis=1)
    Xsp_c /= np.maximum(np.linalg.norm(Xsp_c, axis=1, keepdims=True), 1e-12)
    Xsp_t /= np.maximum(np.linalg.norm(Xsp_t, axis=1, keepdims=True), 1e-12)

    # Also build equal-norm 3-block unified (Surface + Pocket + Backbone) for completeness
    Xall_c = np.concatenate([Xsp_c, Xbb_c], axis=1)
    Xall_t = np.concatenate([Xsp_t, Xbb_t], axis=1)
    Xall_c /= np.maximum(np.linalg.norm(Xall_c, axis=1, keepdims=True), 1e-12)
    Xall_t /= np.maximum(np.linalg.norm(Xall_t, axis=1, keepdims=True), 1e-12)

    def _build_rbf_pair(Xc: np.ndarray, Xt: np.ndarray, k_s: int):
        _, sig_med = build_sparse_cosine_rbf(Xc, k=k_s)
        W_c, sig_use = build_sparse_cosine_rbf(Xc, k=k_s, sigma=0.75 * sig_med)
        W_tc, _ = build_sparse_cosine_rbf(Xt, Xc, k=k_s, sigma=sig_use)
        return W_c, W_tc

    # 4. Select Living Sphere (k_knn, dim) on SurfPocket STRICTLY via Superfamily-Grouped 5-Fold CV on CAL!
    print("\n[CAL-Only Superfamily-Grouped CV] Selecting Living Sphere geometry (k_knn, dim) strictly on CAL...", flush=True)
    cv_grid = []
    for k_cand, d_cand in [(25, 64), (35, 64), (35, 128), (50, 96)]:
        W_c, W_tc = _build_rbf_pair(Xsp_c, Xsp_t, k_cand)
        sp_cand = settle_coherence_capital_sphere_scaled(W_c, W_tc, dim=d_cand, n_workers=8)
        lam_cv, acc_cv = grouped_sf_cv5_ridge_acc(sp_cand["Z_cal_live"], y_cal, cal_sfs)
        cv_grid.append({
            "k_knn": k_cand,
            "dim": d_cand,
            "cal_sf_cv5_acc": acc_cv,
            "cal_sf_cv5_lam": lam_cv,
            "pr_final": sp_cand["pr_final"],
            "capital_init": sp_cand["capital_init"],
            "capital_final": sp_cand["capital_final"],
            "capital_monotone": sp_cand["capital_monotone"],
            "clr_motion": sp_cand["test_clr_rel_motion"],
        })
        print(
            f"  (k={k_cand:2d}, dim={d_cand:3d}) | CAL SF-Grouped CV5={100*acc_cv:5.1f}% (lam={lam_cv}) | "
            f"Cap {sp_cand['capital_init']:.2f}->{sp_cand['capital_final']:.2f} mono={sp_cand['capital_monotone']} "
            f"PR={sp_cand['pr_final']:.1f} CLR_mot={sp_cand['test_clr_rel_motion']:.3f}",
            flush=True,
        )

    best_cfg = max(cv_grid, key=lambda r: r["cal_sf_cv5_acc"])
    k_sel, dim_sel = int(best_cfg["k_knn"]), int(best_cfg["dim"])
    print(f"  -> Locked strictly by CAL SF-Grouped CV5: k_knn={k_sel}, dim={dim_sel} (CAL CV5={100*best_cfg['cal_sf_cv5_acc']:.1f}%)\n", flush=True)

    # 5. Build ALL 4 dedicated Living Coherence-Capital Spheres using locked (k_sel, dim_sel)!
    def _build_sphere(name: str, Xc: np.ndarray, Xt: np.ndarray) -> dict:
        W_c, W_tc = _build_rbf_pair(Xc, Xt, k_sel)
        sp = settle_coherence_capital_sphere_scaled(W_c, W_tc, dim=dim_sel, n_workers=8)
        print(
            f"  [Sphere {name:14s}] Cap {sp['capital_init']:.2f}->{sp['capital_final']:.2f} "
            f"mono={sp['capital_monotone']} PR={sp['pr_final']:.1f} CLR_mot={sp['test_clr_rel_motion']:.3f}",
            flush=True,
        )
        return sp

    sp_surf121 = _build_sphere("surf121_only", Xph_c, Xph_t)
    sp_pktnew = _build_sphere("pocket_new", Xpk_c, Xpk_t)
    sp_surfpkt = _build_sphere("surfpocket", Xsp_c, Xsp_t)
    sp_hybrid = _build_sphere("hybrid_dual", Xall_c, Xall_t)

    # Dual-channel concatenation of pure SurfPocket Living Sphere + Backbone Living Sphere (zero dilution inside each!)
    sp_bb = _build_sphere("backbone_only", Xbb_c, Xbb_t)

    def _concat_unit(A: np.ndarray, B: np.ndarray) -> np.ndarray:
        M_ab = np.concatenate([A, B], axis=1)
        return M_ab / np.maximum(np.linalg.norm(M_ab, axis=1, keepdims=True), 1e-12)

    Z_dual_sp_bb_cal_live = _concat_unit(sp_surfpkt["Z_cal_live"], sp_bb["Z_cal_live"])
    Z_dual_sp_bb_test_live = _concat_unit(sp_surfpkt["Z_test_live"], sp_bb["Z_test_live"])

    # 6. Evaluate ALL arms with BOTH Superfamily-Grouped CAL-CV Ridge AND Zero-Weight NW15!
    print("\n=== PROT-P08 STAGE 1: PURE-PHYSICS GEOMETRY ON SEALED 100% CATALYTIC TEST (33 RemHom + 87 UnseenSF) ===", flush=True)
    arm_mats = {
        "surfpocket_live": (sp_surfpkt["Z_cal_live"], sp_surfpkt["Z_test_live"]),
        "surfpocket_settled": (sp_surfpkt["Z_cal_settled"], sp_surfpkt["Z_test_settled"]),
        "surfpocket_static": (sp_surfpkt["Z_cal_static"], sp_surfpkt["Z_test_static"]),
        "surf121_live": (sp_surf121["Z_cal_live"], sp_surf121["Z_test_live"]),
        "surf121_settled": (sp_surf121["Z_cal_settled"], sp_surf121["Z_test_settled"]),
        "surf121_static": (sp_surf121["Z_cal_static"], sp_surf121["Z_test_static"]),
        "pocket_new_live": (sp_pktnew["Z_cal_live"], sp_pktnew["Z_test_live"]),
        "pocket_new_raw": (Xpk_c, Xpk_t),
        "surfpocket_raw": (Xsp_c, Xsp_t),
        "surf121_raw_p07": (Xph_c, Xph_t),
        "hybrid_dual_live": (Z_dual_sp_bb_cal_live, Z_dual_sp_bb_test_live),
        "hybrid_single_live": (sp_hybrid["Z_cal_live"], sp_hybrid["Z_test_live"]),
        "hybrid_single_settled": (sp_hybrid["Z_cal_settled"], sp_hybrid["Z_test_settled"]),
        "hybrid_single_static": (sp_hybrid["Z_cal_static"], sp_hybrid["Z_test_static"]),
        "backbone_only_raw": (Xbb_c, Xbb_t),
        "aacomp20d_seq_only": (Xaa_c, Xaa_t),
        "elem_comp_5d": (Xel_c, Xel_t),
        "bulk4d_control": (Xbk_c, Xbk_t),
    }

    arms_eval: dict[str, dict] = {}
    for aname, (Zc, Zt) in arm_mats.items():
        lam_sf, cv_sf = grouped_sf_cv5_ridge_acc(Zc, y_cal, cal_sfs)
        res = eval_probes_extended(Zc, y_cal, Zt, y_test, test_regimes, lam=lam_sf)
        res["cal_sf_cv5_lam"] = lam_sf
        res["cal_sf_cv5_acc"] = cv_sf
        arms_eval[aname] = res
        pc = "/".join(f"{100*x:.0f}" for x in res["ridge_per_class"])
        print(
            f"  {aname:20s} | CAL_SF_CV={100*cv_sf:4.1f}%(lam={lam_sf:4.1f}) | "
            f"Ridge All={100*res['ridge_4way']:4.1f}% [{pc:11s}] Rem={100*res['ridge_remote_homolog_lt28']:4.1f}% Uns={100*res['ridge_unseen_superfamily']:4.1f}% | "
            f"NW15 All={100*res['nw15_4way']:4.1f}% Rem={100*res['nw15_remhom']:4.1f}% Uns={100*res['nw15_unseensf']:4.1f}%",
            flush=True,
        )

    # Multi-seed (20-permutation) shuffled null distribution on surfpocket_live for honest variance check!
    shuf_accs_all, shuf_accs_uns = [], []
    for s_i in range(20):
        rng_s = np.random.default_rng(SEED + 1000 + s_i)
        y_sh = y_cal[rng_s.permutation(len(y_cal))]
        rs = eval_probes_extended(sp_surfpkt["Z_cal_live"], y_sh, sp_surfpkt["Z_test_live"], y_test, test_regimes, lam=3.0)
        shuf_accs_all.append(rs["ridge_4way"])
        shuf_accs_uns.append(rs["ridge_unseen_superfamily"])
    shuf_summary = {
        "n_perms": 20,
        "ridge_all_mean": float(np.mean(shuf_accs_all)),
        "ridge_all_std": float(np.std(shuf_accs_all)),
        "ridge_uns_mean": float(np.mean(shuf_accs_uns)),
        "ridge_uns_std": float(np.std(shuf_accs_uns)),
    }
    print(
        f"  {'shuffled_20perm':20s} | Ridge All={100*shuf_summary['ridge_all_mean']:4.1f}±{100*shuf_summary['ridge_all_std']:.1f}% | "
        f"Uns={100*shuf_summary['ridge_uns_mean']:4.1f}±{100*shuf_summary['ridge_uns_std']:.1f}%",
        flush=True,
    )

    # 7. Save bundle + Stage 1 summary!
    np.savez_compressed(
        OUT_DIR / "surface_pocket_bundle.npz",
        y_cal=y_cal,
        y_test=y_test,
        Xpk_cal_raw=X_pkt_cal_raw.astype(np.float32),
        Xpk_test_raw=X_pkt_test_raw.astype(np.float32),
        Xpk_cal=Xpk_c.astype(np.float32),
        Xpk_test=Xpk_t.astype(np.float32),
        Xph_cal=Xph_c.astype(np.float32),
        Xph_test=Xph_t.astype(np.float32),
        Xsp_cal=Xsp_c.astype(np.float32),
        Xsp_test=Xsp_t.astype(np.float32),
        Xbb_cal=Xbb_c.astype(np.float32),
        Xbb_test=Xbb_t.astype(np.float32),
        Xel_cal=Xel_c.astype(np.float32),
        Xel_test=Xel_t.astype(np.float32),
        Xbk_cal=Xbk_c.astype(np.float32),
        Xbk_test=Xbk_t.astype(np.float32),
        Xaa_cal=Xaa_c.astype(np.float32),
        Xaa_test=Xaa_t.astype(np.float32),
        Z_sp_cal_live=sp_surfpkt["Z_cal_live"].astype(np.float32),
        Z_sp_test_live=sp_surfpkt["Z_test_live"].astype(np.float32),
        Z_sp_cal_set=sp_surfpkt["Z_cal_settled"].astype(np.float32),
        Z_sp_test_set=sp_surfpkt["Z_test_settled"].astype(np.float32),
        Z_sp_cal_stat=sp_surfpkt["Z_cal_static"].astype(np.float32),
        Z_sp_test_stat=sp_surfpkt["Z_test_static"].astype(np.float32),
        Z_s121_cal_live=sp_surf121["Z_cal_live"].astype(np.float32),
        Z_s121_test_live=sp_surf121["Z_test_live"].astype(np.float32),
        Z_s121_cal_set=sp_surf121["Z_cal_settled"].astype(np.float32),
        Z_s121_test_set=sp_surf121["Z_test_settled"].astype(np.float32),
        Z_s121_cal_stat=sp_surf121["Z_cal_static"].astype(np.float32),
        Z_s121_test_stat=sp_surf121["Z_test_static"].astype(np.float32),
        Z_pk_cal_live=sp_pktnew["Z_cal_live"].astype(np.float32),
        Z_pk_test_live=sp_pktnew["Z_test_live"].astype(np.float32),
        Z_dual_cal_live=Z_dual_sp_bb_cal_live.astype(np.float32),
        Z_dual_test_live=Z_dual_sp_bb_test_live.astype(np.float32),
        Z_hyb_cal_live=sp_hybrid["Z_cal_live"].astype(np.float32),
        Z_hyb_test_live=sp_hybrid["Z_test_live"].astype(np.float32),
        Z_hyb_cal_set=sp_hybrid["Z_cal_settled"].astype(np.float32),
        Z_hyb_test_set=sp_hybrid["Z_test_settled"].astype(np.float32),
        Z_hyb_cal_stat=sp_hybrid["Z_cal_static"].astype(np.float32),
        Z_hyb_test_stat=sp_hybrid["Z_test_static"].astype(np.float32),
    )

    seal_audit.update({
        "pocket_field_dim": int(d_pkt),
        "surfpocket_dim": int(Xsp_c.shape[1]),
        "pocket_se3_max_abs_err": float(max_se3_err),
        "pocket_resname_erased_max_abs_err": float(max_resname_err),
        "pdb_sha256_verified": f"{n_sha_ok}/{len(all_recs)}",
        "hetatm_atoms_used": 0,
    })

    summary = {
        "experiment": "PROT-P08 Stage 1 — Pure Surface-Chemistry & Localized 3D Active-Pocket Living Sphere",
        "epistemic_tier": "PRELIMINARY / EXPLORATORY",
        "seed": SEED,
        "seal_audit": seal_audit,
        "cal_sf_cv5_grid": cv_grid,
        "locked_sphere_cfg": {"k_knn": k_sel, "dim": dim_sel},
        "sphere_stats": {
            "surfpocket": {k: sp_surfpkt[k] for k in ("capital_init", "capital_final", "capital_monotone", "I_phi_final", "pr_final", "settle_steps_run", "test_clr_rel_motion", "cal_clr_rel_motion", "dim_eff")},
            "surf121_only": {k: sp_surf121[k] for k in ("capital_init", "capital_final", "capital_monotone", "I_phi_final", "pr_final", "settle_steps_run", "test_clr_rel_motion", "cal_clr_rel_motion", "dim_eff")},
            "pocket_new": {k: sp_pktnew[k] for k in ("capital_init", "capital_final", "capital_monotone", "I_phi_final", "pr_final", "settle_steps_run", "test_clr_rel_motion", "cal_clr_rel_motion", "dim_eff")},
            "hybrid_dual": {k: sp_hybrid[k] for k in ("capital_init", "capital_final", "capital_monotone", "I_phi_final", "pr_final", "settle_steps_run", "test_clr_rel_motion", "cal_clr_rel_motion", "dim_eff")},
        },
        "arms": arms_eval,
        "shuffled_20perm_null": shuf_summary,
        "elapsed_sec": float(time.time() - t0),
    }
    (OUT_DIR / "stage1_surface_pocket_summary.json").write_text(json.dumps(summary, indent=2))
    print(f"\n[Done] PROT-P08 Stage 1 saved to {OUT_DIR} ({time.time()-t0:.1f}s)", flush=True)


if __name__ == "__main__":
    main()
