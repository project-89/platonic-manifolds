#!/usr/bin/env python3
"""PROT-P10 Stage 1: Multi-Shell Active-Pocket Multipole, Hol Helix-Dipole & Apolar/Polar Cavity
Physics + Native Ambient-Space Living Coherence-Capital Sphere (dK/dt != 0).

MOTIVATION (FROM CAL-ONLY ERROR ANALYSIS OF PROT-P09):
  Inspecting ONLY the 448 CAL proteins (0 TEST proteins touched!) under Superfamily-Grouped 5-fold CV
  showed two primary physical confusions remaining in our 213D SurfPocket manifold:
    1. Redox cradles (Globins, Cytochromes, DSBA, Rieske; 62.5% CAL SF-CV recall) confused with
       Proteases (20x) and DNA/RNA (15x) once HETATM heme/Fe-S ligands are stripped.
    2. Kinase/NTPase vs. Protease/DNA pockets: subtle phosphate-binding pockets vs. peptide grooves
       and exposed DNA-binding ridges.

PROT-P10 PURE-PHYSICS LAYER-2 UPGRADE (ZERO NEURAL NETS, ZERO SEQUENCE, ZERO RESNAMES, ZERO HETATMs):
  1. Pocket-Lining Electrostatic Multipole Tensor & Electric-Field Hessian (grad E) inside P1:
       - Monopole Q, dipole ||p||, traceless quadrupole eigenvalues & Frobenius norm ||Q||_F for
         BOTH side-chain charges and Pauling/Hol backbone dipoles inside the pocket wall!
       - Exact 3x3 electrostatic potential Hessian T_{ab} = d_a d_b Phi_bb & Phi_sc at P1 center
         (all-negative Hessian eigenvalues = 3D positive electrostatic trap / phosphate nest!).
       - Alignment of electrostatic & hydrophobic pocket dipoles with P1 principal shape axes.
  2. Concentric 3-Shell Radial Stratification Around P1 (0-4.5 A inner lining | 4.5-8.0 A wall |
     8.0-12.0 A outer rim) + Shell-1-to-Shell-3 Radial Gradients:
       - Separates hyper-hydrophobic/aromatic inner redox cradles (Delta_Hyd >> 0) from polar/charged
         protease/kinase inner walls and outward-peaking DNA ridges (Delta_Phi_sc < 0).
  3. Pure-Physics Backbone H-Bond Network, Hol Alpha-Helix Macrodipole Focusing & Free Unbonded
     Backbone N-H Donors Pointing Into the Pocket (0 residue names! 0 torsion sequences!):
       - Detects backbone H-bonds strictly from 3D N...O distance (2.4-3.5 A, |i-j| >= 3).
       - Computes Hol (1978) alpha-helix macrodipole focusing into P1, pocket-wall sheet vs. helix
         H-bond topology, and FREE UNBONDED backbone N-H donors facing P1 (the exact atomistic
         definition of P-loop phosphate nests & protease oxyanion holes!).
  4. Apolar vs. Polar vs. Bipolar vs. Free-NH Alpha-Sphere Cavity Volume Taxonomy:
       - Partitions empty Delaunay cavities by their 4 defining atoms -> immediately isolates empty
         apolar heme/flavin cradles from polar/bipolar ATP/peptide pockets AND measures the distance
         between deepest apolar and polar sub-cavities (fused adenine+triphosphate pockets!).
  5. Exact variational Native Ambient-Space Living Coherence-Capital Sphere (dK/dt != 0) directly
     on the full-resolution unit sphere (ZERO 64D spectral bottleneck!) with exact CAL-only
     Superfamily-Grouped 5-Fold CV hyperparameter locking.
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
from scipy.spatial.distance import cdist, pdist, squareform

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from experiments.protein_fold_manifold.build_ambient_clr_sphere import (
    build_sf_grouped_folds,
    eval_centered_ridge_sf_cv,
    eval_kreadout,
    settle_ambient_living_sphere,
)
from experiments.protein_fold_manifold.build_cohort_and_sphere import standardize_unit
from experiments.protein_fold_manifold.build_physfield_sphere import (
    DEBYE_LAMBDA,
    infer_physical_species_from_3d_geometry,
    parse_heavy_atoms_no_resname,
)
from experiments.protein_fold_manifold.build_scaled_physfield_pool import eval_probes_extended
from experiments.protein_fold_manifold.build_surface_pocket_sphere import (
    _build_backbone_dipoles_geometric,
    _discover_alpha_pockets,
    _eval_screened_phi_and_E,
    _parse_heavy_atoms_from_lines,
)

SEED = 20261231
P07_DIR = ROOT / "results" / "protein_catalytic_domain"
P08_DIR = ROOT / "results" / "protein_surface_pocket"
P09_DIR = ROOT / "results" / "protein_ambient_clr"
OUT_DIR = ROOT / "results" / "protein_pocketshell_ambient"
PDB_CACHE = ROOT / "results" / "protein_fold_manifold" / "pdb_cache"


def _eval_screened_hessian_eigs(
    pt: np.ndarray,
    src_xyz: np.ndarray,
    src_q: np.ndarray,
    lam: float,
    soft_r2: float,
) -> tuple[np.ndarray, float]:
    """Exact 3x3 Hessian T_{ab} = d_a d_b Phi(x) of smooth screened Debye-Huckel potential at point pt.

    Let r = sqrt(||x - x_a||^2 + soft_r2), f(r) = exp(-r/lam)/r.
      f'(r)/r  = -exp(-r/lam) * (1/r^3 + 1/(lam*r^2))
      (f'(r)/r)'/r = exp(-r/lam) * (3/r^5 + 3/(lam*r^4) + 1/(lam^2 * r^3))
      T = sum_a q_a * [ (f'(r)/r) I_3 + ((f'(r)/r)'/r) (dx dx^T) ]
    Strictly SE(3)-invariant eigenvalues (sorted descending) + Frobenius norm!
    """
    if len(src_xyz) == 0:
        return np.zeros(3, dtype=np.float64), 0.0
    dx = pt[None, :] - src_xyz  # (S, 3)
    r2 = np.sum(dx * dx, axis=1) + soft_r2
    r = np.sqrt(r2)
    inv_r = 1.0 / r
    inv_lam = 1.0 / lam
    exp_r = np.exp(-r * inv_lam)

    c1 = -src_q * exp_r * (inv_r ** 3 + inv_lam * (inv_r ** 2))
    c2 = src_q * exp_r * (3.0 * (inv_r ** 5) + 3.0 * inv_lam * (inv_r ** 4) + (inv_lam ** 2) * (inv_r ** 3))

    T = np.eye(3, dtype=np.float64) * float(np.sum(c1)) + (dx.T * c2[None, :]) @ dx
    T = 0.5 * (T + T.T)
    ev = np.sort(np.linalg.eigvalsh(T))[::-1]
    frob = float(np.sqrt(np.sum(ev * ev)))
    return ev, frob


def _multipole_invariants(
    pts: np.ndarray,
    weights: np.ndarray,
    origin: np.ndarray,
    axes: np.ndarray,
    scale: float,
) -> list[float]:
    """Strictly SE(3)-invariant monopole, dipole, traceless quadrupole & axis-alignment moments.

    axes: (3, 3) rows are unit principal eigenvectors e1, e2, e3 of the pocket shape (invariant up to sign!).
    All axis projections use |dot| so arbitrary eigenvector sign flips yield 0.00e+00 change!
    """
    if len(pts) == 0 or scale < 1e-6:
        return [0.0] * 9
    rel = (pts - origin[None, :]) / scale  # (K, 3)
    Q_mono = float(np.sum(weights))
    p_vec = (weights[:, None] * rel).sum(axis=0)
    p_norm = float(np.linalg.norm(p_vec))
    # Axis-projected dipole magnitudes (strictly sign-invariant!)
    p_e1 = abs(float(np.dot(p_vec, axes[0]))) / max(p_norm, 1e-8) if p_norm > 1e-8 else 0.0
    p_e3 = abs(float(np.dot(p_vec, axes[2]))) / max(p_norm, 1e-8) if p_norm > 1e-8 else 0.0
    # Traceless quadrupole tensor Q_{ab} = sum_k w_k (3 r_a r_b - ||r||^2 delta_{ab})
    r2 = np.sum(rel * rel, axis=1)
    Qt = 3.0 * ((rel.T * weights[None, :]) @ rel) - np.eye(3, dtype=np.float64) * float(np.sum(weights * r2))
    Qt = 0.5 * (Qt + Qt.T)
    qev = np.sort(np.linalg.eigvalsh(Qt))[::-1]
    q_frob = float(np.sqrt(np.sum(qev * qev)))
    # Alignment of quadrupole principal axis with pocket axis e1 (quadratic form e1^T Q e1 is sign-invariant!)
    q_e1 = float(axes[0] @ Qt @ axes[0]) / max(q_frob, 1e-8) if q_frob > 1e-8 else 0.0
    return [Q_mono, p_norm, p_e1, p_e3, float(qev[0]), float(qev[1]), float(qev[2]), q_frob, q_e1]


def featurize_pocketshell_3d(
    coords: np.ndarray,
    elems: np.ndarray,
    is_bb: np.ndarray,
    ca_coords: np.ndarray,
    res_idx: np.ndarray,
) -> np.ndarray:
    """Extract strictly SE(3)-invariant Layer-2 Multi-Shell Active-Pocket Multipole, Hol Helix-Dipole,
    Free Unbonded N-H Donor, and Apolar-vs-Polar Cavity Taxonomy features (ZERO resNames, ZERO HETATMs!).
    """
    L = len(ca_coords)
    M = len(coords)
    sc_mask = ~is_bb
    species, q_sc, hydro = infer_physical_species_from_3d_geometry(coords, elems, is_bb, ca_coords, res_idx)

    # Pure-3D geometric side-chain subtypes (ring, imidazole 2-N, hydroxyl O)
    is_ring_atom = np.zeros(M, dtype=bool)
    is_imid_n = np.zeros(M, dtype=bool)
    is_hydrox_o = np.zeros(M, dtype=bool)
    order_r = np.argsort(res_idx)
    res_sorted_r = res_idx[order_r]
    splits_r = np.searchsorted(res_sorted_r, np.arange(L + 1))

    # Extract backbone N, C, O positions per residue strictly by element + 3D C=O distance (0 resNames!)
    bb_N = np.full((L, 3), np.nan, dtype=np.float64)
    bb_C = np.full((L, 3), np.nan, dtype=np.float64)
    bb_O = np.full((L, 3), np.nan, dtype=np.float64)
    n_has_sc_bond = np.zeros(L, dtype=bool)

    for ri in range(L):
        idxs = order_r[splits_r[ri] : splits_r[ri + 1]]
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
        if len(o_idx) >= 1 and len(c_idx) >= 1:
            D_oc = cdist(coords[o_idx], coords[c_idx])
            oi, ci = np.unravel_index(int(np.argmin(D_oc)), D_oc.shape)
            if D_oc[oi, ci] <= 1.55:
                bb_O[ri] = coords[o_idx[oi]]
                bb_C[ri] = coords[c_idx[ci]]

        if len(sc_i) == 0:
            continue
        sc_xyz = coords[sc_i]
        sc_el = elems[sc_i]
        D_sc = squareform(pdist(sc_xyz)) if len(sc_i) > 1 else np.zeros((1, 1))
        np.fill_diagonal(D_sc, 99.0)
        if len(sc_i) >= 5:
            A_sc = (D_sc > 0.5) & (D_sc <= 1.62)
            alive = np.ones(len(sc_i), dtype=bool)
            for _ in range(len(sc_i)):
                deg_a = (A_sc & alive[None, :]).sum(axis=1)
                new_alive = alive & (deg_a >= 2)
                if np.array_equal(new_alive, alive):
                    break
                alive = new_alive
            if int(np.sum(alive)) >= 5:
                is_ring_atom[sc_i[alive]] = True

        n_O_255 = np.sum((D_sc <= 2.55) & (sc_el[None, :] == 2), axis=1)
        n_N_260 = np.sum((D_sc <= 2.60) & (sc_el[None, :] == 1), axis=1)
        cat_n_idxs = []
        for k, gi in enumerate(sc_i):
            if sc_el[k] == 2 and n_O_255[k] == 0 and n_N_260[k] == 0:
                is_hydrox_o[gi] = True
            elif sc_el[k] == 1 and n_O_255[k] == 0 and n_N_260[k] >= 1:
                cat_n_idxs.append(gi)
        if len(cat_n_idxs) == 2:
            for gi in cat_n_idxs:
                is_imid_n[gi] = True

    # Backbone dipoles + side-chain charges
    dip_xyz, dip_q, _ = _build_backbone_dipoles_geometric(coords, elems, is_bb, ca_coords, res_idx)
    q_idx = np.where(np.abs(q_sc) > 1e-6)[0]
    q_xyz, q_val = coords[q_idx], q_sc[q_idx]

    # Protein geometry & Delaunay alpha-sphere pockets
    centroid = ca_coords.mean(axis=0)
    rg = max(float(np.sqrt(np.mean(np.sum((ca_coords - centroid[None, :]) ** 2, axis=1)))), 1e-6)
    sph_xyz, sph_r, pockets = _discover_alpha_pockets(coords, res_idx, ca_coords)
    if len(pockets) == 0:
        sph_xyz = ca_coords[: max(5, L // 8)]
        sph_r = np.full(len(sph_xyz), 3.8, dtype=np.float64)
        pockets = [np.arange(len(sph_xyz), dtype=np.int32)]

    p1 = pockets[0]
    p1_pts = sph_xyz[p1]
    p1_w = sph_r[p1] ** 3
    p1_w /= max(float(p1_w.sum()), 1e-12)
    p1_cent = (p1_w[:, None] * p1_pts).sum(axis=0)

    # Principal shape frame of P1 (rows = e1, e2, e3; all consumers strictly sign-invariant!)
    if len(p1) >= 3:
        rel_p1 = p1_pts - p1_cent[None, :]
        cov_p1 = (rel_p1.T * p1_w[None, :]) @ rel_p1
        cov_p1 = 0.5 * (cov_p1 + cov_p1.T)
        ev_p1, V_p1 = np.linalg.eigh(cov_p1)
        ord_p = np.argsort(ev_p1)[::-1]
        axes_p1 = V_p1[:, ord_p].T  # (3, 3)
        p1_scale = max(math.sqrt(max(float(ev_p1[ord_p[0]]), 0.0)) + 2.5, 4.0)
    else:
        axes_p1 = np.eye(3, dtype=np.float64)
        p1_scale = 5.0

    # Distances from every alpha-sphere to every heavy atom
    D_s_heavy = cdist(sph_xyz, coords)
    d_atom_to_p1 = np.min(D_s_heavy[p1], axis=0)  # (M,)

    feats: list[float] = []

    # =========================================================================
    # LAYER 1: POCKET-LINING ELECTROSTATIC & HYDROPHOBIC MULTIPOLES + HESSIAN (34D)
    # =========================================================================
    # 1a. Side-chain charge multipoles around P1 (within 8.0 A of P1 spheres) -> 9D
    sc_q_wall = (np.abs(q_sc) > 1e-6) & (d_atom_to_p1 <= 8.0)
    mp_sc = _multipole_invariants(coords[sc_q_wall], q_sc[sc_q_wall], p1_cent, axes_p1, p1_scale)
    feats.extend(mp_sc)

    # 1b. Backbone peptide-dipole multipoles around P1 (within 7.0 A of P1 spheres) -> 9D
    if len(dip_xyz) > 0:
        d_dip_p1 = np.min(cdist(p1_pts, dip_xyz), axis=0)
        dip_wall = d_dip_p1 <= 7.0
        mp_bb = _multipole_invariants(dip_xyz[dip_wall], dip_q[dip_wall], p1_cent, axes_p1, p1_scale)
    else:
        mp_bb = [0.0] * 9
    feats.extend(mp_bb)

    # 1c. Hydrophobic + aromatic-ring wall quadrupole around P1 (captures planar heme/flavin cradles!) -> 6D
    sc_wall_8 = sc_mask & (d_atom_to_p1 <= 8.0)
    hyd_w_vals = np.maximum(hydro[sc_wall_8], 0.0)
    mp_hyd = _multipole_invariants(coords[sc_wall_8], hyd_w_vals, p1_cent, axes_p1, p1_scale)
    # Keep norm, e1-align, quadrupole eigs & frob, e1-quad (6D)
    feats.extend([mp_hyd[1] / max(float(np.sum(sc_wall_8)), 1.0), mp_hyd[2], mp_hyd[4] / max(float(np.sum(sc_wall_8)), 1.0), mp_hyd[6] / max(float(np.sum(sc_wall_8)), 1.0), mp_hyd[7] / max(float(np.sum(sc_wall_8)), 1.0), mp_hyd[8]])

    # 1d. Dipole-dipole alignment inside P1 (electrostatic vs hydrophobic dipole -> bipartite ATP pocket!) -> 2D
    p_sc_vec = (q_sc[sc_q_wall, None] * (coords[sc_q_wall] - p1_cent[None, :])).sum(axis=0) if np.any(sc_q_wall) else np.zeros(3)
    p_hyd_vec = (hyd_w_vals[:, None] * (coords[sc_wall_8] - p1_cent[None, :])).sum(axis=0) if np.any(sc_wall_8) else np.zeros(3)
    p_bb_vec = (dip_q[dip_wall, None] * (dip_xyz[dip_wall] - p1_cent[None, :])).sum(axis=0) if (len(dip_xyz) > 0 and np.any(dip_wall)) else np.zeros(3)
    cos_sc_hyd = float(np.dot(p_sc_vec, p_hyd_vec) / max(float(np.linalg.norm(p_sc_vec) * np.linalg.norm(p_hyd_vec)), 1e-8))
    cos_bb_hyd = float(np.dot(p_bb_vec, p_hyd_vec) / max(float(np.linalg.norm(p_bb_vec) * np.linalg.norm(p_hyd_vec)), 1e-8))
    feats.extend([cos_sc_hyd, cos_bb_hyd])

    # 1e. Exact 3x3 Electrostatic Potential Hessian at P1 centroid (for BOTH Phi_bb and Phi_sc) -> 8D
    # Negative trace / negative eigenvalues of Hessian(Phi_bb) = exact 3D positive electrostatic trap (P-loop / oxyanion nest)!
    hev_bb, hfrob_bb = _eval_screened_hessian_eigs(p1_cent, dip_xyz, dip_q, lam=6.0, soft_r2=1.50)
    hev_sc, hfrob_sc = _eval_screened_hessian_eigs(p1_cent, q_xyz, q_val, lam=DEBYE_LAMBDA, soft_r2=2.25)
    feats.extend([
        float(hev_bb[0]), float(hev_bb[2]), float(np.sum(hev_bb)), hfrob_bb,
        float(hev_sc[0]), float(hev_sc[2]), float(np.sum(hev_sc)), hfrob_sc,
    ])

    # =========================================================================
    # LAYER 2: CONCENTRIC 3-SHELL RADIAL STRATIFICATION AROUND P1 (36D)
    # Shell 1: 0 - 4.5 A (direct ligand/active-site contact lining)
    # Shell 2: 4.5 - 8.0 A (second-shell wall / triad / Mg2+ coordination)
    # Shell 3: 8.0 - 12.0 A (outer rim & surrounding scaffold)
    # =========================================================================
    # Evaluate fields on heavy atoms once for fast shell aggregation
    phi_sc_at, E_sc_at = _eval_screened_phi_and_E(coords, q_xyz, q_val, lam=DEBYE_LAMBDA, soft_r2=2.25)
    phi_bb_at, E_bb_at = _eval_screened_phi_and_E(coords, dip_xyz, dip_q, lam=6.0, soft_r2=1.50)
    Emag_tot_at = np.linalg.norm(E_sc_at + E_bb_at, axis=1)

    shell_stats = []
    for lo, hi in [(0.0, 4.5), (4.5, 8.0), (8.0, 12.0)]:
        m_all = (d_atom_to_p1 > lo) & (d_atom_to_p1 <= hi)
        m_sc = m_all & sc_mask
        na = max(int(np.sum(m_all)), 1)
        nsc = max(int(np.sum(m_sc)), 1)
        s_hyd = float(np.sum(m_sc & (species == 0))) / float(nsc)
        s_pol = float(np.sum(m_sc & (species == 1))) / float(nsc)
        s_cat = float(np.sum(m_sc & (species == 2))) / float(nsc)
        s_ani = float(np.sum(m_sc & (species == 3))) / float(nsc)
        s_sul = float(np.sum(m_sc & (species == 4))) / float(nsc)
        s_rng = float(np.sum(m_sc & is_ring_atom)) / float(nsc)
        s_oh = float(np.sum(m_sc & is_hydrox_o)) / float(nsc)
        s_im = float(np.sum(m_sc & is_imid_n)) / float(nsc)
        s_phisc = float(np.mean(phi_sc_at[m_all])) if np.any(m_all) else 0.0
        s_phibb = float(np.mean(phi_bb_at[m_all])) if np.any(m_all) else 0.0
        s_emag = float(np.mean(Emag_tot_at[m_all])) if np.any(m_all) else 0.0
        s_dens = float(np.sum(m_all)) / max(float(len(p1)), 1.0)
        row = [s_hyd, s_pol, s_cat, s_ani, s_sul, s_rng, s_oh, s_im, s_phisc, s_phibb, s_emag, s_dens]
        shell_stats.append(row)
        # Emit compact 10D per shell (skip redundant polar=1-rest? No, keep key 9D per shell = 27D + 9D radial gradients = 36D!)
        feats.extend([s_hyd, s_cat, s_ani, s_sul, s_rng, s_oh, s_im, s_phisc, s_phibb])

    # Exact Shell-1 minus Shell-3 radial chemistry & field gradients (9D!)
    s1, s2, s3 = shell_stats[0], shell_stats[1], shell_stats[2]
    feats.extend([
        s1[0] - s3[0],   # Radial hydrophobic core-lining gradient (HUGE positive for heme/flavin redox cradles!)
        s1[2] - s3[2],   # Cationic lining vs rim
        s1[3] - s3[3],   # Anionic lining vs rim
        s1[4] - s3[4],   # Sulfur lining vs rim
        s1[5] - s3[5],   # Aromatic-ring lining vs rim
        s1[8] - s3[8],   # Side-chain Phi gradient (negative = DNA outer ridge; positive = charged enzyme pocket!)
        s1[9] - s3[9],   # Backbone dipole Phi gradient (positive = P-loop / oxyanion inner nest!)
        s1[10] - s3[10], # Electric field focusing gradient |E|_inner - |E|_outer!
        s1[11] / max(s3[11], 1e-4),  # Wall compactness ratio
    ])

    # =========================================================================
    # LAYER 3: BACKBONE H-BOND NETWORK, HOL HELIX-DIPOLE FOCUSING & FREE UNBONDED N-H DONORS (18D)
    # Strictly from 3D backbone N...O geometry — ZERO amino-acid names, ZERO torsion strings!
    # =========================================================================
    valid_N = np.all(np.isfinite(bb_N), axis=1) & (~n_has_sc_bond)
    valid_O = np.all(np.isfinite(bb_O), axis=1)
    # Reconstruct virtual amide-H coordinates for every valid donor residue
    nh_pos = np.full((L, 3), np.nan, dtype=np.float64)
    nh_dir = np.zeros((L, 3), dtype=np.float64)
    for ri in range(1, L):
        if not (valid_N[ri] and np.all(np.isfinite(bb_C[ri - 1]))):
            continue
        if not (1.0 <= float(np.linalg.norm(bb_N[ri] - bb_C[ri - 1])) <= 1.85):
            continue
        v1 = bb_N[ri] - ca_coords[ri]
        v2 = bb_N[ri] - bb_C[ri - 1]
        n1, n2 = float(np.linalg.norm(v1)), float(np.linalg.norm(v2))
        if n1 >= 0.8 and n2 >= 0.8:
            bis = v1 / n1 + v2 / n2
            bn = float(np.linalg.norm(bis))
            if bn > 1e-6:
                u_bis = bis / bn
                nh_dir[ri] = u_bis
                nh_pos[ri] = bb_N[ri] + 1.01 * u_bis

    # Detect backbone N_i ... O_j H-bonds (2.4 <= d <= 3.5 A, |i-j| >= 3, N-H...O angle >= 110 deg)
    n_is_hb_helix = np.zeros(L, dtype=bool)
    n_is_hb_sheet = np.zeros(L, dtype=bool)
    n_is_hb_any = np.zeros(L, dtype=bool)
    o_is_hb_any = np.zeros(L, dtype=bool)

    idx_N = np.where(np.all(np.isfinite(nh_pos), axis=1))[0]
    idx_O = np.where(valid_O)[0]
    helix_dip_centers = []
    helix_dip_vecs = []

    if len(idx_N) > 0 and len(idx_O) > 0:
        D_no = cdist(bb_N[idx_N], bb_O[idx_O])
        for ai, ri in enumerate(idx_N):
            cand = np.where((D_no[ai] >= 2.4) & (D_no[ai] <= 3.5))[0]
            for bi in cand:
                rj = int(idx_O[bi])
                seq_sep = abs(int(ri) - rj)
                if seq_sep < 3:
                    continue
                # Check physical H-bond directionality: cos(N->H, H->O) > 0.34 (~70 deg deviation max)
                ho = bb_O[rj] - nh_pos[ri]
                hon = float(np.linalg.norm(ho))
                if hon < 1.3 or hon > 2.9:
                    continue
                if float(np.dot(nh_dir[ri], ho / hon)) < 0.30:
                    continue
                n_is_hb_any[ri] = True
                o_is_hb_any[rj] = True
                if int(ri) - rj in (3, 4):
                    n_is_hb_helix[ri] = True
                    # Hol helix dipole points from C-term O_{rj} toward N-term N_{ri} -> wait: N-H is positive, C=O is negative,
                    # so positive pole is at N-terminus (rj -> ri-direction is negative! Vector from ri -> rj points from C-term toward N-term!)
                    hvec = bb_O[rj] - bb_N[ri]  # points toward N-terminus (positive macrodipole end!)
                    hn = float(np.linalg.norm(hvec))
                    if hn > 1e-6:
                        helix_dip_centers.append(0.5 * (bb_N[ri] + bb_O[rj]))
                        helix_dip_vecs.append(hvec / hn)
                elif seq_sep >= 5:
                    n_is_hb_sheet[ri] = True

    # Pocket-lining residues (CA within 8.5 A of any P1 sphere)
    d_ca_p1 = np.min(cdist(p1_pts, ca_coords), axis=0)
    pkt_res = d_ca_p1 <= 8.5
    n_pr = max(int(np.sum(pkt_res)), 1)

    # Free UNBONDED backbone N-H donors pointing INTO P1! (Exact atomistic P-loop & oxyanion hole signature!)
    free_nh_mask = np.all(np.isfinite(nh_pos), axis=1) & (~n_is_hb_any)
    free_nh_idx = np.where(free_nh_mask)[0]
    n_free_nh_in_p1 = 0.0
    free_nh_inward_score = 0.0
    max_free_nh_cluster = 0.0
    if len(free_nh_idx) > 0:
        f_pts = nh_pos[free_nh_idx]
        f_dirs = nh_dir[free_nh_idx]
        D_s_fnh = cdist(sph_xyz, f_pts)  # (Ns, Nf)
        # Count free unbonded N-H donors within 4.5 A of any P1 sphere AND pointing toward that sphere!
        D_p1_fnh = D_s_fnh[p1]
        min_d_fnh = np.min(D_p1_fnh, axis=0)
        nearest_sp = np.argmin(D_p1_fnh, axis=0)
        for fi_loc in range(len(free_nh_idx)):
            if min_d_fnh[fi_loc] <= 4.5:
                to_sph = p1_pts[nearest_sp[fi_loc]] - f_pts[fi_loc]
                tsn = float(np.linalg.norm(to_sph))
                align = float(np.dot(f_dirs[fi_loc], to_sph / max(tsn, 1e-6)))
                if align > 0.2:
                    n_free_nh_in_p1 += 1.0
                    free_nh_inward_score += align / max(min_d_fnh[fi_loc], 1.5)
        # Max number of free unbonded N-H donors converging within 4.2 A of ANY single pocket sphere!
        max_free_nh_cluster = float(np.max(np.sum(D_s_fnh <= 4.2, axis=1)))

    # Hol (1978) Alpha-Helix Macrodipole Focusing into P1 (AND max across all significant pockets!)
    # Positive value = helix N-termini (+0.5 e poles!) pointing STRAIGHT into the pocket!
    sig_pockets = [p for p in pockets if len(p) >= 4] or [p1]
    if len(helix_dip_centers) > 0:
        hdc = np.array(helix_dip_centers, dtype=np.float64)
        hdv = np.array(helix_dip_vecs, dtype=np.float64)

        def _helix_focus(pt: np.ndarray) -> tuple[float, float]:
            vec = pt[None, :] - hdc  # vector from helix H-bond to pocket
            dist = np.linalg.norm(vec, axis=1)
            mask = (dist >= 2.5) & (dist <= 16.0)
            if not np.any(mask):
                return 0.0, 0.0
            u_to_p = vec[mask] / dist[mask, None]
            # Alignment: +1 when helix dipole (+ pole at N-term) points straight AT the pocket!
            dots = np.sum(hdv[mask] * u_to_p, axis=1)
            w_d = 1.0 / (dist[mask] ** 2)
            signed_focus = float(np.sum(dots * w_d))
            pos_focus = float(np.sum(np.maximum(dots, 0.0) * w_d))
            return signed_focus, pos_focus

        p1_hf_signed, p1_hf_pos = _helix_focus(p1_cent)
        max_hf_signed = max(_helix_focus(sph_xyz[p].mean(axis=0))[0] for p in sig_pockets[:6])
        max_hf_pos = max(_helix_focus(sph_xyz[p].mean(axis=0))[1] for p in sig_pockets[:6])
    else:
        p1_hf_signed, p1_hf_pos, max_hf_signed, max_hf_pos = 0.0, 0.0, 0.0, 0.0

    # Global vs Pocket-wall H-bond topology (sheet-edge pockets = classic kinase/Rossmann/protease!)
    g_hel = float(np.mean(n_is_hb_helix))
    g_sht = float(np.mean(n_is_hb_sheet))
    g_free = float(np.mean(free_nh_mask))
    p_hel = float(np.sum(pkt_res & n_is_hb_helix)) / float(n_pr)
    p_sht = float(np.sum(pkt_res & n_is_hb_sheet)) / float(n_pr)
    p_free = float(np.sum(pkt_res & free_nh_mask)) / float(n_pr)
    p_free_o = float(np.sum(pkt_res & valid_O & (~o_is_hb_any))) / float(n_pr)

    feats.extend([
        g_hel, g_sht, g_free,
        p_hel, p_sht, p_free, p_free_o,
        p_sht - g_sht,          # Sheet enrichment at pocket wall (Rossmann/P-loop/barrel active site!)
        p_hel - g_hel,          # Helix enrichment at pocket wall (globin/cytochrome!)
        p_free - g_free,        # Free unbonded N-H enrichment at pocket!
        math.log1p(n_free_nh_in_p1) / 3.0,
        free_nh_inward_score,
        max_free_nh_cluster / 5.0,
        p1_hf_signed,
        p1_hf_pos,
        max_hf_signed,
        max_hf_pos,
        p1_hf_pos * p_sht,      # Classic Rossmann/P-loop: helix N-cap focusing + beta-sheet edge!
    ])

    # =========================================================================
    # LAYER 4: APOLAR vs POLAR vs BIPOLAR vs FREE-NH CAVITY TAXONOMY (16D)
    # Separates empty apolar heme/flavin cradles from polar/bipolar ATP & protease grooves!
    # =========================================================================
    # Classify EVERY alpha-sphere by its nearby side-chain chemical lining (within R_s + 1.8 A)
    ns = len(sph_xyz)
    sph_vols = sph_r ** 3
    tot_v = max(float(np.sum(sph_vols)), 1e-6)
    is_apolar_s = np.zeros(ns, dtype=bool)
    is_polar_s = np.zeros(ns, dtype=bool)
    is_bipolar_s = np.zeros(ns, dtype=bool)
    is_sulfur_ring_s = np.zeros(ns, dtype=bool)

    for si in range(ns):
        cut = sph_r[si] + 2.2
        near = (D_s_heavy[si] <= cut) & sc_mask
        if not np.any(near):
            continue
        nn = float(np.sum(near))
        f_hyd_s = float(np.sum(near & ((species == 0) | is_ring_atom))) / nn
        n_pos_s = int(np.sum(near & (species == 2)))
        n_neg_s = int(np.sum(near & (species == 3)))
        n_sul_s = int(np.sum(near & ((species == 4) | is_imid_n)))
        if f_hyd_s >= 0.65 and (n_pos_s + n_neg_s) == 0:
            is_apolar_s[si] = True
        if (n_pos_s + n_neg_s) >= 1 or f_hyd_s <= 0.45:
            is_polar_s[si] = True
        if n_pos_s >= 1 and n_neg_s >= 1:
            is_bipolar_s[si] = True
        if n_sul_s >= 1 and f_hyd_s >= 0.50:
            is_sulfur_ring_s[si] = True

    v_apolar = float(np.sum(sph_vols[is_apolar_s]))
    v_polar = float(np.sum(sph_vols[is_polar_s]))
    v_bipolar = float(np.sum(sph_vols[is_bipolar_s]))
    v_sr = float(np.sum(sph_vols[is_sulfur_ring_s]))

    # Per-pocket apolar & polar volume maxima
    p_apolar_vols = [float(np.sum(sph_vols[p][is_apolar_s[p]])) for p in sig_pockets]
    p_polar_vols = [float(np.sum(sph_vols[p][is_polar_s[p]])) for p in sig_pockets]
    p_apolar_fracs = [float(np.sum(sph_vols[p][is_apolar_s[p]])) / max(float(np.sum(sph_vols[p])), 1e-6) for p in sig_pockets]
    p_bipolar_fracs = [float(np.sum(sph_vols[p][is_bipolar_s[p]])) / max(float(np.sum(sph_vols[p])), 1e-6) for p in sig_pockets]

    # Spatial fusion distance between apolar sub-cavity and polar sub-cavity INSIDE P1!
    # (Nucleotide pockets have an apolar base sub-pocket fused right next to a polar phosphate sub-pocket!)
    p1_ap = p1[is_apolar_s[p1]]
    p1_po = p1[is_polar_s[p1]]
    if len(p1_ap) >= 1 and len(p1_po) >= 1:
        p1_ap_po_dist = float(np.linalg.norm(sph_xyz[p1_ap].mean(axis=0) - sph_xyz[p1_po].mean(axis=0))) / rg
        p1_bipartite_bal = 2.0 * min(len(p1_ap), len(p1_po)) / float(len(p1_ap) + len(p1_po))
    else:
        p1_ap_po_dist = 0.0
        p1_bipartite_bal = 0.0

    # Global distance between largest apolar sphere cluster and largest polar sphere cluster
    if np.any(is_apolar_s) and np.any(is_polar_s):
        d_ap_po_min = float(np.min(cdist(sph_xyz[is_apolar_s], sph_xyz[is_polar_s]))) / rg
    else:
        d_ap_po_min = 1.0

    feats.extend([
        v_apolar / tot_v,
        v_polar / tot_v,
        v_bipolar / tot_v,
        v_sr / tot_v,
        v_apolar / (float(L) * 100.0),
        v_polar / (float(L) * 100.0),
        v_bipolar / (float(L) * 100.0),
        max(p_apolar_vols) / (float(L) * 100.0),
        max(p_polar_vols) / (float(L) * 100.0),
        p_apolar_fracs[0],
        max(p_apolar_fracs),
        p_bipolar_fracs[0],
        max(p_bipolar_fracs),
        p1_ap_po_dist,
        p1_bipartite_bal,
        d_ap_po_min,
    ])

    out = np.array(feats, dtype=np.float64)
    assert np.all(np.isfinite(out)), "Non-finite value in featurize_pocketshell_3d!"
    return out


def _extract_worker(task: tuple[int, str, str, str]) -> tuple[int, np.ndarray, bool]:
    idx, pdb_id, auth_chain, expected_sha = task
    gz_path = PDB_CACHE / f"{pdb_id.lower()}.pdb.gz"
    sha_ok = sha256(gz_path.read_bytes()).hexdigest() == expected_sha
    coords, elems, is_bb, ca_coords, res_idx = parse_heavy_atoms_no_resname(pdb_id, auth_chain)
    fs = featurize_pocketshell_3d(coords, elems, is_bb, ca_coords, res_idx)
    return idx, fs, sha_ok


def main() -> None:
    t0 = time.time()
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    meta = json.loads((P07_DIR / "catalytic_cohort_metadata.json").read_text())
    s1_p09 = json.loads((P09_DIR / "stage1_ambient_clr_summary.json").read_text())
    cal_recs = meta["cal_records"]
    test_recs = meta["test_records"]
    cal_sfs = [r["superfamily_id"] for r in cal_recs]
    test_regimes = [r["test_regime"] for r in test_recs]
    cal_folds = build_sf_grouped_folds(cal_sfs, n_folds=5)

    b8 = dict(np.load(P08_DIR / "surface_pocket_bundle.npz"))
    b9 = dict(np.load(P09_DIR / "ambient_clr_bundle.npz"))
    y_cal = b8["y_cal"].astype(int)
    y_test = b8["y_test"].astype(int)
    all_recs = cal_recs + test_recs
    n_cal, n_test = len(cal_recs), len(test_recs)

    print(
        f"[PROT-P10 Stage 1] Extracting Layer-2 Multi-Shell Active-Pocket Multipole, Hol Helix-Dipole & "
        f"Apolar/Polar Cavity physics for {len(all_recs)} sealed catalytic domains...",
        flush=True,
    )

    # 1. Parallel extraction + bit-exact PDB SHA-256 verification
    tasks = [(i, r["pdb_id"], r["auth_chain"], r["pdb_gz_sha256"]) for i, r in enumerate(all_recs)]
    X_sh_all = [None] * len(all_recs)
    n_sha_ok = 0
    with concurrent.futures.ProcessPoolExecutor(max_workers=8) as ex:
        for idx, fs, sha_ok in ex.map(_extract_worker, tasks):
            X_sh_all[idx] = fs
            if sha_ok:
                n_sha_ok += 1
    assert n_sha_ok == len(all_recs), f"PDB SHA mismatch: {n_sha_ok}/{len(all_recs)}"
    X_sh_mat = np.stack(X_sh_all, axis=0)
    X_sh_cal_raw, X_sh_test_raw = X_sh_mat[:n_cal], X_sh_mat[n_cal:]
    d_sh = X_sh_mat.shape[1]
    print(f"  Extracted PocketShell3D: {d_sh}D | PDB SHA-256 verified: {n_sha_ok}/{len(all_recs)} (100%)", flush=True)

    # 2. Strict SE(3) invariance & EXACT residue-name erasure audit on 10 real proteins!
    rng = np.random.default_rng(SEED)
    max_se3_err = 0.0
    max_resname_err = 0.0
    for r in cal_recs[:10]:
        gz_path = PDB_CACHE / f"{r['pdb_id'].lower()}.pdb.gz"
        with gzip.open(gz_path, "rt", encoding="utf-8", errors="ignore") as f:
            orig_lines = f.readlines()
        erased_lines = [
            (ln[:17] + "UNK" + ln[20:]) if ln.startswith("ATOM  ") else ln
            for ln in orig_lines
            if not ln.startswith("HETATM")
        ]
        c0, e0, b0, ca0, ri0 = parse_heavy_atoms_no_resname(r["pdb_id"], r["auth_chain"])
        c1, e1, b1, ca1, ri1 = _parse_heavy_atoms_from_lines(erased_lines, r["auth_chain"])
        f0 = featurize_pocketshell_3d(c0, e0, b0, ca0, ri0)
        f_er = featurize_pocketshell_3d(c1, e1, b1, ca1, ri1)
        max_resname_err = max(max_resname_err, float(np.max(np.abs(f0 - f_er))))

        Q, _ = np.linalg.qr(rng.standard_normal((3, 3)))
        if np.linalg.det(Q) < 0:
            Q[:, 0] *= -1.0
        t = rng.uniform(-75.0, 75.0, size=(1, 3))
        f_rot = featurize_pocketshell_3d(c0 @ Q.T + t, e0, b0, ca0 @ Q.T + t, ri0)
        max_se3_err = max(max_se3_err, float(np.max(np.abs(f0 - f_rot))))

    assert max_resname_err == 0.0, f"Residue-name leakage: {max_resname_err}"
    assert max_se3_err < 1e-10, f"SE(3) invariance violated: {max_se3_err}"
    print(
        f"[Verify] PocketShell3D ({d_sh}D): SE(3) max_abs_err = {max_se3_err:.2e} | "
        f"resName-erased max_abs_err = {max_resname_err:.2e} | HETATM = 0",
        flush=True,
    )

    # 3. Standardize strictly on CAL (zero test leakage!)
    Xsh_c, Xsh_t = standardize_unit(X_sh_cal_raw, X_sh_test_raw)
    Xph_c, Xph_t = b8["Xph_cal"].astype(np.float64), b8["Xph_test"].astype(np.float64)
    Xpk_c, Xpk_t = b8["Xpk_cal"].astype(np.float64), b8["Xpk_test"].astype(np.float64)
    Xsp_c, Xsp_t = b8["Xsp_cal"].astype(np.float64), b8["Xsp_test"].astype(np.float64)
    Xbb_c, Xbb_t = b8["Xbb_cal"].astype(np.float64), b8["Xbb_test"].astype(np.float64)
    Xaa_c, Xaa_t = b8["Xaa_cal"].astype(np.float64), b8["Xaa_test"].astype(np.float64)
    Xel_c, Xel_t = b8["Xel_cal"].astype(np.float64), b8["Xel_test"].astype(np.float64)
    Xbk_c, Xbk_t = b8["Xbk_cal"].astype(np.float64), b8["Xbk_test"].astype(np.float64)

    # Compare 3 principled unit-norm pure-surface+pocket fusions STRICTLY on CAL SF-Grouped 5-Fold CV!
    def _fuse(blocks_c: list[np.ndarray], blocks_t: list[np.ndarray], weights: list[float]):
        Fc = np.concatenate([math.sqrt(w) * blk for w, blk in zip(weights, blocks_c)], axis=1)
        Ft = np.concatenate([math.sqrt(w) * blk for w, blk in zip(weights, blocks_t)], axis=1)
        Fc /= np.maximum(np.linalg.norm(Fc, axis=1, keepdims=True), 1e-12)
        Ft /= np.maximum(np.linalg.norm(Ft, axis=1, keepdims=True), 1e-12)
        return Fc, Ft

    # Candidate fusions (all 100% pure Surface+Pocket, ZERO backbone torsion!)
    fusions = {
        "equal_3block": _fuse([Xph_c, Xpk_c, Xsh_c], [Xph_t, Xpk_t, Xsh_t], [1.0, 1.0, 1.0]),
        "surf_plus_pocket12": _fuse([Xph_c, Xpk_c, Xsh_c], [Xph_t, Xpk_t, Xsh_t], [1.0, 0.5, 0.5]),
        "p09_plus_shell": _fuse([Xsp_c, Xsh_c], [Xsp_t, Xsh_t], [1.0, 0.6]),
    }

    def _cal_nw15_cv(X: np.ndarray) -> tuple[float, list[float]]:
        preds = np.zeros(len(y_cal), dtype=int)
        for va in cal_folds:
            tr = np.setdiff1d(np.arange(len(y_cal)), va)
            S = X[va] @ X[tr].T
            tk = np.argsort(-S, axis=1)[:, :15]
            for i in range(len(va)):
                sims = S[i, tk[i]]
                w = np.exp((sims - sims.max()) / 0.08)
                preds[va[i]] = int(np.argmax([float(w[y_cal[tr[tk[i]]] == c].sum()) for c in range(4)]))
        pc = [float(np.mean(preds[y_cal == c] == c)) for c in range(4)]
        return float(np.mean(preds == y_cal)), pc

    print("\n[CAL-Only SF-Grouped 5-Fold CV] Checking new Layer-2 PocketShell3D & selecting fusion (0 TEST touched):", flush=True)
    cv_p09, pc_p09 = _cal_nw15_cv(Xsp_c)
    cv_sh_only, pc_sh_only = _cal_nw15_cv(Xsh_c)
    print(f"  P09 SurfPocket (213D)   | CAL SF-CV NW15 = {100*cv_p09:5.1f}% [{'/'.join(f'{100*x:.0f}' for x in pc_p09)}]", flush=True)
    print(f"  PocketShell3D ONLY ({d_sh:2d}D)| CAL SF-CV NW15 = {100*cv_sh_only:5.1f}% [{'/'.join(f'{100*x:.0f}' for x in pc_sh_only)}]", flush=True)
    fusion_cv_log = {}
    for fname, (Fc, _) in fusions.items():
        acc_f, pc_f = _cal_nw15_cv(Fc)
        fusion_cv_log[fname] = {"cal_sf_cv5_nw15": acc_f, "per_class": pc_f}
        print(f"  Fusion {fname:18s}| CAL SF-CV NW15 = {100*acc_f:5.1f}% [{'/'.join(f'{100*x:.0f}' for x in pc_f)}] (delta={100*(acc_f-cv_p09):+.1f}pp)", flush=True)

    best_fname = max(fusion_cv_log, key=lambda k: fusion_cv_log[k]["cal_sf_cv5_nw15"])
    Xfull_c, Xfull_t = fusions[best_fname]
    print(f"  -> LOCKED FUSION STRICTLY ON CAL: {best_fname} (dim={Xfull_c.shape[1]}D, CAL SF-CV={100*fusion_cv_log[best_fname]['cal_sf_cv5_nw15']:.1f}%)\n", flush=True)

    # 4. Lock Native Ambient Living Sphere (k_knn, r0, gamma) strictly via CAL SF-Grouped 5-Fold CV!
    print("[CAL-Only SF-Grouped 5-Fold CV] Locking Native Ambient Living Sphere (k_knn, r0, gamma) on S^{D-1}...", flush=True)
    cv_rows = []
    for k_cand in (15, 25, 35):
        for r0_cand in (4.15, 4.40, 4.80):
            for gam_cand in (8.0, 16.0):
                cor_k, cor_nw = 0, 0
                eff_ks = []
                for va in cal_folds:
                    tr = np.setdiff1d(np.arange(len(y_cal)), va)
                    rf = settle_ambient_living_sphere(
                        Xfull_c[tr], Xfull_c[va],
                        k_knn=k_cand, r0=r0_cand, gamma=gam_cand,
                        live_clr=True, settle_steps=60, query_steps=60,
                    )
                    nb_f, W_f = rf["nb_q"], rf["W_q_eff"]
                    y_tr = y_cal[tr]
                    for i in range(len(va)):
                        sc = [float(W_f[i][y_tr[nb_f[i]] == c].sum()) for c in range(4)]
                        if int(np.argmax(sc)) == int(y_cal[va[i]]):
                            cor_k += 1
                    S_f = rf["U_query"] @ rf["U_cal"].T
                    tk = np.argsort(-S_f, axis=1)[:, :15]
                    for i in range(len(va)):
                        sims = S_f[i, tk[i]]
                        w = np.exp((sims - sims.max()) / 0.08)
                        sc = [float(w[y_tr[tk[i]] == c].sum()) for c in range(4)]
                        if int(np.argmax(sc)) == int(y_cal[va[i]]):
                            cor_nw += 1
                    eff_ks.append(rf["stats"]["query_eff_neighbors"])
                cv_rows.append({
                    "k_knn": k_cand, "r0": r0_cand, "gamma": gam_cand,
                    "cal_sf_cv5_kreadout": float(cor_k) / float(len(y_cal)),
                    "cal_sf_cv5_nw15": float(cor_nw) / float(len(y_cal)),
                    "mean_eff_k": float(np.mean(eff_ks)),
                })
    cv_rows.sort(key=lambda r: (-r["cal_sf_cv5_nw15"], -r["cal_sf_cv5_kreadout"]))
    for row in cv_rows[:5]:
        print(
            f"    k={row['k_knn']:2d} r0={row['r0']:.2f} gam={row['gamma']:4.1f} | "
            f"CAL_SF_CV NW15={100*row['cal_sf_cv5_nw15']:5.1f}% | Kread={100*row['cal_sf_cv5_kreadout']:5.1f}% | eff_k={row['mean_eff_k']:.1f}",
            flush=True,
        )
    best_amb = cv_rows[0]
    k_sel, r0_sel, gam_sel = int(best_amb["k_knn"]), float(best_amb["r0"]), float(best_amb["gamma"])
    print(f"  -> LOCKED STRICTLY ON CAL: k_knn={k_sel}, r0={r0_sel}, gamma={gam_sel}\n", flush=True)

    # 5. Settle Native Ambient Living Spheres on locked config (Live dK/dt!=0 vs Fixed-K dK/dt=0)
    sp_live = settle_ambient_living_sphere(Xfull_c, Xfull_t, k_knn=k_sel, r0=r0_sel, gamma=gam_sel, live_clr=True, settle_steps=80, query_steps=80)
    sp_fix = settle_ambient_living_sphere(Xfull_c, Xfull_t, k_knn=k_sel, r0=r0_sel, gamma=gam_sel, live_clr=False, settle_steps=80, query_steps=80)
    sh_only_live = settle_ambient_living_sphere(Xsh_c, Xsh_t, k_knn=k_sel, r0=r0_sel, gamma=gam_sel, live_clr=True, settle_steps=80, query_steps=80)

    # Also build equal-norm Hybrid (SurfPocketShell + Backbone) on native ambient sphere
    Xhyb_c, Xhyb_t = _fuse([Xfull_c, Xbb_c], [Xfull_t, Xbb_t], [1.0, 1.0])
    hyb_live = settle_ambient_living_sphere(Xhyb_c, Xhyb_t, k_knn=k_sel, r0=r0_sel, gamma=gam_sel, live_clr=True, settle_steps=80, query_steps=80)

    for tag, obj in [
        ("full_amb_live", sp_live),
        ("full_amb_fixK", sp_fix),
        ("shell_only_live", sh_only_live),
        ("hybrid_amb_live", hyb_live),
    ]:
        st = obj["stats"]
        print(
            f"  [{tag:16s}] D={st['dim']:3d} | CAL Cap {st['cal_cap_init']:.2f}->{st['cal_cap_final']:.2f} (mono={st['cal_cap_monotone']}) | "
            f"Q Cap {st['query_cap_init_mean']:.2f}->{st['query_cap_final_mean']:.2f} (mono={st['query_cap_monotone']}) | "
            f"CLR_mot={st['query_clr_rel_motion']:.3f} eff_k={st['query_eff_neighbors']:.1f}",
            flush=True,
        )

    # 6. Evaluate Stage 1 on sealed 100% Catalytic TEST (33 RemHom + 87 UnseenSF) vs PROT-P09 baseline!
    print("\n=== PROT-P10 STAGE 1: MULTI-SHELL POCKET MULTIPOLE AMBIENT LIVING SPHERE ON SEALED CATALYTIC TEST ===", flush=True)
    kread_res = {
        "p10_full_amb_live_Kread": eval_kreadout(sp_live["nb_q"], sp_live["W_q_eff"], y_cal, y_test, test_regimes),
        "p10_full_amb_fixK_Kread": eval_kreadout(sp_fix["nb_q"], sp_fix["W_q_eff"], y_cal, y_test, test_regimes),
        "p10_shell_only_live_Kread": eval_kreadout(sh_only_live["nb_q"], sh_only_live["W_q_eff"], y_cal, y_test, test_regimes),
        "p10_hyb_amb_live_Kread": eval_kreadout(hyb_live["nb_q"], hyb_live["W_q_eff"], y_cal, y_test, test_regimes),
        "p09_surfpkt_live_Kread": eval_kreadout(b9["nb_sp_amb_live"], b9["W_sp_amb_live"], y_cal, y_test, test_regimes),
    }
    for kn, kr in kread_res.items():
        pc = "/".join(f"{100*x:.0f}" for x in kr["per_class"])
        upc = "/".join(f"{100*x:.0f}" for x in kr["unseensf_per_class"])
        print(f"  {kn:26s} | ZERO-WT All={100*kr['all_4way']:4.1f}% [{pc:11s}] Rem={100*kr['remhom']:4.1f}% Uns={100*kr['unseensf']:4.1f}% [{upc:11s}]", flush=True)

    print("\n  [Spherical NW15 & Centered SF-CV Ridge Comparison vs PROT-P09]:", flush=True)
    probe_mats = {
        "p10_full_amb_live": (sp_live["U_cal"], sp_live["U_query"]),
        "p10_full_amb_fixK": (sp_fix["U_cal"], sp_fix["U_query"]),
        "p10_full_raw_static": (Xfull_c, Xfull_t),
        "p10_shell_only_raw": (Xsh_c, Xsh_t),
        "p10_shell_only_live": (sh_only_live["U_cal"], sh_only_live["U_query"]),
        "p10_hyb_amb_live": (hyb_live["U_cal"], hyb_live["U_query"]),
        "p09_amb_live_213d": (b9["U_sp_amb_cal_live"].astype(np.float64), b9["U_sp_amb_test_live"].astype(np.float64)),
        "p09_raw_static_213d": (Xsp_c, Xsp_t),
        "backbone_only_raw": (Xbb_c, Xbb_t),
        "aacomp20d_seq_only": (Xaa_c, Xaa_t),
        "elem_comp_5d": (Xel_c, Xel_t),
        "bulk4d_control": (Xbk_c, Xbk_t),
    }
    probe_eval = {}
    for pn, (Zc, Zt) in probe_mats.items():
        nw_r = eval_probes_extended(Zc, y_cal, Zt, y_test, test_regimes, lam=3.0)
        crd = eval_centered_ridge_sf_cv(Zc, y_cal, Zt, y_test, cal_folds, test_regimes)
        npc = "/".join(f"{100*x:.0f}" for x in nw_r["nw15_per_class"])
        # Compute UnseenSF per-class for NW15 cleanly
        S_tc = Zt @ Zc.T
        tk = np.argsort(-S_tc, axis=1)[:, :15]
        p_nw = np.array([int(np.argmax([float(np.exp((S_tc[i, tk[i]] - S_tc[i, tk[i]].max()) / 0.08)[y_cal[tk[i]] == c].sum()) for c in range(4)])) for i in range(len(y_test))])
        m_uns = np.array(test_regimes) == "unseen_superfamily"
        nw_upc = [float(np.mean(p_nw[m_uns & (y_test == c)] == c)) for c in range(4)]
        probe_eval[pn] = {
            "nw15_all": nw_r["nw15_4way"],
            "nw15_rem": nw_r["nw15_remhom"],
            "nw15_uns": nw_r["nw15_unseensf"],
            "nw15_per_class": nw_r["nw15_per_class"],
            "nw15_uns_per_class": nw_upc,
            "centered_ridge": crd,
        }
        upcs = "/".join(f"{100*x:.0f}" for x in nw_upc)
        print(
            f"  {pn:21s} | NW15 All={100*nw_r['nw15_4way']:4.1f}% [{npc:11s}] Rem={100*nw_r['nw15_remhom']:4.1f}% Uns={100*nw_r['nw15_unseensf']:4.1f}% [{upcs:11s}] | "
            f"CentRidge(cv={100*crd['cal_sf_cv5_acc']:4.1f}%) All={100*crd['all_4way']:4.1f}% Uns={100*crd['unseensf']:4.1f}%",
            flush=True,
        )

    # 20-permutation shuffle null
    sh_all, sh_uns = [], []
    for si in range(20):
        rng_s = np.random.default_rng(SEED + 3000 + si)
        y_sh = y_cal[rng_s.permutation(len(y_cal))]
        rk = eval_kreadout(sp_live["nb_q"], sp_live["W_q_eff"], y_sh, y_test, test_regimes)
        sh_all.append(rk["all_4way"])
        sh_uns.append(rk["unseensf"])
    shuf_20 = {
        "n_perms": 20,
        "all_mean": float(np.mean(sh_all)),
        "all_std": float(np.std(sh_all)),
        "uns_mean": float(np.mean(sh_uns)),
        "uns_std": float(np.std(sh_uns)),
    }
    print(f"  {'shuffled_20perm':21s} | All={100*shuf_20['all_mean']:4.1f}±{100*shuf_20['all_std']:.1f}% | Uns={100*shuf_20['uns_mean']:4.1f}±{100*shuf_20['uns_std']:.1f}%", flush=True)

    # Save bundle & Stage 1 summary
    np.savez_compressed(
        OUT_DIR / "pocketshell_ambient_bundle.npz",
        y_cal=y_cal,
        y_test=y_test,
        Xsh_cal_raw=X_sh_cal_raw.astype(np.float32),
        Xsh_test_raw=X_sh_test_raw.astype(np.float32),
        Xsh_cal=Xsh_c.astype(np.float32),
        Xsh_test=Xsh_t.astype(np.float32),
        Xfull_cal=Xfull_c.astype(np.float32),
        Xfull_test=Xfull_t.astype(np.float32),
        Xsp_p09_cal=Xsp_c.astype(np.float32),
        Xsp_p09_test=Xsp_t.astype(np.float32),
        Xbb_cal=Xbb_c.astype(np.float32),
        Xbb_test=Xbb_t.astype(np.float32),
        Xaa_cal=Xaa_c.astype(np.float32),
        Xaa_test=Xaa_t.astype(np.float32),
        Xel_cal=Xel_c.astype(np.float32),
        Xel_test=Xel_t.astype(np.float32),
        Xbk_cal=Xbk_c.astype(np.float32),
        Xbk_test=Xbk_t.astype(np.float32),
        # Native Ambient S^{D-1} (P10 Full Surface+Pocket+Shell, ZERO backbone, ZERO 64D bottleneck)
        U_p10_cal_live=sp_live["U_cal"].astype(np.float32),
        U_p10_test_live=sp_live["U_query"].astype(np.float32),
        nb_p10_live=sp_live["nb_q"].astype(np.int32),
        W_p10_live=sp_live["W_q_eff"].astype(np.float32),
        U_p10_cal_fix=sp_fix["U_cal"].astype(np.float32),
        U_p10_test_fix=sp_fix["U_query"].astype(np.float32),
        nb_p10_fix=sp_fix["nb_q"].astype(np.int32),
        W_p10_fix=sp_fix["W_q_eff"].astype(np.float32),
        # Shell-only & Hybrid
        U_sh_cal_live=sh_only_live["U_cal"].astype(np.float32),
        U_sh_test_live=sh_only_live["U_query"].astype(np.float32),
        U_hyb_cal_live=hyb_live["U_cal"].astype(np.float32),
        U_hyb_test_live=hyb_live["U_query"].astype(np.float32),
        nb_hyb_live=hyb_live["nb_q"].astype(np.int32),
        W_hyb_live=hyb_live["W_q_eff"].astype(np.float32),
        # Carry P09 ambient live for direct paired head-to-head in Stage 2!
        U_p09_cal_live=b9["U_sp_amb_cal_live"].astype(np.float32),
        U_p09_test_live=b9["U_sp_amb_test_live"].astype(np.float32),
    )

    seal = dict(s1_p09["seal_audit"])
    seal.update({
        "pocketshell_dim": int(d_sh),
        "p10_full_dim": int(Xfull_c.shape[1]),
        "pocketshell_se3_max_abs_err": float(max_se3_err),
        "pocketshell_resname_erased_max_abs_err": float(max_resname_err),
        "p10_pdb_sha256_verified": f"{n_sha_ok}/{len(all_recs)}",
        "hetatm_atoms_used": 0,
    })

    summary = {
        "experiment": "PROT-P10 Stage 1 — Multi-Shell Active-Pocket Multipole, Hol Helix-Dipole & Apolar/Polar Cavity Ambient Living Sphere",
        "epistemic_tier": "PRELIMINARY / EXPLORATORY",
        "seed": SEED,
        "seal_audit": seal,
        "cal_sf_cv5_p09_nw15": cv_p09,
        "cal_sf_cv5_shell_only_nw15": cv_sh_only,
        "cal_sf_cv5_fusions": fusion_cv_log,
        "locked_fusion": best_fname,
        "cal_sf_cv5_ambient_top10": cv_rows[:10],
        "locked_ambient_cfg": {"k_knn": k_sel, "r0": r0_sel, "gamma": gam_sel},
        "sphere_stats": {
            "p10_full_amb_live": sp_live["stats"],
            "p10_full_amb_fixK": sp_fix["stats"],
            "p10_shell_only_live": sh_only_live["stats"],
            "p10_hyb_amb_live": hyb_live["stats"],
        },
        "kreadout_results": kread_res,
        "probe_eval": probe_eval,
        "shuffled_20perm": shuf_20,
        "elapsed_sec": float(time.time() - t0),
    }
    (OUT_DIR / "stage1_pocketshell_summary.json").write_text(json.dumps(summary, indent=2))
    print(f"\n[Done] PROT-P10 Stage 1 saved to {OUT_DIR} ({time.time()-t0:.1f}s)", flush=True)


if __name__ == "__main__":
    main()
