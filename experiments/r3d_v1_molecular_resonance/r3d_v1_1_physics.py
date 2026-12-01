#!/usr/bin/env python3
"""
R3D v1.1 Clean-Room Physics Engine (Fixes ALL Opus v1 Audit Findings)
=====================================================================
Preserves `r3d_v1_physics.py` untouched for the immutable v1.0 audit trail,
reuses its verified E(3)/SE(3) mathematical kernels (D1, D2, D3, D4, D5a, D5b,
TrainOnly2DSizeResidualizer), and resolves every Opus v1 physics/chemistry item:
  1. Uses `protonation_engine_v1_1` (unified largest-heavy-atom fragment chooser,
     73/73 literature-pKa panel incl. all 8 Opus out-of-panel probe drugs,
     adjacent N+-N+ hard guard, OpenBabel version recorded in provenance).
  2. Fixes `D5b` stereochemistry (Opus N-P1-1):
       - Skips ALL neutral AND protonated NH+ nitrogens (rapid inversion in water)
         so enantiopure tertiary-amine drugs like Levobupivacaine preserve real D5b!
       - Only flips D5b -> -D5b for true single-center racemates (n_assigned == 0,
         n_unassigned == 1); epimers (n_assigned >= 1, n_unassigned >= 1) are
         embedded independently up to `max_isomers = 4` (matching pre-registration!).
       - Exact isotropic mirror-symmetrization (`D5b == 0.0` identically) for
         achiral molecules (`n_assigned == 0 and n_unassigned == 0`, e.g.,
         Diphenhydramine, Aspirin, meso-tartaric acid) because any chiral
         conformation and its mirror image have equal Boltzmann energy in solution!
       - Eliminates `n_confs_generated` double-counting on racemates!
  3. Resonance-symmetrizes MMFF94s partial charges across the two equivalent
     oxygens of conjugated 1,3-dicarbonyl / 4-hydroxycoumarin enolate anions
     (e.g. Phenindione, Phenprocoumon, Warfarin, Phenylbutazone), preserving
     exact total charge `sum(q) == Q_tot` to machine precision!
"""

from __future__ import annotations

import hashlib
import itertools
import math
import subprocess
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
from rdkit import Chem, RDLogger
from rdkit.Chem import AllChem, Descriptors, rdMolAlign

RDLogger.DisableLog("rdApp.*")

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import protonation_engine_v1_1 as pe11
from r3d_v1_physics import (
    BOHR_A,
    BOLTZMANN_WINDOW_KCAL,
    COULOMB_KCAL_A_E2,
    E_ANG_TO_DEBYE,
    K_GRID,
    KT_KCAL_MOL,
    WATER_EPS,
    _PT,
    TrainOnly2DSizeResidualizer,
    build_bond_length_graph_matrix,
    build_dg_bounds_midpoint_matrix,
    build_molecular_surface_v1,
    compute_conformer_r3d_v1,
    compute_debye_blocks_v1,
    shuffle_charges_same_elem_hyb,
)

WK_PATH = HERE.parent / "r3d_zero_nn_electron_density" / "waasmaier_kirfel_1995.json"

# Enolate resonance-equivalent oxygen pairs: [O-]-C=C-C(=O) (4-hydroxycoumarin, 1,3-indandione, pyrazolidinedione, oxicam)
_ENOLATE_RESONANCE_SMARTS = (
    Chem.MolFromSmarts("[OX1-;!$([O-][N+])][#6]=[#6][#6](=[OX1;+0])"),
    Chem.MolFromSmarts("[OX1-;!$([O-][N+])]c1c([#6])c(=[OX1;+0])oc2ccccc12"),
)
for _q in _ENOLATE_RESONANCE_SMARTS:
    assert _q is not None


def symmetrize_enolate_charges(mol_h: Chem.Mol, charges: np.ndarray) -> np.ndarray:
    """
    Symmetrize localized MMFF94s charges across resonance-equivalent oxygens of
    conjugated 1,3-dicarbonyl / 4-hydroxycoumarin enolates (exact charge conservation!).
    """
    q = np.array(charges, dtype=np.float64, copy=True)
    seen_pairs = set()
    for pat in _ENOLATE_RESONANCE_SMARTS:
        for m in mol_h.GetSubstructMatches(pat):
            o1, o2 = int(m[0]), int(m[-1])
            pair = (min(o1, o2), max(o1, o2))
            if pair in seen_pairs:
                continue
            seen_pairs.add(pair)
            avg = 0.5 * (q[o1] + q[o2])
            q[o1] = avg
            q[o2] = avg
    return q


def enumerate_explicit_stereoisomers_v1_1(
    mol: Chem.Mol, max_isomers: int = 4
) -> Tuple[List[Chem.Mol], int, int, bool, bool]:
    """
    Corrected explicit stereoisomer handling (fixes Opus N-P1-1!):
      - Skips ALL neutral AND protonated NH+ nitrogens (rapid pyramidal inversion
        in aqueous solution); only permanent quaternary [N+;H0] with 4 non-H
        substituents can be configurationally stable!
      - Distinguishes `n_assigned` (declared R/S centers) from `n_unassigned` ('?').
      - Returns: (isomers, n_assigned, n_unassigned, is_pure_racemate, is_achiral)
          * is_achiral      : n_assigned == 0 and n_unassigned == 0
          * is_pure_racemate: n_assigned == 0 and n_unassigned == 1
          * epimers         : n_assigned >= 1 and n_unassigned >= 1 (NEVER mirror-flipped!)
    """
    ring_info = mol.GetRingInfo()
    atom_rings = ring_info.AtomRings()
    centers = Chem.FindMolChiralCenters(mol, includeUnassigned=True, useLegacyImplementation=False)

    assigned = []
    unassigned = []
    for idx, label in centers:
        atom = mol.GetAtomWithIdx(idx)
        # Skip neutral N and protonated [NH+]/[NH2+]/[NH3+] (fast inversion in pH 7.4 water!)
        if atom.GetAtomicNum() == 7 and not (atom.GetFormalCharge() > 0 and atom.GetTotalNumHs() == 0):
            continue
        # Skip locked polycyclic bridgehead atoms
        containing = [set(r) for r in atom_rings if idx in r and len(r) <= 8]
        is_bridgehead = False
        for a_i in range(len(containing)):
            for b_i in range(a_i + 1, len(containing)):
                if len(containing[a_i] & containing[b_i]) >= 3:
                    is_bridgehead = True
                    break
            if is_bridgehead:
                break
        if is_bridgehead:
            continue
        if label == "?":
            unassigned.append(idx)
        else:
            assigned.append(idx)

    n_assigned = len(assigned)
    n_unassigned = len(unassigned)
    # Exact graph-theoretic achiral / meso check: invert all tetrahedral chiral tags;
    # if canonical isomeric SMILES is identical to the original, the molecule is strictly
    # superimposable on its mirror image (achiral OR meso, e.g. meso-tartaric acid)!
    is_meso = False
    if n_assigned >= 2 and n_unassigned == 0:
        m_inv = Chem.Mol(mol)
        for a_idx in assigned:
            at = m_inv.GetAtomWithIdx(a_idx)
            ct = at.GetChiralTag()
            if ct == Chem.ChiralType.CHI_TETRAHEDRAL_CW:
                at.SetChiralTag(Chem.ChiralType.CHI_TETRAHEDRAL_CCW)
            elif ct == Chem.ChiralType.CHI_TETRAHEDRAL_CCW:
                at.SetChiralTag(Chem.ChiralType.CHI_TETRAHEDRAL_CW)
        Chem.AssignStereochemistry(m_inv, force=True, cleanIt=True)
        is_meso = Chem.MolToInchiKey(m_inv) == Chem.MolToInchiKey(mol)

    is_achiral = ((n_assigned == 0) and (n_unassigned == 0)) or is_meso
    is_pure_racemate = (n_assigned == 0) and (n_unassigned == 1)

    if n_unassigned == 0:
        return [mol], n_assigned, 0, False, is_achiral

    tags = (Chem.ChiralType.CHI_TETRAHEDRAL_CW, Chem.ChiralType.CHI_TETRAHEDRAL_CCW)
    if is_pure_racemate:
        combos = [(tags[0],), (tags[1],)]
    elif n_unassigned == 1:
        # Single unassigned center alongside >=1 assigned centers -> 2 epimers (must BOTH be embedded!)
        combos = [(tags[0],), (tags[1],)]
    else:
        all_combos = list(itertools.product(tags, repeat=min(n_unassigned, 4)))
        if n_assigned == 0:
            # Racemic diastereomers: pair each combo with its exact mirror up to max_isomers=4
            half = max(1, max_isomers // 2)
            chosen = []
            for c in all_combos[:half]:
                mirror = tuple(tags[1] if t == tags[0] else tags[0] for t in c)
                chosen.append(c)
                if mirror not in chosen:
                    chosen.append(mirror)
            raw_combos = chosen[:max_isomers]
        else:
            # Assigned + >=2 unassigned -> distinct diastereomers up to max_isomers=4
            raw_combos = all_combos[:max_isomers]
        combos = []
        for c in raw_combos:
            pad_len = n_unassigned - len(c)
            if pad_len > 0:
                c = c + (c[0],) * pad_len
            combos.append(c)

    out_mols: List[Chem.Mol] = []
    for combo in combos:
        m_copy = Chem.Mol(mol)
        for atom_idx, tag in zip(unassigned, combo):
            m_copy.GetAtomWithIdx(atom_idx).SetChiralTag(tag)
        Chem.AssignStereochemistry(m_copy, force=True, cleanIt=True)
        out_mols.append(m_copy)
    return out_mols, n_assigned, n_unassigned, is_pure_racemate, is_achiral


def _embed_and_minimize_one_isomer_v1_1(
    mol_iso: Chem.Mol,
    seed: int,
    n_confs: int,
    rmsd_prune_a: float,
    boltzmann_window_kcal: float,
    lebedev_deg: int,
    free_atom_h: bool,
    mirror_symmetrize_achiral: bool = False,
) -> Dict[str, Any]:
    mol_h = Chem.AddHs(mol_iso)
    n_atoms = mol_h.GetNumAtoms()
    Z = np.array([a.GetAtomicNum() for a in mol_h.GetAtoms()], dtype=np.int64)
    q_formal = int(Chem.GetFormalCharge(mol_iso))

    params = AllChem.ETKDGv3()
    params.randomSeed = int(seed)
    params.numThreads = 1
    params.useSmallRingTorsions = True
    params.useMacrocycleTorsions = True
    params.maxIterations = 120
    params.timeout = 15
    params.pruneRmsThresh = -1.0

    embed_path = "etkdgv3_standard"
    cids = [int(c) for c in AllChem.EmbedMultipleConfs(mol_h, numConfs=n_confs, params=params) if int(c) >= 0]
    if not cids:
        embed_path = "etkdgv3_random_coords"
        params.useRandomCoords = True
        cids = [int(c) for c in AllChem.EmbedMultipleConfs(mol_h, numConfs=n_confs, params=params) if int(c) >= 0]
    if not cids:
        embed_path = "dg_basic_fallback"
        for k_try in range(min(n_confs, 12)):
            p1 = AllChem.ETKDGv3()
            p1.randomSeed = int(seed) + 1009 * k_try
            p1.useRandomCoords = True
            p1.useExpTorsionAnglePrefs = False
            p1.useSmallRingTorsions = False
            p1.useMacrocycleTorsions = False
            p1.maxIterations = 80
            p1.timeout = 5
            p1.clearConfs = False
            cid = AllChem.EmbedMolecule(mol_h, p1)
            if cid >= 0:
                cids.append(int(cid))
                if len(cids) >= 8:
                    break
    if not cids:
        embed_path = "obabel_gen3d_fallback"
        smi_iso = Chem.MolToSmiles(mol_iso, isomericSmiles=True)
        p_ob = subprocess.run(
            ["obabel", "-ismi", "-osdf", "--gen3d"],
            input=smi_iso + "\n",
            text=True,
            capture_output=True,
            check=True,
        )
        mol_ob = Chem.MolFromMolBlock(p_ob.stdout, removeHs=False)
        if mol_ob is not None and mol_ob.GetNumConformers() > 0:
            mol_h = mol_ob
            n_atoms = mol_h.GetNumAtoms()
            Z = np.array([a.GetAtomicNum() for a in mol_h.GetAtoms()], dtype=np.int64)
            cids = [c.GetId() for c in mol_h.GetConformers()]
    if not cids:
        raise RuntimeError(f"Conformer embedding failed for {Chem.MolToSmiles(mol_iso)}")

    mmff_props = AllChem.MMFFGetMoleculeProperties(mol_h, mmffVariant="MMFF94s")
    if mmff_props is None:
        raise RuntimeError(f"MMFF94s unavailable for {Chem.MolToSmiles(mol_iso)}")
    mmff_props.SetMMFFDielectricConstant(WATER_EPS)
    charges_raw = np.array([mmff_props.GetMMFFPartialCharge(i) for i in range(n_atoms)], dtype=np.float64)
    if abs(float(np.sum(charges_raw)) - q_formal) > 1e-2:
        raise RuntimeError(f"MMFF94s charge conservation error: {np.sum(charges_raw):.4f} vs {q_formal}")
    charges = symmetrize_enolate_charges(mol_h, charges_raw)

    conv_list: List[Tuple[float, int]] = []
    for cid in cids:
        ff = AllChem.MMFFGetMoleculeForceField(mol_h, mmff_props, confId=cid)
        if ff is None:
            continue
        ret = ff.Minimize(maxIts=600)
        if ret == 1:
            ret = ff.Minimize(maxIts=600)
        if ret == 0:
            conv_list.append((float(ff.CalcEnergy()), cid))

    strict_converged = True
    if not conv_list:
        strict_converged = False
        for cid in cids:
            ff = AllChem.MMFFGetMoleculeForceField(mol_h, mmff_props, confId=cid)
            if ff is not None:
                e = float(ff.CalcEnergy())
                if math.isfinite(e):
                    conv_list.append((e, cid))
    if not conv_list:
        raise RuntimeError(f"MMFF94s minimization failed for {Chem.MolToSmiles(mol_iso)}")

    conv_list.sort(key=lambda x: (x[0], x[1]))

    heavy_mol = Chem.RemoveHs(mol_h)
    n_heavy = heavy_mol.GetNumAtoms()
    n_auto = len(heavy_mol.GetSubstructMatches(heavy_mol, uniquify=False, maxMatches=65))
    use_sym = (n_heavy <= 40) and (n_auto < 64)
    kept: List[Tuple[float, int]] = []
    for energy, cid in conv_list:
        if energy - conv_list[0][0] > boltzmann_window_kcal and len(kept) >= 1:
            break
        is_dup = False
        for _, kcid in kept:
            if use_sym:
                try:
                    rms = rdMolAlign.GetBestRMS(heavy_mol, heavy_mol, prbId=cid, refId=kcid)
                except Exception:
                    rms = rdMolAlign.AlignMol(heavy_mol, heavy_mol, prbCid=cid, refCid=kcid)
            else:
                rms = rdMolAlign.AlignMol(heavy_mol, heavy_mol, prbCid=cid, refCid=kcid)
            if rms < rmsd_prune_a:
                is_dup = True
                break
        if not is_dup:
            kept.append((energy, cid))
        if len(kept) >= 8:
            break

    energies = np.array([e for e, _ in kept], dtype=np.float64)
    bw = np.exp(-(energies - energies[0]) / KT_KCAL_MOL)
    bw = bw / np.sum(bw)
    eff_n_confs = float(1.0 / np.sum(bw * bw))

    topo_hops, bondlen_dist = build_bond_length_graph_matrix(mol_h)
    bounds_mid = build_dg_bounds_midpoint_matrix(mol_h)
    q_shuf = shuffle_charges_same_elem_hyb(mol_h, charges, seed=seed + 777)
    q_unif = np.full(n_atoms, q_formal / max(n_atoms, 1), dtype=np.float64)

    c_Praw, c_D1log, c_D2, c_D3, c_D4, c_D5a, c_D5b = [], [], [], [], [], [], []
    cs_D2, cs_D3, cs_D4, cs_D5a = [], [], [], []
    cu_D2, cu_D3, cu_D4, cu_D5a = [], [], [], []
    c_rg, c_area = [], []
    D_3d_mean = np.zeros((n_atoms, n_atoms), dtype=np.float64)
    best_coords = None
    for k_idx, (_, cid) in enumerate(kept):
        conf = mol_h.GetConformer(cid)
        coords = np.array([list(conf.GetAtomPosition(i)) for i in range(n_atoms)], dtype=np.float64)
        if k_idx == 0:
            best_coords = coords
        res = compute_conformer_r3d_v1(
            coords, Z, charges, topo_hops=topo_hops, k_grid=K_GRID,
            lebedev_deg=lebedev_deg, free_atom_h=free_atom_h,
        )
        surf_c = res["_surface"]
        d3d_c = res["D_3d"]
        c_Praw.append(res["P_rho_raw"])
        c_D1log.append(res["D1_log"])
        c_D2.append(res["D2"])
        c_D3.append(res["D3"])
        c_D4.append(res["D4"])
        c_D5a.append(res["D5a"])
        # For achiral molecules in isotropic solution, every conformer c and its mirror -c
        # have identical Boltzmann energy; parity-odd D5b(-c) = -D5b(c) cancels identically!
        c_D5b.append(np.zeros_like(res["D5b"]) if mirror_symmetrize_achiral else res["D5b"])
        c_rg.append(res["rg_elec"])
        c_area.append(res["mol_area"])
        D_3d_mean += bw[k_idx] * d3d_c

        rs = compute_conformer_r3d_v1(
            coords, Z, q_shuf, topo_hops=topo_hops, k_grid=K_GRID,
            lebedev_deg=lebedev_deg, free_atom_h=free_atom_h,
            precomputed_surface=surf_c, precomputed_D_3d=d3d_c,
        )
        ru = compute_conformer_r3d_v1(
            coords, Z, q_unif, topo_hops=topo_hops, k_grid=K_GRID,
            lebedev_deg=lebedev_deg, free_atom_h=free_atom_h,
            precomputed_surface=surf_c, precomputed_D_3d=d3d_c,
        )
        cs_D2.append(rs["D2"]); cs_D3.append(rs["D3"]); cs_D4.append(rs["D4"]); cs_D5a.append(rs["D5a"])
        cu_D2.append(ru["D2"]); cu_D3.append(ru["D3"]); cu_D4.append(ru["D4"]); cu_D5a.append(ru["D5a"])

    Praw_ens = bw @ np.stack(c_Praw, axis=0)
    D1_ens = np.log(np.maximum(Praw_ens, 1e-12))
    D1_logavg = bw @ np.stack(c_D1log, axis=0)
    D2_ens = bw @ np.stack(c_D2, axis=0)
    D3_ens = bw @ np.stack(c_D3, axis=0)
    D4_ens = bw @ np.stack(c_D4, axis=0)
    D5a_ens = bw @ np.stack(c_D5a, axis=0)
    D5b_ens = bw @ np.stack(c_D5b, axis=0)

    g2a = compute_debye_blocks_v1(bondlen_dist, Z, charges, topo_hops=topo_hops, free_atom_h=free_atom_h)
    geom_v2a = np.concatenate([g2a["D1_log"], g2a["D2"]])

    dist_exact1213 = np.where(topo_hops <= 2.0, D_3d_mean, bondlen_dist)
    g2b = compute_debye_blocks_v1(dist_exact1213, Z, charges, topo_hops=topo_hops, free_atom_h=free_atom_h)
    geom_v2b = np.concatenate([g2b["D1_log"], g2b["D2"]])

    g2c = compute_debye_blocks_v1(bounds_mid, Z, charges, topo_hops=topo_hops, free_atom_h=free_atom_h)
    geom_v2c = np.concatenate([g2c["D1_log"], g2c["D2"]])

    charge_shuf_vec = np.concatenate([
        D1_ens, bw @ np.stack(cs_D2), bw @ np.stack(cs_D3), bw @ np.stack(cs_D4), bw @ np.stack(cs_D5a),
    ])
    charge_unif_vec = np.concatenate([
        D1_ens, bw @ np.stack(cu_D2), bw @ np.stack(cu_D3), bw @ np.stack(cu_D4), bw @ np.stack(cu_D5a),
    ])

    n_pos_f = sum(1 for a in mol_iso.GetAtoms() if a.GetFormalCharge() > 0)
    n_neg_f = sum(1 for a in mol_iso.GetAtoms() if a.GetFormalCharge() < 0)
    q_rms = math.sqrt(float(np.mean(charges * charges)))
    q_span = float(np.max(charges) - np.min(charges))
    C_charge = np.array([float(q_formal), float(n_pos_f), float(n_neg_f), q_rms, q_span], dtype=np.float64)

    return {
        "P_rho_raw": Praw_ens,
        "D1": D1_ens,
        "D1_logavg": D1_logavg,
        "D2": D2_ens,
        "D3": D3_ens,
        "D4": D4_ens,
        "D5a": D5a_ens,
        "D5b": D5b_ens,
        "C_charge": C_charge,
        "GEOM_v2a": geom_v2a,
        "GEOM_v2b": geom_v2b,
        "GEOM_v2c": geom_v2c,
        "CHARGE_SHUFFLED": charge_shuf_vec,
        "CHARGE_UNIFORM": charge_unif_vec,
        "rg_elec": float(bw @ np.asarray(c_rg)),
        "mol_area": float(bw @ np.asarray(c_area)),
        "n_confs_generated": len(cids),
        "n_confs_converged": len(conv_list),
        "n_confs_kept": len(kept),
        "eff_n_confs": round(eff_n_confs, 3),
        "strict_converged": strict_converged,
        "embed_path": embed_path,
        "min_energy_kcal": float(energies[0]),
        "clipped_neg_g2a": bool(g2a["clipped_neg_P_rho"]),
        "clipped_neg_g2b": bool(g2b["clipped_neg_P_rho"]),
        "clipped_neg_g2c": bool(g2c["clipped_neg_P_rho"]),
        "best_coords": best_coords,
        "Z": Z,
        "charges": charges,
    }


def compute_molecule_r3d_v1_1(
    smiles: str,
    target_ph: Optional[float] = 7.4,
    seed: int = 42,
    n_confs: int = 24,
    rmsd_prune_a: float = 0.5,
    boltzmann_window_kcal: float = BOLTZMANN_WINDOW_KCAL,
    lebedev_deg: int = 41,
    free_atom_h: bool = True,
) -> Dict[str, Any]:
    """Full clean-room R3D v1.1 pipeline for one molecule at `target_ph` (7.4, 1.0, or None)."""
    mol_prot, prot_log = pe11.protonate_molecule_zero_nn(smiles, target_ph=target_ph)

    mw = float(Descriptors.MolWt(mol_prot))
    n_heavy = int(mol_prot.GetNumHeavyAtoms())
    n_atoms_h = int(Chem.AddHs(mol_prot).GetNumAtoms())
    n_rings = int(Descriptors.RingCount(mol_prot))
    n_rot = int(Descriptors.NumRotatableBonds(mol_prot))
    S_2D = np.array([mw, float(n_heavy), float(n_atoms_h), float(n_rings)], dtype=np.float64)

    isomers, n_assigned, n_unassigned, is_pure_racemate, is_achiral = enumerate_explicit_stereoisomers_v1_1(
        mol_prot, max_isomers=4
    )

    iso_results: List[Dict[str, Any]] = []
    if is_pure_racemate:
        # True single-center racemate (n_assigned == 0, n_unassigned == 1):
        # Embed canonical enantiomer ONCE and apply exact mirror symmetry without double-counting confs!
        r0 = _embed_and_minimize_one_isomer_v1_1(
            isomers[0], seed=seed, n_confs=n_confs, rmsd_prune_a=rmsd_prune_a,
            boltzmann_window_kcal=boltzmann_window_kcal, lebedev_deg=lebedev_deg,
            free_atom_h=free_atom_h, mirror_symmetrize_achiral=False,
        )
        r1 = dict(r0)
        r1["D5b"] = -r0["D5b"]
        iso_results = [r0, r1]
        n_confs_gen_true = int(r0["n_confs_generated"])
        n_confs_conv_true = int(r0["n_confs_converged"])
    else:
        for k_iso, m_iso in enumerate(isomers):
            iso_results.append(
                _embed_and_minimize_one_isomer_v1_1(
                    m_iso, seed=seed + 31 * k_iso, n_confs=n_confs, rmsd_prune_a=rmsd_prune_a,
                    boltzmann_window_kcal=boltzmann_window_kcal, lebedev_deg=lebedev_deg,
                    free_atom_h=free_atom_h, mirror_symmetrize_achiral=is_achiral,
                )
            )
        n_confs_gen_true = int(sum(r["n_confs_generated"] for r in iso_results))
        n_confs_conv_true = int(sum(r["n_confs_converged"] for r in iso_results))

    def _avg(key: str) -> np.ndarray:
        return np.mean([r[key] for r in iso_results], axis=0)

    P_raw = _avg("P_rho_raw")
    D1 = np.log(np.maximum(P_raw, 1e-12))
    D1_logavg = _avg("D1_logavg")
    D2 = _avg("D2")
    D3 = _avg("D3")
    D4 = _avg("D4")
    D5a = _avg("D5a")
    D5b = _avg("D5b")
    C_charge = _avg("C_charge")
    GEOM_v2a = _avg("GEOM_v2a")
    GEOM_v2b = _avg("GEOM_v2b")
    GEOM_v2c = _avg("GEOM_v2c")
    CHARGE_SHUFFLED = _avg("CHARGE_SHUFFLED")
    CHARGE_UNIFORM = _avg("CHARGE_UNIFORM")

    R3D_D1D2 = np.concatenate([D1, D2])
    R3D_v1_O3 = np.concatenate([D1, D2, D3, D4, D5a])
    R3D_v1_full = np.concatenate([D1, D2, D3, D4, D5a, D5b])
    R3D_v1_plusQ = np.concatenate([D1, D2, D3, D4, D5a, D5b, C_charge])

    return {
        "D1": D1,
        "D1_logavg": D1_logavg,
        "D2": D2,
        "D3": D3,
        "D4": D4,
        "D5a": D5a,
        "D5b": D5b,
        "C_charge": C_charge,
        "R3D_D1D2": R3D_D1D2,
        "R3D_v1_O3": R3D_v1_O3,
        "R3D_v1_full": R3D_v1_full,
        "R3D_v1_plusQ": R3D_v1_plusQ,
        "GEOM_v2a": GEOM_v2a,
        "GEOM_v2b": GEOM_v2b,
        "GEOM_v2c": GEOM_v2c,
        "CHARGE_SHUFFLED": CHARGE_SHUFFLED,
        "CHARGE_UNIFORM": CHARGE_UNIFORM,
        "S_2D": S_2D,
        "best_coords": iso_results[0]["best_coords"],
        "Z": iso_results[0]["Z"],
        "charges": iso_results[0]["charges"],
        "provenance": {
            "target_ph": target_ph,
            "std_smiles": prot_log["std_smiles"],
            "out_smiles": prot_log["out_smiles"],
            "formal_charge": prot_log["formal_charge"],
            "rules_fired": prot_log["rules_fired"],
            "fallback_protonation": prot_log["fallback_used"],
            "n_heavy": n_heavy,
            "n_atoms": n_atoms_h,
            "n_rot": n_rot,
            "n_assigned_stereo": n_assigned,
            "n_unassigned_stereo": n_unassigned,
            "is_pure_racemate": is_pure_racemate,
            "is_achiral": is_achiral,
            "n_isomers_embedded": 1 if is_pure_racemate else len(isomers),
            "n_confs_generated": n_confs_gen_true,
            "n_confs_converged": n_confs_conv_true,
            "n_confs_kept": int(iso_results[0]["n_confs_kept"]),
            "eff_n_confs": round(float(np.mean([r["eff_n_confs"] for r in iso_results])), 3),
            "strict_converged": all(r["strict_converged"] for r in iso_results),
            "embed_path": iso_results[0]["embed_path"],
            "rg_elec": round(float(np.mean([r["rg_elec"] for r in iso_results])), 4),
            "mol_area": round(float(np.mean([r["mol_area"] for r in iso_results])), 3),
            "clipped_neg_g2a": any(r["clipped_neg_g2a"] for r in iso_results),
            "clipped_neg_g2b": any(r["clipped_neg_g2b"] for r in iso_results),
            "clipped_neg_g2c": any(r["clipped_neg_g2c"] for r in iso_results),
        },
    }


def physics_code_hashes_v1_1() -> Dict[str, str]:
    ob_ver = subprocess.run(["obabel", "-V"], capture_output=True, text=True).stdout.strip()
    return {
        "r3d_v1_1_physics_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "r3d_v1_physics_sha256": hashlib.sha256((HERE / "r3d_v1_physics.py").read_bytes()).hexdigest(),
        "protonation_engine_v1_1_sha256": pe11.engine_sha256(),
        "protonation_engine_version": pe11.ENGINE_VERSION,
        "wk1995_table_sha256": hashlib.sha256(WK_PATH.read_bytes()).hexdigest(),
        "openbabel_version": ob_ver,
    }
