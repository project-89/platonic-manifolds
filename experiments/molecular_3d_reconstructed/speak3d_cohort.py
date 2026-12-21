"""Outcome-blind M3D-25 (speak3d01) cohort miner, cross-program exclusion verifier,
exact rdCIPLabeler Cohort C classifier/validator, Cremer-Pople-free conformer embedder,
and structural-component sealer.

Scans `shard_004.parquet..shard_042.parquet` (39 shards, M3D-25-AMEND-V1 — never
scanned for single-site 3D alkenes, single-site 3D saturated rings, or single-stereocenter
3D chiral pairs) while strictly excluding ALL historical M2D-L1..L19B (including all 6,300
L18 + 1,800 L19B records) and M3D-01..M3D-24 molecules + dev shards 001/002/003/043
(ik14, std_ik14, flat_smi, multiring, stereo-blind ECFP4 < 0.40).

Targets (1 pair per ECFP4 < 0.40 structural component across ALL splits!):
  - A_cal  : ladder (180, 150, 120, 90, 60) alkene E/Z pairs (ZERO nonaromatic rings anywhere!)
  - B_test : ladder (36, 30, 24)/cell saturated 5/6-ring cis/trans pairs (exact 60-mol tiles)
  - C_cal  : 120 single-stereocenter 4-coordinate chiral (S, R) pairs (exact rdCIPLabeler!)
  - C_test : 180 single-stereocenter 4-coordinate chiral (S, R) pairs (indep conformers + exact mirror)

Zero neural networks. Zero stereochemistry flags inside feature extraction. Zero LLM calls.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
import gzip
import json
import os
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import pyarrow.parquet as pq
from huggingface_hub import hf_hub_download
from rdkit import Chem, DataStructs, RDLogger
from rdkit.Chem import AllChem, rdFingerprintGenerator

from .adapter import HERE, RESULTS, ROOT, digest, require
from .multisite_cohort import assign_exact_cip, build_multisite_exclusion_universe
from .ring3d_cohort import (
    B_CELLS,
    classify_smiles_m3d23,
    compile_ecfp4_fps,
    embed_and_extract_m3d23,
    max_ecfp4_against_ref,
)
from .ring3d_physics import extract_m3d23_molecule_features
from .stereo3d_cohort import (
    ALLOWED_Z,
    K_CONF,
    MAX_EMBED_ATTEMPTS,
    MMFF_MAX_ITERS,
    _conformer_min_d3_diff,
    _multiring_murcko,
    _pick_canonical_iso,
    _reflect_mol_x,
    _seed_u31,
    _sha256_str,
    _sorted_keys_sha,
    _standardize_parent_ik14,
    _strip_stereo,
    align_partner_mols,
)

RDLogger.DisableLog("rdApp.*")

SOURCES_PATH = HERE / "speak3d_sources.json"
AMEND_SOURCES_PATH = HERE / "speak3d_amendment_sources.json"
MULTISITE_LOCK_PATH = RESULTS / "multisite01" / "cohort_lock.json"
OUT_DIR = RESULTS / "speak3d01"

TARGET_A_CAL_LADDER = (180, 150, 120, 90, 60)
TARGET_B_PER_CELL_LADDER = (36, 30, 24)  # 180 -> 150 -> 120 pairs (all exact multiples of 30 pairs = 60 mols!)
TARGET_C_CAL = 120
TARGET_C_TEST = 180


def _has_any_nonaromatic_ring(mol: Chem.Mol) -> bool:
    """True iff molecule contains ANY nonaromatic ring atom (enforces zero saturated rings in A_cal)."""
    ri = mol.GetRingInfo()
    for ring_atoms in ri.AtomRings():
        if any(not mol.GetAtomWithIdx(int(idx)).GetIsAromatic() for idx in ring_atoms):
            return True
    return False


def classify_cohort_c_exact(mol: Chem.Mol) -> Optional[Tuple[str, str, dict]]:
    """Exact M3D-25 Cohort C classifier (resolves R1 P0-2):
      - 6 <= n_heavy <= 22, neutral, ALLOWED_Z, zero isotopes/radicals
      - ZERO double-bond stereo
      - EXACTLY ONE potential stereo element (len(FindPotentialStereo) == 1), rejecting
        ANY additional assigned OR unspecified potential stereocenters or stereo double bonds
      - Unique potential element is Atom_Tetrahedral & Specified
      - Genuine 4-coordinate tetrahedral center (4 explicit+H neighbors after AddHs, rejecting
        3-coordinate pyramidal sulfoxides/phosphines incompatible with Clifford & 4-ligand prompts)
      - Exact IUPAC/CIP R/S label from rdCIPLabeler.AssignCIPLabels (assign_exact_cip)
    """
    n_heavy = mol.GetNumHeavyAtoms()
    if n_heavy < 6 or n_heavy > 22:
        return None
    for a in mol.GetAtoms():
        if a.GetAtomicNum() not in ALLOWED_Z:
            return None
        if a.GetFormalCharge() != 0 or a.GetNumRadicalElectrons() != 0 or a.GetIsotope() != 0:
            return None
    if any(b.GetStereo() != Chem.BondStereo.STEREONONE for b in mol.GetBonds()):
        return None

    pot_stereo = list(Chem.FindPotentialStereo(mol))
    if len(pot_stereo) != 1:
        return None
    si = pot_stereo[0]
    if si.type != Chem.StereoType.Atom_Tetrahedral or si.specified != Chem.StereoSpecified.Specified:
        return None
    center_idx = int(si.centeredOn)

    tet_tagged = [
        int(a.GetIdx()) for a in mol.GetAtoms()
        if a.GetChiralTag() in (Chem.ChiralType.CHI_TETRAHEDRAL_CW, Chem.ChiralType.CHI_TETRAHEDRAL_CCW)
    ]
    if tet_tagged != [center_idx]:
        return None

    # Enforce genuine 4-coordinate tetrahedral geometry (reject 3-coordinate pyramidal sulfoxides!)
    mol_h = Chem.AddHs(mol)
    if len(list(mol_h.GetAtomWithIdx(center_idx).GetNeighbors())) != 4:
        return None

    chiral_map, ez_map = assign_exact_cip(mol)
    if len(ez_map) != 0 or len(chiral_map) != 1 or center_idx not in chiral_map:
        return None
    rs = chiral_map[center_idx]
    if rs not in ("R", "S"):
        return None

    iso_smi = Chem.MolToSmiles(mol, isomericSmiles=True, canonical=True)
    return rs, iso_smi, {"center_atomic_num": int(mol.GetAtomWithIdx(center_idx).GetAtomicNum())}


def _validate_conformer_cohort_c_exact(
    mol_h: Chem.Mol,
    conf_id: int,
    expected_label: str,
    expected_center_idx: int,
) -> bool:
    """Post-optimization 3D stereochemistry revalidation from 3D coordinates alone using rdCIPLabeler."""
    if len(list(mol_h.GetAtomWithIdx(expected_center_idx).GetNeighbors())) != 4:
        return False
    m_check = _strip_stereo(mol_h)
    Chem.AssignStereochemistryFrom3D(m_check, confId=conf_id, replaceExistingTags=True)
    m_nh = Chem.RemoveHs(m_check)

    pot_3d = list(Chem.FindPotentialStereo(m_nh))
    if len(pot_3d) != 1:
        return False
    si = pot_3d[0]
    if (
        si.type != Chem.StereoType.Atom_Tetrahedral
        or si.specified != Chem.StereoSpecified.Specified
        or int(si.centeredOn) != expected_center_idx
    ):
        return False

    chiral_3d, ez_3d = assign_exact_cip(m_nh)
    return (
        len(ez_3d) == 0
        and len(chiral_3d) == 1
        and chiral_3d.get(expected_center_idx) == expected_label
    )


def embed_and_extract_cohort_c_exact(
    mol_nh: Chem.Mol,
    flat_smi: str,
    expected_label: str,
    expected_center_idx: int,
    seed_namespace: str,
) -> Tuple[Optional[Dict[str, np.ndarray]], Optional[Chem.Mol], Optional[List[int]], str]:
    """Generate K_CONF distinct converged MMFF94 conformers for Cohort C and revalidate 3D CIP via rdCIPLabeler."""
    mol_h = Chem.AddHs(mol_nh)
    mol_h.RemoveAllConformers()
    if len(list(mol_h.GetAtomWithIdx(expected_center_idx).GetNeighbors())) != 4:
        return None, None, None, "non_4coord_center"
    if not AllChem.MMFFHasAllMoleculeParams(mol_h):
        return None, None, None, "no_mmff_params"

    mol_out = Chem.Mol(mol_h)
    mol_out.RemoveAllConformers()
    conf_ids: List[int] = []

    for k in range(K_CONF):
        ok_k = False
        for attempt in range(MAX_EMBED_ATTEMPTS):
            m_tmp = Chem.Mol(mol_h)
            seed = _seed_u31(f"{seed_namespace}|{flat_smi}|k={k}|a={attempt}")
            params = AllChem.ETKDGv3()
            params.randomSeed = seed
            params.useRandomCoords = attempt >= 6
            params.numThreads = 1
            cid = AllChem.EmbedMolecule(m_tmp, params)
            if cid < 0:
                continue
            try:
                rc = AllChem.MMFFOptimizeMolecule(m_tmp, confId=cid, maxIters=MMFF_MAX_ITERS)
            except Exception:
                rc = -1
            if rc != 0:
                continue
            if not _validate_conformer_cohort_c_exact(m_tmp, cid, expected_label, expected_center_idx):
                continue
            new_cid = mol_out.AddConformer(m_tmp.GetConformer(cid), assignId=True)
            conf_ids.append(int(new_cid))
            ok_k = True
            break
        if not ok_k:
            return None, None, None, f"embed_or_validate_fail_k{k}"

    if len(set(conf_ids)) != K_CONF:
        return None, None, None, "duplicate_conf_id"

    feats_raw = extract_m3d23_molecule_features(mol_out, conf_ids)
    feats: Dict[str, np.ndarray] = {}
    for k_arr, val in feats_raw.items():
        if isinstance(val, np.ndarray):
            arr = val
        elif isinstance(val, bool):
            arr = np.array([1 if val else 0], dtype=np.int32)
        elif isinstance(val, int):
            arr = np.array([val], dtype=np.int32)
        else:
            arr = np.array([float(val)], dtype=np.float64)
        if np.issubdtype(arr.dtype, np.floating) and not np.all(np.isfinite(arr)):
            return None, None, None, f"nonfinite_{k_arr}"
        feats[k_arr] = arr
    feats["_min_conf_d3_diff"] = np.array([_conformer_min_d3_diff(mol_out, conf_ids)], dtype=np.float64)
    return feats, mol_out, conf_ids, "ok"


def verify_speak3d_sources() -> Tuple[dict, dict]:
    sources = json.loads(SOURCES_PATH.read_text(encoding="utf-8"))
    amend = json.loads(AMEND_SOURCES_PATH.read_text(encoding="utf-8"))
    require(amend.get("amendment_id") == "M3D-25-AMEND-V1", f"Unexpected amendment_id: {amend.get('amendment_id')}")
    require(
        amend.get("commit_1b_sources_sha256") == digest(SOURCES_PATH),
        "Amendment commit_1b_sources_sha256 mismatch vs speak3d_sources.json",
    )
    for rel, exp in sources["commit_1a_and_screen_pins"].items():
        require(digest(ROOT / rel) == exp, f"Commit 1a/screen pin mismatch: {rel}")
    for rel, exp in sources["lean_pins"].items():
        require(digest(ROOT / rel) == exp, f"Lean pin mismatch: {rel}")
    for rel, exp in sources["prior_exclusion_pins"].items():
        require(digest(ROOT / rel) == exp, f"Prior exclusion pin mismatch: {rel}")

    pin = amend["m2d_l18_l19b_exclusion_pin"]
    require(digest(ROOT / pin["archive_relpath"]) == pin["archive_sha256"], "M2D L18/L19B exclusion archive SHA mismatch")
    require(digest(ROOT / pin["l18_bundle_lock_relpath"]) == pin["l18_bundle_lock_sha256"], "M2D-L18 bundle_lock SHA mismatch")
    require(digest(ROOT / pin["l19b_bundle_lock_relpath"]) == pin["l19b_bundle_lock_sha256"], "M2D-L19B bundle_lock SHA mismatch")
    l18_lock = json.loads((ROOT / pin["l18_bundle_lock_relpath"]).read_text(encoding="utf-8"))
    l19b_lock = json.loads((ROOT / pin["l19b_bundle_lock_relpath"]).read_text(encoding="utf-8"))
    require(l18_lock["broader_cohort_sha256"] == pin["l18_broader_cohort_sha256"], "L18 broader_cohort SHA pin mismatch")
    require(l19b_lock["l19_fresh_cohort_sha256"] == pin["l19b_fresh_cohort_sha256"], "L19B fresh_cohort SHA pin mismatch")
    return sources, amend


def build_speak3d_exclusion_universe(
    amend: dict,
    workers: int = 8,
    l18_raw_path: Optional[Path] = None,
    l19b_raw_path: Optional[Path] = None,
) -> Dict[str, object]:
    """Extend M3D-24's full historical + dev-shard exclusion universe with ALL M3D-24 & M2D-L18/L19B molecules."""
    ms_sources = json.loads((HERE / "multisite_sources.json").read_text(encoding="utf-8"))
    excl = build_multisite_exclusion_universe(ms_sources, workers=workers)

    excl_ik14 = set(excl["ik14"])
    excl_flat = set(excl["flat_smi"])
    excl_mr = set(excl["multiring"])
    prior_flat_list = sorted(excl_flat)
    prior_flat_set = set(prior_flat_list)

    # 1. Add ALL retained molecules from M3D-24 (multisite01/cohort_lock.json -> manifests)
    ms_lock = json.loads(MULTISITE_LOCK_PATH.read_text(encoding="utf-8"))
    n_ms_added = 0
    for recs in ms_lock.get("manifests", {}).values():
        for rec in recs:
            fs = rec.get("flat_smi", "")
            if fs and fs not in prior_flat_set:
                prior_flat_set.add(fs)
                prior_flat_list.append(fs)
                excl_flat.add(fs)
                m = Chem.MolFromSmiles(fs)
                if m is not None:
                    ik = Chem.MolToInchiKey(m)[:14]
                    if ik:
                        excl_ik14.add(ik)
                    std = _standardize_parent_ik14(m)
                    if std:
                        excl_ik14.add(std)
                    mr = _multiring_murcko(m)
                    if mr:
                        excl_mr.add(mr)
                n_ms_added += 1
            ik_rec = rec.get("ik14", "")
            if ik_rec:
                excl_ik14.add(ik_rec)

    # 2. Add ALL 6,300 M2D-L18 + 1,800 M2D-L19B retained molecules (resolves R1 P0-1!)
    pin = amend["m2d_l18_l19b_exclusion_pin"]
    m2d_arc = json.loads(gzip.decompress((ROOT / pin["archive_relpath"]).read_bytes()).decode("utf-8"))
    require(
        m2d_arc["l18_broader_cohort_sha256"] == pin["l18_broader_cohort_sha256"]
        and m2d_arc["l19b_fresh_cohort_sha256"] == pin["l19b_fresh_cohort_sha256"]
        and int(m2d_arc["n_total_records"]) == int(pin["n_total_records"])
        and len(m2d_arc["flat_smis"]) == int(pin["n_unique_flat_smi"]),
        "M2D L18/L19B exclusion archive metadata mismatch",
    )

    # Optional direct cross-verification if raw external L18/L19B JSON archives are supplied
    if l18_raw_path is not None:
        require(digest(l18_raw_path) == pin["l18_broader_cohort_sha256"], "Raw L18 cohort SHA mismatch")
    if l19b_raw_path is not None:
        require(digest(l19b_raw_path) == pin["l19b_fresh_cohort_sha256"], "Raw L19B cohort SHA mismatch")

    n_m2d_flat_added = 0
    for fs in m2d_arc["flat_smis"]:
        if fs and fs not in prior_flat_set:
            prior_flat_set.add(fs)
            prior_flat_list.append(fs)
            excl_flat.add(fs)
            n_m2d_flat_added += 1
    excl_ik14.update(m2d_arc["ik14s"])
    excl_mr.update(m2d_arc["multirings"])

    print(
        f"[excl] Rebuilding stereo-blind ECFP4 reference over {len(prior_flat_list)} prior/spent molecules "
        f"(+{n_ms_added} M3D-24, +{n_m2d_flat_added} M2D-L18/L19B; {len(excl_ik14)} ik14, {len(excl_mr)} multiring)...",
        flush=True,
    )
    ecfp4_fps, ecfp4_gen = compile_ecfp4_fps(prior_flat_list)
    return {
        "excl_ik14": excl_ik14,
        "excl_flat": excl_flat,
        "excl_mr": excl_mr,
        "ecfp4_fps": ecfp4_fps,
        "ecfp4_gen": ecfp4_gen,
        "n_prior_flat": len(prior_flat_list),
        "n_excl_ik14": len(excl_ik14),
        "n_excl_mr": len(excl_mr),
        "n_m3d24_added": n_ms_added,
        "n_m2d_l18_l19b_added": n_m2d_flat_added,
        "m2d_l18_l19b_archive_sha256": pin["archive_sha256"],
    }


def _scan_smiles_chunk_speak3d(
    rows: Sequence[Tuple[Optional[str], Optional[str]]],
) -> List[Tuple[str, str, str, dict, str, str, str, str, str]]:
    """Classify single-site A (zero nonaromatic rings, rdCIP verified), B_single, and
    exact 4-coordinate single-potential-stereo rdCIPLabeler Cohort C candidates."""
    out = []
    for smi, inc in rows:
        if not isinstance(smi, str) or not smi:
            continue
        if "." in smi or "+" in smi or "-]" in smi or len(smi) < 5 or len(smi) > 160:
            continue
        if ("@" not in smi) and ("/" not in smi) and ("\\" not in smi):
            continue

        cohort = None
        label = None
        iso_smi = None
        meta: dict = {}
        mol = None

        cls = classify_smiles_m3d23(smi)
        if cls is not None:
            c0, l0, s0, m0 = cls
            if c0 == "A":
                mol = Chem.MolFromSmiles(s0)
                if mol is None or _has_any_nonaromatic_ring(mol):
                    continue
                # Cross-check exact rdCIPLabeler E/Z agreement on Cohort A
                _, ez_map = assign_exact_cip(mol)
                if len(ez_map) != 1 or next(iter(ez_map.values())) != l0:
                    continue
                cohort, label, iso_smi, meta = c0, l0, s0, m0
            elif c0 == "B_single":
                mol = Chem.MolFromSmiles(s0)
                if mol is None:
                    continue
                cohort, label, iso_smi, meta = c0, l0, s0, m0
            elif c0 == "C":
                mol = Chem.MolFromSmiles(s0)
                if mol is None:
                    continue
                c_ex = classify_cohort_c_exact(mol)
                if c_ex is None:
                    continue
                label, iso_smi, meta = c_ex
                cohort = "C"
            else:
                continue
        else:
            # Also catch genuine 4-coordinate single-stereocenter rdCIPLabeler molecules missed by legacy FindMolChiralCenters
            if "@" in smi and "/" not in smi and "\\" not in smi:
                mol = Chem.MolFromSmiles(smi)
                if mol is None:
                    continue
                c_ex = classify_cohort_c_exact(mol)
                if c_ex is None:
                    continue
                label, iso_smi, meta = c_ex
                cohort = "C"
            else:
                continue

        mol_flat = _strip_stereo(mol)
        flat_smi = Chem.MolToSmiles(mol_flat, isomericSmiles=False, canonical=True)
        try:
            ik14_rd = Chem.MolToInchiKey(mol_flat)[:14]
        except Exception:
            continue
        if len(ik14_rd) < 14:
            continue
        std_ik14 = _standardize_parent_ik14(mol_flat) or ""
        ik14_inc = ""
        if isinstance(inc, str) and inc.startswith("InChI="):
            try:
                ik_i = Chem.InchiToInchiKey(inc)
                if ik_i and len(ik_i) >= 14:
                    ik14_inc = ik_i[:14]
            except Exception:
                pass
        mr = _multiring_murcko(mol_flat) or ""
        out.append((cohort, label, iso_smi, meta, flat_smi, ik14_rd, std_ik14, ik14_inc, mr))
    return out


def scan_single_site_shards(amend: dict, excl: dict, workers: int = 8) -> dict:
    excl_ik14 = excl["excl_ik14"]
    excl_flat = excl["excl_flat"]
    excl_mr = excl["excl_mr"]
    ecfp4_fps = excl["ecfp4_fps"]
    ecfp4_gen = excl["ecfp4_gen"]

    pool_A: Dict[str, dict] = {}
    pool_B: Dict[str, dict] = {}
    pool_C: Dict[str, dict] = {}
    excl_hits: Counter = Counter()
    scanned_shards: List[dict] = []
    total_rows = 0

    with ProcessPoolExecutor(max_workers=workers) as ex:
        for sname, exp_sha in sorted(amend["evaluation_shards_single_site_untouched"].items()):
            lp = Path(
                hf_hub_download(
                    repo_id=amend["dataset"],
                    filename=f"data/{sname}",
                    repo_type="dataset",
                    revision=amend["revision"],
                )
            )
            act_sha = digest(lp)
            require(act_sha == exp_sha, f"Shard SHA-256 mismatch on {sname}: {act_sha} != {exp_sha}")
            tbl = pq.read_table(lp, columns=["SMILES", "inchi"])
            smis = tbl.column("SMILES").to_pylist()
            inchis = tbl.column("inchi").to_pylist()
            n_rows = len(smis)
            total_rows += n_rows
            ch_sz = max(10000, (n_rows + workers * 8 - 1) // (workers * 8))
            chunks = [list(zip(smis[i : i + ch_sz], inchis[i : i + ch_sz])) for i in range(0, n_rows, ch_sz)]
            for res in ex.map(_scan_smiles_chunk_speak3d, chunks):
                for cohort, label, iso_smi, meta, flat_smi, ik14_rd, std_ik14, ik14_inc, mr in res:
                    if flat_smi in excl_flat:
                        excl_hits["flat_smi"] += 1
                        continue
                    if ik14_rd in excl_ik14 or (ik14_inc and ik14_inc in excl_ik14):
                        excl_hits["ik14"] += 1
                        continue
                    if std_ik14 and std_ik14 in excl_ik14:
                        excl_hits["std_ik14"] += 1
                        continue
                    if mr and mr in excl_mr:
                        excl_hits["multiring"] += 1
                        continue

                    pool = pool_A if cohort == "A" else (pool_B if cohort == "B_single" else pool_C)
                    rec = pool.get(flat_smi)
                    if rec is None:
                        rec = {"labels": defaultdict(set), "meta": meta, "ik14": ik14_rd, "std_ik14": std_ik14, "mr": mr}
                        pool[flat_smi] = rec
                    rec["labels"][label].add(iso_smi)

            n_A = sum(1 for r in pool_A.values() if "E" in r["labels"] and "Z" in r["labels"])
            b_cells = Counter(
                (r["meta"]["ring_size"], r["meta"]["ring_dist"])
                for r in pool_B.values()
                if "cis" in r["labels"] and "trans" in r["labels"]
            )
            min_b = min(b_cells.get(c, 0) for c in B_CELLS)
            n_C = sum(1 for r in pool_C.values() if "R" in r["labels"] and "S" in r["labels"])
            scanned_shards.append({
                "shard": sname,
                "sha256": act_sha,
                "n_rows": n_rows,
                "cum_A_pairs_pre_ecfp": n_A,
                "cum_B_pairs_pre_ecfp": sum(b_cells.values()),
                "cum_B_min_cell_pre_ecfp": min_b,
                "cum_C_pairs_pre_ecfp": n_C,
            })
            if len(scanned_shards) % 5 == 0 or len(scanned_shards) == len(amend["evaluation_shards_single_site_untouched"]):
                print(
                    f"[scan {len(scanned_shards):02d}/39] {sname}: pre-ECFP A_p={n_A} | "
                    f"B_p={sum(b_cells.values())} (min_cell={min_b}, {dict(sorted(b_cells.items()))}) | C_p={n_C}",
                    flush=True,
                )

    def _filter_pairs_ecfp(pool: Dict[str, dict], l0: str, l1: str) -> Dict[str, dict]:
        kept: Dict[str, dict] = {}
        for fs, rec in pool.items():
            if l0 in rec["labels"] and l1 in rec["labels"]:
                if max_ecfp4_against_ref(fs, ecfp4_fps, ecfp4_gen) < 0.40:
                    kept[fs] = rec
                else:
                    excl_hits["historical_ecfp4_ge_040"] += 1
        return kept

    print(
        f"[excl] Applying exact ECFP4 < 0.40 filter against all {excl['n_prior_flat']} prior/spent molecules on candidate pairs...",
        flush=True,
    )
    pool_A_kept = _filter_pairs_ecfp(pool_A, "E", "Z")
    pool_B_kept = _filter_pairs_ecfp(pool_B, "cis", "trans")
    pool_C_kept = _filter_pairs_ecfp(pool_C, "R", "S")
    b_kept_cells = Counter((r["meta"]["ring_size"], r["meta"]["ring_dist"]) for r in pool_B_kept.values())
    print(
        f"[excl] Post-ECFP4 pair pools: A={len(pool_A_kept)}, B={len(pool_B_kept)} ({dict(sorted(b_kept_cells.items()))}), "
        f"C={len(pool_C_kept)}, ecfp4_pair_rej={excl_hits['historical_ecfp4_ge_040']}",
        flush=True,
    )
    return {
        "pool_A": pool_A_kept,
        "pool_B": pool_B_kept,
        "pool_C": pool_C_kept,
        "scanned_shards": scanned_shards,
        "total_rows_scanned": total_rows,
        "excluded_hits": dict(excl_hits),
    }


def _normalize_feats(f_raw: dict) -> Dict[str, np.ndarray]:
    """Normalize feature dict from embed_and_extract_m3d23 or extract_m3d23_molecule_features."""
    if "Blind_2D" in f_raw and isinstance(f_raw["Blind_2D"], dict):
        b2 = f_raw["Blind_2D"]
        b2_mo = np.asarray(b2["mo"], dtype=np.float64).ravel()
        b2_ph = np.asarray(b2["ph"], dtype=np.float64).ravel()
    else:
        b2_mo = np.asarray(f_raw["Blind_2D_mo"], dtype=np.float64).ravel()
        b2_ph = np.asarray(f_raw["Blind_2D_ph"], dtype=np.float64).ravel()
    desc = np.asarray(f_raw["desc_15d"], dtype=np.float64).ravel()
    out: Dict[str, np.ndarray] = {
        "Blind_2D": np.concatenate([b2_mo, b2_ph, desc], axis=0),
        "desc_15d": desc,
    }
    for k in (
        "R3D_EffRes",
        "Spec3D_BurgHeat",
        "Shape3D_Fold",
        "Metric3D_2D_Ratio",
        "NormalBundle_Resolvent",
        "local_plane_angle_baseline",
        "Chiral3D_Clifford",
    ):
        out[k] = np.asarray(f_raw[k], dtype=np.float64).ravel()
    return out


def _embed_pair_worker(job: dict) -> Optional[dict]:
    """Embed (neg, pos) partners with independent label-independent seed streams + exact mirror for C."""
    cohort = job["cohort"]
    flat_smi = job["flat_smi"]
    neg_smi = job["neg_smi"]
    pos_smi = job["pos_smi"]
    neg_lbl = job["neg_lbl"]
    pos_lbl = job["pos_lbl"]

    aligned = align_partner_mols(pos_smi, neg_smi)
    if aligned is None:
        return None
    m_pos, m_neg = aligned

    ns_neg = f"M3D-25/conf/iso|{_sha256_str(neg_smi)[:16]}"
    ns_pos = f"M3D-25/conf/iso|{_sha256_str(pos_smi)[:16]}"

    if cohort == "C":
        # Verify exact aligned rdCIPLabeler stereocenter index and opposite (S, R) labels BEFORE embedding!
        c_pos_map, ez_p = assign_exact_cip(m_pos)
        c_neg_map, ez_n = assign_exact_cip(m_neg)
        if len(ez_p) != 0 or len(ez_n) != 0 or len(c_pos_map) != 1 or len(c_neg_map) != 1:
            return None
        center_idx = next(iter(c_pos_map.keys()))
        if center_idx not in c_neg_map or c_pos_map[center_idx] != pos_lbl or c_neg_map[center_idx] != neg_lbl:
            return None
        f_neg_raw, mol_neg_h, cids_neg, _ = embed_and_extract_cohort_c_exact(m_neg, flat_smi, neg_lbl, center_idx, ns_neg)
        if f_neg_raw is None or mol_neg_h is None or cids_neg is None:
            return None
        f_pos_raw, mol_pos_h, cids_pos, _ = embed_and_extract_cohort_c_exact(m_pos, flat_smi, pos_lbl, center_idx, ns_pos)
        if f_pos_raw is None or mol_pos_h is None or cids_pos is None:
            return None
    else:
        center_idx = -1
        f_neg_raw, mol_neg_h, cids_neg, _ = embed_and_extract_m3d23(m_neg, flat_smi, cohort, neg_lbl, seed_namespace=ns_neg)
        if f_neg_raw is None or mol_neg_h is None or cids_neg is None:
            return None
        f_pos_raw, mol_pos_h, cids_pos, _ = embed_and_extract_m3d23(m_pos, flat_smi, cohort, pos_lbl, seed_namespace=ns_pos)
        if f_pos_raw is None or mol_pos_h is None or cids_pos is None:
            return None

    f_neg = _normalize_feats(f_neg_raw)
    f_pos = _normalize_feats(f_pos_raw)

    # Exact spatial reflection of S (neg) conformer for C exact-mirror audit (zero re-optimization!)
    f_mir_pos = None
    mirror_audit = None
    if cohort == "C":
        mol_mir = _reflect_mol_x(mol_neg_h, cids_neg)
        # Revalidate via rdCIPLabeler that EVERY reflected conformer flips strictly to pos_lbl ('R')!
        for cid in cids_neg:
            if not _validate_conformer_cohort_c_exact(mol_mir, cid, pos_lbl, center_idx):
                return None
        f_mir_raw = extract_m3d23_molecule_features(mol_mir, cids_neg)
        f_mir_pos = _normalize_feats(f_mir_raw)
        e3_keys = ("Blind_2D", "R3D_EffRes", "Spec3D_BurgHeat", "Shape3D_Fold", "Metric3D_2D_Ratio")
        max_e3 = max(float(np.max(np.abs(f_mir_pos[k] - f_neg[k]))) for k in e3_keys)
        max_odd = float(np.max(np.abs(f_mir_pos["Chiral3D_Clifford"] + f_neg["Chiral3D_Clifford"])))
        if max_e3 > 1e-12 or max_odd > 1e-12:
            return None
        mirror_audit = {"max_e3_diff": max_e3, "max_odd_resid": max_odd}

    # Verify exact 2D blindness between stereoisomer partners
    b2d_diff = float(np.max(np.abs(f_pos["Blind_2D"] - f_neg["Blind_2D"])))
    if b2d_diff > 1e-12:
        return None

    return {
        "job": job,
        "f_neg": f_neg,
        "f_pos": f_pos,
        "f_mir_pos": f_mir_pos,
        "mirror_audit": mirror_audit,
        "b2d_diff": b2d_diff,
    }


def _select_independent_component_pairs(
    candidates: List[dict],
    target_ladder: Sequence[int],
    used_fps: List,
    fp_gen,
    salt: str,
    workers: int,
) -> List[dict]:
    """Deterministically order candidates, embed, and accept ONLY strictly independent ECFP4 < 0.40 components."""
    max_target = max(target_ladder)
    ordered = sorted(candidates, key=lambda c: _sha256_str(f"{salt}|{c['flat_smi']}"))
    accepted: List[dict] = []
    used_ik14: set = set()
    used_mr: set = set()

    shortlist: List[dict] = []
    shortlist_fps = list(used_fps)
    for c in ordered:
        if len(shortlist) >= int(max_target * 1.45) + 24:
            break
        if c["ik14"] in used_ik14 or (c["std_ik14"] and c["std_ik14"] in used_ik14):
            continue
        if c["mr"] and c["mr"] in used_mr:
            continue
        m = Chem.MolFromSmiles(c["flat_smi"])
        if m is None:
            continue
        fp = fp_gen.GetFingerprint(m)
        if shortlist_fps and max(DataStructs.BulkTanimotoSimilarity(fp, shortlist_fps)) >= 0.40:
            continue
        shortlist.append(c)
        shortlist_fps.append(fp)
        used_ik14.add(c["ik14"])
        if c["std_ik14"]:
            used_ik14.add(c["std_ik14"])
        if c["mr"]:
            used_mr.add(c["mr"])

    with ProcessPoolExecutor(max_workers=workers) as ex:
        for res in ex.map(_embed_pair_worker, shortlist):
            if res is None:
                continue
            accepted.append(res)
            if len(accepted) >= max_target:
                break

    chosen_n = next((t for t in sorted(target_ladder, reverse=True) if len(accepted) >= t), None)
    require(chosen_n is not None, f"Shortfall for {salt}: got {len(accepted)} < min({target_ladder}) (shortlist={len(shortlist)})")
    final_acc = accepted[:chosen_n]
    for res in final_acc:
        m = Chem.MolFromSmiles(res["job"]["flat_smi"])
        used_fps.append(fp_gen.GetFingerprint(m))
    return final_acc


def _pack_split_arrays(records: Sequence[dict], prefix: str, *, include_mirror: bool = False) -> Dict[str, np.ndarray]:
    """Pack pair records in interleaved [neg_0, pos_0, neg_1, pos_1, ...] molecule order (len = 2*N)."""
    ch_keys = (
        "Blind_2D",
        "R3D_EffRes",
        "Spec3D_BurgHeat",
        "Shape3D_Fold",
        "Metric3D_2D_Ratio",
        "NormalBundle_Resolvent",
        "local_plane_angle_baseline",
        "Chiral3D_Clifford",
        "desc_15d",
    )
    n_p = len(records)
    out: Dict[str, np.ndarray] = {}
    for k in ch_keys:
        rows = []
        for r in records:
            rows.append(np.asarray(r["f_neg"][k], dtype=np.float64).ravel())
            rows.append(np.asarray(r["f_pos"][k], dtype=np.float64).ravel())
        out[f"{prefix}__{k}"] = np.stack(rows, axis=0)

    out[f"{prefix}__Global_Spec3D"] = np.concatenate(
        [out[f"{prefix}__R3D_EffRes"], out[f"{prefix}__Spec3D_BurgHeat"], out[f"{prefix}__Shape3D_Fold"]],
        axis=1,
    )
    out[f"{prefix}__y"] = np.tile(np.array([-1.0, 1.0], dtype=np.float64), n_p)
    out[f"{prefix}__pair_idx"] = np.repeat(np.arange(n_p, dtype=np.int32), 2)
    out[f"{prefix}__comp_id"] = np.arange(n_p, dtype=np.int32)

    if include_mirror:
        for k in ch_keys:
            rows_m = []
            for r in records:
                rows_m.append(np.asarray(r["f_neg"][k], dtype=np.float64).ravel())
                rows_m.append(np.asarray(r["f_mir_pos"][k], dtype=np.float64).ravel())
            out[f"{prefix}_mirror__{k}"] = np.stack(rows_m, axis=0)
        out[f"{prefix}_mirror__Global_Spec3D"] = np.concatenate(
            [
                out[f"{prefix}_mirror__R3D_EffRes"],
                out[f"{prefix}_mirror__Spec3D_BurgHeat"],
                out[f"{prefix}_mirror__Shape3D_Fold"],
            ],
            axis=1,
        )
    return out


def build_cohorts(
    workers: int = 8,
    l18_raw_path: Optional[Path] = None,
    l19b_raw_path: Optional[Path] = None,
) -> None:
    sources, amend = verify_speak3d_sources()
    excl = build_speak3d_exclusion_universe(
        amend, workers=workers, l18_raw_path=l18_raw_path, l19b_raw_path=l19b_raw_path
    )
    scan = scan_single_site_shards(amend, excl, workers=workers)

    fp_gen = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048, includeChirality=False)
    global_used_fps: List = []

    # 1. Build B_test FIRST (scarce balanced cells: 36/cell across 5 cells = 180 pairs)
    b_by_cell: Dict[Tuple[int, int], List[dict]] = {c: [] for c in B_CELLS}
    for fs, rec in scan["pool_B"].items():
        if "cis" in rec["labels"] and "trans" in rec["labels"]:
            cell = (int(rec["meta"]["ring_size"]), int(rec["meta"]["ring_dist"]))
            if cell in b_by_cell:
                b_by_cell[cell].append({
                    "cohort": "B_single",
                    "flat_smi": fs,
                    "neg_smi": _pick_canonical_iso(rec["labels"]["cis"], f"M3D-25/B/cis|{fs}"),
                    "pos_smi": _pick_canonical_iso(rec["labels"]["trans"], f"M3D-25/B/trans|{fs}"),
                    "neg_lbl": "cis",
                    "pos_lbl": "trans",
                    "ik14": rec["ik14"],
                    "std_ik14": rec["std_ik14"],
                    "mr": rec["mr"],
                    "meta": rec["meta"],
                })

    b_cell_selected: Dict[Tuple[int, int], List[dict]] = {}
    b_cells_ordered = sorted(B_CELLS, key=lambda c: (len(b_by_cell[c]), c))
    for cell in b_cells_ordered:
        print(f"[embed] Building B_test cell {cell} (ladder={TARGET_B_PER_CELL_LADDER}, pool={len(b_by_cell[cell])})...", flush=True)
        b_cell_selected[cell] = _select_independent_component_pairs(
            b_by_cell[cell], TARGET_B_PER_CELL_LADDER, global_used_fps, fp_gen, f"M3D-25/B_test/{cell}", workers
        )

    b_per_cell = min(len(v) for v in b_cell_selected.values())
    b_per_cell = next((t for t in TARGET_B_PER_CELL_LADDER if b_per_cell >= t), None)
    require(b_per_cell is not None, f"B_test balanced cell shortfall: {[len(v) for v in b_cell_selected.values()]}")
    n_tiles_b = (b_per_cell * 5) // 30
    require(b_per_cell % n_tiles_b == 0, f"b_per_cell={b_per_cell} not divisible by n_tiles_b={n_tiles_b}")
    per_tile = b_per_cell // n_tiles_b
    b_test_recs: List[dict] = []
    for tile_i in range(n_tiles_b):
        for cell in B_CELLS:
            b_test_recs.extend(b_cell_selected[cell][tile_i * per_tile : (tile_i + 1) * per_tile])
    print(f"[embed] Sealed balanced B_test: {len(b_test_recs)} pairs ({b_per_cell}/cell, {n_tiles_b} x 60-mol tiles)", flush=True)

    # 2. Build A_cal (strictly ZERO nonaromatic rings!)
    a_cands = [
        {
            "cohort": "A",
            "flat_smi": fs,
            "neg_smi": _pick_canonical_iso(rec["labels"]["Z"], f"M3D-25/A/Z|{fs}"),
            "pos_smi": _pick_canonical_iso(rec["labels"]["E"], f"M3D-25/A/E|{fs}"),
            "neg_lbl": "Z",
            "pos_lbl": "E",
            "ik14": rec["ik14"],
            "std_ik14": rec["std_ik14"],
            "mr": rec["mr"],
            "meta": rec["meta"],
        }
        for fs, rec in scan["pool_A"].items()
        if "E" in rec["labels"] and "Z" in rec["labels"]
    ]
    print(f"[embed] Building A_cal (ladder={TARGET_A_CAL_LADDER}, pool={len(a_cands)}, zero saturated rings)...", flush=True)
    a_cal_recs = _select_independent_component_pairs(
        a_cands, TARGET_A_CAL_LADDER, global_used_fps, fp_gen, "M3D-25/A_cal", workers
    )

    # 3. Build C_cal (120) & C_test (180) with exact rdCIPLabeler + 4-coord + single-potential-stereo!
    c_cands = [
        {
            "cohort": "C",
            "flat_smi": fs,
            "neg_smi": _pick_canonical_iso(rec["labels"]["S"], f"M3D-25/C/S|{fs}"),
            "pos_smi": _pick_canonical_iso(rec["labels"]["R"], f"M3D-25/C/R|{fs}"),
            "neg_lbl": "S",
            "pos_lbl": "R",
            "ik14": rec["ik14"],
            "std_ik14": rec["std_ik14"],
            "mr": rec["mr"],
            "meta": rec["meta"],
        }
        for fs, rec in scan["pool_C"].items()
        if "R" in rec["labels"] and "S" in rec["labels"]
    ]
    print(f"[embed] Building C_cal (target={TARGET_C_CAL}) & C_test (target={TARGET_C_TEST}, pool={len(c_cands)})...", flush=True)
    c_all_recs = _select_independent_component_pairs(
        c_cands, (TARGET_C_CAL + TARGET_C_TEST,), global_used_fps, fp_gen, "M3D-25/C_all", workers
    )
    c_cal_recs = c_all_recs[:TARGET_C_CAL]
    c_test_recs = c_all_recs[TARGET_C_CAL:]

    # Hard global pairwise & historical ECFP4 < 0.40 verification across ALL retained pairs!
    all_splits = {"A_cal": a_cal_recs, "B_test": b_test_recs, "C_cal": c_cal_recs, "C_test": c_test_recs}
    all_smis = [r["job"]["flat_smi"] for sp in all_splits.values() for r in sp]
    n_tot_pairs = sum(len(sp) for sp in all_splits.values())
    require(len(all_smis) == n_tot_pairs and len(set(all_smis)) == n_tot_pairs, "Duplicate flat_smi across M3D-25 splits!")
    all_fps = [fp_gen.GetFingerprint(Chem.MolFromSmiles(s)) for s in all_smis]
    max_pair_ecfp4 = 0.0
    for i in range(len(all_fps)):
        if i + 1 < len(all_fps):
            sims = DataStructs.BulkTanimotoSimilarity(all_fps[i], all_fps[i + 1 :])
            if sims:
                m_s = float(max(sims))
                if m_s > max_pair_ecfp4:
                    max_pair_ecfp4 = m_s
    require(max_pair_ecfp4 < 0.40, f"Global pairwise ECFP4 >= 0.40 violated: {max_pair_ecfp4}")

    max_hist_ecfp4 = max(max_ecfp4_against_ref(s, excl["ecfp4_fps"], excl["ecfp4_gen"]) for s in all_smis)
    require(max_hist_ecfp4 < 0.40, f"Historical ECFP4 >= 0.40 violated: {max_hist_ecfp4}")

    # Verify ZERO nonaromatic rings in A_cal!
    for r in a_cal_recs:
        for s in (r["job"]["neg_smi"], r["job"]["pos_smi"]):
            require(not _has_any_nonaromatic_ring(Chem.MolFromSmiles(s)), f"Nonaromatic ring found in A_cal: {s}")

    # Verify 100% exact rdCIPLabeler + 4-coord + single-potential-stereo on C_cal & C_test!
    for sp_c in (c_cal_recs, c_test_recs):
        for r in sp_c:
            c_n = classify_cohort_c_exact(Chem.MolFromSmiles(r["job"]["neg_smi"]))
            c_p = classify_cohort_c_exact(Chem.MolFromSmiles(r["job"]["pos_smi"]))
            require(c_n is not None and c_n[0] == "S", f"Cohort C neg rdCIP failed: {r['job']['neg_smi']}")
            require(c_p is not None and c_p[0] == "R", f"Cohort C pos rdCIP failed: {r['job']['pos_smi']}")

    # Pack NPZ bundle
    bundle: Dict[str, np.ndarray] = {}
    bundle.update(_pack_split_arrays(a_cal_recs, "A_cal"))
    bundle.update(_pack_split_arrays(b_test_recs, "B_test"))
    bundle.update(_pack_split_arrays(c_cal_recs, "C_cal"))
    bundle.update(_pack_split_arrays(c_test_recs, "C_test", include_mirror=True))

    cell_to_id = {c: i for i, c in enumerate(B_CELLS)}
    bundle["B_test__cell_id"] = np.array(
        [cell_to_id[(int(r["job"]["meta"]["ring_size"]), int(r["job"]["meta"]["ring_dist"]))] for r in b_test_recs],
        dtype=np.int32,
    )
    bundle["B_test__is_heterocycle"] = np.array(
        [bool(r["job"]["meta"]["is_heterocycle"]) for r in b_test_recs], dtype=bool
    )
    bundle["B_test__has_spectator"] = np.array(
        [bool(r["job"]["meta"]["has_spectator"]) for r in b_test_recs], dtype=bool
    )

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    bundle_path = OUT_DIR / "cohort_bundle.npz"
    np.savez_compressed(bundle_path, **bundle)
    bundle_sha = digest(bundle_path)

    max_b2d_diff = max(r["b2d_diff"] for sp in all_splits.values() for r in sp)
    max_mir_e3 = max(r["mirror_audit"]["max_e3_diff"] for r in c_test_recs)
    max_mir_odd = max(r["mirror_audit"]["max_odd_resid"] for r in c_test_recs)

    lock_doc = {
        "study_id": "M3D-25",
        "run_id": "speak3d01",
        "amendment_id": amend["amendment_id"],
        "sources_sha256": digest(SOURCES_PATH),
        "amendment_sources_sha256": digest(AMEND_SOURCES_PATH),
        "cohort_bundle_sha256": bundle_sha,
        "exclusion_summary": {
            "n_prior_flat": excl["n_prior_flat"],
            "n_excl_ik14": excl["n_excl_ik14"],
            "n_excl_mr": excl["n_excl_mr"],
            "n_m3d24_added": excl["n_m3d24_added"],
            "n_m2d_l18_l19b_added": excl["n_m2d_l18_l19b_added"],
            "m2d_l18_l19b_archive_sha256": excl["m2d_l18_l19b_archive_sha256"],
            "excluded_hits": scan["excluded_hits"],
        },
        "scanned_shards": scan["scanned_shards"],
        "total_rows_scanned": scan["total_rows_scanned"],
        "global_max_pairwise_ecfp4": max_pair_ecfp4,
        "global_max_historical_ecfp4": max_hist_ecfp4,
        "a_cal_zero_nonaromatic_rings_verified": True,
        "cohort_c_exact_rdcip_4coord_single_stereo_verified": True,
        "symmetry_audit": {
            "max_partner_blind2d_diff": max_b2d_diff,
            "max_c_test_mirror_e3_diff": max_mir_e3,
            "max_c_test_mirror_chiral_odd_resid": max_mir_odd,
        },
        "b_test_cell_counts": {
            f"r{rs}_d{rd}": int(sum(1 for r in b_test_recs if (r["job"]["meta"]["ring_size"], r["job"]["meta"]["ring_dist"]) == (rs, rd)))
            for rs, rd in B_CELLS
        },
        "b_test_n_heterocycle": int(bundle["B_test__is_heterocycle"].sum()),
        "b_test_n_spectator": int(bundle["B_test__has_spectator"].sum()),
        "splits": {
            sp_name: {
                "n_pairs": len(recs),
                "n_mols": 2 * len(recs),
                "n_comp": len(recs),
                "flat_smi_sha256": _sorted_keys_sha([r["job"]["flat_smi"] for r in recs]),
                "ik14_sha256": _sorted_keys_sha([r["job"]["ik14"] for r in recs]),
                "flat_smis": [r["job"]["flat_smi"] for r in recs],
                "ik14s": [r["job"]["ik14"] for r in recs],
                "neg_smis": [r["job"]["neg_smi"] for r in recs],
                "pos_smis": [r["job"]["pos_smi"] for r in recs],
            }
            for sp_name, recs in all_splits.items()
        },
    }
    lock_path = OUT_DIR / "cohort_lock.json"
    lock_path.write_text(json.dumps(lock_doc, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(
        f"\n[DONE] Sealed M3D-25 cohorts! max_pairwise_ECFP4={max_pair_ecfp4:.4f}, "
        f"max_hist_ECFP4={max_hist_ecfp4:.4f}, max_b2d_diff={max_b2d_diff:.2e}, "
        f"max_mir_e3={max_mir_e3:.2e}, max_mir_odd={max_mir_odd:.2e}",
        flush=True,
    )
    print(f"  cohort_bundle.npz sha256={bundle_sha}", flush=True)
    print(f"  cohort_lock.json  sha256={digest(lock_path)}", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=min(8, os.cpu_count() or 4))
    ap.add_argument("--l18-cohort", type=Path, default=None)
    ap.add_argument("--l19b-cohort", type=Path, default=None)
    args = ap.parse_args()
    build_cohorts(workers=args.workers, l18_raw_path=args.l18_cohort, l19b_raw_path=args.l19b_cohort)


if __name__ == "__main__":
    main()
