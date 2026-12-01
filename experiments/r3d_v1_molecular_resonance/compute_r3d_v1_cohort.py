#!/usr/bin/env python3
"""
Build Frozen R3D v1 Cohort (~1,045 ChEMBL FDA Approved Drugs) and Compute
Clean-Room Zero-NN R3D v1 Spectra Across ALL 3 pH Conditions:
  1. pH 7.4  (physiological blood/interstitial pH — PRIMARY)
  2. pH 1.0  (gastric acid causal control)
  3. neutral (unprotonated vacuum/gas-phase causal control)

Exact Zero-Approximation Speedup:
  When a drug's standardized SMILES at pH 1.0 or neutral is IDENTICAL to its
  pH 7.4 SMILES (e.g., neutral drugs at pH 7.4, or strong amines with no weak
  bases), the exact bitwise-identical pH 7.4 spectrum is reused without
  redundant conformer calculation (0.0 numerical difference!).

Data attribution: Data from the ChEMBL Database
(https://chembl.gitbook.io/chembl-interface-documentation/about).
"""

from __future__ import annotations

import hashlib
import json
import os
import platform
import sys
import time
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import rdkit
import scipy
from rdkit import Chem, DataStructs, RDLogger
from rdkit.Chem import AllChem
from rdkit.Chem.Scaffolds import MurckoScaffold

HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parents[1]
sys.path.insert(0, str(HERE))

from protonation_engine_v1 import protonate_molecule_zero_nn
from r3d_v1_physics import (
    FEATURE_DIMS_V1,
    compute_molecule_r3d_v1,
    physics_code_hashes,
)

RDLogger.DisableLog("rdApp.*")

CACHE_DIR = HERE / "cache"
CHEMBL_FILES = [
    REPO_ROOT / "experiments/zero_nn_platonic_plm/cache/chembl_drugs_p0.json",
    REPO_ROOT / "experiments/zero_nn_platonic_plm/cache/chembl_drugs_p1.json",
    REPO_ROOT / "experiments/r3d_zero_nn_electron_density/cache/chembl_drugs_p2.json",
    REPO_ROOT / "experiments/r3d_zero_nn_electron_density/cache/chembl_drugs_p3.json",
]

MMFF_ELEMENTS = {1, 6, 7, 8, 9, 15, 16, 17, 35, 53}

# Clean unambiguous WHO ATC class mapping (every class with >= 15 eligible drugs retained)
CLASS_MAP_V1: Dict[str, str] = {
    "J01": "antibiotic",
    "J05": "antiviral",
    "J02": "antifungal",
    "D01": "antifungal",
    "L01": "antineoplastic",
    "L04": "immunosuppressant",
    "N06A": "antidepressant",
    "N05A": "antipsychotic",
    "N03A": "anticonvulsant",
    "N05B": "anxiolytic",
    "N05C": "sedative",
    "N02A": "opioid",
    "N01A": "anesthetic",
    "N01B": "anesthetic",
    "N04": "antiparkinson",
    "R06A": "antihistamine",
    "R03A": "bronchodilator",
    "M01A": "anti-inflammatory",
    "M03": "muscle-relaxant",
    "C03": "diuretic",
    "C07": "beta-blocker",
    "C08": "calcium-channel-blocker",
    "C09": "antihypertensive-ras",
    "C10A": "lipid-lowering",
    "C01": "cardiac-agent",
    "B01A": "anticoagulant",
    "A10B": "antidiabetic",
    "A02B": "acid-suppressant",
    "H02A": "corticosteroid",
    "D07A": "corticosteroid",
    "P01": "antiprotozoal",
    "G03": "steroid-hormone",
}

# Published WHO INN stem list covering all 27 pharmacological classes (for STEMFREE_v2 audit!)
INN_STEMS_V3: Tuple[str, ...] = (
    # Antibiotics
    "cillin", "mycin", "micin", "cycline", "floxacin", "cef", "ceph", "penem", "bactam", "sulfa",
    # Antivirals & antifungals & antiprotozoals
    "vir", "navir", "buvir", "vudine", "ciclovir", "cyclovir", "conazole", "fungin", "nafine", "nidazole", "quine",
    # Antineoplastics & immunosuppressants
    "tinib", "nib", "rubicin", "platin", "taxel", "mustine", "citabine", "tecan", "zomib", "parib", "ciclib", "limus",
    # CNS (antidepressant, antipsychotic, anticonvulsant, anxiolytic, sedative, opioid, anesthetic, antiparkinson)
    "oxetine", "triptyline", "ipramine", "pramine", "faxine", "zodone", "talopram",
    "apine", "peridol", "idone", "azine", "piprazole", "pride", "thixene",
    "tiracetam", "racetam", "toin", "barbital", "suximide", "trigine", "gab",
    "zepam", "zolam", "spirone", "bamate", "zopic", "zolpid", "barb",
    "fentanil", "fentanyl", "codone", "morphone", "orphine", "orphin", "tramadol", "done",
    "flurane", "caine", "pental", "hexital", "fol",
    "dopa", "ergoline", "pramipex", "ropinir", "entacap", "giline",
    # Immune / respiratory / NSAID / muscle-relaxant
    "tadine", "astine", "izine", "iramine", "phenir", "hydramine",
    "terol", "phylline", "tropium", "lukast",
    "profen", "prof", "fenac", "oxicam", "coxib", "metacin", "salicyl", "butazone",
    "curium", "curonium", "baclof", "tizanid",
    # Cardio-renal-hema-metabolic-GI-endocrine
    "thiazide", "semide", "amide", "bumet", "lactone",
    "olol", "alol", "ilol",
    "dipine", "pamil", "tiazem",
    "pril", "sartan",
    "statin", "fibrate",
    "arone", "cainide", "oxine", "nitrat",
    "xaban", "gatran", "grel", "arin", "parin", "indione",
    "gliptin", "gliflozin", "glitazone", "glinide", "formin", "glipiz", "glybur", "tolbut",
    "prazole", "tidine",
    "sone", "solone", "sonide", "cort", "methasone", "betasol", "triamcin",
    "estr", "gest", "test", "sterone", "andro", "progest",
)


def build_frozen_v1_cohort() -> Dict[str, Any]:
    """Deterministically build the R3D v1 ChEMBL FDA approved drug cohort & clusters."""
    mols = []
    seen_cid = set()
    for f in CHEMBL_FILES:
        for m in json.loads(f.read_text()).get("molecules", []):
            cid = m.get("molecule_chembl_id")
            if cid not in seen_cid:
                seen_cid.add(cid)
                mols.append(m)

    raw_items: List[Dict[str, Any]] = []
    seen_name = set()
    exclusions: Dict[str, List[str]] = {
        "N01AH_opioid_anesthetic": [],
        "multi_class_ambiguous": [],
        "too_small_lt4": [],
        "too_large_gt50": [],
        "unsupported_element": [],
        "mmff_unsupported": [],
        "inchi_failed": [],
    }

    for m in mols:
        name = (m.get("pref_name") or "").strip()
        sm = (m.get("molecule_structures") or {}).get("canonical_smiles")
        atcs = m.get("atc_classifications") or []
        if not (name and sm and atcs):
            continue
        if len(name.split()) != 1 or not name.isalpha() or len(name) < 4 or len(name) > 22:
            continue
        nl = name.lower()
        if nl in seen_name:
            continue
        if any(a.startswith("N01AH") for a in atcs):
            exclusions["N01AH_opioid_anesthetic"].append(name)
            continue
        matched = {cls for a in atcs for pref, cls in CLASS_MAP_V1.items() if a.startswith(pref)}
        if len(matched) == 0:
            continue
        if len(matched) > 1:
            exclusions["multi_class_ambiguous"].append(f"{name}:{sorted(matched)}")
            continue

        mol = Chem.MolFromSmiles(sm)
        if mol is None:
            continue
        mol = max(Chem.GetMolFrags(mol, asMols=True), key=lambda mm: mm.GetNumHeavyAtoms())
        nh = mol.GetNumHeavyAtoms()
        if nh < 4:
            exclusions["too_small_lt4"].append(name)
            continue
        if nh > 50:
            exclusions["too_large_gt50"].append(f"{name}(nh={nh})")
            continue
        if not {a.GetAtomicNum() for a in mol.GetAtoms()}.issubset(MMFF_ELEMENTS):
            exclusions["unsupported_element"].append(name)
            continue
        if AllChem.MMFFGetMoleculeProperties(Chem.AddHs(mol), mmffVariant="MMFF94s") is None:
            exclusions["mmff_unsupported"].append(name)
            continue
        # Verify MMFF94s formal-charge conservation across all 3 pH states (excludes mesoionic sydnones like Molsidomine!)
        mmff_charge_ok = True
        for _ph in (7.4, 1.0, None):
            _mp_mol, _ = protonate_molecule_zero_nn(sm, target_ph=_ph)
            _mp_h = Chem.AddHs(_mp_mol)
            _mp_props = AllChem.MMFFGetMoleculeProperties(_mp_h, mmffVariant="MMFF94s")
            if _mp_props is None:
                mmff_charge_ok = False
                break
            _qsum = sum(_mp_props.GetMMFFPartialCharge(_a) for _a in range(_mp_h.GetNumAtoms()))
            if abs(_qsum - Chem.GetFormalCharge(_mp_mol)) > 1e-2:
                mmff_charge_ok = False
                break
        if not mmff_charge_ok:
            exclusions["mmff_unsupported"].append(f"{name}(mmff_charge_nonconserved)")
            continue
        try:
            ik = Chem.MolToInchiKey(mol)
        except Exception:
            exclusions["inchi_failed"].append(name)
            continue

        scaf = MurckoScaffold.GetScaffoldForMol(mol)
        bm_scaf = Chem.MolToSmiles(scaf) if scaf.GetNumAtoms() > 0 else ""
        n_scaf_rings = int(scaf.GetRingInfo().NumRings()) if scaf.GetNumAtoms() > 0 else 0
        gen_scaf = Chem.MolToSmiles(MurckoScaffold.MakeScaffoldGeneric(scaf)) if scaf.GetNumAtoms() > 0 else ""
        seen_name.add(nl)
        cls = next(iter(matched))
        raw_items.append(
            {
                "subject": name.capitalize(),
                "object": cls,
                "chembl_id": m.get("molecule_chembl_id"),
                "atc_all": sorted(atcs),
                "atc": atcs[0],
                "smiles": Chem.MolToSmiles(mol, isomericSmiles=True),
                "raw_smiles": sm,
                "inchikey": ik,
                "ik14": ik[:14],
                "bm_scaffold": bm_scaf,
                "bm_scaffold_n_rings": n_scaf_rings,
                "gen_scaffold": gen_scaf,
                "n_heavy": int(nh),
                "has_inn_stem_v3": bool(any(st in nl for st in INN_STEMS_V3)),
                "primary_prompt": f"The pharmacological class of {name.capitalize()} is",
            }
        )

    # Filter to pre-registered classes with >= 15 eligible drugs (clean 5-fold stratification!)
    cls_counts = Counter(x["object"] for x in raw_items)
    kept_classes = sorted(c for c, cnt in cls_counts.items() if cnt >= 15)
    dropped_small_classes = {c: cnt for c, cnt in cls_counts.items() if cnt < 15}
    items = sorted(
        [x for x in raw_items if x["object"] in kept_classes],
        key=lambda x: (x["object"], x["subject"]),
    )
    N = len(items)
    for i, it in enumerate(items):
        it["id"] = i

    # Non-chaining dual clusters: ik14 OR ECFP4 >= 0.40 OR multi-ring BM scaffold (n_rings >= 2)!
    fps = [AllChem.GetMorganFingerprintAsBitVect(Chem.MolFromSmiles(x["smiles"]), 2, nBits=2048) for x in items]
    parent = list(range(N))

    def find(a: int) -> int:
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a

    for i in range(N):
        sims = DataStructs.BulkTanimotoSimilarity(fps[i], fps[i + 1 :])
        for off, s in enumerate(sims):
            j = i + 1 + off
            same_ik = items[i]["ik14"] == items[j]["ik14"]
            same_bm2 = (
                items[i]["bm_scaffold_n_rings"] >= 2
                and items[i]["bm_scaffold"] == items[j]["bm_scaffold"]
            )
            if same_ik or same_bm2 or (s >= 0.40):
                ra, rb = find(i), find(j)
                if ra != rb:
                    parent[rb] = ra

    roots = [find(i) for i in range(N)]
    uniq_roots = {r: cid for cid, r in enumerate(sorted(set(roots)))}
    for i in range(N):
        items[i]["cluster_id"] = int(uniq_roots[roots[i]])

    csizes = Counter(x["cluster_id"] for x in items)
    top10 = sorted(csizes.values(), reverse=True)[:10]

    # Mark exact stereoisomer pairs (same ik14, distinct full InChIKey)
    ik14_cnt = Counter(x["ik14"] for x in items)
    for it in items:
        it["has_stereoisomer_twin"] = bool(ik14_cnt[it["ik14"]] > 1)

    return {
        "version": "r3d_v1.0.0",
        "data_attribution": "Data from the ChEMBL Database (https://chembl.gitbook.io/chembl-interface-documentation/about)",
        "n_molecules": N,
        "n_classes": len(kept_classes),
        "classes": kept_classes,
        "class_counts": dict(sorted(Counter(x["object"] for x in items).items())),
        "dropped_classes_lt15": dropped_small_classes,
        "n_clusters": len(csizes),
        "top10_cluster_sizes": top10,
        "max_cluster_frac": round(top10[0] / N, 4),
        "n_stemfree_v3": sum(1 for x in items if not x["has_inn_stem_v3"]),
        "n_stereoisomer_twins": sum(1 for x in items if x["has_stereoisomer_twin"]),
        "exclusions": {k: len(v) for k, v in exclusions.items()},
        "exclusion_details": exclusions,
        "items": items,
    }


def _worker_one_mol(args: Tuple[int, str, str, str, str, str]) -> Tuple[int, Dict[str, Any]]:
    """Compute R3D v1 across all 3 pH states (7.4, 1.0, neutral) reusing exact identical SMILES!"""
    idx, subject, raw_smi, smi74, smi10, smi0 = args
    t0 = time.time()
    r74 = compute_molecule_r3d_v1(raw_smi, target_ph=7.4, seed=42, lebedev_deg=41, free_atom_h=True)
    # Exact bitwise reuse when ionized SMILES is identical (zero approximation!)
    if smi10 == smi74:
        r10 = r74
        reused_10 = True
    else:
        r10 = compute_molecule_r3d_v1(raw_smi, target_ph=1.0, seed=42, lebedev_deg=41, free_atom_h=True)
        reused_10 = False

    if smi0 == smi74:
        r0 = r74
        reused_0 = True
    elif smi0 == smi10:
        r0 = r10
        reused_0 = True
    else:
        r0 = compute_molecule_r3d_v1(raw_smi, target_ph=None, seed=42, lebedev_deg=41, free_atom_h=True)
        reused_0 = False

    def _pack_state(r: Dict[str, Any], include_controls: bool) -> Dict[str, Any]:
        d = {
            "Q_tot": r["Q_tot"],
            "n_unassigned_stereo": r["n_unassigned_stereo"],
            "n_isomers_evaluated": r["n_isomers_evaluated"],
            "n_confs_generated": r["n_confs_generated"],
            "n_confs_converged": r["n_confs_converged"],
            "n_confs_kept": r["n_confs_kept"],
            "eff_n_confs": r["eff_n_confs"],
            "strict_converged": r["strict_converged"],
            "embed_path": r["embed_path"],
            "rg_elec": r["rg_elec"],
            "mol_area": r["mol_area"],
            "protonation": r["protonation"],
            "D1": r["D1"].tolist(),
            "D2": r["D2"].tolist(),
            "D3": r["D3"].tolist(),
            "D4": r["D4"].tolist(),
            "D5a": r["D5a"].tolist(),
            "D5b": r["D5b"].tolist(),
            "C_charge": r["C_charge"].tolist(),
            "R3D_D1D2": r["R3D_D1D2"].tolist(),
            "R3D_v1_O3": r["R3D_v1_O3"].tolist(),
            "R3D_v1_full": r["R3D_v1_full"].tolist(),
            "R3D_v1_plusQ": r["R3D_v1_plusQ"].tolist(),
        }
        if include_controls:
            d.update(
                {
                    "P_rho_raw": r["P_rho_raw"].tolist(),
                    "D1_logavg": r["D1_logavg"].tolist(),
                    "GEOM_v2a": r["GEOM_v2a"].tolist(),
                    "GEOM_v2b": r["GEOM_v2b"].tolist(),
                    "GEOM_v2c": r["GEOM_v2c"].tolist(),
                    "CHARGE_SHUFFLED": r["CHARGE_SHUFFLED"].tolist(),
                    "CHARGE_UNIFORM": r["CHARGE_UNIFORM"].tolist(),
                    "S_2D": r["S_2D"].tolist(),
                    "clipped_neg_g2a": r["clipped_neg_g2a"],
                    "clipped_neg_g2b": r["clipped_neg_g2b"],
                    "clipped_neg_g2c": r["clipped_neg_g2c"],
                    "best_coords": r["best_coords"].tolist(),
                    "Z": r["Z"].tolist(),
                    "charges": r["charges"].tolist(),
                }
            )
        return d

    return idx, {
        "idx": idx,
        "subject": subject,
        "elapsed_s": round(time.time() - t0, 3),
        "reused_pH10_from_74": reused_10,
        "reused_neutral": reused_0,
        "code_hashes": physics_code_hashes(),
        "ph74": _pack_state(r74, include_controls=True),
        "ph10": _pack_state(r10, include_controls=False),
        "neutral": _pack_state(r0, include_controls=False),
    }


def main() -> None:
    t_start = time.time()
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    code_hashes = physics_code_hashes()

    # Step 1: Build & freeze cohort JSON
    cohort_path = CACHE_DIR / "r3d_v1_cohort_dataset.json"
    cohort = build_frozen_v1_cohort()
    cohort["code_hashes"] = code_hashes
    cohort_path.write_text(json.dumps(cohort, indent=2) + "\n")
    items = cohort["items"]
    N = len(items)
    print(
        f"[R3D v1] Frozen cohort: N={N} FDA drugs across {cohort['n_classes']} classes, "
        f"{cohort['n_clusters']} clusters (max_frac={cohort['max_cluster_frac']}), "
        f"STEMFREE_v3={cohort['n_stemfree_v3']}, stereo_twins={cohort['n_stereoisomer_twins']}",
        flush=True,
    )

    # Precompute exact protonated SMILES for all 3 pH states to enable exact bitwise reuse!
    smi_triples = []
    n_diff_10, n_diff_0 = 0, 0
    for it in items:
        _, l74 = protonate_molecule_zero_nn(it["raw_smiles"], target_ph=7.4)
        _, l10 = protonate_molecule_zero_nn(it["raw_smiles"], target_ph=1.0)
        _, l0 = protonate_molecule_zero_nn(it["raw_smiles"], target_ph=None)
        s74, s10, s0 = l74["out_smiles"], l10["out_smiles"], l0["out_smiles"]
        n_diff_10 += int(s10 != s74)
        n_diff_0 += int(s0 != s74)
        smi_triples.append((s74, s10, s0))
    print(
        f"[R3D v1] Protonation causal contrast: {n_diff_0}/{N} drugs differ pH 7.4 vs neutral; "
        f"{n_diff_10}/{N} drugs differ pH 7.4 vs pH 1.0",
        flush=True,
    )

    # Step 2: Parallel per-molecule checkpointed computation (subject + code_hash verified!)
    per_mol_dir = CACHE_DIR / "per_mol_v1"
    per_mol_dir.mkdir(parents=True, exist_ok=True)
    existing_by_subject: Dict[str, Dict[str, Any]] = {}
    for ckpt in per_mol_dir.glob("*.json"):
        try:
            d = json.loads(ckpt.read_text())
            if d.get("code_hashes") == code_hashes and "subject" in d:
                existing_by_subject[d["subject"]] = d
        except Exception:
            continue

    order = sorted(range(N), key=lambda i: (-items[i]["n_heavy"], i))
    n_workers = min(8, os.cpu_count() or 4)

    results: List[Optional[Dict[str, Any]]] = [None] * N
    pending = []
    for i in order:
        subj = items[i]["subject"]
        if subj in existing_by_subject:
            d = existing_by_subject[subj]
            d["idx"] = i
            results[i] = d
            continue
        s74, s10, s0 = smi_triples[i]
        pending.append((i, subj, items[i]["raw_smiles"], s74, s10, s0))

    done = N - len(pending)
    print(
        f"[R3D v1] Loaded {done}/{N} subject+hash-verified cached drugs; computing {len(pending)} across {n_workers} workers...",
        flush=True,
    )

    if pending:
        with ProcessPoolExecutor(max_workers=n_workers) as pool:
            futs = {pool.submit(_worker_one_mol, job): job for job in pending}
            for fut in as_completed(futs):
                idx, out = fut.result()
                cid_safe = items[idx]["chembl_id"]
                ckpt = per_mol_dir / f"{cid_safe}.json"
                tmp = per_mol_dir / f"{cid_safe}.json.tmp"
                tmp.write_text(json.dumps(out))
                tmp.replace(ckpt)
                results[idx] = out
                done += 1
                if done % 50 == 0 or done == N:
                    elapsed = time.time() - t_start
                    rate = done / max(elapsed, 1e-6)
                    eta = (N - done) / max(rate, 1e-6)
                    print(
                        f"  [{done:4d}/{N}] last={out['subject']:18s} "
                        f"Q74={out['ph74']['Q_tot']:+d} Q10={out['ph10']['Q_tot']:+d} "
                        f"effC={out['ph74']['eff_n_confs']:.1f} t={out['elapsed_s']:.1f}s "
                        f"| elapsed={elapsed:.0f}s ETA={eta:.0f}s",
                        flush=True,
                    )

    # Step 3: Assemble frozen NPZ + best conformers (for Tier B v2 DFT) + provenance JSON
    def _stack(state: str, key: str) -> np.ndarray:
        return np.stack([np.asarray(results[i][state][key], dtype=np.float64) for i in range(N)], axis=0)

    npz_path = CACHE_DIR / "r3d_v1_spectra.npz"
    arrays = {
        # Primary pH 7.4 blocks
        "D1": _stack("ph74", "D1"),
        "D1_logavg": _stack("ph74", "D1_logavg"),
        "P_rho_raw": _stack("ph74", "P_rho_raw"),
        "D2": _stack("ph74", "D2"),
        "D3": _stack("ph74", "D3"),
        "D4": _stack("ph74", "D4"),
        "D5a": _stack("ph74", "D5a"),
        "D5b": _stack("ph74", "D5b"),
        "C_charge": _stack("ph74", "C_charge"),
        "R3D_D1D2": _stack("ph74", "R3D_D1D2"),
        "R3D_v1_O3": _stack("ph74", "R3D_v1_O3"),
        "R3D_v1_full": _stack("ph74", "R3D_v1_full"),
        "R3D_v1_plusQ": _stack("ph74", "R3D_v1_plusQ"),
        # 3 Killer Geometry Controls + 2 Charge-Placement Controls + S_2D
        "GEOM_v2a": _stack("ph74", "GEOM_v2a"),
        "GEOM_v2b": _stack("ph74", "GEOM_v2b"),
        "GEOM_v2c": _stack("ph74", "GEOM_v2c"),
        "CHARGE_SHUFFLED": _stack("ph74", "CHARGE_SHUFFLED"),
        "CHARGE_UNIFORM": _stack("ph74", "CHARGE_UNIFORM"),
        "S_2D": _stack("ph74", "S_2D"),
        # Causal pH 1.0 & Vacuum Neutral full arrays
        "pH10_R3D_v1_full": _stack("ph10", "R3D_v1_full"),
        "pH10_R3D_v1_plusQ": _stack("ph10", "R3D_v1_plusQ"),
        "pH10_D1": _stack("ph10", "D1"),
        "pH10_D2": _stack("ph10", "D2"),
        "pH10_D3": _stack("ph10", "D3"),
        "pH10_C_charge": _stack("ph10", "C_charge"),
        "neutral_R3D_v1_full": _stack("neutral", "R3D_v1_full"),
        "neutral_R3D_v1_plusQ": _stack("neutral", "R3D_v1_plusQ"),
        "neutral_D1": _stack("neutral", "D1"),
        "neutral_D2": _stack("neutral", "D2"),
        "neutral_D3": _stack("neutral", "D3"),
        "neutral_C_charge": _stack("neutral", "C_charge"),
        # Pipeline flag vector (for Opus G3 pipeline-flag null sanity test!)
        "PIPELINE_FLAGS": np.array(
            [
                [
                    float(results[i]["ph74"]["n_confs_generated"]),
                    float(results[i]["ph74"]["n_confs_converged"]),
                    float(results[i]["ph74"]["n_confs_kept"]),
                    float(results[i]["ph74"]["eff_n_confs"]),
                    float(results[i]["ph74"]["n_unassigned_stereo"]),
                    float(results[i]["ph74"]["embed_path"] != "etkdgv3_standard"),
                ]
                for i in range(N)
            ],
            dtype=np.float64,
        ),
    }

    # Verify 100% finiteness across every single array!
    for k, arr in arrays.items():
        assert np.all(np.isfinite(arr)), f"Non-finite values in {k}!"
    np.savez_compressed(npz_path, **arrays)

    # Save best conformers for Tier B v2 DFT validation
    confs_path = CACHE_DIR / "r3d_v1_best_conformers.json"
    best_confs = [
        {
            "idx": i,
            "subject": items[i]["subject"],
            "object": items[i]["object"],
            "chembl_id": items[i]["chembl_id"],
            "ph74_smiles": results[i]["ph74"]["protonation"]["out_smiles"],
            "Q_tot": results[i]["ph74"]["Q_tot"],
            "n_heavy": items[i]["n_heavy"],
            "Z": results[i]["ph74"]["Z"],
            "charges": results[i]["ph74"]["charges"],
            "coords": results[i]["ph74"]["best_coords"],
            "D1": results[i]["ph74"]["D1"],
            "D2": results[i]["ph74"]["D2"],
            "D3": results[i]["ph74"]["D3"],
            "D4": results[i]["ph74"]["D4"],
        }
        for i in range(N)
    ]
    confs_path.write_text(json.dumps(best_confs))

    prov_path = CACHE_DIR / "r3d_v1_provenance.json"
    prov = {
        "version": "r3d_v1.0.0",
        "elapsed_s": round(time.time() - t_start, 2),
        "code_hashes": code_hashes,
        "prereg_sha256": hashlib.sha256((HERE / "PREREGISTRATION_R3D_v1.md").read_bytes()).hexdigest(),
        "cohort_sha256": hashlib.sha256(cohort_path.read_bytes()).hexdigest(),
        "spectra_npz_sha256": hashlib.sha256(npz_path.read_bytes()).hexdigest(),
        "versions": {
            "python": platform.python_version(),
            "numpy": np.__version__,
            "scipy": scipy.__version__,
            "rdkit": rdkit.__version__,
        },
        "summary": {
            "n_molecules": N,
            "n_classes": cohort["n_classes"],
            "n_clusters": cohort["n_clusters"],
            "max_cluster_frac": cohort["max_cluster_frac"],
            "n_diff_pH74_vs_neutral": n_diff_0,
            "n_diff_pH74_vs_pH10": n_diff_10,
            "n_strict_converged_pH74": sum(1 for r in results if r["ph74"]["strict_converged"]),
            "n_fallback_protonation_pH74": sum(1 for r in results if r["ph74"]["protonation"]["fallback_used"]),
            "embed_paths_pH74": dict(Counter(r["ph74"]["embed_path"] for r in results)),
            "mean_eff_n_confs_pH74": round(float(np.mean([r["ph74"]["eff_n_confs"] for r in results])), 3),
            "clipped_neg_counts": {
                "GEOM_v2a": sum(1 for r in results if r["ph74"]["clipped_neg_g2a"]),
                "GEOM_v2b": sum(1 for r in results if r["ph74"]["clipped_neg_g2b"]),
                "GEOM_v2c": sum(1 for r in results if r["ph74"]["clipped_neg_g2c"]),
            },
            "feature_dims": FEATURE_DIMS_V1,
        },
    }
    prov_path.write_text(json.dumps(prov, indent=2) + "\n")
    print(f"\n=== R3D v1 COHORT + SPECTRA COMPLETE ({prov['elapsed_s']}s) -> {npz_path.name} ===", flush=True)
    print(json.dumps(prov["summary"], indent=2), flush=True)


if __name__ == "__main__":
    main()
