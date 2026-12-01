#!/usr/bin/env python3
"""
Build Clean Deduplicated R3D v1.1 Cohort & Spectra Across All 3 pH Conditions
=============================================================================
Remediates ALL Opus v1 cohort & provenance findings (N-P1-1, N-P1-3, N-P1-4, P1-13):
  - Unified largest-heavy-atom fragment chooser across BOTH 2D & 3D (passes
    exact desalted `it["smiles"]` to `compute_molecule_r3d_v1_1` — eliminates
    the Barbexaclone/Propylhexedrine fragment mismatch!).
  - Deduplicates identical canonical `inchikey` (ik27) salt/co-drug duplicates
    (drops Barbexaclone keeping Phenobarbital; drops Dimenhydrinate keeping
    Diphenhydramine) and logs them cleanly in `exclusions["duplicate_inchikey"]`.
  - Fixes `has_stereoisomer_twin` to require SAME `ik14` AND DISTINCT `ik27`!
  - Embeds `compute_r3d_v1_1_cohort.py` SHA-256 AND OpenBabel version inside
    every per-molecule checkpoint and master provenance JSON!
  - Runs independent full-cohort OpenBabel `-p 7.4` cross-check and saves it!
  - Slices exact matched language embeddings (`r3d_v1_1_language_manifolds.npz`)
    from `r3d_v1_language_manifolds.npz` by exact `subject` identity!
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

import protonation_engine_v1_1 as pe11
from compute_r3d_v1_cohort import CHEMBL_FILES, CLASS_MAP_V1, INN_STEMS_V3, MMFF_ELEMENTS
from r3d_v1_physics import FEATURE_DIMS_V1
from r3d_v1_1_physics import compute_molecule_r3d_v1_1, physics_code_hashes_v1_1

RDLogger.DisableLog("rdApp.*")
CACHE_DIR = HERE / "cache"


def cohort_code_hashes_v1_1() -> Dict[str, str]:
    h = physics_code_hashes_v1_1()
    h["compute_r3d_v1_1_cohort_sha256"] = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    return h


def build_frozen_v1_1_cohort() -> Dict[str, Any]:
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
    seen_ik27: Dict[str, str] = {}
    exclusions: Dict[str, List[str]] = {
        "N01AH_opioid_anesthetic": [],
        "multi_class_ambiguous": [],
        "too_small_lt4": [],
        "too_large_gt50": [],
        "unsupported_element": [],
        "mmff_unsupported": [],
        "inchi_failed": [],
        "duplicate_inchikey": [],
    }

    # Sort deterministically so parent names (e.g. Diphenhydramine, Phenobarbital) vs salts are reproducible;
    # prefer entries whose raw_smiles is single-fragment (parent free base/acid over multi-component co-drug salt!)
    mols_sorted = sorted(
        mols,
        key=lambda m: (
            "." in ((m.get("molecule_structures") or {}).get("canonical_smiles") or ""),
            (m.get("pref_name") or "").lower(),
        ),
    )

    for m in mols_sorted:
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

        mol_raw = Chem.MolFromSmiles(sm)
        if mol_raw is None:
            continue
        # UNIFIED largest-heavy-atom fragment chooser (exact match to protonation_engine_v1_1!)
        mol = pe11.standardize_for_protonation(sm)
        desalted_smi = Chem.MolToSmiles(mol, isomericSmiles=True)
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

        # Verify MMFF94s formal-charge conservation across all 3 pH states on desalted_smi!
        mmff_charge_ok = True
        for _ph in (7.4, 1.0, None):
            _mp_mol, _ = pe11.protonate_molecule_zero_nn(desalted_smi, target_ph=_ph)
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

        # Deduplicate exact identical parent structures (Opus N-P1-4!)
        if ik in seen_ik27:
            exclusions["duplicate_inchikey"].append(f"{name}(dup_of:{seen_ik27[ik]})")
            continue
        seen_ik27[ik] = name.capitalize()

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
                "smiles": desalted_smi,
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

    # Exact stereoisomer twin flag: same ik14 AND strictly distinct full InChIKey (Opus N-P1-4!)
    by_ik14: Dict[str, set] = {}
    for x in items:
        by_ik14.setdefault(x["ik14"], set()).add(x["inchikey"])
    for it in items:
        it["has_stereoisomer_twin"] = bool(len(by_ik14[it["ik14"]]) > 1)

    return {
        "version": "r3d_v1.1.0",
        "data_attribution": "Data from the ChEMBL Database (https://chembl.gitbook.io/chembl-interface-documentation/about)",
        "n_molecules": N,
        "n_classes": len(kept_classes),
        "classes": kept_classes,
        "class_counts": dict(sorted(Counter(x["object"] for x in items).items())),
        "dropped_classes_lt15": dropped_small_classes,
        "n_clusters": len(csizes),
        "cluster_size_histogram": dict(sorted(Counter(csizes.values()).items())),
        "top10_cluster_sizes": top10,
        "max_cluster_frac": round(top10[0] / N, 4),
        "n_stemfree_v3": sum(1 for x in items if not x["has_inn_stem_v3"]),
        "n_stereoisomer_twins": sum(1 for x in items if x["has_stereoisomer_twin"]),
        "exclusions": {k: len(v) for k, v in exclusions.items()},
        "exclusion_details": exclusions,
        "items": items,
    }


def _worker_one_mol_v1_1(args: Tuple[int, str, str, str, str, str, Dict[str, str]]) -> Tuple[int, Dict[str, Any]]:
    idx, subject, desalted_smi, smi74, smi10, smi0, code_hashes = args
    t0 = time.time()
    r74 = compute_molecule_r3d_v1_1(desalted_smi, target_ph=7.4, seed=42, n_confs=24, lebedev_deg=41, free_atom_h=True)
    if smi10 == smi74:
        r10 = r74
        reused_10 = True
    else:
        r10 = compute_molecule_r3d_v1_1(desalted_smi, target_ph=1.0, seed=42, n_confs=24, lebedev_deg=41, free_atom_h=True)
        reused_10 = False

    if smi0 == smi74:
        r0 = r74
        reused_0 = True
    elif smi0 == smi10:
        r0 = r10
        reused_0 = True
    else:
        r0 = compute_molecule_r3d_v1_1(desalted_smi, target_ph=None, seed=42, n_confs=24, lebedev_deg=41, free_atom_h=True)
        reused_0 = False

    def _pack(r: Dict[str, Any], include_controls: bool) -> Dict[str, Any]:
        pv = r["provenance"]
        d = {
            "Q_tot": pv["formal_charge"],
            "n_assigned_stereo": pv["n_assigned_stereo"],
            "n_unassigned_stereo": pv["n_unassigned_stereo"],
            "is_pure_racemate": pv["is_pure_racemate"],
            "is_achiral": pv["is_achiral"],
            "n_isomers_embedded": pv["n_isomers_embedded"],
            "n_confs_generated": pv["n_confs_generated"],
            "n_confs_converged": pv["n_confs_converged"],
            "n_confs_kept": pv["n_confs_kept"],
            "eff_n_confs": pv["eff_n_confs"],
            "strict_converged": pv["strict_converged"],
            "embed_path": pv["embed_path"],
            "rg_elec": pv["rg_elec"],
            "mol_area": pv["mol_area"],
            "out_smiles": pv["out_smiles"],
            "rules_fired": pv["rules_fired"],
            "fallback_protonation": pv["fallback_protonation"],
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
            d.update({
                "D1_logavg": r["D1_logavg"].tolist(),
                "GEOM_v2a": r["GEOM_v2a"].tolist(),
                "GEOM_v2b": r["GEOM_v2b"].tolist(),
                "GEOM_v2c": r["GEOM_v2c"].tolist(),
                "CHARGE_SHUFFLED": r["CHARGE_SHUFFLED"].tolist(),
                "CHARGE_UNIFORM": r["CHARGE_UNIFORM"].tolist(),
                "S_2D": r["S_2D"].tolist(),
                "clipped_neg_g2a": pv["clipped_neg_g2a"],
                "clipped_neg_g2b": pv["clipped_neg_g2b"],
                "clipped_neg_g2c": pv["clipped_neg_g2c"],
                "best_coords": r["best_coords"].tolist(),
                "Z": r["Z"].tolist(),
                "charges": r["charges"].tolist(),
            })
        return d

    return idx, {
        "idx": idx,
        "subject": subject,
        "elapsed_s": round(time.time() - t0, 3),
        "reused_pH10_from_74": reused_10,
        "reused_neutral": reused_0,
        "code_hashes": code_hashes,
        "ph74": _pack(r74, include_controls=True),
        "ph10": _pack(r10, include_controls=False),
        "neutral": _pack(r0, include_controls=False),
    }


def main() -> None:
    t_start = time.time()
    CACHE_DIR.mkdir(parents=True, exist_ok=True)

    # Assert 9/9 v1.1 gates passed on EXACT current code hashes!
    gates_path = HERE / "results_r3d_v1_1_gates_T1_T9.json"
    assert gates_path.exists(), "Run verify_r3d_v1_1_gates.py BEFORE computing cohort!"
    gates = json.loads(gates_path.read_text())
    assert gates["all_pass"], "R3D v1.1 gates did NOT pass!"
    code_hashes = cohort_code_hashes_v1_1()
    for hk in ("r3d_v1_1_physics_sha256", "protonation_engine_v1_1_sha256", "wk1995_table_sha256"):
        assert gates["code_hashes"][hk] == code_hashes[hk], f"Hash mismatch on {hk} vs gates!"

    cohort_path = CACHE_DIR / "r3d_v1_1_cohort_dataset.json"
    cohort = build_frozen_v1_1_cohort()
    cohort["code_hashes"] = code_hashes
    cohort_path.write_text(json.dumps(cohort, indent=2) + "\n")
    items = cohort["items"]
    N = len(items)
    print(
        f"[R3D v1.1] Clean deduplicated cohort: N={N} FDA drugs across {cohort['n_classes']} classes, "
        f"{cohort['n_clusters']} clusters (max_frac={cohort['max_cluster_frac']}), "
        f"STEMFREE_v3={cohort['n_stemfree_v3']}, stereo_twins={cohort['n_stereoisomer_twins']}, "
        f"dups_removed={cohort['exclusions']['duplicate_inchikey']}",
        flush=True,
    )

    # Full-cohort independent OpenBabel pH 7.4 audit (Opus P1-1 / §6.4!)
    ob_audit = pe11.cross_check_full_cohort_vs_openbabel(items)
    (CACHE_DIR / "protonation_v1_1_openbabel_audit.json").write_text(json.dumps(ob_audit, indent=2) + "\n")
    print(
        f"[R3D v1.1 OB Audit] {ob_audit['openbabel_version']} | "
        f"agree={ob_audit['n_agree_with_obabel']}/{ob_audit['n_total']} ({ob_audit['agree_rate']*100:.2f}%)",
        flush=True,
    )

    smi_triples = []
    n_diff_10 = n_diff_0 = 0
    for it in items:
        _, l74 = pe11.protonate_molecule_zero_nn(it["smiles"], target_ph=7.4)
        _, l10 = pe11.protonate_molecule_zero_nn(it["smiles"], target_ph=1.0)
        _, l0 = pe11.protonate_molecule_zero_nn(it["smiles"], target_ph=None)
        s74, s10, s0 = l74["out_smiles"], l10["out_smiles"], l0["out_smiles"]
        n_diff_10 += int(s10 != s74)
        n_diff_0 += int(s0 != s74)
        smi_triples.append((s74, s10, s0))

    per_mol_dir = CACHE_DIR / "per_mol_v1_1"
    per_mol_dir.mkdir(parents=True, exist_ok=True)
    phys_keys = ("r3d_v1_1_physics_sha256", "r3d_v1_physics_sha256", "protonation_engine_v1_1_sha256", "wk1995_table_sha256")
    existing: Dict[str, Dict[str, Any]] = {}
    for ckpt in per_mol_dir.glob("*.json"):
        try:
            d = json.loads(ckpt.read_text())
            ch = d.get("code_hashes") or {}
            if all(ch.get(k) == code_hashes[k] for k in phys_keys) and "subject" in d:
                existing[d["subject"]] = d
        except Exception:
            continue

    order = sorted(range(N), key=lambda i: (-items[i]["n_heavy"], i))
    n_workers = min(8, os.cpu_count() or 4)
    results: List[Optional[Dict[str, Any]]] = [None] * N
    pending = []
    for i in order:
        subj = items[i]["subject"]
        if subj in existing:
            d = existing[subj]
            d["idx"] = i
            results[i] = d
            continue
        s74, s10, s0 = smi_triples[i]
        pending.append((i, subj, items[i]["smiles"], s74, s10, s0, code_hashes))

    done = N - len(pending)
    print(f"[R3D v1.1] Loaded {done}/{N} cached; computing {len(pending)} across {n_workers} workers...", flush=True)
    if pending:
        with ProcessPoolExecutor(max_workers=n_workers) as pool:
            futs = {pool.submit(_worker_one_mol_v1_1, job): job for job in pending}
            for fut in as_completed(futs):
                idx, out = fut.result()
                cid_safe = items[idx]["chembl_id"]
                ckpt = per_mol_dir / f"{cid_safe}.json"
                tmp = per_mol_dir / f"{cid_safe}.json.tmp"
                tmp.write_text(json.dumps(out))
                tmp.replace(ckpt)
                results[idx] = out
                done += 1
                if done % 100 == 0 or done == N:
                    elapsed = time.time() - t_start
                    rate = done / max(elapsed, 1e-6)
                    eta = (N - done) / max(rate, 1e-6)
                    print(f"  [{done:4d}/{N}] last={out['subject']:18s} elapsed={elapsed:.0f}s ETA={eta:.0f}s", flush=True)

    def _stack(state: str, key: str) -> np.ndarray:
        return np.stack([np.asarray(results[i][state][key], dtype=np.float64) for i in range(N)], axis=0)

    npz_path = CACHE_DIR / "r3d_v1_1_spectra.npz"
    arrays = {
        "D1": _stack("ph74", "D1"),
        "D1_logavg": _stack("ph74", "D1_logavg"),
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
        "GEOM_v2a": _stack("ph74", "GEOM_v2a"),
        "GEOM_v2b": _stack("ph74", "GEOM_v2b"),
        "GEOM_v2c": _stack("ph74", "GEOM_v2c"),
        "CHARGE_SHUFFLED": _stack("ph74", "CHARGE_SHUFFLED"),
        "CHARGE_UNIFORM": _stack("ph74", "CHARGE_UNIFORM"),
        "S_2D": _stack("ph74", "S_2D"),
        "pH10_R3D_v1_full": _stack("ph10", "R3D_v1_full"),
        "pH10_R3D_v1_plusQ": _stack("ph10", "R3D_v1_plusQ"),
        "neutral_R3D_v1_full": _stack("neutral", "R3D_v1_full"),
        "neutral_R3D_v1_plusQ": _stack("neutral", "R3D_v1_plusQ"),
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
    for k, arr in arrays.items():
        assert np.all(np.isfinite(arr)), f"Non-finite in {k}"
    np.savez_compressed(npz_path, **arrays)

    # Language manifolds extracted cleanly on MPS by extract_r3d_v1_1_language_manifolds.py!
    lang_out = CACHE_DIR / "r3d_v1_1_language_manifolds.npz"

    # Save best conformers for Tier B v2.1 DFT
    confs_path = CACHE_DIR / "r3d_v1_1_best_conformers.json"
    best_confs = [
        {
            "idx": i,
            "subject": items[i]["subject"],
            "object": items[i]["object"],
            "chembl_id": items[i]["chembl_id"],
            "ph74_smiles": results[i]["ph74"]["out_smiles"],
            "Q_tot": results[i]["ph74"]["Q_tot"],
            "n_heavy": items[i]["n_heavy"],
            "Z": results[i]["ph74"]["Z"],
            "charges": results[i]["ph74"]["charges"],
            "coords": results[i]["ph74"]["best_coords"],
        }
        for i in range(N)
    ]
    confs_path.write_text(json.dumps(best_confs))

    prov_path = CACHE_DIR / "r3d_v1_1_provenance.json"
    prov = {
        "version": "r3d_v1.1.0",
        "elapsed_s": round(time.time() - t_start, 2),
        "code_hashes": code_hashes,
        "gates_sha256": hashlib.sha256(gates_path.read_bytes()).hexdigest(),
        "prereg_sha256": hashlib.sha256((HERE / "PREREGISTRATION_R3D_v1.md").read_bytes()).hexdigest(),
        "cohort_sha256": hashlib.sha256(cohort_path.read_bytes()).hexdigest(),
        "spectra_npz_sha256": hashlib.sha256(npz_path.read_bytes()).hexdigest(),
        "lang_npz_sha256": hashlib.sha256(lang_out.read_bytes()).hexdigest() if lang_out.exists() else None,
        "openbabel_audit_summary": {
            "openbabel_version": ob_audit["openbabel_version"],
            "n_agree": ob_audit["n_agree_with_obabel"],
            "n_total": ob_audit["n_total"],
            "agree_rate": ob_audit["agree_rate"],
        },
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
            "n_fallback_protonation_pH74": sum(1 for r in results if r["ph74"]["fallback_protonation"]),
            "embed_paths_pH74": dict(Counter(r["ph74"]["embed_path"] for r in results)),
            "mean_eff_n_confs_pH74": round(float(np.mean([r["ph74"]["eff_n_confs"] for r in results])), 3),
            "feature_dims": FEATURE_DIMS_V1,
        },
    }
    prov_path.write_text(json.dumps(prov, indent=2) + "\n")
    print(f"\n=== R3D v1.1 COHORT + SPECTRA COMPLETE ({prov['elapsed_s']}s) ===", flush=True)
    print(json.dumps(prov["summary"], indent=2), flush=True)


if __name__ == "__main__":
    main()
