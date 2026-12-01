#!/usr/bin/env python3
"""
Build Clean ChEMBL SINGLE PROTEIN Small-Molecule Bioisostere Cohort for R3D v3
==============================================================================
Data from the ChEMBL Database (https://chembl.gitbook.io/chembl-interface-documentation/about).

Applies the EXACT same rigorous chemistry hygiene & non-chaining novel-scaffold
clustering as R3D v1.1/v2:
  1. Target filter: `target_type == "SINGLE PROTEIN"` AND `molecular_mechanism == 1`
     AND `mechanism_of_action != "Unknown"` AND unambiguous single target per drug.
  2. Molecule filter: `molecule_type == "Small molecule"`, valid RDKit SMILES,
     largest heavy-atom organic fragment, explicit element whitelist
     `{1, 5, 6, 7, 8, 9, 15, 16, 17, 35, 53}` (fixes Opus P2-18!), `4 <= n_heavy <= 50`,
     pH 7.4 protonated via `protonation_engine_v1_1`, `MMFF94s`-valid, deduplicated
     by full 27-char InChIKey (`ik27`).
  3. Non-chaining novel-scaffold clustering: connected components linking any pair
     sharing `InChIKey-14`, multi-ring Bemis-Murcko scaffold (`n_rings >= 2`), OR
     `ECFP4 Tanimoto >= 0.40`.
  4. Target eligibility: retain targets with `>= 12` deduplicated molecules spanning
     `>= 5` distinct scaffold clusters (so every target can participate in 5-fold CV).
"""

from __future__ import annotations

import hashlib
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, List, Set

import numpy as np
from rdkit import Chem, DataStructs
from rdkit.Chem import AllChem, rdFingerprintGenerator
from rdkit.Chem.Scaffolds import MurckoScaffold

HERE = Path(__file__).resolve().parent
CACHE = HERE / "cache"
V2_CACHE = HERE.parent / "r3d_v2_pharmacophore_field" / "cache"
V1_DIR = HERE.parent / "r3d_v1_molecular_resonance"
sys.path.insert(0, str(V1_DIR))

from protonation_engine_v1_1 import protonate_molecule_zero_nn

ALLOWED_ELEMENTS: Set[int] = {1, 5, 6, 7, 8, 9, 15, 16, 17, 35, 53}


def largest_fragment_smiles(smi: str) -> str | None:
    mol = Chem.MolFromSmiles(smi)
    if mol is None:
        return None
    frags = Chem.GetMolFrags(mol, asMols=True, sanitizeFrags=True)
    if not frags:
        return None
    best = max(frags, key=lambda m: (m.GetNumHeavyAtoms(), Chem.MolToSmiles(m, canonical=True)))
    return Chem.MolToSmiles(best, isomericSmiles=True, canonical=True)


def bm_scaffold_info(mol: Chem.Mol) -> tuple[str, int]:
    try:
        sc = MurckoScaffold.GetScaffoldForMol(mol)
        if sc is None or sc.GetNumHeavyAtoms() == 0:
            return "", 0
        return Chem.MolToSmiles(sc, canonical=True), int(sc.GetRingInfo().NumRings())
    except Exception:
        return "", 0


def main() -> None:
    # 1. Load cached ChEMBL mechanisms
    mechs = []
    for p in sorted(V2_CACHE.glob("chembl_mech_*.json")):
        mechs.extend(json.loads(p.read_text()).get("mechanisms", []))
    mol_targets: Dict[str, Set[str]] = defaultdict(set)
    for m in mechs:
        if m.get("molecular_mechanism") == 1 and m.get("target_chembl_id") and m.get("molecule_chembl_id"):
            if str(m.get("mechanism_of_action", "")).lower() != "unknown":
                mol_targets[m["molecule_chembl_id"]].add(m["target_chembl_id"])
    single_tgt = {mid: next(iter(ts)) for mid, ts in mol_targets.items() if len(ts) == 1}

    # 2. Load target metadata -> restrict strictly to SINGLE PROTEIN
    targets: Dict[str, Dict[str, Any]] = {}
    for p in sorted(CACHE.glob("chembl_targets_*.json")):
        for t in json.loads(p.read_text()).get("targets", []):
            targets[t["target_chembl_id"]] = t
    sp_targets = {tid: t for tid, t in targets.items() if t.get("target_type") == "SINGLE PROTEIN"}
    print(f"Loaded {len(targets)} targets -> {len(sp_targets)} SINGLE PROTEIN targets", flush=True)

    # 3. Load fetched molecules & filter strictly
    raw_mols: Dict[str, Dict[str, Any]] = {}
    for p in sorted(CACHE.glob("chembl_mols_*.json")):
        for m in json.loads(p.read_text()).get("molecules", []):
            raw_mols[m["molecule_chembl_id"]] = m
    print(f"Loaded {len(raw_mols)} raw molecules", flush=True)

    candidates: List[Dict[str, Any]] = []
    seen_ik27: Set[str] = set()
    drop_reasons: Counter = Counter()

    for mid in sorted(raw_mols.keys()):
        tid = single_tgt.get(mid)
        if tid not in sp_targets:
            drop_reasons["not_single_protein"] += 1
            continue
        m = raw_mols[mid]
        if m.get("molecule_type") != "Small molecule":
            drop_reasons["not_small_molecule"] += 1
            continue
        structs = m.get("molecule_structures") or {}
        raw_smi = structs.get("canonical_smiles")
        if not raw_smi:
            drop_reasons["no_smiles"] += 1
            continue
        smi = largest_fragment_smiles(raw_smi)
        if not smi:
            drop_reasons["rdkit_parse_fail"] += 1
            continue
        mol = Chem.MolFromSmiles(smi)
        if mol is None:
            drop_reasons["rdkit_parse_fail"] += 1
            continue
        n_heavy = mol.GetNumHeavyAtoms()
        if not (4 <= n_heavy <= 50):
            drop_reasons["size_out_of_range"] += 1
            continue
        if any(a.GetAtomicNum() not in ALLOWED_ELEMENTS for a in mol.GetAtoms()):
            drop_reasons["element_outside_whitelist"] += 1
            continue
        ik27 = Chem.MolToInchiKey(mol)
        if not ik27 or len(ik27) < 14:
            drop_reasons["no_inchikey"] += 1
            continue
        if ik27 in seen_ik27:
            drop_reasons["duplicate_ik27"] += 1
            continue
        # Protonate at pH 7.4 and verify MMFF94s validity!
        try:
            mp, pinfo = protonate_molecule_zero_nn(smi, target_ph=7.4)
            mh = Chem.AddHs(mp)
            mmff = AllChem.MMFFGetMoleculeProperties(mh, mmffVariant="MMFF94s")
            if mmff is None:
                drop_reasons["mmff94s_fail"] += 1
                continue
        except Exception:
            drop_reasons["protonation_or_mmff_exc"] += 1
            continue

        seen_ik27.add(ik27)
        bm_smi, bm_rings = bm_scaffold_info(mol)
        candidates.append({
            "chembl_id": mid,
            "subject": m.get("pref_name") or mid,
            "smiles": smi,
            "target_chembl_id": tid,
            "target_name": sp_targets[tid].get("pref_name") or tid,
            "max_phase": m.get("max_phase"),
            "n_heavy": int(n_heavy),
            "ik27": ik27,
            "ik14": ik27[:14],
            "bm_scaffold": bm_smi,
            "bm_scaffold_n_rings": bm_rings,
        })

    print(f"Clean deduplicated small-molecule SINGLE PROTEIN candidates: {len(candidates)}", flush=True)
    print("Drop reasons:", dict(drop_reasons), flush=True)

    # 4. Non-chaining cluster assignment (Union-Find on ik14, multi-ring BM, ECFP4 >= 0.40)
    N_all = len(candidates)
    gen4 = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)
    fps = [gen4.GetFingerprint(Chem.MolFromSmiles(c["smiles"])) for c in candidates]

    parent = list(range(N_all))
    def find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x
    def union(x: int, y: int) -> None:
        rx, ry = find(x), find(y)
        if rx != ry:
            parent[ry] = rx

    by_ik14: Dict[str, List[int]] = defaultdict(list)
    by_bm2: Dict[str, List[int]] = defaultdict(list)
    for i, c in enumerate(candidates):
        by_ik14[c["ik14"]].append(i)
        if c["bm_scaffold"] and c["bm_scaffold_n_rings"] >= 2:
            by_bm2[c["bm_scaffold"]].append(i)
    for grp in by_ik14.values():
        for j in grp[1:]:
            union(grp[0], j)
    for grp in by_bm2.values():
        for j in grp[1:]:
            union(grp[0], j)
    for i in range(N_all):
        sims = DataStructs.BulkTanimotoSimilarity(fps[i], fps[i + 1 :])
        for off, s in enumerate(sims):
            if s >= 0.40:
                union(i, i + 1 + off)

    roots = [find(i) for i in range(N_all)]
    uniq_roots = sorted(set(roots))
    rmap = {r: idx for idx, r in enumerate(uniq_roots)}
    for i, c in enumerate(candidates):
        c["cluster_id"] = rmap[roots[i]]

    # 5. Keep targets with >= 12 molecules AND >= 5 distinct scaffold clusters!
    tgt_items: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for c in candidates:
        tgt_items[c["target_chembl_id"]].append(c)
    elig_targets = sorted(
        tid for tid, lst in tgt_items.items()
        if len(lst) >= 12 and len({x["cluster_id"] for x in lst}) >= 5
    )
    final_items = [c for c in candidates if c["target_chembl_id"] in set(elig_targets)]
    # Re-index cluster_ids contiguously
    cl_uniq = sorted({c["cluster_id"] for c in final_items})
    cl_map = {old: new for new, old in enumerate(cl_uniq)}
    for c in final_items:
        c["cluster_id"] = cl_map[c["cluster_id"]]

    cl_sizes = Counter(c["cluster_id"] for c in final_items)
    max_cl_frac = max(cl_sizes.values()) / len(final_items)

    # Verify strict novel-scaffold invariant (max cross-cluster ECFP4 < 0.40)
    fps_f = [gen4.GetFingerprint(Chem.MolFromSmiles(c["smiles"])) for c in final_items]
    max_cross_t4 = 0.0
    for i in range(len(final_items)):
        sims = DataStructs.BulkTanimotoSimilarity(fps_f[i], fps_f[i + 1 :])
        ci = final_items[i]["cluster_id"]
        for off, s in enumerate(sims):
            if final_items[i + 1 + off]["cluster_id"] != ci and s > max_cross_t4:
                max_cross_t4 = float(s)
    assert max_cross_t4 < 0.40, f"Cross-cluster ECFP4 leak: {max_cross_t4}"

    out = {
        "version": "r3d_v3_single_protein_cohort_3.0.0",
        "data_attribution": "Data from the ChEMBL Database (https://chembl.gitbook.io/chembl-interface-documentation/about).",
        "N": len(final_items),
        "n_targets": len(elig_targets),
        "n_clusters": len(cl_uniq),
        "chance_bal_acc": round(1.0 / len(elig_targets), 5),
        "max_cluster_frac": round(max_cl_frac, 4),
        "max_cross_cluster_ecfp4": round(max_cross_t4, 6),
        "allowed_elements": sorted(ALLOWED_ELEMENTS),
        "targets": [
            {
                "target_chembl_id": tid,
                "target_name": sp_targets[tid].get("pref_name") or tid,
                "n_drugs": sum(1 for x in final_items if x["target_chembl_id"] == tid),
                "n_clusters": len({x["cluster_id"] for x in final_items if x["target_chembl_id"] == tid}),
            }
            for tid in elig_targets
        ],
        "items": final_items,
    }
    out_p = CACHE / "r3d_v3_single_protein_cohort.json"
    out_p.write_text(json.dumps(out, indent=2) + "\n")
    print(f"\n[SAVED] {out_p}")
    print(f"  N={out['N']} drugs | {out['n_targets']} SINGLE PROTEIN targets | {out['n_clusters']} clusters | max_cl_frac={out['max_cluster_frac']:.4f} | max_cross_ECFP4={out['max_cross_cluster_ecfp4']:.4f}")
    for t in out["targets"]:
        print(f"    {t['target_chembl_id']:14s} n={t['n_drugs']:3d} clus={t['n_clusters']:2d}  {t['target_name']}")


if __name__ == "__main__":
    main()
