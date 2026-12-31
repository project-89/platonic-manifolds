"""Complete M3D-27 (joint3d01) historical exclusion universe.

Extends `build_tare3d_exclusion_universe` (M2D-L1..L20 + dev shards 001..003/043 + M3D-01..M3D-25
+ M3D-22 superseded R1-R3 + M3D-25 R1) with:
  1. Every retained & audited M3D-26 (`tare3d01`) split from `results/molecular_3d_reconstructed/tare3d01/cohort_lock.json`.
  2. All 900 pairs (1,800 SMILES + scaffolds) from `results/molecular_2d_cross_generalization/fresh_pairs.json`
     (M2D-L16 / M2D-L19A / M3D-27 frontier reconnaissance panel).
  3. Recompiled stereo-blind ECFP4 reference fingerprints over the complete flat SMILES union.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, Sequence

from rdkit import Chem, RDLogger

from .adapter import RESULTS, ROOT, digest, require
from .ring3d_cohort import _multiring_murcko, _standardize_parent_ik14, _strip_stereo, compile_ecfp4_fps
from .tare3d_exclusions import build_tare3d_exclusion_universe

RDLogger.DisableLog("rdApp.*")

M3D26_COHORT_LOCK = RESULTS / "tare3d01" / "cohort_lock.json"
M2D_L16_FRESH_PAIRS = ROOT / "results" / "molecular_2d_cross_generalization" / "fresh_pairs.json"


def build_joint3d_exclusion_universe(workers: int = 8) -> Dict[str, object]:
    """Assemble the complete M3D-27 exclusion universe across all prior 2D and 3D studies."""
    base = build_tare3d_exclusion_universe(workers=workers)

    excl_ik14 = set(base["excl_ik14"])
    excl_flat = set(base["excl_flat"])
    excl_mr = set(base["excl_mr"])
    prior_flat_list = sorted(excl_flat)
    prior_flat_set = set(prior_flat_list)
    n_base_flat = len(prior_flat_list)

    def _add_smiles(smis: Sequence[str], extra_ik14: Sequence[str] = (), extra_mr: Sequence[str] = ()) -> int:
        added = 0
        for s in smis:
            if not s:
                continue
            m = Chem.MolFromSmiles(str(s))
            if m is None:
                continue
            mf = _strip_stereo(m)
            fs = Chem.MolToSmiles(mf, isomericSmiles=False, canonical=True)
            if fs not in prior_flat_set:
                prior_flat_set.add(fs)
                prior_flat_list.append(fs)
                excl_flat.add(fs)
                added += 1
            ik = Chem.MolToInchiKey(mf)[:14]
            if ik:
                excl_ik14.add(ik)
            std = _standardize_parent_ik14(mf)
            if std:
                excl_ik14.add(std)
            mr = _multiring_murcko(mf)
            if mr:
                excl_mr.add(mr)
        for k in extra_ik14:
            if k:
                excl_ik14.add(str(k)[:14])
        for mr in extra_mr:
            if mr:
                excl_mr.add(str(mr))
        return added

    # 1. All M3D-26 (tare3d01) splits
    require(M3D26_COHORT_LOCK.exists(), f"Missing M3D-26 cohort_lock.json: {M3D26_COHORT_LOCK}")
    m26 = json.loads(M3D26_COHORT_LOCK.read_text(encoding="utf-8"))
    m26_smis = []
    m26_iks = []
    m26_mrs = []
    for sp in m26["splits"].values():
        m26_smis.extend(sp.get("flat_smis", []))
        m26_iks.extend(sp.get("ik14s", []))
        m26_mrs.extend(sp.get("multirings", []))
    n_m26_added = _add_smiles(m26_smis, extra_ik14=m26_iks, extra_mr=m26_mrs)

    # 2. All 900 pairs of M2D-L16 / L19A / frontier probe `fresh_pairs.json`
    require(M2D_L16_FRESH_PAIRS.exists(), f"Missing M2D-L16 fresh_pairs.json: {M2D_L16_FRESH_PAIRS}")
    l16_pairs = json.loads(M2D_L16_FRESH_PAIRS.read_text(encoding="utf-8"))
    require(len(l16_pairs) == 900, f"Expected 900 pairs in fresh_pairs.json, got {len(l16_pairs)}")
    l16_smis = []
    l16_iks = []
    l16_mrs = []
    for p in l16_pairs:
        l16_smis.extend(p.get("smiles", []))
        for k in p.get("key", []):
            if k:
                l16_iks.append(str(k)[:14])
        sc = p.get("scaffold")
        if sc:
            l16_smis.append(sc)
            l16_mrs.append(sc)
    n_l16_added = _add_smiles(l16_smis, extra_ik14=l16_iks, extra_mr=l16_mrs)

    print(
        f"[excl-m3d27] Compiling stereo-blind ECFP4 reference over {len(prior_flat_list)} unique flat SMILES "
        f"(base_m3d26={n_base_flat}, +M3D26={n_m26_added}, +L16_fresh_pairs={n_l16_added}; "
        f"identity coverage: {len(excl_ik14)} ik14, {len(excl_mr)} multiring)...",
        flush=True,
    )
    ecfp4_fps, ecfp4_gen = compile_ecfp4_fps(prior_flat_list)
    cov = dict(base["coverage_breakdown"])
    cov.update({
        "n_m3d26_added_flat": n_m26_added,
        "n_l16_fresh_pairs_added_flat": n_l16_added,
        "m3d26_cohort_lock_sha256": digest(M3D26_COHORT_LOCK),
        "m2d_l16_fresh_pairs_sha256": digest(M2D_L16_FRESH_PAIRS),
        "n_total_fingerprint_ref_flat": len(prior_flat_list),
        "n_total_identity_ik14": len(excl_ik14),
        "n_total_identity_multiring": len(excl_mr),
    })
    return {
        "excl_ik14": excl_ik14,
        "excl_flat": excl_flat,
        "excl_mr": excl_mr,
        "ecfp4_fps": ecfp4_fps,
        "ecfp4_gen": ecfp4_gen,
        "coverage_breakdown": cov,
    }
