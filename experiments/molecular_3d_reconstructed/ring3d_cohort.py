"""Outcome-blind M3D-23 (ring3d01) cohort miner, M3D-22 exact 4,700-molecule exclusion
verifier, Cremer-Pople-free conformer builder, and 9-split structural-component sealer.

Key M3D-23 scientific upgrades over M3D-22 (Astra Stage-1 Co-Design):
  1. Strictly untouched PubChem-124M shards (shard_069.parquet .. shard_093.parquet).
  2. Complete exclusion universe:
       - M2D L1-L9 (125,652 keys + 78,068 scaffolds) + M2D-L16 + M3D-01..M3D-21
       - Strengthened dev shards (shard_001..003, 043): extracts BOTH InChI AND raw-SMILES ik14/parent
       - Exact cryptographically verified 4,700 M3D-22 retained molecules (all 1,100 pairs + all 3,600
         anchors verified bit-for-bit against all 21 split SHA-256 hashes in stereo3d01/cohort_lock.json!)
  3. REMOVED all Cremer-Pople mean-plane projection rejection rules from Cohort B conformer inclusion!
     Keeps ONLY independent topological ring parity + ETKDGv3 + converged MMFF94 + post-optimization
     tetrahedral stereochemistry verification. Computes Cremer-Pople projections strictly POST-inclusion.
  4. Clean 9-split structural-component disjointness (ECFP4 < 0.40, 0 shared ik14/std_ik14/flat/multiring):
       - A_anchor (1024), A_cal (160 pairs), A_test (240 pairs + 60 indep-seed)
       - B_anchor_unlabeled (200 singletons, 40/cell, strictly label-blind!)
       - B_test_single (250 pairs, exact equal 50/cell with 50->40->30 fallback, n_tuples==1, logging spectator_core & heterocycle)
       - B_test_distractor (up to 50 multi-core/multi-tuple challenge pairs, n_tuples>=2, other stereo held fixed)
       - C_anchor (512), C_cal (128 pairs), C_test (200 pairs, mirror + indep conformers)
  5. Stores FULL identity manifests for ALL 9 splits (including all anchors) in cohort_lock.json.

Outcome-blind: zero LLM calls, zero held-out predictive evaluation.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
import gzip
import hashlib
import json
import math
import os
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import pyarrow.parquet as pq
from huggingface_hub import hf_hub_download
from rdkit import Chem, DataStructs, RDLogger
from rdkit.Chem import AllChem, rdFingerprintGenerator
from rdkit.Chem.MolStandardize import rdMolStandardize
from rdkit.Chem.Scaffolds import MurckoScaffold

from .adapter import HERE, RESULTS, ROOT, digest, require
from .ring3d_physics import (
    build_stereo_blind_graph_2d,
    extract_m3d23_molecule_features,
    extract_stereo_blind_cores,
)
from .stereo3d_cohort import (
    ALLOWED_Z,
    K_CONF,
    MAX_EMBED_ATTEMPTS,
    MMFF_MAX_ITERS,
    _conformer_min_d3_diff,
    _has_cohort_b_ring_motif,
    _multiring_murcko,
    _perm_sign,
    _pick_canonical_iso,
    _reflect_mol_x,
    _seed_u31,
    _sha256_str,
    _sorted_keys_sha,
    _standardize_parent_ik14,
    _strip_stereo,
    align_partner_mols,
    build_joint_components,
    classify_smiles_candidate as classify_m3d22_smiles,
    cremer_pople_projections,
    ring_topological_cis_trans,
)
from .stereo3d_physics import extract_blind_2d, extract_desc_15d

RDLogger.DisableLog("rdApp.*")

MANIFEST_PATH = HERE / "ring3d_inputs.sha256"
SOURCES_PATH = HERE / "ring3d_sources.json"
AMEND_SOURCES_PATH = HERE / "ring3d_amendment_sources.json"
EXPECTED_SOURCES_SHA256 = "f0cf4cf81ff1ba4f258744f2fe28f374f546fe7107aa3533ee1d7bce38222f35"
EXPECTED_AMEND_SOURCES_SHA256 = "3629a61c75bb783b2071dd1cfc11272e0a9370396469635f2f24af108c51ea69"
# Pinned at Commit 1 lock of ring3d_inputs.sha256
EXPECTED_MANIFEST_SHA256: Optional[str] = "d93998879d5cbb01400e1fe982d957786ddf8151bd9a790bcf1c804c6c7f668b"

OUT_DIR = RESULTS / "ring3d01"
M3D22_DIR = RESULTS / "stereo3d01"

# Preregistered M3D-23 lean targets (Astra Stage-1 Co-Design Sec. 2)
TARGET_A_ANCHOR = 1024  # 512 E + 512 Z
TARGET_A_CAL = 160
TARGET_A_TEST = 240
TARGET_A_INDEP_SEED_N = 60

B_CELLS = ((5, 1), (5, 2), (6, 1), (6, 2), (6, 3))
TARGET_B_ANCHOR_PER_CELL = 40  # 200 total, strictly label-blind
TARGET_B_TEST_PER_CELL_LADDER = (50, 40, 30)  # exact equal count across all 5 cells
TARGET_B_DISTRACTOR_MAX = 50

TARGET_C_ANCHOR = 512  # 256 R + 256 S
TARGET_C_CAL = 128
TARGET_C_TEST = 200

# Pre-stopping pool thresholds over untouched shards (strictly AFTER ECFP4 < 0.40 & dev-scaffold exclusion!)
POOL_STOP_A_PAIRS = 580
POOL_STOP_B_SINGLE_PER_CELL = 95
POOL_STOP_B_ANC_PER_CELL = 110
POOL_STOP_C_PAIRS = 480
POOL_STOP_A_ANCHORS_SIDE = 850
POOL_STOP_C_ANCHORS_SIDE = 500


def verify_ring3d_sources() -> dict:
    src_sha = digest(SOURCES_PATH)
    require(
        src_sha == EXPECTED_SOURCES_SHA256,
        f"ring3d_sources.json mismatch: {src_sha} != {EXPECTED_SOURCES_SHA256}",
    )
    sources = json.loads(SOURCES_PATH.read_text(encoding="utf-8"))
    for rel, exp in sources["additional_repo_exclusion_sources_sha256"].items():
        act = digest(ROOT / rel)
        require(act == exp, f"Exclusion source SHA-256 mismatch for {rel}: {act} != {exp}")
    for rel, exp in sources["lean_pins"].items():
        act = digest(ROOT / rel)
        require(act == exp, f"Lean pin SHA-256 mismatch for {rel}: {act} != {exp}")
    for rel, exp in sources["prior_m3d22_pins"].items():
        if isinstance(exp, str) and "/" in rel:
            act = digest(ROOT / rel)
            require(act == exp, f"Prior M3D-22 pin SHA-256 mismatch for {rel}: {act} != {exp}")
    return sources


def verify_ring3d_amendment_sources(sources: dict) -> Tuple[dict, str]:
    require(AMEND_SOURCES_PATH.exists(), f"Missing {AMEND_SOURCES_PATH}")
    amend_sha = digest(AMEND_SOURCES_PATH)
    require(
        amend_sha == EXPECTED_AMEND_SOURCES_SHA256,
        f"ring3d_amendment_sources.json mismatch: {amend_sha} != {EXPECTED_AMEND_SOURCES_SHA256}",
    )
    amend = json.loads(AMEND_SOURCES_PATH.read_text(encoding="utf-8"))
    require(amend.get("amendment_id") == "M3D-23-AMEND-V1", f"Unexpected amendment_id: {amend.get('amendment_id')}")
    require(amend.get("dataset") == sources["dataset"], "Amendment dataset mismatch")
    require(amend.get("revision") == sources["revision"], "Amendment revision mismatch")
    ext_keys = set(amend["untouched_extension_shards"].keys())
    require(len(ext_keys) == 31, f"Expected 31 extension shards, got {len(ext_keys)}")
    for blk_name in ("untouched_shards", "m3d22_scanned_shards_excluded", "development_excluded_shards_sha256"):
        overlap = ext_keys & set(sources[blk_name].keys())
        require(len(overlap) == 0, f"Amendment extension shards overlap {blk_name}: {sorted(overlap)}")
    return amend, amend_sha


def compile_ecfp4_fps(flat_smis: Sequence[str]):
    """Compile stereo-blind ECFP4 (Morgan radius=2, 2048-bit, includeChirality=False) bit vectors."""
    gen = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048, includeChirality=False)
    fps = []
    for smi in flat_smis:
        m = Chem.MolFromSmiles(smi)
        require(m is not None, f"Invalid flat_smi in ECFP4 reference compilation: {smi}")
        fps.append(gen.GetFingerprint(m))
    return fps, gen


def max_ecfp4_against_ref(flat_smi: str, ref_fps: Sequence, fp_gen=None) -> float:
    """Exact max stereo-blind ECFP4 Tanimoto similarity of flat_smi against a reference fingerprint list."""
    if not ref_fps:
        return 0.0
    if fp_gen is None:
        fp_gen = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048, includeChirality=False)
    m = Chem.MolFromSmiles(flat_smi)
    require(m is not None, f"Invalid flat_smi for ECFP4 check: {flat_smi}")
    fp = fp_gen.GetFingerprint(m)
    sims = DataStructs.BulkTanimotoSimilarity(fp, ref_fps)
    return float(max(sims)) if sims else 0.0


def verify_ring3d_inputs() -> Tuple[Dict[str, str], dict]:
    sources = verify_ring3d_sources()
    require(MANIFEST_PATH.exists(), f"Missing {MANIFEST_PATH}")
    if EXPECTED_MANIFEST_SHA256 is not None:
        man_sha = digest(MANIFEST_PATH)
        require(
            man_sha == EXPECTED_MANIFEST_SHA256,
            f"ring3d_inputs.sha256 mismatch: {man_sha} != {EXPECTED_MANIFEST_SHA256}",
        )
    entries: Dict[str, str] = {}
    for line in MANIFEST_PATH.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        expected, rel = line.split()
        actual = digest(ROOT / rel)
        require(actual == expected, f"M3D-23 input SHA-256 mismatch for {rel}: {actual} != {expected}")
        entries[rel] = actual
    require(len(entries) >= 10, f"Unexpectedly few entries in ring3d_inputs.sha256: {len(entries)}")
    return entries, sources


# ---------------------------------------------------------------------------
# Strengthened Dev-Shard Exclusion + Exact 4,700 M3D-22 Retained Recovery
# ---------------------------------------------------------------------------

def _dev_shard_strengthened_chunk(
    pair_chunk: Sequence[Tuple[Optional[str], Optional[str]]],
) -> Tuple[List[str], List[str], List[str], int, int, int, int, int, int]:
    """Unconditionally extract BOTH baseline M3D-22 ik14 keys AND unconditional raw-SMILES ik14
    + nonempty multiring (>=2 rings) Murcko scaffolds across EVERY parseable row (resolving P0-2 & P1-1!).
    """
    base_out: List[str] = []
    extra_out: List[str] = []
    mr_out: List[str] = []
    n_inchi = 0
    n_smi_fb = 0
    n_smi_parsed = 0
    n_smi_unparseable = 0
    n_extra_smi = 0
    n_parent_added = 0

    for smi, inc in pair_chunk:
        raw_ik = ""
        inc_str = inc if (isinstance(inc, str) and inc.startswith("InChI=")) else ""
        smi_str = smi if (isinstance(smi, str) and smi) else ""
        if inc_str:
            try:
                ik = Chem.InchiToInchiKey(inc_str)
                if ik and len(ik) >= 14:
                    raw_ik = ik[:14]
                    base_out.append(raw_ik)
                    n_inchi += 1
            except Exception:
                pass

        # UNCONDITIONAL raw-SMILES parse on EVERY non-empty SMILES row (zero bypassed rows!)
        flat = None
        if smi_str:
            mol = Chem.MolFromSmiles(smi_str)
            if mol is not None:
                n_smi_parsed += 1
                flat = _strip_stereo(mol)
                try:
                    ik_s = Chem.MolToInchiKey(flat)[:14]
                    if ik_s:
                        if not raw_ik:
                            raw_ik = ik_s
                            base_out.append(ik_s)
                            n_smi_fb += 1
                        elif ik_s != raw_ik:
                            extra_out.append(ik_s)
                            n_extra_smi += 1
                except Exception:
                    pass
                # P0-2: Extract nonempty multiring (>=2 rings) Murcko scaffold unconditionally!
                if int(flat.GetRingInfo().NumRings()) >= 2:
                    mr = _multiring_murcko(flat)
                    if mr:
                        mr_out.append(mr)
            else:
                n_smi_unparseable += 1

        inc_parts = inc_str.split("/") if inc_str else []
        inc_needs_parent = bool(
            len(inc_parts) > 1 and ("." in inc_parts[1] or "/q" in inc_str or "/p" in inc_str)
        )
        smi_needs_parent = bool(
            smi_str and ("." in smi_str or "+" in smi_str or ("[" in smi_str and "-" in smi_str))
        )
        if smi_needs_parent or inc_needs_parent:
            if flat is None and inc_str:
                try:
                    mol_i = Chem.MolFromInchi(inc_str)
                    if mol_i is not None:
                        flat = _strip_stereo(mol_i)
                except Exception:
                    flat = None
            if flat is not None:
                std = _standardize_parent_ik14(flat)
                if std and std != raw_ik:
                    base_out.append(std)
                    n_parent_added += 1
    return base_out, extra_out, mr_out, n_inchi, n_smi_fb, n_smi_parsed, n_smi_unparseable, n_extra_smi, n_parent_added


def _sig_2d_bytes(ap: np.ndarray, tt: np.ndarray, d15: np.ndarray) -> bytes:
    return (
        np.packbits(ap.astype(np.uint8)).tobytes()
        + np.packbits(tt.astype(np.uint8)).tobytes()
        + np.round(d15.astype(np.float64), 5).tobytes()
    )


def _m3d22_anchor_recovery_chunk(
    args_tuple: Tuple[Sequence[str], set, set],
) -> List[Tuple[str, str, str, bytes]]:
    """Worker: quickly screen shard_044..068 rows against exact (heavy, rings, round(MW,2))
    target signatures of M3D-22's 3,600 anchors (2,400 A_anchor + 1,200 C_anchor).
    """
    from rdkit.Chem import Descriptors

    smis, target_prefilter_A, target_prefilter_C = args_tuple
    ap_gen = rdFingerprintGenerator.GetAtomPairGenerator(fpSize=2048, includeChirality=False)
    tt_gen = rdFingerprintGenerator.GetTopologicalTorsionGenerator(fpSize=2048, includeChirality=False)
    hits: List[Tuple[str, str, str, bytes]] = []
    for smi in smis:
        if not isinstance(smi, str):
            continue
        cls = classify_m3d22_smiles(smi)
        if cls is None:
            continue
        cohort, label, iso_smi, meta = cls
        if cohort == "A":
            if meta.get("has_b_ring_motif", False):
                continue
        elif cohort != "C":
            continue
        mol = Chem.MolFromSmiles(iso_smi)
        if mol is None:
            continue
        key_pre = (int(mol.GetNumHeavyAtoms()), int(mol.GetRingInfo().NumRings()), round(float(Descriptors.MolWt(mol)), 2))
        if cohort == "A" and key_pre not in target_prefilter_A:
            continue
        if cohort == "C" and key_pre not in target_prefilter_C:
            continue
        flat = _strip_stereo(mol)
        ap = ap_gen.GetFingerprintAsNumPy(flat).astype(np.uint8)
        tt = tt_gen.GetFingerprintAsNumPy(flat).astype(np.uint8)
        d15 = extract_desc_15d(flat)
        sig = _sig_2d_bytes(ap, tt, d15)
        flat_smi = Chem.MolToSmiles(flat, isomericSmiles=False, canonical=True)
        hits.append((cohort, label, flat_smi, sig))
    return hits


def recover_and_verify_m3d22_retained_4700(
    sources: dict,
    workers: int = 6,
    cache_path: Optional[Path] = None,
) -> Dict[str, object]:
    """Recover ALL 4,700 M3D-22 retained molecules (1,100 pairs + 3,600 anchors) and verify
    ALL 21/21 split SHA-256 seals (ik14_sha256, flat_smi_sha256, ordered_flat_sha256) against
    results/molecular_3d_reconstructed/stereo3d01/cohort_lock.json!
    """
    m22_lock_path = M3D22_DIR / "cohort_lock.json"
    m22_bundle_path = M3D22_DIR / "cohort_bundle.npz"
    m22_lock = json.loads(m22_lock_path.read_text(encoding="utf-8"))

    if cache_path is not None and cache_path.exists():
        cached = json.loads(gzip.decompress(cache_path.read_bytes()).decode("utf-8"))
        # Always re-verify ALL 21 split SHA-256 seals against M3D-22 cohort_lock.json!
        _verify_all_21_m3d22_seals(cached["splits"], m22_lock)
        return cached

    # 1. Exact 1,100 pair splits directly from stereo3d01/cohort_lock.json
    splits_out: Dict[str, List[dict]] = {}
    for sp_name in ("A_cal", "A_test", "B_test", "C_cal", "C_test"):
        recs = []
        for item in m22_lock["manifests"][sp_name]:
            flat_smi = item["flat_smi"]
            m = Chem.MolFromSmiles(flat_smi)
            require(m is not None, f"Bad M3D-22 flat_smi: {flat_smi}")
            recs.append({
                "flat_smi": flat_smi,
                "ik14": item["ik14"],
                "std_ik14": _standardize_parent_ik14(m),
                "mr": _multiring_murcko(m),
            })
        splits_out[sp_name] = recs

    # 2. Build exact 2D signature tables for M3D-22's 2,400 A_anchor and 1,200 C_anchor from cohort_bundle.npz
    bundle = np.load(m22_bundle_path)
    target_A_sigs: Dict[bytes, List[int]] = defaultdict(list)
    pref_A: set = set()
    A_ap = bundle["A_anchor__Blind_2D_ap"]
    A_tt = bundle["A_anchor__Blind_2D_tt"]
    A_d15 = bundle["A_anchor__desc_15d"]
    A_lbl = bundle["A_anchor__labels"]
    for i in range(len(A_lbl)):
        s = _sig_2d_bytes(A_ap[i], A_tt[i], A_d15[i])
        target_A_sigs[s].append(i)
        pref_A.add((int(round(A_d15[i, 9])), int(round(A_d15[i, 6])), round(float(A_d15[i, 0]), 2)))

    target_C_sigs: Dict[bytes, List[int]] = defaultdict(list)
    pref_C: set = set()
    C_ap = bundle["C_anchor__Blind_2D_ap"]
    C_tt = bundle["C_anchor__Blind_2D_tt"]
    C_d15 = bundle["C_anchor__desc_15d"]
    C_lbl = bundle["C_anchor__labels"]
    for i in range(len(C_lbl)):
        s = _sig_2d_bytes(C_ap[i], C_tt[i], C_d15[i])
        target_C_sigs[s].append(i)
        pref_C.add((int(round(C_d15[i, 9])), int(round(C_d15[i, 6])), round(float(C_d15[i, 0]), 2)))

    # Scan M3D-22's exact 25 scanned shards (shard_044..068) to recover exact anchor SMILES
    found_A_by_sig: Dict[bytes, set] = defaultdict(set)
    found_C_by_sig: Dict[bytes, set] = defaultdict(set)
    repo_id = sources["dataset"]
    revision = sources["revision"]
    m22_shards = sorted(sources["m3d22_scanned_shards_excluded"].items())

    print(f"      Recovering M3D-22 3,600 anchor identities from {len(m22_shards)} cached M3D-22 shards...", flush=True)
    with ProcessPoolExecutor(max_workers=workers) as ex:
        for sname, exp_sha in m22_shards:
            lp = Path(
                hf_hub_download(
                    repo_id=repo_id,
                    filename=f"data/{sname}",
                    repo_type="dataset",
                    revision=revision,
                )
            )
            require(digest(lp) == exp_sha, f"M3D-22 shard SHA mismatch for {sname}")
            tbl = pq.read_table(lp, columns=["SMILES"])
            smis = tbl.column("SMILES").to_pylist()
            ch_sz = max(8000, (len(smis) + workers * 4 - 1) // (workers * 4))
            tasks = [(smis[i : i + ch_sz], pref_A, pref_C) for i in range(0, len(smis), ch_sz)]
            for res in ex.map(_m3d22_anchor_recovery_chunk, tasks):
                for cohort, label, flat_smi, sig in res:
                    if cohort == "A" and sig in target_A_sigs:
                        found_A_by_sig[sig].add((label, flat_smi))
                    elif cohort == "C" and sig in target_C_sigs:
                        found_C_by_sig[sig].add((label, flat_smi))
            print(
                f"      [m3d22-rec] {sname}: A_sigs={len(found_A_by_sig)}/{len(target_A_sigs)}, "
                f"C_sigs={len(found_C_by_sig)}/{len(target_C_sigs)}",
                flush=True,
            )

    # Reconstruct exact ordered A_anchor (2400) and C_anchor (1200) matching M3D-22 hash ordering!
    def _reconstruct_anchor_split(
        target_sigs: Dict[bytes, List[int]],
        found_by_sig: Dict[bytes, set],
        lbl_arr: np.ndarray,
        pos_lbl: str,
        neg_lbl: str,
        salt_pos: str,
        salt_neg: str,
    ) -> List[dict]:
        n_tot = len(lbl_arr)
        ordered: List[Optional[str]] = [None] * n_tot
        for sig, idxs in target_sigs.items():
            cands = found_by_sig.get(sig, set())
            for row_i in idxs:
                want_lbl = pos_lbl if int(lbl_arr[row_i]) == 1 else neg_lbl
                salt = salt_pos if want_lbl == pos_lbl else salt_neg
                # Candidate flat_smis with the matching label (and not already used for another row)
                lbl_smis = sorted(
                    {fs for (lb, fs) in cands if lb == want_lbl},
                    key=lambda s: _sha256_str(f"{salt}|{s}"),
                )
                require(len(lbl_smis) >= 1, f"Failed to recover M3D-22 anchor row {row_i} ({want_lbl})")
                if len(idxs) == 1:
                    ordered[row_i] = lbl_smis[0]
                else:
                    # Assign in exact M3D-22 deterministic hash order
                    used = {ordered[j] for j in idxs if ordered[j] is not None}
                    pick = next((s for s in lbl_smis if s not in used), lbl_smis[0])
                    ordered[row_i] = pick
        recs = []
        for fs in ordered:
            require(fs is not None, "Unresolved anchor slot")
            m = Chem.MolFromSmiles(fs)
            recs.append({
                "flat_smi": fs,
                "ik14": Chem.MolToInchiKey(m)[:14],
                "std_ik14": _standardize_parent_ik14(m),
                "mr": _multiring_murcko(m),
            })
        return recs

    splits_out["A_anchor"] = _reconstruct_anchor_split(
        target_A_sigs, found_A_by_sig, A_lbl, "E", "Z", "M3D-22/A/ancE_ord", "M3D-22/A/ancZ_ord"
    )
    splits_out["C_anchor"] = _reconstruct_anchor_split(
        target_C_sigs, found_C_by_sig, C_lbl, "R", "S", "M3D-22/C/ancR_ord", "M3D-22/C/ancS_ord"
    )

    # Hard cryptographic proof: verify ALL 21/21 split hashes match stereo3d01/cohort_lock.json!
    _verify_all_21_m3d22_seals(splits_out, m22_lock)
    total_n = sum(len(v) for v in splits_out.values())
    require(total_n == 4700, f"Expected exactly 4700 M3D-22 retained molecules, got {total_n}")

    payload = {
        "m3d22_cohort_lock_sha256": digest(m22_lock_path),
        "n_total": total_n,
        "verified_seals": 21,
        "splits": splits_out,
    }
    if cache_path is not None:
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        cache_path.write_bytes(gzip.compress(json.dumps(payload, sort_keys=True).encode("utf-8"), mtime=0))
    print(f"      Verified 21/21 M3D-22 split SHA-256 seals across all {total_n} retained molecules!", flush=True)
    return payload


def _verify_all_21_m3d22_seals(splits_out: Dict[str, List[dict]], m22_lock: dict) -> None:
    for sp_name, exp_seal in m22_lock["splits"].items():
        recs = splits_out[sp_name]
        require(len(recs) == exp_seal["n"], f"M3D-22 {sp_name} count mismatch: {len(recs)} != {exp_seal['n']}")
        act_ik = _sorted_keys_sha([r["ik14"] for r in recs])
        act_fl = _sorted_keys_sha([r["flat_smi"] for r in recs])
        act_ord = hashlib.sha256(("\n".join(r["flat_smi"] for r in recs) + "\n").encode("utf-8")).hexdigest()
        require(act_ik == exp_seal["ik14_sha256"], f"M3D-22 {sp_name} ik14_sha256 mismatch!")
        require(act_fl == exp_seal["flat_smi_sha256"], f"M3D-22 {sp_name} flat_smi_sha256 mismatch!")
        require(act_ord == exp_seal["ordered_flat_sha256"], f"M3D-22 {sp_name} ordered_flat_sha256 mismatch!")


def build_m3d23_exclusion_universe(
    sources: dict,
    workers: int = 6,
    woven_archive: Optional[Path] = None,
    m22_cache_path: Optional[Path] = None,
    dev_excl_out_path: Optional[Path] = None,
) -> Dict[str, object]:
    """Build complete M3D-23 (AMEND-V1) exclusion universe:
      - M2D L1-L9 + M2D-L16 + M3D-01..M3D-21 (matching pinned stereo3d01/exclusion_universe.json.gz)
      - Strengthened dev shards 001..003, 043: verifies exact M3D-22 4,292,903 baseline subset PLUS
        unconditional raw-SMILES ik14 (0 bypassed rows, P1-1) AND unconditional nonempty multiring
        (>=2 rings) Murcko scaffolds across all 4,000,000 rows (P0-2)
      - Exact 4,700 cryptographically verified M3D-22 retained molecules (ik14, std_ik14, flat_smi, multiring)
      - Compiled stereo-blind ECFP4 fingerprints for ALL 21,524 tracked prior-study molecules
        (16,824 historical M2D-L16/M3D-01..21 + 4,700 M3D-22 retained) for strict ECFP4 < 0.40 (P0-1)
    """
    m22_excl_path = M3D22_DIR / "exclusion_universe.json.gz"
    frozen_hist = json.loads(gzip.decompress(m22_excl_path.read_bytes()).decode("utf-8"))
    hist_ik14 = set(frozen_hist["historical_ik14"])
    excl_flat_smi = set(frozen_hist["historical_flat_smi"])
    excl_multiring = set(frozen_hist["historical_multiring"])

    if woven_archive is not None and woven_archive.exists():
        from experiments.molecular_2d_cross_generalization.prepare import load_all_historical_exclusions

        m2d_keys, m2d_scaffolds = load_all_historical_exclusions(woven_archive)
        require(
            len(m2d_keys) == int(frozen_hist["hist_m2d_keys_n"])
            and len(m2d_scaffolds) == int(frozen_hist["hist_m2d_scaf_n"]),
            "Woven archive M2D L1-L9 count mismatch vs pinned M3D-22 exclusion freeze",
        )
        require(m2d_keys.issubset(hist_ik14), "Pinned M3D-22 historical_ik14 missing woven M2D keys!")

    # Dev shards (baseline + unconditional raw-SMILES ik14 + unconditional multiring Murcko scaffolds!)
    dev_base_ik14: set = set()
    dev_extra_ik14: set = set()
    dev_multiring: set = set()
    dev_shards_checked = []
    with ProcessPoolExecutor(max_workers=workers) as ex:
        for sname, exp_sha in sorted(sources["development_excluded_shards_sha256"].items()):
            lp = Path(
                hf_hub_download(
                    repo_id=sources["dataset"],
                    filename=f"data/{sname}",
                    repo_type="dataset",
                    revision=sources["revision"],
                )
            )
            act_sha = digest(lp)
            require(act_sha == exp_sha, f"Dev shard SHA mismatch for {sname}")
            tbl = pq.read_table(lp, columns=["SMILES", "inchi"])
            smis = tbl.column("SMILES").to_pylist()
            inchis = tbl.column("inchi").to_pylist()
            n_rows = len(smis)
            n_nonempty_smi = sum(1 for s in smis if isinstance(s, str) and s)
            ch_sz = max(10000, (n_rows + workers * 8 - 1) // (workers * 8))
            chunks = [list(zip(smis[i : i + ch_sz], inchis[i : i + ch_sz])) for i in range(0, n_rows, ch_sz)]
            sh_in = sh_fb = sh_sp = sh_su = sh_ex = sh_pa = sh_mr = 0
            for b_k, e_k, mr_k, ni, nf, nsp, nsu, ne, npa in ex.map(_dev_shard_strengthened_chunk, chunks):
                dev_base_ik14.update(b_k)
                dev_extra_ik14.update(e_k)
                dev_multiring.update(mr_k)
                sh_in += ni
                sh_fb += nf
                sh_sp += nsp
                sh_su += nsu
                sh_ex += ne
                sh_pa += npa
                sh_mr += len(mr_k)
            n_bypassed = n_nonempty_smi - (sh_sp + sh_su)
            require(n_bypassed == 0, f"Unconditional raw-SMILES scan bypassed {n_bypassed} rows in {sname}!")
            dev_shards_checked.append({
                "shard": sname,
                "sha256": act_sha,
                "n_rows": n_rows,
                "n_nonempty_smiles": n_nonempty_smi,
                "n_smiles_parsed": sh_sp,
                "n_smiles_unparseable": sh_su,
                "n_smiles_bypassed": n_bypassed,
                "n_from_inchi": sh_in,
                "n_from_smiles_fallback": sh_fb,
                "n_extra_smiles_ik14": sh_ex,
                "n_parent_added": sh_pa,
                "n_multiring_rows_extracted": sh_mr,
            })
            print(
                f"      [dev-excl] {sname}: parsed={sh_sp}/{n_nonempty_smi} (bypassed=0), "
                f"extra_ik14={sh_ex}, mr_rows={sh_mr}, cum_unique_dev_mr={len(dev_multiring)}",
                flush=True,
            )

    baseline_union = hist_ik14 | dev_base_ik14
    exp_n = int(sources["prior_m3d22_pins"]["m3d22_combined_excl_ik14_n"])
    exp_sha = str(sources["prior_m3d22_pins"]["m3d22_combined_excl_ik14_sha256"])
    require(
        len(baseline_union) == exp_n and _sorted_keys_sha(baseline_union) == exp_sha,
        f"M3D-22 baseline exclusion verification failed: n={len(baseline_union)} (exp {exp_n}), "
        f"sha={_sorted_keys_sha(baseline_union)} (exp {exp_sha})",
    )

    dev_excl_v2_sha = ""
    if dev_excl_out_path is not None:
        dev_excl_out_path.parent.mkdir(parents=True, exist_ok=True)
        dev_payload = {
            "schema_version": "M3D-23-DEV-EXCL-V2",
            "development_excluded_shards_sha256": sources["development_excluded_shards_sha256"],
            "m3d22_baseline_n": len(baseline_union),
            "m3d22_baseline_sha256": exp_sha,
            "dev_base_ik14_n": len(dev_base_ik14),
            "dev_base_ik14_sha256": _sorted_keys_sha(dev_base_ik14),
            "dev_extra_ik14_n": len(dev_extra_ik14),
            "dev_extra_ik14_sha256": _sorted_keys_sha(dev_extra_ik14),
            "dev_multiring_n": len(dev_multiring),
            "dev_multiring_sha256": _sorted_keys_sha(dev_multiring),
            "dev_shards": dev_shards_checked,
            "dev_extra_ik14": sorted(dev_extra_ik14),
            "dev_multiring": sorted(dev_multiring),
        }
        dev_excl_out_path.write_bytes(
            gzip.compress(json.dumps(dev_payload, sort_keys=True).encode("utf-8"), mtime=0)
        )
        dev_excl_v2_sha = digest(dev_excl_out_path)

    # Add ALL 4,700 cryptographically verified M3D-22 retained molecules
    m22_ret = recover_and_verify_m3d22_retained_4700(sources, workers=workers, cache_path=m22_cache_path)
    m22_ik14: set = set()
    m22_flat: set = set()
    m22_mr: set = set()
    for recs in m22_ret["splits"].values():
        for r in recs:
            m22_ik14.add(r["ik14"])
            if r["std_ik14"]:
                m22_ik14.add(r["std_ik14"])
            m22_flat.add(r["flat_smi"])
            if r["mr"]:
                m22_mr.add(r["mr"])

    prior_mr_before_dev = set(excl_multiring) | m22_mr
    excl_ik14 = baseline_union | dev_extra_ik14 | m22_ik14
    excl_flat_smi |= m22_flat
    excl_multiring = prior_mr_before_dev | dev_multiring

    # P0-1: Compile stereo-blind ECFP4 reference fingerprints for ALL 21,524 tracked prior-study molecules
    ecfp4_ref_smis = sorted(excl_flat_smi)
    ecfp4_ref_fps, _ = compile_ecfp4_fps(ecfp4_ref_smis)
    require(len(ecfp4_ref_fps) == len(ecfp4_ref_smis), "ECFP4 reference fingerprint compilation count mismatch")

    return {
        "ik14": excl_ik14,
        "flat_smi": excl_flat_smi,
        "multiring": excl_multiring,
        "ecfp4_fps": ecfp4_ref_fps,
        "ecfp4_ref_n": len(ecfp4_ref_smis),
        "ecfp4_ref_sha256": _sorted_keys_sha(ecfp4_ref_smis),
        "m3d22_baseline_n": len(baseline_union),
        "m3d22_baseline_sha256": exp_sha,
        "dev_extra_smiles_added_n": len(dev_extra_ik14 - baseline_union),
        "dev_multiring_n": len(dev_multiring),
        "dev_multiring_added_n": len(dev_multiring - prior_mr_before_dev),
        "dev_shards_excl_v2_sha256": dev_excl_v2_sha,
        "m3d22_retained_4700_ik14_n": len(m22_ik14),
        "m3d22_retained_4700_flat_n": len(m22_flat),
        "m3d22_retained_4700_mr_n": len(m22_mr),
        "dev_shards": dev_shards_checked,
        "n_ik14": len(excl_ik14),
        "n_flat_smi": len(excl_flat_smi),
        "n_multiring": len(excl_multiring),
        "ik14_sha256": _sorted_keys_sha(excl_ik14),
        "flat_smi_sha256": _sorted_keys_sha(excl_flat_smi),
        "multiring_sha256": _sorted_keys_sha(excl_multiring),
    }


# ---------------------------------------------------------------------------
# M3D-23 Candidate Classification (A, B_single, B_distractor, C)
# ---------------------------------------------------------------------------

def _chiral_parity_signature(mol_nh: Chem.Mol) -> Optional[Dict[int, int]]:
    """Compute atom-index-keyed tetrahedral local parity (+1/-1) for all CW/CCW tetrahedral atoms
    (covers both CIP R/S centers AND symmetric cis/trans ring carbons like 1,4-cyclohexanes).
    """
    m = Chem.AddHs(mol_nh)
    ch = Chem.FindMolChiralCenters(mol_nh, includeUnassigned=True)
    if any(lbl == "?" for _, lbl in ch):
        return None
    sig: Dict[int, int] = {}
    for atom in m.GetAtoms():
        if atom.GetAtomicNum() <= 1:
            continue
        tag = atom.GetChiralTag()
        if tag == Chem.ChiralType.CHI_TETRAHEDRAL_CW:
            sgn = 1
        elif tag == Chem.ChiralType.CHI_TETRAHEDRAL_CCW:
            sgn = -1
        else:
            continue
        c_idx = atom.GetIdx()
        nbrs_bond = [b.GetOtherAtomIdx(c_idx) for b in atom.GetBonds()]
        if len(nbrs_bond) != 4:
            return None
        heavy_sorted = sorted(x for x in nbrs_bond if m.GetAtomWithIdx(x).GetAtomicNum() > 1)
        h_sorted = sorted(x for x in nbrs_bond if m.GetAtomWithIdx(x).GetAtomicNum() == 1)
        sig[int(c_idx)] = int(sgn * _perm_sign(nbrs_bond, heavy_sorted + h_sorted))
    return sig


def _tuple_stereo_labels(mol_nh: Chem.Mol, tuples: Sequence[dict]) -> Optional[List[str]]:
    """Return exact stereo label ('E'/'Z' or 'cis'/'trans') for every eligible stereo-blind tuple."""
    Chem.AssignStereochemistry(mol_nh, cleanIt=True, force=True, flagPossibleStereoCenters=True)
    out: List[str] = []
    for t in tuples:
        if t["kind"] == "alkene":
            i, j = t["core"]
            b = mol_nh.GetBondBetweenAtoms(int(i), int(j))
            if b is None:
                return None
            st = b.GetStereo()
            if st == Chem.BondStereo.STEREOE:
                out.append("E")
            elif st == Chem.BondStereo.STEREOZ:
                out.append("Z")
            else:
                return None
        else:
            cyc = list(t["core"])
            c1, c2 = int(t["site1"][0]), int(t["site2"][0])
            lbl = ring_topological_cis_trans(mol_nh, cyc, c1, c2)
            if lbl not in ("cis", "trans"):
                return None
            out.append(lbl)
    return out


def classify_smiles_m3d23(smi: str) -> Optional[Tuple[str, str, str, dict]]:
    """Classify a PubChem SMILES into 'A', 'B_single', 'B_distractor', or 'C' (or None)."""
    if "." in smi or "+" in smi or "-]" in smi or len(smi) < 5 or len(smi) > 160:
        return None
    if ("@" not in smi) and ("/" not in smi) and ("\\" not in smi):
        return None
    mol = Chem.MolFromSmiles(smi)
    if mol is None:
        return None
    n_heavy = mol.GetNumHeavyAtoms()
    if n_heavy < 6 or n_heavy > 24:
        return None
    for a in mol.GetAtoms():
        if a.GetAtomicNum() not in ALLOWED_Z:
            return None
        if a.GetFormalCharge() != 0 or a.GetNumRadicalElectrons() != 0 or a.GetIsotope() != 0:
            return None

    Chem.AssignStereochemistry(mol, cleanIt=True, force=True, flagPossibleStereoCenters=True)
    chiral = Chem.FindMolChiralCenters(mol, includeUnassigned=True)
    if any(lbl == "?" for _, lbl in chiral):
        return None
    pot_stereo = list(Chem.FindPotentialStereo(mol))
    db_pot = [si for si in pot_stereo if si.type == Chem.StereoType.Bond_Double]
    tet_tagged = [
        a.GetIdx() for a in mol.GetAtoms()
        if a.GetChiralTag() in (Chem.ChiralType.CHI_TETRAHEDRAL_CW, Chem.ChiralType.CHI_TETRAHEDRAL_CCW)
    ]

    # --- Cohort A: Alkene E/Z (0 chiral/tetrahedral centers, exactly 1 acyclic CH=CH) ---
    if len(chiral) == 0 and len(tet_tagged) == 0:
        ez_bonds = []
        for b in mol.GetBonds():
            if b.GetBondType() == Chem.BondType.DOUBLE:
                st = b.GetStereo()
                if st in (Chem.BondStereo.STEREOE, Chem.BondStereo.STEREOZ):
                    ez_bonds.append((b, "E" if st == Chem.BondStereo.STEREOE else "Z"))
                elif st == Chem.BondStereo.STEREOANY:
                    return None
        if len(ez_bonds) == 1 and len(db_pot) == 1:
            b, ez_label = ez_bonds[0]
            if not b.IsInRing():
                a1, a2 = b.GetBeginAtom(), b.GetEndAtom()
                if (
                    a1.GetAtomicNum() == 6
                    and a2.GetAtomicNum() == 6
                    and a1.GetTotalNumHs() == 1
                    and a2.GetTotalNumHs() == 1
                    and a1.GetDegree() == 2
                    and a2.GetDegree() == 2
                ):
                    iso_smi = Chem.MolToSmiles(mol, isomericSmiles=True, canonical=True)
                    g2 = build_stereo_blind_graph_2d(mol)
                    ci = extract_stereo_blind_cores(g2)
                    return (
                        "A",
                        ez_label,
                        iso_smi,
                        {
                            "has_b_ring_motif": _has_cohort_b_ring_motif(mol),
                            "n_tuples": int(ci["n_tuples"]),
                            "has_spectator": bool(ci["has_spectator_structure"]),
                        },
                    )
        return None

    # --- Cohort C: Chiral R/S (exactly 1 assigned chiral center, 0 extra tet tags, 0 db stereo, <= 22 heavy) ---
    if len(chiral) == 1 and len(tet_tagged) == 1 and len(db_pot) == 0 and n_heavy <= 22:
        if all(b.GetStereo() == Chem.BondStereo.STEREONONE for b in mol.GetBonds()):
            _, rs = chiral[0]
            if rs in ("R", "S"):
                iso_smi = Chem.MolToSmiles(mol, isomericSmiles=True, canonical=True)
                return ("C", rs, iso_smi, {})
        return None

    # --- Cohort B_single & B_distractor (n_heavy >= 7, fully assigned stereo) ---
    if n_heavy < 7 or len(tet_tagged) < 2:
        return None
    # Fast O(1) C++ RDKit prefilter: must contain at least one nonaromatic single-bonded 5/6-ring
    # with >= 2 substituted carbons before running full graph-theoretic core enumeration!
    if not _has_cohort_b_ring_motif(mol):
        return None

    g2 = build_stereo_blind_graph_2d(mol)
    ci = extract_stereo_blind_cores(g2)
    if ci["n_ring_cores"] == 0:
        return None

    # Check B_single: exactly 2 tetrahedral tagged sites on the ONE eligible ring tuple, 0 db_pot!
    # Cleanly covers BOTH chiral (R/S) rings AND symmetric achiral 1,4-cyclohexanes!
    if len(tet_tagged) == 2 and len(db_pot) == 0 and ci["n_tuples"] == 1:
        if all(b.GetStereo() == Chem.BondStereo.STEREONONE for b in mol.GetBonds()):
            t0 = ci["tuples"][0]
            if t0["kind"] == "ring":
                cyc = list(t0["core"])
                c1, c2 = int(t0["site1"][0]), int(t0["site2"][0])
                if set(tet_tagged) == {c1, c2}:
                    topo = ring_topological_cis_trans(mol, cyc, c1, c2)
                    if topo in ("cis", "trans"):
                        rlen = len(cyc)
                        p1, p2 = cyc.index(c1), cyc.index(c2)
                        dist = min((p1 - p2) % rlen, (p2 - p1) % rlen)
                        is_het = any(mol.GetAtomWithIdx(a).GetAtomicNum() != 6 for a in cyc)
                        iso_smi = Chem.MolToSmiles(mol, isomericSmiles=True, canonical=True)
                        return (
                            "B_single",
                            topo,
                            iso_smi,
                            {
                                "ring_size": int(rlen),
                                "ring_dist": int(dist),
                                "is_heterocycle": bool(is_het),
                                "has_spectator": bool(ci["has_spectator_structure"]),
                            },
                        )

    # Check B_distractor: n_tuples >= 2 with >= 1 eligible ring core, ALL stereo assigned!
    if ci["n_tuples"] >= 2 and ci["n_ring_cores"] >= 1:
        for b in mol.GetBonds():
            if b.GetStereo() == Chem.BondStereo.STEREOANY:
                return None
        t_lbls = _tuple_stereo_labels(mol, ci["tuples"])
        if t_lbls is None:
            return None
        iso_smi = Chem.MolToSmiles(mol, isomericSmiles=True, canonical=True)
        return (
            "B_distractor",
            "iso",
            iso_smi,
            {"n_tuples": int(ci["n_tuples"]), "n_ring_cores": int(ci["n_ring_cores"]), "n_alkene_cores": int(ci["n_alkene_cores"])},
        )

    return None


def _match_distractor_pair(iso_smis: Sequence[str], flat_smi: str) -> Optional[dict]:
    """From a set of stereoisomers sharing `flat_smi`, deterministically find a pair (pos, neg)
    whose stereo labels differ on EXACTLY ONE eligible ring tuple (trans vs cis), while ALL OTHER
    eligible tuples and ALL non-target stereocenters remain IDENTICAL under aligned heavy-atom order.
    """
    smis = sorted(set(iso_smis), key=lambda s: _sha256_str(f"M3D-23/B_dist/ord|{flat_smi}|{s}"))
    if len(smis) < 2:
        return None
    # Cap pairwise comparisons per flat_smi cleanly
    smis = smis[:12]

    for i in range(len(smis)):
        for j in range(i + 1, len(smis)):
            aligned = align_partner_mols(smis[i], smis[j])
            if aligned is None:
                continue
            m1, m2 = aligned
            g2 = build_stereo_blind_graph_2d(m1)
            ci = extract_stereo_blind_cores(g2)
            tuples = ci["tuples"]
            if len(tuples) < 2:
                continue
            l1 = _tuple_stereo_labels(m1, tuples)
            l2 = _tuple_stereo_labels(m2, tuples)
            if l1 is None or l2 is None:
                continue
            diffs = [k for k in range(len(tuples)) if l1[k] != l2[k]]
            if len(diffs) != 1:
                continue
            k_diff = diffs[0]
            t_diff = tuples[k_diff]
            if t_diff["kind"] != "ring":
                continue
            # Verify ALL non-target chiral centers have identical local parity!
            p1 = _chiral_parity_signature(m1)
            p2 = _chiral_parity_signature(m2)
            if p1 is None or p2 is None or set(p1.keys()) != set(p2.keys()):
                continue
            target_sites = {int(t_diff["site1"][0]), int(t_diff["site2"][0])}
            if any(p1[c] != p2[c] for c in p1 if c not in target_sites):
                continue
            # Also verify ALL non-target double bonds have identical E/Z stereo
            db_ok = True
            for b1 in m1.GetBonds():
                if b1.GetBondType() == Chem.BondType.DOUBLE:
                    b2 = m2.GetBondBetweenAtoms(b1.GetBeginAtomIdx(), b1.GetEndAtomIdx())
                    if b2 is None or b1.GetStereo() != b2.GetStereo():
                        db_ok = False
                        break
            if not db_ok:
                continue

            if l1[k_diff] == "trans" and l2[k_diff] == "cis":
                pos_smi, neg_smi = smis[i], smis[j]
            elif l1[k_diff] == "cis" and l2[k_diff] == "trans":
                pos_smi, neg_smi = smis[j], smis[i]
            else:
                continue

            cyc = list(t_diff["core"])
            rlen = len(cyc)
            c1, c2 = int(t_diff["site1"][0]), int(t_diff["site2"][0])
            pos_c1, pos_c2 = cyc.index(c1), cyc.index(c2)
            rdist = min((pos_c1 - pos_c2) % rlen, (pos_c2 - pos_c1) % rlen)
            return {
                "pos_smi": pos_smi,
                "neg_smi": neg_smi,
                "ring_size": int(rlen),
                "ring_dist": int(rdist),
                "n_tuples": int(len(tuples)),
                "n_ring_cores": int(ci["n_ring_cores"]),
                "n_alkene_cores": int(ci["n_alkene_cores"]),
            }
    return None


# ---------------------------------------------------------------------------
# Untouched Shard Scanning (shard_069..093 ONLY, Pre-Stopping Full Exclusion)
# ---------------------------------------------------------------------------

def _scan_smiles_chunk_m3d23(
    pair_chunk: Sequence[Tuple[str, Optional[str]]],
) -> List[Tuple[str, str, str, dict, str, str, str, str, str]]:
    out = []
    for smi, inc in pair_chunk:
        if not isinstance(smi, str):
            continue
        cls = classify_smiles_m3d23(smi)
        if cls is None:
            continue
        cohort, label, iso_smi, meta = cls
        mol = Chem.MolFromSmiles(iso_smi)
        if mol is None:
            continue
        flat = _strip_stereo(mol)
        flat_smi = Chem.MolToSmiles(flat, isomericSmiles=False, canonical=True)
        try:
            ik14_rd = Chem.MolToInchiKey(flat)[:14]
        except Exception:
            continue
        std_ik14 = _standardize_parent_ik14(flat)
        ik14_inc = ""
        if isinstance(inc, str) and inc.startswith("InChI="):
            try:
                ik = Chem.InchiToInchiKey(inc)
                if ik and len(ik) >= 14:
                    ik14_inc = ik[:14]
            except Exception:
                pass
        mr = _multiring_murcko(flat)
        out.append((cohort, label, iso_smi, meta, flat_smi, ik14_rd, std_ik14, ik14_inc, mr))
    return out


def mine_untouched_shards_m3d23(
    sources: dict,
    excl: Dict[str, object],
    amend_sources: Optional[dict] = None,
    max_shards: Optional[int] = None,
    workers: int = 6,
) -> Dict[str, object]:
    """Scan strictly untouched shard_069..093 (+ AMEND-V1 extension shard_094..124) sequentially with
    SHA-256 verification and pre-stopping full exclusion enforcement (exact ik14/std_ik14/flat_smi,
    dev-shard + historical multiring Murcko scaffolds, AND historical ECFP4 < 0.40 against all 21,524
    tracked prior-study molecules).
    """
    repo_id = sources["dataset"]
    revision = sources["revision"]
    shard_items: List[Tuple[str, str]] = sorted(sources["untouched_shards"].items())
    if amend_sources is not None:
        ext_items = sorted(amend_sources["untouched_extension_shards"].items())
        require(
            set(k for k, _ in shard_items).isdisjoint(set(k for k, _ in ext_items)),
            "Duplicate shard between untouched_shards and untouched_extension_shards",
        )
        shard_items.extend(ext_items)
    if max_shards is not None:
        shard_items = shard_items[:max_shards]

    excl_flat = excl["flat_smi"]
    excl_ik14 = excl["ik14"]
    excl_mr = excl["multiring"]
    excl_ecfp4_fps = excl["ecfp4_fps"]
    ecfp4_gen = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048, includeChirality=False)
    ecfp4_pass_cache: Dict[str, bool] = {}

    pool_A: Dict[str, dict] = {}
    pool_B_single: Dict[str, dict] = {}
    pool_B_dist: Dict[str, dict] = {}
    pool_C: Dict[str, dict] = {}

    scanned_shards: List[dict] = []
    total_rows_scanned = 0
    excluded_hits = Counter()

    with ProcessPoolExecutor(max_workers=workers) as ex:
        for sname, expected_sha in shard_items:
            local_path = Path(
                hf_hub_download(
                    repo_id=repo_id,
                    filename=f"data/{sname}",
                    repo_type="dataset",
                    revision=revision,
                )
            )
            actual_sha = digest(local_path)
            require(actual_sha == expected_sha, f"PubChem shard SHA mismatch for {sname}: {actual_sha} != {expected_sha}")
            tbl = pq.read_table(local_path, columns=["SMILES", "inchi"])
            smiles_col = tbl.column("SMILES").to_pylist()
            inchi_col = tbl.column("inchi").to_pylist()
            n_rows = len(smiles_col)
            total_rows_scanned += n_rows

            chunk_sz = max(4000, (n_rows + workers * 4 - 1) // (workers * 4))
            chunks = [
                list(zip(smiles_col[i : i + chunk_sz], inchi_col[i : i + chunk_sz]))
                for i in range(0, n_rows, chunk_sz)
            ]
            for chunk_res in ex.map(_scan_smiles_chunk_m3d23, chunks):
                for cohort, label, iso_smi, meta, flat_smi, ik14_rd, std_ik14, ik14_inc, mr in chunk_res:
                    if flat_smi in excl_flat:
                        excluded_hits["flat_smi"] += 1
                        continue
                    if ik14_rd in excl_ik14 or (ik14_inc and ik14_inc in excl_ik14):
                        excluded_hits["ik14"] += 1
                        continue
                    if std_ik14 and std_ik14 in excl_ik14:
                        excluded_hits["std_ik14"] += 1
                        continue
                    if mr and mr in excl_mr:
                        excluded_hits["multiring"] += 1
                        continue
                    ok_ecfp = ecfp4_pass_cache.get(flat_smi)
                    if ok_ecfp is None:
                        ok_ecfp = bool(max_ecfp4_against_ref(flat_smi, excl_ecfp4_fps, ecfp4_gen) < 0.40)
                        ecfp4_pass_cache[flat_smi] = ok_ecfp
                    if not ok_ecfp:
                        excluded_hits["historical_ecfp4_ge_040"] += 1
                        continue
                    if cohort == "A":
                        pool = pool_A
                    elif cohort == "B_single":
                        pool = pool_B_single
                    elif cohort == "B_distractor":
                        pool = pool_B_dist
                    else:
                        pool = pool_C
                    rec = pool.get(flat_smi)
                    if rec is None:
                        rec = {
                            "labels": defaultdict(set),
                            "meta": meta,
                            "ik14": ik14_rd,
                            "std_ik14": std_ik14,
                            "mr": mr,
                        }
                        pool[flat_smi] = rec
                    rec["labels"][label].add(iso_smi)

            n_A_pairs = sum(1 for r in pool_A.values() if "E" in r["labels"] and "Z" in r["labels"])
            n_A_E = sum(
                1 for r in pool_A.values()
                if "E" in r["labels"] and "Z" not in r["labels"] and not r["meta"].get("has_b_ring_motif", False)
            )
            n_A_Z = sum(
                1 for r in pool_A.values()
                if "Z" in r["labels"] and "E" not in r["labels"] and not r["meta"].get("has_b_ring_motif", False)
            )
            b_pair_cells = Counter(
                (r["meta"]["ring_size"], r["meta"]["ring_dist"])
                for r in pool_B_single.values()
                if "cis" in r["labels"] and "trans" in r["labels"]
            )
            b_anc_cells = Counter(
                (r["meta"]["ring_size"], r["meta"]["ring_dist"])
                for r in pool_B_single.values()
                if ("cis" in r["labels"]) ^ ("trans" in r["labels"])
            )
            min_b_pair_cell = min(b_pair_cells.get(c, 0) for c in B_CELLS)
            min_b_anc_cell = min(b_anc_cells.get(c, 0) for c in B_CELLS)
            n_B_dist_multi = sum(1 for r in pool_B_dist.values() if len(r["labels"]["iso"]) >= 2)
            n_C_pairs = sum(1 for r in pool_C.values() if "R" in r["labels"] and "S" in r["labels"])
            n_C_R = sum(1 for r in pool_C.values() if "R" in r["labels"] and "S" not in r["labels"])
            n_C_S = sum(1 for r in pool_C.values() if "S" in r["labels"] and "R" not in r["labels"])

            scanned_shards.append({
                "shard": sname,
                "sha256": actual_sha,
                "n_rows": n_rows,
                "cum_A_pairs": n_A_pairs,
                "cum_A_E_clean": n_A_E,
                "cum_A_Z_clean": n_A_Z,
                "cum_B_single_pairs": sum(b_pair_cells.values()),
                "cum_B_min_cell_pairs": min_b_pair_cell,
                "cum_B_min_cell_anc": min_b_anc_cell,
                "cum_B_dist_multi": n_B_dist_multi,
                "cum_C_pairs": n_C_pairs,
            })
            print(
                f"[scan] {sname}: A_p={n_A_pairs} ({n_A_E}/{n_A_Z}), "
                f"B_s={sum(b_pair_cells.values())} (min_cell={min_b_pair_cell}, min_anc={min_b_anc_cell}), "
                f"B_dist_multi={n_B_dist_multi}, C_p={n_C_pairs} ({n_C_R}/{n_C_S}), "
                f"ecfp4_rej={excluded_hits['historical_ecfp4_ge_040']}, mr_rej={excluded_hits['multiring']}",
                flush=True,
            )

            if (
                n_A_pairs >= POOL_STOP_A_PAIRS
                and min_b_pair_cell >= POOL_STOP_B_SINGLE_PER_CELL
                and min_b_anc_cell >= POOL_STOP_B_ANC_PER_CELL
                and n_C_pairs >= POOL_STOP_C_PAIRS
                and n_A_E >= POOL_STOP_A_ANCHORS_SIDE
                and n_A_Z >= POOL_STOP_A_ANCHORS_SIDE
                and n_C_R >= POOL_STOP_C_ANCHORS_SIDE
                and n_C_S >= POOL_STOP_C_ANCHORS_SIDE
            ):
                break

    return {
        "pool_A": pool_A,
        "pool_B_single": pool_B_single,
        "pool_B_dist": pool_B_dist,
        "pool_C": pool_C,
        "scanned_shards": scanned_shards,
        "total_rows_scanned": total_rows_scanned,
        "excluded_hits": dict(excluded_hits),
    }


# ---------------------------------------------------------------------------
# Cremer-Pople-Free Conformer Validation & Feature Extraction
# ---------------------------------------------------------------------------

def _validate_conformer_stereo_m3d23(
    mol_h: Chem.Mol,
    conf_id: int,
    cohort: str,
    expected_label: str,
    expected_ring_tuple: Optional[Tuple[Sequence[int], Tuple[int, int], Tuple[int, int]]] = None,
    expected_chiral_sig: Optional[Dict[int, int]] = None,
) -> Tuple[bool, Optional[Tuple[float, float]]]:
    """Post-optimization 3D stereochemistry revalidation from coordinates alone.

    CRITICAL M3D-23 CHANGE (Astra Stage-1 Co-Design Sec. 2):
    ZERO Cremer-Pople projection threshold or Cremer-Pople parity rejection!
    Cohort B conformers are accepted purely by independent topological ring parity
    preserved after ETKDGv3 + converged MMFF94 optimization. Cremer-Pople projections
    are computed strictly POST-inclusion as diagnostics only!
    """
    m_check = _strip_stereo(mol_h)
    Chem.AssignStereochemistryFrom3D(m_check, confId=conf_id, replaceExistingTags=True)
    m_nh = Chem.RemoveHs(m_check)
    Chem.AssignStereochemistry(m_nh, cleanIt=True, force=True)

    if cohort == "A":
        ez_found = []
        for b in m_nh.GetBonds():
            if b.GetBondType() == Chem.BondType.DOUBLE and not b.IsInRing():
                a1, a2 = b.GetBeginAtom(), b.GetEndAtom()
                if (
                    a1.GetAtomicNum() == 6
                    and a2.GetAtomicNum() == 6
                    and a1.GetTotalNumHs() == 1
                    and a2.GetTotalNumHs() == 1
                ):
                    st = b.GetStereo()
                    if st == Chem.BondStereo.STEREOE:
                        ez_found.append("E")
                    elif st == Chem.BondStereo.STEREOZ:
                        ez_found.append("Z")
                    else:
                        return False, None
        return (len(ez_found) == 1 and ez_found[0] == expected_label), None

    if cohort == "C":
        ch = Chem.FindMolChiralCenters(m_nh, includeUnassigned=True)
        return (len(ch) == 1 and ch[0][1] == expected_label), None

    if cohort == "B_single":
        g2 = build_stereo_blind_graph_2d(m_nh)
        ci = extract_stereo_blind_cores(g2)
        if ci["n_tuples"] != 1 or ci["tuples"][0]["kind"] != "ring":
            return False, None
        t0 = ci["tuples"][0]
        cyc = list(t0["core"])
        c1, c2 = int(t0["site1"][0]), int(t0["site2"][0])
        # Verify BOTH target ring sites have valid 3D tetrahedral geometry and preserve cis/trans parity
        topo3d = ring_topological_cis_trans(m_nh, cyc, c1, c2)
        if expected_label in ("cis", "trans") and topo3d != expected_label:
            return False, None
        if expected_label == "any" and topo3d not in ("cis", "trans"):
            return False, None
        # Compute Cremer-Pople STRICTLY POST-INCLUSION (NEVER rejects!)
        proj = cremer_pople_projections(mol_h, conf_id, cyc, c1, c2)
        return True, proj

    if cohort == "B_distractor":
        require(expected_ring_tuple is not None, "B_distractor requires expected_ring_tuple")
        cyc, s1, s2 = expected_ring_tuple
        c1, c2 = int(s1[0]), int(s2[0])
        topo3d = ring_topological_cis_trans(m_nh, list(cyc), c1, c2)
        if topo3d != expected_label:
            return False, None
        if expected_chiral_sig is not None:
            sig3d = _chiral_parity_signature(m_nh)
            if sig3d != expected_chiral_sig:
                return False, None
        proj = cremer_pople_projections(mol_h, conf_id, list(cyc), c1, c2)
        return True, proj

    return False, None


def embed_and_extract_m3d23(
    mol_nh: Chem.Mol,
    flat_smi: str,
    cohort: str,
    expected_label: str,
    seed_namespace: str = "M3D-23/conf/v1",
    addressed_tuple: Optional[Tuple[Sequence[int], Tuple[int, int], Tuple[int, int]]] = None,
) -> Tuple[Optional[Dict[str, np.ndarray]], Optional[Chem.Mol], Optional[List[int]], str]:
    """Generate K_CONF distinct converged MMFF94 conformers (ZERO Cremer-Pople rejection!),
    revalidate 3D stereochemistry, log post-inclusion Cremer-Pople diagnostics, and extract
    all M3D-23 stereo-flag-blind features.
    """
    expected_chiral_sig = _chiral_parity_signature(mol_nh) if cohort == "B_distractor" else None
    mol_h = Chem.AddHs(mol_nh)
    mol_h.RemoveAllConformers()
    if not AllChem.MMFFHasAllMoleculeParams(mol_h):
        return None, None, None, "no_mmff_params"

    mol_out = Chem.Mol(mol_h)
    mol_out.RemoveAllConformers()
    conf_ids: List[int] = []
    cp_min_abs_list: List[float] = []
    cp_agrees_list: List[float] = []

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
            valid, proj = _validate_conformer_stereo_m3d23(
                m_tmp,
                cid,
                cohort,
                expected_label,
                expected_ring_tuple=addressed_tuple,
                expected_chiral_sig=expected_chiral_sig,
            )
            if not valid:
                continue
            new_cid = mol_out.AddConformer(m_tmp.GetConformer(cid), assignId=True)
            conf_ids.append(int(new_cid))
            if proj is not None:
                f1, f2 = proj
                cp_min_abs_list.append(min(abs(f1), abs(f2)))
                if expected_label in ("cis", "trans"):
                    cp_lbl = "cis" if (f1 * f2 > 0.0) else "trans"
                    cp_agrees_list.append(1.0 if cp_lbl == expected_label else 0.0)
                else:
                    cp_agrees_list.append(1.0)
            else:
                cp_min_abs_list.append(0.0)
                cp_agrees_list.append(0.0)
            ok_k = True
            break
        if not ok_k:
            return None, None, None, f"embed_or_validate_fail_k{k}"

    if len(set(conf_ids)) != K_CONF:
        return None, None, None, "duplicate_conf_id"

    feats_raw = extract_m3d23_molecule_features(mol_out, conf_ids, addressed_tuple=addressed_tuple)
    # Normalize all entries to numpy arrays cleanly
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

    feats["cp_min_abs_proj"] = np.array([float(min(cp_min_abs_list)) if cp_min_abs_list else 0.0], dtype=np.float64)
    feats["cp_mean_min_abs_proj"] = np.array([float(np.mean(cp_min_abs_list)) if cp_min_abs_list else 0.0], dtype=np.float64)
    feats["cp_parity_agree_rate"] = np.array([float(np.mean(cp_agrees_list)) if cp_agrees_list else 0.0], dtype=np.float64)
    feats["_min_conf_d3_diff"] = np.array([_conformer_min_d3_diff(mol_out, conf_ids)], dtype=np.float64)
    return feats, mol_out, conf_ids, "ok"


def _worker_anchor_m3d23(task: Tuple[str, str, str, str]) -> Tuple[str, str, Optional[Dict[str, np.ndarray]]]:
    flat_smi, iso_smi, cohort, label = task
    mol = Chem.MolFromSmiles(iso_smi)
    if mol is None:
        return flat_smi, "bad_smiles", None
    feats, _, _, status = embed_and_extract_m3d23(mol, flat_smi, cohort, label)
    return flat_smi, status, feats


def _worker_pair_m3d23(
    task: Tuple[str, str, str, str, str, str, str],
) -> Tuple[str, str, Optional[dict]]:
    flat_smi, pos_smi, neg_smi, cohort, pos_lbl, neg_lbl, seed_ns = task
    aligned = align_partner_mols(pos_smi, neg_smi)
    if aligned is None:
        return flat_smi, "align_fail", None
    m_pos, m_neg = aligned

    addressed_tuple = None
    if cohort == "B_distractor":
        # Re-identify the unique flipping ring tuple in the aligned heavy-atom indexing!
        g2 = build_stereo_blind_graph_2d(m_pos)
        ci = extract_stereo_blind_cores(g2)
        tuples = ci["tuples"]
        lp = _tuple_stereo_labels(m_pos, tuples)
        ln = _tuple_stereo_labels(m_neg, tuples)
        if lp is None or ln is None:
            return flat_smi, "dist_tuple_lbl_fail", None
        diffs = [k for k in range(len(tuples)) if lp[k] != ln[k]]
        if len(diffs) != 1 or tuples[diffs[0]]["kind"] != "ring":
            return flat_smi, "dist_unique_diff_fail", None
        td = tuples[diffs[0]]
        if lp[diffs[0]] != "trans" or ln[diffs[0]] != "cis":
            return flat_smi, "dist_sign_fail", None
        addressed_tuple = (tuple(td["core"]), tuple(td["site1"]), tuple(td["site2"]))

    if cohort in ("A", "B_single", "B_distractor"):
        if seed_ns == "M3D-23/conf_indep_v1":
            swap = (int(_sha256_str(f"M3D-23/indep_order|{flat_smi}")[:8], 16) % 2) == 1
            ns_p = f"{seed_ns}/p{1 if swap else 0}"
            ns_n = f"{seed_ns}/p{0 if swap else 1}"
        else:
            ns_p = seed_ns
            ns_n = seed_ns
        f_pos, _, _, st_p = embed_and_extract_m3d23(
            m_pos, flat_smi, cohort, pos_lbl, seed_namespace=ns_p, addressed_tuple=addressed_tuple
        )
        if f_pos is None:
            return flat_smi, f"pos_{st_p}", None
        f_neg, _, _, st_n = embed_and_extract_m3d23(
            m_neg, flat_smi, cohort, neg_lbl, seed_namespace=ns_n, addressed_tuple=addressed_tuple
        )
        if f_neg is None:
            return flat_smi, f"neg_{st_n}", None
        return flat_smi, "ok", {"pos": f_pos, "neg": f_neg}

    if cohort == "C":
        f_pos_ind, mol_pos_h, cids_pos, st_p = embed_and_extract_m3d23(
            m_pos, flat_smi, "C", pos_lbl, seed_namespace=seed_ns
        )
        if f_pos_ind is None or mol_pos_h is None or cids_pos is None:
            return flat_smi, f"pos_{st_p}", None
        f_neg_ind, mol_neg_h, cids_neg, st_n = embed_and_extract_m3d23(
            m_neg, flat_smi, "C", neg_lbl, seed_namespace=seed_ns
        )
        if f_neg_ind is None or mol_neg_h is None or cids_neg is None:
            return flat_smi, f"neg_{st_n}", None

        src_is_pos = (int(_sha256_str(f"M3D-23/C/mirror_src|{flat_smi}")[:8], 16) % 2) == 0
        if src_is_pos:
            m_ref = _reflect_mol_x(mol_pos_h, cids_pos)
            for cid in cids_pos:
                ok_ref, _ = _validate_conformer_stereo_m3d23(m_ref, cid, "C", neg_lbl)
                if not ok_ref:
                    return flat_smi, "mirror_validate_fail", None
            f_pos_mir = f_pos_ind
            raw_ref = extract_m3d23_molecule_features(m_ref, cids_pos)
            f_neg_mir = {
                k: (v if isinstance(v, np.ndarray) else np.array([1 if v else 0] if isinstance(v, bool) else [v], dtype=np.int32 if isinstance(v, (bool, int)) else np.float64))
                for k, v in raw_ref.items()
            }
            for ck in ("cp_min_abs_proj", "cp_mean_min_abs_proj", "cp_parity_agree_rate"):
                f_neg_mir[ck] = np.array([0.0], dtype=np.float64)
        else:
            m_ref = _reflect_mol_x(mol_neg_h, cids_neg)
            for cid in cids_neg:
                ok_ref, _ = _validate_conformer_stereo_m3d23(m_ref, cid, "C", pos_lbl)
                if not ok_ref:
                    return flat_smi, "mirror_validate_fail", None
            raw_ref = extract_m3d23_molecule_features(m_ref, cids_neg)
            f_pos_mir = {
                k: (v if isinstance(v, np.ndarray) else np.array([1 if v else 0] if isinstance(v, bool) else [v], dtype=np.int32 if isinstance(v, (bool, int)) else np.float64))
                for k, v in raw_ref.items()
            }
            for ck in ("cp_min_abs_proj", "cp_mean_min_abs_proj", "cp_parity_agree_rate"):
                f_pos_mir[ck] = np.array([0.0], dtype=np.float64)
            f_neg_mir = f_neg_ind

        # Hard E(3) mirror invariance + reflection oddness audit across ALL M3D-23 channels
        for ch in ("R3D_EffRes", "Spec3D_BurgHeat", "Shape3D_Fold", "Metric3D_2D_Ratio", "NormalBundle_Resolvent"):
            if float(np.max(np.abs(f_pos_mir[ch] - f_neg_mir[ch]))) > 1e-11:
                return flat_smi, f"mirror_e3_fail_{ch}", None
        if float(np.max(np.abs(f_pos_mir["Chiral3D_Clifford"] + f_neg_mir["Chiral3D_Clifford"]))) > 1e-11:
            return flat_smi, "mirror_chiral_odd_fail", None

        return flat_smi, "ok", {
            "pos_mir": f_pos_mir,
            "neg_mir": f_neg_mir,
            "pos_ind": f_pos_ind,
            "neg_ind": f_neg_ind,
            "mirror_src": "R" if src_is_pos else "S",
        }

    return flat_smi, "unknown_cohort", None


def _stack_feature_dict(feat_list: List[Dict[str, np.ndarray]], prefix: str) -> Dict[str, np.ndarray]:
    out: Dict[str, np.ndarray] = {}
    if not feat_list:
        return out
    keys = sorted(k for k in feat_list[0].keys() if not k.startswith("_"))
    for k in keys:
        arr = np.stack([f[k] for f in feat_list], axis=0)
        if k in ("Blind_2D_ap", "Blind_2D_tt"):
            arr = arr.astype(np.uint8)
        elif k in ("nb_n_tuples", "nb_has_spectator"):
            arr = arr.astype(np.int32)
        else:
            arr = arr.astype(np.float64)
        out[f"{prefix}__{k}"] = arr
    return out


# ---------------------------------------------------------------------------
# Complete Outcome-Blind Cohort Builder (9 Disjoint Splits, Full Manifests)
# ---------------------------------------------------------------------------

def build_cohorts_m3d23(
    workers: int = 6,
    max_shards: Optional[int] = None,
    woven_archive: Optional[Path] = None,
) -> Dict[str, object]:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    _, sources = verify_ring3d_inputs()
    amend_sources, amend_sha = verify_ring3d_amendment_sources(sources)
    print(
        f"[1/5] Verified ring3d_inputs.sha256, ring3d_sources.json, & {amend_sources['amendment_id']} "
        f"({len(amend_sources['untouched_extension_shards'])} extension shards).",
        flush=True,
    )

    m22_ret_path = OUT_DIR / "m3d22_retained_4700.json.gz"
    dev_excl_path = OUT_DIR / "dev_shards_excl_v2.json.gz"
    excl = build_m3d23_exclusion_universe(
        sources=sources,
        workers=workers,
        woven_archive=woven_archive,
        m22_cache_path=m22_ret_path,
        dev_excl_out_path=dev_excl_path,
    )
    print(
        f"[2/5] Built M3D-23 (AMEND-V1) exclusion universe: total_ik14={excl['n_ik14']} "
        f"(m3d22_base={excl['m3d22_baseline_n']}, +dev_smi={excl['dev_extra_smiles_added_n']}, "
        f"+m3d22_4700={excl['m3d22_retained_4700_ik14_n']}), flat={excl['n_flat_smi']}, "
        f"mr={excl['n_multiring']} (+dev_mr={excl['dev_multiring_added_n']}), ecfp4_ref={excl['ecfp4_ref_n']}",
        flush=True,
    )

    mined = mine_untouched_shards_m3d23(
        sources, excl, amend_sources=amend_sources, max_shards=max_shards, workers=workers
    )
    pool_A = mined["pool_A"]
    pool_B_single = mined["pool_B_single"]
    pool_B_dist = mined["pool_B_dist"]
    pool_C = mined["pool_C"]
    print(f"[3/5] Scanned {len(mined['scanned_shards'])} untouched shards ({mined['total_rows_scanned']} rows).", flush=True)

    # Verify zero post-scan exclusion leakage
    post_scan_excl = Counter()
    node_map: Dict[str, dict] = {}

    def _register(flat_smi: str, raw_rec: dict, role: str, payload: dict) -> None:
        if flat_smi not in node_map:
            if (
                flat_smi in excl["flat_smi"]
                or raw_rec["ik14"] in excl["ik14"]
                or (raw_rec["std_ik14"] and raw_rec["std_ik14"] in excl["ik14"])
                or (raw_rec["mr"] and raw_rec["mr"] in excl["multiring"])
            ):
                post_scan_excl[role] += 1
                return
            node_map[flat_smi] = {
                "flat_smi": flat_smi,
                "ik14": raw_rec["ik14"],
                "std_ik14": raw_rec["std_ik14"],
                "mr": raw_rec["mr"],
                "roles": {},
            }
        node_map[flat_smi]["roles"][role] = payload

    # Register Cohort B_single pairs + strictly label-blind B_anchor singletons
    b_pair_keys = [k for k, r in pool_B_single.items() if "cis" in r["labels"] and "trans" in r["labels"]]
    b_pair_keys.sort(key=lambda s: _sha256_str(f"M3D-23/B/pair|{s}"))
    for fs in b_pair_keys[:5000]:
        r = pool_B_single[fs]
        _register(
            fs, r, "B_single_pair",
            {
                "pos_smi": _pick_canonical_iso(r["labels"]["trans"], "M3D-23/B/pos"),
                "neg_smi": _pick_canonical_iso(r["labels"]["cis"], "M3D-23/B/neg"),
                **r["meta"],
            },
        )

    # Strictly label-blind B_anchor singletons (exact union of cis-only and trans-only, NO label balancing!)
    b_anc_keys = [k for k, r in pool_B_single.items() if ("cis" in r["labels"]) ^ ("trans" in r["labels"])]
    b_anc_keys.sort(key=lambda s: _sha256_str(f"M3D-23/B/anc_blind|{s}"))
    for fs in b_anc_keys[:5000]:
        r = pool_B_single[fs]
        true_lbl = "trans" if "trans" in r["labels"] else "cis"
        all_isos = set().union(*r["labels"].values())
        _register(
            fs, r, "B_anchor_blind",
            {
                "iso_smi": _pick_canonical_iso(all_isos, "M3D-23/B/anc_iso"),
                "posthoc_true_label": true_lbl,
                **r["meta"],
            },
        )

    # Register B_distractor pairs (matching unique single-ring flip with all other stereo fixed!)
    b_dist_keys = [k for k, r in pool_B_dist.items() if len(r["labels"]["iso"]) >= 2]
    b_dist_keys.sort(key=lambda s: _sha256_str(f"M3D-23/B/dist|{s}"))
    for fs in b_dist_keys[:1500]:
        r = pool_B_dist[fs]
        matched = _match_distractor_pair(list(r["labels"]["iso"]), fs)
        if matched is not None:
            _register(fs, r, "B_dist_pair", matched)

    # Register Cohort A pairs + clean A anchors
    a_pair_keys = [k for k, r in pool_A.items() if "E" in r["labels"] and "Z" in r["labels"]]
    a_pair_keys.sort(key=lambda s: _sha256_str(f"M3D-23/A/pair|{s}"))
    for fs in a_pair_keys:
        r = pool_A[fs]
        _register(
            fs, r, "A_pair",
            {
                "pos_smi": _pick_canonical_iso(r["labels"]["E"], "M3D-23/A/pos"),
                "neg_smi": _pick_canonical_iso(r["labels"]["Z"], "M3D-23/A/neg"),
                **r["meta"],
            },
        )
    a_e_keys = [
        k for k, r in pool_A.items()
        if "E" in r["labels"] and "Z" not in r["labels"]
        and not r["meta"].get("has_b_ring_motif", False)
        and int(r["meta"].get("n_tuples", 1)) == 1
    ]
    a_z_keys = [
        k for k, r in pool_A.items()
        if "Z" in r["labels"] and "E" not in r["labels"]
        and not r["meta"].get("has_b_ring_motif", False)
        and int(r["meta"].get("n_tuples", 1)) == 1
    ]
    a_e_keys.sort(key=lambda s: _sha256_str(f"M3D-23/A/ancE|{s}"))
    a_z_keys.sort(key=lambda s: _sha256_str(f"M3D-23/A/ancZ|{s}"))
    for fs in a_e_keys[:4000]:
        r = pool_A[fs]
        _register(fs, r, "A_anchor_E", {"iso_smi": _pick_canonical_iso(r["labels"]["E"], "M3D-23/A/ancE_i")})
    for fs in a_z_keys[:4000]:
        r = pool_A[fs]
        _register(fs, r, "A_anchor_Z", {"iso_smi": _pick_canonical_iso(r["labels"]["Z"], "M3D-23/A/ancZ_i")})

    # Register Cohort C pairs + anchors
    c_pair_keys = [k for k, r in pool_C.items() if "R" in r["labels"] and "S" in r["labels"]]
    c_pair_keys.sort(key=lambda s: _sha256_str(f"M3D-23/C/pair|{s}"))
    for fs in c_pair_keys[:3000]:
        r = pool_C[fs]
        _register(
            fs, r, "C_pair",
            {
                "pos_smi": _pick_canonical_iso(r["labels"]["R"], "M3D-23/C/pos"),
                "neg_smi": _pick_canonical_iso(r["labels"]["S"], "M3D-23/C/neg"),
            },
        )
    c_r_keys = [k for k, r in pool_C.items() if "R" in r["labels"] and "S" not in r["labels"]]
    c_s_keys = [k for k, r in pool_C.items() if "S" in r["labels"] and "R" not in r["labels"]]
    c_r_keys.sort(key=lambda s: _sha256_str(f"M3D-23/C/ancR|{s}"))
    c_s_keys.sort(key=lambda s: _sha256_str(f"M3D-23/C/ancS|{s}"))
    for fs in c_r_keys[:2500]:
        r = pool_C[fs]
        _register(fs, r, "C_anchor_R", {"iso_smi": _pick_canonical_iso(r["labels"]["R"], "M3D-23/C/ancR_i")})
    for fs in c_s_keys[:2500]:
        r = pool_C[fs]
        _register(fs, r, "C_anchor_S", {"iso_smi": _pick_canonical_iso(r["labels"]["S"], "M3D-23/C/ancS_i")})

    require(len(post_scan_excl) == 0, f"Expected 0 post-scan exclusions, got {dict(post_scan_excl)}")
    print(f"[4/5] Registered {len(node_map)} clean candidate nodes (0 post-scan exclusions).", flush=True)

    fp_gen = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048, includeChirality=False)

    def _get_fp(node: dict):
        fp = node.get("_fp")
        if fp is None:
            fp = fp_gen.GetFingerprint(Chem.MolFromSmiles(node["flat_smi"]))
            node["_fp"] = fp
        return fp

    def _filter_disjoint(cands: List[dict], forbidden_nodes: Sequence[dict]) -> List[dict]:
        if not forbidden_nodes:
            return list(cands)
        f_ik = {n["ik14"] for n in forbidden_nodes}
        f_std = {n["std_ik14"] for n in forbidden_nodes if n["std_ik14"]}
        f_flat = {n["flat_smi"] for n in forbidden_nodes}
        f_mr = {n["mr"] for n in forbidden_nodes if n["mr"]}
        f_fps = [_get_fp(n) for n in forbidden_nodes]
        kept = []
        for n in cands:
            if n["ik14"] in f_ik or n["flat_smi"] in f_flat:
                continue
            if n["std_ik14"] and n["std_ik14"] in f_std:
                continue
            if n["mr"] and n["mr"] in f_mr:
                continue
            if f_fps and max(DataStructs.BulkTanimotoSimilarity(_get_fp(n), f_fps)) >= 0.40:
                continue
            kept.append(n)
        return kept

    attrition: Dict[str, Counter] = defaultdict(Counter)

    def _run_pair_pool(
        cands: List[dict],
        role: str,
        cohort: str,
        pos_lbl: str,
        neg_lbl: str,
        target_n: int,
        seed_ns: str = "M3D-23/conf/v1",
        forbid_b_motif: bool = False,
        require_single_tuple: bool = False,
        min_self_ecfp_disjoint: bool = False,
        existing_self_nodes: Optional[Sequence[dict]] = None,
    ) -> Tuple[List[dict], List[dict]]:
        selected_recs: List[dict] = []
        selected_feats: List[dict] = []
        self_fps = [_get_fp(n) for n in (existing_self_nodes or ())]
        self_mr = {n["mr"] for n in (existing_self_nodes or ()) if n["mr"]}
        self_ik = {n["ik14"] for n in (existing_self_nodes or ())}
        batch_size = max(workers * 4, 24)
        cursor = 0
        filtered = [
            n for n in cands
            if (not forbid_b_motif or not n["roles"][role].get("has_b_ring_motif", False))
            and (not require_single_tuple or int(n["roles"][role].get("n_tuples", 1)) == 1)
        ]
        with ProcessPoolExecutor(max_workers=workers) as ex:
            while len(selected_recs) < target_n and cursor < len(filtered):
                batch_nodes = filtered[cursor : cursor + batch_size]
                cursor += len(batch_nodes)
                tasks = [
                    (
                        n["flat_smi"],
                        n["roles"][role]["pos_smi"],
                        n["roles"][role]["neg_smi"],
                        cohort,
                        pos_lbl,
                        neg_lbl,
                        seed_ns,
                    )
                    for n in batch_nodes
                ]
                results = list(ex.map(_worker_pair_m3d23, tasks))
                for n, (_, status, feat_dict) in zip(batch_nodes, results):
                    if len(selected_recs) >= target_n:
                        break
                    if min_self_ecfp_disjoint:
                        if n["ik14"] in self_ik or (n["mr"] and n["mr"] in self_mr):
                            continue
                        fp = _get_fp(n)
                        if self_fps and max(DataStructs.BulkTanimotoSimilarity(fp, self_fps)) >= 0.40:
                            continue
                    attrition[f"{cohort}_{role}"][status] += 1
                    if status == "ok" and feat_dict is not None:
                        selected_recs.append(n)
                        selected_feats.append(feat_dict)
                        if min_self_ecfp_disjoint:
                            self_fps.append(_get_fp(n))
                            self_ik.add(n["ik14"])
                            if n["mr"]:
                                self_mr.add(n["mr"])
        return selected_recs, selected_feats

    def _run_anchor_pool(
        cands: List[dict],
        role: str,
        cohort: str,
        label: str,
        target_n: int,
    ) -> Tuple[List[dict], List[Dict[str, np.ndarray]]]:
        selected_recs: List[dict] = []
        selected_feats: List[Dict[str, np.ndarray]] = []
        batch_size = max(workers * 8, 48)
        cursor = 0
        with ProcessPoolExecutor(max_workers=workers) as ex:
            while len(selected_recs) < target_n and cursor < len(cands):
                batch_nodes = cands[cursor : cursor + batch_size]
                cursor += len(batch_nodes)
                tasks = [(n["flat_smi"], n["roles"][role]["iso_smi"], cohort, label) for n in batch_nodes]
                results = list(ex.map(_worker_anchor_m3d23, tasks))
                for n, (_, status, feat_dict) in zip(batch_nodes, results):
                    if len(selected_recs) >= target_n:
                        break
                    attrition[f"{cohort}_{role}"][status] += 1
                    if status == "ok" and feat_dict is not None:
                        selected_recs.append(n)
                        selected_feats.append(feat_dict)
        return selected_recs, selected_feats

    print(f"[5/5] Generating K={K_CONF} converged MMFF94 conformers (ZERO Cremer-Pople rejection, workers={workers})...", flush=True)

    # 1. Cohort A pairs -> A_cal (160 clean singleton components) + A_test (240 disjoint) + 60 indep-seed
    a_pair_nodes = [node_map[k] for k in sorted(node_map.keys()) if "A_pair" in node_map[k]["roles"]]
    a_pair_nodes.sort(key=lambda n: _sha256_str(f"M3D-23/A/pair_ord|{n['flat_smi']}"))

    A_cal_recs, A_cal_feats = _run_pair_pool(
        a_pair_nodes, "A_pair", "A", "E", "Z", TARGET_A_CAL,
        forbid_b_motif=True, require_single_tuple=True, min_self_ecfp_disjoint=True,
    )
    require(len(A_cal_recs) == TARGET_A_CAL, f"Cohort A_cal incomplete: {len(A_cal_recs)}/{TARGET_A_CAL}")

    a_test_cands = _filter_disjoint(a_pair_nodes, A_cal_recs)
    A_test_recs, A_test_feats = _run_pair_pool(
        a_test_cands, "A_pair", "A", "E", "Z", TARGET_A_TEST, min_self_ecfp_disjoint=True
    )
    if len(A_test_recs) < TARGET_A_TEST:
        used_f = {r["flat_smi"] for r in A_test_recs}
        rem = [n for n in a_test_cands if n["flat_smi"] not in used_f]
        ex_r, ex_f = _run_pair_pool(rem, "A_pair", "A", "E", "Z", TARGET_A_TEST - len(A_test_recs))
        A_test_recs.extend(ex_r)
        A_test_feats.extend(ex_f)
    require(len(A_test_recs) == TARGET_A_TEST, f"Cohort A_test incomplete: {len(A_test_recs)}/{TARGET_A_TEST}")

    indep_n = min(TARGET_A_INDEP_SEED_N, len(A_test_recs))
    indep_recs, indep_feats = _run_pair_pool(
        A_test_recs[:indep_n], "A_pair", "A", "E", "Z", indep_n, seed_ns="M3D-23/conf_indep_v1"
    )
    print(f"      Cohort A: cal={len(A_cal_recs)}, test={len(A_test_recs)}, indep={len(indep_recs)}", flush=True)

    # 2. Cohort B_test_single: exact equal per-cell counts across all 5 (ring_size, ring_dist) cells!
    #    Try 50/cell singleton components first, trimming equally across all 5 cells via ladder (50 -> 40 -> 30)!
    b_raw_nodes = [node_map[k] for k in sorted(node_map.keys()) if "B_single_pair" in node_map[k]["roles"]]
    b_clean_nodes = _filter_disjoint(b_raw_nodes, A_cal_recs + A_test_recs)
    b_by_cell: Dict[Tuple[int, int], List[dict]] = {c: [] for c in B_CELLS}
    for n in b_clean_nodes:
        cell = (int(n["roles"]["B_single_pair"]["ring_size"]), int(n["roles"]["B_single_pair"]["ring_dist"]))
        if cell in b_by_cell:
            b_by_cell[cell].append(n)
    for c in B_CELLS:
        b_by_cell[c].sort(key=lambda n: _sha256_str(f"M3D-23/B/cell|{c}|{n['flat_smi']}"))

    per_cell_recs: Dict[Tuple[int, int], List[dict]] = {}
    per_cell_feats: Dict[Tuple[int, int], List[dict]] = {}
    acc_b_nodes: List[dict] = []
    for c in B_CELLS:
        r_c, f_c = _run_pair_pool(
            b_by_cell[c], "B_single_pair", "B_single", "trans", "cis",
            TARGET_B_TEST_PER_CELL_LADDER[0],
            min_self_ecfp_disjoint=True,
            existing_self_nodes=acc_b_nodes,
        )
        per_cell_recs[c] = r_c
        per_cell_feats[c] = f_c
        acc_b_nodes.extend(r_c)

    min_avail = min(len(per_cell_recs[c]) for c in B_CELLS)
    chosen_per_cell = next((lvl for lvl in TARGET_B_TEST_PER_CELL_LADDER if min_avail >= lvl), min_avail)
    require(chosen_per_cell >= 30, f"Cohort B_test_single min cell too small: { {c: len(per_cell_recs[c]) for c in B_CELLS} }")
    B_test_recs: List[dict] = []
    B_test_feats: List[dict] = []
    for c in B_CELLS:
        B_test_recs.extend(per_cell_recs[c][:chosen_per_cell])
        B_test_feats.extend(per_cell_feats[c][:chosen_per_cell])
    print(
        f"      Cohort B_test_single: {len(B_test_recs)} pairs ({chosen_per_cell}/cell exact equal across 5 cells, "
        f"avail={ {f'r{c[0]}_d{c[1]}': len(per_cell_recs[c]) for c in B_CELLS} })",
        flush=True,
    )

    # 3. Cohort B_anchor_unlabeled (200 singletons, 40/cell, strictly label-blind, disjoint from A & B_test_single!)
    b_anc_raw = [node_map[k] for k in sorted(node_map.keys()) if "B_anchor_blind" in node_map[k]["roles"]]
    b_anc_clean = _filter_disjoint(b_anc_raw, A_cal_recs + A_test_recs + B_test_recs)
    b_anc_by_cell: Dict[Tuple[int, int], List[dict]] = {c: [] for c in B_CELLS}
    for n in b_anc_clean:
        cell = (int(n["roles"]["B_anchor_blind"]["ring_size"]), int(n["roles"]["B_anchor_blind"]["ring_dist"]))
        if cell in b_anc_by_cell:
            b_anc_by_cell[cell].append(n)
    for c in B_CELLS:
        b_anc_by_cell[c].sort(key=lambda n: _sha256_str(f"M3D-23/B/anc_cell|{c}|{n['flat_smi']}"))

    B_anc_recs: List[dict] = []
    B_anc_feats: List[Dict[str, np.ndarray]] = []
    for c in B_CELLS:
        rc, fc = _run_anchor_pool(b_anc_by_cell[c], "B_anchor_blind", "B_single", "any", TARGET_B_ANCHOR_PER_CELL)
        require(len(rc) == TARGET_B_ANCHOR_PER_CELL, f"B_anchor_unlabeled cell {c} short: {len(rc)}/{TARGET_B_ANCHOR_PER_CELL}")
        B_anc_recs.extend(rc)
        B_anc_feats.extend(fc)
    b_anc_posthoc_lbls = Counter(r["roles"]["B_anchor_blind"]["posthoc_true_label"] for r in B_anc_recs)
    print(f"      Cohort B_anchor_unlabeled: {len(B_anc_recs)} (40/cell, label-blind post-hoc split={dict(b_anc_posthoc_lbls)})", flush=True)

    # 4. Cohort B_test_distractor (up to 50 multi-tuple challenge pairs, disjoint from A & B_single & B_anc!)
    forbid_so_far = A_cal_recs + A_test_recs + B_test_recs + B_anc_recs
    b_dist_raw = [node_map[k] for k in sorted(node_map.keys()) if "B_dist_pair" in node_map[k]["roles"]]
    b_dist_raw.sort(key=lambda n: _sha256_str(f"M3D-23/B/dist_ord|{n['flat_smi']}"))
    b_dist_clean = _filter_disjoint(b_dist_raw, forbid_so_far)
    B_dist_recs, B_dist_feats = _run_pair_pool(
        b_dist_clean, "B_dist_pair", "B_distractor", "trans", "cis",
        TARGET_B_DISTRACTOR_MAX, min_self_ecfp_disjoint=True,
    )
    print(f"      Cohort B_test_distractor: {len(B_dist_recs)} multi-core challenge pairs (from {len(b_dist_clean)} disjoint cands).", flush=True)

    # 5. Cohort A_anchor (1024 = 512 E + 512 Z, disjoint from ALL above!)
    forbid_for_A_anc = forbid_so_far + B_dist_recs
    a_anc_E_raw = [node_map[k] for k in sorted(node_map.keys()) if "A_anchor_E" in node_map[k]["roles"]]
    a_anc_Z_raw = [node_map[k] for k in sorted(node_map.keys()) if "A_anchor_Z" in node_map[k]["roles"]]
    a_anc_E_raw.sort(key=lambda n: _sha256_str(f"M3D-23/A/ancE|{n['flat_smi']}"))
    a_anc_Z_raw.sort(key=lambda n: _sha256_str(f"M3D-23/A/ancZ|{n['flat_smi']}"))
    a_anc_E_cands = _filter_disjoint(a_anc_E_raw, forbid_for_A_anc)
    a_anc_Z_cands = _filter_disjoint(a_anc_Z_raw, forbid_for_A_anc)
    A_anc_E_recs, A_anc_E_feats = _run_anchor_pool(a_anc_E_cands, "A_anchor_E", "A", "E", TARGET_A_ANCHOR // 2)
    A_anc_Z_recs, A_anc_Z_feats = _run_anchor_pool(a_anc_Z_cands, "A_anchor_Z", "A", "Z", TARGET_A_ANCHOR // 2)
    A_anc_recs = A_anc_E_recs + A_anc_Z_recs
    A_anc_feats = A_anc_E_feats + A_anc_Z_feats
    require(len(A_anc_E_recs) == TARGET_A_ANCHOR // 2 and len(A_anc_Z_recs) == TARGET_A_ANCHOR // 2, "Incomplete A_anchor")
    A_anc_labels = np.array([1] * len(A_anc_E_recs) + [-1] * len(A_anc_Z_recs), dtype=np.int8)
    print(f"      Cohort A_anchor: {len(A_anc_E_recs)} E + {len(A_anc_Z_recs)} Z = {len(A_anc_recs)}.", flush=True)

    # 6. Cohort C (C_cal=128, C_test=200, C_anchor=512, mutually disjoint & disjoint from ALL A/B splits!)
    forbid_AB = forbid_for_A_anc + A_anc_recs
    c_pair_raw = [node_map[k] for k in sorted(node_map.keys()) if "C_pair" in node_map[k]["roles"]]
    c_pair_raw.sort(key=lambda n: _sha256_str(f"M3D-23/C/pair_ord|{n['flat_smi']}"))
    c_pair_clean = _filter_disjoint(c_pair_raw, forbid_AB)

    C_cal_recs, C_cal_feats = _run_pair_pool(
        c_pair_clean, "C_pair", "C", "R", "S", TARGET_C_CAL, min_self_ecfp_disjoint=True
    )
    c_test_clean = _filter_disjoint(c_pair_clean, C_cal_recs)
    C_test_recs, C_test_feats = _run_pair_pool(
        c_test_clean, "C_pair", "C", "R", "S", TARGET_C_TEST, min_self_ecfp_disjoint=True
    )
    require(len(C_cal_recs) == TARGET_C_CAL and len(C_test_recs) == TARGET_C_TEST, "Incomplete C pairs")

    forbid_for_C_anc = forbid_AB + C_cal_recs + C_test_recs
    c_anc_R_raw = [node_map[k] for k in sorted(node_map.keys()) if "C_anchor_R" in node_map[k]["roles"]]
    c_anc_S_raw = [node_map[k] for k in sorted(node_map.keys()) if "C_anchor_S" in node_map[k]["roles"]]
    c_anc_R_raw.sort(key=lambda n: _sha256_str(f"M3D-23/C/ancR|{n['flat_smi']}"))
    c_anc_S_raw.sort(key=lambda n: _sha256_str(f"M3D-23/C/ancS|{n['flat_smi']}"))
    C_anc_R_recs, C_anc_R_feats = _run_anchor_pool(
        _filter_disjoint(c_anc_R_raw, forbid_for_C_anc), "C_anchor_R", "C", "R", TARGET_C_ANCHOR // 2
    )
    C_anc_S_recs, C_anc_S_feats = _run_anchor_pool(
        _filter_disjoint(c_anc_S_raw, forbid_for_C_anc), "C_anchor_S", "C", "S", TARGET_C_ANCHOR // 2
    )
    C_anc_recs = C_anc_R_recs + C_anc_S_recs
    C_anc_feats = C_anc_R_feats + C_anc_S_feats
    require(len(C_anc_R_recs) == TARGET_C_ANCHOR // 2 and len(C_anc_S_recs) == TARGET_C_ANCHOR // 2, "Incomplete C_anchor")
    C_anc_labels = np.array([1] * len(C_anc_R_recs) + [-1] * len(C_anc_S_recs), dtype=np.int8)
    print(f"      Cohort C: anchors={len(C_anc_recs)}, cal={len(C_cal_recs)}, test={len(C_test_recs)}.", flush=True)

    # --- FINAL JOINT UNION-FIND OVER ALL 9 SPLITS ---
    split_records = {
        "A_anchor": A_anc_recs,
        "A_cal": A_cal_recs,
        "A_test": A_test_recs,
        "B_anchor_unlabeled": B_anc_recs,
        "B_test_single": B_test_recs,
        "B_test_distractor": B_dist_recs,
        "C_anchor": C_anc_recs,
        "C_cal": C_cal_recs,
        "C_test": C_test_recs,
    }
    all_selected = [r for sp in sorted(split_records.keys()) for r in split_records[sp]]
    final_cids = build_joint_components(all_selected)
    for n, cid in zip(all_selected, final_cids):
        n["comp_id"] = int(cid)
    comp_sizes = Counter(int(c) for c in final_cids)

    # Hard 9-split cross-disjointness & exclusion check!
    from .stereo3d_cohort import verify_cross_split_disjointness

    non_empty_splits = {k: v for k, v in split_records.items() if len(v) > 0}
    disjoint_report = verify_cross_split_disjointness(non_empty_splits, excl)

    # P0-1 Exhaustive final historical ECFP4 < 0.40 verification across ALL 9 splits vs ALL 21,524 prior-study mols!
    ecfp4_gen_final = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048, includeChirality=False)
    max_hist_ecfp4_by_split: Dict[str, float] = {}
    for sp_name, recs in sorted(non_empty_splits.items()):
        sp_max = 0.0
        for r in recs:
            sim = max_ecfp4_against_ref(r["flat_smi"], excl["ecfp4_fps"], ecfp4_gen_final)
            require(
                sim < 0.40,
                f"HISTORICAL ECFP4 VIOLATION in {sp_name} for {r['flat_smi']}: max_sim={sim:.6f} >= 0.40",
            )
            if sim > sp_max:
                sp_max = sim
        max_hist_ecfp4_by_split[sp_name] = round(float(sp_max), 6)
    disjoint_report["historical_ecfp4_ref_n"] = int(excl["ecfp4_ref_n"])
    disjoint_report["historical_ecfp4_violations"] = 0
    disjoint_report["max_historical_ecfp4_by_split"] = max_hist_ecfp4_by_split
    disjoint_report["global_max_historical_ecfp4"] = max(max_hist_ecfp4_by_split.values()) if max_hist_ecfp4_by_split else 0.0
    print(
        f"      Verified 0 historical ECFP4 >= 0.40 violations across all {len(all_selected)} molecules "
        f"(global max vs {excl['ecfp4_ref_n']} prior-study mols = {disjoint_report['global_max_historical_ecfp4']:.4f}).",
        flush=True,
    )

    # Verify B_test_single has 100% singleton components (n_components == n_pairs) so cell-stratified & component means match identically!
    b_single_comps = Counter(r["comp_id"] for r in B_test_recs)
    require(
        len(b_single_comps) == len(B_test_recs),
        f"Expected 100% singleton components in B_test_single, got {len(b_single_comps)}/{len(B_test_recs)}",
    )

    # Exact Symmetry Invariant Audit across ALL pair splits!
    sym_audit: Dict[str, float] = {}
    pair_checks = [
        ("A_cal", A_cal_feats, "pos", "neg"),
        ("A_test", A_test_feats, "pos", "neg"),
        ("B_test_single", B_test_feats, "pos", "neg"),
        ("C_cal_mir", C_cal_feats, "pos_mir", "neg_mir"),
        ("C_test_mir", C_test_feats, "pos_mir", "neg_mir"),
        ("C_test_ind", C_test_feats, "pos_ind", "neg_ind"),
    ]
    if B_dist_feats:
        pair_checks.append(("B_test_distractor", B_dist_feats, "pos", "neg"))

    for pname, plist, pkey, nkey in pair_checks:
        max_b2d = 0.0
        max_d15 = 0.0
        for f in plist:
            for bk in ("Blind_2D_ap", "Blind_2D_tt", "Blind_2D_ph", "Blind_2D_mo"):
                max_b2d = max(max_b2d, float(np.max(np.abs(f[pkey][bk].astype(np.float64) - f[nkey][bk].astype(np.float64)))))
            max_d15 = max(max_d15, float(np.max(np.abs(f[pkey]["desc_15d"] - f[nkey]["desc_15d"]))))
        require(max_b2d <= 1e-12, f"Nonzero Blind_2D pair diff in {pname}: {max_b2d}")
        require(max_d15 <= 1e-12, f"Nonzero desc_15d pair diff in {pname}: {max_d15}")
        sym_audit[f"{pname}_max_blind2d_diff"] = max_b2d
        sym_audit[f"{pname}_max_desc15_diff"] = max_d15

    for cname, plist in (("C_cal_mir", C_cal_feats), ("C_test_mir", C_test_feats)):
        max_e3 = max(
            float(np.max(np.abs(f["pos_mir"][ch] - f["neg_mir"][ch])))
            for f in plist
            for ch in (
                "R3D_EffRes",
                "Spec3D_BurgHeat",
                "Shape3D_Fold",
                "Metric3D_2D_Ratio",
                "NormalBundle_Resolvent",
                "Rg_only",
                "R3_shell3_only",
            )
        )
        max_odd = max(
            float(np.max(np.abs(f["pos_mir"]["Chiral3D_Clifford"] + f["neg_mir"]["Chiral3D_Clifford"])))
            for f in plist
        )
        require(max_e3 <= 1e-12, f"Nonzero E(3) mirror diff in {cname}: {max_e3}")
        require(max_odd <= 1e-12, f"Nonzero chiral oddness residual in {cname}: {max_odd}")
        sym_audit[f"{cname}_max_e3_mirror_diff"] = max_e3
        sym_audit[f"{cname}_max_chiral_odd_residual"] = max_odd

    # Pack NPZ bundle cleanly
    npz_data: Dict[str, np.ndarray] = {}
    npz_data.update(_stack_feature_dict(A_anc_feats, "A_anchor"))
    npz_data["A_anchor__labels"] = A_anc_labels
    npz_data["A_anchor__groups"] = np.array([r["comp_id"] for r in A_anc_recs], dtype=np.int64)

    npz_data.update(_stack_feature_dict([f["pos"] for f in A_cal_feats], "A_cal_pos"))
    npz_data.update(_stack_feature_dict([f["neg"] for f in A_cal_feats], "A_cal_neg"))
    npz_data["A_cal__groups"] = np.array([r["comp_id"] for r in A_cal_recs], dtype=np.int64)

    npz_data.update(_stack_feature_dict([f["pos"] for f in A_test_feats], "A_test_pos"))
    npz_data.update(_stack_feature_dict([f["neg"] for f in A_test_feats], "A_test_neg"))
    npz_data["A_test__groups"] = np.array([r["comp_id"] for r in A_test_recs], dtype=np.int64)

    indep_idx_map = {r["flat_smi"]: i for i, r in enumerate(A_test_recs)}
    npz_data["A_test_indep__idx"] = np.array([indep_idx_map[r["flat_smi"]] for r in indep_recs], dtype=np.int64)
    npz_data.update(_stack_feature_dict([f["pos"] for f in indep_feats], "A_test_indep_pos"))
    npz_data.update(_stack_feature_dict([f["neg"] for f in indep_feats], "A_test_indep_neg"))

    npz_data.update(_stack_feature_dict(B_anc_feats, "B_anchor_unlabeled"))
    npz_data["B_anchor_unlabeled__groups"] = np.array([r["comp_id"] for r in B_anc_recs], dtype=np.int64)
    npz_data["B_anchor_unlabeled__ring_size"] = np.array([r["roles"]["B_anchor_blind"]["ring_size"] for r in B_anc_recs], dtype=np.int32)
    npz_data["B_anchor_unlabeled__ring_dist"] = np.array([r["roles"]["B_anchor_blind"]["ring_dist"] for r in B_anc_recs], dtype=np.int32)

    npz_data.update(_stack_feature_dict([f["pos"] for f in B_test_feats], "B_test_single_pos"))
    npz_data.update(_stack_feature_dict([f["neg"] for f in B_test_feats], "B_test_single_neg"))
    npz_data["B_test_single__groups"] = np.array([r["comp_id"] for r in B_test_recs], dtype=np.int64)
    npz_data["B_test_single__ring_size"] = np.array([r["roles"]["B_single_pair"]["ring_size"] for r in B_test_recs], dtype=np.int32)
    npz_data["B_test_single__ring_dist"] = np.array([r["roles"]["B_single_pair"]["ring_dist"] for r in B_test_recs], dtype=np.int32)
    npz_data["B_test_single__is_heterocycle"] = np.array([1 if r["roles"]["B_single_pair"]["is_heterocycle"] else 0 for r in B_test_recs], dtype=np.int8)
    npz_data["B_test_single__has_spectator"] = np.array([1 if r["roles"]["B_single_pair"]["has_spectator"] else 0 for r in B_test_recs], dtype=np.int8)

    if B_dist_recs:
        npz_data.update(_stack_feature_dict([f["pos"] for f in B_dist_feats], "B_test_distractor_pos"))
        npz_data.update(_stack_feature_dict([f["neg"] for f in B_dist_feats], "B_test_distractor_neg"))
        npz_data["B_test_distractor__groups"] = np.array([r["comp_id"] for r in B_dist_recs], dtype=np.int64)
        npz_data["B_test_distractor__ring_size"] = np.array([r["roles"]["B_dist_pair"]["ring_size"] for r in B_dist_recs], dtype=np.int32)
        npz_data["B_test_distractor__ring_dist"] = np.array([r["roles"]["B_dist_pair"]["ring_dist"] for r in B_dist_recs], dtype=np.int32)
        npz_data["B_test_distractor__n_tuples"] = np.array([r["roles"]["B_dist_pair"]["n_tuples"] for r in B_dist_recs], dtype=np.int32)

    npz_data.update(_stack_feature_dict(C_anc_feats, "C_anchor"))
    npz_data["C_anchor__labels"] = C_anc_labels
    npz_data["C_anchor__groups"] = np.array([r["comp_id"] for r in C_anc_recs], dtype=np.int64)

    npz_data.update(_stack_feature_dict([f["pos_mir"] for f in C_cal_feats], "C_cal_mir_pos"))
    npz_data.update(_stack_feature_dict([f["neg_mir"] for f in C_cal_feats], "C_cal_mir_neg"))
    npz_data.update(_stack_feature_dict([f["pos_ind"] for f in C_cal_feats], "C_cal_ind_pos"))
    npz_data.update(_stack_feature_dict([f["neg_ind"] for f in C_cal_feats], "C_cal_ind_neg"))
    npz_data["C_cal__groups"] = np.array([r["comp_id"] for r in C_cal_recs], dtype=np.int64)

    npz_data.update(_stack_feature_dict([f["pos_mir"] for f in C_test_feats], "C_test_mir_pos"))
    npz_data.update(_stack_feature_dict([f["neg_mir"] for f in C_test_feats], "C_test_mir_neg"))
    npz_data.update(_stack_feature_dict([f["pos_ind"] for f in C_test_feats], "C_test_ind_pos"))
    npz_data.update(_stack_feature_dict([f["neg_ind"] for f in C_test_feats], "C_test_ind_neg"))
    npz_data["C_test__groups"] = np.array([r["comp_id"] for r in C_test_recs], dtype=np.int64)

    bundle_path = OUT_DIR / "cohort_bundle.npz"
    np.savez_compressed(bundle_path, **npz_data)
    bundle_sha = digest(bundle_path)

    def _split_seal(recs: List[dict]) -> dict:
        c_cnts = Counter(r["comp_id"] for r in recs)
        return {
            "n": len(recs),
            "n_components": len(c_cnts),
            "max_component_size": max(c_cnts.values()) if c_cnts else 0,
            "ik14_sha256": _sorted_keys_sha([r["ik14"] for r in recs]) if recs else "",
            "flat_smi_sha256": _sorted_keys_sha([r["flat_smi"] for r in recs]) if recs else "",
            "ordered_flat_sha256": hashlib.sha256(
                ("\n".join(r["flat_smi"] for r in recs) + "\n").encode("utf-8")
            ).hexdigest() if recs else "",
        }

    # Post-inclusion Cremer-Pople audit on Cohort B_test_single (showing what M3D-22's rule WOULD have dropped!)
    cp_b_pos = np.array([float(f["pos"]["cp_min_abs_proj"][0]) for f in B_test_feats])
    cp_b_neg = np.array([float(f["neg"]["cp_min_abs_proj"][0]) for f in B_test_feats])
    cp_ag_pos = np.array([float(f["pos"]["cp_parity_agree_rate"][0]) for f in B_test_feats])
    cp_ag_neg = np.array([float(f["neg"]["cp_parity_agree_rate"][0]) for f in B_test_feats])
    b_posthoc_cp = {
        "n_pairs": len(B_test_recs),
        "n_pairs_with_cp_min_abs_lt_015": int(np.sum(np.minimum(cp_b_pos, cp_b_neg) < 0.15)),
        "n_pairs_with_cp_parity_disagree": int(np.sum((cp_ag_pos < 1.0) | (cp_ag_neg < 1.0))),
        "frac_spectator_core": float(np.mean([1.0 if r["roles"]["B_single_pair"]["has_spectator"] else 0.0 for r in B_test_recs])),
        "frac_heterocycle": float(np.mean([1.0 if r["roles"]["B_single_pair"]["is_heterocycle"] else 0.0 for r in B_test_recs])),
    }

    # FULL identity manifests for ALL 9 splits (including all anchor baths!)
    manifests = {
        "A_anchor": [
            {
                "flat_smi": r["flat_smi"],
                "ik14": r["ik14"],
                "comp_id": r["comp_id"],
                "label": "E" if lbl == 1 else "Z",
                "iso_smi": r["roles"]["A_anchor_E" if lbl == 1 else "A_anchor_Z"]["iso_smi"],
            }
            for r, lbl in zip(A_anc_recs, A_anc_labels.tolist())
        ],
        "A_cal": [
            {
                "flat_smi": r["flat_smi"],
                "ik14": r["ik14"],
                "comp_id": r["comp_id"],
                "pos_smi": r["roles"]["A_pair"]["pos_smi"],
                "neg_smi": r["roles"]["A_pair"]["neg_smi"],
            }
            for r in A_cal_recs
        ],
        "A_test": [
            {
                "flat_smi": r["flat_smi"],
                "ik14": r["ik14"],
                "comp_id": r["comp_id"],
                "pos_smi": r["roles"]["A_pair"]["pos_smi"],
                "neg_smi": r["roles"]["A_pair"]["neg_smi"],
            }
            for r in A_test_recs
        ],
        "B_anchor_unlabeled": [
            {
                "flat_smi": r["flat_smi"],
                "ik14": r["ik14"],
                "comp_id": r["comp_id"],
                "iso_smi": r["roles"]["B_anchor_blind"]["iso_smi"],
                "ring_size": r["roles"]["B_anchor_blind"]["ring_size"],
                "ring_dist": r["roles"]["B_anchor_blind"]["ring_dist"],
                "posthoc_true_label": r["roles"]["B_anchor_blind"]["posthoc_true_label"],
            }
            for r in B_anc_recs
        ],
        "B_test_single": [
            {
                "flat_smi": r["flat_smi"],
                "ik14": r["ik14"],
                "comp_id": r["comp_id"],
                "pos_smi": r["roles"]["B_single_pair"]["pos_smi"],
                "neg_smi": r["roles"]["B_single_pair"]["neg_smi"],
                "ring_size": r["roles"]["B_single_pair"]["ring_size"],
                "ring_dist": r["roles"]["B_single_pair"]["ring_dist"],
                "is_heterocycle": r["roles"]["B_single_pair"]["is_heterocycle"],
                "has_spectator": r["roles"]["B_single_pair"]["has_spectator"],
            }
            for r in B_test_recs
        ],
        "B_test_distractor": [
            {
                "flat_smi": r["flat_smi"],
                "ik14": r["ik14"],
                "comp_id": r["comp_id"],
                "pos_smi": r["roles"]["B_dist_pair"]["pos_smi"],
                "neg_smi": r["roles"]["B_dist_pair"]["neg_smi"],
                "ring_size": r["roles"]["B_dist_pair"]["ring_size"],
                "ring_dist": r["roles"]["B_dist_pair"]["ring_dist"],
                "n_tuples": r["roles"]["B_dist_pair"]["n_tuples"],
            }
            for r in B_dist_recs
        ],
        "C_anchor": [
            {
                "flat_smi": r["flat_smi"],
                "ik14": r["ik14"],
                "comp_id": r["comp_id"],
                "label": "R" if lbl == 1 else "S",
                "iso_smi": r["roles"]["C_anchor_R" if lbl == 1 else "C_anchor_S"]["iso_smi"],
            }
            for r, lbl in zip(C_anc_recs, C_anc_labels.tolist())
        ],
        "C_cal": [
            {
                "flat_smi": r["flat_smi"],
                "ik14": r["ik14"],
                "comp_id": r["comp_id"],
                "pos_smi": r["roles"]["C_pair"]["pos_smi"],
                "neg_smi": r["roles"]["C_pair"]["neg_smi"],
                "mirror_src": f["mirror_src"],
            }
            for r, f in zip(C_cal_recs, C_cal_feats)
        ],
        "C_test": [
            {
                "flat_smi": r["flat_smi"],
                "ik14": r["ik14"],
                "comp_id": r["comp_id"],
                "pos_smi": r["roles"]["C_pair"]["pos_smi"],
                "neg_smi": r["roles"]["C_pair"]["neg_smi"],
                "mirror_src": f["mirror_src"],
            }
            for r, f in zip(C_test_recs, C_test_feats)
        ],
    }

    lock_doc = {
        "study_id": "M3D-23",
        "run_id": "ring3d01",
        "amendment_id": amend_sources["amendment_id"],
        "amendment_sources_sha256": amend_sha,
        "r1_rejected_lock_rel": "results/molecular_3d_reconstructed/ring3d01/r1_rejected_pre_audit/cohort_lock.json",
        "r1_rejected_lock_sha256": amend_sources["r1_rejected_lock_sha256"],
        "outcome_blind": True,
        "cremer_pople_rejection_removed": True,
        "rdkit_version": Chem.rdBase.rdkitVersion,
        "inputs_manifest_sha256": digest(MANIFEST_PATH),
        "sources_sha256": EXPECTED_SOURCES_SHA256,
        "cohort_bundle_rel": "results/molecular_3d_reconstructed/ring3d01/cohort_bundle.npz",
        "cohort_bundle_sha256": bundle_sha,
        "m3d22_retained_4700_rel": "results/molecular_3d_reconstructed/ring3d01/m3d22_retained_4700.json.gz",
        "m3d22_retained_4700_sha256": digest(m22_ret_path),
        "dev_shards_excl_v2_rel": "results/molecular_3d_reconstructed/ring3d01/dev_shards_excl_v2.json.gz",
        "dev_shards_excl_v2_sha256": excl["dev_shards_excl_v2_sha256"],
        "exclusion_universe": {
            "m3d22_baseline_n": excl["m3d22_baseline_n"],
            "m3d22_baseline_sha256": excl["m3d22_baseline_sha256"],
            "dev_extra_smiles_added_n": excl["dev_extra_smiles_added_n"],
            "dev_multiring_n": excl["dev_multiring_n"],
            "dev_multiring_added_n": excl["dev_multiring_added_n"],
            "ecfp4_ref_n": excl["ecfp4_ref_n"],
            "ecfp4_ref_sha256": excl["ecfp4_ref_sha256"],
            "m3d22_retained_4700_ik14_n": excl["m3d22_retained_4700_ik14_n"],
            "m3d22_retained_4700_flat_n": excl["m3d22_retained_4700_flat_n"],
            "m3d22_retained_4700_mr_n": excl["m3d22_retained_4700_mr_n"],
            "dev_shards": excl["dev_shards"],
            "n_ik14": excl["n_ik14"],
            "n_flat_smi": excl["n_flat_smi"],
            "n_multiring": excl["n_multiring"],
            "ik14_sha256": excl["ik14_sha256"],
            "flat_smi_sha256": excl["flat_smi_sha256"],
            "multiring_sha256": excl["multiring_sha256"],
            "excluded_hits_during_scan": mined["excluded_hits"],
        },
        "scanned_shards": mined["scanned_shards"],
        "total_rows_scanned": mined["total_rows_scanned"],
        "joint_component_diagnostics": {
            "n_selected_nodes": len(all_selected),
            "n_total_components": len(comp_sizes),
            "top10_component_sizes": [int(sz) for _, sz in comp_sizes.most_common(10)],
        },
        "splits": {name: _split_seal(recs) for name, recs in split_records.items()},
        "cohort_A_indep_seed_n": len(indep_recs),
        "cohort_B_single_per_cell_chosen": chosen_per_cell,
        "cohort_B_anchor_unlabeled_posthoc_labels": dict(b_anc_posthoc_lbls),
        "cohort_B_post_inclusion_cremer_pople_audit": b_posthoc_cp,
        "cohort_C_mirror_src_counts": {
            "cal": dict(Counter(f["mirror_src"] for f in C_cal_feats)),
            "test": dict(Counter(f["mirror_src"] for f in C_test_feats)),
        },
        "conformer_attrition": {k: dict(v) for k, v in sorted(attrition.items())},
        "disjointness_audit": disjoint_report,
        "symmetry_audit": sym_audit,
        "manifests": manifests,
    }

    lock_path = OUT_DIR / "cohort_lock.json"
    lock_path.write_text(json.dumps(lock_doc, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(f"DONE! Saved {bundle_path.name} ({bundle_sha[:16]}...) and {lock_path.name}.", flush=True)
    return lock_doc


def main() -> None:
    ap = argparse.ArgumentParser(description="Build outcome-blind M3D-23 ring3d01 cohorts.")
    ap.add_argument("--workers", type=int, default=max(1, min(6, (os.cpu_count() or 4) - 1)))
    ap.add_argument("--max-shards", type=int, default=None)
    ap.add_argument("--woven-archive", type=Path, default=None)
    args = ap.parse_args()
    build_cohorts_m3d23(workers=args.workers, max_shards=args.max_shards, woven_archive=args.woven_archive)


if __name__ == "__main__":
    main()
