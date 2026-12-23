"""Complete historical exclusion recovery & verification for M3D-26 (tare3d01).

Resolves Stage-1 Co-Design P0-2 cleanly:
  1. Recovers ALL retained & anchor structures from M3D-22's THREE preserved superseded cohorts
     (R1, R2, R3 under results/molecular_3d_reconstructed/stereo3d01/r{1,2,3}_superseded_outcome_blind)
     in a single parallel pass over shard_044..068, proving ALL 63/63 cryptographic SHA-256
     split seals (21 seals x 3 cohorts) against their archived cohort_lock.json files!
  2. Archives ALL 1,200 M2D-L20 molecules (verified against pinned SHA-256 a6077a2fbb03...)
     into a compact self-contained repo archive (zero external-drive dependency during replay!).
  3. Combines with the inherited M3D-25 exclusion universe (M2D-L1..L19B, dev shards 001..003/043,
     M3D-01..M3D-24, M3D-22 final 4,700, M3D-23 rejected R1) + M3D-25 final (540) + M3D-25
     rejected R1 (+31) into one unified stereo-blind ECFP4 < 0.40 + ik14 + std_ik14 + multiring
     exclusion universe, transparently separating identity coverage vs fingerprint coverage.
"""
from __future__ import annotations

import argparse
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
import gzip
import json
import os
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import pyarrow.parquet as pq
from huggingface_hub import hf_hub_download
from rdkit import Chem, RDLogger

from .adapter import HERE, RESULTS, ROOT, digest, require
from .ring3d_cohort import (
    _m3d22_anchor_recovery_chunk,
    _sig_2d_bytes,
    _verify_all_21_m3d22_seals,
    compile_ecfp4_fps,
)
from .speak3d_cohort import build_speak3d_exclusion_universe, verify_speak3d_sources
from .stereo3d_cohort import _multiring_murcko, _sha256_str, _standardize_parent_ik14, _strip_stereo

RDLogger.DisableLog("rdApp.*")

M3D22_SUPERSEDED_DIRS = (
    ("r1", RESULTS / "stereo3d01" / "r1_superseded_outcome_blind"),
    ("r2", RESULTS / "stereo3d01" / "r2_superseded_outcome_blind"),
    ("r3", RESULTS / "stereo3d01" / "r3_superseded_outcome_blind"),
)
M3D25_FINAL_LOCK = RESULTS / "speak3d01" / "cohort_lock.json"
M3D25_R1_LOCK = RESULTS / "speak3d01" / "r1_rejected_pre_audit" / "cohort_lock.json"
TARE_OUT_DIR = RESULTS / "tare3d01"
M3D22_SUP_ARCHIVE = TARE_OUT_DIR / "m3d22_superseded_r1_r3_recovered.json.gz"
M2D_L20_ARCHIVE = TARE_OUT_DIR / "m2d_l20_excl.json.gz"
M2D_L20_EXPECTED_SHA256 = "a6077a2fbb033a6f234397913795dc42a90969f6c2da77043c532bfc9835d180"


def _extract_m3d22_cohort_targets(cdir: Path) -> dict:
    lock_path = cdir / "cohort_lock.json"
    bundle_path = cdir / "cohort_bundle.npz"
    lock = json.loads(lock_path.read_text(encoding="utf-8"))
    bundle = np.load(bundle_path)

    pair_splits: Dict[str, List[dict]] = {}
    for sp_name in ("A_cal", "A_test", "B_test", "C_cal", "C_test"):
        recs = []
        for item in lock["manifests"][sp_name]:
            fs = item["flat_smi"]
            m = Chem.MolFromSmiles(fs)
            require(m is not None, f"Bad M3D-22 flat_smi in {cdir.name}/{sp_name}: {fs}")
            recs.append({
                "flat_smi": fs,
                "ik14": item["ik14"],
                "std_ik14": _standardize_parent_ik14(m),
                "mr": _multiring_murcko(m),
            })
        pair_splits[sp_name] = recs

    target_A_sigs: Dict[bytes, List[int]] = defaultdict(list)
    pref_A: set = set()
    A_ap = bundle["A_anchor__Blind_2D_ap"]
    A_tt = bundle["A_anchor__Blind_2D_tt"]
    A_d15 = bundle["A_anchor__desc_15d"]
    A_lbl = bundle["A_anchor__labels"].copy()
    for i in range(len(A_lbl)):
        s = _sig_2d_bytes(A_ap[i], A_tt[i], A_d15[i])
        target_A_sigs[s].append(i)
        pref_A.add((int(round(A_d15[i, 9])), int(round(A_d15[i, 6])), round(float(A_d15[i, 0]), 2)))

    target_C_sigs: Dict[bytes, List[int]] = defaultdict(list)
    pref_C: set = set()
    C_ap = bundle["C_anchor__Blind_2D_ap"]
    C_tt = bundle["C_anchor__Blind_2D_tt"]
    C_d15 = bundle["C_anchor__desc_15d"]
    C_lbl = bundle["C_anchor__labels"].copy()
    for i in range(len(C_lbl)):
        s = _sig_2d_bytes(C_ap[i], C_tt[i], C_d15[i])
        target_C_sigs[s].append(i)
        pref_C.add((int(round(C_d15[i, 9])), int(round(C_d15[i, 6])), round(float(C_d15[i, 0]), 2)))

    return {
        "lock_sha256": digest(lock_path),
        "bundle_sha256": digest(bundle_path),
        "lock": lock,
        "pair_splits": pair_splits,
        "target_A_sigs": target_A_sigs,
        "target_C_sigs": target_C_sigs,
        "pref_A": pref_A,
        "pref_C": pref_C,
        "A_lbl": A_lbl,
        "C_lbl": C_lbl,
    }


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
            lbl_smis = sorted(
                {fs for (lb, fs) in cands if lb == want_lbl},
                key=lambda s: _sha256_str(f"{salt}|{s}"),
            )
            require(len(lbl_smis) >= 1, f"Failed to recover M3D-22 anchor row {row_i} ({want_lbl})")
            if len(idxs) == 1:
                ordered[row_i] = lbl_smis[0]
            else:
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


def recover_and_verify_m3d22_superseded_r1_r3(
    workers: int = 8,
    out_path: Path = M3D22_SUP_ARCHIVE,
    force_rebuild: bool = False,
) -> Dict[str, object]:
    """Recover ALL 3 x 4,700 molecules across M3D-22 superseded R1-R3 and verify ALL 63/63 split SHA-256 seals."""
    if out_path.exists() and not force_rebuild:
        cached = json.loads(gzip.decompress(out_path.read_bytes()).decode("utf-8"))
        # Always re-verify ALL 63/63 split SHA-256 seals against the live M3D-22 superseded cohort locks!
        for tag, cdir in M3D22_SUPERSEDED_DIRS:
            lock = json.loads((cdir / "cohort_lock.json").read_text(encoding="utf-8"))
            require(cached["cohorts"][tag]["lock_sha256"] == digest(cdir / "cohort_lock.json"), f"{tag} lock SHA drift")
            _verify_all_21_m3d22_seals(cached["cohorts"][tag]["splits"], lock)
        return cached

    ring_sources = json.loads((HERE / "ring3d_sources.json").read_text(encoding="utf-8"))
    m22_shards = sorted(ring_sources["m3d22_scanned_shards_excluded"].items())
    repo_id = ring_sources["dataset"]
    revision = ring_sources["revision"]

    targets_by_tag: Dict[str, dict] = {}
    union_pref_A: set = set()
    union_pref_C: set = set()
    union_A_sigs: set = set()
    union_C_sigs: set = set()
    for tag, cdir in M3D22_SUPERSEDED_DIRS:
        t = _extract_m3d22_cohort_targets(cdir)
        targets_by_tag[tag] = t
        union_pref_A |= t["pref_A"]
        union_pref_C |= t["pref_C"]
        union_A_sigs |= set(t["target_A_sigs"].keys())
        union_C_sigs |= set(t["target_C_sigs"].keys())

    found_A_by_sig: Dict[bytes, set] = defaultdict(set)
    found_C_by_sig: Dict[bytes, set] = defaultdict(set)

    print(
        f"[m3d22-sup] Recovering ALL M3D-22 R1-R3 superseded anchors in ONE pass over {len(m22_shards)} shards "
        f"(union A_sigs={len(union_A_sigs)}, C_sigs={len(union_C_sigs)})...",
        flush=True,
    )
    with ProcessPoolExecutor(max_workers=workers) as ex:
        for si, (sname, exp_sha) in enumerate(m22_shards, 1):
            lp = Path(
                hf_hub_download(
                    repo_id=repo_id,
                    filename=f"data/{sname}",
                    repo_type="dataset",
                    revision=revision,
                    local_files_only=True,
                )
            )
            require(digest(lp) == exp_sha, f"M3D-22 shard SHA mismatch for {sname}")
            tbl = pq.read_table(lp, columns=["SMILES"])
            smis = tbl.column("SMILES").to_pylist()
            ch_sz = max(8000, (len(smis) + workers * 4 - 1) // (workers * 4))
            tasks = [(smis[i : i + ch_sz], union_pref_A, union_pref_C) for i in range(0, len(smis), ch_sz)]
            for res in ex.map(_m3d22_anchor_recovery_chunk, tasks):
                for cohort, label, flat_smi, sig in res:
                    if cohort == "A" and sig in union_A_sigs:
                        found_A_by_sig[sig].add((label, flat_smi))
                    elif cohort == "C" and sig in union_C_sigs:
                        found_C_by_sig[sig].add((label, flat_smi))
            if si % 5 == 0 or si == len(m22_shards):
                print(
                    f"  [m3d22-sup {si:02d}/{len(m22_shards)}] {sname}: "
                    f"A_sigs={len(found_A_by_sig)}/{len(union_A_sigs)}, C_sigs={len(found_C_by_sig)}/{len(union_C_sigs)}",
                    flush=True,
                )

    cohorts_out: Dict[str, dict] = {}
    unique_flat: set = set()
    unique_ik14: set = set()
    unique_mr: set = set()
    for tag, cdir in M3D22_SUPERSEDED_DIRS:
        t = targets_by_tag[tag]
        splits_out = dict(t["pair_splits"])
        splits_out["A_anchor"] = _reconstruct_anchor_split(
            t["target_A_sigs"], found_A_by_sig, t["A_lbl"], "E", "Z", "M3D-22/A/ancE_ord", "M3D-22/A/ancZ_ord"
        )
        splits_out["C_anchor"] = _reconstruct_anchor_split(
            t["target_C_sigs"], found_C_by_sig, t["C_lbl"], "R", "S", "M3D-22/C/ancR_ord", "M3D-22/C/ancS_ord"
        )
        _verify_all_21_m3d22_seals(splits_out, t["lock"])
        total_n = sum(len(v) for v in splits_out.values())
        require(total_n == 4700, f"Expected 4700 molecules in {tag}, got {total_n}")
        for recs in splits_out.values():
            for r in recs:
                unique_flat.add(r["flat_smi"])
                if r["ik14"]:
                    unique_ik14.add(r["ik14"])
                if r["std_ik14"]:
                    unique_ik14.add(r["std_ik14"])
                if r["mr"]:
                    unique_mr.add(r["mr"])
        cohorts_out[tag] = {
            "lock_sha256": t["lock_sha256"],
            "bundle_sha256": t["bundle_sha256"],
            "n_total": total_n,
            "verified_seals": 21,
            "splits": splits_out,
        }
        print(f"  [m3d22-sup] Verified 21/21 SHA-256 seals for {tag} ({total_n} molecules)!", flush=True)

    payload = {
        "study": "M3D-26",
        "purpose": "M3D-22 superseded R1-R3 complete anchor + pair recovery (63/63 SHA-256 split seals verified)",
        "total_verified_seals": 63,
        "n_unique_flat_smi": len(unique_flat),
        "n_unique_ik14": len(unique_ik14),
        "n_unique_mr": len(unique_mr),
        "unique_flat_smis": sorted(unique_flat),
        "unique_ik14s": sorted(unique_ik14),
        "unique_mrs": sorted(unique_mr),
        "cohorts": cohorts_out,
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_bytes(gzip.compress(json.dumps(payload, sort_keys=True).encode("utf-8"), mtime=0))
    print(
        f"[m3d22-sup] Archived {len(unique_flat)} unique flat SMILES ({len(unique_ik14)} ik14, {len(unique_mr)} mr) "
        f"-> {out_path.name} sha256={digest(out_path)}",
        flush=True,
    )
    return payload


def build_m2d_l20_exclusion_archive(
    l20_raw_path: Optional[Path] = None,
    out_path: Path = M2D_L20_ARCHIVE,
    force_rebuild: bool = False,
) -> Dict[str, object]:
    """Verify & archive all 1,200 M2D-L20 molecules into a compact self-contained repo archive."""
    if out_path.exists() and not force_rebuild:
        cached = json.loads(gzip.decompress(out_path.read_bytes()).decode("utf-8"))
        require(cached["l20_cohort_sha256"] == M2D_L20_EXPECTED_SHA256, "M2D-L20 archive SHA pin mismatch")
        require(cached["n_total_records"] == 1200, "M2D-L20 record count mismatch")
        if l20_raw_path is not None:
            require(digest(l20_raw_path) == M2D_L20_EXPECTED_SHA256, "Raw M2D-L20 SHA mismatch")
        return cached

    require(l20_raw_path is not None and l20_raw_path.exists(), f"M2D-L20 raw cohort path required to build archive: {l20_raw_path}")
    act_sha = digest(l20_raw_path)
    require(act_sha == M2D_L20_EXPECTED_SHA256, f"M2D-L20 SHA mismatch: {act_sha} != {M2D_L20_EXPECTED_SHA256}")
    doc = json.loads(l20_raw_path.read_text(encoding="utf-8"))

    flat_set: set = set()
    ik14_set: set = set()
    mr_set: set = set()
    n_records = 0
    for split_k in ("cal_pairs", "test_pairs"):
        for pair in doc[split_k]:
            keys = pair.get("key", [])
            smis = pair.get("smiles", [])
            require(len(smis) == 2, f"Expected 2 SMILES per L20 pair in {split_k}")
            for k in keys:
                if k:
                    ik14_set.add(str(k)[:14])
            for smi in smis:
                n_records += 1
                m = Chem.MolFromSmiles(smi)
                require(m is not None, f"Invalid L20 SMILES: {smi}")
                mf = _strip_stereo(m)
                fs = Chem.MolToSmiles(mf, isomericSmiles=False, canonical=True)
                flat_set.add(fs)
                ik = Chem.MolToInchiKey(mf)[:14]
                if ik:
                    ik14_set.add(ik)
                std = _standardize_parent_ik14(mf)
                if std:
                    ik14_set.add(std)
                mr = _multiring_murcko(mf)
                if mr:
                    mr_set.add(mr)

    require(n_records == 1200, f"Expected 1,200 M2D-L20 records, got {n_records}")
    payload = {
        "study": "M2D-L20",
        "l20_cohort_sha256": act_sha,
        "n_total_records": n_records,
        "n_unique_flat_smi": len(flat_set),
        "n_unique_ik14": len(ik14_set),
        "n_unique_mr": len(mr_set),
        "flat_smis": sorted(flat_set),
        "ik14s": sorted(ik14_set),
        "multirings": sorted(mr_set),
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_bytes(gzip.compress(json.dumps(payload, sort_keys=True).encode("utf-8"), mtime=0))
    print(
        f"[m2d-l20] Archived {n_records} records ({len(flat_set)} unique flat SMILES, {len(ik14_set)} ik14, {len(mr_set)} mr) "
        f"-> {out_path.name} sha256={digest(out_path)}",
        flush=True,
    )
    return payload


def build_tare3d_exclusion_universe(
    workers: int = 8,
    l20_raw_path: Optional[Path] = None,
) -> Dict[str, object]:
    """Assemble the complete M3D-26 exclusion universe with separate identity vs fingerprint coverage reporting."""
    _, amend = verify_speak3d_sources()
    base = build_speak3d_exclusion_universe(amend, workers=workers)

    excl_ik14 = set(base["excl_ik14"])
    excl_flat = set(base["excl_flat"])
    excl_mr = set(base["excl_mr"])
    prior_flat_list = sorted(excl_flat)
    prior_flat_set = set(prior_flat_list)
    n_base_flat = len(prior_flat_list)

    def _add_flat_smiles(smis: Sequence[str], extra_ik14: Sequence[str] = (), extra_mr: Sequence[str] = ()) -> int:
        added = 0
        for fs in smis:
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
                added += 1
        for k in extra_ik14:
            if k:
                excl_ik14.add(k)
        for mr in extra_mr:
            if mr:
                excl_mr.add(mr)
        return added

    # 1. M3D-25 final retained cohort (+540)
    m25_lock = json.loads(M3D25_FINAL_LOCK.read_text(encoding="utf-8"))
    m25_smis = [fs for sp in m25_lock["splits"].values() for fs in sp["flat_smis"]]
    m25_iks = [ik for sp in m25_lock["splits"].values() for ik in sp["ik14s"]]
    n_m25_final_added = _add_flat_smiles(m25_smis, extra_ik14=m25_iks)

    # 2. M3D-25 rejected R1 cohort (+31 beyond final/history)
    m25_r1_lock = json.loads(M3D25_R1_LOCK.read_text(encoding="utf-8"))
    m25_r1_smis = [fs for sp in m25_r1_lock["splits"].values() for fs in sp["flat_smis"]]
    m25_r1_iks = [ik for sp in m25_r1_lock["splits"].values() for ik in sp["ik14s"]]
    n_m25_r1_added = _add_flat_smiles(m25_r1_smis, extra_ik14=m25_r1_iks)

    # 3. M2D-L20 archive (+1,200)
    l20_arc = build_m2d_l20_exclusion_archive(l20_raw_path=l20_raw_path)
    n_l20_added = _add_flat_smiles(l20_arc["flat_smis"], extra_ik14=l20_arc["ik14s"], extra_mr=l20_arc["multirings"])

    # 4. M3D-22 superseded R1-R3 complete recovery (ALL 63/63 seals verified!)
    m22_sup = recover_and_verify_m3d22_superseded_r1_r3(workers=workers)
    n_m22_sup_added = _add_flat_smiles(
        m22_sup["unique_flat_smis"], extra_ik14=m22_sup["unique_ik14s"], extra_mr=m22_sup["unique_mrs"]
    )

    print(
        f"[excl-m3d26] Compiling stereo-blind ECFP4 reference over {len(prior_flat_list)} unique flat SMILES "
        f"(base={n_base_flat}, +M3D25_final={n_m25_final_added}, +M3D25_R1={n_m25_r1_added}, "
        f"+M2D_L20={n_l20_added}, +M3D22_sup_R1_R3={n_m22_sup_added}; "
        f"identity coverage: {len(excl_ik14)} ik14, {len(excl_mr)} multiring)...",
        flush=True,
    )
    ecfp4_fps, ecfp4_gen = compile_ecfp4_fps(prior_flat_list)
    return {
        "excl_ik14": excl_ik14,
        "excl_flat": excl_flat,
        "excl_mr": excl_mr,
        "ecfp4_fps": ecfp4_fps,
        "ecfp4_gen": ecfp4_gen,
        "coverage_breakdown": {
            "n_base_m3d25_flat": n_base_flat,
            "n_m3d25_final_added": n_m25_final_added,
            "n_m3d25_r1_added": n_m25_r1_added,
            "n_m2d_l20_added": n_l20_added,
            "n_m3d22_superseded_r1_r3_added": n_m22_sup_added,
            "n_total_fingerprint_ref_flat": len(prior_flat_list),
            "n_total_identity_ik14": len(excl_ik14),
            "n_total_identity_multiring": len(excl_mr),
            "m3d22_superseded_archive_sha256": digest(M3D22_SUP_ARCHIVE),
            "m2d_l20_archive_sha256": digest(M2D_L20_ARCHIVE),
            "identity_vs_fingerprint_disclosure": (
                "Identity/scaffold exclusions cover all historical M2D-L1..L20 keys (including legacy M2D-L1..L9 "
                "keys without stored SMILES) plus all 4,000,000 rows of dev shards 001..003 & 043 (ik14 + multiring). "
                "Stereo-blind ECFP4 < 0.40 fingerprint separation is enforced against the complete union of all "
                f"{len(prior_flat_list)} recovered prior/superseded/retained structures with canonical flat SMILES."
            ),
        },
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="Build & verify M3D-26 historical exclusion archives (M3D-22 R1-R3 + M2D-L20).")
    ap.add_argument("--workers", type=int, default=min(8, os.cpu_count() or 4))
    ap.add_argument("--l20-cohort", type=Path, default=None)
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()

    recover_and_verify_m3d22_superseded_r1_r3(workers=args.workers, force_rebuild=args.force)
    build_m2d_l20_exclusion_archive(l20_raw_path=args.l20_cohort, force_rebuild=args.force)
    u = build_tare3d_exclusion_universe(workers=args.workers, l20_raw_path=args.l20_cohort)
    print(json.dumps(u["coverage_breakdown"], indent=2), flush=True)


if __name__ == "__main__":
    main()
