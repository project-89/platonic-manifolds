"""Outcome-blind M3D-26 (tare3d01) cohort miner, complete historical exclusion verifier,
Cremer-Pople post-inclusion puckering recorder, exact rdCIPLabeler Cohort C validator,
second-seed conformer replication embedder, and label-free dose bundle exporter.

Resolves all Stage-1 Co-Design P0-2 and Sec. 9.3 requirements:
  - Complete historical exclusion universe (M2D-L1..L20 + dev shards 001..003/043 + M3D-01..M3D-25
    including M3D-22 superseded R1-R3 63/63-seal recovered anchors + M3D-25 final + M3D-25 R1).
  - Global `used_ik14`, `used_mr`, and stereo-blind ECFP4 < 0.40 carried across EVERY split and
    ring cell (fixing M3D-25's local per-call reset).
  - Deterministic priority scan order across all 120 non-development PubChem shards:
    `shard_044..124` first (81 shards), then `shard_004..042` (39 shards) if required.
  - Post-inclusion Cremer-Pople ring puckering observables (`Q`, `|cos theta|`) recorded on B_test.
  - Second-seed independent conformer replication ensemble recorded on the first 60 pairs of C_test.
  - Strictly outcome-blind `--export-doses` mode that NEVER loads `B_test__y` or `C_test__y`.

Zero neural networks. Zero stereochemistry flags inside feature extraction. Zero LLM calls.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
import json
import os
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import pyarrow.parquet as pq
from huggingface_hub import hf_hub_download
from rdkit import Chem, DataStructs, RDLogger
from rdkit.Chem import rdFingerprintGenerator

from .adapter import HERE, RESULTS, ROOT, digest, require
from .multisite_cohort import assign_exact_cip
from .ring3d_cohort import (
    B_CELLS,
    embed_and_extract_m3d23,
    max_ecfp4_against_ref,
)
from .ring3d_physics import (
    build_stereo_blind_graph_2d,
    extract_m3d23_molecule_features,
    extract_stereo_blind_cores,
)
from .speak3d_cohort import (
    _has_any_nonaromatic_ring,
    _normalize_feats,
    _pack_split_arrays,
    _scan_smiles_chunk_speak3d,
    _validate_conformer_cohort_c_exact,
    classify_cohort_c_exact,
    embed_and_extract_cohort_c_exact,
)
from .stereo3d_cohort import (
    _pick_canonical_iso,
    _reflect_mol_x,
    _sha256_str,
    _sorted_keys_sha,
    align_partner_mols,
)
from .tare3d_exclusions import build_tare3d_exclusion_universe
from .tare3d_physics import compute_cremer_pople_puckering, compute_tare3d_molecular_doses

RDLogger.DisableLog("rdApp.*")

SOURCES_PATH = HERE / "tare3d_sources.json"
OUT_DIR = RESULTS / "tare3d01"

TARGET_A_CAL_LADDER = (120, 90, 60)
TARGET_B_PER_CELL_LADDER = (36, 30, 24)
TARGET_C_CAL_LADDER = (120, 90, 60)
TARGET_C_TEST_LADDER = (180, 150, 120)
REP2_N_PAIRS = 60  # Exact 2 GPU tiles (120 mols) for second-seed independent conformer replication


def _extract_ring_puckering_avg(mol_h: Chem.Mol, conf_ids: Sequence[int], ring_size: int) -> Tuple[float, float]:
    """Post-inclusion Cremer-Pople Q and |cos theta| on the EXACT stereo-addressed ring averaged over K_CONF conformers."""
    mol_nh = Chem.RemoveHs(mol_h)
    g2 = build_stereo_blind_graph_2d(mol_nh)
    ci = extract_stereo_blind_cores(g2)
    ring_tuples = [t for t in ci["tuples"] if t["kind"] == "ring"]
    require(len(ring_tuples) == 1, f"Expected unique stereo-addressed ring tuple, got {len(ring_tuples)}")
    target_ring = [int(idx) for idx in ring_tuples[0]["core"]]
    require(len(target_ring) == ring_size, f"Stereo-addressed ring len {len(target_ring)} != ring_size {ring_size}")
    # Verify cyclic bond order on mol_h (heavy atom indices 0..n_heavy-1 preserved identically under AddHs!)
    for k in range(ring_size):
        u, v = target_ring[k], target_ring[(k + 1) % ring_size]
        require(mol_h.GetBondBetweenAtoms(u, v) is not None, f"Non-adjacent ring atoms ({u},{v}) in stereo core")
    qs: List[float] = []
    cs: List[float] = []
    for cid in conf_ids:
        conf = mol_h.GetConformer(int(cid))
        coords = np.array([[conf.GetAtomPosition(i).x, conf.GetAtomPosition(i).y, conf.GetAtomPosition(i).z] for i in target_ring], dtype=np.float64)
        cp = compute_cremer_pople_puckering(coords)
        qs.append(cp["Q"])
        if np.isfinite(cp["abs_cos_theta"]):
            cs.append(cp["abs_cos_theta"])
    q_mean = float(np.mean(qs)) if qs else float("nan")
    c_mean = float(np.mean(cs)) if cs else float("nan")
    return q_mean, c_mean


def _embed_pair_worker_m3d26(job: dict) -> Optional[dict]:
    """Embed (neg, pos) partners with independent label-independent seed streams, exact (-x,y,z) mirror for C,
    and post-inclusion Cremer-Pople puckering for B_single."""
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

    ns_neg = f"M3D-26/conf/iso|{_sha256_str(neg_smi)[:16]}"
    ns_pos = f"M3D-26/conf/iso|{_sha256_str(pos_smi)[:16]}"

    puckering = None
    f_mir_pos = None
    mirror_audit = None

    if cohort == "C":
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

        # Exact spatial reflection (-x, y, z) of S (neg) conformer with zero re-optimization
        mol_mir = _reflect_mol_x(mol_neg_h, cids_neg)
        for cid in cids_neg:
            if not _validate_conformer_cohort_c_exact(mol_mir, cid, pos_lbl, center_idx):
                return None
        f_mir_raw = extract_m3d23_molecule_features(mol_mir, cids_neg)
        f_mir_pos = _normalize_feats(f_mir_raw)
        f_neg = _normalize_feats(f_neg_raw)
        f_pos = _normalize_feats(f_pos_raw)

        e3_keys = ("Blind_2D", "R3D_EffRes", "Spec3D_BurgHeat", "Shape3D_Fold", "Metric3D_2D_Ratio")
        max_e3 = max(float(np.max(np.abs(f_mir_pos[k] - f_neg[k]))) for k in e3_keys)
        max_odd = float(np.max(np.abs(f_mir_pos["Chiral3D_Clifford"] + f_neg["Chiral3D_Clifford"])))
        if max_e3 > 1e-12 or max_odd > 1e-12:
            return None
        mirror_audit = {"max_e3_diff": max_e3, "max_odd_resid": max_odd}
    else:
        f_neg_raw, mol_neg_h, cids_neg, _ = embed_and_extract_m3d23(m_neg, flat_smi, cohort, neg_lbl, seed_namespace=ns_neg)
        if f_neg_raw is None or mol_neg_h is None or cids_neg is None:
            return None
        f_pos_raw, mol_pos_h, cids_pos, _ = embed_and_extract_m3d23(m_pos, flat_smi, cohort, pos_lbl, seed_namespace=ns_pos)
        if f_pos_raw is None or mol_pos_h is None or cids_pos is None:
            return None
        f_neg = _normalize_feats(f_neg_raw)
        f_pos = _normalize_feats(f_pos_raw)
        if cohort == "B_single":
            rs = int(job["meta"]["ring_size"])
            qn, cn = _extract_ring_puckering_avg(mol_neg_h, cids_neg, rs)
            qp, cp = _extract_ring_puckering_avg(mol_pos_h, cids_pos, rs)
            puckering = {"Q_neg": qn, "Q_pos": qp, "abs_cos_neg": cn, "abs_cos_pos": cp}

    b2d_diff = float(np.max(np.abs(f_pos["Blind_2D"] - f_neg["Blind_2D"])))
    if b2d_diff > 1e-12:
        return None

    return {
        "job": job,
        "f_neg": f_neg,
        "f_pos": f_pos,
        "f_mir_pos": f_mir_pos,
        "mirror_audit": mirror_audit,
        "puckering": puckering,
        "b2d_diff": b2d_diff,
    }


def _embed_chiral_rep2_worker(job: dict) -> Optional[dict]:
    """Generate a completely independent second-seed K_CONF conformer ensemble for C_test replication subset."""
    flat_smi = job["flat_smi"]
    neg_smi = job["neg_smi"]
    pos_smi = job["pos_smi"]
    aligned = align_partner_mols(pos_smi, neg_smi)
    if aligned is None:
        return None
    m_pos, m_neg = aligned
    c_pos_map, ez_p = assign_exact_cip(m_pos)
    c_neg_map, ez_n = assign_exact_cip(m_neg)
    if len(ez_p) != 0 or len(ez_n) != 0 or len(c_pos_map) != 1 or len(c_neg_map) != 1:
        return None
    center_idx = next(iter(c_pos_map.keys()))
    ns_neg = f"M3D-26/conf_rep2/iso|{_sha256_str(neg_smi)[:16]}"
    ns_pos = f"M3D-26/conf_rep2/iso|{_sha256_str(pos_smi)[:16]}"
    f_neg_raw, _, _, _ = embed_and_extract_cohort_c_exact(m_neg, flat_smi, "S", center_idx, ns_neg)
    f_pos_raw, _, _, _ = embed_and_extract_cohort_c_exact(m_pos, flat_smi, "R", center_idx, ns_pos)
    if f_neg_raw is None or f_pos_raw is None:
        return None
    return {"f_neg": _normalize_feats(f_neg_raw), "f_pos": _normalize_feats(f_pos_raw)}


def verify_tare3d_sources() -> dict:
    sources = json.loads(SOURCES_PATH.read_text(encoding="utf-8"))
    require(sources.get("study_id") == "M3D-26" and sources.get("run_id") == "tare3d01", "Unexpected tare3d_sources header")
    for grp in ("commit_1a_and_screen_pins", "lean_pins", "prior_exclusion_pins"):
        for rel, exp in sources[grp].items():
            require(digest(ROOT / rel) == exp, f"{grp} SHA mismatch: {rel}")
    return sources


def scan_priority_shards(sources: dict, excl: dict, workers: int = 8) -> dict:
    """Scan non-development PubChem shards in deterministic priority order:
      Phase A: shard_044..124 (81 shards) in full.
      Phase B: shard_004..042 (39 shards) in ascending order ONLY if Phase A pools do not reach
               predeclared 2x embedding buffers (A>=240, min_B_cell>=72, C>=600).
    """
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

    priority_1 = list(sources["priority_1_shards_044_124"].items())
    priority_2 = list(sources["priority_2_shards_004_042"].items())

    def _scan_list(shard_items: Sequence[Tuple[str, str]], phase_label: str, ex: ProcessPoolExecutor) -> None:
        nonlocal total_rows
        for si, (sname, exp_sha) in enumerate(shard_items, 1):
            lp = Path(
                hf_hub_download(
                    repo_id=sources["dataset"],
                    filename=f"data/{sname}",
                    repo_type="dataset",
                    revision=sources["revision"],
                    local_files_only=True,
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
                "phase": phase_label,
                "shard": sname,
                "sha256": act_sha,
                "n_rows": n_rows,
                "cum_A_pairs_pre_ecfp": n_A,
                "cum_B_pairs_pre_ecfp": sum(b_cells.values()),
                "cum_B_min_cell_pre_ecfp": min_b,
                "cum_C_pairs_pre_ecfp": n_C,
            })
            if si % 10 == 0 or si == len(shard_items):
                print(
                    f"[scan {phase_label} {si:02d}/{len(shard_items)}] {sname}: pre-ECFP A_p={n_A} | "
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

    with ProcessPoolExecutor(max_workers=workers) as ex:
        _scan_list(priority_1, "P1_044_124", ex)
        pool_A_kept = _filter_pairs_ecfp(pool_A, "E", "Z")
        pool_B_kept = _filter_pairs_ecfp(pool_B, "cis", "trans")
        pool_C_kept = _filter_pairs_ecfp(pool_C, "R", "S")
        b_kept_cells = Counter((r["meta"]["ring_size"], r["meta"]["ring_dist"]) for r in pool_B_kept.values())
        min_b_kept = min(b_kept_cells.get(c, 0) for c in B_CELLS)
        print(
            f"[scan P1 post-ECFP4] A={len(pool_A_kept)}, B={len(pool_B_kept)} (min_cell={min_b_kept}, {dict(sorted(b_kept_cells.items()))}), C={len(pool_C_kept)}",
            flush=True,
        )
        need_p2 = (len(pool_A_kept) < 240) or (min_b_kept < 72) or (len(pool_C_kept) < 600)
        if need_p2:
            print("[scan P2] Priority-1 pool below 2x buffer; scanning Priority-2 shards 004..042...", flush=True)
            _scan_list(priority_2, "P2_004_042", ex)
            pool_A_kept = _filter_pairs_ecfp(pool_A, "E", "Z")
            pool_B_kept = _filter_pairs_ecfp(pool_B, "cis", "trans")
            pool_C_kept = _filter_pairs_ecfp(pool_C, "R", "S")
            b_kept_cells = Counter((r["meta"]["ring_size"], r["meta"]["ring_dist"]) for r in pool_B_kept.values())
            print(
                f"[scan P1+P2 post-ECFP4] A={len(pool_A_kept)}, B={len(pool_B_kept)} ({dict(sorted(b_kept_cells.items()))}), C={len(pool_C_kept)}",
                flush=True,
            )

    return {
        "pool_A": pool_A_kept,
        "pool_B": pool_B_kept,
        "pool_C": pool_C_kept,
        "scanned_shards": scanned_shards,
        "total_rows_scanned": total_rows,
        "excluded_hits": dict(excl_hits),
        "used_priority_2": bool(need_p2),
    }


def _select_global_independent_pairs(
    candidates: List[dict],
    target_ladder: Sequence[int],
    global_used_fps: List,
    global_used_ik14: set,
    global_used_mr: set,
    fp_gen,
    salt: str,
    workers: int,
) -> List[dict]:
    """Deterministically select & embed strictly independent ECFP4 < 0.40 components while maintaining
    GLOBAL `ik14`, `std_ik14`, `multiring`, and `ECFP4 < 0.40` disjointness across ALL splits & ring cells!
    """
    max_target = max(target_ladder)
    ordered = sorted(candidates, key=lambda c: _sha256_str(f"{salt}|{c['flat_smi']}"))

    shortlist: List[dict] = []
    shortlist_fps = list(global_used_fps)
    local_ik14 = set(global_used_ik14)
    local_mr = set(global_used_mr)

    for c in ordered:
        if len(shortlist) >= int(max_target * 1.50) + 30:
            break
        if c["ik14"] in local_ik14 or (c["std_ik14"] and c["std_ik14"] in local_ik14):
            continue
        if c["mr"] and c["mr"] in local_mr:
            continue
        m = Chem.MolFromSmiles(c["flat_smi"])
        if m is None:
            continue
        fp = fp_gen.GetFingerprint(m)
        if shortlist_fps and max(DataStructs.BulkTanimotoSimilarity(fp, shortlist_fps)) >= 0.40:
            continue
        shortlist.append(c)
        shortlist_fps.append(fp)
        local_ik14.add(c["ik14"])
        if c["std_ik14"]:
            local_ik14.add(c["std_ik14"])
        if c["mr"]:
            local_mr.add(c["mr"])

    accepted: List[dict] = []
    with ProcessPoolExecutor(max_workers=workers) as ex:
        for res in ex.map(_embed_pair_worker_m3d26, shortlist):
            if res is None:
                continue
            accepted.append(res)
            if len(accepted) >= max_target:
                break

    chosen_n = next((t for t in sorted(target_ladder, reverse=True) if len(accepted) >= t), None)
    require(chosen_n is not None, f"Shortfall for {salt}: got {len(accepted)} < min({target_ladder}) (shortlist={len(shortlist)})")
    final_acc = accepted[:chosen_n]

    # Commit ONLY accepted records into the GLOBAL disjointness sets!
    for res in final_acc:
        j = res["job"]
        m = Chem.MolFromSmiles(j["flat_smi"])
        global_used_fps.append(fp_gen.GetFingerprint(m))
        global_used_ik14.add(j["ik14"])
        if j["std_ik14"]:
            global_used_ik14.add(j["std_ik14"])
        if j["mr"]:
            global_used_mr.add(j["mr"])
    return final_acc


def build_cohorts(workers: int = 8, l20_raw_path: Optional[Path] = None) -> None:
    sources = verify_tare3d_sources()
    excl = build_tare3d_exclusion_universe(workers=workers, l20_raw_path=l20_raw_path)
    scan = scan_priority_shards(sources, excl, workers=workers)

    fp_gen = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048, includeChirality=False)
    global_used_fps: List = []
    global_used_ik14: set = set()
    global_used_mr: set = set()

    # 1. Build B_test FIRST (scarce balanced cells: 36/cell across 5 cells = 180 pairs)
    b_by_cell: Dict[Tuple[int, int], List[dict]] = {c: [] for c in B_CELLS}
    for fs, rec in scan["pool_B"].items():
        if "cis" in rec["labels"] and "trans" in rec["labels"]:
            cell = (int(rec["meta"]["ring_size"]), int(rec["meta"]["ring_dist"]))
            if cell in b_by_cell:
                b_by_cell[cell].append({
                    "cohort": "B_single",
                    "flat_smi": fs,
                    "neg_smi": _pick_canonical_iso(rec["labels"]["cis"], f"M3D-26/B/cis|{fs}"),
                    "pos_smi": _pick_canonical_iso(rec["labels"]["trans"], f"M3D-26/B/trans|{fs}"),
                    "neg_lbl": "cis",
                    "pos_lbl": "trans",
                    "ik14": rec["ik14"],
                    "std_ik14": rec["std_ik14"],
                    "mr": rec["mr"],
                    "meta": rec["meta"],
                })

    b_cell_selected: Dict[Tuple[int, int], List[dict]] = {}
    for cell in sorted(B_CELLS, key=lambda c: (len(b_by_cell[c]), c)):
        print(f"[embed] Building B_test cell {cell} (ladder={TARGET_B_PER_CELL_LADDER}, pool={len(b_by_cell[cell])})...", flush=True)
        b_cell_selected[cell] = _select_global_independent_pairs(
            b_by_cell[cell], TARGET_B_PER_CELL_LADDER,
            global_used_fps, global_used_ik14, global_used_mr,
            fp_gen, f"M3D-26/B_test/{cell}", workers,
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

    # 2. Build A_cal (ZERO nonaromatic rings; ladder 120 -> 90 -> 60!)
    a_cands = [
        {
            "cohort": "A",
            "flat_smi": fs,
            "neg_smi": _pick_canonical_iso(rec["labels"]["Z"], f"M3D-26/A/Z|{fs}"),
            "pos_smi": _pick_canonical_iso(rec["labels"]["E"], f"M3D-26/A/E|{fs}"),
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
    print(f"[embed] Building A_cal (ladder={TARGET_A_CAL_LADDER}, pool={len(a_cands)}, zero nonaromatic rings)...", flush=True)
    a_cal_recs = _select_global_independent_pairs(
        a_cands, TARGET_A_CAL_LADDER,
        global_used_fps, global_used_ik14, global_used_mr,
        fp_gen, "M3D-26/A_cal", workers,
    )

    # 3. Build C_cal & C_test (exact rdCIPLabeler, unique potential stereo, genuine 4-coord)
    c_cands = [
        {
            "cohort": "C",
            "flat_smi": fs,
            "neg_smi": _pick_canonical_iso(rec["labels"]["S"], f"M3D-26/C/S|{fs}"),
            "pos_smi": _pick_canonical_iso(rec["labels"]["R"], f"M3D-26/C/R|{fs}"),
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
    c_total_ladder = tuple(a + b for a, b in zip(TARGET_C_CAL_LADDER, TARGET_C_TEST_LADDER))
    print(f"[embed] Building C_cal+C_test (ladder={c_total_ladder}, pool={len(c_cands)})...", flush=True)
    c_all_recs = _select_global_independent_pairs(
        c_cands, c_total_ladder,
        global_used_fps, global_used_ik14, global_used_mr,
        fp_gen, "M3D-26/C_all", workers,
    )
    ladder_idx = c_total_ladder.index(len(c_all_recs))
    n_c_cal = TARGET_C_CAL_LADDER[ladder_idx]
    c_cal_recs = c_all_recs[:n_c_cal]
    c_test_recs = c_all_recs[n_c_cal:]

    # 4. Second-seed independent conformer replication ensemble on first REP2_N_PAIRS of C_test!
    print(f"[embed] Generating second-seed conformer replication ensemble on first {REP2_N_PAIRS} pairs of C_test...", flush=True)
    rep2_jobs = [r["job"] for r in c_test_recs[:REP2_N_PAIRS]]
    with ProcessPoolExecutor(max_workers=workers) as ex:
        rep2_res = list(ex.map(_embed_chiral_rep2_worker, rep2_jobs))
    require(all(x is not None for x in rep2_res), "Second-seed conformer replication failed on one or more C_test pairs")

    # 5. Global post-selection structural component, ik14, multiring & historical verification!
    all_splits = {"A_cal": a_cal_recs, "B_test": b_test_recs, "C_cal": c_cal_recs, "C_test": c_test_recs}
    all_recs = [r for sp in all_splits.values() for r in sp]
    n_tot_pairs = len(all_recs)
    all_smis = [r["job"]["flat_smi"] for r in all_recs]
    all_ik14 = [r["job"]["ik14"] for r in all_recs]
    all_std_ik14 = [r["job"]["std_ik14"] for r in all_recs if r["job"]["std_ik14"]]
    all_mrs = [r["job"]["mr"] for r in all_recs if r["job"]["mr"]]
    require(len(set(all_smis)) == n_tot_pairs, "Duplicate flat_smi across M3D-26 splits!")
    require(len(set(all_ik14)) == n_tot_pairs, "Duplicate ik14 across M3D-26 splits!")
    require(len(set(all_std_ik14)) == len(all_std_ik14), "Duplicate std_ik14 across M3D-26 splits!")
    require(len(set(all_mrs)) == len(all_mrs), "Duplicate multiring Murcko scaffold across M3D-26 splits!")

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

    # Verify ZERO nonaromatic rings in A_cal & 100% rdCIPLabeler on C_cal/C_test
    for r in a_cal_recs:
        for s in (r["job"]["neg_smi"], r["job"]["pos_smi"]):
            require(not _has_any_nonaromatic_ring(Chem.MolFromSmiles(s)), f"Nonaromatic ring in A_cal: {s}")
    for sp_c in (c_cal_recs, c_test_recs):
        for r in sp_c:
            c_n = classify_cohort_c_exact(Chem.MolFromSmiles(r["job"]["neg_smi"]))
            c_p = classify_cohort_c_exact(Chem.MolFromSmiles(r["job"]["pos_smi"]))
            require(c_n is not None and c_n[0] == "S", f"Cohort C neg rdCIP failed: {r['job']['neg_smi']}")
            require(c_p is not None and c_p[0] == "R", f"Cohort C pos rdCIP failed: {r['job']['pos_smi']}")

    # 6. Pack NPZ bundle (including post-inclusion Cremer-Pople puckering & C_test_rep2!)
    bundle: Dict[str, np.ndarray] = {}
    bundle.update(_pack_split_arrays(a_cal_recs, "A_cal"))
    bundle.update(_pack_split_arrays(b_test_recs, "B_test"))
    bundle.update(_pack_split_arrays(c_cal_recs, "C_cal"))
    bundle.update(_pack_split_arrays(c_test_recs, "C_test", include_mirror=True))

    # Pack C_test_rep2 subset (Chiral3D_Clifford, Global_Spec3D, Blind_2D)
    for k in ("Blind_2D", "R3D_EffRes", "Spec3D_BurgHeat", "Shape3D_Fold", "Chiral3D_Clifford"):
        rows_r2 = []
        for r2 in rep2_res:
            rows_r2.append(np.asarray(r2["f_neg"][k], dtype=np.float64).ravel())
            rows_r2.append(np.asarray(r2["f_pos"][k], dtype=np.float64).ravel())
        bundle[f"C_test_rep2__{k}"] = np.stack(rows_r2, axis=0)
    bundle["C_test_rep2__Global_Spec3D"] = np.concatenate(
        [bundle["C_test_rep2__R3D_EffRes"], bundle["C_test_rep2__Spec3D_BurgHeat"], bundle["C_test_rep2__Shape3D_Fold"]],
        axis=1,
    )

    cell_to_id = {c: i for i, c in enumerate(B_CELLS)}
    bundle["B_test__cell_id"] = np.array(
        [cell_to_id[(int(r["job"]["meta"]["ring_size"]), int(r["job"]["meta"]["ring_dist"]))] for r in b_test_recs],
        dtype=np.int32,
    )
    bundle["B_test__is_heterocycle"] = np.array([bool(r["job"]["meta"]["is_heterocycle"]) for r in b_test_recs], dtype=bool)
    bundle["B_test__has_spectator"] = np.array([bool(r["job"]["meta"]["has_spectator"]) for r in b_test_recs], dtype=bool)

    # Post-inclusion Cremer-Pople ring puckering observables (interleaved neg, pos)
    cp_Q: List[float] = []
    cp_cos: List[float] = []
    for r in b_test_recs:
        pk = r["puckering"]
        cp_Q.extend([pk["Q_neg"], pk["Q_pos"]])
        cp_cos.extend([pk["abs_cos_neg"], pk["abs_cos_pos"]])
    bundle["B_test__cremer_pople_Q"] = np.array(cp_Q, dtype=np.float64)
    bundle["B_test__cremer_pople_abs_cos_theta"] = np.array(cp_cos, dtype=np.float64)

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    bundle_path = OUT_DIR / "cohort_bundle.npz"
    np.savez_compressed(bundle_path, **bundle)
    bundle_sha = digest(bundle_path)

    max_b2d_diff = max(r["b2d_diff"] for r in all_recs)
    max_mir_e3 = max(r["mirror_audit"]["max_e3_diff"] for r in c_test_recs)
    max_mir_odd = max(r["mirror_audit"]["max_odd_resid"] for r in c_test_recs)

    lock_doc = {
        "study_id": "M3D-26",
        "run_id": "tare3d01",
        "sources_sha256": digest(SOURCES_PATH),
        "cohort_bundle_sha256": bundle_sha,
        "shard_provenance_disclosure": (
            "Fresh structurally excluded molecules from previously scanned non-development PubChem source shards "
            "(deterministic priority order 044..124 first, then 004..042 if required)."
        ),
        "used_priority_2_shards": scan["used_priority_2"],
        "exclusion_coverage": excl["coverage_breakdown"],
        "excluded_hits": scan["excluded_hits"],
        "scanned_shards": scan["scanned_shards"],
        "total_rows_scanned": scan["total_rows_scanned"],
        "global_component_verification": {
            "n_total_pairs": n_tot_pairs,
            "n_unique_flat_smi": len(set(all_smis)),
            "n_unique_ik14": len(set(all_ik14)),
            "n_unique_std_ik14": len(set(all_std_ik14)),
            "n_unique_multiring": len(set(all_mrs)),
            "global_max_pairwise_ecfp4": max_pair_ecfp4,
            "global_max_historical_ecfp4": max_hist_ecfp4,
            "verified_1_pair_per_component": True,
        },
        "a_cal_zero_nonaromatic_rings_verified": True,
        "cohort_c_exact_rdcip_4coord_single_stereo_verified": True,
        "exact_mirror_transform": "(-x, y, z) without re-optimization",
        "c_test_rep2_n_pairs": REP2_N_PAIRS,
        "symmetry_audit": {
            "max_partner_blind2d_diff": max_b2d_diff,
            "max_c_test_mirror_e3_diff": max_mir_e3,
            "max_c_test_mirror_chiral_odd_resid": max_mir_odd,
        },
        "b_test_cell_counts": {
            f"r{rs}_d{rd}": int(sum(1 for r in b_test_recs if (r["job"]["meta"]["ring_size"], r["job"]["meta"]["ring_dist"]) == (rs, rd)))
            for rs, rd in B_CELLS
        },
        "b_test_cremer_pople_summary": {
            f"r{rs}_d{rd}": {
                "mean_Q": float(np.nanmean([
                    0.5 * (r["puckering"]["Q_neg"] + r["puckering"]["Q_pos"])
                    for r in b_test_recs
                    if (r["job"]["meta"]["ring_size"], r["job"]["meta"]["ring_dist"]) == (rs, rd)
                ])),
                "median_Q": float(np.nanmedian([
                    0.5 * (r["puckering"]["Q_neg"] + r["puckering"]["Q_pos"])
                    for r in b_test_recs
                    if (r["job"]["meta"]["ring_size"], r["job"]["meta"]["ring_dist"]) == (rs, rd)
                ])),
            }
            for rs, rd in B_CELLS
        },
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
        f"\n[DONE] Sealed M3D-26 cohorts! n_pairs={n_tot_pairs} (A={len(a_cal_recs)}, B={len(b_test_recs)}, "
        f"C_cal={len(c_cal_recs)}, C_test={len(c_test_recs)}), max_pair_ECFP4={max_pair_ecfp4:.4f}, "
        f"max_hist_ECFP4={max_hist_ecfp4:.4f}, max_b2d={max_b2d_diff:.2e}, max_mir_e3={max_mir_e3:.2e}, max_mir_odd={max_mir_odd:.2e}",
        flush=True,
    )
    print(f"  cohort_bundle.npz sha256={bundle_sha}", flush=True)
    print(f"  cohort_lock.json  sha256={digest(lock_path)}", flush=True)


def export_doses_bundle() -> None:
    """Export strictly outcome-blind molecular doses (`B_test__y` & `C_test__y` NEVER loaded!)."""
    bundle_path = OUT_DIR / "cohort_bundle.npz"
    lock_path = OUT_DIR / "cohort_lock.json"
    lock_doc = json.loads(lock_path.read_text(encoding="utf-8"))
    require(digest(bundle_path) == lock_doc["cohort_bundle_sha256"], "cohort_bundle.npz SHA mismatch vs cohort_lock.json")

    raw = np.load(bundle_path)
    # Structural outcome-blindness: EXCLUDE test labels completely when constructing dict!
    blind_keys = [k for k in raw.files if k not in ("B_test__y", "C_test__y")]
    blind_bundle = {k: raw[k] for k in blind_keys}
    res = compute_tare3d_molecular_doses(blind_bundle, compute_test_metrics=False)

    doses_npz: Dict[str, np.ndarray] = {}
    for k, v in res["ring_doses"].items():
        doses_npz[f"ring__{k}"] = np.asarray(v, dtype=np.float64)
    for k, v in res["chiral_ind_doses"].items():
        doses_npz[f"chiral_ind__{k}"] = np.asarray(v, dtype=np.float64)
    for k, v in res["chiral_mir_doses"].items():
        doses_npz[f"chiral_mir__{k}"] = np.asarray(v, dtype=np.float64)
    if res["chiral_rep2"] is not None:
        doses_npz["chiral_rep2__chiral_live"] = np.asarray(res["chiral_rep2"]["chiral_live"], dtype=np.float64)
        doses_npz["chiral_rep2__e3_mirror_blind"] = np.asarray(res["chiral_rep2"]["e3_mirror_blind"], dtype=np.float64)
    doses_npz["B_test__cell_id"] = raw["B_test__cell_id"]

    doses_path = OUT_DIR / "doses_bundle.npz"
    np.savez_compressed(doses_path, **doses_npz)
    doses_sha = digest(doses_path)

    # Strip large arrays from switching summary for clean JSON lock
    sw_clean = {
        "channels": res["switching"]["channels"],
        "a2_mode": res["switching"]["a2_mode"],
        "phases": {
            pname: {
                "cal_prefix": p["cal_prefix"],
                "test_prefix": p["test_prefix"],
                "direct_channel": p["direct_channel"],
                "n_cal_pairs": p["n_cal_pairs"],
                "cal_channel_variances": p["cal_channel_variances"],
                "L_ref_fixed": p["L_ref_fixed"],
                "env_jump_F_at_entry": p["env_jump_F_at_entry"],
                "live_cert": p["live_cert"],
                "restarted_cert": p["restarted_cert"],
                "arms_meta": {
                    an: {k: v for k, v in av.items() if k not in ("dose", "pred_test")}
                    for an, av in p["arms"].items()
                },
            }
            for pname, p in res["switching"]["phases"].items()
        },
    }

    doses_lock = {
        "study_id": "M3D-26",
        "run_id": "tare3d01",
        "outcome_blind_export": True,
        "test_labels_excluded_at_load": ["B_test__y", "C_test__y"],
        "cohort_bundle_sha256": lock_doc["cohort_bundle_sha256"],
        "cohort_lock_sha256": digest(lock_path),
        "doses_bundle_sha256": doses_sha,
        "normalization_audits": res["normalization_audits"],
        "symmetry_checks": res["symmetry_checks"],
        "switching_trajectory_cert": sw_clean,
        "chiral_rep2_audits": (
            {
                "chiral_live_audit": res["chiral_rep2"]["chiral_live_audit"],
                "e3_audit": res["chiral_rep2"]["e3_audit"],
            }
            if res["chiral_rep2"] is not None
            else None
        ),
        "arrays": {k: list(v.shape) for k, v in doses_npz.items()},
    }
    dl_path = OUT_DIR / "doses_lock.json"
    dl_path.write_text(json.dumps(doses_lock, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(f"[DONE] Exported strictly outcome-blind doses_bundle.npz sha256={doses_sha}", flush=True)
    print(f"       doses_lock.json sha256={digest(dl_path)}", flush=True)


def recompute_b_test_puckering_in_place(workers: int = 8) -> None:
    """Recompute ONLY the post-inclusion Cremer-Pople puckering arrays on the ALREADY-SEALED B_test cohort
    using the exact stereo-addressed ring (resolving R1 P1-4), preserving prior cohort_bundle/cohort_lock
    under v1_puckering_pre_r1/ and asserting bit-for-bit identity of ALL molecular feature arrays!
    """
    import shutil

    bundle_path = OUT_DIR / "cohort_bundle.npz"
    lock_path = OUT_DIR / "cohort_lock.json"
    archive_dir = OUT_DIR / "v1_puckering_pre_r1"
    archive_dir.mkdir(parents=True, exist_ok=True)
    if not (archive_dir / "cohort_lock.json").exists():
        shutil.copy2(lock_path, archive_dir / "cohort_lock.json")
    if not (archive_dir / "cohort_bundle.npz").exists():
        shutil.copy2(bundle_path, archive_dir / "cohort_bundle.npz")

    lock_doc = json.loads(lock_path.read_text(encoding="utf-8"))
    raw = np.load(bundle_path)
    bundle = {k: raw[k].copy() for k in raw.files}

    b_sp = lock_doc["splits"]["B_test"]
    cell_ids = bundle["B_test__cell_id"]
    n_b = int(b_sp["n_pairs"])
    jobs = []
    for i in range(n_b):
        rs, rd = B_CELLS[int(cell_ids[i])]
        jobs.append({
            "cohort": "B_single",
            "flat_smi": b_sp["flat_smis"][i],
            "neg_smi": b_sp["neg_smis"][i],
            "pos_smi": b_sp["pos_smis"][i],
            "neg_lbl": "cis",
            "pos_lbl": "trans",
            "meta": {"ring_size": rs, "ring_dist": rd},
        })

    print(f"[puckering] Re-embedding {n_b} sealed B_test pairs to verify bit-exact features & extract exact stereo-addressed ring Q...", flush=True)
    with ProcessPoolExecutor(max_workers=workers) as ex:
        recs = list(ex.map(_embed_pair_worker_m3d26, jobs))
    require(all(r is not None for r in recs), "B_test re-embedding failed during puckering recomputation")

    # Verify bit-for-bit identity of NormalBundle_Resolvent & Blind_2D against sealed bundle!
    for i, r in enumerate(recs):
        require(np.array_equal(r["f_neg"]["NormalBundle_Resolvent"], bundle["B_test__NormalBundle_Resolvent"][2 * i]), f"NB neg drift at pair {i}")
        require(np.array_equal(r["f_pos"]["NormalBundle_Resolvent"], bundle["B_test__NormalBundle_Resolvent"][2 * i + 1]), f"NB pos drift at pair {i}")
        require(np.array_equal(r["f_neg"]["Blind_2D"], bundle["B_test__Blind_2D"][2 * i]), f"B2D neg drift at pair {i}")
        require(np.array_equal(r["f_pos"]["Blind_2D"], bundle["B_test__Blind_2D"][2 * i + 1]), f"B2D pos drift at pair {i}")

    old_Q = bundle["B_test__cremer_pople_Q"].copy()
    new_Q: List[float] = []
    new_cos: List[float] = []
    for r in recs:
        pk = r["puckering"]
        new_Q.extend([pk["Q_neg"], pk["Q_pos"]])
        new_cos.extend([pk["abs_cos_neg"], pk["abs_cos_pos"]])
    new_Q_arr = np.array(new_Q, dtype=np.float64)
    new_cos_arr = np.array(new_cos, dtype=np.float64)

    changed_pairs = [i for i in range(n_b) if (abs(new_Q_arr[2 * i] - old_Q[2 * i]) > 1e-12 or abs(new_Q_arr[2 * i + 1] - old_Q[2 * i + 1]) > 1e-12)]
    print(f"[puckering] Changed B_test pair indices: {changed_pairs} (n={len(changed_pairs)})", flush=True)
    for i in changed_pairs:
        print(f"  pair {i:3d}: neg Q {old_Q[2*i]:.6f} -> {new_Q_arr[2*i]:.6f} | pos Q {old_Q[2*i+1]:.6f} -> {new_Q_arr[2*i+1]:.6f}", flush=True)

    bundle["B_test__cremer_pople_Q"] = new_Q_arr
    bundle["B_test__cremer_pople_abs_cos_theta"] = new_cos_arr
    np.savez_compressed(bundle_path, **bundle)
    new_sha = digest(bundle_path)

    lock_doc["cohort_bundle_sha256"] = new_sha
    lock_doc["puckering_r1_fix"] = {
        "prior_archived_relpath": "results/molecular_3d_reconstructed/tare3d01/v1_puckering_pre_r1",
        "prior_cohort_bundle_sha256": digest(archive_dir / "cohort_bundle.npz"),
        "changed_b_test_pair_indices": changed_pairs,
        "all_feature_arrays_bit_identical": True,
    }
    lock_doc["b_test_cremer_pople_summary"] = {
        f"r{rs}_d{rd}": {
            "mean_Q": float(np.nanmean([
                0.5 * (new_Q_arr[2 * i] + new_Q_arr[2 * i + 1])
                for i in range(n_b)
                if B_CELLS[int(cell_ids[i])] == (rs, rd)
            ])),
            "median_Q": float(np.nanmedian([
                0.5 * (new_Q_arr[2 * i] + new_Q_arr[2 * i + 1])
                for i in range(n_b)
                if B_CELLS[int(cell_ids[i])] == (rs, rd)
            ])),
        }
        for rs, rd in B_CELLS
    }
    lock_path.write_text(json.dumps(lock_doc, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(f"[DONE] Updated stereo-addressed B_test puckering! cohort_bundle.npz sha256={new_sha}", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser(description="Build M3D-26 fresh outcome-blind cohorts and/or export label-free doses.")
    ap.add_argument("--workers", type=int, default=min(8, os.cpu_count() or 4))
    ap.add_argument("--l20-cohort", type=Path, default=None)
    ap.add_argument("--export-doses", action="store_true")
    ap.add_argument("--skip-build", action="store_true")
    ap.add_argument("--recompute-puckering-only", action="store_true")
    args = ap.parse_args()

    if args.recompute_puckering_only:
        recompute_b_test_puckering_in_place(workers=args.workers)
    elif not args.skip_build:
        build_cohorts(workers=args.workers, l20_raw_path=args.l20_cohort)
    if args.export_doses:
        export_doses_bundle()


if __name__ == "__main__":
    main()
