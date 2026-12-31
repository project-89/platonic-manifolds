"""Outcome-blind M3D-27 (joint3d01) cohort miner for BOTH Track A (3D 2x2x2 saturated rings)
and Track B (2D Br/Cl/F halogen-benzene isomer pairs) + label-free dose bundle exporter.

Strictly implements Astra Stage-1 Co-Design Sections 3.1, 4, and 5:
  - Complete historical exclusion universe (`joint3d_exclusions.py`): M2D-L1..L20 + dev shards
    001..003/043 + M3D-01..M3D-26 + M3D-22 superseded R1-R3 + M2D-L16/L19A 900 fresh_pairs.
  - Track A (3D Polarity x Ring-Chem x Cis/Trans):
      * Reference labels:
          P: TPSA <= 40 A^2 (-1) vs TPSA >= 55 A^2 (+1); intermediate (40, 55) excluded; LogP logged separately.
          C: All-carbon addressed ring (-1) vs N/O heteroatom inside addressed ring (+1).
          S: Cis (-1) vs Trans (+1).
      * Nonempty multiring Murcko scaffold required (`mr != ""`) for literal scaffold disjointness.
      * Global `ik14`, `std_ik14`, `mr`, and stereo-blind `ECFP4 < 0.40` across EVERY split/cell & Track B.
      * Calibration: 16 independently scaffolded SINGLETON molecules per P x C x S cell (128 total;
        fallback 12/cell = 96), picking ONE stereoisomer per connectivity (eliminating complete-pair cancellation!).
      * Evaluation: 24 independently scaffolded cis/trans PAIRS per P x C cell (96 pairs = 192 mols;
        fallback 18/cell = 72 pairs = 144 mols), stratified across (ring_size, ring_dist, heavy_band).
      * 4 independently seeded converged ETKDGv3+MMFF94 conformers per molecule (zero outcome-based filtering).
      * Extracts pure-physics `phi_P` (6D graph polarization), `phi_C` (4D ring Laplacian),
        `s_stereo` (4-conformer NormalBundle_Resolvent, zero stereo flags), and transparent `ring_has_NO` ceiling.
  - Track B (2D Halogen-Benzene Isomer Pairs):
      * Fresh Br/Cl/F x {ortho-meta (2-3), ortho-para (2-4), meta-para (3-4)} pairs strictly disjoint
        from all historical exclusions, all 900 L16 pairs, and all Track A molecules.
      * 30 calibration pairs + 20 evaluation pairs per cell = 270 cal pairs + 180 test pairs (900 mols).
      * Extracts pure-physics `extract_ring_spectral_features` (`ap, tt, gl, rs`) and computes both
        exact fourth-root replication doses and single-square-root CPU diagnostic doses.

Zero neural networks. Zero stereochemistry flags inside feature extraction. Zero LLM calls.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from itertools import combinations
import json
import os
from pathlib import Path
import re
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import pyarrow.parquet as pq
from huggingface_hub import hf_hub_download
from rdkit import Chem, DataStructs, RDLogger
from rdkit.Chem import Crippen, Descriptors, rdFingerprintGenerator

from .adapter import HERE, RESULTS, ROOT, digest, require
from .joint3d_exclusions import build_joint3d_exclusion_universe
from .joint3d_physics import (
    build_joint3d_channel_kernels,
    compute_track_b_2d_doses,
    extract_mol_polarity_and_ring_features,
    run_sequential_living_clr_suite,
)
from .ring3d_cohort import (
    _multiring_murcko,
    _standardize_parent_ik14,
    _strip_stereo,
    embed_and_extract_m3d23,
    max_ecfp4_against_ref,
)
from .ring3d_physics import build_stereo_blind_graph_2d, extract_stereo_blind_cores
from .speak3d_cohort import _scan_smiles_chunk_speak3d
from .stereo3d_cohort import _pick_canonical_iso, _sha256_str, align_partner_mols

from experiments.molecular_2d_broader_scaffolds.prepare import extract_ring_spectral_features
from experiments.molecular_2d_compositional_atlas.prepare import canonicalize_smiles_list
from experiments.molecular_2d_positions.panel import ATOM as L2_ATOM, SITE as L2_SITE, match as l2_match, single as l2_single
from experiments.molecular_2d_positions.verify_pairs import verify_pairs as l2_verify_pairs

RDLogger.DisableLog("rdApp.*")

M3D26_SOURCES_PATH = HERE / "tare3d_sources.json"
OUT_DIR = RESULTS / "joint3d01"

# Locked Track A targets & fallbacks (Astra Sec. 3.1)
TPSA_NEG_MAX = 40.0
TPSA_POS_MIN = 55.0
CAL_PER_8CELL_LADDER = (16, 12)     # 128 -> 96 singletons
TEST_PAIRS_PER_4CELL_LADDER = (24, 18)  # 96 -> 72 pairs (192 -> 144 mols)
CELLS_A_8 = tuple((p, c, s) for p in (0, 1) for c in (0, 1) for s in (0, 1))
CELLS_A_4 = tuple((p, c) for p in (0, 1) for c in (0, 1))

# Locked Track B targets (Astra Sec. 4)
B_GROUPS = ("2-3", "2-4", "3-4")
B_GROUP_TO_IDX = {"2-3": 0, "2-4": 1, "3-4": 2}
B_ELEMENTS = ("F", "Cl", "Br")
B_CELLS_9 = tuple((g, el) for g in B_GROUPS for el in B_ELEMENTS)
B_CAL_PER_CELL = 30    # 270 cal pairs
B_TEST_PER_CELL = 20   # 180 test pairs


def _classify_addressed_ring_chem_and_pol(flat_smi: str) -> Optional[Dict[str, object]]:
    """Compute reference labels (P via TPSA, C via addressed saturated ring N/O) and nuisance strata."""
    m = Chem.MolFromSmiles(flat_smi)
    if m is None:
        return None
    tpsa = float(Descriptors.TPSA(m))
    if TPSA_NEG_MAX < tpsa < TPSA_POS_MIN:
        return None  # Exclude intermediate TPSA band strictly!
    pol_bit = 0 if tpsa <= TPSA_NEG_MAX else 1
    logp = float(Crippen.MolLogP(m))

    g2 = build_stereo_blind_graph_2d(m)
    ci = extract_stereo_blind_cores(g2)
    ring_tuples = [t for t in ci["tuples"] if t["kind"] == "ring"]
    if len(ring_tuples) != 1:
        return None
    target_ring = [int(idx) for idx in ring_tuples[0]["core"]]
    ring_z = [m.GetAtomWithIdx(i).GetAtomicNum() for i in target_ring]
    allowed_ring_z = {6, 7, 8}
    if not all(z in allowed_ring_z for z in ring_z):
        return None  # Clean all-carbon vs N/O heterocycle binary contrast (exclude S/P/etc. in addressed ring)
    has_no = any(z in (7, 8) for z in ring_z)
    chem_bit = 1 if has_no else 0
    n_heavy = int(m.GetNumHeavyAtoms())
    heavy_band = 0 if n_heavy <= 18 else (1 if n_heavy <= 24 else 2)
    return {
        "pol_bit": pol_bit,
        "chem_bit": chem_bit,
        "tpsa": tpsa,
        "logp": logp,
        "n_heavy": n_heavy,
        "heavy_band": heavy_band,
        "ring_size": len(target_ring),
        "target_ring": target_ring,
    }


def _extract_single_mol_worker(job: dict) -> Optional[dict]:
    """Embed ONE singleton molecule (4 independent conformers) and extract pure-physics (phi_P, phi_C, s_stereo)."""
    iso_smi = job["iso_smi"]
    flat_smi = job["flat_smi"]
    lbl_s = job["s_lbl"]  # "cis" or "trans"
    mol = Chem.MolFromSmiles(iso_smi)
    if mol is None:
        return None
    ns = f"M3D-27/joint3d01/cal|{_sha256_str(iso_smi)[:16]}"
    f_raw, mol_h, cids, _ = embed_and_extract_m3d23(mol, flat_smi, "B_single", lbl_s, seed_namespace=ns)
    if f_raw is None or mol_h is None or cids is None:
        return None
    mol_nh = _strip_stereo(Chem.RemoveHs(mol_h))
    g2 = build_stereo_blind_graph_2d(mol_nh)
    ci = extract_stereo_blind_cores(g2)
    ring_tuples = [t for t in ci["tuples"] if t["kind"] == "ring"]
    if len(ring_tuples) != 1:
        return None
    target_ring = [int(idx) for idx in ring_tuples[0]["core"]]
    phi_p, phi_c = extract_mol_polarity_and_ring_features(mol_nh, target_ring)
    nb_arr = np.asarray(f_raw["NormalBundle_Resolvent"], dtype=np.float64).reshape(-1)
    s_stereo = float(nb_arr[0])
    if not (np.all(np.isfinite(phi_p)) and np.all(np.isfinite(phi_c)) and np.isfinite(s_stereo)):
        return None
    ring_has_no = int(any(mol_nh.GetAtomWithIdx(i).GetAtomicNum() in (7, 8) for i in target_ring))
    return {
        "job": job,
        "phi_p": phi_p,
        "phi_c": phi_c,
        "s_stereo": s_stereo,
        "ring_has_no": ring_has_no,
        "n_confs": len(cids),
    }


def _extract_pair_mol_worker(job: dict) -> Optional[dict]:
    """Embed ONE cis/trans evaluation pair (4 conformers per partner) and extract pure-physics features."""
    flat_smi = job["flat_smi"]
    cis_smi = job["cis_smi"]
    trans_smi = job["trans_smi"]
    aligned = align_partner_mols(trans_smi, cis_smi)
    if aligned is None:
        return None
    m_trans, m_cis = aligned
    ns_cis = f"M3D-27/joint3d01/tst|{_sha256_str(cis_smi)[:16]}"
    ns_trans = f"M3D-27/joint3d01/tst|{_sha256_str(trans_smi)[:16]}"

    f_cis, mol_cis_h, cids_cis, _ = embed_and_extract_m3d23(m_cis, flat_smi, "B_single", "cis", seed_namespace=ns_cis)
    if f_cis is None or mol_cis_h is None or cids_cis is None:
        return None
    f_trans, mol_trans_h, cids_trans, _ = embed_and_extract_m3d23(m_trans, flat_smi, "B_single", "trans", seed_namespace=ns_trans)
    if f_trans is None or mol_trans_h is None or cids_trans is None:
        return None

    out_sides = []
    for mol_h, f_raw, cids in ((mol_cis_h, f_cis, cids_cis), (mol_trans_h, f_trans, cids_trans)):
        mol_nh = _strip_stereo(Chem.RemoveHs(mol_h))
        g2 = build_stereo_blind_graph_2d(mol_nh)
        ci = extract_stereo_blind_cores(g2)
        ring_tuples = [t for t in ci["tuples"] if t["kind"] == "ring"]
        if len(ring_tuples) != 1:
            return None
        target_ring = [int(idx) for idx in ring_tuples[0]["core"]]
        phi_p, phi_c = extract_mol_polarity_and_ring_features(mol_nh, target_ring)
        s_stereo = float(np.asarray(f_raw["NormalBundle_Resolvent"], dtype=np.float64).reshape(-1)[0])
        if not (np.all(np.isfinite(phi_p)) and np.all(np.isfinite(phi_c)) and np.isfinite(s_stereo)):
            return None
        ring_has_no = int(any(mol_nh.GetAtomWithIdx(i).GetAtomicNum() in (7, 8) for i in target_ring))
        out_sides.append({
            "phi_p": phi_p,
            "phi_c": phi_c,
            "s_stereo": s_stereo,
            "ring_has_no": ring_has_no,
            "n_confs": len(cids),
        })

    # Verify stereo-blind 2D features are identical across cis and trans partners!
    if float(np.max(np.abs(out_sides[0]["phi_p"] - out_sides[1]["phi_p"]))) > 1e-10:
        return None
    if float(np.max(np.abs(out_sides[0]["phi_c"] - out_sides[1]["phi_c"]))) > 1e-10:
        return None
    return {"job": job, "cis": out_sides[0], "trans": out_sides[1]}


def _scan_pubchem_shards_joint3d(
    sources: dict,
    excl: Dict[str, object],
    workers: int,
) -> Dict[str, object]:
    """Single-pass scan over pinned non-dev PubChem shards collecting BOTH Track A 3D ring pools and Track B 2D benzene pools."""
    dataset = sources["dataset"]
    revision = sources["revision"]
    priority_1 = list(sources["priority_1_shards_044_124"].items())
    priority_2 = list(sources["priority_2_shards_004_042"].items())

    excl_ik14 = excl["excl_ik14"]
    excl_flat = excl["excl_flat"]
    excl_mr = excl["excl_mr"]
    ecfp4_fps = excl["ecfp4_fps"]
    ecfp4_gen = excl["ecfp4_gen"]

    pool_ring: Dict[str, dict] = {}
    cand_2d: Dict[str, Dict[int, tuple]] = defaultdict(dict)
    scanned_shards: List[dict] = []
    excl_hits: Counter = Counter()
    total_rows = 0

    def _scan_batch(shard_items: Sequence[Tuple[str, str]], phase_tag: str, ex: ProcessPoolExecutor, need_2d: bool) -> None:
        nonlocal total_rows
        for si, (sname, exp_sha) in enumerate(shard_items, start=1):
            try:
                lp = Path(
                    hf_hub_download(
                        repo_id=dataset,
                        filename=f"data/{sname}",
                        repo_type="dataset",
                        revision=revision,
                        local_files_only=True,
                    )
                )
            except Exception:
                lp = Path(
                    hf_hub_download(
                        repo_id=dataset,
                        filename=f"data/{sname}",
                        repo_type="dataset",
                        revision=revision,
                    )
                )
            act_sha = digest(lp)
            require(act_sha == exp_sha, f"Shard SHA-256 mismatch on {sname}: {act_sha} != {exp_sha}")
            cols = ["CID", "SMILES", "inchi", "iupac"] if need_2d else ["SMILES", "inchi"]
            tbl = pq.read_table(lp, columns=cols)
            smis = tbl.column("SMILES").to_pylist()
            inchis = tbl.column("inchi").to_pylist()
            n_rows = len(smis)
            total_rows += n_rows

            # 1. Track A 3D saturated ring scan (reuse exact speak3d chunk worker)
            ch_sz = max(10000, (n_rows + workers * 8 - 1) // (workers * 8))
            chunks = [list(zip(smis[i : i + ch_sz], inchis[i : i + ch_sz])) for i in range(0, n_rows, ch_sz)]
            for res in ex.map(_scan_smiles_chunk_speak3d, chunks):
                for cohort, label, iso_smi, meta, flat_smi, ik14_rd, std_ik14, ik14_inc, mr in res:
                    if cohort != "B_single":
                        continue
                    if not mr:
                        excl_hits["empty_multiring"] += 1
                        continue
                    if flat_smi in excl_flat:
                        excl_hits["flat_smi"] += 1
                        continue
                    if ik14_rd in excl_ik14 or (ik14_inc and ik14_inc in excl_ik14):
                        excl_hits["ik14"] += 1
                        continue
                    if std_ik14 and std_ik14 in excl_ik14:
                        excl_hits["std_ik14"] += 1
                        continue
                    if mr in excl_mr:
                        excl_hits["multiring"] += 1
                        continue
                    rec = pool_ring.get(flat_smi)
                    if rec is None:
                        pc = _classify_addressed_ring_chem_and_pol(flat_smi)
                        if pc is None:
                            continue
                        rec = {
                            "labels": defaultdict(set),
                            "meta": meta,
                            "pc": pc,
                            "ik14": ik14_rd,
                            "std_ik14": std_ik14,
                            "mr": mr,
                        }
                        pool_ring[flat_smi] = rec
                    rec["labels"][label].add(iso_smi)

            # 2. Track B 2D halogen-benzene scan (only on first 20 shards or until abundant!)
            if need_2d:
                cids_col = tbl.column("CID").to_pylist()
                iupacs = tbl.column("iupac").to_pylist()
                for cid, s, text in zip(cids_col, smis, iupacs):
                    if (
                        s
                        and text
                        and "phenyl" in text
                        and "." not in s
                        and L2_SITE.search(text)
                        and len(re.findall("F|Cl|Br|I", s)) == 1
                        and not re.search(r"\[\d", s)
                    ):
                        m = L2_SITE.search(text)
                        el = L2_ATOM[m[2]]
                        if el not in B_ELEMENTS:
                            continue
                        key = text[: m.start()] + "@" + text[m.end(1) :]
                        cand_2d[key].setdefault(int(m[1]), (int(cid), s, text, el))

            # Quick cell tally
            pair_cells = Counter(
                (r["pc"]["pol_bit"], r["pc"]["chem_bit"])
                for r in pool_ring.values()
                if "cis" in r["labels"] and "trans" in r["labels"]
            )
            sing_cells = Counter()
            for r in pool_ring.values():
                if "cis" in r["labels"]:
                    sing_cells[(r["pc"]["pol_bit"], r["pc"]["chem_bit"], 0)] += 1
                if "trans" in r["labels"]:
                    sing_cells[(r["pc"]["pol_bit"], r["pc"]["chem_bit"], 1)] += 1

            scanned_shards.append({
                "phase": phase_tag,
                "shard": sname,
                "sha256": act_sha,
                "n_rows": n_rows,
                "cum_pair_min4": min(pair_cells.get(c, 0) for c in CELLS_A_4),
                "cum_sing_min8": min(sing_cells.get(c, 0) for c in CELLS_A_8),
            })
            if si % 10 == 0 or si == len(shard_items):
                print(
                    f"[scan {phase_tag} {si:02d}/{len(shard_items)}] {sname}: "
                    f"ring_pairs_4={dict(sorted(pair_cells.items()))} | "
                    f"min_sing8={min(sing_cells.get(c, 0) for c in CELLS_A_8)} | "
                    f"2d_keys={sum(1 for v in cand_2d.values() if len(v) > 1)}",
                    flush=True,
                )

    with ProcessPoolExecutor(max_workers=workers) as ex:
        # Scan P1a (18 shards) + P1b chunks until Track A rarest cell >= 160; collect 2D iupac on ALL scanned P1 shards!
        _scan_batch(priority_1[:18], "P1a_044_061", ex, need_2d=True)
        p_counts = Counter(
            (r["pc"]["pol_bit"], r["pc"]["chem_bit"])
            for r in pool_ring.values()
            if "cis" in r["labels"] and "trans" in r["labels"]
        )
        p1b = priority_1[18:]
        scanned_p1_count = 18
        for chunk_i in range(0, len(p1b), 10):
            if min(p_counts.get(c, 0) for c in CELLS_A_4) >= 160:
                break
            sub = p1b[chunk_i : chunk_i + 10]
            _scan_batch(sub, f"P1b_c{chunk_i//10 + 1}", ex, need_2d=True)
            scanned_p1_count += len(sub)
            p_counts = Counter(
                (r["pc"]["pol_bit"], r["pc"]["chem_bit"])
                for r in pool_ring.values()
                if "cis" in r["labels"] and "trans" in r["labels"]
            )
        # Fast 2D-only iupac scan on any remaining P1 shards (takes ~40s!) so Br cells are abundant (>= 70k multi-keys)
        if scanned_p1_count < len(priority_1):
            print(f"[scan Track B 2D-only] Scanning remaining {len(priority_1) - scanned_p1_count} P1 shards for 2D iupac...", flush=True)
            for sname, exp_sha in priority_1[scanned_p1_count:]:
                lp = Path(hf_hub_download(repo_id=dataset, filename=f"data/{sname}", repo_type="dataset", revision=revision, local_files_only=True))
                require(digest(lp) == exp_sha, f"Shard SHA-256 mismatch on {sname}")
                tbl = pq.read_table(lp, columns=["CID", "SMILES", "iupac"])
                for cid, s, text in zip(tbl.column("CID").to_pylist(), tbl.column("SMILES").to_pylist(), tbl.column("iupac").to_pylist()):
                    if (
                        s and text and "phenyl" in text and "." not in s
                        and L2_SITE.search(text)
                        and len(re.findall("F|Cl|Br|I", s)) == 1
                        and not re.search(r"\[\d", s)
                    ):
                        m = L2_SITE.search(text)
                        el = L2_ATOM[m[2]]
                        if el in B_ELEMENTS:
                            key = text[: m.start()] + "@" + text[m.end(1) :]
                            cand_2d[key].setdefault(int(m[1]), (int(cid), s, text, el))
            print(f"[scan Track B 2D-only] Total 2D multi-keys across all 81 P1 shards: {sum(1 for v in cand_2d.values() if len(v) > 1)}", flush=True)
        used_p2 = False
        if min(p_counts.get(c, 0) for c in CELLS_A_4) < 90:
            used_p2 = True
            print(f"[scan P2] Rarest P x C pair cell={min(p_counts.get(c, 0) for c in CELLS_A_4)} < 90; scanning P2 shards 004..042...", flush=True)
            _scan_batch(priority_2, "P2_004_042", ex, need_2d=True)

    # Filter Track A ring pool by historical ECFP4 < 0.40
    kept_ring: Dict[str, dict] = {}
    for fs, rec in pool_ring.items():
        if max_ecfp4_against_ref(fs, ecfp4_fps, ecfp4_gen) < 0.40:
            kept_ring[fs] = rec
        else:
            excl_hits["historical_ecfp4_ge_040"] += 1

    pair_post = Counter(
        (r["pc"]["pol_bit"], r["pc"]["chem_bit"])
        for r in kept_ring.values()
        if "cis" in r["labels"] and "trans" in r["labels"]
    )
    print(f"[scan post-ECFP4] Track A total={len(kept_ring)}, pairs_by_PC={dict(sorted(pair_post.items()))}", flush=True)

    return {
        "kept_ring": kept_ring,
        "cand_2d": cand_2d,
        "scanned_shards": scanned_shards,
        "total_rows_scanned": total_rows,
        "excluded_hits": dict(excl_hits),
        "used_priority_2": used_p2,
    }


def _select_track_a_cohorts(
    kept_ring: Dict[str, dict],
    fp_gen,
    workers: int,
) -> Tuple[List[dict], List[dict], List, set, set]:
    """Deterministically select Track A paired evaluation cohort FIRST (rarest cell priority), then Track A singleton calibration cohort,
    maintaining GLOBAL ik14, std_ik14, nonempty multiring, and stereo-blind ECFP4 < 0.40 disjointness!"""
    global_fps: List = []
    global_ik14: set = set()
    global_mr: set = set()

    # 1. Select Track A Evaluation Pairs (24 -> 18 per P x C cell) with stratified round-robin across (ring_size, ring_dist, heavy_band)
    test_pairs_all: List[dict] = []
    pair_pools: Dict[Tuple[int, int], List[dict]] = {c: [] for c in CELLS_A_4}
    for fs, rec in kept_ring.items():
        if "cis" in rec["labels"] and "trans" in rec["labels"]:
            cell = (int(rec["pc"]["pol_bit"]), int(rec["pc"]["chem_bit"]))
            pair_pools[cell].append({
                "flat_smi": fs,
                "cis_smi": _pick_canonical_iso(rec["labels"]["cis"], f"M3D-27/cis|{fs}"),
                "trans_smi": _pick_canonical_iso(rec["labels"]["trans"], f"M3D-27/trans|{fs}"),
                "ik14": rec["ik14"],
                "std_ik14": rec["std_ik14"],
                "mr": rec["mr"],
                "meta": rec["meta"],
                "pc": rec["pc"],
            })

    # Determine achievable common test pair count across all 4 P x C cells (order rarest cell first!)
    cell_order_4 = sorted(CELLS_A_4, key=lambda c: len(pair_pools[c]))
    accepted_by_cell: Dict[Tuple[int, int], List[dict]] = {}
    max_tst = max(TEST_PAIRS_PER_4CELL_LADDER)

    for cell in cell_order_4:
        # Stratified round-robin ordering across nuisance strata (ring_size, ring_dist, heavy_band)
        by_stratum: Dict[tuple, List[dict]] = defaultdict(list)
        for item in pair_pools[cell]:
            st = (item["meta"]["ring_size"], item["meta"]["ring_dist"], item["pc"]["heavy_band"])
            by_stratum[st].append(item)
        for st in by_stratum:
            by_stratum[st].sort(key=lambda c: _sha256_str(f"M3D-27/test/{cell}|{c['flat_smi']}"))
        st_keys = sorted(by_stratum.keys())
        rr_ordered: List[dict] = []
        idx_map = {st: 0 for st in st_keys}
        while True:
            progressed = False
            for st in st_keys:
                if idx_map[st] < len(by_stratum[st]):
                    rr_ordered.append(by_stratum[st][idx_map[st]])
                    idx_map[st] += 1
                    progressed = True
            if not progressed:
                break

        shortlist = []
        loc_fps = list(global_fps)
        loc_ik = set(global_ik14)
        loc_mr = set(global_mr)
        for c in rr_ordered:
            if len(shortlist) >= int(max_tst * 2.0) + 20:
                break
            if c["ik14"] in loc_ik or (c["std_ik14"] and c["std_ik14"] in loc_ik) or c["mr"] in loc_mr:
                continue
            m = Chem.MolFromSmiles(c["flat_smi"])
            if m is None:
                continue
            fp = fp_gen.GetFingerprint(m)
            if loc_fps and max(DataStructs.BulkTanimotoSimilarity(fp, loc_fps)) >= 0.40:
                continue
            shortlist.append(c)
            loc_fps.append(fp)
            loc_ik.add(c["ik14"])
            if c["std_ik14"]:
                loc_ik.add(c["std_ik14"])
            loc_mr.add(c["mr"])

        acc = []
        with ProcessPoolExecutor(max_workers=workers) as ex:
            for res in ex.map(_extract_pair_mol_worker, shortlist):
                if res is not None:
                    acc.append(res)
                    if len(acc) >= max_tst:
                        break
        accepted_by_cell[cell] = acc
        print(f"[Track A test] cell P={cell[0]} C={cell[1]}: accepted={len(acc)} (shortlist={len(shortlist)}, pool={len(pair_pools[cell])})", flush=True)
        # Commit up to max_tst tentatively into global disjointness before next cell
        for res in acc:
            j = res["job"]
            m = Chem.MolFromSmiles(j["flat_smi"])
            global_fps.append(fp_gen.GetFingerprint(m))
            global_ik14.add(j["ik14"])
            if j["std_ik14"]:
                global_ik14.add(j["std_ik14"])
            global_mr.add(j["mr"])

    min_acc_tst = min(len(accepted_by_cell[c]) for c in CELLS_A_4)
    chosen_tst = next((t for t in sorted(TEST_PAIRS_PER_4CELL_LADDER, reverse=True) if min_acc_tst >= t), None)
    require(chosen_tst is not None, f"Track A test pair shortfall: min cell got {min_acc_tst} < min({TEST_PAIRS_PER_4CELL_LADDER})")
    # Rebuild exact global sets from finalized chosen_tst pairs only
    global_fps, global_ik14, global_mr = [], set(), set()
    for cell in CELLS_A_4:
        for res in accepted_by_cell[cell][:chosen_tst]:
            test_pairs_all.append(res)
            j = res["job"]
            m = Chem.MolFromSmiles(j["flat_smi"])
            global_fps.append(fp_gen.GetFingerprint(m))
            global_ik14.add(j["ik14"])
            if j["std_ik14"]:
                global_ik14.add(j["std_ik14"])
            global_mr.add(j["mr"])

    # 2. Select Track A Singleton Calibration Cohort (16 -> 12 per P x C x S cell; ONE stereoisomer per connectivity!)
    sing_pools: Dict[Tuple[int, int, int], List[dict]] = {c: [] for c in CELLS_A_8}
    for fs, rec in kept_ring.items():
        if rec["ik14"] in global_ik14 or (rec["std_ik14"] and rec["std_ik14"] in global_ik14) or rec["mr"] in global_mr:
            continue
        p_b = int(rec["pc"]["pol_bit"])
        c_b = int(rec["pc"]["chem_bit"])
        # If both cis & trans exist in PubChem, deterministically assign ONE stereoisomer by hash so each connectivity appears at most ONCE!
        has_cis = "cis" in rec["labels"]
        has_trans = "trans" in rec["labels"]
        if has_cis and has_trans:
            h_bit = int(_sha256_str(f"M3D-27/cal_side|{fs}")[:8], 16) % 2
            s_lbl = "cis" if h_bit == 0 else "trans"
            s_b = h_bit
        elif has_cis:
            s_lbl, s_b = "cis", 0
        elif has_trans:
            s_lbl, s_b = "trans", 1
        else:
            continue
        sing_pools[(p_b, c_b, s_b)].append({
            "flat_smi": fs,
            "iso_smi": _pick_canonical_iso(rec["labels"][s_lbl], f"M3D-27/cal_{s_lbl}|{fs}"),
            "s_lbl": s_lbl,
            "s_bit": s_b,
            "ik14": rec["ik14"],
            "std_ik14": rec["std_ik14"],
            "mr": rec["mr"],
            "meta": rec["meta"],
            "pc": rec["pc"],
        })

    cell_order_8 = sorted(CELLS_A_8, key=lambda c: len(sing_pools[c]))
    cal_by_cell: Dict[Tuple[int, int, int], List[dict]] = {}
    max_cal = max(CAL_PER_8CELL_LADDER)
    for cell in cell_order_8:
        ordered = sorted(sing_pools[cell], key=lambda c: _sha256_str(f"M3D-27/cal/{cell}|{c['flat_smi']}"))
        shortlist = []
        loc_fps = list(global_fps)
        loc_ik = set(global_ik14)
        loc_mr = set(global_mr)
        for c in ordered:
            if len(shortlist) >= int(max_cal * 2.0) + 16:
                break
            if c["ik14"] in loc_ik or (c["std_ik14"] and c["std_ik14"] in loc_ik) or c["mr"] in loc_mr:
                continue
            m = Chem.MolFromSmiles(c["flat_smi"])
            if m is None:
                continue
            fp = fp_gen.GetFingerprint(m)
            if loc_fps and max(DataStructs.BulkTanimotoSimilarity(fp, loc_fps)) >= 0.40:
                continue
            shortlist.append(c)
            loc_fps.append(fp)
            loc_ik.add(c["ik14"])
            if c["std_ik14"]:
                loc_ik.add(c["std_ik14"])
            loc_mr.add(c["mr"])

        acc = []
        with ProcessPoolExecutor(max_workers=workers) as ex:
            for res in ex.map(_extract_single_mol_worker, shortlist):
                if res is not None:
                    acc.append(res)
                    if len(acc) >= max_cal:
                        break
        cal_by_cell[cell] = acc
        print(f"[Track A cal]  cell P={cell[0]} C={cell[1]} S={cell[2]}: accepted={len(acc)} (shortlist={len(shortlist)}, pool={len(sing_pools[cell])})", flush=True)
        for res in acc:
            j = res["job"]
            m = Chem.MolFromSmiles(j["flat_smi"])
            global_fps.append(fp_gen.GetFingerprint(m))
            global_ik14.add(j["ik14"])
            if j["std_ik14"]:
                global_ik14.add(j["std_ik14"])
            global_mr.add(j["mr"])

    min_acc_cal = min(len(cal_by_cell[c]) for c in CELLS_A_8)
    chosen_cal = next((t for t in sorted(CAL_PER_8CELL_LADDER, reverse=True) if min_acc_cal >= t), None)
    require(chosen_cal is not None, f"Track A cal singleton shortfall: min cell got {min_acc_cal} < min({CAL_PER_8CELL_LADDER})")

    cal_sing_all: List[dict] = []
    # Rebuild exact global sets across finalized test pairs + cal singletons
    final_fps, final_ik14, final_mr = [], set(), set()
    for res in test_pairs_all:
        j = res["job"]
        final_fps.append(fp_gen.GetFingerprint(Chem.MolFromSmiles(j["flat_smi"])))
        final_ik14.add(j["ik14"])
        if j["std_ik14"]:
            final_ik14.add(j["std_ik14"])
        final_mr.add(j["mr"])
    for cell in CELLS_A_8:
        for res in cal_by_cell[cell][:chosen_cal]:
            cal_sing_all.append(res)
            j = res["job"]
            final_fps.append(fp_gen.GetFingerprint(Chem.MolFromSmiles(j["flat_smi"])))
            final_ik14.add(j["ik14"])
            if j["std_ik14"]:
                final_ik14.add(j["std_ik14"])
            final_mr.add(j["mr"])

    return cal_sing_all, test_pairs_all, final_fps, final_ik14, final_mr


def _select_track_b_benzene_pairs(
    cand_2d: Dict[str, Dict[int, tuple]],
    excl: Dict[str, object],
    track_a_ik14: set,
    track_a_mr: set,
) -> Tuple[List[dict], List[dict]]:
    """Select strictly fresh, scaffold-disjoint 270 cal + 180 test Br/Cl/F benzene pairs (30+20 per 9 cells)."""
    keys_blocked = set(excl["excl_ik14"]) | set(track_a_ik14)
    scaf_blocked = set(excl["excl_mr"]) | set(track_a_mr) | set(excl["excl_flat"])
    ecfp4_fps = excl["ecfp4_fps"]
    ecfp4_gen = excl["ecfp4_gen"]

    pools: Dict[Tuple[str, str], Dict[str, dict]] = {c: {} for c in B_CELLS_9}
    ordered_keys = sorted(
        (k for k, v in cand_2d.items() if len(v) > 1),
        key=lambda k: _sha256_str(f"M3D-27/track_b|{k}"),
    )
    for k in ordered_keys:
        by = {j: l2_single(item, j, keys_blocked, scaf_blocked) for j, item in cand_2d[k].items()}
        for i, j in combinations(sorted(v for v, r in by.items() if r), 2):
            pair = l2_match(by[i], by[j])
            if not pair or pair["element"] not in B_ELEMENTS or pair["group"] not in B_GROUPS:
                continue
            cell = (pair["group"], pair["element"])
            if pair["scaffold"] in pools[cell]:
                continue
            # Also enforce ECFP4 < 0.40 against historical fingerprint reference!
            if max_ecfp4_against_ref(pair["smiles"][0], ecfp4_fps, ecfp4_gen) >= 0.40:
                continue
            if max_ecfp4_against_ref(pair["smiles"][1], ecfp4_fps, ecfp4_gen) >= 0.40:
                continue
            pools[cell][pair["scaffold"]] = pair
        if min(len(pools[c]) for c in B_CELLS_9) >= (B_CAL_PER_CELL + B_TEST_PER_CELL) * 2:
            break

    avail = {f"{g}_{el}": len(pools[(g, el)]) for g, el in B_CELLS_9}
    print(f"[Track B 2D] fresh candidate pool sizes (post-ECFP4): {avail}", flush=True)

    used_scaf = set(scaf_blocked)
    used_keys = set(keys_blocked)
    cell_order = sorted(B_CELLS_9, key=lambda c: len(pools[c]))
    streams = {c: iter(pools[c].values()) for c in cell_order}

    cal_pairs: List[dict] = []
    tst_pairs: List[dict] = []
    for target_list, per_cell in ((cal_pairs, B_CAL_PER_CELL), (tst_pairs, B_TEST_PER_CELL)):
        for _ in range(per_cell):
            row: Dict[Tuple[str, str], dict] = {}
            for c in cell_order:
                item = next(
                    (
                        p
                        for p in streams[c]
                        if p["scaffold"] not in used_scaf
                        and not (set(p["key"]) & used_keys)
                    ),
                    None,
                )
                require(item is not None, f"Exhausted Track B cell {c} (got {len(target_list)//9}/{per_cell})")
                row[c] = item
                used_scaf.add(item["scaffold"])
                used_keys.update(item["key"])
            target_list.extend(row[c] for c in B_CELLS_9)

    chk = l2_verify_pairs(cal_pairs + tst_pairs)
    n_exp = 9 * (B_CAL_PER_CELL + B_TEST_PER_CELL)
    require(
        chk["checked"] == n_exp and chk["molecules"] == 2 * n_exp and chk["scaffolds"] == n_exp,
        f"Track B verify_pairs failed: {chk}",
    )
    print(f"[Track B 2D] verify_pairs PASS: {chk}", flush=True)
    return cal_pairs, tst_pairs


def _rebuild_track_b_doses_from_sealed_cohort(out_dir: Path) -> None:
    """Strictly outcome-blind Track B dose regeneration from the existing sealed `cohort_bundle.npz`.

    Preserves `cohort_bundle.npz` and ALL Track A/C arrays bit-exact; archives any prior
    `doses_bundle.npz` as `doses_bundle_commit2a_superseded.npz` before writing the restored
    historical-RBF Track B doses and updating `cohort_lock.json`. Zero test metrics inspected!
    """
    cohort_npz = out_dir / "cohort_bundle.npz"
    doses_npz = out_dir / "doses_bundle.npz"
    lock_path = out_dir / "cohort_lock.json"
    require(cohort_npz.exists() and doses_npz.exists() and lock_path.exists(), "Missing sealed cohort artifacts")

    lock_doc = json.loads(lock_path.read_text(encoding="utf-8"))
    require(digest(cohort_npz) == lock_doc["cohort_bundle_sha256"], "cohort_bundle SHA mismatch")
    old_doses_sha = digest(doses_npz)
    superseded_path = out_dir / "doses_bundle_commit2a_superseded.npz"
    if not superseded_path.exists():
        superseded_path.write_bytes(doses_npz.read_bytes())

    cohort = np.load(cohort_npz)
    old_doses = np.load(doses_npz)
    payload = {k: old_doses[k] for k in old_doses.files}

    b_doses_4th = compute_track_b_2d_doses(
        cohort["B_cal__ap"], cohort["B_cal__tt"], cohort["B_cal__gl"], cohort["B_cal__rs"],
        cohort["B_test__ap"], cohort["B_test__tt"], cohort["B_test__gl"], cohort["B_test__rs"],
        cohort["B_cal__g"], cohort["B_test__g"], apply_extra_sqrt=True,
    )
    b_doses_1st = compute_track_b_2d_doses(
        cohort["B_cal__ap"], cohort["B_cal__tt"], cohort["B_cal__gl"], cohort["B_cal__rs"],
        cohort["B_test__ap"], cohort["B_test__tt"], cohort["B_test__gl"], cohort["B_test__rs"],
        cohort["B_cal__g"], cohort["B_test__g"], apply_extra_sqrt=False,
    )
    payload["B_test__u_live"] = b_doses_4th["u_live"]
    payload["B_test__u_partner_exchange"] = b_doses_4th["u_partner_exchange"]
    payload["B_test__u_cal_swap"] = b_doses_4th["u_cal_swap"]
    payload["B_test__u_live_single_sqrt"] = b_doses_1st["u_live"]
    np.savez_compressed(doses_npz, **payload)

    new_doses_sha = digest(doses_npz)
    lock_doc["superseded_commit2a_doses_bundle_sha256"] = old_doses_sha
    lock_doc["doses_bundle_sha256"] = new_doses_sha
    lock_doc["track_b_rbf_formula"] = "exp(-d2 / sc) [restored historical molecular_2d_compositional_atlas/prepare.py:589]"
    lock_path.write_text(json.dumps(lock_doc, indent=2) + "\n", encoding="utf-8")
    print(f"[REBUILT Track B doses only (cohort & Track A/C bit-exact)]", flush=True)
    print(f"  superseded_doses sha256={old_doses_sha}", flush=True)
    print(f"  new doses_bundle sha256={new_doses_sha}", flush=True)
    print(f"  new cohort_lock  sha256={digest(lock_path)}", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser(description="M3D-27 (joint3d01) Cohort Miner & Label-Free Dose Exporter")
    ap.add_argument("--workers", type=int, default=max(4, min(10, os.cpu_count() or 8)))
    ap.add_argument("--out-dir", type=Path, default=OUT_DIR)
    ap.add_argument("--rebuild-track-b-doses", action="store_true")
    args = ap.parse_args()

    if args.rebuild_track_b_doses:
        _rebuild_track_b_doses_from_sealed_cohort(args.out_dir)
        return

    args.out_dir.mkdir(parents=True, exist_ok=True)
    sources = json.loads(M3D26_SOURCES_PATH.read_text(encoding="utf-8"))
    excl = build_joint3d_exclusion_universe(workers=args.workers)
    scan = _scan_pubchem_shards_joint3d(sources, excl, workers=args.workers)

    fp_gen = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)
    cal_sing, tst_pairs, _, ta_ik14, ta_mr = _select_track_a_cohorts(scan["kept_ring"], fp_gen, workers=args.workers)
    b_cal_pairs, b_tst_pairs = _select_track_b_benzene_pairs(scan["cand_2d"], excl, ta_ik14, ta_mr)

    # ------------------------------------------------------------------
    # Pack Track A arrays + run calibration-only sequential Living CLR
    # ------------------------------------------------------------------
    n_cal_a = len(cal_sing)
    n_tst_pairs = len(tst_pairs)
    n_tst_a = 2 * n_tst_pairs

    phi_p_cal = np.stack([r["phi_p"] for r in cal_sing], axis=0)
    phi_c_cal = np.stack([r["phi_c"] for r in cal_sing], axis=0)
    s_st_cal = np.array([r["s_stereo"] for r in cal_sing], dtype=np.float64)
    has_no_cal = np.array([r["ring_has_no"] for r in cal_sing], dtype=np.int32)
    y_cal_p = np.array([1.0 if r["job"]["pc"]["pol_bit"] else -1.0 for r in cal_sing], dtype=np.float64)
    y_cal_c = np.array([1.0 if r["job"]["pc"]["chem_bit"] else -1.0 for r in cal_sing], dtype=np.float64)
    y_cal_s = np.array([1.0 if r["job"]["s_bit"] else -1.0 for r in cal_sing], dtype=np.float64)

    phi_p_tst = np.empty((n_tst_a, 6), dtype=np.float64)
    phi_c_tst = np.empty((n_tst_a, 4), dtype=np.float64)
    s_st_tst = np.empty(n_tst_a, dtype=np.float64)
    has_no_tst = np.empty(n_tst_a, dtype=np.int32)
    y_tst_p = np.empty(n_tst_a, dtype=np.float64)
    y_tst_c = np.empty(n_tst_a, dtype=np.float64)
    y_tst_s = np.empty(n_tst_a, dtype=np.float64)
    tst_pair_idx = np.empty(n_tst_a, dtype=np.int32)
    tst_tpsa = np.empty(n_tst_a, dtype=np.float64)
    tst_logp = np.empty(n_tst_a, dtype=np.float64)
    tst_ring_size = np.empty(n_tst_a, dtype=np.int32)
    tst_ring_dist = np.empty(n_tst_a, dtype=np.int32)
    tst_n_heavy = np.empty(n_tst_a, dtype=np.int32)

    for pi, r in enumerate(tst_pairs):
        j = r["job"]
        pb = 1.0 if j["pc"]["pol_bit"] else -1.0
        cb = 1.0 if j["pc"]["chem_bit"] else -1.0
        for side_i, side_k, sb in ((0, "cis", -1.0), (1, "trans", 1.0)):
            idx = 2 * pi + side_i
            phi_p_tst[idx] = r[side_k]["phi_p"]
            phi_c_tst[idx] = r[side_k]["phi_c"]
            s_st_tst[idx] = r[side_k]["s_stereo"]
            has_no_tst[idx] = r[side_k]["ring_has_no"]
            y_tst_p[idx] = pb
            y_tst_c[idx] = cb
            y_tst_s[idx] = sb
            tst_pair_idx[idx] = pi
            tst_tpsa[idx] = j["pc"]["tpsa"]
            tst_logp[idx] = j["pc"]["logp"]
            tst_ring_size[idx] = j["meta"]["ring_size"]
            tst_ring_dist[idx] = j["meta"]["ring_dist"]
            tst_n_heavy[idx] = j["pc"]["n_heavy"]

    # Build pure-physics kernels & run sequential Living CliffordCLR (STRICTLY calibration-only!)
    K_cc, K_tc, k_meta = build_joint3d_channel_kernels(phi_p_cal, phi_p_tst, phi_c_cal, phi_c_tst, s_st_cal, s_st_tst)
    groups_cal = [np.array([i], dtype=np.int64) for i in range(n_cal_a)]
    clr_suite = run_sequential_living_clr_suite(
        K_cc, K_tc,
        {"pol": y_cal_p, "chem": y_cal_c, "stereo": y_cal_s},
        groups_cal,
    )

    # Report ONLY calibration-side J4a mechanism checks (strictly outcome-blind to test labels!)
    for pn in ("phase1_pol", "phase2_chem", "phase3_stereo"):
        ph = clr_suite["phases"][pn]
        print(
            f"[Living CLR {pn}] w_enter={[round(x,3) for x in ph['entering_w']]} -> "
            f"w_live={[round(x,3) for x in ph['living_nominal']['w_end']]} | "
            f"delta_F={ph['living_nominal']['delta_F']:+.4f} | "
            f"interf_rms={ph['calibration_interference']['rms_deleted_pred_change']:.4f} | "
            f"j4a={ph['j4a_checks']}",
            flush=True,
        )

    # ------------------------------------------------------------------
    # Pack Track B 2D benzene arrays + compute calibration-only 2D doses
    # ------------------------------------------------------------------
    b_cal_smis = canonicalize_smiles_list([s for p in b_cal_pairs for s in p["smiles"]])
    b_tst_smis = canonicalize_smiles_list([s for p in b_tst_pairs for s in p["smiles"]])
    b_cal_g = np.array([B_GROUP_TO_IDX[p["group"]] for p in b_cal_pairs], dtype=np.int32)
    b_tst_g = np.array([B_GROUP_TO_IDX[p["group"]] for p in b_tst_pairs], dtype=np.int32)
    b_tst_el = np.array([p["element"] for p in b_tst_pairs])

    ap_c, tt_c, gl_c, rs_c = extract_ring_spectral_features(b_cal_smis)
    ap_t, tt_t, gl_t, rs_t = extract_ring_spectral_features(b_tst_smis)
    b_doses_4th = compute_track_b_2d_doses(ap_c, tt_c, gl_c, rs_c, ap_t, tt_t, gl_t, rs_t, b_cal_g, b_tst_g, apply_extra_sqrt=True)
    b_doses_1st = compute_track_b_2d_doses(ap_c, tt_c, gl_c, rs_c, ap_t, tt_t, gl_t, rs_t, b_cal_g, b_tst_g, apply_extra_sqrt=False)

    # Deterministic balanced primary clause-order assignment per Track A test scaffold (hash of flat_smi)
    # 6 orders across 96 pairs -> balanced round-robin stratified by (P, C) cell!
    tst_primary_order_idx = np.empty(n_tst_pairs, dtype=np.int32)
    cell_counters = Counter()
    for pi, r in enumerate(tst_pairs):
        cell = (int(r["job"]["pc"]["pol_bit"]), int(r["job"]["pc"]["chem_bit"]))
        tst_primary_order_idx[pi] = cell_counters[cell] % 6
        cell_counters[cell] += 1

    # Save full sealed cohort bundle (includes test ground-truth labels for Commit-3 analyzer ONLY!)
    cohort_npz = args.out_dir / "cohort_bundle.npz"
    np.savez_compressed(
        cohort_npz,
        # Track A calibration singletons
        A_cal__phi_p=phi_p_cal,
        A_cal__phi_c=phi_c_cal,
        A_cal__s_stereo=s_st_cal,
        A_cal__has_no=has_no_cal,
        A_cal__y_pol=y_cal_p,
        A_cal__y_chem=y_cal_c,
        A_cal__y_stereo=y_cal_s,
        # Track A test pairs (192 molecules = 96 cis/trans pairs)
        A_test__phi_p=phi_p_tst,
        A_test__phi_c=phi_c_tst,
        A_test__s_stereo=s_st_tst,
        A_test__has_no=has_no_tst,
        A_test__y_pol=y_tst_p,
        A_test__y_chem=y_tst_c,
        A_test__y_stereo=y_tst_s,
        A_test__pair_idx=tst_pair_idx,
        A_test__tpsa=tst_tpsa,
        A_test__logp=tst_logp,
        A_test__ring_size=tst_ring_size,
        A_test__ring_dist=tst_ring_dist,
        A_test__n_heavy=tst_n_heavy,
        A_test__primary_order_idx=tst_primary_order_idx,
        # Track B 2D benzene pairs (270 cal + 180 test)
        B_cal__g=b_cal_g,
        B_test__g=b_tst_g,
        B_test__element=b_tst_el,
        B_cal__ap=ap_c, B_cal__tt=tt_c, B_cal__gl=gl_c, B_cal__rs=rs_c,
        B_test__ap=ap_t, B_test__tt=tt_t, B_test__gl=gl_t, B_test__rs=rs_t,
    )

    # Save STRICTLY LABEL-FREE dose bundle uploaded to Colab GPU (ZERO test labels inside!)
    doses_npz = args.out_dir / "doses_bundle.npz"
    dose_payload = {
        "A_test__primary_order_idx": tst_primary_order_idx,
        "A_test__pair_idx": tst_pair_idx,
        "B_test__u_live": b_doses_4th["u_live"],
        "B_test__u_partner_exchange": b_doses_4th["u_partner_exchange"],
        "B_test__u_cal_swap": b_doses_4th["u_cal_swap"],
        "B_test__u_live_single_sqrt": b_doses_1st["u_live"],
    }
    for aname, mat in clr_suite["dose_mat_native"].items():
        dose_payload[f"A_dose_native__{aname}"] = mat
    for aname, mat in clr_suite["dose_mat_p1_held"].items():
        dose_payload[f"A_dose_p1held__{aname}"] = mat
    for aname, d_tr in clr_suite["raw_test_preds"].items():
        for tr, arr in d_tr.items():
            dose_payload[f"A_raw_pred__{aname}__{tr}"] = arr.astype(np.float64)
    for tr, arr in clr_suite["retention_raw_test_preds"].items():
        dose_payload[f"A_retention_pred__{tr}"] = arr.astype(np.float64)
    np.savez_compressed(doses_npz, **dose_payload)

    # Save complete lock metadata (strictly outcome-blind!)
    lock_doc = {
        "study_id": "M3D-27",
        "run_id": "joint3d01",
        "cohort_bundle_sha256": digest(cohort_npz),
        "doses_bundle_sha256": digest(doses_npz),
        "exclusion_coverage": excl["coverage_breakdown"],
        "excluded_hits": scan["excluded_hits"],
        "total_rows_scanned": scan["total_rows_scanned"],
        "used_priority_2": scan["used_priority_2"],
        "scanned_shards": scan["scanned_shards"],
        "track_a": {
            "n_cal_singletons": n_cal_a,
            "n_test_pairs": n_tst_pairs,
            "n_test_mols": n_tst_a,
            "cal_cell_counts": {str(c): int(sum(1 for r in cal_sing if (r["job"]["pc"]["pol_bit"], r["job"]["pc"]["chem_bit"], r["job"]["s_bit"]) == c)) for c in CELLS_A_8},
            "test_pair_cell_counts": {str(c): int(sum(1 for r in tst_pairs if (r["job"]["pc"]["pol_bit"], r["job"]["pc"]["chem_bit"]) == c)) for c in CELLS_A_4},
            "test_nuisance_balance_by_PC": {
                str(c): {
                    "ring_size": dict(Counter(int(r["job"]["meta"]["ring_size"]) for r in tst_pairs if (r["job"]["pc"]["pol_bit"], r["job"]["pc"]["chem_bit"]) == c)),
                    "ring_dist": dict(Counter(int(r["job"]["meta"]["ring_dist"]) for r in tst_pairs if (r["job"]["pc"]["pol_bit"], r["job"]["pc"]["chem_bit"]) == c)),
                    "median_n_heavy": float(np.median([r["job"]["pc"]["n_heavy"] for r in tst_pairs if (r["job"]["pc"]["pol_bit"], r["job"]["pc"]["chem_bit"]) == c])),
                    "median_tpsa": round(float(np.median([r["job"]["pc"]["tpsa"] for r in tst_pairs if (r["job"]["pc"]["pol_bit"], r["job"]["pc"]["chem_bit"]) == c])), 2),
                    "median_logp": round(float(np.median([r["job"]["pc"]["logp"] for r in tst_pairs if (r["job"]["pc"]["pol_bit"], r["job"]["pc"]["chem_bit"]) == c])), 2),
                }
                for c in CELLS_A_4
            },
            "cal_flat_smis": [r["job"]["flat_smi"] for r in cal_sing],
            "cal_ik14s": [r["job"]["ik14"] for r in cal_sing],
            "cal_multirings": [r["job"]["mr"] for r in cal_sing],
            "test_flat_smis": [r["job"]["flat_smi"] for r in tst_pairs],
            "test_ik14s": [r["job"]["ik14"] for r in tst_pairs],
            "test_multirings": [r["job"]["mr"] for r in tst_pairs],
        },
        "track_b": {
            "n_cal_pairs": len(b_cal_pairs),
            "n_test_pairs": len(b_tst_pairs),
            "cal_cell_counts": dict(Counter(f"{p['group']}_{p['element']}" for p in b_cal_pairs)),
            "test_cell_counts": dict(Counter(f"{p['group']}_{p['element']}" for p in b_tst_pairs)),
            "cal_scaffolds": [p["scaffold"] for p in b_cal_pairs],
            "test_scaffolds": [p["scaffold"] for p in b_tst_pairs],
        },
        "kernel_meta": k_meta,
        "clr_calibration_summary": {
            "uniform_cal_rms": clr_suite["uniform_cal_rms"],
            "retention_final_w": clr_suite["retention_final_w"],
            "phases": clr_suite["phases"],
        },
    }
    lock_path = args.out_dir / "cohort_lock.json"
    lock_path.write_text(json.dumps(lock_doc, indent=2) + "\n", encoding="utf-8")
    print(f"\n[DONE] M3D-27 cohort & label-free dose bundle sealed -> {args.out_dir}", flush=True)
    print(f"  cohort_bundle.npz sha256={lock_doc['cohort_bundle_sha256']}", flush=True)
    print(f"  doses_bundle.npz  sha256={lock_doc['doses_bundle_sha256']}", flush=True)
    print(f"  cohort_lock.json  sha256={digest(lock_path)}", flush=True)


if __name__ == "__main__":
    main()
