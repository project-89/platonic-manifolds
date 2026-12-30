#!/usr/bin/env python3
"""PROT-P05 Stage 1: Strictly Size-Matched ([65..310 aa]) & Narrow-GO-Matched Scaled Calibration Pool
+ Pure-Physics Living-Lattice Scaling Curve on the Exact Locked PROT-P02/P03/P04 Held-Out TEST Panel.

WHY PROT-P05 EXISTS (DIRECT FOLLOW-UP TO PROT-P04):
  In PROT-P04, scaling N_cal 5x (160 -> 804) lifted the Living Coherence-Capital Sphere (dK/dt != 0)
  to #1 overall, but broadening CAL to [50..520 aa] and EC:1 oxidoreductases created a size &
  catalytic-breadth mismatch (CAL_NEW median 252 aa vs TEST median 177.5 aa; Class 2 median 291 aa
  vs 181.5 aa) that collapsed raw 527D Stiefel (41.7% -> 30.8%) and capped UnseenSF gains.

PROT-P05 ELIMINATES THE SIZE & CATALYTIC-BREADTH MISMATCH COMPLETELY:
  1. STRICT LENGTH LOCK: Every newly mined CAL protein MUST lie inside [65..310 aa] — the EXACT
     length window of CAL0 and TEST — AND we prioritize candidates matching CAL0's length band
     (zero peeking at TEST!) so median length stays ~175-195 aa across CAL0, CAL_NEW, and TEST!
  2. STRICT NARROW-GO BIOCHEMICAL PURITY: Removes the broad EC:1 Rossmann dehydrogenase flood and
     broad GO:0005524-only ATP-binding flood! Keeps compact heme/oxygen/electron-transfer/Fe-S
     redox, peptidase/EC:3.4 proteolysis, DNA/RNA binding, and catalytic kinase/GTPase/EC:2.7!
  3. INCLUDES SOLUTION NMR COMPACT DOMAINS alongside X-ray/Cryo-EM (<= 3.2 A) — unlocking hundreds
     of real compact single-domain [65..310 aa] experimental structures previously filtered out!
  4. PRESERVES THE EXACT QUADRUPLE ZERO-LEAKAGE SEAL against all 160 locked TEST proteins:
       - 0 shared PDB entries (CAL ∩ TEST = ∅)
       - 364 UnseenSF120 exclusion tokens (SCOP SF + CATH SF + ECOD H-group + SCOP2 SF + Pfam)
       - Explicit single-domain SCOP/CATH/ECOD/SCOP2 annotation required on every new CAL anchor
       - Exact pairwise SequenceMatcher identity < 0.28 against ALL 160 TEST proteins!
  5. ZERO neural networks, ZERO sequence letters, ZERO residue names (resName_err = 0.00e+00),
     ZERO HETATM cofactors/metals/ligands!
"""
from __future__ import annotations

import argparse
import concurrent.futures
from hashlib import sha256
import json
from pathlib import Path
import re
import sys
import time

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from experiments.protein_fold_manifold.build_cohort_and_sphere import (
    AA_TO_IDX,
    build_sparse_cosine_rbf,
    clean_biological_name,
    featurize_aacomp20d,
    http_json,
    standardize_unit,
)
from experiments.protein_fold_manifold.build_func_cohort_and_sphere import (
    FUNC_NAME_LEAK_RE,
    featurize_ca_plus_cleft,
)
from experiments.protein_fold_manifold.build_physfield_sphere import (
    featurize_physfield_3d,
    parse_heavy_atoms_no_resname,
)
from experiments.protein_fold_manifold.build_scaled_physfield_pool import (
    _check_seq_batch,
    _featurize_worker,
    download_pdb_gz,
    eval_probes_extended,
    extract_domain_sigs,
    fetch_entities_rich_batch,
    settle_coherence_capital_sphere_scaled,
)

SEED = 20261230
FUNC_DIR = ROOT / "results" / "protein_func_manifold"
OUT_DIR = ROOT / "results" / "protein_sizematched_manifold"

# Strict [65..310 aa] matching CAL0 & TEST exactly!
LEN_MIN = 65
LEN_MAX = 310
TARGET_PER_CLASS = 450  # Actual N_max = 4 * min_class_count for exact 4-way class balance!

# Narrow biochemically pure functional classes (NO broad EC:1 Rossmann flood, NO broad GO:0005524-only ATP!)
NARROW_FUNC_CLASSES = [
    (
        "dna_rna_binding",
        "DNA/RNA binding & transcriptional regulation",
        {
            "GO:0003677", "GO:0003723", "GO:0003700", "GO:0000981",
            "GO:0003676", "GO:0003690", "GO:0003697",
        },
        None,
    ),
    (
        "proteolysis_peptidase",
        "Proteolysis / peptidase protein cleavage",
        {
            "GO:0004252", "GO:0004197", "GO:0004222", "GO:0004190",
            "GO:0008233", "GO:0008236", "GO:0008234", "GO:0008237",
            "GO:0006508", "GO:0004175", "GO:0008238", "GO:0004298",
            "GO:0070001",
        },
        "3.4",
    ),
    (
        "redox_oxygen_heme",
        "Electron transfer, heme, Fe-S & oxygen binding",
        {
            "GO:0009055", "GO:0019825", "GO:0020037", "GO:0005344",
            "GO:0051536", "GO:0051537", "GO:0051539", "GO:0015035",
        },
        None,
    ),
    (
        "kinase_gtpase_atp",
        "Kinase, GTPase & ATP/GTP catalytic phosphotransfer",
        {
            "GO:0003924", "GO:0016301", "GO:0004672", "GO:0004674",
            "GO:0004713", "GO:0005525", "GO:0016773", "GO:0016887",
        },
        "2.7",
    ),
]


def search_sizematched_entities(
    go_ids: set[str],
    ec_prefix: str | None = None,
    sim_cutoff: int = 30,
    max_rows: int = 3500,
) -> list[str]:
    """Query RCSB for [65..310 aa] X-ray/EM (<=3.2 A) OR Solution NMR single-domain cluster reps."""
    go_node = {
        "type": "group",
        "logical_operator": "and",
        "nodes": [
            {
                "type": "terminal",
                "service": "text",
                "parameters": {
                    "attribute": "rcsb_polymer_entity_annotation.type",
                    "operator": "exact_match",
                    "value": "GO",
                },
            },
            {
                "type": "terminal",
                "service": "text",
                "parameters": {
                    "attribute": "rcsb_polymer_entity_annotation.annotation_id",
                    "operator": "in",
                    "value": sorted(go_ids),
                },
            },
        ],
    }
    func_node = (
        {
            "type": "group",
            "logical_operator": "or",
            "nodes": [
                go_node,
                {
                    "type": "terminal",
                    "service": "text",
                    "parameters": {
                        "attribute": "rcsb_polymer_entity.rcsb_ec_lineage.id",
                        "operator": "exact_match",
                        "value": ec_prefix,
                    },
                },
            ],
        }
        if ec_prefix
        else go_node
    )

    exp_node = {
        "type": "group",
        "logical_operator": "or",
        "nodes": [
            {
                "type": "terminal",
                "service": "text",
                "parameters": {
                    "attribute": "rcsb_entry_info.resolution_combined",
                    "operator": "less_or_equal",
                    "value": 3.2,
                },
            },
            {
                "type": "terminal",
                "service": "text",
                "parameters": {
                    "attribute": "exptl.method",
                    "operator": "exact_match",
                    "value": "SOLUTION NMR",
                },
            },
        ],
    }

    q = {
        "query": {
            "type": "group",
            "logical_operator": "and",
            "nodes": [
                func_node,
                exp_node,
                {
                    "type": "terminal",
                    "service": "text",
                    "parameters": {
                        "attribute": "entity_poly.rcsb_sample_sequence_length",
                        "operator": "range",
                        "value": {"from": LEN_MIN, "to": LEN_MAX, "include_lower": True, "include_upper": True},
                    },
                },
                {
                    "type": "terminal",
                    "service": "text",
                    "parameters": {
                        "attribute": "rcsb_polymer_instance_annotation.type",
                        "operator": "in",
                        "value": ["SCOP", "CATH", "ECOD", "SCOP2"],
                    },
                },
            ],
        },
        "return_type": "polymer_entity",
        "request_options": {
            "paginate": {"start": 0, "rows": max_rows},
            "group_by": {"aggregation_method": "sequence_identity", "similarity_cutoff": sim_cutoff},
            "group_by_return_type": "representatives",
        },
    }
    res = http_json("https://search.rcsb.org/rcsbsearch/v2/query", q, timeout=60)
    return [x["identifier"] for x in res.get("result_set", [])]


def fetch_entities_with_method_batch(entity_ids: list[str], batch_size: int = 180) -> list[dict]:
    gql = """
    query($ids: [String!]!) {
      polymer_entities(entity_ids: $ids) {
        rcsb_id
        rcsb_polymer_entity_container_identifiers { entry_id entity_id auth_asym_ids }
        rcsb_polymer_entity {
          pdbx_description
          rcsb_ec_lineage { id depth }
        }
        entity_poly { pdbx_seq_one_letter_code_can rcsb_sample_sequence_length }
        rcsb_polymer_entity_annotation { type annotation_id name }
        polymer_entity_instances {
          rcsb_polymer_entity_instance_container_identifiers { auth_asym_id }
          rcsb_polymer_instance_annotation {
            type
            annotation_id
            name
            annotation_lineage { id name depth }
          }
        }
        entry {
          exptl { method }
          rcsb_entry_info { resolution_combined }
        }
      }
    }
    """
    out = []
    for i in range(0, len(entity_ids), batch_size):
        chunk = entity_ids[i : i + batch_size]
        res = http_json("https://data.rcsb.org/graphql", {"query": gql, "variables": {"ids": chunk}}, timeout=60)
        items = (res.get("data") or {}).get("polymer_entities") or []
        out.extend([x for x in items if x is not None])
    return out


def mine_sizematched_pool(force_rebuild: bool = False) -> tuple[list[dict], list[dict], dict]:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    meta_path = OUT_DIR / "sizematched_cohort_metadata.json"
    feat_path = OUT_DIR / "sizematched_raw_features.npz"
    if (not force_rebuild) and meta_path.exists() and feat_path.exists():
        print(f"[SizeMatched] Loading cached pool from {meta_path}", flush=True)
        d = json.loads(meta_path.read_text())
        return d["cal_records"], d["test_records"], d["seal_audit"]

    base_recs = json.loads((FUNC_DIR / "cohort_metadata.json").read_text())
    cal0_recs = [r for r in base_recs if r["split"] == "cal"]
    test_recs = [r for r in base_recs if r["split"] == "test"]
    assert len(cal0_recs) == 160 and len(test_recs) == 160

    # Target per-class length median strictly from CAL0 (ZERO test peeking!)
    cal0_med_by_cls = [float(np.median([r["seq_len"] for r in cal0_recs if r["func_idx"] == c])) for c in range(4)]
    cal0_global_med = float(np.median([r["seq_len"] for r in cal0_recs]))
    print(f"[CAL0 Reference] len=[{LEN_MIN}..{LEN_MAX}], global_med={cal0_global_med:.1f}, per_cls_med={cal0_med_by_cls}", flush=True)

    # Quadruple exclusion seal for all 120 UnseenSF TEST proteins!
    print("[Seal] Fetching quadruple superfamily/Pfam seal for locked TEST160...", flush=True)
    test_entities = fetch_entities_rich_batch([r["entity_id"] for r in test_recs], batch_size=180)
    by_tid = {x["rcsb_id"]: x for x in test_entities}
    unseen_excl_tokens: set[str] = set()
    test_pdb_ids = {r["pdb_id"] for r in test_recs}
    test_seqs = [r["seq"] for r in test_recs]
    for r in test_recs:
        if r["test_regime"] == "unseen_superfamily":
            if r["superfamily_id"] != "unknown":
                unseen_excl_tokens.add(r["superfamily_id"])
            if r.get("pfam_id") and r["pfam_id"] != "unknown":
                unseen_excl_tokens.add(r["pfam_id"])
            it = by_tid.get(r["entity_id"])
            if it:
                unseen_excl_tokens |= extract_domain_sigs(it, r["auth_chain"])["all_sf_tokens"]
    print(f"  UnseenSF120 quadruple exclusion seal tokens = {len(unseen_excl_tokens)}", flush=True)

    used_pdbs = set(test_pdb_ids) | {r["pdb_id"] for r in cal0_recs}
    for r in cal0_recs:
        r["source_tier"] = "baseline_p02_cal0"
        r["exp_method"] = "X-RAY DIFFRACTION"

    all_go_sets = [g for _, _, g, _ in NARROW_FUNC_CLASSES]
    all_ec_prefixes = [ec for _, _, _, ec in NARROW_FUNC_CLASSES]
    cand_by_cls: list[list[dict]] = [[] for _ in range(4)]

    for cls_idx, (cls_key, cls_label, target_gos, target_ec) in enumerate(NARROW_FUNC_CLASSES):
        other_gos = set().union(*(s for i, s in enumerate(all_go_sets) if i != cls_idx))
        other_ecs = {ec for i, ec in enumerate(all_ec_prefixes) if i != cls_idx and ec is not None}
        seen_e: set[str] = set()
        ordered_eids: list[tuple[str, int]] = []
        for sim_cut in (30, 50, 70, 90, 95):
            eids = search_sizematched_entities(target_gos, ec_prefix=target_ec, sim_cutoff=sim_cut, max_rows=3200)
            added = 0
            for eid in eids:
                pdb = eid.split("_")[0]
                if pdb not in seen_e and pdb not in used_pdbs:
                    seen_e.add(pdb)
                    ordered_eids.append((eid, sim_cut))
                    added += 1
            print(f"  [{cls_key}] sim={sim_cut}% [65..310 aa] -> +{added} unique PDB entities (cum={len(ordered_eids)})", flush=True)
            if len(ordered_eids) >= 2800 and sim_cut >= 50:
                break

        fetch_list = ordered_eids[:3000]
        sim_lookup = {eid: sc for eid, sc in fetch_list}
        print(f"  [{cls_key}] Fetching GraphQL metadata for {len(fetch_list)} entities...", flush=True)
        items = fetch_entities_with_method_batch([eid for eid, _ in fetch_list], batch_size=180)

        pool = []
        n_rej_dual = n_rej_multidom = n_rej_nosf = n_rej_seal = 0
        for it in items:
            cids = it.get("rcsb_polymer_entity_container_identifiers") or {}
            pdb_id = cids.get("entry_id")
            chains = cids.get("auth_asym_ids") or []
            if not pdb_id or not chains or pdb_id in used_pdbs:
                continue
            auth_chain = chains[0]

            anns = it.get("rcsb_polymer_entity_annotation") or []
            go_map = {a["annotation_id"]: a.get("name", "") for a in anns if a.get("type") == "GO"}
            go_ids = set(go_map.keys())
            pe = it.get("rcsb_polymer_entity") or {}
            ec_ids = {str(e.get("id")) for e in (pe.get("rcsb_ec_lineage") or []) if e.get("id")}
            has_target = bool(go_ids & target_gos) or (target_ec is not None and target_ec in ec_ids)
            if not has_target:
                continue
            if (go_ids & other_gos) or (ec_ids & other_ecs):
                n_rej_dual += 1
                continue

            ep = it.get("entity_poly") or {}
            seq = re.sub(r"\s+", "", ep.get("pdbx_seq_one_letter_code_can") or "")
            if not (LEN_MIN <= len(seq) <= LEN_MAX):
                continue
            if any(ch not in AA_TO_IDX for ch in seq):
                continue

            sig = extract_domain_sigs(it, auth_chain)
            if sig["is_multidom"]:
                n_rej_multidom += 1
                continue
            if not sig["has_any_sf"]:
                n_rej_nosf += 1
                continue
            if sig["all_sf_tokens"] & unseen_excl_tokens:
                n_rej_seal += 1
                continue

            desc = clean_biological_name(pe.get("pdbx_description") or "")
            if len(desc) < 3 or "hypothetical" in desc.lower() or "uncharacterized" in desc.lower():
                continue

            ent = it.get("entry") or {}
            res_l = (ent.get("rcsb_entry_info") or {}).get("resolution_combined")
            exptl = ent.get("exptl") or []
            method = str(exptl[0].get("method") or "UNKNOWN") if exptl else "UNKNOWN"
            resolution = float(res_l[0]) if res_l else (2.4 if "NMR" in method.upper() else 3.2)

            eid = it.get("rcsb_id")
            sim_t = sim_lookup.get(eid, 95)
            pool.append({
                "pdb_id": pdb_id,
                "entity_id": eid,
                "auth_chain": auth_chain,
                "func_idx": cls_idx,
                "func_key": cls_key,
                "func_label": cls_label,
                "matched_gos": [go_map[g] for g in sorted(go_ids & target_gos)] or ([f"EC:{target_ec}"] if target_ec else []),
                "pfam_id": sorted(sig["pfams"])[0] if sig["pfams"] else "unknown",
                "scop_class": sig["primary_cls"],
                "superfamily_id": sig["primary_sf"],
                "seq": seq,
                "seq_len": len(seq),
                "bio_name": desc,
                "name_has_job_word": bool(FUNC_NAME_LEAK_RE.search(desc)),
                "resolution": resolution,
                "exp_method": method,
                "split": "cal",
                "test_regime": "cal",
                "source_tier": f"rcsb_sim{sim_t}",
                "_sim_tier": sim_t,
            })

        # Diversify across superfamilies via round-robin, prioritizing lower sim_tier (30% -> 50% -> ...)
        # AND gentle proximity to CAL0 global median length (~180 aa) so all 4 classes have matched compact domain sizes!
        by_sf: dict[str, list[dict]] = {}
        for r in pool:
            by_sf.setdefault(r["superfamily_id"], []).append(r)
        for grp in by_sf.values():
            grp.sort(key=lambda x: (x["_sim_tier"], abs(x["seq_len"] - cal0_global_med) // 30, x["resolution"], x["pdb_id"]))
        sf_keys = sorted(by_sf.keys(), key=lambda k: (by_sf[k][0]["_sim_tier"], -len(by_sf[k]), k))
        diversified: list[dict] = []
        for r_idx in range(45):
            for sk in sf_keys:
                if r_idx < len(by_sf[sk]):
                    diversified.append(by_sf[sk][r_idx])
        cand_pool = diversified[: (TARGET_PER_CLASS - 40) + 260]
        print(
            f"  [{cls_key}] Clean [65..310] sealed pool={len(pool)} (rej: dual={n_rej_dual}, multidom={n_rej_multidom}, "
            f"no_sf={n_rej_nosf}, unseen_seal={n_rej_seal}) | unique_SFs={len(by_sf)} | checking exact <28% seq id vs TEST for {len(cand_pool)}...",
            flush=True,
        )

        chunks = []
        step = max(1, (len(cand_pool) + 7) // 8)
        for st in range(0, len(cand_pool), step):
            chunks.append(([(i, cand_pool[i]["seq"]) for i in range(st, min(len(cand_pool), st + step))], test_seqs, 0.28))
        seq_ok = []
        n_rej_seq = 0
        with concurrent.futures.ProcessPoolExecutor(max_workers=8) as ex:
            for part in ex.map(_check_seq_batch, chunks):
                for idx_c, mx_id in part:
                    if mx_id < 0.28:
                        rec = cand_pool[idx_c]
                        rec["max_seq_id_to_test"] = float(mx_id)
                        rec.pop("_sim_tier", None)
                        seq_ok.append(rec)
                    else:
                        n_rej_seq += 1
        print(f"  [{cls_key}] Passed exact <28% TEST seq-id seal: {len(seq_ok)} (rejected {n_rej_seq} >=28%)", flush=True)
        cand_by_cls[cls_idx] = seq_ok
        for r in seq_ok:
            used_pdbs.add(r["pdb_id"])

    all_new_cands = [r for sub in cand_by_cls for r in sub]
    print(f"\n[Download] Ensuring {len(all_new_cands)} size-matched .pdb.gz files in local cache (20 threads)...", flush=True)
    t_dl = time.time()
    with concurrent.futures.ThreadPoolExecutor(max_workers=20) as ex:
        dl_res = list(ex.map(download_pdb_gz, [r["pdb_id"] for r in all_new_cands]))
    print(f"  Download complete: {sum(1 for x in dl_res if x is not None)}/{len(all_new_cands)} cached ({time.time()-t_dl:.1f}s)", flush=True)

    print("[Featurize] Extracting pure-physics 527D (ZERO resNames, ZERO HETATMs) in 8 processes...", flush=True)
    t_fe = time.time()
    tasks_base = [(i, r["pdb_id"], r["auth_chain"], r["seq_len"]) for i, r in enumerate(cal0_recs + test_recs)]
    tasks_new = [(i, r["pdb_id"], r["auth_chain"], r["seq_len"]) for i, r in enumerate(all_new_cands)]
    with concurrent.futures.ProcessPoolExecutor(max_workers=8) as ex:
        res_base = list(ex.map(_featurize_worker, tasks_base))
        res_new = list(ex.map(_featurize_worker, tasks_new))

    base_map = {x[0]: x for x in res_base if x is not None}
    assert len(base_map) == 320
    new_map = {x[0]: x for x in res_new if x is not None}
    print(f"  Featurized 320 baseline + {len(new_map)}/{len(all_new_cands)} new candidates ({time.time()-t_fe:.1f}s)", flush=True)

    valid_new_by_cls: list[list[tuple[dict, tuple]]] = [[] for _ in range(4)]
    for i, r in enumerate(all_new_cands):
        if i not in new_map:
            continue
        _, f_bb, f_ph, f_el, f_bk, n_ca, psha = new_map[i]
        r["n_ca"] = n_ca
        r["pdb_gz_sha256"] = psha
        valid_new_by_cls[r["func_idx"]].append((r, (f_bb, f_ph, f_el, f_bk)))

    for c in range(4):
        lens_c = [x[0]["seq_len"] for x in valid_new_by_cls[c]]
        med_c = float(np.median(lens_c)) if lens_c else 0.0
        print(
            f"  Class {c} ({NARROW_FUNC_CLASSES[c][0]:22s}): 40 baseline + {len(valid_new_by_cls[c])} valid new = {40 + len(valid_new_by_cls[c])} (new med={med_c:.1f} aa)",
            flush=True,
        )

    n_per_cls = min(TARGET_PER_CLASS, min(40 + len(valid_new_by_cls[c]) for c in range(4)))
    n_new_per_cls = n_per_cls - 40
    print(f"\n[Lock Size-Matched Pool] EXACT 4-WAY BALANCED CAL = {n_per_cls}/class ({4 * n_per_cls} total; {4*n_per_cls/160:.1f}x baseline!)", flush=True)

    # Interleave strictly balanced rounds of 4: Round 0..39 = EXACT CAL0 (160), Round 40..n_per_cls-1 = new!
    cal_final_recs: list[dict] = []
    cal_bb_list, cal_ph_list, cal_el_list, cal_bk_list = [], [], [], []
    cal0_by_cls_idx: list[list[int]] = [[i for i, r in enumerate(cal0_recs) if r["func_idx"] == c] for c in range(4)]

    for k in range(40):
        for c in range(4):
            bi = cal0_by_cls_idx[c][k]
            _, f_bb, f_ph, f_el, f_bk, _, _ = base_map[bi]
            cal_final_recs.append(cal0_recs[bi])
            cal_bb_list.append(f_bb)
            cal_ph_list.append(f_ph)
            cal_el_list.append(f_el)
            cal_bk_list.append(f_bk)

    # For classes that have MORE valid new candidates than n_new_per_cls, perform greedy CAL0-quantile
    # length matching (using ONLY CAL0's distribution — zero TEST peeking!) while keeping high diversity!
    for c in range(4):
        items_c = valid_new_by_cls[c]
        if len(items_c) > n_new_per_cls:
            # Target 5 equal-count length bins from CAL0 global [65..310] distribution (~180 aa)
            edges = np.quantile([r["seq_len"] for r in cal0_recs], [0.0, 0.2, 0.4, 0.6, 0.8, 1.0])
            edges[0], edges[-1] = LEN_MIN - 1, LEN_MAX + 1
            bins: list[list[tuple[dict, tuple]]] = [[] for _ in range(5)]
            for it in items_c:
                b_idx = int(np.clip(np.searchsorted(edges[1:-1], it[0]["seq_len"]), 0, 4))
                bins[b_idx].append(it)
            picked: list[tuple[dict, tuple]] = []
            pos = [0] * 5
            while len(picked) < n_new_per_cls:
                progressed = False
                for b_idx in range(5):
                    if pos[b_idx] < len(bins[b_idx]) and len(picked) < n_new_per_cls:
                        picked.append(bins[b_idx][pos[b_idx]])
                        pos[b_idx] += 1
                        progressed = True
                if not progressed:
                    break
            valid_new_by_cls[c] = picked

    for k in range(n_new_per_cls):
        for c in range(4):
            rec, (f_bb, f_ph, f_el, f_bk) = valid_new_by_cls[c][k]
            cal_final_recs.append(rec)
            cal_bb_list.append(f_bb)
            cal_ph_list.append(f_ph)
            cal_el_list.append(f_el)
            cal_bk_list.append(f_bk)

    test_bb_list, test_ph_list, test_el_list, test_bk_list = [], [], [], []
    for ti in range(160):
        _, f_bb, f_ph, f_el, f_bk, _, _ = base_map[160 + ti]
        test_bb_list.append(f_bb)
        test_ph_list.append(f_ph)
        test_el_list.append(f_el)
        test_bk_list.append(f_bk)

    # Mandatory SE(3) invariance verification on 8 newly mined structures!
    rng = np.random.default_rng(SEED + 5)
    max_se3_new = 0.0
    for rec in cal_final_recs[160:168]:
        coords, elems, is_bb, ca_coords, res_idx = parse_heavy_atoms_no_resname(rec["pdb_id"], rec["auth_chain"])
        p0, _ = featurize_physfield_3d(coords, elems, is_bb, ca_coords, res_idx)
        b0 = featurize_ca_plus_cleft(ca_coords)
        M = rng.standard_normal((3, 3))
        Q, _ = np.linalg.qr(M)
        if np.linalg.det(Q) < 0:
            Q[:, 0] *= -1.0
        t = rng.uniform(-50.0, 50.0, size=(1, 3))
        p1, _ = featurize_physfield_3d(coords @ Q.T + t, elems, is_bb, ca_coords @ Q.T + t, res_idx)
        b1 = featurize_ca_plus_cleft(ca_coords @ Q.T + t)
        max_se3_new = max(max_se3_new, float(np.max(np.abs(p0 - p1))), float(np.max(np.abs(b0 - b1))))
    assert max_se3_new < 1e-10, f"SE(3) violated: {max_se3_new}"

    new_only = cal_final_recs[160:]
    cal_all_lens = [r["seq_len"] for r in cal_final_recs]
    cal_new_lens = [r["seq_len"] for r in new_only]
    test_lens = [r["seq_len"] for r in test_recs]
    per_cls_cal_med = [float(np.median([r["seq_len"] for r in cal_final_recs if r["func_idx"] == c])) for c in range(4)]
    per_cls_new_med = [float(np.median([r["seq_len"] for r in new_only if r["func_idx"] == c])) for c in range(4)]
    per_cls_test_med = [float(np.median([r["seq_len"] for r in test_recs if r["func_idx"] == c])) for c in range(4)]

    tiers: dict[str, int] = {}
    methods: dict[str, int] = {}
    for r in cal_final_recs:
        tiers[r["source_tier"]] = tiers.get(r["source_tier"], 0) + 1
        m_str = r.get("exp_method", "UNKNOWN")
        methods[m_str] = methods.get(m_str, 0) + 1

    seal_audit = {
        "n_cal_total": len(cal_final_recs),
        "n_cal_per_class": n_per_cls,
        "n_test_locked": len(test_recs),
        "scale_factor_vs_p03": float(len(cal_final_recs) / 160.0),
        "len_window": [LEN_MIN, LEN_MAX],
        "cal_all_len_median": float(np.median(cal_all_lens)),
        "cal_new_len_median": float(np.median(cal_new_lens)),
        "test_len_median": float(np.median(test_lens)),
        "per_class_cal_len_median": per_cls_cal_med,
        "per_class_new_len_median": per_cls_new_med,
        "per_class_test_len_median": per_cls_test_med,
        "shared_pdb_ids_cal_test": len({r["pdb_id"] for r in cal_final_recs} & test_pdb_ids),
        "unseen_sf_exclusion_tokens": len(unseen_excl_tokens),
        "new_cal_max_seq_id_to_test": float(max((r.get("max_seq_id_to_test", 0.0) for r in new_only), default=0.0)),
        "new_cal_pairs_ge_28pct_to_test": int(sum(1 for r in new_only if r.get("max_seq_id_to_test", 0.0) >= 0.28)),
        "unique_cal_superfamilies": len({r["superfamily_id"] for r in cal_final_recs if r["superfamily_id"] != "unknown"}),
        "source_tier_counts": tiers,
        "exp_method_counts": methods,
        "se3_max_abs_err_new_pdbs": float(max_se3_new),
        "resname_invariance_exact": 0.0,
        "hetatm_atoms_used": 0,
    }
    assert seal_audit["shared_pdb_ids_cal_test"] == 0
    assert seal_audit["new_cal_pairs_ge_28pct_to_test"] == 0
    print(
        f"[Size-Match Audit] CAL_ALL med={seal_audit['cal_all_len_median']:.1f} {per_cls_cal_med} | "
        f"CAL_NEW med={seal_audit['cal_new_len_median']:.1f} {per_cls_new_med} | "
        f"TEST med={seal_audit['test_len_median']:.1f} {per_cls_test_med}",
        flush=True,
    )
    print(
        f"[Verify] SE(3) max_err={max_se3_new:.2e} | unique_SFs={seal_audit['unique_cal_superfamilies']} | "
        f"tiers={tiers} | methods={methods}",
        flush=True,
    )

    np.savez_compressed(
        feat_path,
        X_bb_cal=np.stack(cal_bb_list, axis=0).astype(np.float32),
        X_ph_cal=np.stack(cal_ph_list, axis=0).astype(np.float32),
        X_el_cal=np.stack(cal_el_list, axis=0).astype(np.float32),
        X_bk_cal=np.stack(cal_bk_list, axis=0).astype(np.float32),
        X_aa_cal=np.stack([featurize_aacomp20d(r["seq"]) for r in cal_final_recs], axis=0).astype(np.float32),
        y_cal=np.array([r["func_idx"] for r in cal_final_recs], dtype=np.int32),
        X_bb_test=np.stack(test_bb_list, axis=0).astype(np.float32),
        X_ph_test=np.stack(test_ph_list, axis=0).astype(np.float32),
        X_el_test=np.stack(test_el_list, axis=0).astype(np.float32),
        X_bk_test=np.stack(test_bk_list, axis=0).astype(np.float32),
        X_aa_test=np.stack([featurize_aacomp20d(r["seq"]) for r in test_recs], axis=0).astype(np.float32),
        y_test=np.array([r["func_idx"] for r in test_recs], dtype=np.int32),
    )
    meta_path.write_text(json.dumps({"cal_records": cal_final_recs, "test_records": test_recs, "seal_audit": seal_audit}, indent=2))
    return cal_final_recs, test_recs, seal_audit


def run_sizematched_scaling_curve(cal_recs: list[dict], test_recs: list[dict], seal_audit: dict) -> None:
    t0 = time.time()
    raw = dict(np.load(OUT_DIR / "sizematched_raw_features.npz"))
    X_bb_c_full = raw["X_bb_cal"].astype(np.float64)
    X_ph_c_full = raw["X_ph_cal"].astype(np.float64)
    X_el_c_full = raw["X_el_cal"].astype(np.float64)
    X_bk_c_full = raw["X_bk_cal"].astype(np.float64)
    X_aa_c_full = raw["X_aa_cal"].astype(np.float64)
    y_cal_full = raw["y_cal"].astype(int)

    X_bb_t = raw["X_bb_test"].astype(np.float64)
    X_ph_t = raw["X_ph_test"].astype(np.float64)
    X_el_t = raw["X_el_test"].astype(np.float64)
    X_bk_t = raw["X_bk_test"].astype(np.float64)
    X_aa_t = raw["X_aa_test"].astype(np.float64)
    y_test = raw["y_test"].astype(int)
    test_regimes = [r["test_regime"] for r in test_recs]

    n_max = len(y_cal_full)
    scale_points = [n for n in (160, 320, 480, 640, 800, 1000, 1200) if n < n_max]
    scale_points.append(n_max)
    print(f"\n=== SIZE-MATCHED ([65..310 aa], NARROW-GO) SCALING CURVE ON LOCKED TEST160: N_cal = {scale_points} ===", flush=True)

    scaling_curve = {}
    small160_bundle = {}
    final_bundle = {}

    for n_cal in scale_points:
        t_s = time.time()
        yc = y_cal_full[:n_cal]
        Xbb_c, Xbb_te = standardize_unit(X_bb_c_full[:n_cal], X_bb_t)
        Xph_c, Xph_te = standardize_unit(X_ph_c_full[:n_cal], X_ph_t)
        Xel_c, Xel_te = standardize_unit(X_el_c_full[:n_cal], X_el_t)
        Xbk_c, Xbk_te = standardize_unit(X_bk_c_full[:n_cal], X_bk_t)
        Xaa_c, Xaa_te = standardize_unit(X_aa_c_full[:n_cal], X_aa_t)

        Xuni_c = np.concatenate([Xbb_c, Xph_c], axis=1)
        Xuni_te = np.concatenate([Xbb_te, Xph_te], axis=1)
        Xuni_c /= np.maximum(np.linalg.norm(Xuni_c, axis=1, keepdims=True), 1e-12)
        Xuni_te /= np.maximum(np.linalg.norm(Xuni_te, axis=1, keepdims=True), 1e-12)

        dim_s = 64 if n_cal <= 200 else 128
        k_s = 35
        lam_r = 1.0 if n_cal <= 200 else 3.0

        _, sig_un_med = build_sparse_cosine_rbf(Xuni_c, k=k_s)
        W_un_c, sig_un = build_sparse_cosine_rbf(Xuni_c, k=k_s, sigma=0.75 * sig_un_med)
        W_un_tc, _ = build_sparse_cosine_rbf(Xuni_te, Xuni_c, k=k_s, sigma=sig_un)
        sph_un = settle_coherence_capital_sphere_scaled(W_un_c, W_un_tc, dim=dim_s, n_workers=8)

        _, sig_bb_med = build_sparse_cosine_rbf(Xbb_c, k=k_s)
        W_bb_c, sig_bb = build_sparse_cosine_rbf(Xbb_c, k=k_s, sigma=0.75 * sig_bb_med)
        W_bb_tc, _ = build_sparse_cosine_rbf(Xbb_te, Xbb_c, k=k_s, sigma=sig_bb)
        sph_bb = settle_coherence_capital_sphere_scaled(W_bb_c, W_bb_tc, dim=dim_s // 2, n_workers=8)

        _, sig_ph_med = build_sparse_cosine_rbf(Xph_c, k=k_s)
        W_ph_c, sig_ph = build_sparse_cosine_rbf(Xph_c, k=k_s, sigma=0.75 * sig_ph_med)
        W_ph_tc, _ = build_sparse_cosine_rbf(Xph_te, Xph_c, k=k_s, sigma=sig_ph)
        sph_ph = settle_coherence_capital_sphere_scaled(W_ph_c, W_ph_tc, dim=dim_s // 2, n_workers=8)

        def _dual(Za, Zb):
            Z = np.concatenate([Za, Zb], axis=1)
            return Z / np.maximum(np.linalg.norm(Z, axis=1, keepdims=True), 1e-12)

        Z_dual_c_live, Z_dual_t_live = _dual(sph_bb["Z_cal_live"], sph_ph["Z_cal_live"]), _dual(sph_bb["Z_test_live"], sph_ph["Z_test_live"])
        Z_dual_c_set, Z_dual_t_set = _dual(sph_bb["Z_cal_settled"], sph_ph["Z_cal_settled"]), _dual(sph_bb["Z_test_settled"], sph_ph["Z_test_settled"])
        Z_dual_c_stat, Z_dual_t_stat = _dual(sph_bb["Z_cal_static"], sph_ph["Z_cal_static"]), _dual(sph_bb["Z_test_static"], sph_ph["Z_test_static"])

        rng = np.random.default_rng(SEED + n_cal)
        perm = rng.permutation(n_cal)

        arms_eval = {
            "unified3d_raw": eval_probes_extended(Xuni_c, yc, Xuni_te, y_test, test_regimes, lam=lam_r),
            "unified3d_settled": eval_probes_extended(sph_un["Z_cal_settled"], yc, sph_un["Z_test_settled"], y_test, test_regimes, lam=lam_r),
            "unified3d_live": eval_probes_extended(sph_un["Z_cal_live"], yc, sph_un["Z_test_live"], y_test, test_regimes, lam=lam_r),
            "unified3d_static": eval_probes_extended(sph_un["Z_cal_static"], yc, sph_un["Z_test_static"], y_test, test_regimes, lam=lam_r),
            "dual_sphere_settled": eval_probes_extended(Z_dual_c_set, yc, Z_dual_t_set, y_test, test_regimes, lam=lam_r),
            "dual_sphere_live": eval_probes_extended(Z_dual_c_live, yc, Z_dual_t_live, y_test, test_regimes, lam=lam_r),
            "dual_sphere_static": eval_probes_extended(Z_dual_c_stat, yc, Z_dual_t_stat, y_test, test_regimes, lam=lam_r),
            "backbone_only_raw": eval_probes_extended(Xbb_c, yc, Xbb_te, y_test, test_regimes, lam=lam_r),
            "physfield3d_only_raw": eval_probes_extended(Xph_c, yc, Xph_te, y_test, test_regimes, lam=lam_r),
            "elem_comp_5d": eval_probes_extended(Xel_c, yc, Xel_te, y_test, test_regimes, lam=lam_r),
            "bulk4d_control": eval_probes_extended(Xbk_c, yc, Xbk_te, y_test, test_regimes, lam=lam_r),
            "aacomp20d_seq_only": eval_probes_extended(Xaa_c, yc, Xaa_te, y_test, test_regimes, lam=lam_r),
            "shuffled_labels": eval_probes_extended(sph_un["Z_cal_live"], yc[perm], sph_un["Z_test_live"], y_test, test_regimes, lam=lam_r),
        }

        scaling_curve[str(n_cal)] = {
            "n_cal": n_cal,
            "dim_sphere": dim_s,
            "k_knn": k_s,
            "ridge_lam": lam_r,
            "unified_sphere_stats": {k: v for k, v in sph_un.items() if not isinstance(v, np.ndarray)},
            "arms": arms_eval,
            "elapsed_sec": float(time.time() - t_s),
        }

        print(
            f"\n[N_cal = {n_cal:4d} | dim={dim_s:3d} | PR={sph_un['pr_final']:5.1f} | "
            f"Cap {sph_un['capital_init']:.2f}->{sph_un['capital_final']:.2f} (mono={sph_un['capital_monotone']}) | "
            f"CLR_mot={sph_un['test_clr_rel_motion']:.3f} | {time.time()-t_s:.1f}s]",
            flush=True,
        )
        for ak in (
            "unified3d_raw", "unified3d_settled", "unified3d_live", "unified3d_static",
            "dual_sphere_settled", "dual_sphere_live", "backbone_only_raw",
            "physfield3d_only_raw", "elem_comp_5d", "bulk4d_control", "aacomp20d_seq_only", "shuffled_labels",
        ):
            r = arms_eval[ak]
            pc = "/".join(f"{100*x:.0f}" for x in r["ridge_per_class"])
            print(
                f"  {ak:21s} | Ridge All={100*r['ridge_4way']:5.1f}% [{pc}] Rem40={100*r['ridge_remote_homolog_lt28']:5.1f}% Uns120={100*r['ridge_unseen_superfamily']:5.1f}% | "
                f"NW15 All={100*r['nw15_4way']:4.1f}% Rem40={100*r['nw15_remhom']:4.1f}% Uns120={100*r['nw15_unseensf']:4.1f}%",
                flush=True,
            )

        if n_cal == 160:
            small160_bundle = {
                "y_cal_160": yc.astype(np.int32),
                "Xuni_cal_160": Xuni_c.astype(np.float32),
                "Xuni_test_160": Xuni_te.astype(np.float32),
                "Xbb_cal_160": Xbb_c.astype(np.float32),
                "Xbb_test_160": Xbb_te.astype(np.float32),
                "Z_un_cal_set_160": sph_un["Z_cal_settled"].astype(np.float32),
                "Z_un_test_set_160": sph_un["Z_test_settled"].astype(np.float32),
                "Z_un_cal_live_160": sph_un["Z_cal_live"].astype(np.float32),
                "Z_un_test_live_160": sph_un["Z_test_live"].astype(np.float32),
            }
        if n_cal == n_max:
            final_bundle = {
                "y_cal": yc.astype(np.int32),
                "y_test": y_test.astype(np.int32),
                "Xuni_cal": Xuni_c.astype(np.float32),
                "Xuni_test": Xuni_te.astype(np.float32),
                "Xbb_cal": Xbb_c.astype(np.float32),
                "Xbb_test": Xbb_te.astype(np.float32),
                "Xph_cal": Xph_c.astype(np.float32),
                "Xph_test": Xph_te.astype(np.float32),
                "Xel_cal": Xel_c.astype(np.float32),
                "Xel_test": Xel_te.astype(np.float32),
                "Xbk_cal": Xbk_c.astype(np.float32),
                "Xbk_test": Xbk_te.astype(np.float32),
                "Xaa_cal": Xaa_c.astype(np.float32),
                "Xaa_test": Xaa_te.astype(np.float32),
                "Z_un_cal_live": sph_un["Z_cal_live"].astype(np.float32),
                "Z_un_test_live": sph_un["Z_test_live"].astype(np.float32),
                "Z_un_cal_set": sph_un["Z_cal_settled"].astype(np.float32),
                "Z_un_test_set": sph_un["Z_test_settled"].astype(np.float32),
                "Z_un_cal_stat": sph_un["Z_cal_static"].astype(np.float32),
                "Z_un_test_stat": sph_un["Z_test_static"].astype(np.float32),
                "Z_dual_cal_live": Z_dual_c_live.astype(np.float32),
                "Z_dual_test_live": Z_dual_t_live.astype(np.float32),
                "Z_dual_cal_set": Z_dual_c_set.astype(np.float32),
                "Z_dual_test_set": Z_dual_t_set.astype(np.float32),
                "Z_dual_cal_stat": Z_dual_c_stat.astype(np.float32),
                "Z_dual_test_stat": Z_dual_t_stat.astype(np.float32),
            }

    np.savez_compressed(OUT_DIR / "sizematched_physfield_bundle.npz", **small160_bundle, **final_bundle)
    summary = {
        "experiment": "PROT-P05 Stage 1 — Size-Matched ([65..310 aa]) & Narrow-GO Scaled Calibration Pool + Living-Lattice Scaling Curve",
        "epistemic_tier": "PRELIMINARY / EXPLORATORY",
        "seed": SEED,
        "seal_audit": seal_audit,
        "scale_points": scale_points,
        "scaling_curve": scaling_curve,
        "elapsed_sec": float(time.time() - t0),
    }
    (OUT_DIR / "stage1_sizematched_summary.json").write_text(json.dumps(summary, indent=2))
    print(f"\n[Done] PROT-P05 Stage 1 saved ({time.time()-t0:.1f}s)", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--rebuild", action="store_true")
    args = ap.parse_args()
    cal_recs, test_recs, seal_audit = mine_sizematched_pool(force_rebuild=args.rebuild)
    run_sizematched_scaling_curve(cal_recs, test_recs, seal_audit)


if __name__ == "__main__":
    main()
