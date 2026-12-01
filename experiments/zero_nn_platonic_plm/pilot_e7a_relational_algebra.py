#!/usr/bin/env python3
"""
Offline Pilot E7a: Relational Operator Algebra & Multi-Attribute Entity-Unique Feasibility
==========================================================================================
Zero GPU. Tests TWO core questions on our frozen E6 v4 fail-closed Z_math and cached 5-LLM activations:
  1. RELATIONAL OPERATOR COMMUTATION (Cross-Relation Analogy Transport):
     Can a country-shift operator delta(c1 -> c2) computed purely in Z_math on ONE relation
     (e.g. P17 places) be orthogonally rotated by R into Llama/Qwen/Gemma/Mistral/Falcon and
     predict the exact LLM shift on a DIFFERENT relation (e.g. P27 citizens / P495 orgs)?
  2. MULTI-ATTRIBUTE ENTITY-UNIQUE COHORT AUDIT (CounterFact + Wikidata):
     How many entities in counterfact_pinned.parquet & our cached Wikidata have >=2 independent
     factual attributes (so a single swapped vector can be queried on TWO independent prompts
     simultaneously — where class-quantized Z_quant MUST collapse!)?
"""
from __future__ import annotations

import json
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT.parent / "platonic_centroid_causal"))
import run_platonic_centroid_causal as study  # type: ignore


def l2_norm(X: np.ndarray) -> np.ndarray:
    return X / np.maximum(np.linalg.norm(X, axis=-1, keepdims=True), 1e-12)


def main() -> None:
    ds = json.load(open(ROOT / "cache/v4_unified_dataset.json"))
    items = ds["items"]
    n_tr, n_va, n_leg = ds["n_train"], ds["n_val"], ds["n_legacy_test"]
    znn = np.load(ROOT / "cache/zero_nn_manifolds_v4_frozen.npz")

    # Cached 5-LLM activations cover legacy 2,108 eval_ids; align exact indices for train(0..899), val(900..1140), legacy_test(1141..1528)
    act = np.load(ROOT / "cache/e6_canonical_activations.npz")
    eval_ids = act["eval_ids"].tolist()
    eid_to_pos = {eid: pos for pos, eid in enumerate(eval_ids)}
    leg_pos = [eid_to_pos[items[i]["legacy_id"]] for i in range(n_tr + n_va + n_leg)]

    llms = [
        ("llama3_8b", "H_llama3_8b_L7"),
        ("qwen25_7b", "H_qwen25_7b_L8"),
        ("gemma2_9b", "H_gemma2_9b_L12"),
        ("mistral_7b", "H_mistral_7b_L9"),
        ("falcon3_7b", "H_falcon3_7b_L6"),
    ]

    tr_idx = np.arange(0, n_tr)
    te_idx = np.arange(n_tr + n_va, n_tr + n_va + n_leg)

    print("=== 1. CROSS-RELATION RELATIONAL OPERATOR COMMUTATION (Z_math -> 5 LLMs) ===")
    # Inside D2_countries we have 3 DISJOINT entity-type relations sharing the SAME country objects:
    #   P17 (T2_place -> country), P27 (T1_person -> country), P495 (T3_org_product -> country)!
    # Fit country shift vectors delta(c1->c2) = mu(c2) - mu(c1) in Z_math using ONLY relation R_src (on train+test? No, strictly train!),
    # rotate them via train-fit Procrustes R into H_LLM, and measure cosine similarity against true LLM shifts on DISJOINT relation R_tgt (on held-out test+val)!
    for arm in ["Z_L3_fc_lohe_g20", "Z_L3_fc_nystrom_t05", "Z_L4_fc_wd_lohe_g10", "Z_L0_unred_lohe_g10", "Z_CTRL_name_lohe_g10", "Z_NULL_haar_random"]:
        Z_all = znn[arm][: n_tr + n_va + n_leg].astype(np.float64)
        cos_scores = []
        null_scores = []
        n_pairs_used = 0
        for m_name, h_key in llms:
            H_all = act[h_key][leg_pos].astype(np.float64)
            mp = study.fit_procrustes_map(Z_all[tr_idx], H_all[tr_idx], D=min(192, Z_all.shape[1]))
            # Map Z into centered H space (linear part ONLY: (Z - mu_A) @ V_A @ R.T @ V_B.T)
            Z_mapped = mp.transform(Z_all, mode="global_s")

            # Compute per-(relation, object) centroids strictly on train for source rels and on val+test for target rels!
            src_cents_Z: Dict[Tuple[str, str], np.ndarray] = {}
            tgt_cents_H: Dict[Tuple[str, str], np.ndarray] = {}
            val_te = list(range(n_tr, n_tr + n_va + n_leg))
            for rel in ("P17", "P27", "P495"):
                by_o_tr = defaultdict(list)
                for i in tr_idx:
                    if items[i]["relation_id"] == rel:
                        by_o_tr[items[i]["object"]].append(Z_mapped[i])
                for o, vs in by_o_tr.items():
                    if len(vs) >= 2:
                        src_cents_Z[(rel, o)] = np.mean(vs, axis=0)

                by_o_te = defaultdict(list)
                for i in val_te:
                    if items[i]["relation_id"] == rel:
                        by_o_te[items[i]["object"]].append(H_all[i])
                for o, vs in by_o_te.items():
                    if len(vs) >= 2:
                        tgt_cents_H[(rel, o)] = np.mean(vs, axis=0)

            # Cross-relation shift operator pairs: source rel != target rel, same (o1, o2) country pair!
            m_cos = []
            m_null = []
            rng = np.random.default_rng(42)
            for r_src in ("P17", "P27", "P495"):
                for r_tgt in ("P17", "P27", "P495"):
                    if r_src == r_tgt:
                        continue
                    shared_objs = sorted({o for (r, o) in src_cents_Z if r == r_src} & {o for (r, o) in tgt_cents_H if r == r_tgt})
                    if len(shared_objs) < 3:
                        continue
                    dZ_list, dH_list = [], []
                    for a_i in range(len(shared_objs)):
                        for b_i in range(a_i + 1, len(shared_objs)):
                            o1, o2 = shared_objs[a_i], shared_objs[b_i]
                            dZ = src_cents_Z[(r_src, o2)] - src_cents_Z[(r_src, o1)]
                            dH = tgt_cents_H[(r_tgt, o2)] - tgt_cents_H[(r_tgt, o1)]
                            dZ_list.append(dZ / max(np.linalg.norm(dZ), 1e-12))
                            dH_list.append(dH / max(np.linalg.norm(dH), 1e-12))
                    if dZ_list:
                        A = np.stack(dZ_list)
                        B = np.stack(dH_list)
                        m_cos.extend(np.sum(A * B, axis=1).tolist())
                        perm = rng.permutation(len(B))
                        m_null.extend(np.sum(A * B[perm], axis=1).tolist())
            n_pairs_used = len(m_cos)
            cos_scores.append(float(np.mean(m_cos)))
            null_scores.append(float(np.mean(m_null)))
        print(f"  {arm:24s} | cross-rel shift cos={np.mean(cos_scores):+.4f} (null={np.mean(null_scores):+.4f}) [n_ops={n_pairs_used}/model] per-LLM={[round(x,3) for x in cos_scores]}")

    # 2. Check multi-attribute entity inventory in our Wikidata cache (how many entities in fresh+legacy have >=2 independent facts!)
    print("\n=== 2. MULTI-ATTRIBUTE ENTITY-UNIQUE INVENTORY (FROM CACHED WIKIDATA + COUNTERFACT) ===")
    wd = dict(json.load(open(ROOT / "cache/wikidata_raw.json")))
    wd.update(json.load(open(ROOT / "cache/v4_fresh_wikidata_raw.json")))
    vl = dict(json.load(open(ROOT / "cache/wikidata_value_labels.json")))
    vl.update(json.load(open(ROOT / "cache/v4_fresh_value_labels.json")))
    wiki = dict(json.load(open(ROOT / "cache/wikipedia_raw.json")))
    wiki.update(json.load(open(ROOT / "cache/v4_fresh_wikipedia_raw.json")))

    # For T1_person entities in FRESH_DISJOINT, check how many simultaneously have >=2 of:
    #   P27 (citizenship), P19 (birthplace city), P103 (native language), P106 (occupation), P69 (educated at), P140 (religion), P108 (employer)
    props_check = ["P27", "P19", "P103", "P106", "P69", "P20"]
    multi_counts = Counter()
    combo_counts = Counter()
    unique_combo_n = 0
    combos_seen = Counter()
    fresh_items = [it for it in items if it["v4_split"] == "fresh_test"]
    for it in fresh_items:
        qid = it.get("qid") or wiki.get(it["subject"], {}).get("qid")
        claims = wd.get(qid, {}).get("claims", {}) if qid else {}
        avail = {}
        for p in props_check:
            vals = [vl.get(v, "") for v in claims.get(p, []) if vl.get(v, "")]
            if vals:
                avail[p] = vals[0]
        multi_counts[len(avail)] += 1
        if "P27" in avail and "P19" in avail:
            combo_counts["P27+P19"] += 1
        if "P27" in avail and "P106" in avail:
            combo_counts["P27+P106"] += 1
        if "P19" in avail and "P106" in avail:
            combo_counts["P19+P106"] += 1
        if "P103" in avail and "P106" in avail:
            combo_counts["P103+P106"] += 1
        if len(avail) >= 2:
            combos_seen[tuple(sorted(avail.items()))] += 1
    unique_combo_n = sum(1 for c in combos_seen.values() if c == 1)
    print("  Fresh entities by # simultaneous Wikidata facts (P27/P19/P103/P106/P69/P20):", dict(sorted(multi_counts.items())))
    print("  Key 2-attribute pairs in FRESH_DISJOINT:", dict(combo_counts))
    print(f"  Entities with UNIQUE multi-attribute tuple: {unique_combo_n}/{sum(combos_seen.values())}")

    # Also check 1-to-1 unique facts in CounterFact parquet (e.g., P36 capitals, P19 rare cities, P131, P264 record labels, P413 sports position, etc.)
    try:
        import pyarrow.parquet as pq
        tbl = pq.read_table(ROOT / "cache/counterfact_pinned.parquet")
        rids = tbl["requested_rewrite"].to_pylist()
        rel_c = Counter(r["relation_id"] for r in rids)
        subj_rels = defaultdict(set)
        for r in rids:
            subj_rels[r["subject"]].add(r["relation_id"])
        multi_cf = sum(1 for s, rs in subj_rels.items() if len(rs) >= 2)
        print(f"  CounterFact parquet total rows={len(rids)}, unique subjects={len(subj_rels)}, subjects with >=2 CF relations={multi_cf}")
        print("  Top 15 CF relations:", rel_c.most_common(15))
    except Exception as e:
        print("  (parquet check skipped:", e, ")")


if __name__ == "__main__":
    main()
