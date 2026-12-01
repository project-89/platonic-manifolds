#!/usr/bin/env python3
"""
E6 v4 Step 1: Fetch Wikipedia + Wikidata symbolic/co-occurrence data for the
1,776 BRAND-NEW, SUBJECT-DISJOINT CounterFact candidates (zero overlap with all 7,062
items in clean_dataset.json) and enforce strict SUBJECT + WIKIDATA QID DISJOINTNESS
from all 2,108 legacy E6 entities!

Reuses the existing cache cleanly without modifying any legacy cache files.
Saves fresh data to cache/v4_fresh_wikipedia_raw.json, cache/v4_fresh_wikidata_raw.json,
cache/v4_fresh_value_labels.json, and cache/v4_fresh_disjoint_items.json.
"""
from __future__ import annotations

import json
import os
import sys
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
import fetch_world_coupling_graph as fwg


def main() -> None:
    cache = ROOT / "cache"
    fresh_cands: List[Dict[str, Any]] = json.load(open(cache / "fresh_counterfact_candidates.json"))
    legacy_wiki = json.load(open(cache / "wikipedia_raw.json"))
    legacy_val_labels = json.load(open(cache / "wikidata_value_labels.json"))
    legacy_qids = {v.get("qid") for v in legacy_wiki.values() if v.get("qid")}
    legacy_subjs = {s.strip().lower() for s in legacy_wiki.keys()}

    wiki_path = cache / "v4_fresh_wikipedia_raw.json"
    wd_path = cache / "v4_fresh_wikidata_raw.json"
    vl_path = cache / "v4_fresh_value_labels.json"
    disjoint_path = cache / "v4_fresh_disjoint_items.json"

    subjects = [x["subject"] for x in fresh_cands]
    print(f"Fresh CounterFact candidates: {len(fresh_cands)} (legacy QIDs to exclude: {len(legacy_qids)})", flush=True)

    # 1. Fetch Wikipedia extracts/categories/links + QIDs
    wiki_data: Dict[str, Any] = json.load(open(wiki_path)) if wiki_path.exists() else {}
    missing_w = [s for s in sorted(set(subjects)) if s not in wiki_data]
    if missing_w:
        print(f"Fetching Wikipedia for {len(missing_w)} fresh subjects...", flush=True)
        for start in range(0, len(missing_w), 100):
            batch = missing_w[start : start + 100]
            res = fwg.fetch_wikipedia_batch(batch)
            wiki_data.update(res)
            tmp = str(wiki_path) + ".tmp"
            with open(tmp, "w") as f:
                json.dump(wiki_data, f)
            os.replace(tmp, wiki_path)
            n_f = sum(1 for v in wiki_data.values() if v.get("found"))
            print(f"  [fresh wiki] {min(start+100, len(missing_w))}/{len(missing_w)} (found={n_f}/{len(wiki_data)})", flush=True)

    # 2. Enforce strict Subject AND Wikidata QID disjointness!
    disjoint_items: List[Dict[str, Any]] = []
    seen_qids = set(legacy_qids)
    dropped_qid_dup = 0
    for it in fresh_cands:
        s = it["subject"]
        if s.strip().lower() in legacy_subjs:
            continue
        wrec = wiki_data.get(s, {})
        qid = wrec.get("qid")
        if qid and qid in seen_qids:
            dropped_qid_dup += 1
            continue
        if qid:
            seen_qids.add(qid)
        it2 = dict(it)
        it2["qid"] = qid
        it2["fresh_id"] = len(disjoint_items)
        disjoint_items.append(it2)

    with open(disjoint_path, "w") as f:
        json.dump(disjoint_items, f)
    print(
        f"Strict Subject+QID Disjoint fresh items: {len(disjoint_items)} "
        f"(dropped {dropped_qid_dup} QID collisions with legacy/self)",
        flush=True,
    )

    # 3. Fetch Wikidata claims for fresh QIDs
    fresh_qids = [it["qid"] for it in disjoint_items if it.get("qid")]
    wd_data: Dict[str, Any] = json.load(open(wd_path)) if wd_path.exists() else {}
    missing_q = [q for q in sorted(set(fresh_qids)) if q not in wd_data]
    if missing_q:
        print(f"Fetching Wikidata claims for {len(missing_q)} fresh QIDs...", flush=True)
        res = fwg.fetch_wikidata_by_qids(missing_q)
        wd_data.update(res)
        tmp = str(wd_path) + ".tmp"
        with open(tmp, "w") as f:
            json.dump(wd_data, f)
        os.replace(tmp, wd_path)

    # 4. Fetch English labels for shared fresh value-QIDs not already in legacy_val_labels
    val_counts: Counter[str] = Counter()
    for ent in wd_data.values():
        for prop, vals in ent.get("claims", {}).items():
            for v in vals:
                if v.startswith("Q") and v[1:].isdigit():
                    val_counts[v] += 1
    need_lbls = [q for q, c in val_counts.items() if c >= 2 and q not in legacy_val_labels]
    val_labels: Dict[str, str] = json.load(open(vl_path)) if vl_path.exists() else {}
    missing_vl = [q for q in need_lbls if q not in val_labels]
    if missing_vl:
        print(f"Fetching English labels for {len(missing_vl)} new shared value-QIDs...", flush=True)
        res = fwg.fetch_wikidata_labels(missing_vl)
        val_labels.update(res)
        tmp = str(vl_path) + ".tmp"
        with open(tmp, "w") as f:
            json.dump(val_labels, f)
        os.replace(tmp, vl_path)

    found_w = sum(1 for it in disjoint_items if wiki_data.get(it["subject"], {}).get("found"))
    found_wd = sum(1 for it in disjoint_items if it.get("qid") in wd_data)
    print(
        f"=== E6 v4 FRESH WORLD DATA COMPLETE ===\n"
        f"  Disjoint items: {len(disjoint_items)}\n"
        f"  Wiki found:     {found_w}/{len(disjoint_items)} ({100*found_w/max(1,len(disjoint_items)):.1f}%)\n"
        f"  Wikidata found: {found_wd}/{len(disjoint_items)} ({100*found_wd/max(1,len(disjoint_items)):.1f}%)\n"
        f"  New val labels: {len(val_labels)}",
        flush=True,
    )


if __name__ == "__main__":
    main()
