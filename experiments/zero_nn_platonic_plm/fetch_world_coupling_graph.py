#!/usr/bin/env python3
"""
E6 Step 1: Fetch purely symbolic & textual world coupling data (ZERO neural networks)
for all CounterFact evaluation entities (train_shared, val_shared, test_shared, dark memories).

Sources (100% non-neural, public APIs, polite rate-limited batched requests):
  1. Wikidata Action API (`wbgetentities` by enwiki title): symbolic (property, value) claims.
  2. Wikipedia Action API (`query` extracts + categories + outgoing wikilinks).

Every raw response is cached cleanly on disk so all downstream manifold solvers
(strict redaction, LORFO edge holdout, Lohe ODE, Fenichel Laplacian, PLM torus)
are 100% deterministic and offline-reproducible.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Any, Dict, List

USER_AGENT = "Project89CoherenceLatticeResearch/1.0 (scientific non-commercial research; contact: research@project89.org)"


def http_get_json(url: str, retries: int = 4, timeout: int = 20) -> Dict[str, Any]:
    last_err: Exception | None = None
    for attempt in range(retries):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                return json.loads(resp.read().decode("utf-8"))
        except Exception as e:
            last_err = e
            wait = 1.5 * (2 ** attempt)
            print(f"  [retry {attempt+1}/{retries}] {e} (sleep {wait:.1f}s)", flush=True)
            time.sleep(wait)
    raise RuntimeError(f"Failed GET {url[:120]}: {last_err}")


def fetch_wikipedia_batch(titles: List[str]) -> Dict[str, Dict[str, Any]]:
    """Fetch lead extracts, categories, and up to 250 outgoing wikilinks per page for a batch of titles."""
    out: Dict[str, Dict[str, Any]] = {}
    # Step A: extracts + categories (batched up to 20 titles per MediaWiki extract limit)
    # Note: MediaWiki exlimit is 20 when exintro=1!
    for start in range(0, len(titles), 20):
        chunk = titles[start : start + 20]
        params = urllib.parse.urlencode(
            {
                "action": "query",
                "titles": "|".join(chunk),
                "prop": "extracts|categories|pageprops",
                "exintro": "1",
                "explaintext": "1",
                "exlimit": "max",
                "cllimit": "max",
                "clshow": "!hidden",
                "ppprop": "wikibase_item",
                "redirects": "1",
                "format": "json",
            }
        )
        data = http_get_json(f"https://en.wikipedia.org/w/api.php?{params}")
        q = data.get("query", {})
        # Build mapping original_title -> canonical_title
        norm_map = {n["from"]: n["to"] for n in q.get("normalized", [])}
        redir_map = {r["from"]: r["to"] for r in q.get("redirects", [])}
        pages_by_title: Dict[str, Dict[str, Any]] = {}
        for pid, p in q.get("pages", {}).items():
            if int(pid) < 0 or "missing" in p:
                continue
            pages_by_title[p["title"]] = p

        for orig in chunk:
            t = norm_map.get(orig, orig)
            seen = set()
            while t in redir_map and t not in seen:
                seen.add(t)
                t = redir_map[t]
            p = pages_by_title.get(t)
            if p is None:
                out[orig] = {
                    "found": False,
                    "canonical_title": None,
                    "qid": None,
                    "extract": "",
                    "categories": [],
                    "links": [],
                }
            else:
                cats = [c["title"].replace("Category:", "") for c in p.get("categories", [])]
                out[orig] = {
                    "found": True,
                    "canonical_title": p.get("title"),
                    "qid": p.get("pageprops", {}).get("wikibase_item"),
                    "extract": p.get("extract", ""),
                    "categories": cats,
                    "links": [],
                }
        time.sleep(0.08)

    # Step B: outgoing wikilinks (namespace 0) in batches of 20 canonical titles
    canon_to_origs: Dict[str, List[str]] = {}
    for orig, rec in out.items():
        if rec["found"] and rec["canonical_title"]:
            canon_to_origs.setdefault(rec["canonical_title"], []).append(orig)
    canon_titles = list(canon_to_origs.keys())
    for start in range(0, len(canon_titles), 20):
        chunk = canon_titles[start : start + 20]
        plcontinue = None
        pages_links: Dict[str, List[str]] = {t: [] for t in chunk}
        for _ in range(3):  # up to 3 continuations -> plenty of links without hammering API
            qdict = {
                "action": "query",
                "titles": "|".join(chunk),
                "prop": "links",
                "plnamespace": "0",
                "pllimit": "max",
                "format": "json",
            }
            if plcontinue:
                qdict["plcontinue"] = plcontinue
            data = http_get_json(f"https://en.wikipedia.org/w/api.php?{urllib.parse.urlencode(qdict)}")
            for pid, p in data.get("query", {}).get("pages", {}).items():
                title = p.get("title")
                if title in pages_links:
                    pages_links[title].extend([l["title"] for l in p.get("links", [])])
            plcontinue = data.get("continue", {}).get("plcontinue")
            if not plcontinue:
                break
            time.sleep(0.05)
        for ct, lks in pages_links.items():
            uniq = sorted(set(lks))
            for orig in canon_to_origs[ct]:
                out[orig]["links"] = uniq
        time.sleep(0.08)

    return out


def extract_claim_values(claims: Dict[str, Any]) -> Dict[str, List[str]]:
    """Extract compact symbolic claim targets (QIDs, years, strings) per Wikidata property."""
    parsed: Dict[str, List[str]] = {}
    for prop, stmts in claims.items():
        vals: List[str] = []
        for st in stmts:
            snak = st.get("mainsnak", {})
            dv = snak.get("datavalue")
            if not dv:
                continue
            dtype = dv.get("type")
            val = dv.get("value")
            if dtype == "wikibase-entityid" and isinstance(val, dict) and "id" in val:
                vals.append(val["id"])
            elif dtype == "time" and isinstance(val, dict) and "time" in val:
                # Bucket to decade for smooth structural coupling
                ts = str(val["time"])
                if len(ts) >= 5 and ts[0] in ("+", "-"):
                    yr = ts[1:5]
                    if yr.isdigit():
                        vals.append(f"DECADE:{(int(yr)//10)*10}")
            elif dtype == "monolingualtext" and isinstance(val, dict) and "text" in val:
                vals.append(f"TXT:{val['text']}")
        if vals:
            parsed[prop] = sorted(set(vals))
    return parsed


def fetch_wikidata_by_qids(qids: List[str]) -> Dict[str, Dict[str, Any]]:
    """Fetch symbolic Wikidata claims + English label/description in batches of 50 QIDs."""
    out: Dict[str, Dict[str, Any]] = {}
    uniq_qids = sorted(set(q for q in qids if q))
    for start in range(0, len(uniq_qids), 50):
        chunk = uniq_qids[start : start + 50]
        params = urllib.parse.urlencode(
            {
                "action": "wbgetentities",
                "ids": "|".join(chunk),
                "props": "claims|labels|descriptions",
                "languages": "en",
                "format": "json",
            }
        )
        data = http_get_json(f"https://www.wikidata.org/w/api.php?{params}")
        for qid, ent in data.get("entities", {}).items():
            if "missing" in ent:
                continue
            out[qid] = {
                "qid": qid,
                "label": ent.get("labels", {}).get("en", {}).get("value", ""),
                "description": ent.get("descriptions", {}).get("en", {}).get("value", ""),
                "claims": extract_claim_values(ent.get("claims", {})),
            }
        if (start // 50) % 10 == 0:
            print(f"  [wikidata] {min(start+50, len(uniq_qids))}/{len(uniq_qids)} QIDs", flush=True)
        time.sleep(0.08)
    return out


def fetch_wikidata_labels(qids: List[str]) -> Dict[str, str]:
    """Resolve English labels for value-QIDs so strict object-string redaction covers QIDs too."""
    labels: Dict[str, str] = {}
    uniq = sorted(set(qids))
    for start in range(0, len(uniq), 50):
        chunk = uniq[start : start + 50]
        params = urllib.parse.urlencode(
            {
                "action": "wbgetentities",
                "ids": "|".join(chunk),
                "props": "labels",
                "languages": "en",
                "format": "json",
            }
        )
        data = http_get_json(f"https://www.wikidata.org/w/api.php?{params}")
        for qid, ent in data.get("entities", {}).items():
            lbl = ent.get("labels", {}).get("en", {}).get("value")
            if lbl:
                labels[qid] = lbl
        time.sleep(0.06)
    return labels


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--dataset",
        default=str(
            Path(__file__).resolve().parent.parent
            / "platonic_centroid_causal/results/clean_dataset.json"
        ),
    )
    ap.add_argument(
        "--entity-ids",
        default=str(Path(__file__).resolve().parent / "e6_entity_ids.json"),
    )
    ap.add_argument(
        "--out-dir",
        default=str(Path(__file__).resolve().parent / "cache"),
    )
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    wiki_cache_path = out_dir / "wikipedia_raw.json"
    wd_cache_path = out_dir / "wikidata_raw.json"
    val_labels_path = out_dir / "wikidata_value_labels.json"

    ds = json.load(open(args.dataset))
    items = ds["items"]
    id_info = json.load(open(args.entity_ids))
    target_ids: List[int] = id_info["all_eval_ids"]
    subjects = [items[i]["subject"] for i in target_ids]
    print(f"Target E6 entities: {len(target_ids)} (unique subjects: {len(set(subjects))})", flush=True)

    # 1. Wikipedia fetch (resumable cache)
    wiki_data: Dict[str, Any] = json.load(open(wiki_cache_path)) if wiki_cache_path.exists() else {}
    missing_wiki = [s for s in sorted(set(subjects)) if s not in wiki_data]
    if missing_wiki:
        print(f"Fetching Wikipedia extracts/categories/links for {len(missing_wiki)} subjects...", flush=True)
        for start in range(0, len(missing_wiki), 100):
            batch = missing_wiki[start : start + 100]
            res = fetch_wikipedia_batch(batch)
            wiki_data.update(res)
            tmp = str(wiki_cache_path) + ".tmp"
            with open(tmp, "w") as f:
                json.dump(wiki_data, f)
            os.replace(tmp, wiki_cache_path)
            n_found = sum(1 for v in wiki_data.values() if v.get("found"))
            print(
                f"  [wiki] {min(start+100, len(missing_wiki))}/{len(missing_wiki)} done "
                f"(total found={n_found}/{len(wiki_data)})",
                flush=True,
            )
    else:
        print(f"Loaded cached Wikipedia data ({len(wiki_data)} entries).", flush=True)

    # 2. Resolve any missing QIDs via wbgetentities(sites=enwiki) fallback? Usually pageprops gives ~99% QIDs!
    qids = [wiki_data[s]["qid"] for s in subjects if s in wiki_data and wiki_data[s].get("qid")]
    print(f"Subjects with Wikipedia QIDs: {len(qids)}/{len(subjects)} ({100*len(qids)/len(subjects):.1f}%)", flush=True)

    # 3. Wikidata claims fetch (resumable cache)
    wd_data: Dict[str, Any] = json.load(open(wd_cache_path)) if wd_cache_path.exists() else {}
    missing_qids = [q for q in sorted(set(qids)) if q not in wd_data]
    if missing_qids:
        print(f"Fetching Wikidata symbolic claims for {len(missing_qids)} QIDs...", flush=True)
        res = fetch_wikidata_by_qids(missing_qids)
        wd_data.update(res)
        tmp = str(wd_cache_path) + ".tmp"
        with open(tmp, "w") as f:
            json.dump(wd_data, f)
        os.replace(tmp, wd_cache_path)
    else:
        print(f"Loaded cached Wikidata data ({len(wd_data)} QIDs).", flush=True)

    # 4. Resolve English labels for frequently shared value-QIDs (df >= 2) for airtight string redaction
    from collections import Counter

    val_counts: Counter[str] = Counter()
    for ent in wd_data.values():
        for prop, vals in ent.get("claims", {}).items():
            for v in vals:
                if v.startswith("Q") and v[1:].isdigit():
                    val_counts[v] += 1
    shared_val_qids = [q for q, c in val_counts.items() if c >= 2]
    val_labels: Dict[str, str] = json.load(open(val_labels_path)) if val_labels_path.exists() else {}
    missing_vl = [q for q in shared_val_qids if q not in val_labels]
    if missing_vl:
        print(f"Fetching English labels for {len(missing_vl)} shared value-QIDs (df>=2)...", flush=True)
        res = fetch_wikidata_labels(missing_vl)
        val_labels.update(res)
        tmp = str(val_labels_path) + ".tmp"
        with open(tmp, "w") as f:
            json.dump(val_labels, f)
        os.replace(tmp, val_labels_path)

    # Summary stats
    found_wiki = sum(1 for s in subjects if wiki_data.get(s, {}).get("found"))
    found_wd = sum(
        1 for s in subjects
        if wiki_data.get(s, {}).get("qid") in wd_data
    )
    avg_links = sum(len(wiki_data.get(s, {}).get("links", [])) for s in subjects) / max(1, len(subjects))
    avg_props = sum(
        len(wd_data.get(wiki_data.get(s, {}).get("qid") or "", {}).get("claims", {}))
        for s in subjects
    ) / max(1, len(subjects))
    print(
        f"=== E6 WORLD DATA COMPLETE ===\n"
        f"  Wikipedia found: {found_wiki}/{len(subjects)} ({100*found_wiki/len(subjects):.1f}%)\n"
        f"  Wikidata found:  {found_wd}/{len(subjects)} ({100*found_wd/len(subjects):.1f}%)\n"
        f"  Mean wikilinks/entity: {avg_links:.1f}\n"
        f"  Mean WD props/entity:  {avg_props:.1f}\n"
        f"  Shared value-QIDs labeled: {len(val_labels)}",
        flush=True,
    )


if __name__ == "__main__":
    main()
