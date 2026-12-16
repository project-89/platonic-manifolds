"""Select disjoint threads, exclude phrase overlaps and prepare the frozen molecular panels."""
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
import html
import json
from pathlib import Path
import re
import sys
from urllib.request import urlretrieve

import numpy as np
import pyarrow.parquet as pq
from tokenizers import Tokenizer

from experiments.molecular_2d_aspects import study as aspects
from experiments.molecular_2d_matrix.prepare import ROOT, SOURCES, clean, digest, save
from experiments.molecular_2d_subspace import study as panels

HERE = Path(__file__).parent
REV = "fe382c48856f4eae5d8402cd4aa9be55ee1e1ee0"
SITES = json.loads((HERE/"sources.json").read_text())
GENERAL = ("cooking", "history", "movies", "travel")
BUDGET = dict(chemistry=10000000, physics=10000000, organic=1000000,
              **dict.fromkeys(GENERAL, 2500000))
TIER = "PRELIMINARY / EXPLORATORY"
SEED = 891616
VOCAB = 50257


def fetch(raw):
    raw.mkdir(parents=True, exist_ok=True)
    for site, pin in SITES.items():
        file = raw/(site+".parquet")
        shards = 3 if site=="physics" else 1
        if not file.exists():
            urlretrieve(f"https://huggingface.co/datasets/HuggingFaceTB/stackexchange_2025_md/resolve/{REV}/"
                        f"{site}.stackexchange.com/train-00000-of-{shards:05}.parquet", file)
        if digest(file)!=pin:
            raise ValueError(site)


def molecular(base, sub, asp, out):
    texts = panels.validate(base, sub)
    with np.load(sub/"queries.npz") as q:
        ref,x,f,motion = panels.molecular(base,q,out)
        d = q["descriptors"]
    bounds = json.loads((base/"input/bounds.json").read_bytes())
    old = [json.loads(r)[2] for r in (base/"input/cohort.jsonl").read_text().splitlines()]
    refs = {t:old[bounds[t+"_train"][0]:bounds[t+"_train"][0]+4096] for t in ref}
    if digest(asp/"panel.jsonl")!=json.loads((aspects.HERE/"panel/manifest.json").read_bytes())["panel.jsonl"]:
        raise ValueError("Passage panel")
    rows = [json.loads(r) for r in (asp/"panel.jsonl").read_text().splitlines()]
    aspects.validate(rows)
    path = aspects.HERE/"raw/molecules.npz"
    if digest(path)!=json.loads((aspects.HERE/"raw/manifest.json").read_bytes())[path.name]:
        raise ValueError("Passage vectors")
    with np.load(path) as a:
        np.testing.assert_array_equal(a["cid"], [r["cid"] for r in rows])
        for split in ("fit","test"):
            np.testing.assert_array_equal(a[split], [i for i,r in enumerate(rows) if r["split"]==split])
        idx = np.r_[a["fit"],a["test"]]
        aux = {k:a[k][idx] for k in ("live","fixed")}
        desc = {t:[rows[i][t] for i in idx] for t in ("chebi","ncit")}
    np.savez(out/"physical.npz",live=x, fixed=f, desc=d, **{t:v[:4096] for t,v in ref.items()},
             paired=aux["live"], paired_fixed=aux["fixed"])
    data = dict(query=texts, **refs, **desc)
    save(out/"texts.json",data)
    return data, motion


def words(s):
    return re.findall(r"[a-z0-9]+",s.lower())


def windows(v,k):
    return zip(*(v[i:] for i in range(k)))


def blacklist(texts):
    deny = {}
    for s in texts:
        v = words(s)
        k = min(len(v),5)
        if k:
            deny.setdefault(k,set()).update(windows(v,k))
    return deny


def scrub(row):
    body = " ".join([row["Title"] or "",row["Body"] or ""]+
                    [r["Body"] or "" for r in row["Answers"] or []])
    return " ".join(re.sub(r"https?://\S+", " ", html.unescape(
        re.sub(r"<[^>]+>", " ", body))).split())


def extract(site, raw, out, tokenizer, deny):
    tok = Tokenizer.from_file(str(tokenizer))
    table = pq.ParquetFile(raw/(site+".parquet")).read(
        columns=["Id","Tags","Title","Body","Answers.list.element.Body"])
    order = np.random.default_rng(SEED+list(SITES).index(site)).permutation(len(table))
    stats = Counter()
    chosen = [site]+(["organic"] if site=="chemistry" else [])
    buckets = {(k,r):[] for k in chosen for r in "ab"}
    used, keep = Counter(), set()
    for start in range(0,len(table),512):
        batch = table.take(order[start:start+512]).to_pylist()
        queue = []
        for i,row in enumerate(batch):
            s = scrub(row)
            v = words(s)
            key = " ".join(v)
            if not key or key in keep:
                stats["empty_or_repeated"]+=1
                continue
            keep.add(key)
            if any(grams.intersection(windows(v,k)) for k,grams in deny.items()):
                stats["excluded"]+=1
                continue
            queue.append(("ab"[i%2],row["Id"],"<organic-chemistry>" in (row["Tags"] or ""),s))
        enc = tok.encode_batch([" "+r[-1] for r in queue],add_special_tokens=False)
        for (rep,idx,organic,_),obj in zip(queue,enc):
            ids = np.asarray(obj.ids,dtype=np.uint16)
            for k in chosen:
                if (k=="organic" and not organic) or not len(ids):
                    continue
                b = k,rep
                part = ids[:max(0,BUDGET[k]-used[b])]
                if len(part):
                    buckets[b].append((idx,part))
                    used[b]+=len(part)
        if all(used[b]==BUDGET[b[0]] for b in buckets):
            break
    stats["examined"]=min(start+512,len(table))
    for (k,r),items in buckets.items():
        if used[k,r]!=BUDGET[k]:
            raise ValueError((k,r,used[k,r]))
        idx,ids = zip(*items)
        np.savez(out/f"{k}_{r}.npz",thread=idx,token=np.concatenate(ids),end=np.cumsum(list(map(len,ids))))
        stats[k+"_"+r]=len(items)
    for k in chosen:
        if set(dict(buckets[k,"a"])) & set(dict(buckets[k,"b"])):
            raise ValueError("Shared thread")
    print(site,stats,flush=True)
    return stats


def main(raw, base, sub, asp, out):
    stamp = clean()
    fetch(raw)
    out.mkdir()
    save(out/"lock.json",dict(commit=stamp, sources=SITES, revision=REV, inputs=SOURCES,
          l3a=digest(sub/"manifest.json"), l3c=digest(asp/"manifest.json"), tier=TIER))
    data,motion = molecular(base,sub,asp,out)
    deny = blacklist(s for texts in data.values() for s in texts)
    print("Exclusion phrases", {k:len(g) for k,g in deny.items()},flush=True)
    with ProcessPoolExecutor(3) as pool:
        jobs = {s:pool.submit(extract,s,raw,out,base/"gpt2_tokenizer.json",deny) for s in SITES}
        report = {k:j.result() for k,j in jobs.items()}
    save(out/"setup.json",dict(tier=TIER,threads=report, live_motion=motion,
         pre_run_bundle_sha256=digest(out/"lock.json"),budget_per_draw=BUDGET))
    save(out/"manifest.json",{p.name:digest(p) for p in sorted(out.iterdir()) if p.suffix!=".so"})


if __name__=="__main__":
    main(*map(Path,sys.argv[1:]))
