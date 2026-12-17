"""Append masked descriptions to the L5 screen before touching the article maps."""
import json
from pathlib import Path
import sys

from experiments.molecular_2d_matrix.prepare import clean,digest,save
from experiments.molecular_2d_matrix.graph import verify
from experiments.molecular_2d_multiview.prepare import mask,tidy,TIER
from .panel import L5


def lines(p):
    return [json.loads(s) for s in p.read_text().splitlines()]


def wikipedia(src):
    import re
    hashes = {}
    for name in ("fit","multi"):
        for r in lines(src/(name+".jsonl")):
            if r["batch"] not in hashes:
                hashes[r["batch"]] = digest(src/"raw"/r["batch"])
            if hashes[r["batch"]]!=r["sha256"]:
                raise ValueError("Response changed")
            lead = tidy(r["lead"])
            # Keep at most two introductory sentences. Remove the subject, title
            # and known aliases. Reject long/ambiguous openings and near copies.
            body = " ".join(re.split(r"(?<=[.!?])\s+(?=[A-Z])",lead)[:2])
            s = mask(r["definition"],body,r["page_title"],r["title"],r["label"])
            if not s:
                continue
            yield {k:r[k] for k in ("key","ik","smiles","scaffold","role","pageid","revid",
                 "url","chebi_id","chebi_url","sha256","batch")}|dict(chebi=s[0],wiki=s[1])


def main(lib,panel,wiki,out):
    stamp = clean()
    for path in (lib,panel):
        verify(path)
    if digest(lib/"manifest.json")!=digest(L5/"panel/manifest.json"):
        raise ValueError("L5 panel")
    out.mkdir()
    save(out/"lock.json",dict(tier=TIER,commit=stamp,l5=digest(lib/"manifest.json"),
         ncit=digest(panel/"manifest.json"),web={k:digest(wiki/k) for k in
           ("fit.jsonl","multi.jsonl","inventory.json")}))
    rows = list(wikipedia(wiki))
    prev = lines(panel/"pairs.jsonl")
    if {r["key"] for r in prev}&{r["key"] for r in rows}:
        raise ValueError("New panels overlap")
    with (out/"wiki.jsonl").open("x") as f:
        for r in rows:
            print(json.dumps(r,sort_keys=True),file=f)
    with (out/"queries.jsonl").open("x") as f:
        f.write((lib/"queries.jsonl").read_text())
        for group,other in ((prev,"ncit"),(rows,"wiki")):
            for r in group:
                for field in ("chebi",other):
                    print(json.dumps([r["key"],field,r[field]]),file=f)
    save(out/"setup.json",dict(tier=TIER,pre_run_bundle_sha256=digest(out/"lock.json"),ncit=len(prev),
         wikipedia={g:sum(r["role"]==g for r in rows) for g in ("fit","fresh_multi")}))
    save(out/"manifest.json",{p.name:digest(p) for p in sorted(out.iterdir())})


if __name__=="__main__":
    main(*map(Path,sys.argv[1:]))
