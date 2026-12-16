"""Recover unscored direct hydration measurements without requiring a melting point."""
from collections import Counter, defaultdict
import json
from pathlib import Path
from statistics import median
import sys

from experiments.molecular_2d_hydration_balance import panel as prior
from experiments.molecular_2d_hydration_balance.panel import TIER, clean, digest, save, f

HERE = prior.HERE.with_name("molecular_2d_hydration_external")
SOURCES = ("sander_M","ufz_1")
NREF = 96


def group(items,seen):
    by_key = defaultdict(list)
    for r in items:
        if r["source"] not in SOURCES:
            raise ValueError("Indirect measurement")
        if r["ik14"] not in seen:
            by_key[r["ik14"]].append(r)
    rows = []
    for key,obs in sorted(by_key.items()):
        lo,hi = min(r["low"] for r in obs),max(r["high"] for r in obs)
        if (len({r["full"] for r in obs})!=1 or hi>=0 or hi-lo>1 or
                f.band(lo)!=f.band(hi)):
            continue
        dg = median(r["dg"] for r in obs)
        row = {k:obs[0][k] for k in ("ik14","full","smiles","heavy","mass","logp","scaffold")}
        source = "+".join(sorted({r["source"] for r in obs}))
        rows.append(dict(row,source=source,dg=dg,low=lo,high=hi,band=f.band(dg),
                         coarse=prior.last.band(dg,0)[0],observations=obs))
    return rows


def summarize(rows):
    return dict(n=len(rows),bands=Counter(str(r["coarse"]) for r in rows),
        source_band=Counter(r["source"]+"/"+str(r["coarse"]) for r in rows))


def exclusion():
    return f.i5g()["rows"][:NREF]+prior.last.panel()["rows"]+prior.panel()["rows"]


def check(rows):
    keys = [r["ik14"] for r in rows]
    refs = exclusion()
    if (len(keys)!=len(set(keys)) or set(keys).intersection(r["ik14"] for r in refs)
            or group([v for r in rows for v in r["observations"]],set())!=
            [{k:v for k,v in r.items() if k!="strict"} for r in rows]):
        raise ValueError("Panel mismatch")
    keep = [r["ik14"] for r in prior.last.exclude(rows,refs)]
    if not keep or keep!=[r["ik14"] for r in rows if r["strict"]]:
        raise ValueError("Structural screen")


def panel():
    src = HERE/"panel"
    if digest(src/"panel.json")!=json.loads((src/"lock.json").read_bytes())["panel"]:
        raise ValueError("Panel seal")
    rows = json.loads((src/"panel.json").read_bytes())["rows"]
    check(rows)
    return rows


def build(dest,*paths):
    stamp = clean()
    _,past,sets = prior.inventory(*paths)
    candidates = sets["direct"]
    seen = past | {r["ik14"] for r in prior.panel()["rows"]}
    rows = group(candidates,seen)
    keep = {r["ik14"] for r in prior.last.exclude(rows,exclusion())}
    for r in rows:
        r["strict"] = r["ik14"] in keep
    check(rows)
    broad,strict = summarize(rows),summarize([r for r in rows if r["strict"]])
    dest.mkdir()
    save(dest/"panel.json",dict(tier=TIER,rows=rows,history=len(seen),broad=broad,strict=strict,
        inventory=len({r["ik14"] for r in candidates}),previous=digest(prior.HERE/"panel/lock.json"),
        sources=dict(sander=f.henry.SHA,ufz=f.PDF,structure=f.PUBCHEM,registry=f.CHEM,free=f.old.SHA)))
    save(dest/"lock.json",dict(commit=stamp,tier=TIER,panel=digest(dest/"panel.json")))
    print(strict,broad)


if __name__=="__main__":
    build(*map(Path,sys.argv[1:]))
