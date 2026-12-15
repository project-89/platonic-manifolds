"""Recompute results from the per-pair margins, preserving shared reference swaps."""
import argparse
import json
from pathlib import Path

import numpy as np
from rdkit import Chem, DataStructs

from experiments.molecular_2d_hydration_matched.report import describe, credit
from .measure import old, prev, ROUTES, WORDS, PERMS
from .panel import HERE, TIER, digest, save, panel, flatten, GROUPS
from .sources import old as origin, i5g, i5h


def restricted(groups):
    earlier = i5g()["rows"]+[r for group in i5h().values() for r in group]
    fps = [origin.components(Chem.MolFromSmiles(r["smiles"]))[-1] for r in earlier]
    peaks = [max(DataStructs.BulkTanimotoSimilarity(
             origin.components(Chem.MolFromSmiles(r["smiles"]))[-1],fps)) for r in flatten(groups)]
    # Two V rows >1 kcal/mol from a same-connectivity M value and one anhydride.
    flags = {"DXBHBZVCASKNBY","KRIOVPPHQSLHCZ","WFDIJRYMOXRFFG"}
    flagged = [r["ik14"] in flags for r in flatten(groups)]
    return np.array(peaks).reshape(-1,2).max(1),np.array(flagged).reshape(-1,2).any(1)


def average(scores):
    full = scores.mean(0)
    omissions = {k:scores[[k not in r for r in ROUTES]].mean(0) for k in WORDS}
    np.testing.assert_allclose(np.mean(list(omissions.values()),0),full,rtol=0,atol=1e-12)
    return full,omissions


def populations(groups,order):
    ids = np.repeat(GROUPS,[len(groups[k])//2 for k in GROUPS])
    peak,flagged = restricted(groups)
    primary = ids!=GROUPS[0]
    for key,mask in ([(k,ids==k) for k in GROUPS]+[
            ("indirect",primary),("distant",primary&(peak<.50)),("screened",primary&~flagged)]):
        ix = np.flatnonzero(mask)
        panels = np.unique(ids[ix])
        w = np.zeros(len(ix))
        for p in panels:
            inside = ids[ix]==p
            w[inside] = prev.weights(order[ix][inside])/len(panels)
        np.testing.assert_allclose([w.sum(),w@order[ix]],[1,0],atol=1e-12)
        yield key,ix,w


def outcome(scores,alt,w,order):
    margins,omissions = average(scores)
    result = describe(margins,w)
    result["omit"] = {k:describe(v,w) for k,v in omissions.items()}
    result["routes"] = {k:describe(v,w) for k,v in zip(ROUTES,scores)}
    result["strata"] = {}
    for k,sign in (("agrees",1),("reverses",-1),("ties",0)):
        use = order==sign
        if use.any():
            result["strata"][k] = describe(margins[:,use],w[use]/w[use].sum())
    means = alt.mean(0)@w
    result["rank_of_24"] = int((means>=means[0]-1e-10).sum())
    return result


def decision(panels,key):
    x = panels["indirect"]["arms"][key]
    gates = dict(gain=x["gain"]>0,accuracy=x["accuracy"]>.5+1e-10,tail=x["tail"]<=.05,
                 reversal=x["strata"]["reverses"]["gain"]>0,
                 sources=all(panels[p]["arms"][key]["gain"]>0 for p in GROUPS[1:]),
                 omissions=all(v["gain"]>0 for v in x["omit"].values()))
    verdict = "supported" if all(gates.values()) else "inconclusive" if gates["gain"] else "missed"
    return dict(verdict=verdict,gates=gates)


def summary(src):
    lock = json.loads((src/"lock.json").read_bytes())
    if digest(src/"pre.json")!=lock["pre_run_bundle_sha256"]:
        raise ValueError("Score seal")
    for key,sha in lock["files"].items():
        if digest(src/key)!=sha:
            raise ValueError(key)
    groups = panel()
    order = np.concatenate([prev.strata(groups[k]) for k in GROUPS])
    bands = np.array([r["band"] for r in i5g()["rows"][:2*old.N]+flatten(groups)]).reshape(-1,2)
    with np.load(src/"setup.npz") as z:
        for k,v in dict(order=order,bands=bands,routes=ROUTES,swaps=old.signs(),permutations=PERMS).items():
            np.testing.assert_array_equal(z[k],v)
        mass = z["mass"][0]
    samples = list(populations(groups,order))
    panels = {}
    for k,ix,w in samples:
        panels[k] = dict(n=len(ix),indices=ix.tolist(),weights=w.tolist(),mass=float(credit(mass[ix])@w),
                         logp=float(credit(order[ix])@w),logp_raw=float(credit(order[ix]).mean()),arms={})
    for arm,*_ in old.arms():
        with np.load(src/(arm+".npz")) as z:
            scores,alt = z["scores"],z["assignments"]
        if (scores.shape!=(12,1000 if arm in old.MAIN else 200,len(order)) or
                alt.shape!=(12,24,len(order)) or not np.isfinite(scores).all() or not np.isfinite(alt).all()):
            raise ValueError(arm)
        np.testing.assert_allclose(scores[:,0],alt[:,0],rtol=0,atol=1e-11)
        for k,ix,w in samples:
            panels[k]["arms"][arm] = outcome(scores[:,:,ix],alt[:,:,ix],w,order[ix])
    return dict(tier=TIER,seal=digest(src/"lock.json"),panels=panels,
                decisions={k:decision(panels,k) for k in old.MAIN})


if __name__=="__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("path",type=Path,nargs="?",default=HERE/"scores")
    cli.add_argument("--write",action="store_true")
    args = cli.parse_args()
    body = summary(args.path)
    out = args.path/"report.json"
    if args.write:
        if out.exists():
            raise FileExistsError(out)
        save(out,body)
    if out.read_text()!=json.dumps(body,sort_keys=True,allow_nan=False,indent=1)+"\n":
        raise ValueError("Recomputation changed")
    print(body["decisions"])
    for k,d in body["panels"].items():
        for model in old.MAIN:
            v = d["arms"][model]
            print(k,model,v["raw_credit"],d["n"],*(round(v[j],5) for j in ("accuracy","gain","tail")))
