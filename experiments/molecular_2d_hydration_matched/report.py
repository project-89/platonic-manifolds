"""Recompute I5H from archived pair margins. No independence assumption across pairs."""
import argparse
import json
from pathlib import Path

import numpy as np

from experiments.molecular_2d_hydration.report import credit
from .measure import (GROUPS, SCALES, HERE, TIER, components, digest, save, old, panel, strata,
                      sensitivity, weights)


def describe(scores,w):
    means = scores@w
    acc = credit(scores)@w
    return dict(margin=float(means[0]),shuffled_margin=float(means[1:].mean()),
                gain=float(means[0]-means[1:].mean()),accuracy=float(acc[0]),
                shuffled_accuracy=float(acc[1:].mean()),raw_credit=float(credit(scores[0]).sum()),
                n=len(w),tail=(1+int((means[1:]>=means[0]).sum()))/len(means))


def decision(cohort,code):
    results = [cohort[route] for route in (code,code[::-1])]
    if any(r["gain"]<=0 for r in results):
        return "missed"
    if all(r["accuracy"]>.5+1e-10 and r["tail"]<=.05 and min(r["omit_gains"])>0 for r in results):
        return "supported"
    return "inconclusive"


def population(score,assign,order,blocks,narrow):
    w = weights(order)
    outcome = describe(score,w)
    if assign is not None:
        means = assign[old.PERMS[:,4]==4]@w
        outcome["rank_of_24"] = int(np.sum(means>=means[0]-1e-10))
    if blocks:
        subgroups = {}
        for name,mask in (("agrees",order>0),("reverses",order<0),("ties",order==0),
                          ("strict",order!=0),("screened",narrow)):
            sub = order[mask]
            sw = weights(sub) if name in ("strict","screened") else np.full(len(sub),1/len(sub))
            subgroups[name] = describe(score[:,mask],sw)
        outcome["groups"] = subgroups
        outcome["omit_gains"] = [describe(np.delete(score,b,axis=1),weights(np.delete(order,b)))["gain"]
                                 for b in blocks]
    return outcome


def summary(src):
    lock = json.loads((src/"lock.json").read_bytes())
    if digest(src/"pre.json")!=lock["pre_run_bundle_sha256"]:
        raise ValueError("Run seal")
    for key,sha in lock["files"].items():
        if digest(src/key)!=sha:
            raise ValueError(key)
    groups = panel()
    blocks = components(groups["henry"])
    narrow = sensitivity(groups["henry"])
    sizes = [len(groups[k])//2 for k in GROUPS]
    bounds = np.cumsum([0]+sizes)
    with np.load(src/"setup.npz") as z:
        order = z["order"]
        mass = z["mass"][0]
        for k,expected in (("bounds",bounds),("order",np.concatenate([strata(groups[k]) for k in GROUPS])),
                           ("swaps",old.signs()),("permutations",old.PERMS),("sensitivity",narrow)):
            np.testing.assert_array_equal(z[k],expected)
    out = dict(tier=TIER,seal=digest(src/"lock.json"),blocks=blocks,panels={},decisions={})
    for i,name in enumerate(GROUPS):
        sl = slice(bounds[i],bounds[i+1])
        w = weights(order[sl])
        out["panels"][name] = dict(n=sizes[i],weights=w.tolist(),logp=float(credit(order[sl])@w),
            logp_raw=float(credit(order[sl]).mean()),mass=float(credit(mass[sl])@w),arms={})
    for key,*_ in old.arms():
        for code in SCALES:
            with np.load(src/(code+"_"+key+".npz")) as z:
                scores,alt = z["scores"],z["assignments"]
                if (scores.shape!=(4,1000 if key in old.MAIN else 200,sum(sizes))
                        or not np.isfinite(scores).all() or not np.isfinite(alt).all()):
                    raise ValueError("Pair scores")
                np.testing.assert_allclose(alt[:,0],scores[[1,2],0],rtol=0,atol=1e-11)
            for i,name in enumerate(GROUPS):
                sl = slice(bounds[i],bounds[i+1])
                dest = out["panels"][name]["arms"].setdefault(key,{})
                routes = (code[0]*2,code,code[::-1],code[1]*2)
                for j,route in enumerate(routes):
                    dest[route] = population(scores[j,:,sl],alt[j-1,:,sl] if j in (1,2) else None,
                                             order[sl],blocks if i==0 else [],narrow)
    for code in SCALES:
        out["decisions"][code] = decision(out["panels"]["henry"]["arms"]["qwen"],code)
    return out


if __name__=="__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("path",type=Path,nargs="?",default=HERE/"scores")
    cli.add_argument("--write",action="store_true")
    args = cli.parse_args()
    report = summary(args.path)
    dest = args.path/"report.json"
    if args.write:
        save(dest,report)
    if dest.read_text()!=json.dumps(report,sort_keys=True,allow_nan=False,indent=1)+"\n":
        raise ValueError("Summary mismatch")
    print("Reproduced",digest(dest),report["decisions"])
