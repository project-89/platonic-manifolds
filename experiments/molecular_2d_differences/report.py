"""Recompute paired contrasts, controls, and source retention directly from raw rows."""
import argparse
import json
from pathlib import Path

import numpy as np

from experiments.molecular_2d_anchors.report import cluster_weights, interval
from experiments.molecular_2d_contrasts.report import credit
from .measure import TIER, edges
from .prepare import HERE, PANEL, SELECTION, design, digest
from .selection import POLICIES

R = len(POLICIES)


def mean(x):
    return float(np.mean(x))


def by_policy(x):
    """x has one row per selector, then one per random draw."""
    if len(x)!=R+24:
        raise ValueError("Missing fits")
    return {**{k:mean(x[i]) for i,k in enumerate(POLICIES)}, "random":mean(x[R:])}


def paired(x, weights):
    random = x[R:].mean(0)
    return dict(means=by_policy(x),random_draws=x[R:].mean(1).tolist(),
                vs_individual=interval(weights,x[0]-x[1]),vs_random=interval(weights,x[0]-random),
                gained=int(np.sum(x[0]>x[1]+1e-10)),lost=int(np.sum(x[0]<x[1]-1e-10)))


def decisions(margins,groups,width):
    return credit(margins.reshape(*margins.shape[:-1],groups,width,width-1))


def evaluate(raw,kind,group,width,section):
    labels = [t["stem"] for t in group[::width]]
    weights = cluster_weights(labels)
    size = len(labels)
    old = np.array([v["prior_peak"]>=.4 or v["prior_scaffold"] for v in group])
    def scores(arm):
        return decisions(raw[kind+"_"+arm][...,section],size,width)
    v = scores("live")
    result = paired(v.mean(-1),weights)
    result.update(drugs=len(group),sets=size,stems=len(set(labels)),prior_neighbors=int(old.sum()),
                  full=mean(scores("full")),by_neighbor={},controls={})
    for label,ids in (("near",old),("remote",~old)):
        if ids.any():
            result["by_neighbor"][label] = by_policy(v.reshape(len(v),-1)[:,ids])
    controls = result["controls"]
    for arm in (["fp","fixed","residual"] if kind=="state" else ["fp","fixed"]):
        controls[arm] = by_policy(scores(arm))
    for arm in (["shuffle"] if kind=="state" else ["shuffle","gaussian"]):
        controls[arm] = {k:mean(scores(arm)[i]) for i,k in enumerate(POLICIES[:2])}
    if kind=="state":
        controls["spelling"] = mean(scores("spelling"))
    result["margin"] = by_policy(raw[kind+"_live"][:,section])
    return result


def summarize(root):
    p,sets = design()
    path = root/"scores"
    lock = json.loads((path/"lock.json").read_bytes())
    pre = json.loads((path/"pre.json").read_bytes())
    if (digest(path/"pre.json")!=lock["pre_run_bundle_sha256"] or
            pre["panel"]!=PANEL or pre["selection"]!=SELECTION or
            pre["inputs"]!=digest(root/"inputs.json") or pre["qwen"]!=digest(root/"qwen.json")):
        raise ValueError("Pre-run lock")
    for name,pin in lock["files"].items():
        if digest(path/name)!=pin:
            raise ValueError(name)
    raw,geo,previous = (dict(np.load(path/(k+".npz"))) for k in ("margins","geometry","previous"))
    ij = edges(p["primary"],p["near"])
    np.testing.assert_array_equal(ij,raw["edges"])
    np.testing.assert_array_equal(sets,raw["index"])
    if not all(np.isfinite(x).all() for block in (raw,geo,previous) for x in block.values()):
        raise ValueError("Nonfinite")
    count = p["primary"]*3
    retention = dict(individual=by_policy(geo["individual"]),five_neighbor=by_policy(geo["local"]),
                     skipped=int((~geo["valid"]).sum()))
    result = dict(tier=TIER,commit=pre["commit"],parity={k:dict(mean=mean(raw[k]),minimum=float(raw[k].min()))
                                                        for k in ("raw","centered")},
                  geometry=retention,overlap=len(set(sets[0])&set(sets[1])),previous={})
    for tag,first,last,width in (("primary",0,count,3),("reserved",0,3*p["strict"],3),
                                 ("similar",count,len(p["rows"]),2)):
        group = p["rows"][first:last]
        section = slice(first*2, last*2) if width==3 else slice(count*2,None)
        result[tag] = {k:evaluate(raw,k,group,width,section) for k in ("state","atlas")}
        retention[tag+"_individual"] = by_policy(geo["individual"][:,first:last])
        used = ij[geo["valid"],0]
        retention[tag+"_contest"] = by_policy(geo["contest"][:,(used>=first)&(used<last)])
    for name,values in previous.items():
        result["previous"][name] = by_policy(decisions(values,values.shape[-1]//6,3))
    x = result["primary"]["state"]["vs_individual"]
    result["primary_call"] = ("supported" if x["low"]>0 else
                              "miss" if x["mean"]<=0 else "inconclusive")
    return result


if __name__=="__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("root",type=Path,nargs="?",default=HERE)
    cli.add_argument("--write",action="store_true")
    args = cli.parse_args()
    body = json.dumps(summarize(args.root),indent=1,allow_nan=False)+"\n"
    path = args.root/"report.json"
    if args.write:
        with path.open("x") as f:
            f.write(body)
    elif path.read_text()!=body:
        raise ValueError("Summary mismatch")
    print("I5D summary",digest(path))
