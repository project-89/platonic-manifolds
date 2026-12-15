"""I5J. Recompute weighted outcomes and paired changes from raw trial margins."""
import argparse
from collections import Counter
import json
from pathlib import Path

import numpy as np
from rdkit import Chem, DataStructs

from experiments.molecular_2d_hydration_matched.report import credit, describe
from experiments.molecular_2d_hydration_families.sources import i5g, i5h
from .panel import HERE, TIER, digest, save, GROUPS, flatten, panel, prior, old
from .measure import i, ARMS, TARGETS, M

CONTRASTS = {
    "joint_gain":("joint","descriptor"),"perp_gain":("perp_joint","descriptor"),
    "joint12_gain":("joint12","descriptor12"),"fixed_gain":("fixed_joint","descriptor"),
    "fixed_perp_gain":("fixed_perp_joint","descriptor"),
    "adaptive":("joint","fixed_joint"),"adaptive_perp":("perp_joint","fixed_perp_joint"),
    "residual_motion":("residual","fixed_residual"),"perp_motion":("perp","fixed_perp"),
}


def samples(groups,previous):
    rows = flatten(groups)+flatten(previous)
    order = i.prev.strata(rows)
    source = np.array([r["source"] for r in rows[::2]])
    new = np.arange(len(order)) < len(flatten(groups))//2
    direct = source==GROUPS[0]
    main = new & ~direct
    earlier = i5g()["rows"]+[r for v in i5h().values() for r in v]+flatten(previous)
    fps = [old.components(Chem.MolFromSmiles(r["smiles"]))[-1] for r in earlier]
    close = np.array([max(DataStructs.BulkTanimotoSimilarity(
             old.components(Chem.MolFromSmiles(r["smiles"]))[-1],fps))>=.5 for r in rows])
    flagged = np.array([r["ik14"]=="QXSZNDIIPUOQMB" for r in rows])
    same = np.array([a["heavy"]==b["heavy"] for a,b in zip(rows[::2],rows[1::2])])
    for key,mask in (("fresh",main),("direct",new&direct),("sander",new&(source==GROUPS[1])),
                     ("ufz",new&(source==GROUPS[2])),("distant",main&~close.reshape(-1,2).any(1)),
                     ("screened",main&~flagged.reshape(-1,2).any(1)),("previous",~new&~direct),
                     ("previous_direct",~new&direct)):
        ix = np.flatnonzero(mask)
        labels = np.unique(source[ix])
        w = np.zeros(len(ix))
        for label in labels:
            use = source[ix]==label
            w[use] = i.prev.weights(order[ix][use])/len(labels)
        np.testing.assert_allclose([w.sum(),w@order[ix]],[1,0],atol=1e-12)
        yield key,ix,w
        if key=="fresh":
            for label,keep in (("reverse",order[ix]<0),("agree",order[ix]>0),
                               ("same_size",same[ix]),("one_atom",~same[ix])):
                yield label,ix[keep],w[keep]/w[keep].sum()


def describe_arm(raw,ix,w):
    score,route_gain = raw
    result = describe(score[:,ix],w)
    gains = route_gain[:,ix]@w
    result["routes"] = dict(zip(i.ROUTES,gains.tolist()))
    result["omit"] = {k:float(gains[[k not in route for route in i.ROUTES]].mean()) for k in i.WORDS}
    np.testing.assert_allclose(np.mean(list(result["omit"].values())),result["gain"],atol=1e-12)
    return result


def paired(first,second,ix,w):
    a,b = first[0][:,ix],second[0][:,ix]
    delta = (a-b)@w
    correct = credit(a[0])-credit(b[0])
    return dict(margin=float(delta[0]),shuffled=float(delta[1:].mean()),
                gain=float(delta[0]-delta[1:].mean()),tail=float(np.mean(delta>=delta[0])),
                accuracy=float(correct@w),improved=int((correct>0).sum()),worsened=int((correct<0).sum()))


def transfer(x):
    return x["gain"]>0 and x["accuracy"]>.5+1e-10 and x["tail"]<=.05


def improves(x):
    return x["margin"]>0 and x["gain"]>0 and x["accuracy"]>1e-10 and x["tail"]<=.05


def decisions(panels,target):
    def arm(group,k):
        return panels[group][target]["arms"][k]
    def survives(k):
        primary = arm("fresh",k)
        return (transfer(primary) and min(primary["omit"].values())>0 and
                all(arm(g,k)["gain"]>0 for g in ("sander","ufz","reverse")))
    diff = panels["fresh"][target]["changes"]
    flags = dict(subtraction=survives("residual"),perpendicular=survives("perp"),
                 joint=improves(diff["joint_gain"]),perp_joint=improves(diff["perp_gain"]))
    extra = all(improves(diff[k]) for k in ("adaptive","adaptive_perp"))
    return dict(checks=flags,added_value=all(flags.values()),adaptive_advantage=all(flags.values()) and extra)


def load_arm(path,n):
    with np.load(path) as z:
        scores,real,swapped = z["margins"],z["actual"],z["swapped"]
    if (scores.shape!=(1000,n) or real.shape!=(12,n) or swapped.shape!=real.shape or
            not all(np.isfinite(x).all() for x in (scores,real,swapped))):
        raise ValueError("Unexpected score archive")
    np.testing.assert_allclose(scores[0],real.mean(0),rtol=0,atol=1e-12)
    np.testing.assert_allclose(scores[1:].mean(0),swapped.mean(0),rtol=0,atol=1e-12)
    return scores,real-swapped


def summary(src):
    seal = json.loads((src/"lock.json").read_bytes())
    if digest(src/"pre.json")!=seal["pre_run_bundle_sha256"]:
        raise ValueError("Pre-run bundle")
    for filename,sha in seal["files"].items():
        if digest(src/filename)!=sha:
            raise ValueError(filename)
    groups,previous = panel(),prior.panel()
    rows = flatten(groups)+flatten(previous)
    allrows = i5g()["rows"][:M]+rows
    order = i.prev.strata(rows)
    bands = np.array([r["band"] for r in allrows]).reshape(-1,2)
    with np.load(src/"setup.npz") as z:
        for k,v in dict(order=order,bands=bands,routes=i.ROUTES,swaps=i.old.signs()).items():
            np.testing.assert_array_equal(z[k],v)
    heavy = i.old.scalar(np.array([r["heavy"] for r in allrows]),bands,i.old.signs()[:1])[0]
    count_diff = np.array([r["heavy"] for r in rows]).reshape(-1,2)
    rank = np.sign(count_diff[:,0]-count_diff[:,1])*np.sign(bands[i.N:,0]-bands[i.N:,1])
    splits = list(samples(groups,previous))
    panels = {}
    for key,ix,w in splits:
        panels[key] = dict(n=len(ix),indices=ix.tolist(),weights=w.tolist(),heavy=float(credit(heavy[ix])@w),
                           more_atoms_higher_band=float(credit(rank[ix])@w),
                           more_atoms_lower_band=float(credit(-rank[ix])@w),
                           order=Counter(map(str,order[ix])),logp=float(credit(order[ix])@w))
    for target in TARGETS:
        raw = {k:load_arm(src/(target+"_"+k+".npz"),len(rows)//2) for k in ARMS}
        for key,ix,w in splits:
            panels[key][target] = dict(
                arms={k:describe_arm(v,ix,w) for k,v in raw.items()},
                changes={k:paired(raw[a],raw[b],ix,w) for k,(a,b) in CONTRASTS.items()})
    return dict(tier=TIER,seal=digest(src/"lock.json"),panels=panels,
                decisions={k:decisions(panels,k) for k in TARGETS})


if __name__=="__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("path",nargs="?",type=Path,default=HERE/"scores")
    cli.add_argument("--write",action="store_true")
    args = cli.parse_args()
    result = summary(args.path)
    out = args.path/"report.json"
    if args.write:
        if out.exists():
            raise FileExistsError(out)
        save(out,result)
    if out.read_text()!=json.dumps(result,sort_keys=True,indent=1,allow_nan=False)+"\n":
        raise ValueError("Summary recomputation changed")
    print(result["decisions"])
