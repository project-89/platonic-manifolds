"""Sealed observations first, outcomes second. Every row has equal weight within a mask."""
import argparse
import json
from pathlib import Path
import numpy as np

from ..anonymous.study import complete
from .cone import TOL
from .panel import OUT,LEVELS,BOXES,TIER,check,inputs,require,sha,write,schedule
from .measure import ARMS,TRACKS


def diff(scores,ij):
    return scores[...,ij[:,1]]-scores[...,ij[:,0]]


def credit(gap,truth):
    return np.where(np.abs(gap)<=TOL,.5,(gap*truth>0).astype(float))


def extrema(bounds,target):
    lo,hi = bounds.min(0),bounds.max(0)
    require(np.all((lo-TOL<=target)&(target<=hi+TOL)),"Feasible target excluded")
    forced = ((lo>=-TOL)&(hi>TOL))|((hi<=TOL)&(lo< -TOL))
    require(np.all((lo[forced]+hi[forced])*target[forced]>0),"Wrong forced sign")
    return forced,(lo>TOL)|(hi< -TOL),hi-lo


def rank(z,parts,track,budget):
    ij = parts["probes"]["pairs"]
    t = parts["truth"]
    rev,same = t["reverse"],t["same_orbit"]
    ids = np.unique(ij)
    signs = np.sign(diff(t["sizes"],ij))
    logs = np.log(t["sizes"])
    result = {}
    for world in range(2):
        key = f"{track}_{world}_{budget}"
        vertices = z["vertices_"+key]
        point = vertices.mean(1)
        target = logs[world]/logs[world].mean()
        delta = diff(target,ij)
        forced,strict,width = extrema(diff(vertices.T,ij),delta)
        gaps = diff(np.vstack((z["reader_"+key],point)),ij)
        acc = credit(gaps,signs[world])
        original = credit(gaps,signs[0])
        scores = dict(forced=forced[rev].mean(),margin=strict[rev].mean(),
                      contrast_width=width[rev].mean(),vertices=vertices.shape[1],
                      score_width=np.ptp(vertices[ids],axis=1).mean(),
                      rmse=np.sqrt(np.mean((point[ids]-target[ids])**2)),
                      stress=np.linalg.norm(abs(gaps[-1])-abs(delta))/np.linalg.norm(delta))
        for j,arm in enumerate((*ARMS,"additive")):
            scores[arm] = acc[j,rev].mean()
            scores[arm+"_all"] = acc[j].mean()
            scores[arm+"_orbit"] = acc[j,same].mean()
            scores[arm+"_ties"] = (acc[j,rev]==.5).mean()
            result[arm+("_swapped_on_original" if world else "_original")] = float(original[j,rev].mean())
        for name,x in scores.items():
            result[name] = result.get(name,0)+float(x)/2
    if not budget:
        require(all(abs(result[a]-.5)<1e-12 for a in (*ARMS,"additive")),"No-clue reversal failure")
    return result


def cutoff(z,parts):
    rev = parts["truth"]["reverse"]
    ij = parts["probes"]["pairs"][rev]
    truth = np.sign(diff(parts["truth"]["sizes"],ij))
    cut = diff(np.stack([z["cut_0"],z["cut_1"]]),ij)
    uniform = diff(z["uniform"],ij)
    return dict(cut=float(credit(cut,truth).mean()),uniform=float(credit(uniform,truth).mean()),
                cut_original=float(credit(cut[0],truth[0]).mean()),
                cut_swapped_on_original=float(credit(cut[1],truth[0]).mean()),
                ties=float((cut==0).mean()))


def choose(scores):
    best = scores.max(1,keepdims=True)
    unique = ((best-scores)<=TOL).sum(1)==1
    return np.where(unique,scores.argmax(1),-1)


def predict(g,facts,queries):
    """Symmetric pair-similarity vote, averaged within each output class."""
    a,b,c = facts.T
    count = np.bincount(c,minlength=len(g))
    scores = []
    for i,j in queries:
        votes = .5*(g[i,a]*g[j,b]+g[i,b]*g[j,a])
        scores.append(np.bincount(c,votes,len(g))/np.maximum(count,1))
    return choose(np.stack(scores))


def products(z,parts):
    x = parts["products"]
    pairs = parts["probes"]["operands"]
    target = parts["truth"]["products"]
    freq = np.bincount(x["facts"][:,2],minlength=int(x["n"]))
    pred = dict(frequency=np.repeat(choose(freq[None,:]),len(pairs)),
                additive=complete(z["basis"],pairs)[0])
    for arm,g in zip(ARMS,z["grams"],strict=True):
        pred[arm] = predict(g,x["facts"],pairs)
    scores = {k:float((v==target).mean()) for k,v in pred.items()}
    scores.update({k+"_abstain":float((v<0).mean()) for k,v in pred.items()})
    return scores,{k:v.tolist() for k,v in pred.items()}


def dynamics(z):
    return dict(capital_gain=float((z["capital"][-1]-z["capital"][0]).mean()),
                min_step=float(np.diff(z["capital"],axis=0).min()),
                bond_change=float(abs(z["weights"]-1).mean()),
                response_change=float(z["fixed_response"].mean()),
                gradient_max=float(abs(z["residual"]).max()),
                gradient_rms=float(np.sqrt((z["residual"]**2).mean())))


def average(rows):
    return {k:float(np.mean([x[k] for x in rows])) for k in rows[0]}


def aggregate(masks):
    return {key:average([x[key] for x in masks]) for key in masks[0]}


def decide(avg,groups):
    main = "transfer_256"
    scores = avg[main]
    cells = [g[main] for g in groups.values()]
    def beats(arm,others,margin):
        return all(scores[arm]-scores[b]>=margin and all(c[arm]>c[b] for c in cells) for b in others)
    transfer = scores["live"]>.60 and all(c["live"]>.50 for c in cells) and beats("live",("degree","control"),.02)
    return dict(
        information=scores["forced"]-avg["transfer_0"]["forced"]>=.25 and
            all(g[main]["forced"]-g["transfer_0"]["forced"]>.1 for g in groups.values()),
        representative=scores["additive"]>.60 and all(c["additive"]>.5 for c in cells),
        transfer=transfer,plasticity=transfer and beats("live",("fixed","direct","reassigned"),.01),
        cutoff=avg["cutoff"]["cut"]>.60 and all(g["cutoff"]["cut"]>.5 for g in groups.values()))


def summarize(folder):
    lock = json.loads((folder/"lock.json").read_bytes())
    pre = json.loads((folder/"pre.json").read_bytes())
    require(sha(folder/"pre.json")==lock["pre_run_bundle_sha256"],"Pre-run seal")
    require(sha(OUT/"panels/lock.json")==pre["panels"],"Panel lock")
    masks,answers,census = {},{},{}
    for tag,seed,d,cap in schedule():
        path = folder/(tag+".npz")
        require(sha(path)==lock["files"][path.name],"Output digest")
        parts = inputs(tag,("products","clues","probes","truth"))
        check(parts)
        with np.load(path) as f:
            z = dict(f)
        require(all(np.isfinite(a).all() for a in z.values()),"Nonfinite")
        scores,answers[tag] = products(z,parts)
        row = dict(products=scores,cutoff=cutoff(z,parts),dynamics=dynamics(z))
        for i,track in enumerate(TRACKS):
            for level in LEVELS:
                row[f"{track}_{level}"] = rank(z,parts,i,level)
        masks[tag] = row
        census[tag] = dict(seed=seed,dimension=d,cap=cap,nullity=z["basis"].shape[1],
             pairs=len(parts["probes"]["pairs"]),reverse=int(parts["truth"]["reverse"].sum()),
             same=int(parts["truth"]["same_orbit"].sum()))
    groups = {f"d{d}c{c}":aggregate([r for k,r in masks.items() if k.startswith(f"d{d}c{c}_")])
              for d,c in BOXES}
    avg = aggregate(list(masks.values()))
    require(avg["cutoff"]["uniform"]==.5,"Cutoff pairing")
    return dict(tier=TIER,lock=sha(folder/"lock.json"),commit=pre["commit"],decisions=decide(avg,groups),
                mean=avg,groups=groups,masks=masks,census=census,answers=answers)


if __name__=="__main__":
    p = argparse.ArgumentParser()
    p.add_argument("folder",type=Path,nargs="?",default=OUT/"scores")
    p.add_argument("--write",action="store_true")
    args = p.parse_args()
    result = summarize(args.folder)
    path = args.folder/"report.json"
    if args.write:
        write(path,result)
    else:
        require(result==json.loads(path.read_bytes()),"Recomputation mismatch")
    print(sha(path),result["decisions"])
