"""Rebuild the complete comparison directly from token receipts. No LLM needed."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from experiments.molecular_2d_matrix.graph import verify
from . import maps
from .measure import gate, interval, read
from .prepare import HERE, MODELS, ORDER, RESULTS, SEED, TARGETS, TIER, digest, save


def table(scores):
    return dict(mean=float(scores["credit"].mean()),ties=int((scores["credit"]==.5).sum()),
                correct=int(scores["correct"].sum()),reverse=int(scores["reverse"].sum()),
                delta=float(scores["contrast"].mean()))


def summarize(data,panel,physical):
    pairs=panel["pairs"]
    n=len(pairs)
    labels=np.array([p["label"] for p in pairs])
    folds=np.array([p["fold"] for p in pairs])
    strict=np.array([p["strict"] for p in pairs])
    ids=np.array([[p["i"],p["j"]] for p in pairs])
    unexposed=(~physical["scaffold_overlap"] & (physical["peak"]<.4))[ids].all(1)
    boot=np.random.default_rng(SEED).integers(n,size=(10000,n))
    arms=tuple(data[0]["arms"])
    if any(len(d["lengths"])!=n or tuple(d["arms"])!=arms for d in data):
        raise ValueError("Panel order or arm mismatch")
    all_metrics=[read(d)[1] for d in data]
    credit=np.mean([m["credit"] for m in all_metrics],axis=0)
    rows={}
    for a,arm in enumerate(arms):
        models={k:table({name:val[a] for name,val in m.items()})
                for k,m in zip(ORDER,all_metrics)}
        row=table({name:np.stack([m[name][a] for m in all_metrics]) for name in all_metrics[0]})
        x=credit[a]
        row.update(interval(x,boot),models=models,
                   class_mean=float(np.mean([x[labels==label].mean() for label in np.unique(labels)])),
                   folds=[float(x[folds==f].mean()) for f in range(5)],
                   strict=float(x[strict].mean()),distant=float(x[unexposed].mean()))
        rows[str(arm)]=row
    for arm in ("centroid","unpatched"):
        if rows[arm]["ties"]!=n*len(ORDER):
            raise ValueError("Shared patch failed")
    gaps={k:interval(credit[arms.index("live")]-credit[arms.index(k)],boot)
          for k in ("shuffle","random_donor","fixed","fp")}
    bridge=interval(credit[arms.index("zeronn")]-credit[arms.index("random")],boot)
    return dict(tier=TIER,pairs=n,classes=len(set(labels)),strict=int(strict.sum()),
                distant=int(unexposed.sum()),distant_by_fold=np.bincount(folds[unexposed],minlength=5).tolist(),
                arms=rows,live_minus=gaps,zeronn_minus_random=bridge)


def rebuild(raw,check_maps):
    for folder in ("panel","physical"):
        verify(RESULTS/folder)
    panel=json.loads((RESULTS/"panel/selection.json").read_text())
    physical=np.load(RESULTS/"physical/molecules.npz")
    words=np.load(raw/"smol/words.npz")
    commits=set()
    locks={}
    for tag in ORDER:
        src=raw/tag
        verify(src)
        lock=json.loads((src/"lock.json").read_text())
        locks[tag]=digest(src/"lock.json")
        commits.add(lock["commit"])
        for name in ("panel","physical"):
            if lock[name]!=digest(RESULTS/name/"manifest.json"):
                raise ValueError("Input digest")
        if lock["weights"]!=MODELS[tag] or lock["protocol"]!=digest(HERE/"PROTOCOL.md"):
            raise ValueError("Recipient or protocol")
        logged=json.loads((src/"patches.json").read_text())
        if logged["pre_run_bundle_sha256"]!=locks[tag]:
            raise ValueError("Pre-run lock")
        controls=np.load(src/"controls.npz")
        for k,v in maps.controls(panel).items():
            if not np.array_equal(v,controls[k]):
                raise ValueError("Split control")
        if check_maps:
            for task in TARGETS:
                states=np.load(src/(task+"_states.npz"))["states"]
                patches=maps.project(panel,physical,words,states)
                if {k:hashlib.sha256(np.ascontiguousarray(v)).hexdigest()
                    for k,v in patches.items()}!=logged["patches"][task]:
                    raise ValueError("Patch reconstruction")
    if len(commits)!=1:
        raise ValueError("Mixed run commits")
    results={task:summarize([np.load(raw/k/(task+".npz")) for k in ORDER],panel,physical)
             for task in TARGETS}
    primary=results["mechanism"]
    return dict(tier=TIER,commit=commits.pop(),locks=locks,tasks=results,
                decision=gate(primary["arms"],primary["live_minus"]))


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw",type=Path,default=RESULTS/"raw")
    parser.add_argument("--out",type=Path)
    parser.add_argument("--check-maps",action="store_true")
    args=parser.parse_args()
    record=rebuild(args.raw,args.check_maps)
    if args.out:
        save(args.out,record)
    elif record!=json.loads((RESULTS/"summary.json").read_text()):
        raise ValueError("Summary mismatch")
    print(record["tier"],record["decision"])
    for task,s in record["tasks"].items():
        print(task)
        for k,r in s["arms"].items():
            print(k,*(round(r[name]*100,2) for name in ("mean","low","high")),
                  *(round(r["models"][tag]["mean"]*100,1) for tag in ORDER),
                  r["correct"],r["reverse"],"ties",r["ties"])
        print(s["live_minus"],s["zeronn_minus_random"])


if __name__=="__main__":
    main()
