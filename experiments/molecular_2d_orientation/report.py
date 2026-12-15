"""Recompute pair statistics and stem-cluster intervals from the archived row scores."""
import argparse
import json
from pathlib import Path

import numpy as np

from experiments.molecular_2d_anchors.report import cluster_weights, interval
from .measure import MAIN, CONTROLS, UNIFORM, BLOCK, TIER, permutations
from .prepare import HERE, SELECTION, PANEL, design, digest
from .targets import coefficient


def credit(m):
    return (m > 1e-10).astype(float) + .5*(np.abs(m) <= 1e-10)


def pairs(x):
    return (x[...,0::2]+x[...,1::2])/2


def compare(m, weights=None):
    dif = m[0]-m[1:].mean(0)
    scores = m.mean(1)
    output = dict(matched=float(scores[0]), shuffled=float(scores[1:].mean()),
                  delta=float(dif.mean()), draws=len(scores)-1,
                  upper_tail=float((1+np.count_nonzero(scores[1:]>=scores[0]))/len(scores)),
                  null_95=np.quantile(scores[1:], [.025,.975]).tolist())
    if weights is not None:
        output["interval"] = interval(weights,dif)
    return output


def readout(archive, key, section, draws, weights):
    m = archive[key][draws, section.start*2:section.stop*2]
    margin = pairs(m)
    result = dict(margin=compare(margin,weights), accuracy=compare(pairs(credit(m)),weights))
    for which in ("target","projected"):
        denom = archive["distance"][section]*archive[key+"_"+which][section]
        keep = denom > 1e-12
        # Distances are fixed across the orientations, including exclusions for zero angles.
        cos = 2*margin[:,keep]/denom[keep]
        if np.any(np.abs(cos)>1+1e-9):
            raise ValueError("Angle reconstruction failed")
        result[which+"_cosine"] = dict(skipped=int((~keep).sum()), **compare(cos))
    return result


def summarize(root):
    p, sets = design()
    path = root/"scores"
    pre = json.loads((path/"pre.json").read_bytes())
    lock = json.loads((path/"lock.json").read_bytes())
    if (digest(path/"pre.json")!=lock["pre_run_bundle_sha256"] or
            pre["panel"]!=PANEL or pre["selection"]!=SELECTION or
            pre["inputs"]!=digest(root/"inputs.json") or pre["qwen"]!=digest(root/"qwen.json")):
        raise ValueError("Changed input")
    for name,h in lock["files"].items():
        if digest(path/name)!=h:
            raise ValueError(name)
    setup = dict(np.load(path/"setup.npz"))
    np.testing.assert_array_equal(setup["index"], sets)
    pi = permutations(setup["lengths"])
    np.testing.assert_array_equal(setup["permutations"],pi)
    n = p["primary"]
    labels = [r["stem"] for r in p["rows"][:2*n:2]]
    weights = cluster_weights(labels)
    parts = dict(same=slice(0,n), different=slice(n,n+p["different"]))
    report = dict(tier=TIER,commit=pre["commit"],stems=len(set(labels)), pairs=[n,p["different"]],
                  calibration={},spelling={},invariance={},same={},different={},parity={},
                  blocked=dict(mean_fixed_points=float(np.mean(np.sum(pi[-BLOCK:]==pi[0],axis=1)))))
    for key in ("raw","centered"):
        report["parity"][key] = [float(setup[key].mean()),float(setup[key].min())]
    for k in MAIN:
        cv = setup[k+"_cv"]
        report["calibration"][k] = dict(scale=coefficient(cv),
            folds=[coefficient(cv[cv[:,0]==i]) for i in range(4)])
        report["spelling"][k] = {part:float(pairs(credit(setup[k+"_spelling"]))[s].mean())
                                  for part,s in parts.items()}
    for arm in MAIN+CONTROLS:
        raw = dict(np.load(path/(arm+".npz")))
        if not all(np.isfinite(a).all() for a in raw.values()):
            raise ValueError("Nonfinite result")
        num = 1+UNIFORM if arm in MAIN else 200
        if raw["raw"].shape != (num+(BLOCK if arm in MAIN else 0),len(p["rows"])):
            raise ValueError("Missing fits")
        report["invariance"][arm] = dict(fits=len(raw["raw"]),min_ratio=float(raw["min_ratio"].min()),
                     min_radius=float(raw["radius"].min()), max_drift=raw["drift"].max(0).tolist())
        for part,s in parts.items():
            results = report[part][arm] = {}
            for key in ("raw","calibrated","full"):
                if key not in raw:
                    continue
                w = weights if part=="same" else None
                results[key] = readout(raw,key,s,slice(0,num),w)
                if arm in MAIN:
                    ix = np.r_[0,num:num+BLOCK]
                    results[key+"_blocked"] = readout(raw,key,s,ix,w)
    test = report["same"]["state"]["full"]["margin"]
    report["primary_call"] = ("miss" if test["delta"]<=0 else
                              "supported" if test["interval"]["low"]>0 and test["upper_tail"]<=.05
                              else "inconclusive")
    return report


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
    print("I5E summary",digest(path))
