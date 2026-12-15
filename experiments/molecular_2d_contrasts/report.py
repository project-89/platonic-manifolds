"""Summaries from signed per-candidate margins. No model or fitting."""
import argparse
import json

import numpy as np

from experiments.molecular_2d_anchors.report import cluster_weights, interval
from .measure import HERE, TIER, Path, checked, digest, edges, load_panel, reference_sets
from .prepare import PANEL

TOL = 1e-10
CONDITIONS = ["same_near","same_far","other_near","other_far"]


def credit(margins):
    """Correct score set to zero, each alternative to minus its directed margin."""
    gap = np.maximum(0,-margins.min(-1))
    return (gap <= TOL) / (1 + (margins <= TOL-gap[...,None]).sum(-1))


def split(margins,p):
    a = len(p["triples"])*6
    b = a + len(p["crossed"])*8
    triple = credit(margins[...,:a].reshape(*margins.shape[:-1],-1,3,2))
    cross = credit(margins[...,a:b,None]).reshape(*margins.shape[:-1],-1,4,2)
    strict = credit(margins[...,b:,None])
    return triple,cross,strict


def mean(a):
    return float(np.mean(a))


def crossed(c,labels):
    sel = c[0]
    rand = c[1:].mean(0)
    d = sel-rand
    ans = {k:dict(selected=mean(sel[:,j]),random=mean(rand[:,j]),delta=mean(d[:,j]))
           for j,k in enumerate(CONDITIONS)}
    for name,x in (("same_far_minus_near",d[:,1]-d[:,0]),
                   ("other_far_minus_near",d[:,3]-d[:,2]),
                   ("near_same_minus_other",d[:,0]-d[:,2]),
                   ("far_same_minus_other",d[:,1]-d[:,3])):
        by_group = {label:mean(x[labels==label]) for label in np.unique(labels)}
        ans[name] = dict(delta=mean(x),by_prefix=by_group,
                         positive=sum(v>1e-12 for v in by_group.values()))
    return ans


def geometry(d,kind,tri):
    n = tri.size*2
    energy = d["energy"][:,tri.ravel()]
    change = np.repeat(energy[0]-energy[1:],2,axis=1)
    improved = change > 1e-12
    live = d[kind+"_live"][:,:n]
    proj = d[kind+"_projected"][:,:n]
    total = live[0]-live[1:]
    fixed = proj[0]-proj[1:]
    adjustment = total-fixed
    def describe(a):
        return dict(signed=mean(a),absolute=mean(abs(a)))
    return dict(total=describe(total),fixed_orientation=describe(fixed),
                refitting_remainder=describe(adjustment), comparisons=int(change.size),
                increased=int(improved.sum()),margin_up=int(((total>1e-12)&improved).sum()),
                margin_down=int(((total < -1e-12)&improved).sum()),
                lost=int((improved & (live[1:]>TOL) & (live[0] < -TOL)).sum()),
                gained=int((improved & (live[1:] < -TOL) & (live[0]>TOL)).sum()),
                energy_selected=mean(energy[0]),energy_random=mean(energy[1:]),
                improved_delta=mean(total[improved]))


def summarize(root):
    p = load_panel()
    rows = p["rows"]
    tri = np.asarray(p["triples"])
    donors = np.asarray([x["indices"] for x in p["crossed"]])
    labels = np.array([rows[i]["atc"] for i in tri[:,0]])
    focal = np.array([rows[i]["atc"] for i in donors[:,0]])
    near = np.array([r["prior_peak"]>=.4 or r["prior_scaffold"] for r in rows])[tri]
    weights = cluster_weights(labels)
    raw = root/"scores"
    lock = json.loads((raw/"lock.json").read_bytes())
    pre = json.loads(checked(raw/"pre.json",lock["pre_run_bundle_sha256"]))
    if pre["panel"]!=PANEL or digest(raw/"margins.npz")!=lock["margins"]:
        raise ValueError("Data changed")
    d = dict(np.load(raw/"margins.npz"))
    np.testing.assert_array_equal(d["index"],reference_sets())
    np.testing.assert_array_equal(d["edges"],edges(p))
    if not all(np.isfinite(x).all() for x in d.values()):
        raise ValueError("Nonfinite margins")
    result = dict(tier=TIER,commit=pre["commit"],n=len(rows),triples=len(tri),
                  classes=len(set(labels)),near=int(near.sum()),crossed=len(donors),
                  crossed_classes=len(set(focal)),strict_pairs=len(p["strict_pairs"]),
                  distinct_strict=len(set(np.ravel(p["strict_pairs"]))),
                  conditions=CONDITIONS,parity={k:dict(mean=mean(d[k]),minimum=float(d[k].min()))
                                              for k in ("raw","centered")})
    for k in ("spelling","chemistry"):
        result[k] = np.mean([r[k] for r in p["crossed"]],axis=0).tolist()
    result["same_stem"] = {}
    for j,key in enumerate(CONDITIONS,1):
        pairs = [(rows[i]["stem"],rows[k]["stem"]) for i,k in donors[:,[0,j]]]
        result["same_stem"][key] = dict(known=sum(bool(a and b) for a,b in pairs),
                                        same=sum(bool(a and a==b) for a,b in pairs))
    for kind in ("state","atlas"):
        base = kind+"_"
        arm = dict(geometry=geometry(d,kind,tri),primary={},strict={},crossed={})
        result[kind] = arm
        for name,v in d.items():
            if not name.startswith(base):
                continue
            k = name[len(base):]
            if k == "contrast":
                a = tri.size*2
                arm["target_distance"] = v[a:a+8*len(donors)].reshape(-1,4,2)[:,:,0].mean(0).tolist()
                continue
            t,c,s = split(np.atleast_2d(v),p)
            if len(t)==25:
                sel = t[0]
                rand = t[1:].mean(0)
                delta = (sel-rand).mean(1)
                arm["primary"][k] = dict(selected=mean(sel),random=mean(rand),
                    delta=interval(weights,delta), path_means=t[1:].mean((1,2)).tolist(),
                    near=dict(selected=mean(sel[near]),random=mean(rand[near])),
                    remote=dict(selected=mean(sel[~near]),random=mean(rand[~near])))
                arm["strict"][k] = dict(selected=mean(s[0]),random=mean(s[1:]))
                arm["crossed"][k] = dict(focal=crossed(c[...,0],focal),balanced=crossed(c.mean(-1),focal))
            else:
                arm["primary"][k] = mean(t)
                arm["strict"][k] = mean(s)
                arm["crossed"][k] = c[...,0].mean((0,1)).tolist()
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("root",type=Path,default=HERE,nargs="?")
    parser.add_argument("--write",action="store_true")
    args = parser.parse_args()
    text = json.dumps(summarize(args.root),indent=1,allow_nan=False)+"\n"
    path = args.root/"report.json"
    if args.write:
        with path.open("x") as f:
            f.write(text)
    elif path.read_text()!=text:
        raise SystemExit("Score summary changed")
    print("I5C",digest(path))
