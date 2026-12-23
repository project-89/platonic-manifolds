"""Scores and decisions. All repeated measurements reduce to one value per device."""
from math import comb

import numpy as np

from device import AMP, SIGMA, GAPS, TYPES

FLOOR = .001
LOCAL_RIVALS = ("zero","frozen","frozen_match","elastic","shared","uniform",
                "uniform_hold","swapped","swapped_early","uniform_early","erased")
DYNAMIC_RIVALS = ("stop_at_release","stop_at_probe")
INFORMED_RIVALS = ("rational","tangent","relax","ekf")


def energy(x):
    return np.mean(np.square(x).reshape(len(x),-1),axis=1)


def rms(x):
    return np.sqrt(energy(x))


def odd(x):
    # Copy order +a,-a,0. The reference readout has no added observation noise.
    return (x[...,0,:]-x[...,1,:])/(2*AMP)


def side(x):
    # x is device x side x gap x sign x time for one material.
    q = odd(x)
    return q[:,0]-q[:,1]


def loss(guess,actual,floor=FLOOR):
    if guess.shape != actual.shape:
        raise ValueError("Expected full paired trajectories")
    value = energy(guess-actual)/(energy(actual)+floor**2)
    if not np.isfinite(value).all():
        raise FloatingPointError("Nonfinite prediction error")
    return value


def local_loss(guess,actual):
    return loss(side(guess),side(actual))


def pair(first,second,factor=.98):
    """One-sided practical win probability, exact binomial tail including ties."""
    if first.shape != second.shape or first.ndim != 1 or not len(first):
        raise ValueError("Expected a pair per independent device")
    wins = int(np.sum(first < factor*second))
    rev = int(np.sum(second < factor*first))
    n = len(first)
    return dict(n=n,wins=wins,reverse=rev,near_ties=n-wins-rev,factor=factor,
                mean_first=float(first.mean()),mean_second=float(second.mean()),
                p=sum(comb(n,k) for k in range(wins,n+1))/2**n)


def adjust(comparisons):
    ordered = sorted(comparisons.values(),key=lambda x:x["p"])
    running = 0.
    for j,row in enumerate(ordered):
        running = min(1.,max(running,(len(ordered)-j)*row["p"]))
        row["p_holm"] = running
        row["passed"] = running <= .05 and row["mean_first"] < row["factor"]*row["mean_second"]


def metrics(targets, arms):
    """Include all worlds and all signs. Primary prediction question is local."""
    ref,reset,flattened = (targets[k] for k in ("free","rest","uniform_rest"))
    base = ref[:,0]
    d = [side(ref[:,j]) for j in range(3)]
    dr = [side(reset[:,j]) for j in range(3)]
    if max(np.max(abs(v)) for v in (dr[1],dr[2],*(side(flattened[:,j]) for j in range(3)))) > 1e-9:
        raise ValueError("Unequal pulse history survived a symmetric reset control")
    source = {"reset_delta":rms(dr[0]),"carry_error":rms(d[0]-dr[0]),
              "no_probe":rms(base[...,2,:]),"odd_rms":rms(odd(base))}
    for j,name in enumerate(TYPES):
        source[name] = rms(d[j])
        for i,gap in enumerate(GAPS):
            source[f"{name}_gap{gap}"] = rms(d[j][:,i])
            source[f"{name}_reset_gap{gap}"] = rms(dr[j][:,i])
    records = {}
    for name,y in sorted(arms.items()):
        if y.shape != ref.shape or not np.isfinite(y).all():
            raise ValueError(name+" forecast")
        delta = [side(y[:,j]) for j in range(3)]
        m = dict(side=loss(delta[0],d[0]),probe=loss(odd(y[:,0]),odd(base)),
                 wave=loss(y[:,0,:,:,:2,:],base[:,:,:,:2,:],SIGMA),
                 no_probe=loss(y[:,0,:,:,2,:],base[:,:,:,2,:],SIGMA),
                 predicted_local_rms=rms(delta[0]))
        for j in (1,2):
            twin = TYPES[j]
            m["excess_"+twin] = rms(delta[j]-d[j])
            m["predicted_"+twin+"_rms"] = rms(delta[j])
            m["difference_"+twin] = loss(delta[0]-delta[j],d[0]-d[j])
        for i,gap in enumerate(GAPS):
            m[f"gap{gap}"] = loss(delta[0][:,i],d[0][:,i])
        records[name]=m
    return source,records


def summary(source,records):
    comp = {}
    groups = {}

    def check(group,key,a,b,factor=.98):
        groups.setdefault(group,[]).append(key)
        comp[key]=pair(a,b,factor)

    for field in ("shared","instant"):
        check("device",field+"_below_local",source[field],source["local"],.8)
    check("device","motion_below_reset",source["carry_error"],source["reset_delta"],.8)
    live = records["live"]
    for metric in ("wave","probe"):
        check("tracking",metric+"_vs_silence",live[metric],records["zero"][metric])
    for group,rivals in (("spatial",LOCAL_RIVALS),("continued",DYNAMIC_RIVALS),
                         ("observations",("open","open_match")),("specific",INFORMED_RIVALS)):
        for other in rivals:
            check(group,"live_vs_"+other,live["side"],records[other]["side"])
    for field in ("shared","instant"):
        check("discrimination","separate_"+field,live["difference_"+field],
              records["zero"]["difference_"+field])
        check("discrimination","limit_false_"+field,live["excess_"+field],source["local"],.5)
    for rival in ("zero","shared"):
        check("reference","ekf_vs_"+rival,records["ekf"]["side"],records[rival]["side"])
    adjust(comp)
    gates = {k:all(comp[key]["passed"] for key in v) for k,v in groups.items()}
    gates["device"] = gates["device"] and min(np.median(source[k]).item()
                                              for k in ("local","reset_delta")) > .002
    success = all(v for k,v in gates.items() if k != "reference")
    verdict = ("UNINFORMATIVE DEVICE" if not gates["device"] else
               "PASS" if success else "HONEST NULL")
    means = {a:{k:float(x.mean()) for k,x in vals.items()} for a,vals in records.items()}
    return dict(n=len(source["local"]),verdict=verdict,gates=gates,
                source_medians={k:float(np.median(x)) for k,x in source.items()},
                means=means,comparisons=comp)


def finalize(base,fine):
    changed = {k:[v,fine["gates"][k]] for k,v in base["gates"].items()
               if v != fine["gates"][k]}
    changed_tests = {k:[r["passed"],fine["comparisons"][k]["passed"]]
                     for k,r in base["comparisons"].items()
                     if r["passed"] != fine["comparisons"][k]["passed"]}
    report = dict(base, nominal_gates=base["gates"], nominal_verdict=base["verdict"],
                  changed_gates=changed,changed_comparisons=changed_tests)
    if changed or changed_tests:
        report["verdict"]="WITHHELD (step sensitivity)"
        report["gates"]={k:None if v or fine["gates"][k] else False
                         for k,v in base["gates"].items()}
    return report
