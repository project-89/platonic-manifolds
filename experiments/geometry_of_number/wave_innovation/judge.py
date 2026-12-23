"""All outcomes reduced to one paired row per device. No pooling of sides or twins as n."""
import numpy as np

from common import d, old_scores as s, SIDES

ENDPOINTS = ("side","difference_shared","difference_instant")


def metrics(targets,arms):
    source,records = s.metrics(targets,arms)
    truth = [s.side(targets["free"][:,j]) for j in range(3)]
    local = truth[0]
    norm = np.mean(local**2,axis=-1)+s.FLOOR**2
    source["late_scale"] = np.sqrt(norm[:,-1])
    for name,y in arms.items():
        r = records[name]
        actual = s.side(y[:,0])
        for j,twin in enumerate(SIDES,start=1):
            b = s.side(y[:,j])
            delta = local-truth[j]
            scale = s.energy(delta)+s.FLOOR**2
            err = b-truth[j]
            balanced = np.mean(err**2,axis=-1)/norm
            r["balanced_"+twin] = balanced.mean(axis=1)
            r["late_"+twin] = s.rms(err[:,-1])
            r["own_"+twin] = .5*(s.energy(actual-local)+s.energy(err))/scale
            r["cross_"+twin] = .5*(s.energy(b-local)+s.energy(actual-truth[j]))/scale
            r["size_"+twin] = s.rms(actual-b)/np.sqrt(scale)
    return source,records


def summary(source,records):
    tests,groups = {},{}
    a = records["guided"]

    def check(group,name,left,right,factor=.98):
        if name in tests:
            raise ValueError(name)
        groups.setdefault(group,[]).append(name)
        tests[name] = s.pair(left,right,factor)

    def beats(group,key,names):
        for other in names:
            check(group,key+"_vs_"+other,a[key],records[other][key])

    for t in SIDES:
        check("device",t+"_below_local",source[t],source["local"],.8)
    check("device","motion_below_reset",source["carry_error"],source["reset_delta"],.8)
    for key in ("wave","probe"):
        beats("tracking",key,("zero",))
    beats("local","side",("zero","matched_strain","strain","force_only","blind","bounded_off"))
    beats("locality","side",("frozen_match","uniform","swapped","mean_gate","scalar"))
    beats("late","gap120",("zero","strain"))
    for t in SIDES:
        k = "difference_"+t
        check("gate_exchange","swap_gate_"+t,a["own_"+t],records["gate_"+t]["own_"+t])
        check("sensor_exchange","swap_history_"+t,a["own_"+t],a["cross_"+t])
        check("discrimination",k+"_vs_zero",a[k],records["zero"][k],.75)
        beats("discrimination",k,("matched_strain","strain","bounded_off"))
        beats("locality",k,("mean_gate","scalar"))
        check("controls","false_"+t,a["excess_"+t],source["local"],.5)
        check("controls","late_false_"+t,a["late_"+t],source["late_scale"],.5)
    for k in ENDPOINTS:
        beats("specific",k,("matched_rational","tangent","rational","simple","relax"))
        beats("direct",k,("bank",))
        for rival in ("zero","equal_bank"):
            check("reference","bank_"+k+"_vs_"+rival,records["bank"][k],records[rival][k])
    s.adjust(tests)
    gates = {k:all(tests[n]["passed"] for n in group) for k,group in groups.items()}
    gates["device"] = gates["device"] and min(float(np.median(source[k]))
                         for k in ("local","reset_delta")) > .002
    success = all(v for k,v in gates.items() if k!="reference")
    verdict = ("UNINFORMATIVE DEVICE" if not gates["device"] else
               "PASS" if success else "HONEST NULL")
    return dict(n=len(source["local"]),verdict=verdict,gates=gates,groups=groups,
                source_medians={k:float(np.median(v)) for k,v in source.items()},
                means={k:{f:float(v.mean()) for f,v in r.items()} for k,r in records.items()},
                comparisons=tests)


def table(source,metrics):
    return dict(source={k:v.tolist() for k,v in source.items()},
                arms={a:{k:v.tolist() for k,v in vals.items()} for a,vals in metrics.items()})
