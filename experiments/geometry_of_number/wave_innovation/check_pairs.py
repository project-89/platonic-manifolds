"""Independent implementation of the prespecified tests using only raw trajectories."""
import json
from pathlib import Path

import numpy as np
from scipy.stats import binom

RESULTS = Path(__file__).resolve().parents[3]/"results/geometry_of_number/wave_innovation"


def power(y):
    return (y.reshape(len(y),-1)**2).mean(axis=1)


def rms(y):
    return np.sqrt(power(y))


def loss(y,target,floor=.001):
    return power(y-target)/(power(target)+floor*floor)


def response(y):
    return (y[...,0,:]-y[...,1,:])/.16


def contrast(y):
    h = response(y)
    return h[:,:,0]-h[:,:,1]


def rebuild(data,arms,record):
    target = data["free"]
    n = len(target)
    true = contrast(target)
    reset = contrast(data["rest"])
    answers = {name:contrast(wave) for name,wave in arms.items()}
    guided = answers["guided"]
    controls = {"shared":1,"instant":2}
    groups = {}
    rows = {}

    def add(group,name,a,b,margin=.98):
        if name in rows or len(a)!=n or len(b)!=n:
            raise ValueError(name)
        count = np.count_nonzero(a<margin*b)
        other = np.count_nonzero(b<margin*a)
        groups.setdefault(group,set()).add(name)
        rows[name] = dict(wins=count,reverse=other,near_ties=n-other-count,n=n,
                          factor=margin,mean_first=a.mean(),mean_second=b.mean(),
                          p=binom.sf(count-1,n,.5))

    def endpoint(arm,key):
        def form(t):
            if key=="side":
                return t[:,0]
            if key=="gap120":
                return t[:,0,-1]
            return t[:,0]-t[:,controls[key.split("_")[-1]]]
        return loss(form(answers[arm]),form(true))

    def compare(group,key,rivals):
        for rival in rivals.split():
            add(group,key+"_vs_"+rival,endpoint("guided",key),endpoint(rival,key))

    for key,j in controls.items():
        add("device",key+"_below_local",rms(true[:,j]),rms(true[:,0]),.8)
        add("controls","false_"+key,rms(guided[:,j]-true[:,j]),rms(true[:,0]),.5)
        add("controls","late_false_"+key,rms(guided[:,j,-1]-true[:,j,-1]),
            np.sqrt(power(true[:,0,-1])+1e-6),.5)
        compare("discrimination","difference_"+key,"bounded_off strain matched_strain")
        add("discrimination","difference_"+key+"_vs_zero",endpoint("guided","difference_"+key),
            endpoint("zero","difference_"+key),.75)

        def assignment(guess,indices):
            return power(guess[:,indices]-true[:,[0,j]])/(power(true[:,0]-true[:,j])+1e-6)
        own = assignment(guided,[0,j])
        add("sensor_exchange","swap_history_"+key,own,assignment(guided,[j,0]))
        add("gate_exchange","swap_gate_"+key,own,assignment(answers["gate_"+key],[0,j]))
    add("device","motion_below_reset",rms(true[:,0]-reset[:,0]),rms(reset[:,0]),.8)
    for label,view,sd in (("probe",response,.001),("wave",lambda v:v[...,:2,:],.015)):
        base = view(target[:,0])
        add("tracking",label+"_vs_zero",loss(view(arms["guided"][:,0]),base,sd),
            loss(np.zeros_like(base),base,sd))
    compare("local","side","blind strain force_only bounded_off matched_strain zero")
    compare("late","gap120","strain zero")
    compare("locality","side","frozen_match swapped uniform")
    for k in ("side","difference_instant","difference_shared"):
        compare("locality",k,"scalar mean_gate")
        compare("specific",k,"simple rational relax matched_rational tangent")
        compare("direct",k,"bank")
        for rival in ("equal_bank","zero"):
            add("reference","bank_"+k+"_vs_"+rival,endpoint("bank",k),endpoint(rival,k))

    if len(rows)!=62 or set(rows)!=set(record["comparisons"]):
        raise ValueError("Unexpected family of tests")
    order = sorted(rows,key=lambda k:rows[k]["p"])
    adjusted = np.minimum(1.,np.maximum.accumulate(
        np.arange(len(rows),0,-1)*np.array([rows[k]["p"] for k in order])))
    for name,a in zip(order,adjusted,strict=True):
        item = rows[name]
        item["p_holm"] = a
        item["passed"] = bool(a<=.05 and item["mean_first"]<item["mean_second"]*item["factor"])
        for field,value in item.items():
            stored = record["comparisons"][name][field]
            if field in ("p","p_holm","mean_first","mean_second"):
                np.testing.assert_allclose(stored,value,rtol=2.e-12,atol=0.,err_msg=name+" "+field)
            elif value!=stored:
                raise ValueError((name,field))
    gates = {k:all(rows[n]["passed"] for n in tests) for k,tests in groups.items()}
    if min(np.median(rms(y[:,0])) for y in (true,reset))<=.002:
        gates["device"] = False
    verdict = "PASS" if all(v for k,v in gates.items() if k!="reference") else "HONEST NULL"
    if not gates["device"]:
        verdict = "UNINFORMATIVE DEVICE"
    if gates!=record.get("nominal_gates",record["gates"]) or verdict!=record.get("nominal_verdict",record["verdict"]):
        raise ValueError("Wrong gates or headline")
    return gates,{k:r["passed"] for k,r in rows.items()}


def main():
    report = json.loads((RESULTS/"summary.json").read_bytes())
    decisions = []
    for tag,key in (("base","final"),("fine","fine")):
        prefix = tag+"_forecast_"
        arms = {}
        for path in sorted(RESULTS.glob(prefix+"*.npz")):
            with np.load(path,allow_pickle=False) as f:
                arms[path.stem[len(prefix):]] = f["y"]
        with np.load(RESULTS/(tag+"_targets.npz"),allow_pickle=False) as f:
            if len(f["free"])!=128 or len(arms)!=29:
                raise ValueError("Incomplete archive")
            state = rebuild(dict(f),arms,report[key])
            decisions.append(state)
            print(tag,"128 paired devices, 29 arms, 62 raw comparisons verified")
    final = report["final"]
    change = decisions[0]!=decisions[1]
    expected = "WITHHELD (step sensitivity)" if change else final["nominal_verdict"]
    if final["verdict"]!=expected:
        raise ValueError("Refinement decision")
    print("Final decision verified",expected)


if __name__=="__main__":
    main()
