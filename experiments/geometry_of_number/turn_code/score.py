"""Blind-to-time decoding and separate, schedule-informed diagnostics for R-U7."""
from itertools import combinations

import numpy as np

from ..living.run import read
from ..living.study import require
from . import study as u

GUARD = 1e-12  # numerical tie guard in units of distance to a decision midpoint
peak = u.rot.peak


def decode(y, centers):
    """Nearest of four real templates. The sole input beyond fixed centers is one scalar."""
    dist = np.abs(y-centers)
    j = int(np.argmin(dist))
    radius = float(np.min(np.abs(y-(np.delete(centers,j)+centers[j])/2)))
    if np.sum(dist==dist[j]) != 1 or radius <= GUARD:
        return -1,0.
    return j,radius


def classify(y, a, b):
    return decode(y,np.array([a+b,a-b,-a+b,-a-b]))


def check_slot(x,n,mirror,mode):
    q,k,F = (x[key] for key in ("q","K","F"))
    initial = u.rot.initial(len(mirror),n)
    require(np.all(q[[0,7]]==initial) and peak(u.rot.dot(q,q)-1)<1e-12,"rotors")
    require(k.min()>0,"bond domain")
    if mode in ("frozen","double"):
        require(np.all(k==(2. if mode=="double" else 1.)), "frozen drift")
    else:
        require(np.all(np.max(np.abs(k[-1]-k[0]),axis=1)>0), "no adaptation")
    dk = k.reshape(*k.shape[:2],n,n).swapaxes(-1,-2).reshape(k.shape)
    require(peak(dk-k[:,mirror])<1e-9,"mirror weights")
    delta = np.diff(F,axis=0)
    work = delta[[0,2,4,6]]
    require(peak(work-work[:,mirror])<1e-9,"mirror work")
    free = float(delta[[1,3,5]].min())
    require(free >= -1e-9,"free loss")
    return dict(min_K=float(k.min()),min_free=free,mean_work=work.mean(axis=1).tolist(),
                mirror=peak(dk-k[:,mirror]))


def audit_prefix(data,mode,pre):
    n,ns = len(data["table"]),len(data["sites"])
    mirror = [3*i+j for i in range(ns) for j in (1,0,2)]
    out = check_slot(pre,n,mirror,mode)
    require(np.all(pre["K"][0]==(2. if mode=="double" else 1.)), "birth")
    previous = pre["F"][-1]
    for w in sorted(set(w for w,_ in u.configurations(mode))):
        require(np.min(pre[f"F_{w}"]-previous)>=-1e-9, "quiet loss")
        previous = pre[f"F_{w}"]
    return out


def audit_end(data,mode,pre,end,w,bg):
    n,ns = len(data["table"]),len(data["sites"])
    sites = np.repeat(data["sites"],len(u.PATTERNS),axis=0)
    mirror = [i*len(u.PATTERNS)+u.PATTERNS.index((-s,-t))
              for i in range(ns) for s,t in u.PATTERNS]
    out = check_slot(end,n,mirror,mode)
    base = pre[f"wait_{w}"][u.fork(ns)]
    start = end["K"][0]
    work = end["F"][0]-pre[f"F_{w}"][u.fork(ns)]
    require(np.array_equal(start,u.shift(base,bg)), "fork mismatch")
    require(np.max(np.ptp(start-base,axis=1))<1e-12 and peak(work-work[mirror])<1e-9,"shift")
    if bg!="natural":
        require(peak(start.mean(axis=1)-u.MEANS[bg])<1e-12,"shifted mean")
    else:
        require(peak(work)<1e-9,"natural work")
    out.update(intervention=float(work.mean()),probe=float((end["post"]-end["pre"]).mean()),
               before_late_alone=float(start[6].mean()))
    v = end["v"]/u.SCALE
    direct = u.circulation(sites,end["K"][-1])
    expected = np.zeros_like(v)
    expected[np.arange(len(v)),sites[:,2]] = direct
    require(peak(v-expected)<1e-9, "circulation")
    if mode=="live":
        require(peak(end["transpose_v"]/u.SCALE+v)<1e-9,"reversal")
        require(max(peak(end[key+"_v"]/u.SCALE) for key in ("average","mean"))<GUARD,"average")
        out["replacement_work"] = {key:float((end[key+"_pre"]-end["pre"]).mean())
                                   for key in ("average","mean","transpose")}
    if mode in ("frozen","double"):
        require(peak(v)<GUARD,"frozen read")
    out["formula_error"] = peak(v-expected)
    return out, v[np.arange(len(v)),sites[:,2]].reshape(ns,len(u.PATTERNS))


def rows(values, calibration):
    # Select the development reader before looking at any same-schedule controls.
    predictions = [[classify(y,*calibration) for y in batch[:4]] for batch in values]
    records = []
    for i,batch in enumerate(values):
        centers = np.array([batch[4+j//2]+batch[6+j%2]-batch[8] for j in range(4)])
        a,b = (batch[4]-batch[5])/2,(batch[6]-batch[7])/2
        for j,(s,t) in enumerate(u.PAIRS):
            y = float(batch[j])
            winner,rad = predictions[i][j]
            oracle,r_oracle = decode(y,centers)
            guess,rs = classify(centers[j],*calibration)
            records.append(dict(cue=i,truth=j,signal=y,guess=winner,radius=rad,
                                hit=winner==j,robust=winner==j and rad>u.EPS+GUARD,
                                local=oracle,local_hit=oracle==j,
                                local_robust=oracle==j and r_oracle>u.EPS+GUARD,
                                early=float(a),late=float(b),summed=float(centers[j]),sum_guess=guess,
                                sum_robust=guess==j and rs>u.EPS+GUARD,
                                sign_copy=0 if y>GUARD else 3 if y < -GUARD else -1,
                                register=u.PAIRS.index((s,t))))
    return records


def witness(items, cross_wait=False):
    """Closest pair of distinct truths at one cue. Use labels only after measurement."""
    pairs = [(abs(a["signal"]-b["signal"]),i,j) for (i,a),(j,b) in combinations(enumerate(items),2)
             if a["cue"]==b["cue"] and a["truth"]!=b["truth"]
             and (not cross_wait or a["wait"]!=b["wait"])]
    gap,i,j = min(pairs)
    a,b = items[i],items[j]
    return dict(left=[a[k] for k in ("wait","cue","truth","signal")],
                right=[b[k] for k in ("wait","cue","truth","signal")],
                radius=gap/2, midpoint=(a["signal"]+b["signal"])/2, ambiguous=gap<=2*u.EPS)


def totals(items):
    return dict(n=len(items), exact=sum(r["hit"] for r in items), robust=sum(r["robust"] for r in items),
                ties=sum(r["guess"]<0 for r in items), sign_copy=sum(r["truth"]==r["sign_copy"] for r in items),
                register=sum(r["register"]==r["truth"] for r in items),
                summed_agrees=sum(r["guess"]==r["sum_guess"] for r in items),
                local=sum(r["local_hit"] for r in items), local_robust=sum(r["local_robust"] for r in items),
                peak_interaction=max(abs(r["signal"]-r["summed"]) for r in items))


def summary(folder):
    data = read(folder,"design")
    require(all(np.array_equal(data[k],v) for k,v in u.design().items()),"design mismatch")
    pre = {m:read(folder,"prefix_"+m) for m in u.MODES}
    checks = {m:audit_prefix(data,m,v) for m,v in pre.items()}
    cal = data["calibration"]
    equal = [classify(cal[0]*(s+t),*cal)[0] for s,t in u.PAIRS]
    require(equal==[0,-1,-1,3],"equal-gain control")
    cases, natural = {}, []
    for w,bg in u.configurations("live"):
        name = f"{bg}_{w}"
        arms,metrics,vals = {},{},{}
        for m in u.MODES:
            if (w,bg) not in u.configurations(m):
                continue
            arms[m] = read(folder,m+"_"+name)
            metrics[m],vals[m] = audit_end(data,m,pre[m],arms[m],w,bg)
        kgap = peak(arms["live"]["K"][-1]-arms["fine"]["K"][-1])
        ygap = peak(vals["live"]-vals["fine"])
        require(max(kgap,ygap)<1e-6,"refinement")
        records = [dict(r,wait=w) for r in rows(vals["live"],cal)]
        fine = rows(vals["fine"],cal)
        stable = all((r["guess"], r["robust"])==(t["guess"], t["robust"])
                     for r,t in zip(records,fine))
        sign_stable = all((r["signal"]>u.EPS, r["signal"] < -u.EPS) ==
                          (t["signal"]>u.EPS, t["signal"] < -u.EPS) for r,t in zip(records,fine))
        sums = totals(records)
        cases[name] = dict(checks=metrics, max_K_change=kgap, max_y_change=ygap,
                           stable=stable,sign_stable=sign_stable, fine_late=[r["late"] for r in fine],
                           rows=records,within_wait=witness(records), totals=sums)
        if bg=="natural":
            natural.extend(records)
    groups = {}
    for label, waits in [("interior",u.PRIMARY),("extended",u.WAITS[len(u.PRIMARY):]),("all",u.WAITS)]:
        subset = [r for r in natural if r["wait"] in waits]
        sums = totals(subset)
        groups[label] = dict(**sums,cross_wait=witness(subset,True),
                             passed=sums["robust"]==sums["n"] and all(cases[f"natural_{w}"]["stable"] for w in waits))
    contrasts = {}
    for w in u.CROSS:
        low,high = [cases[f"{name}_{w}"]["rows"] for name in ("low","high")]
        lo,hi=cases[f"low_{w}"],cases[f"high_{w}"]
        contrasts[str(w)] = dict(sign_stable=lo["sign_stable"] and hi["sign_stable"],
                                 min_fine_gap=min(a-b for a,b in zip(lo["fine_late"],hi["fine_late"])),
                                 min_solitary_gap=min(a["late"]-b["late"] for a,b in zip(low,high)),
                                 low_late_wins=sum(r["signal"]*u.PAIRS[r["truth"]][1]>u.EPS for r in low if r["truth"] in (1,2)),
                                 high_early_wins=sum(r["signal"]*u.PAIRS[r["truth"]][0]>u.EPS for r in high if r["truth"] in (1,2)))
    return dict(tier="PRELIMINARY / EXPLORATORY", calibration=cal.tolist(),
                prefixes=checks, equal=equal, cases=cases, groups=groups, contrasts=contrasts,
                background=all(v["sign_stable"] and min(v["min_fine_gap"],v["min_solitary_gap"])>u.EPS
                               and v["low_late_wins"]==v["high_early_wins"]==6
                               for v in contrasts.values()))
