"""R-U8. Recompute the decisions, the rectangle obstructions and the physical checks."""
import numpy as np

from ..living.run import read
from ..living.study import require
from ..turn_code import study as u
from ..turn_code.score import check_slot
from . import reader, study as s

peak = u.rot.peak
ARMS = ("probe","repeat","raw_noise","mean","swapped","sum")


def prefix(data,mode,pre):
    ns = len(data["sites"])
    metrics = check_slot(pre,16,[3*i+j for i in range(ns) for j in (1,0,2)],mode)
    require(np.all(pre["K"][0]==(2. if mode=="double" else 1.)), "birth")
    prev = pre["F"][-1]
    for w in (s.WAITS if mode in ("live","fine") else s.WAITS[:1]):
        require(np.min(pre[f"F_{w}"]-prev)>=-1e-9,"idle loss")
        prev = pre[f"F_{w}"]
    return metrics


def audit(data,mode,w,pre,end):
    ns = len(data["sites"])
    m = len(u.PATTERNS)
    mirror = [i*m+u.PATTERNS.index((-a,-b)) for i in range(ns) for a,b in u.PATTERNS]
    out = check_slot(end,16,mirror,mode)
    require(np.array_equal(end["K"][0],pre[f"wait_{w}"][u.fork(ns)]),"fork")
    require(peak(end["F"][0]-pre[f"F_{w}"][u.fork(ns)])<1e-9,"capital at fork")
    sites = np.repeat(data["sites"],m,axis=0)
    L = u.rot.layout(data["table"])
    c = s.weights(L,sites[:,0])
    gain = c.sum(axis=1)
    require(gain.min()>0 and np.ptp(gain)<1e-12,"unit response")
    k = end["K"][-1]
    y = end["v"]/u.SCALE
    z = end["force"]/gain
    expected = np.zeros_like(y)
    expected[np.arange(len(k)),sites[:,2]] = u.circulation(sites,k)
    out.update(y_error=peak(y-expected),z_error=peak(z-(k*c).sum(axis=1)/gain),
               probe_work=float((end["post"]-end["pre"]).mean()),
               restore_work=float(end["cost"].mean()))
    require(max(out["y_error"],out["z_error"])<1e-9,"response law")
    require(np.array_equal(end["v"],end["repeat"]) and peak(z-z[mirror])<1e-9,"clone or reversal")
    require(peak(y[m-1::m])<reader.GUARD,"quiet")
    if mode in ("frozen","double"):
        require(peak(y)<reader.GUARD and peak(z-k[:,0])<reader.GUARD,"static")
    if mode=="live":
        require(max(peak(end[key+"_v"]/u.SCALE) for key in ("average","mean"))<reader.GUARD,"erasure")
        require(peak(end["transpose_v"]/u.SCALE+y)<1e-9,"reverse")
        require(peak(end["mean_force"]/gain-k.mean(axis=1))<1e-10,"mean strength")
        require(max(peak(end[key+"_force"]/gain-z) for key in ("average","transpose"))<1e-10,"even")
        out["replacement_work"] = {key:float((end[key+"_pre"]-end["pre"]).mean())
                                   for key in ("average","transpose","mean")}
    vals = np.stack([y[np.arange(len(k)),sites[:,2]],z,k.mean(axis=1)],axis=1)
    return out,vals.reshape(ns,m,3),float(gain[0])


def cases(data,values,gain):
    # Only the two scalar observations reach decide. Donor, sum and mean are ablations.
    rows = []
    knots = data["knots"]
    for w,other in zip(s.WAITS,reversed(s.WAITS)):
        for cue,batch in enumerate(values[w]):
            for j,(y,z,mean) in enumerate(batch[:4]):
                a = reader.decide(y,z,knots)
                b = reader.fixed(y,data["fixed"][0])
                raw = reader.decide(y,z,knots,u.EPS*u.SCALE/gain)
                donor = values[other][cue,j,1]
                additive = batch[4+j//2,0]+batch[6+j%2,0]-batch[8,0]
                rows.append(dict(id=len(rows),wait=w,cue=cue,truth=j,y=y,z=z,global_K=mean,
                                 probe=a,repeat=b,raw_noise=raw,mean=reader.decide(y,mean,knots),
                                 swapped=reader.decide(y,donor,knots),donor_wait=other,
                                 sum=reader.decide(additive,z,knots),additive=additive))
    return rows


def evaluate(data,values,gain):
    rows = cases(data,values,gain)
    bounds = dict(probe=reader.envelope(rows),repeat=reader.envelope(rows,False),
                  raw_noise=reader.envelope(rows,f=u.EPS*u.SCALE/gain))
    totals = {key:reader.totals(rows,key) for key in ARMS}
    for name in bounds:
        require(len(totals[name]["complete"])<=bounds[name]["maximum"],"information ceiling")
    by_wait = {str(w):{key:reader.totals([r for r in rows if r["wait"]==w],key)
                       for key in ARMS} for w in s.WAITS}
    n = len(totals["probe"]["complete"])
    cap = bounds["repeat"]["maximum"]
    return dict(rows=rows,totals=totals,by_wait=by_wait,bounds=bounds,
                raw_f=u.EPS*u.SCALE/gain,primary=n>cap,
                information=bounds["probe"]["maximum"]>cap,
                full=n==len(s.WAITS),gain=gain,
                sum_agrees=sum(r["probe"]["guess"]==r["sum"]["guess"] for r in rows),
                max_local_mean_gap=max(abs(r["z"]-r["global_K"]) for r in rows))


def decisions(result):
    return [[(r[k]["guess"],r[k]["robust"]) for k in ARMS] for r in result["rows"]]


def conflicts(result):
    return {k:[r["waits"] for r in v["conflicts"]] for k,v in result["bounds"].items()}


def summary(folder):
    data = read(folder,"design")
    require(all(np.array_equal(data[k],v) for k,v in s.design().items()),"design mismatch")
    pre = {m:read(folder,"prefix_"+m) for m in u.MODES}
    start = {m:prefix(data,m,pre[m]) for m in u.MODES}
    checks = {}
    vals = {"live":{},"fine":{}}
    for w in s.WAITS:
        arms,metrics = {},{}
        for m in (u.MODES if w==s.WAITS[0] else ("live","fine")):
            arms[m] = read(folder,f"{m}_{w}")
            metrics[m],v,gain = audit(data,m,w,pre[m],arms[m])
            if m in vals:
                vals[m][w] = v
        gap = peak(arms["live"]["K"][-1]-arms["fine"]["K"][-1])
        dy,dz,_ = np.max(np.abs(vals["live"][w]-vals["fine"][w]),axis=(0,1))
        require(max(gap,dy,dz)<1e-6,"refinement")
        checks[str(w)] = dict(max_K=gap,max_y=dy,max_z=dz,arms=metrics)
    result = evaluate(data,vals["live"],gain)
    fine = evaluate(data,vals["fine"],gain)
    require(decisions(result)==decisions(fine) and conflicts(result)==conflicts(fine),"unstable")
    return dict(tier="PRELIMINARY / EXPLORATORY",prefixes=start,checks=checks,
                knots=data["knots"].tolist(),stable=True,**result)
