"""Reconstruct observations and compare complete conditions as well as individual histories."""
import numpy as np

from ..living.run import read
from ..living.study import require
from ..second_probe import reader, score as prior, study as base
from ..turn_code import study as u
from ..turn_code.score import check_slot
from . import study as s

peak = u.rot.peak
M = len(u.PATTERNS)
ARMS = ("local","remote","clock","repeat","global","matched","far","swapped","sum")
BOUNDS = ("local","remote","clock","repeat","global","matched","far")


def check_prefix(data,mode,initial,waits,pre):
    mirror = [3*i+j for i in range(len(data["sites"])) for j in (1,0,2)]
    out = check_slot(pre,len(data["table"]),mirror,mode)
    require(np.all(pre["K"][0]==initial),"birth")
    prev = pre["F"][-1]
    for w in waits:
        require(np.min(pre[f"F_{w}"]-prev)>=-1e-9,"idle loss")
        prev = pre[f"F_{w}"]
    return out


def audit(data,mode,w,pre,end):
    checks,reference,gain = prior.audit(data,mode,w,pre,end)
    L = u.rot.layout(data["table"])
    sites = np.repeat(data["sites"],M,axis=0)
    remote = np.repeat(data["remote"],M)
    k = end["K"][-1]
    mean = k.mean(axis=1)
    matched = end["matched_K"]
    require(np.array_equal(matched,s.equalize(k)) and matched.min()>0 and
            peak(matched.mean(axis=1)-s.TARGET)<1e-12,"matched mean")
    require(peak(np.ptp(matched-k,axis=1))<1e-12,"uniform shift")
    require(max(peak((end[tag+"_v"]-end["v"])/u.SCALE) for tag in ("remote","matched","far"))<1e-9,
            "direction under shift or clone order")
    for tag,tap,bonds in [("remote",remote,k),("matched",sites[:,0],matched),("far",remote,matched)]:
        c = base.weights(L,tap)
        require(peak(c.sum(axis=1)-gain)<1e-12,"restoring units")
        require(peak((end[tag+"_force"]-(bonds*c).sum(axis=1))/gain)<1e-9,"restoring formula")
    delta = s.TARGET-mean
    for tag,raw in [("matched","force"),("far","remote_force")]:
        require(peak((end[tag+"_force"]-end[raw])/gain-delta)<1e-9,"shift response")
    checks.update(remote_cost=float(end["remote_cost"].mean()),
                  intervention=float((end["matched_pre"]-end["pre"]).mean()),
                  matched_y_cost=float((end["matched_post"]-end["matched_pre"]).mean()),
                  matched_z_cost=float(end["matched_cost"].mean()),far_cost=float(end["far_cost"].mean()))
    y,z,_ = reference.reshape(-1,3).T
    ym = end["matched_v"][np.arange(len(k)),sites[:,2]]/u.SCALE
    columns = [y,z,end["remote_force"]/gain,mean,ym,end["matched_force"]/gain,end["far_force"]/gain]
    vals = np.stack(columns,axis=1).reshape(len(data["sites"]),M,-1)
    return checks,vals


def cases(data,values):
    # Each fixed decoder uses y and just the named scalar, with common calibration.
    knots = data["knots"]
    rows = []
    for i,name in enumerate(s.BIRTH):
        for j,w in enumerate(s.WAITS):
            clock = float(np.interp(w,u.WAITS,knots[:,1]))
            for cue,batch in enumerate(values[name,w]):
                for truth,(y,z,remote,mean,ym,zm,far) in enumerate(batch[:4]):
                    donor = values[list(s.BIRTH)[(i+1)%3],w][cue,truth,1]
                    additive = batch[4+truth//2,0]+batch[6+truth%2,0]-batch[8,0]
                    readings = dict(local=(y,z),remote=(y,remote),matched=(ym,zm),far=(ym,far),
                                    swapped=(y,donor),sum=(additive,z))
                    pred = {key:reader.decide(*obs,knots) for key,obs in readings.items()}
                    pred["global"] = reader.decide(y,mean,knots)
                    pred["clock"] = reader.fixed(y,clock)
                    pred["repeat"] = reader.fixed(y,data["fixed"][0])
                    rows.append(dict(id=len(rows),cell=i*len(s.WAITS)+j,start=name,wait=w,
                                     cue=cue,truth=truth,y=y,z=z,remote_z=remote,mean=mean,
                                     matched_y=ym,matched_z=zm,far_z=far,clock_cut=clock,
                                     donor=donor,added_y=additive,pred=pred))
    return rows


def totals(rows,arm):
    correct = [r for r in rows if r["pred"][arm]["guess"]==r["truth"]]
    safe = [r for r in correct if r["pred"][arm]["robust"]]
    failed = [r for r in rows if r["pred"][arm]["guess"]!=r["truth"] or not r["pred"][arm]["robust"]]
    def complete(key):
        return sorted({r[key] for r in rows}-{r[key] for r in failed})
    return dict(n=len(rows),clean=len(correct),robust=len(safe),
                ties=sum(r["pred"][arm]["guess"]==-1 for r in rows),
                cells=complete("cell"),waits=complete("wait"))


def envelope(rows,arm):
    # Inherited graph uses "wait" as its grouping label. Here it denotes a birth × wait cell.
    z = dict(local="z",remote="remote_z",matched="matched_z",far="far_z",
             repeat="y",clock="wait",**{"global":"mean"})[arm]
    y = "matched_y" if arm in ("matched","far") else "y"
    projected = [dict(id=r["id"],cue=r["cue"],truth=r["truth"],wait=r["cell"],
                      y=r[y],z=r[z]) for r in rows]
    # Wait codes are separated by 16, so the clock graph conflicts only at identical waits.
    return reader.envelope(projected)


def panel(rows):
    out = {arm:totals(rows,arm) for arm in ARMS}
    ceilings = {arm:envelope(rows,arm) for arm in BOUNDS}
    for arm,bound in ceilings.items():
        require(len(out[arm]["cells"])<=bound["maximum"],"coverage contradiction")
    return dict(scores=out,bounds=ceilings)


def verdict(panel):
    t,b = panel["scores"],panel["bounds"]
    def count(arm):
        return len(t[arm]["cells"])
    transfer = count("local")>max(count("clock"),count("repeat"))
    return dict(transfer=transfer,
                specific=transfer and count("local")>max(count("remote"),count("global")),
                more_robust=t["local"]["robust"]>max(t[a]["robust"] for a in ("clock","repeat")),
                beats_any_clock=count("local")>b["clock"]["maximum"],
                information=b["local"]["maximum"]>b["clock"]["maximum"],
                matched_specific=count("matched")>count("far"))


def evaluate(data,values):
    rows = cases(data,values)
    changed = panel([r for r in rows if r["start"]!="unit"])
    all_rows = panel(rows)
    cells = []
    for i in sorted({r["cell"] for r in rows}):
        subset = [r for r in rows if r["cell"]==i]
        first = subset[0]
        cells.append(dict(cell=i,start=first["start"],wait=first["wait"],
                          scores={arm:totals(subset,arm) for arm in ARMS}))
    diagonals = []
    for w in s.WAITS[1:-1]:
        group = [r for r in rows if r["wait"]+s.SHIFTS[r["start"]]==w]
        require(len(group)==36,"matched diagonal")
        silent = [values[name,w-s.SHIFTS[name]][:,8,3] for name in s.BIRTH]
        require(peak(np.ptp(silent,axis=0))<1e-8,"quiet equal means")
        diagonals.append(dict(w=w,ids=[r["id"] for r in group],
                              quiet_spread=peak(np.ptp(silent,axis=0)),
                              mean_span=float(np.ptp([r["mean"] for r in group])),
                              early=[float(batch[0,4,0]) for batch in
                                     [values[name,w-s.SHIFTS[name]] for name in s.BIRTH]]))
    by_start = {name:{arm:totals([r for r in rows if r["start"]==name],arm) for arm in ARMS}
                for name in s.BIRTH}
    return dict(rows=rows,cells=cells,changed=changed,pooled=all_rows,by_start=by_start,
                verdict=verdict(changed),diagonals=diagonals)


def decisions(result):
    return [[(r["pred"][a]["guess"],r["pred"][a]["robust"]) for a in ARMS] for r in result["rows"]]


def conflicts(result):
    return [[p["waits"] for p in result[group]["bounds"][arm]["conflicts"]]
            for group in ("changed","pooled") for arm in BOUNDS]


def summary(folder):
    data = read(folder,"design")
    require(all(np.array_equal(data[k],v) for k,v in s.design().items()),"design")
    vals = {"live":{},"fine":{}}
    checks = {}
    for mode,name,initial,waits in s.arms():
        key = mode+"_"+name
        pre = read(folder,"prefix_"+key)
        checks[key] = dict(prefix=check_prefix(data,mode,initial,waits,pre),ends={})
        for w in waits:
            end = read(folder,key+f"_{w}")
            metrics,v = audit(data,mode,w,pre,end)
            checks[key]["ends"][str(w)] = metrics
            if mode in vals:
                vals[mode][name,w] = v
            if mode=="live":
                fine = read(folder,f"fine_{name}_{w}")
                dk = peak(end["K"][-1]-fine["K"][-1])
                dv = peak(v-vals["fine"][name,w])
                require(max(dk,dv)<1e-6,"refinement")
                metrics.update(max_K=dk,max_read=dv)
    report = evaluate(data,vals["live"])
    fine = evaluate(data,vals["fine"])
    require(decisions(report)==decisions(fine) and conflicts(report)==conflicts(fine),"unstable")
    return dict(tier="PRELIMINARY / EXPLORATORY",checks=checks,stable=True,**report)
