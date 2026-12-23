"""Matched selection budgets. Each estimator runs on a single history at a time
(vectorized over independent rows). Only explicit interventions exchange gates.
"""
from itertools import product
from time import perf_counter

import numpy as np

from common import Config, d, p, DEV, SITE_D, SIDES, verify_source
import estimator as x
import writer as w
import judge

FAMILIES = ("guided","strain","rational","simple","relax","blind","bank")
BUDGET = 12
LIMIT = .5


def grid(name):
    if name not in FAMILIES:
        raise ValueError(name)
    sizes = (.35,.45,.55)
    clocks = (2.5,4.,6.,9.)
    if name in ("simple","relax"):
        sizes = (.36,.75,1.50)
    if name=="bank":
        sizes,clocks = (.33,.435,.54),(3.,4.5,5.,6.5)
    return list(product(sizes,clocks))


def simple(e,c,q,site,steps):
    """The same information channel on an ordinary leaky strain accumulator."""
    state = np.zeros((3,e.torque.shape[1],d.N))
    gains = p.old.observer(1.,c.drag)[2]
    h = d.DT/steps

    def slope(y,u,g):
        v = p.model_slope(y,u,c)
        v[2] -= (1.-g)*.5*(y[0]@p.B.T)**2/(c.k0*c.knob)
        return v

    for u,z,g,k in zip(e.torque,e.observed,q,gains,strict=True):
        for _ in range(steps):
            a = slope(state,u,g)
            b = slope(state+.5*h*a,u,g)
            f = slope(state+.5*h*b,u,g)
            r = slope(state+h*f,u,g)
            state = state + (h/6)*(a+2*b+2*f+r)
        move = (z-state[0][:,d.VISIBLE])@k.T
        state[0] += move[:,:d.N]
        state[1] += move[:,d.N:]
    snap,_ = p.gaps(state,c,steps)
    return p.predict_probe(snap,c,site,steps)[0]


def predict(name,params,e,q,ref,site,steps=p.STEPS,reverse=False):
    a,tau = params
    if name=="bank":
        return x.bank(e,ref,a,tau,site,steps,reverse)[0]
    if name in ("simple","relax"):
        c = p.C("relax",a,Config.drag,tau)
        if name=="simple":
            return simple(e,c,q,site,steps)
        return p.predict(e,c,site,steps)
    if name in ("guided","rational"):
        law = "live" if name=="guided" else "rational"
        return w.predict(e,Config(a,tau),q,site,steps,law)
    if name in ("strain","blind"):
        return w.predict(e,Config(a,tau),np.ones_like(e.torque),site,steps,sense=name=="strain")
    raise ValueError(name)


def candidate(params,values):
    """One predeclared score over both twins. A failed ceiling is always visible."""
    m = {k:float(np.mean(v)) for k,v in values.items()}
    if not np.isfinite(list(m.values())).all():
        raise FloatingPointError("Nonfinite selection")
    bound = max(np.sqrt(m["balanced_"+s]) for s in SIDES)
    loss = m["side"]+max(m["difference_"+s] for s in SIDES)
    return dict(params=list(params),values=values,objective=loss,
                false_rms=float(bound),admissible=bool(bound<=LIMIT))


def select(items):
    if len(items)!=BUDGET or len({tuple(r["params"]) for r in items})!=BUDGET:
        raise ValueError("Unequal budgets")
    indices = range(len(items))
    admissible = [i for i in indices if items[i]["admissible"]]
    # If all settings violate the cap, retain the best unconstrained rival.
    def best(which,key):
        return min(which,key=lambda i:key(items[i]))
    objective = lambda row:row["objective"]
    return dict(index=best(admissible or indices,objective),feasible=len(admissible),
                unconstrained=best(indices,objective),
                local_only=best(indices,lambda row:np.mean(row["values"]["side"])),
                candidates=items)


def choose(reverse,times):
    e,private = d.listen(DEV,SITE_D)
    truth,_,work = d.measure(private,SITE_D)
    verify_source(work)
    t = perf_counter()
    ref = x.reference(e,SITE_D)
    q = x.gate(ref[2])
    times["reference_and_gate"] = perf_counter()-t
    settings,logs = {},{}
    fields = ["side"]+[kind+s for kind in ("difference_","balanced_") for s in SIDES]
    for name in (reversed(FAMILIES) if reverse else FAMILIES):
        t = perf_counter()
        choices = grid(name)
        results = {}
        for params in (reversed(choices) if reverse else choices):
            pred = predict(name,params,e,q,ref,SITE_D,reverse=reverse)
            record = judge.metrics(truth,{name:d.layout(pred)})[1][name]
            results[params] = candidate(params,{k:record[k].tolist() for k in fields})
        logs[name] = select([results[c] for c in choices])
        settings[name] = choices[logs[name]["index"]]
        times[name] = perf_counter()-t
        print("development complete",name,flush=True)
    return settings,dict(rows=private.rows,grids=logs)


def forecast(e,settings,site,steps,reverse,times):
    t = perf_counter()
    ref = x.reference(e,site,steps)
    q = x.gate(ref[2])
    times["reference_and_gate"] = perf_counter()-t
    t = perf_counter()
    cfg = Config(*settings["guided"])
    arms,logs = w.interventions(e,cfg,q,site,steps,reverse)
    times["guided_with_forks"] = perf_counter()-t
    t = perf_counter()
    arms["bank"],meta,raw = x.bank(e,ref,*settings["bank"],site,steps,reverse)
    times["bank_incremental"] = perf_counter()-t
    arms["equal_bank"] = np.mean(raw,axis=1)
    for j,kind in enumerate(d.TYPES):
        arms["filter_"+kind] = raw[:,j]
    names = FAMILIES[1:-1]
    for name in (reversed(names) if reverse else names):
        t = perf_counter()
        arms[name] = predict(name,settings[name],e,q,ref,site,steps)
        times[name] = perf_counter()-t
    t = perf_counter()
    for name in ("guided","strain","rational"):
        arms["anchor_"+name] = predict(name,(.45,6.),e,q,ref,site,steps)
    times["anchors"] = perf_counter()-t
    arms["zero"] = np.zeros_like(arms["guided"])
    return ({k:d.layout(v) for k,v in arms.items()},logs,
            dict(**ref[2],q=q,**meta))
