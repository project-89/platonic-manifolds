"""Observation-guided coupling dynamics. Only the conditioning update changes."""
from dataclasses import replace

import numpy as np

from common import Config, d, p

B, old = p.B, p.old


def scalar_gate(q, weights):
    """Scalar with the same instantaneous suppression on this state."""
    total = weights.sum(axis=1,keepdims=True)
    return np.divide((weights*q).sum(axis=1,keepdims=True),total,
                     out=q.mean(axis=1,keepdims=True),where=total>0.)


def slope(y,u,c,q,scalar=False,account=False):
    x,v,k = y
    if np.any(k<=0.):
        raise FloatingPointError("Nonpositive strength")
    angle = x@B.T
    agree = np.cos(angle)
    eta,leak = old.rates(c)
    if c.kind=="live":
        gain = old.ratio(k)
    elif c.kind in ("rational","tangent"):
        gain = k/(old.half_saturation(c)+k)
    else:
        raise ValueError(c.kind)
    if scalar:
        q = scalar_gate(q,gain*(1-agree))
    extra = (1-q)*(1-agree)
    dk = eta*(gain*(agree+extra)-leak*k)
    dv = u-c.drag*v-(k*np.sin(angle))@B
    power = None
    if account:
        if c.kind!="live":
            raise ValueError("CLR ledger only")
        passive = eta*(gain*agree-leak*k)
        power = np.stack([np.sum(u*v,axis=1),c.drag*np.sum(v*v,axis=1),
                          np.sum(passive**2/(eta*gain),axis=1),
                          np.sum(passive*extra,axis=1)])
    return np.stack([v,dv,dk]),power


def step(y,u,c,q,h,scalar=False,account=False):
    a,w1 = slope(y,u,c,q,scalar,account)
    b,w2 = slope(y+.5*h*a,u,c,q,scalar,account)
    f,w3 = slope(y+.5*h*b,u,c,q,scalar,account)
    g,w4 = slope(y+h*f,u,c,q,scalar,account)
    y = y+(h/6)*(a+2*b+2*f+g)
    if not np.isfinite(y).all() or np.any(y[2]<=0.):
        raise FloatingPointError("Invalid state")
    return y,(h/6)*(w1+2*w2+2*w3+w4) if account else None


def drive(e,cfg,gate,steps=p.STEPS,*,law="live",scalar=False,account=False,sense=True):
    """gate[t] was computed before reading the sample at the end of tick t."""
    c = p.C(law,cfg.k,cfg.drag,cfg.tau)
    y = np.zeros((3,e.torque.shape[1],d.N))
    y[2].fill(c.k0)
    gains = old.observer(c.k0,c.drag)[2]
    if gate.shape != e.torque.shape or not np.all((0<=gate)&(gate<=1)):
        raise ValueError("Invalid control signal")
    if account:
        initial = p.score(y,c)
        work = np.zeros((5,y.shape[1]))
        strain,links = [],[]
    for u,z,g,q in zip(e.torque,e.observed,gains,gate,strict=True):
        if account:
            strain.append(1.-np.cos(y[0]@B.T))
            links.append(y[2].copy())
        for _ in range(steps):
            y,w = step(y,cfg.scale*u,c,q,d.DT/steps,scalar,account)
            if account:
                work[:4] += w
        if sense:
            if account:
                before = old.mechanical(y)
            move = (cfg.scale*z-y[0][:,d.VISIBLE])@g.T
            y[0] += move[:,:d.N]
            y[1] += move[:,d.N:]
            if account:
                work[4] += old.mechanical(y)-before
    if not account:
        return y,{}
    # The gate power is signed. Measurement jumps change x,v at fixed K.
    delta = p.score(y,c)-initial
    residual = delta+work[0]-work[1:].sum(axis=0)
    return y,dict(drive=np.vstack([work,delta,residual]),
                  strain=np.stack(strain),links=np.stack(links))


def free(y,cfg,site,steps=p.STEPS,law="live",account=False):
    """Ordinary writing resumes at release for all live and rational arms."""
    c = p.C(law,cfg.k,cfg.drag,cfg.tau)
    snap,balance = p.gaps(y,c,steps,account)
    values,probe = p.predict_probe(snap,c,site,steps,account,scale=cfg.scale)
    return values/cfg.scale,dict(snapshots=snap,gaps=balance,probe=probe) if account else {}


def predict(e,cfg,q,site,steps=p.STEPS,law="live",**kw):
    y,_ = drive(e,cfg,q,steps,law=law,**kw)
    return free(y,cfg,site,steps,law)[0]


def frozen(e,cfg,site,steps=p.STEPS):
    c = p.C("frozen",cfg.k,cfg.drag)
    scaled = replace(e,torque=cfg.scale*e.torque,observed=cfg.scale*e.observed)
    y,_ = old.assimilate(scaled,c,steps)
    return free(y,cfg,site,steps,"frozen")[0]


def pair_gate(q,twin):
    """Diagnostic exchange of the control channel only. No averaging across devices."""
    if twin not in (1,2):
        raise ValueError(twin)
    x = q.reshape(len(q),-1,3,2,d.N).copy()
    x[:,:,[0,twin]] = x[:,:,[twin,0]]
    return x.reshape(q.shape)


def interventions(e,cfg,q,site,steps=p.STEPS,reverse=False):
    release,logs = drive(e,cfg,q,steps,account=True)
    keep = release.copy()
    primary,post = free(release,cfg,site,steps,account=True)
    logs.update(post)
    logs["release"] = release

    def moved(shift):
        y = release.copy()
        y[2] = np.roll(y[2],shift,axis=1)
        return y

    swap = moved(d.N//2)
    restored = swap.copy()
    restored[2] = np.roll(swap[2],-d.N//2,axis=1)
    flat = release.copy()
    flat[2] = flat[2].mean(axis=1,keepdims=True)
    ones = np.ones_like(q)
    arms = {
        "matched_strain": lambda: predict(e,cfg,ones,site,steps),
        "force_only": lambda: predict(e,cfg,ones,site,steps,sense=False),
        "scalar": lambda: predict(e,cfg,q,site,steps,scalar=True),
        "mean_gate": lambda: predict(e,cfg,np.broadcast_to(q.mean(2,keepdims=True),q.shape),site,steps),
        "gate_shared": lambda: predict(e,cfg,pair_gate(q,1),site,steps),
        "gate_instant": lambda: predict(e,cfg,pair_gate(q,2),site,steps),
        "bounded_off": lambda: predict(e,cfg,np.zeros_like(q),site,steps),
        "tangent": lambda: predict(e,cfg,q,site,steps,law="tangent"),
        "matched_rational": lambda: predict(e,cfg,q,site,steps,law="rational"),
        "frozen_match": lambda: frozen(e,cfg,site,steps),
        "stop": lambda: free(release,cfg,site,steps,"frozen")[0],
        "swapped": lambda: free(swap,cfg,site,steps)[0],
        "uniform": lambda: free(flat,cfg,site,steps)[0],
        "restored": lambda: free(restored,cfg,site,steps)[0],
    }
    result = {"guided":primary}
    for name in (reversed(arms) if reverse else arms):
        result[name] = arms[name]()
    if not (np.array_equal(release,keep) and np.array_equal(restored,keep)
            and np.array_equal(result["restored"],primary)):
        raise ValueError("Release or restoration mismatch")
    return result,logs
