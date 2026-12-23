"""Causal elastic reference, signed softening evidence, and direct mixture rival."""
from dataclasses import dataclass

import numpy as np
from scipy.special import expit, softmax

from common import d, p

N, B, DT = d.N, p.B, d.DT
X,V,Z,L = slice(0,8),slice(8,16),slice(16,24),slice(24,28)
A,G,WIDTH = 28,29,30
PAIR = np.tile(np.eye(4),(2,1))
EYE = np.eye(WIDTH)
H = EYE[list(d.VISIBLE)]
R = np.eye(4)*d.SIGMA**2
Q = np.diag(np.repeat([0.,.0015**2,0.],[8,8,14]))
INITIAL = np.diag(np.repeat([0.,.058**2,.13**2,.116**2],[24,4,1,1]))


@dataclass(frozen=True)
class MaterialModel:
    kind: str
    cost: float = .435
    tau: float = 5.


REFERENCE = MaterialModel("instant")


def fields(y):
    stretch = y[:,X]@B.T
    alpha,drag = np.exp(y[:,A:A+1]),np.exp(y[:,G:G+1])
    k = np.exp(y[:,L]@PAIR.T-y[:,Z])
    root = np.sqrt(1+alpha*stretch**2)
    tension = k*stretch/root
    drive = k*stretch**2/(1+root)
    return stretch,alpha,drag,k,root,tension,drive


def rhs(y,u,c):
    _,_,drag,_,_,tension,drive = fields(y)
    v = y[:,V]
    rate = np.zeros_like(y)
    rate[:,X] = v
    rate[:,V] = u - drag*v - tension@B
    if c.kind=="local":
        rate[:,Z] = (drive/c.cost-y[:,Z])/c.tau
    elif c.kind=="shared":
        rate[:,Z] = (drive.mean(axis=1,keepdims=True)/c.cost-y[:,Z])/c.tau
    elif c.kind!="instant":
        raise ValueError(c)
    return rate


def jacobian(y,c):
    """Derivative with respect to positions, velocities, memory, log k, log α, log drag."""
    x,alpha,drag,k,r,t,w = fields(y)
    n = len(y)
    j = np.zeros((n,WIDTH,WIDTH))
    j[:,X,V] = np.eye(N)
    j[:,V,X] = -B.T @ ((k/r**3)[:,:,None]*B)
    j[:,V,V] = -drag[:,:,None]*np.eye(N)
    j[:,V,Z] = B.T*t[:,None,:]
    j[:,V,L] = -j[:,V,Z]@PAIR
    j[:,V,A] = (.5*t*alpha*x*x/(r*r))@B
    j[:,V,G] = -drag*y[:,V]
    if c.kind!="instant":
        gain = 1/(c.cost*c.tau)
        j[:,Z,X] = gain*t[:,:,None]*B
        j[:,Z,Z] = -gain*w[:,:,None]*np.eye(N)
        j[:,Z,L] = gain*w[:,:,None]*PAIR
        j[:,Z,A] = -.5*gain*w*(r-1)/r
        if c.kind=="shared":
            j[:,Z] = j[:,Z].mean(axis=1,keepdims=True)
        j[:,Z,Z] -= np.eye(N)/c.tau
    return j


def rk(y,u,c,steps):
    h = DT/steps
    for _ in range(steps):
        a = rhs(y,u,c)
        b = rhs(y+.5*h*a,u,c)
        f = rhs(y+.5*h*b,u,c)
        g = rhs(y+h*f,u,c)
        y = y+(h/6)*(a+2*b+2*f+g)
    return y


def init(batch):
    y = np.zeros((batch,WIDTH))
    y[:,A], y[:,G] = np.log(.9), np.log(.15)
    return y


def shadow(y,latent,c=REFERENCE):
    """Predicted log-strength reduction in independent one-edge tangent experiments."""
    *_,t,w = fields(y)
    equilibrium = w/c.cost
    f = np.exp(-.5*DT/c.tau)
    mid = f*latent+(1-f)*equilibrium
    latent = f*mid+(1-f)*equilibrium
    source = np.zeros((len(y),WIDTH,N))
    source[:,V] = B.T*(mid*t)[:,None,:]
    return latent,source


def fit(e,c=REFERENCE,steps=p.STEPS,*,trace=False):
    """Each row is an independent filter. No future correction or family input."""
    if trace and c.kind!="instant":
        raise ValueError("The evidence reference must be memoryless")
    n = e.torque.shape[1]
    y = init(n)
    cov = np.broadcast_to(INITIAL,(n,WIDTH,WIDTH))
    loglike = np.zeros(n)
    if trace:
        tangent = np.zeros((n,WIDTH,N))
        latent = np.zeros((n,N))
        records = {k:[] for k in ("innovation","alignment","power","reference_strain")}
    for u,obs in zip(e.torque,e.observed,strict=True):
        # Covariance and conditional tangent use the same midpoint linearization.
        mid = y+.5*DT*rhs(y,u,c)
        a = DT*jacobian(mid,c)
        turn = EYE+a+.5*(a@a)
        cov = turn@cov@turn.swapaxes(1,2)+Q
        y = rk(y,u,c,steps)
        residual = obs-y[:,d.VISIBLE]
        cross = H@cov
        s = cross@H.T+R
        sign,logdet = np.linalg.slogdet(s)
        if not np.all(sign>0):
            raise FloatingPointError("Nonpositive prediction covariance")
        inverse = np.linalg.inv(s)
        weighted = inverse@residual[:,:,None]
        loglike -= .5*(logdet+np.sum(residual*weighted[:,:,0],axis=1))
        gain = (inverse@cross).swapaxes(1,2)
        left = EYE-gain@H
        if trace:
            latent,src = shadow(mid,latent)
            tangent = turn@tangent + DT*(src+.5*(a@src))
            h = H@tangent
            records["innovation"].append(residual)
            records["alignment"].append(np.sum(h*weighted,axis=1))
            records["power"].append(np.sum(h*(inverse@h),axis=1))
            records["reference_strain"].append(mid[:,X]@B.T)
            tangent = left@tangent
        y += (gain@residual[:,:,None])[:,:,0]
        cov = left@cov@left.swapaxes(1,2)+gain@R@gain.swapaxes(1,2)
        cov = .5*(cov+cov.swapaxes(1,2))
    if not all(np.isfinite(v).all() for v in (y,cov,loglike)):
        raise FloatingPointError("Nonfinite estimator")
    return y,loglike,({k:np.stack(v) for k,v in records.items()} if trace else {})


def gate(records,amplitude=1.,bias=-2.,temperature=1.):
    # A soft comparison with a proposed weakening of one spring at a time.
    delta = amplitude*records["alignment"]-.5*amplitude**2*records["power"]
    log_odds = np.zeros_like(delta)
    log_odds[1:] = np.cumsum(delta[:-1],axis=0)
    return expit(bias+log_odds/temperature)


def forecast(y,c,site,steps=p.STEPS):
    snaps = []
    last = 0
    for stop in d.GAPS:
        for _ in range(stop-last):
            y = rk(y,0.,c,steps)
        snaps.append(y)
        last = stop
    y = np.stack(snaps,axis=1).reshape(-1,WIDTH).repeat(3,axis=0)
    samples = []
    for u in np.tile(d.probe(site),(1,len(y)//3,1)):
        y = rk(y,u,c,steps)
        samples.append(y[:,site])
    return d.readout(np.stack(samples))


def reference(e,site,steps=p.STEPS):
    state,like,records = fit(e,REFERENCE,steps,trace=True)
    return state,like,records,forecast(state,REFERENCE,site,steps)


def bank(e,ref,cost,tau,site,steps=p.STEPS,reverse=False):
    """Equal prior model averaging by one-step predictive likelihood."""
    state,score,_,traces = ref
    components = {"instant":(state,score,traces)}
    order = ("shared","local") if reverse else ("local","shared")
    for name in order:
        c = MaterialModel(name,cost,tau)
        y,like,_ = fit(e,c,steps)
        components[name] = (y,like,forecast(y,c,site,steps))
    state,score,raw = [np.stack([components[k][i] for k in d.TYPES],axis=1)
                       for i in range(3)]
    prob = softmax(score,axis=1)
    result = np.sum(raw*prob[:,:,None,None,None],axis=1)
    return result,dict(posterior=prob,log_score=score,states=state),raw
