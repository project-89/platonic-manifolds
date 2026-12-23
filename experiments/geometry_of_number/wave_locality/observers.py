"""Prediction from the forcing and visible history. No target state enters."""
from dataclasses import replace
from itertools import product
from pathlib import Path
import sys

import numpy as np

from device import (N, DT, VISIBLE, SIGMA, GAPS, probe, fork,
                    readout)

HERE = Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/"living_wave"))
sys.path.insert(1,str(HERE.parent/"living"))
import predict as old
import flow

B, C = old.B, old.Config
STEPS = 2
POLICIES = ("live", "shared", "rational", "elastic", "frozen", "relax", "ekf", "open")
NOMINAL = (.9, 1., 1.1)
DRAG = (.12, .17, .22)
UPDATES = (4., 16., 48., 96., 192.)
RECOVERY = (2., 3.5, 5., 7., 10.)
MATERIAL = (.28, .435, .60)
DIAGNOSTIC = ("scaled", "scaled_rational")
EYE = np.eye(N)


def grid(name):
    if name in DIAGNOSTIC:
        # A unit conversion of the same ring, not a second shot at the primary.
        return [C(name,*v) for v in product((.20, .45, .70), DRAG, (2.,4.,6.,10.,20.))]
    if name == "relax":
        return [C(name,*v) for v in product((.35,.80,1.60), DRAG, (2.,4.,6.,10.,20.))]
    if name not in POLICIES:
        raise ValueError(name)
    if name == "frozen":
        return [C(name, k/100, g) for k,g in product(range(65,136,5),DRAG)]
    if name == "ekf":
        # In these material models the first parameter stores the cost scale.
        return [C(name,*v) for v in product(MATERIAL,DRAG,RECOVERY)]
    values = (.30,.80,1.25,2.5,4.5) if name == "elastic" else UPDATES
    return [C(name,*v) for v in product(NOMINAL,DRAG,values)]


def clr(c):
    return replace(c,kind="live")


def model_slope(state, u, c):
    x,v,z = state[:3]
    d = x@B.T
    if c.kind == "shared":
        if np.any(z <= 0):
            raise FloatingPointError("Invalid shared strength")
        eta,leak = old.rates(clr(c))
        tension = z*np.sin(d)
        update = eta*(old.ratio(z)*np.cos(d).mean(axis=1,keepdims=True)-leak*z)
    elif c.kind == "relax":
        # Simple independent local rival, a leaky average of quadratic strain.
        b = np.sqrt(1.25)
        tension = np.exp(-z)*np.arctan(b*d)/b
        update = (.5*d*d/c.k0 - z)/c.knob
    elif c.kind == "ekf":
        # Mechanism-informed direct estimator. Unknown log stiffness in state[3].
        k = np.exp(state[3]-z)
        root = np.sqrt(1+.9*d*d)
        tension = k*d/root
        update = (k*d*d/((root+1)*c.k0)-z)/c.knob
    else:
        raise ValueError(c)
    dy = np.stack([v, u-c.drag*v-tension@B, update])
    if c.kind == "ekf":
        return np.concatenate((dy, np.zeros_like(state[3:])))
    return dy


def jacobian(y,c):
    """Jacobian of the EKF's own continuous dynamics in (x,v,z,log k)."""
    x,_,z,logk = y
    d = x@B.T
    k = np.exp(logk-z)
    root = np.sqrt(1+.9*d*d)
    tension = k*d/root
    inv = 1./(c.k0*c.knob)
    energy = k*d*d/(root+1)
    j = np.zeros((len(x),4*N,4*N))
    j[:,:N,N:2*N] = EYE
    j[:,N:2*N,:N] = -B.T @ ((k/root**3)[:,:,None]*B)
    j[:,N:2*N,N:2*N] = -c.drag*EYE
    j[:,N:2*N,2*N:3*N] = B.T*tension[:,None,:]
    j[:,N:2*N,3*N:] = -B.T*tension[:,None,:]
    j[:,2*N:3*N,:N] = inv*tension[:,:,None]*B
    j[:,2*N:3*N,2*N:3*N] = -EYE*(inv*energy+1/c.knob)[:,:,None]
    j[:,2*N:3*N,3*N:] = EYE*(inv*energy)[:,:,None]
    return j


def step(state, u, c, h, *, account=False, fixed=None):
    if c.kind in ("live","frozen","rational","elastic","tangent"):
        return old.step(state,u,c,h,None if fixed is None else [fixed]*4,account)
    if account or fixed is not None:
        raise ValueError("Work accounting and the feedback cut require CLR")
    s1 = model_slope(state,u,c)
    s2 = model_slope(state+.5*h*s1,u,c)
    s3 = model_slope(state+.5*h*s2,u,c)
    s4 = model_slope(state+h*s3,u,c)
    y = state+(h/6)*(s1+2*s2+2*s3+s4)
    if not np.isfinite(y).all():
        raise FloatingPointError("Invalid numerical state")
    return y,None


def estimate(evidence,c,steps):
    """EKF, Joseph covariance update. Known opposite-edge pairing for the prior."""
    batch = evidence.torque.shape[1]
    state = np.zeros((4,batch,N))
    cov = np.zeros((batch,4*N,4*N))
    cov[:,3*N:,3*N:] = .058**2*(EYE + np.roll(EYE,N//2,axis=1))
    eye = np.eye(4*N)
    h_obs = eye[list(VISIBLE)]
    noise = SIGMA**2*np.eye(len(VISIBLE))
    q = np.diag(np.repeat([0.,.003**2,.001**2,0.],N))
    for u,y in zip(evidence.torque,evidence.observed,strict=True):
        # Second-order covariance transition at each sample's starting state.
        a = DT*jacobian(state,c)
        transition = eye+a+.5*(a@a)
        cov = transition@cov@transition.swapaxes(1,2)+q
        for _ in range(steps):
            state,_ = step(state,u,c,DT/steps)
        cross = h_obs@cov
        gain = np.linalg.solve(cross@h_obs.T+noise,cross).swapaxes(1,2)
        change = gain@(y-state[0][:,VISIBLE])[:,:,None]
        state += change.reshape(batch,4,N).transpose(1,0,2)
        left = eye-gain@h_obs
        cov = left@cov@left.swapaxes(1,2)+gain@noise@gain.swapaxes(1,2)
        cov = .5*(cov+cov.swapaxes(1,2))
    if not np.isfinite(cov).all() or not np.isfinite(state).all():
        raise FloatingPointError("Invalid filter transition")
    return state


def assimilate(evidence,c,steps=STEPS,account=False):
    if c.kind in ("live","rational","tangent","elastic","frozen"):
        return old.assimilate(evidence,c,steps,account)
    if c.kind == "ekf":
        return estimate(evidence,c,steps),None
    y = np.zeros((3,evidence.torque.shape[1],N))
    if c.kind == "shared":
        y[2].fill(c.k0)
        gains = old.observer(c.k0,c.drag)[2]
    elif c.kind == "relax":
        gains = old.observer(1.,c.drag)[2]
    elif c.kind == "open":
        y[2].fill(c.k0)
        for u in evidence.torque:
            for _ in range(steps):
                y,_ = step(y,u,clr(c),DT/steps)
        return y,None
    else:
        raise ValueError(c)
    for u,obs,g in zip(evidence.torque,evidence.observed,gains,strict=True):
        for _ in range(steps):
            y,_ = step(y,u,c,DT/steps)
        correction = (obs-y[0][:,VISIBLE])@g.T
        y[0] += correction[:,:N]
        y[1] += correction[:,N:]
    return y,None


def score(y,c):
    return flow.capital(B,y[0],y[2],2/old.rates(c)[1])-.5*np.sum(y[1]**2,axis=1)


def ledger(before,y,c,w):
    delta = score(y,c)-before
    return np.vstack([w, delta, delta+w[0]-w[1]-w[2]-(w[3] if len(w)==4 else 0.)])


def gaps(state,c,steps=STEPS,account=False):
    states, logs = [], []
    last = 0
    for stop in GAPS:
        if account:
            before = score(state,c)
            work = np.zeros((3,state.shape[1]))
        for _ in range(steps*(stop-last)):
            state,w = step(state,0.,c,DT/steps,account=account)
            if account:
                work += w
        if account:
            logs.append(ledger(before,state,c,work))
        states.append(state)
        last = stop
    return np.stack(states,axis=2).reshape(state.shape[0],-1,N), np.asarray(logs)


def predict_probe(snap,c,site,steps=STEPS,account=False,scale=1.):
    state = fork(snap)
    inputs = np.tile(scale*probe(site),(1,snap.shape[1],1))
    if account:
        before = score(state,c)
        work = np.zeros((3,state.shape[1]))
    samples = []
    for u in inputs:
        for _ in range(steps):
            state,w = step(state,u,c,DT/steps,account=account)
            if account:
                work += w
        samples.append(state[0,:,site])
    diag = ledger(before,state,c,work) if account else None
    return readout(np.asarray(samples)),diag


def predict(evidence,c,site,steps=STEPS):
    if c.kind in DIAGNOSTIC:
        # Convert x, v, applied torques and noise to angle units together.
        # Multiplying both covariance scales leaves the linear gains unchanged.
        a = c.k0
        model = C("live" if c.kind=="scaled" else "rational", 1., c.drag, c.knob)
        state,_ = assimilate(replace(evidence,torque=a*evidence.torque,
                                     observed=a*evidence.observed),model,steps)
        snap,_ = gaps(state,model,steps)
        return predict_probe(snap,model,site,steps,scale=a)[0]/a
    state,_ = assimilate(evidence,c,steps)
    if c.kind == "open":
        c = clr(c)
    snap,_ = gaps(state,c,steps)
    return predict_probe(snap,c,site,steps)[0]


def intervention(evidence,c,site,steps=STEPS,reverse=False):
    """Match settings and motion. No source state, no future feedback."""
    if c.kind != "live":
        raise ValueError("Need live policy")
    released,work = assimilate(evidence,c,steps,True)
    initial = np.zeros_like(released)
    initial[2].fill(c.k0)
    snapshots,gap_log = gaps(released,c,steps,True)
    original = snapshots.copy()
    live,probe_log = predict_probe(snapshots,c,site,steps,True)
    frozen = C("frozen",c.k0,c.drag)

    def flatten(y):
        new = y.copy()
        new[2] = y[2].mean(1,keepdims=True)
        return new

    def swap(y):
        new = y.copy()
        new[2] = np.roll(y[2],N//2,axis=1)
        return new

    def after(y,model):
        return predict_probe(y,model,site,steps)[0]

    def during(y,model):
        return after(gaps(y,model,steps)[0],model)

    flat = flatten(snapshots)
    shuffled = swap(snapshots)
    restored = swap(shuffled)
    erased = snapshots.copy()
    erased[2].fill(c.k0)
    arms = {
        "stop_at_release": lambda: during(released,frozen),
        "stop_at_probe": lambda: after(snapshots,frozen),
        "uniform": lambda: after(flat,c),
        "uniform_hold": lambda: after(flat,frozen),
        "swapped": lambda: after(shuffled,c),
        "swapped_early": lambda: during(swap(released),c),
        "uniform_early": lambda: during(flatten(released),c),
        "erased": lambda: after(erased,c),
        "restored": lambda: after(restored,c),
        "frozen_match": lambda: predict(evidence,frozen,site,steps),
        "tangent": lambda: predict(evidence,replace(c,kind="tangent"),site,steps),
        "open_match": lambda: predict(evidence,replace(c,kind="open"),site,steps),
    }
    pred = {"live": live}
    for name in (reversed(arms) if reverse else arms):
        pred[name] = arms[name]()
    if not (np.array_equal(original,snapshots) and np.array_equal(original,restored)
            and np.array_equal(pred["restored"],live)):
        raise ValueError("Fork or restoration mismatch")
    diag = dict(drive=ledger(score(initial,c),released,c,work),
                gaps=gap_log,probe=probe_log)
    return pred,dict(released=released, snapshots=snapshots),diag
