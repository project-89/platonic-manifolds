"""Independent, passive, paired springs. Arrays are device x material x side,
then gap and sign where applicable. Integrators flatten the case dimensions.
"""
from dataclasses import dataclass
from hashlib import sha256

import numpy as np

N, DT, PULSE, STEPS = 8, .1, 120, 4
VISIBLE, SIGMA = (0, 2, 4, 6), .015
GAPS = (10, 40, 120)
WINDOW, WIDTH, AMP = 40, 10, .08
SIGNS = (1, -1, 0)
TYPES = ("local", "shared", "instant")
PRACTICE = tuple(range(521000, 521024))
DEV = tuple(range(522000, 522048))
TEST = tuple(range(523000, 523128))
PRACTICE_SITE, DEV_SITE, TEST_SITE = 3, 1, 7


def digest(x):
    return sha256(np.ascontiguousarray(x, dtype="<f8").tobytes()).hexdigest()


@dataclass(frozen=True)
class Evidence:
    torque: np.ndarray
    observed: np.ndarray


@dataclass(frozen=True)
class Material:
    k: np.ndarray
    alpha: np.ndarray
    drag: np.ndarray
    cost: np.ndarray
    tau: np.ndarray
    kind: np.ndarray

    def repeat(self, count):
        return Material(*(a.repeat(count, axis=0) for a in vars(self).values()))


@dataclass(frozen=True)
class Private:
    params: Material
    release: np.ndarray
    rows: list
    log: dict


def dipole(site):
    # The sensor itself receives no applied force.
    shape = np.zeros(N)
    shape[(site+1) % N] = 1.
    shape[(site+2) % N] = -1.
    return shape


def draw(seed, site):
    r = np.random.default_rng(seed)
    k = np.tile(r.uniform(.9, 1.1, N//2), 2)
    alpha, drag, cost, tau = r.uniform([.7, .12, .32, 3.], [1.1, .18, .55, 7.])
    amplitude = r.uniform(.48, .74) * r.choice([-1, 1])
    omega = r.uniform(.9, 1.5)
    phase = r.uniform(-np.pi, np.pi)
    t = DT*(np.arange(PULSE)+.5)
    pulse = amplitude*np.sin(np.pi*t/(PULSE*DT))**2*(1+.16*np.cos(omega*t+phase))
    u = pulse[:,None]*dipole(site)
    noise = r.normal(0, SIGMA, (PULSE,len(VISIBLE)))
    meta = dict(seed=seed, k=k.tolist(), alpha=alpha, drag=drag, cost=cost, tau=tau,
                amplitude=amplitude, omega=omega, phase=phase, pulse_sha256=digest(pulse),
                device_sha256=digest([*k,alpha,drag,cost,tau]), noise_sha256=digest(noise))
    return meta, u, noise


def potential(y, m):
    x,v,z = y
    d = np.roll(x,-1,axis=1)-x
    w = m.k*d*d/(np.sqrt(1+m.alpha*d*d)+1)
    return np.sum(.5*v*v + np.exp(-z)*w + .5*m.cost*z*z,axis=1)


def slope(y, u, m):
    x,v,z = y
    d = np.roll(x,-1,axis=1)-x
    root = np.sqrt(1+m.alpha*d*d)
    effective = np.exp(-z)*m.k
    tension = effective*d/root
    dv = u + tension - np.roll(tension,1,axis=1) - m.drag*v
    drive = effective*d*d/(root+1)
    # Common variable is represented by eight equal copies. The third
    # material has no internal variable and starts with z=0 everywhere.
    drive = np.where(m.kind==0, drive, np.where(m.kind==1, drive.mean(1,keepdims=True),0.))
    dz = (drive/m.cost-z)/m.tau
    power = np.stack([np.sum(v*u, axis=1), np.sum(m.drag*v*v,axis=1),
                      np.sum(m.cost*m.tau*dz*dz,axis=1)])
    return np.stack([v,dv,dz]), power


def evolve(y, inputs, m, steps, sample):
    """RK4 with independent force assembly and identical quadrature for power."""
    start = potential(y,m)
    h = DT/steps
    totals = np.zeros((3,y.shape[1]))
    out = []
    for u in inputs:
        for _ in range(steps):
            a,w = slope(y,u,m)
            b,r = slope(y+(h/2)*a,u,m)
            c,s = slope(y+(h/2)*b,u,m)
            d,t = slope(y+h*c,u,m)
            y = y + (h/6)*(a+2*b+2*c+d)
            totals += (h/6)*(w+2*r+2*s+t)
        if sample is not None:
            out.append(y[0][:,sample])
    if not np.isfinite(y).all() or y[2].min() < -1e-12:
        raise FloatingPointError("Invalid physical state")
    residual = potential(y,m)-start-totals[0]+totals[1]+totals[2]
    return y, np.asarray(out), np.vstack([totals,residual])


def listen(seeds, site, steps=STEPS):
    if site in VISIBLE:
        raise ValueError("Cannot read out a visible site")
    rows, drives, noise = zip(*(draw(seed,site) for seed in seeds))
    def field(name):
        return np.array([r[name] for r in rows]).reshape(len(rows),-1).repeat(6,axis=0)
    m = Material(*(field(name) for name in ("k","alpha","drag","cost","tau")),
                 np.tile(np.repeat(np.arange(3),2),len(rows))[:,None])
    def paired(data):
        near = np.stack(data,axis=1).repeat(3,axis=1)
        return np.stack([near,np.roll(near,near.shape[2]//2,axis=2)],axis=2).reshape(PULSE,-1,near.shape[2])
    u = paired(drives)
    initial = np.zeros((3,6*len(rows),N))
    state, x, work = evolve(initial, u, m, steps, VISIBLE)
    observed = x + paired(noise)
    for i,r in enumerate(rows):
        r["observed_sha256"] = digest(observed[:,6*i:6*i+6])
    u.setflags(write=False)
    observed.setflags(write=False)
    return Evidence(u,observed), Private(m,state,list(rows),{"conditioning":work})


def probe(site):
    envelope = np.zeros(WINDOW)
    envelope[:WIDTH] = np.sin(np.pi*(np.arange(WIDTH)+.5)/WIDTH)**2
    return envelope[:,None,None]*np.array(SIGNS)[None,:,None]*AMP*dipole(site)


def fork(state):
    return state.repeat(len(SIGNS),axis=1)


def readout(samples):
    return samples.T.copy().reshape(-1,len(GAPS),3,WINDOW)


def layout(values):
    # Group flat histories after forecasting, with no family tags in Evidence.
    return values.reshape(-1,3,2,len(GAPS),3,WINDOW)


def gap_states(private, steps):
    m, y = private.params, private.release
    snapshots, logs, last = [], [], 0
    for end in GAPS:
        y, _, w = evolve(y,np.zeros((end-last,1,N)),m,steps,None)
        snapshots.append(y)
        logs.append(w)
        last = end
    return np.stack(snapshots,axis=2).reshape(3,-1,N), np.stack(logs,axis=2)


def measure(private, site, steps=STEPS):
    snapshots, log = gap_states(private, steps)
    m = private.params.repeat(len(GAPS))
    rest = snapshots.copy()
    rest[:2] = 0.
    charge = potential(rest,m)-potential(snapshots,m)
    # Keep a separate diagnostic with local variation removed at the reset.
    # Equalize effective softening (not the base material constants).
    uniform = rest.copy()
    uniform[2] = -np.log(np.exp(-rest[2]).mean(axis=1,keepdims=True))
    cost_uniform = potential(uniform,m)-potential(rest,m)
    results = {}
    logs = dict(private.log,gaps=log,reset_work=charge,flatten_work=cost_uniform)
    force = np.tile(probe(site),(1,rest.shape[1],1))
    mp = m.repeat(3)
    for name,state in (("free",snapshots),("rest",rest),("uniform_rest",uniform)):
        _, samples, logs[name] = evolve(fork(state),force,mp,steps,site)
        results[name] = layout(readout(samples))
    return results, snapshots, logs
