"""Inertial ring observers and interventions. No seed, private device or future input."""
from dataclasses import dataclass
from functools import lru_cache
from itertools import product

import numpy as np
from scipy.linalg import expm
from scipy.special import i0e, i1e

from source import DT, N, NOISE, PULSE, QUIET, VISIBLE

B = np.roll(np.eye(N), 1, axis=1) - np.eye(N)
I = np.eye(N)
H = np.eye(2*N)[list(VISIBLE)]
FAMILIES = ("live", "stop", "rational", "frozen", "kalman", "elastic")
# Fixed derangement, with cycles of length three and five.
PERM = np.array([3, 5, 1, 6, 2, 7, 0, 4])
SUBSTEPS = 2


@dataclass(frozen=True)
class Config:
    kind: str
    k0: float
    drag: float
    knob: float = 0.0


def grid(kind):
    """Exactly 27 development candidates per predictor, including the stop-at-release arm."""
    if kind not in FAMILIES:
        raise ValueError(kind)
    drags = (.10, .15, .20)
    if kind in ("frozen", "kalman"):
        ks = (.80, .85, .90, .95, 1., 1.05, 1.10, 1.15, 1.20)
        return [Config(kind, k, g) for k, g in product(ks, drags)]
    knobs = (.50, 1.25, 2.50) if kind == "elastic" else (2., 5., 12.)
    return [Config(kind, *z) for z in product((.85, 1., 1.15), drags, knobs)]


@lru_cache(None)
def observer(k, drag):
    """Finite-time, zero initial covariance, linear damped ring, sampled velocity noise."""
    z = np.zeros_like(I)
    ac = np.block([[z, I], [-k*(B.T@B), -drag*I]])
    bc = np.vstack([z, I])
    discrete = expm(DT*np.block([[ac, bc], [np.zeros((N, 3*N))]]))
    a, b = discrete[:2*N, :2*N], discrete[:2*N, 2*N:]
    q = .008**2 * (bc @ bc.T)
    r = NOISE**2 * np.eye(len(VISIBLE))
    p = np.zeros_like(a)
    gains = []
    for _ in range(PULSE):
        p = a@p@a.T + q
        gain = np.linalg.solve(H@p@H.T + r, H@p).T
        residual = np.eye(2*N) - gain@H
        p = residual@p@residual.T + gain@r@gain.T
        gains.append(gain)
    return a, b, np.stack(gains)


def kalman(evidence, config, site):
    """Direct linear estimator. Exact discrete step with constant input on each interval."""
    a, b, gains = observer(config.k0, config.drag)
    z = np.zeros((evidence.torque.shape[1], 2*N))
    for u, obs, gain in zip(evidence.torque, evidence.observed, gains, strict=True):
        z = z@a.T + u@b.T
        z += (obs-z[:, VISIBLE])@gain.T
    release = z.copy()
    out = []
    for _ in range(QUIET):
        z = z@a.T
        out.append(z[:, site])
    return np.stack(out, axis=1), release


def ratio(k):
    return i1e(k) / i0e(k)


@lru_cache(None)
def half_saturation(c):
    if c.kind == "rational":
        return 2.
    # Make the scaled rational drift tangent in k at rest for every agreement.
    g = float(ratio(c.k0))
    dg = 1-g/c.k0-g*g
    return c.k0**2 * dg / (g-c.k0*dg)


@lru_cache(None)
def rates(c):
    """Match the unstrained equilibrium and small-displacement recovery time of k."""
    if c.kind in ("rational", "tangent"):
        b = half_saturation(c)
        gain = c.k0/(b+c.k0)
        slope = b/(b+c.k0)**2
    elif c.kind in ("live", "stop"):
        gain = float(ratio(c.k0))
        slope = 1-gain/c.k0-gain**2
    else:
        return 0., 0.
    leak = gain/c.k0  # 2/r
    return 1/(c.knob*(leak-slope)), leak


def derivative(state, torque, c, force_k=None, account=False):
    x, v, k = state
    if not (k > 0).all():
        raise FloatingPointError("Nonpositive strength")
    d = x@B.T
    eta, leak = rates(c)
    if c.kind == "elastic":
        b = np.sqrt(c.knob)
        tension = k * (np.arctan(b*d)/b)
    else:
        tension = (k if force_k is None else force_k) * np.sin(d)
    dv = torque - c.drag*v - tension@B
    dk = np.zeros_like(k)
    if eta:
        gain = k/(half_saturation(c)+k) if c.kind in ("rational", "tangent") else ratio(k)
        dk = eta * (gain*np.cos(d) - leak*k)
    energy = None
    if account:
        if c.kind != "live" or force_k is not None:
            raise ValueError("WaveBalance applies only to the uninterrupted CLR arm here")
        energy = np.stack([np.sum(v*torque, axis=1), c.drag*np.sum(v*v, axis=1),
                           np.sum(dk**2/(eta*gain), axis=1)])
    return np.stack([v, dv, dk]), energy


def step(state, torque, c, h, override=None, account=False, means=None):
    """Classical RK4 with the same substage quadrature for work and both losses."""
    def rhs(y, i):
        if means is not None:
            means.append(y[2].mean(axis=1, keepdims=True))
        return derivative(y, torque, c, None if override is None else override[i], account)

    s1, w1 = rhs(state, 0)
    s2, w2 = rhs(state + (.5*h)*s1, 1)
    s3, w3 = rhs(state + (.5*h)*s2, 2)
    s4, w4 = rhs(state + h*s3, 3)
    state = state + (h/6)*(s1 + 2*s2 + 2*s3 + s4)
    if not np.isfinite(state).all() or (state[2] <= 0).any():
        raise FloatingPointError("Invalid trajectory")
    w = (h/6)*(w1 + 2*w2 + 2*w3 + w4) if account else None
    return state, w


def mechanical(state):
    # Maintenance cancels during observation updates, where k stays fixed.
    x, v, k = state
    return (k*np.cos(x@B.T) - .5*v*v).sum(axis=1)


def assimilate(evidence, c, steps=SUBSTEPS, account=False):
    _, _, gains = observer(c.k0, c.drag)
    state = np.zeros((3, evidence.torque.shape[1], N))
    state[2].fill(c.k0)
    balance = np.zeros((4, state.shape[1]))
    for u, obs, gain in zip(evidence.torque, evidence.observed, gains, strict=True):
        for _ in range(steps):
            state, w = step(state, u, c, DT/steps, account=account)
            if account:
                balance[:3] += w
        if account:
            before = mechanical(state)
        correction = (obs - state[0][:, VISIBLE])@gain.T
        state[0] += correction[:, :N]
        state[1] += correction[:, N:]
        if account:
            balance[3] += mechanical(state) - before
    return state, balance


def quiet(release, c, site, steps=SUBSTEPS, *, cut=False, mean_path=None, account=False):
    """Only a local clone and an optional predictor-generated scalar schedule enter."""
    state = release.copy()
    zero = np.zeros_like(state[0])
    output, path = [], [] if account else None
    totals = np.zeros((3, len(zero)))
    if c.kind == "stop" or cut:
        # The passive writer still moves, but the release strengths alone exert force.
        override = [release[2]] * 4
    else:
        override = None
    for t in range(QUIET):
        for sub in range(steps):
            if mean_path is not None:
                j = 4*(steps*t+sub)
                override = mean_path[j:j+4]
            state, w = step(state, zero, c, DT/steps, override, account, path)
            if account:
                totals += w
        output.append(state[0, :, site])
    return np.stack(output, axis=1), state, totals, path


def predict(evidence, c, site, steps=SUBSTEPS):
    if c.kind == "kalman":
        return kalman(evidence, c, site)[0]
    release, _ = assimilate(evidence, c, steps)
    return quiet(release, c, site, steps)[0]


def interventions(evidence, c, site, capital, steps=SUBSTEPS, reverse=False):
    """Matched forks all inherit live parameters. Independent development rivals run separately."""
    if c.kind != "live":
        raise ValueError("Require a live reference")
    initial = np.zeros((3, len(evidence.observed[0]), N))
    initial[2].fill(c.k0)
    release, work = assimilate(evidence, c, steps, account=True)
    saved = release.copy()
    live, end, loss, means = quiet(release, c, site, steps, account=True)
    frozen = Config("frozen", c.k0, c.drag)
    flat = release.copy()
    flat[2] = flat[2].mean(axis=1, keepdims=True)
    erased = release.copy()
    erased[2].fill(c.k0)
    swapped = release.copy()
    swapped[2] = release[2][:, PERM]
    restored = swapped.copy()
    restored[2] = swapped[2][:, np.argsort(PERM)]
    controls = {
        "cut": lambda: quiet(release, c, site, steps, cut=True)[0],
        "cut_shuffle": lambda: quiet(swapped, frozen, site, steps)[0],
        "cut_uniform": lambda: quiet(flat, frozen, site, steps)[0],
        "frozen_match": lambda: predict(evidence, frozen, site, steps),
        "reset": lambda: quiet(erased, frozen, site, steps)[0],
        "uniform": lambda: quiet(flat, c, site, steps)[0],
        "shuffle": lambda: quiet(swapped, c, site, steps)[0],
        "restore": lambda: quiet(restored, c, site, steps)[0],
        "mean_path": lambda: quiet(flat, frozen, site, steps, mean_path=means)[0],
        "rational_match": lambda: predict(evidence, Config("rational", c.k0, c.drag, c.knob),
                                           site, steps),
        "tangent": lambda: predict(evidence, Config("tangent", c.k0, c.drag, c.knob),
                                   site, steps),
        "zero": lambda: np.zeros_like(live),
    }
    preds = {"live": live}
    for arm in (reversed(controls) if reverse else controls):
        preds[arm] = controls[arm]()
    if not (np.array_equal(saved, release) and np.array_equal(restored, release)
            and np.array_equal(live, preds["restore"])):
        raise ValueError("Fork mutated its parent or restoration failed")

    def score(s):
        return capital(B, s[0], s[2], 2/rates(c)[1]) - .5*np.sum(s[1]**2, axis=1)

    start, stop, final = map(score, (initial, release, end))
    pulse_residual = stop - start + work[0] - work[1] - work[2] - work[3]
    quiet_residual = final - stop + loss[0] - loss[1] - loss[2]
    diag = dict(score_start=start, score_release=stop, score_final=final,
                drive_work=work[0], drive_damping=work[1], drive_writing=work[2],
                observation_jump=work[3], quiet_work=loss[0], quiet_damping=loss[1],
                quiet_writing=loss[2], pulse_residual=pulse_residual,
                quiet_residual=quiet_residual,
                release_spread=np.std(release[2], axis=1),
                k_move=np.max(abs(end[2]-release[2]), axis=1),
                cut_change=np.max(abs(live-preds["cut"]), axis=1))
    return preds, diag, release, end
