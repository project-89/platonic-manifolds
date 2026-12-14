"""M2D-03B. Frozen graph solver controls under a common linear readout."""
import time

import numpy as np
from experiments.molecular_2d_geometry.representations import blocks
from . import common as c
from .iterative import solve
from .spectral import spectral

STAGE = 'M2D-03B'
STEPS = (100, 400)
OBJECTIVES = ('capital05', 'capital1', 'lohe10', 'lohe_trace')
SOLVERS = ('gradient', 'lbfgs')
SPECTRAL = ('diffusion', 'whitening', 'resolvent', 'burg')
READS = ('angular', 'radial', 'joint')


def chart_keys(caps):
    return list(SPECTRAL) + [f'{obj}/{method}/{cap}' for obj in OBJECTIVES
                             for method in SOLVERS for cap in caps]


def readouts(x, n):
    """No eigenvalue, degree, radius or row normalization fitted on held-out data."""
    radius = np.linalg.norm(x, axis=1)
    a, b = radius[n:, None], radius[None, :n]
    unit = c.normalize(x)
    angular = unit[n:] @ unit[:n].T
    mass = a*a + b*b
    radial = np.divide(2*a*b, mass, out=np.zeros_like(mass), where=mass > 0)
    return radius, dict(angular=angular, radial=radial, joint=radial * angular)


def lohe_optimum(eig, gamma):
    """Maximum of F over all PSD Gram matrices with trace n (no rank/diagonal constraint)."""
    n = len(eig)
    count = np.arange(1, n+1)
    tau = np.max((np.cumsum(eig) - gamma)/count)
    g = np.maximum(eig - tau, 0.) * (n/gamma)
    if abs(g.sum() - n) > 1e-7:
        raise ValueError('Trace mismatch')
    return float(eig @ g / 2 - gamma * (g @ g) / (4*n))


def evaluate(sim, labels, seed, *, d=c.D, caps=STEPS, timing=None):
    n = len(labels)
    kt, _, cross = blocks(sim)
    z0 = np.random.default_rng(seed).standard_normal((n, max(c.source.DIMS)))[:, :d]
    pools, top = {}, {}
    for m in c.POOLS:
        direct = sim[n:, :m]
        top[m] = np.argsort(-direct, kind='stable', axis=1)[:, :10]
        pools[str(m)] = dict(direct=c.vote(direct, labels[:m], top[m]))
    diagnostics = {}
    clock = {}

    def score(key, basis, info):
        x = cross @ basis
        radius, scores = readouts(x, n)
        if not np.isfinite(radius).all():
            raise ValueError('Nonfinite radius')
        diagnostics[key] = dict(**info, chart_rank=int(np.linalg.matrix_rank(x[:n])),
                                radius=radius.tolist(), recovery=c.recovery(x[:n], sim[:n]))
        for m in c.POOLS:
            for read, s in scores.items():
                pools[str(m)][key+'/'+read] = c.vote(s[:, :m], labels[:m], top[m])

    t = time.perf_counter()
    charts, gamma = spectral(kt, d)
    clock['eigh_and_filters'] = time.perf_counter() - t
    eig = np.asarray(charts['diffusion'][1]['eigenvalues'])
    for name in SPECTRAL:
        score(name, *charts[name])
    opts = dict(capital05=dict(p=.5), capital1=dict(p=1.),
                lohe10=dict(gamma=10.), lohe_trace=dict(gamma=gamma))
    # Counterbalance method order without changing the graph or the initial state.
    for j, obj in enumerate(OBJECTIVES):
        for method in SOLVERS[::(-1 if (seed+j) % 2 else 1)]:
            key = obj+'/'+method
            elapsed = {}
            path = []
            t = time.perf_counter()
            fits = solve(kt, z0, method=method, caps=caps, **opts[obj],
                         on_cap=lambda k: elapsed.update({k: time.perf_counter()-t}),
                         on_state=lambda *state: path.append([time.perf_counter()-t, *state]))
            clock[key] = dict(elapsed=elapsed, path=path)
            for cap, (z, diag) in fits.items():
                diag.update(rank=int(np.linalg.matrix_rank(z)))
                if obj.startswith('lohe'):
                    gap = lohe_optimum(eig, diag['gamma']) - diag['objective']
                    if gap < -1.e-7:
                        raise ValueError('Relaxation violated')
                    diag.update(relaxed_gap=gap)
                score(f'{key}/{cap}', z, diag)
    if timing is not None:
        c.baseline.write(timing, clock)
    return dict(pools=pools, diagnostics=diagnostics, clock_name=clock_name(sim, seed))


def timed(sim, labels, seed):
    # Nondeterministic timings live outside the deterministic output tree.
    out = c.DATA[-1]
    side = out.with_name(out.name + '_clock')
    side.mkdir(exist_ok=True)
    # Use the kernel digest rather than label values or fitted scores as the key.
    return evaluate(sim, labels, seed, timing=side / clock_name(sim, seed))


def clock_name(sim, seed):
    from hashlib import sha256
    return f'{seed}-{sha256(sim.tobytes()).hexdigest()[:16]}.json'


if __name__ == '__main__':
    c.measure(STAGE, timed, d=c.D, caps=STEPS, objectives=OBJECTIVES, solvers=SOLVERS,
              spectral=SPECTRAL, readouts=READS)
