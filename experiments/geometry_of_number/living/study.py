"""R-G1 and R-H1. Simulation knows the visible rows and node count only."""
import numpy as np

from . import flow
from .worlds import incidence, make_world

R = 8.
TIMES = np.array([0., .5, 2., 6.])
EPS = (.02, .01)
BOXES = [((2, 2, 2), 24, 94000), ((2, 3, 2), 32, 94100)]
CASES = [(caps, base+i, m, h)
         for caps, h, base in BOXES for i in range(6)
         for n in [int(np.prod(np.add(caps, 1)))-1] for m in (n-4, 2*n)]
CALIBRATIONS = {
    "product": [[0, 1, 2]],
    "powers": [[0, 0, 1], [0, 1, 2]],
    "closed": [[i, j, (i+j) % 3] for i in range(3) for j in range(i, 3)],
    "opened": [[i, j, i+j] for i in range(3) for j in range(i, 3) if i+j < 3],
}
SYMMETRY = [(3, 94303), (5, 94305), (6, 94306)]


def require(condition, message):
    if not condition:
        raise ValueError(message)


def evolve(B, x0, k0, times, eta=1., refine=1):
    """One independent clone per batch row. No rewrapping or renormalizing."""
    times = np.asarray(times, dtype=float)
    require(times[0] == 0 and np.all(np.diff(times) > 0), "checkpoint order")
    freq = max(64, int(np.ceil(4 * np.linalg.norm(B, ord=2)**2))) * refine
    x, k = x0.copy(), k0.copy()
    tau = np.zeros(len(x))
    records = []
    steps = 0
    for interval in np.diff(times, prepend=0.):
        count = int(np.ceil(interval*freq))
        for _ in range(count):
            x, k, dtau = flow.step(B, x, k, interval/count, eta, R)
            tau = tau + dtau
        steps += count
        records.append((x, k, tau, flow.capital(B, x, k, R), flow.rate(B, x, k, eta, R), steps))
    out = {k: np.stack(col) for k, col in zip(
        ("x", "k", "tau", "F", "rate", "steps"), zip(*records))}
    return dict(times=times, **out)


def put(result, prefix, trace):
    result.update({prefix+"_"+k: v for k, v in trace.items()})


def symmetry(period, seed):
    rng = np.random.default_rng(seed)
    p = period
    ids = rng.permutation(p)
    rows = ids[np.array([(i, j, (i+j) % p) for i in range(p) for j in range(i, p)])]
    B = incidence(p, rows)
    alpha = 2*np.pi*np.argsort(ids)/p
    x = np.vstack((np.zeros(p), .07*np.eye(p)[ids[1]],
                   rng.uniform(-np.pi, np.pi, (8, p))))
    k = rng.uniform(.65, 1.4, (len(x), len(B)))
    x, k = np.vstack([x, x+alpha]), np.tile(k, (2, 1))
    record = dict(rows=rows, alpha=alpha)
    for arm, eta, refine in [('live', 1., 1), ('fine', 1., 2), ('fixed', 0., 1)]:
        put(record, arm, evolve(B, x, k, TIMES, eta, refine))
    # Independent directional difference at the start, including all roles.
    dx, dk = flow.rhs(B, x, k, 1., R)
    h = 1e-6
    for label, sign in (('plus', 1), ('minus', -1)):
        record[label] = flow.capital(B, x + sign*h*dx, k + sign*h*dk, R)
    record["h"] = np.array(h)
    return record


def impulses(B, times, calibration=False):
    """Quiet, then + and − impulses in ID order for each epsilon."""
    m, n = B.shape
    x0 = np.vstack([np.zeros(n)]+[s*e*np.eye(n) for e in EPS for s in (1,-1)])
    k0 = np.ones((len(x0), m))
    live = evolve(B, x0, k0, times)
    out = {}
    put(out, "live", live)
    put(out, "fixed", evolve(B, x0, k0, times, eta=0.))
    # The matched frozen clock uses only the unperturbed trajectory.
    put(out, "matched", evolve(B, x0, k0, live["tau"][:, 0], eta=0.))
    put(out, "strong", evolve(B, x0, 2*k0, times, eta=0.))
    if calibration:
        put(out, "fine", evolve(B, x0, k0, times, refine=2))
    return out


def calibrate(kind):
    rows = np.array(CALIBRATIONS[kind])
    B = incidence(3, rows)
    times = np.append(TIMES, 12.)
    out = dict(rows=rows, **impulses(B, times, calibration=True))
    # External controls exclusively on the power-chain fixture.
    if kind == "powers":
        x = np.array([[.1, .2, .3], [0., 0., 0.]])
        put(out, "control", evolve(B, x, np.array([[1., 1.], [1.25, 1.]]), times))
    return out


def panel(caps, seed, m, h):
    world = make_world(caps, seed, m, h)
    n = len(world["key"])
    out = impulses(incidence(n, world["train"]), TIMES)
    # Same initial conditions, different placement of output labels.
    B = incidence(n, world["shuffled"])
    put(out, "shuffled", evolve(B, out["live_x"][0], out["live_k"][0], TIMES))
    return dict(**world, **out)
