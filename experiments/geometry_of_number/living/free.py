"""G1 secondary diagnostic. See FREE.md for the count shortcut and limitations."""
import numpy as np
from scipy.optimize import linear_sum_assignment

from .worlds import incidence


FREE_CASES = [(3, 94203), (5, 94205), (6, 94206)]
TIMES = np.array([0., .5, 2., 6., 24.])
DRAWS = 64
ARMS = {"live": (1., 1.), "fixed1": (1., 0.), "fixed2": (2., 0.), "shuffled": (1., 1.)}


def _inputs(period, seed):
    rng = np.random.default_rng(seed)
    key = rng.permutation(period)
    a, b = np.triu_indices(period)
    c = np.argsort(key)[(key[a] + key[b]) % period]
    triples = np.column_stack((a, b, c))
    hold = (key[a] == 1) & (key[b] == 1)
    train = rng.permutation(triples[~hold])
    x0 = rng.uniform(-np.pi, np.pi, size=(DRAWS, period))
    # Allow operand-output coincidences, which occur in the original table.
    y = rng.permutation(train[:, 2])
    cost = (y[:, None] != y[None, :]).astype(float)
    cost[train[:, 2, None] == y[None, :]] = np.inf
    shuffled = train.copy()
    shuffled[:, 2] = y[linear_sum_assignment(cost)[1]]
    return dict(period=np.array(period), seed=np.array(seed), key=key, train=train,
                held=triples[hold].squeeze(axis=0), shuffled=shuffled, initial=x0)


def free_run(period, seed):
    from .study import evolve

    raw = _inputs(period, seed)
    for arm, (strength, eta) in ARMS.items():
        rows = raw["shuffled" if arm == "shuffled" else "train"]
        B = incidence(period, rows)
        k0 = np.full((DRAWS, len(rows)), strength)
        result = evolve(B, raw["initial"].copy(), k0, TIMES, eta=eta)
        raw.update({f"{arm}_{field}": value for field, value in result.items()})
    return raw


def _count_completion(n, train):
    # Every result has n ordered representations in the full group.
    a, b, c = train.T
    counts = np.bincount(c, minlength=n) + np.bincount(c[a != b], minlength=n)
    deficit = np.flatnonzero(counts < n)
    return int(deficit[0]) if len(deficit) == 1 else -1


def _choice(x, pairs):
    a, b = pairs
    scores = np.cos((x[:, a] + x[:, b])[:, None] - x)
    tied = (scores >= scores.max(axis=1, keepdims=True) - 1e-9).sum(axis=1) > 1
    return np.where(tied, -1, scores.argmax(axis=1))


def _classify(x, key):
    """Identify final phasors within a uniform chord tolerance of a character."""
    n = len(key)
    roots = np.exp(2j * np.pi * np.outer(np.arange(n), key) / n)
    err = np.abs(np.exp(1j * x)[:, None, :] - roots[None, :, :]).max(axis=2)
    return np.where(err.min(axis=1) <= 1e-5, err.argmin(axis=1), -1)


def free_summary(raw):
    """Read endpoints from recorded arrays. Only the grader sees the key."""
    n, seed = int(raw["period"]), int(raw["seed"])
    train, held = raw["train"], raw["held"]
    if np.any(np.all(train[:, :2] == held[:2], axis=1)):
        raise ValueError("Held square exposed")
    count = _count_completion(n, train)
    arms = {}
    for arm in ARMS:
        trace = {f: raw[f"{arm}_{f}"] for f in ("times", "x", "k", "tau", "F", "rate")}
        if not all(np.isfinite(arr).all() for arr in trace.values()) or trace["k"].min() <= 0:
            raise ValueError("Nonfinite trace or nonpositive strength")
        if not (np.array_equal(trace["times"], TIMES)
                and np.array_equal(trace["x"][0], raw["initial"])
                and raw["initial"].shape == (DRAWS, n)):
            raise ValueError("Mismatched free draws or checkpoints")
        rows = raw["shuffled" if arm == "shuffled" else "train"]
        x, k = trace["x"][-1], trace["k"][-1]
        agreement = np.cos(x @ incidence(n, rows).T)
        hits = _choice(x, held[:2])
        labels = _classify(x, raw["key"])
        full = (labels > 0) & (np.gcd(labels, n) == 1)
        arms[arm] = dict(
            full=int(full.sum()), short=int(((labels > 0) & ~full).sum()),
            collapse=int((labels == 0).sum()), unresolved=int((labels < 0).sum()),
            characters=np.bincount(labels[labels >= 0], minlength=n).tolist(),
            hits=int((hits == held[2]).sum()), ties=int((hits < 0).sum()),
            wrong=int(((hits >= 0) & (hits != held[2])).sum()),
            unresolved_hits=int(((labels < 0) & (hits == held[2])).sum()),
            agreement=float(agreement.mean()), mean_k=float(k.mean()), min_k=float(k.min()),
            min_capital_step=float(np.diff(trace["F"], axis=0).min()))
    return dict(period=n, seed=seed, draws=DRAWS, count_completion=count,
                count_correct=bool(count == held[2]), arms=arms)
