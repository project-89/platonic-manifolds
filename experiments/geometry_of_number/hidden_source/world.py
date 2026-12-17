"""Hidden walk generator and independent likelihood reconstruction."""
import numpy as np

from ..exception.world import LOCI
from ..living.study import require
from ..unknown_rules.chain import inputs

NAMES = ("near", "far", "uniform")


def episode(i, source, start, base):
    seed = start+i
    rng = np.random.default_rng([seed, source])
    table = inputs(6)
    locus = LOCI[i % len(LOCI)]
    offset = rng.integers(2)
    valid = table[:, locus].sum(axis=1) % 2 == offset
    hole = rng.choice(np.flatnonzero(valid))
    rest = valid.copy()
    rest[hole] = False
    path = []
    for t in range(17):
        pool = np.flatnonzero(rest)
        if t and source != 2:
            dist = np.count_nonzero(table[pool] != table[path[-1]], axis=1)
            w = base**(1-dist if source == 0 else dist-6)
            addr = rng.choice(pool, p=w/w.sum())
        else:
            addr = rng.choice(pool)
        rest[addr] = False
        path.append(addr)
    require(len(set(path)) == 17 and hole not in path, "positive split")
    return dict(seed=seed, source=source, locus=locus, offset=offset, valid=valid,
                hole=hole, examples=table[path])


def histories(n=360, start=109101, base=4.):
    rows = [episode(i, s, start, base) for s in range(3) for i in range(n)]
    perm = np.random.default_rng(109099).permutation(len(rows))
    return {k: np.stack([r[k] for r in rows])[perm] for k in rows[0]}


def open_key(key, view, reference, base=4.):
    """Recompute realized log likelihoods directly, without the odds shortcut."""
    valid, unseen = view["valid"], view["unseen"]
    require(np.array_equal(valid, key["valid"]), "inferred parity")
    require(((unseen == key["hole"][:, None]).sum(axis=1) == 1).all(), "held out")
    options = np.column_stack((unseen, np.full(len(valid), -1)))
    legal = valid[:, None] & (np.arange(64) != options[:, :, None])
    addresses = view["addresses"]
    require(np.take_along_axis(legal, addresses[:, None], axis=2).all() and
            np.array_equal(inputs(6)[addresses], key["examples"]), "positive transcript")
    pool = legal.copy()
    logp = -np.log(pool.sum(axis=2))
    idx = np.arange(len(pool))
    for t, addr in enumerate(addresses.T[:-1]):
        pool[idx, :, addr] = False
        step = np.count_nonzero(inputs(6)[None] != key["examples"][:, t, None], axis=2)
        w = base**(np.array([-1, 1, 0])[key["source"], None]*step)
        logp += np.log(w[idx, addresses[:, t+1], None]) - np.log((pool*w[:, None]).sum(axis=2))
    check = reference["logp"][idx, key["source"]]
    require(np.max(abs(logp[:, :-1]-check)) < 1e-10, "ordered path probabilities")
    weights = np.exp(logp[:, :-1]-logp[:, -1:])
    return dict(options=options, legal=legal, logp=logp, source=key["source"],
                posterior=weights/weights.sum(axis=1, keepdims=True),
                actual=(unseen == key["hole"][:, None]).argmax(axis=1))
