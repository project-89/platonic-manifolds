"""Finite incidence worlds. Bits and true roles are confined to generation and audit."""
from itertools import combinations

import numpy as np

from ..living.study import require
from . import probe

DIMS = (4, 5, 6, 7)
SEEDS = tuple(range(97101, 97107))
BUDGETS = (1, 2, 3)
CUT = np.array([[3,4,7],[3,1,2],[4,1,5],[7,2,5]])
TRADE = np.array([[3,4,1],[3,7,2],[4,7,5],[1,2,5]])


def canonical(t):
    t = np.sort(t, axis=1)
    return t[np.lexsort(t.T[::-1])]


def world(dim, seed):
    n = 2**dim-1
    rng = np.random.default_rng([seed, dim])
    ids = rng.permutation(n)
    ordered = np.array([(a,b,a+b) for a, b in combinations(range(1, n+1), 2) if not a & b])
    ordered = rng.permutation(ordered)
    roles = ids[ordered-1]
    return dict(ids=ids, roles=roles, events=np.sort(roles, axis=1))


def new_root(ids, roles):
    """Auditor only. Reroot the decoded sets at every old atom and at the original root."""
    n = len(ids)
    bits = np.argsort(ids)[roles]+1
    roots = [0]+[1 << i for i in range(n.bit_length())]
    outputs = []
    for r in roots:
        # The root-containing block becomes the most inclusive set in the new labeling.
        a, b, _ = bits.T
        column = np.where(a & r, 0, np.where(b & r, 1, 2))
        outputs.append(roles[np.arange(len(roles)), column])
        mask = (n-r) if r else 0
        renamed = np.where(bits & r, bits ^ mask, bits)
        x, y, z = (renamed[np.arange(len(roles)), (column+i) % 3] for i in (1,2,0))
        require(np.all((x & y) == 0) and np.array_equal(x+y, z), "rerooting")
        require(np.array_equal(canonical(renamed), canonical(bits)), "same events")
    outputs = np.array(outputs)
    require(all(np.any(outputs == roles[:, i], axis=0).all() for i in range(3)), "unidentified role")
    return outputs


def incidence(n, events):
    out = np.full((n, n), -1, dtype=np.int16)
    for a, b, c in events:
        require(a < b < c and max(out[a,b], out[b,c], out[a,c]) < 0, "repeated pair")
        out[a,b] = out[b,a] = c
        out[a,c] = out[c,a] = b
        out[b,c] = out[c,b] = a
    return out


def read(link):
    """For every absent pair, use only intersections of measured anonymous events."""
    n = len(link)
    a, b = np.where(np.triu(link < 0, 1))
    y, z = link[a], link[b]
    x = np.arange(n)[None, :]
    c = link[y.clip(min=0), z.clip(min=0)]
    valid = ((y >= 0) & (z >= 0) & (c >= 0) & (c != x)
             & (c != a[:, None]) & (c != b[:, None]))
    # Distinct endpoints and unordered pair uniqueness imply the remaining inequalities.
    proposal = np.where(valid, c, -1)
    largest = proposal.max(axis=1)
    least = np.where(valid, c, n).min(axis=1)
    answer = np.where(least == largest, largest, -1)
    grid = np.full((n,n), -1, dtype=np.int16)
    votes = np.zeros_like(grid)
    grid[a,b] = grid[b,a] = answer
    votes[a,b] = votes[b,a] = valid.sum(axis=1)
    return grid, votes


def pair_reader(adj):
    """Single-site response control with the same unobserved-pair filter."""
    n = len(adj)
    a,b = np.where(np.triu(~adj, 1))
    scores = (adj[a] & adj[b]).astype(np.float64) @ adj.T
    scores[adj[a] | adj[b]] = 0
    scores[np.arange(len(a)), a] = scores[np.arange(len(a)), b] = 0
    top = scores.max(axis=1)
    answer = np.where((top > 0) & ((scores == top[:, None]).sum(axis=1) == 1), scores.argmax(axis=1), -1)
    grid = np.full((n,n), -1, dtype=np.int16)
    grid[a,b] = grid[b,a] = answer
    return grid


def predict(n, visible, sensors):
    # No evaluation pair or hidden target supplied.
    direct = incidence(n, visible)
    out = dict(events=visible)
    out["direct"], out["votes"] = read(direct)
    for key in ("live", "frozen", "fine"):
        force, gains = sensors[key]
        pulse, mixed, check = probe.measure(n, visible, force, gains)
        lookup = probe.recover(mixed)
        out[key], votes = read(lookup)
        require(np.array_equal(lookup, direct) and np.array_equal(votes, out["votes"]), "probe fidelity")
        out[key+"_checks"] = check
        if key == "live":
            adj = np.abs(pulse) > probe.DETECT
            require(np.array_equal(adj, direct >= 0), "pair projection")
            out["pair"] = pair_reader(adj)
            # Lossless sparse response storage. Reconstruct nonzeros from the saved gains.
            out["lookup"] = lookup
    return out


def mask(data, budget, sensors):
    e = data["events"]
    n = len(data["ids"])
    if budget:
        return predict(n, canonical(e[:len(e)*budget//4]), sensors)
    old, new = [canonical(data["ids"][h-1]) for h in (CUT, TRADE)]
    keep = ~np.any((e[:, None, :] == old).all(axis=2), axis=1)
    require(keep.sum() == len(e)-4, "trade support")
    return dict(**predict(n, canonical(e[keep]), sensors), old=old, new=new)
