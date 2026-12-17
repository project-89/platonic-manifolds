"""Fixed-world access. Make every decision before any oracle answer is opened."""
from itertools import product
import numpy as np

from ..ask_once.observer import lines
from ..discover.observer import alternatives
from ..living.study import require
from . import chain

METHODS = ("live", "fine", "frozen", "direct", "optimal")
HISTORIES = np.array(list(product([-1, 0, 1], repeat=6)), np.int8)
STRIDES = 3**np.arange(5, -1, -1)


def reconstruct(view, conflict):
    fail = dict(ready=np.array(False))
    triples = lines(view["marks"])
    if conflict or triples is None:
        return fail
    a, b, _ = triples.T
    profile = view["profile"][a, b]
    types = np.unique(profile[profile >= 1000])
    if len(types) != 6 or (view["profile"][view["lookup"] >= 0] >= 1000).any():
        return fail
    menu = []
    used = np.zeros(len(view["marks"]), bool)
    degree = view["degree"][triples].sum(axis=1)
    for kind in types:
        valid = np.flatnonzero((profile == kind) & (view["lookup"][a, b] < 0) &
                               ~used[triples].any(axis=1))
        if not len(valid):
            return fail
        choice = triples[valid[degree[valid].argmax()]]
        used[choice] = True
        menu.append(choice)

    # Each row is a possible fixed table. Multiple generating families can agree.
    families = alternatives(types)
    tables = families[-1]
    member = (families[:, :, None, :] == tables[None, None]).all(axis=-1).any(axis=1).T
    return dict(ready=np.array(True), types=types, menu=np.stack(menu),
                tables=tables, member=member)


def changes(member, tables):
    """Index opposite endpoints of each unread bit in each partial transcript."""
    keep = ((HISTORIES[:, None] < 0) | (tables[None] == HISTORIES[:, None])).all(axis=2)
    possible = (keep.astype(int) @ member.astype(int)) > 0
    pair, offsets, queries = [], [0], np.argwhere(HISTORIES == -1)
    configs = chain.address(tables)
    require(np.array_equal(configs, np.arange(64)), "binary table order")
    for row, q in queries:
        low = np.flatnonzero(keep[row] & (tables[:, q] == 0))
        high = low + (1 << (5-q))
        pair.append(np.stack([member[low], member[high]], axis=2).reshape(-1, 2))
        offsets.append(offsets[-1]+len(low)*member.shape[1])
    return dict(states=HISTORIES, eligible=queries, offsets=np.array(offsets),
                codes=chain.address(np.vstack(pair)), keep=keep, possible=possible)


def policy(index, terminal):
    s = np.zeros(HISTORIES.shape, float)
    i, q = index["eligible"].T
    edges = index["codes"]
    parts = index["offsets"]
    val = (1-terminal[edges])/2
    s[i, q] = np.add.reduceat(val, parts[:-1])/np.diff(parts)
    peak = s.max(axis=1)
    best = ((s >= peak[:, None]-1e-9) & (HISTORIES == -1)).argmax(axis=1)
    return np.where(peak > chain.TOL, best, -1), s


def costs(index, member):
    """Uniform over distinct completions. Exact optimal and uniform-random order."""
    size = len(HISTORIES)
    best, mean = np.zeros(size), np.zeros(size)
    pick = np.full(size, -1, dtype=int)
    for i in range(size-1, -1, -1):
        rest = np.flatnonzero(HISTORIES[i] < 0)
        pool = member[index["keep"][i]]
        if (pool == pool[0]).all():
            continue
        no, yes = i+STRIDES[rest], i+2*STRIDES[rest]
        values = 1+(best[no]+best[yes])/2
        best[i] = values.min()
        pick[i] = rest[values.argmin()]
        mean[i] = 1+(mean[no]+mean[yes]).mean()/2
    return pick, best, mean


def design(plan, readings):
    member, tables = plan["member"], plan["tables"]
    index = changes(member, tables)
    result = {}
    for name, terminal in readings.items():
        result[name], result[name+"_value"] = policy(index, terminal)
    pair = chain.inputs(2)
    result["direct"], result["direct_value"] = policy(index, np.where(pair[:, 0] == pair[:, 1], 1, -1))
    result["optimal"], result["best_cost"], result["random_cost"] = costs(index, member)
    require(np.array_equal(result["live"], result["fine"]), "A refinement")
    return dict(**index, **result)


def paths(tree, replies):
    answer = {}
    for method in METHODS:
        decisions = tree[method]
        log = np.full((len(replies), 6), -1, dtype=np.int8)
        states = np.zeros((len(replies), 7), dtype=int)
        for i in range(len(replies)):
            for step in range(6):
                row = states[i, step]
                query = decisions[row]
                if query < 0:
                    states[i, step+1:] = row
                    break
                require(HISTORIES[row, query] == -1, "repeated question")
                log[i, step] = query
                states[i, step+1] = row + STRIDES[query]*(1+int(replies[i, query]))
        answer[method+"_queries"] = log
        answer[method+"_states"] = states
        answer[method+"_verdict"] = tree["possible"][states[:, -1]]
    return answer


def score(tree, transcript, truth):
    out = {}
    for method in METHODS:
        verdict = transcript[method+"_verdict"]
        queries = (transcript[method+"_queries"] >= 0).sum(axis=1)
        exact = (verdict == truth).all(axis=1)
        unique = verdict.sum(axis=1) == 1
        out[method] = dict(total=int(queries.sum()), mean=float(queries.mean()), worst=int(queries.max()),
                           histogram=np.bincount(queries, minlength=7).tolist(),
                           correct=int(exact.sum()), unique=int(unique.sum()),
                           false_unique=int((unique & ~exact).sum()),
                           singleton_coverage=int((unique & exact).sum()))
    best, uniform = float(tree["best_cost"][0]), float(tree["random_cost"][0])
    n = out["live"]
    passed = (n["correct"] == 64 and not n["false_unique"] and
              abs(n["mean"] - best) <= 1e-9 and n["mean"] < uniform)
    return dict(methods=out, optimum=best, uniform=uniform, passed=passed,
                matches_direct=bool(np.array_equal(tree["direct"], tree["live"])),
                frozen_tie=bool(np.array_equal(tree["frozen"], tree["live"])))
