"""R-U4. One cue after several writes on the complete XOR lattice."""
import numpy as np

from ..living import flow
from ..living.study import evolve, put, require, R
from ..universes import tables
from ..universes.probe import WRITE, WAITS, FLOOR, slopes, slope, absmax

SEED = 96416
NAMES = ("odd", "odd_reverse", "block", "block_reverse")
CONTROLS = ("erase", "shuffle", "restore", "frozen", "double")


def design(dev=False):
    n, seed = (8, 31) if dev else (16, SEED)
    world = tables.make(n, seed)
    ids = world["ids"]
    odd = [1, 2, 4] if dev else [1, 2, 4, 8, 7, 11, 13, 14]
    block = list(range(1, len(odd)+1))
    seq = ids[[odd, odd[::-1], block, block[::-1]]]
    perm = np.random.default_rng([seed, 4]).permutation(n*n)
    return dict(ids=ids, table=world["xor"], seq=seq, perm=perm, seed=np.array(seed))


def schedule(seq, n):
    """Batch order is full histories, each solitary slot by history, then silence."""
    h, length = seq.shape
    writes = WRITE*np.eye(n)[seq].transpose(1, 0, 2)
    batch = np.zeros((length, h+h*length+1, n))
    batch[:, :h] = writes
    for i in range(length):
        batch[i, h+i:h+h*length:length] = writes[i]
    return batch


def simulate(dev=True, refine=1):
    raw = design(dev)
    B = tables.incidence(raw["table"])
    h, n = len(raw["seq"]), B.shape[1]
    batch = schedule(raw["seq"], n)
    for mode, weight, eta in (("live", 1., 1.), ("frozen", 1., 0.), ("double", 2., 0.)):
        kicks = batch if eta else batch[:, :h]
        x = np.zeros_like(kicks[0])
        k = np.full((len(x), len(B)), weight)
        traces = []
        for kick in kicks:
            trace = evolve(B, x+kick, k, WAITS/n, eta, 2*refine)
            x, k = trace["x"][-1], trace["k"][-1]
            traces.append(trace)
        put(raw, mode, {key: np.stack([t[key] for t in traces]) for key in traces[0]})
    live = raw["live_k"][:, -1]
    k = live[:, :h]
    shuffled = k[:, :, raw["perm"]]
    for arm, state in (("live", live),
                       ("erase", np.broadcast_to(k.mean(axis=-1, keepdims=True), k.shape)),
                       ("shuffle", shuffled), ("restore", shuffled[:, :, raw["perm"].argsort()]),
                       ("frozen", raw["frozen_k"][:, -1]), ("double", raw["double_k"][:, -1])):
        weights = state.reshape(-1, len(B))
        zero = np.zeros((len(weights), n))
        raw[arm+"_velocity"] = slopes(B, zero, weights).reshape(4, *state.shape[:2], n, n)
        raw[arm+"_reset_F"] = flow.capital(B, zero, weights, R).reshape(state.shape[:2])
    return raw


def run():
    return simulate(dev=False)


def read(response, cue, load):
    """No access to history, table, neutral or grader. Abstain per boundary."""
    order = np.argsort(response)
    order = order[order != cue]
    gaps = np.diff(response[order])
    best = int(order[0]) if gaps[0] > FLOOR else -1
    margin = float(gaps[load-1])
    group = order[:load] if margin > FLOOR else np.full(load, -1)
    return best, group, margin


def grade(response, queries, products):
    load = products.shape[1]
    rows = [read(response[i, b], b, load) for i, b in queries]
    first, groups, gap = map(np.asarray, zip(*rows))
    in_set = (products[:, :, None] == groups[:, None, :]).any(axis=2)
    wins = (products == first[:, None]).sum(axis=0)
    # This test grades the reader's ranking against chronological order.
    # Set membership allows internal ties. Order recovery does not.
    target_values = np.array([response[i, b, t] for (i, b), t in zip(queries, products)])
    chronological = (np.diff(target_values, axis=1) > FLOOR).all(axis=1)
    exact = in_set.all(axis=1)
    return dict(questions=len(rows), correct=int(exact.sum()),
                ordered=int((exact & chronological).sum()),
                ties=int(np.count_nonzero(gap <= FLOOR)), min_gap=float(gap.min()),
                first_ties=int(np.sum(first < 0)), first_by_slot=wins.tolist(),
                covered_by_slot=in_set.sum(axis=0).tolist())


def evaluate(raw, dev=True):
    require(all(np.array_equal(raw[k], v) for k, v in design(dev).items()), "design")
    require(all(np.isfinite(v).all() for v in raw.values()), "finite")
    T, seq = raw["table"], raw["seq"]
    n, h, length = len(T), *seq.shape
    B = tables.incidence(T)
    batch = schedule(seq, n)
    checks = {}
    for mode, initial in (("live", 1.), ("frozen", 1.), ("double", 2.)):
        x, k, f = (raw[mode+"_"+s] for s in ("x", "k", "F"))
        require(np.array_equal(x[:, 0], batch[:, :x.shape[2]] +
                               np.concatenate([np.zeros_like(x[:1, 0]), x[:-1, -1]])), "kicks")
        require((k > 0).all() and (k[0, 0] == initial).all()
                and np.array_equal(k[1:, 0], k[:-1, -1]), "strength continuity")
        require(np.min(np.diff(f, axis=1)) >= -1.e-9, "capital")
        if mode != "live":
            require(np.all(k == initial), "frozen")
        checks[mode+"_peak_end_phase"] = absmax(x[:, -1])
    slopes_by_arm = {a: slope(raw[a+"_velocity"]) for a in ("live", *CONTROLS)}
    y = slopes_by_arm["live"]
    direct = -(B.T*raw["live_k"][:, -1, :, None, :]) @ B
    checks["tangent_error"] = absmax(direct-y)
    checks["restore_error"] = absmax(slopes_by_arm["restore"]-y[:, :h])
    require(checks["tangent_error"] < 1e-6 and checks["restore_error"] < 1e-10, "instrument")
    items = {}
    for load in range(1, length+1):
        w = seq[:, :load]
        idx = load-1
        by_arm = {a: s[idx, :h] for a, s in slopes_by_arm.items()}
        single = y[idx, h:-1].reshape(h, length, n, n)[:, :load]
        blank = y[idx, -1]
        by_arm["additive"] = blank + (single-blank).sum(axis=1)
        by_arm["direct"] = direct[idx, :h]
        queries = [(i, b) for i in range(h) for b in range(n)
                   if b != raw["ids"][0] and b not in w[i]]
        target = np.array([T[w[i], b] for i, b in queries])
        stats = {name: grade(s, queries, target) for name, s in by_arm.items()}
        stats["solitary"] = [grade(single[:, p], queries, target[:, p:p+1])
                             for p in range(load)]
        hits = stats["live"]
        total = hits["questions"]
        valid = (all(row["correct"] == total for row in stats["solitary"])
                 and all(stats[a]["ties"] == total for a in ("erase", "frozen", "double"))
                 and stats["restore"] == hits)
        stats["decision"] = dict(
            controls=valid,
            exact=valid and hits["correct"] == total and stats["shuffle"]["correct"] < total,
            chronological=(valid and hits["ordered"] == total
                           and stats["shuffle"]["ordered"] < total) if load > 1 else None,
            newest=valid and hits["first_by_slot"][-1] == total if load > 1 else None,
            oldest=valid and hits["first_by_slot"][0] == total if load > 1 else None)
        overlaps = np.array([np.isin(t, w[i]).any() for (i, _), t in zip(queries, target)])
        groups = {name: np.array([j == i for j, _ in queries]) for i, name in enumerate(NAMES)}
        groups.update(overlap=overlaps, disjoint=~overlaps)
        stats["groups"] = {
            name: grade(by_arm["live"], [q for q, ok in zip(queries, mask) if ok], target[mask])
            for name, mask in groups.items() if mask.any()}
        stats["additive_error"] = absmax(by_arm["additive"] - by_arm["live"])
        items[str(load)] = stats
    return dict(tier="PRELIMINARY / EXPLORATORY", experiment="R-U4", seed=int(raw["seed"]),
                histories=list(NAMES), checks=checks, loads=items)


def summarize(raw):
    return evaluate(raw, dev=False)
