#!/usr/bin/env python3
"""Standalone R-X7 / --weak R-X7b audit from the saved positive histories and pulses."""
import argparse
from hashlib import sha256
import json
from pathlib import Path

import numpy as np
from scipy.integrate import solve_ivp
from scipy.special import i0, i1


def same(actual, expected):
    np.testing.assert_allclose(actual, expected, atol=1e-11, rtol=0, equal_nan=False)


def spot_check(signal, state, frozen):
    """Reintegrate the first history of each bank with adaptive DOP853."""
    k = np.ones(signal.shape[-1])

    def advance(y, rhs):
        return solve_ivp(rhs, (0, .25), y, method="DOP853", atol=1e-13, rtol=1e-12).y[:, -1]

    def drift(bond, alignment):
        return (i1(bond)/i0(bond)*alignment - bond/4) * (not frozen)

    for step, q in enumerate(signal[0], 1):
        k = advance(k, lambda t, y: drift(y, 1-2*q))
        np.testing.assert_allclose(k, state["write"][0, step], atol=1e-6, rtol=0)

    def pulse(t, y):
        bond, angle = np.split(y, 2)
        return np.r_[drift(bond, np.cos(.9-angle)), 2*bond*np.sin(.9-angle)]

    end = advance(np.r_[k, np.zeros_like(k)], pulse)
    np.testing.assert_allclose(end, np.r_[state["end"][0], state["probe"][0]], atol=1e-6, rtol=0)


def audit(weak):
    root = Path("results/geometry_of_number/hidden_source")
    folder = (root/"weak" if weak else root)/"run"
    n, start, base = (240, 110101, 1.5) if weak else (360, 109101, 4.)
    for row in (folder/"receipts.sha256").read_text().splitlines():
        digest, name = row.split()
        assert sha256((folder/name).read_bytes()).hexdigest() == digest, name
    lock = json.loads((folder/"lock.json").read_text())
    bundle = json.dumps(lock["files"], sort_keys=True, indent=2) + "\n"
    assert sha256(bundle.encode()).hexdigest() == lock["pre_run_bundle_sha256"]
    if not weak:
        assert lock["source"] == "c122e217f87316c63b883c8fda78d175e6a77764"
    report = json.loads((folder/"report.json").read_text())

    def raw(name):
        with np.load(folder/(name+".npz")) as data:
            return dict(data)

    key = raw("world")
    i = np.arange(3*n)
    mixed = np.random.default_rng(109099).permutation(len(i))
    source = mixed//n
    same(key["source"], source)
    same(key["seed"], start + mixed%n)
    path = key["examples"] @ (2**np.arange(5, -1, -1))
    ids = np.arange(64)
    pop = np.array([x.bit_count() for x in range(64)])
    parity = pop[ids[:, None] & ids[None, :]] % 2
    for mode in ("live", "fine", "frozen"):
        end = raw("chain_"+mode)["angles"][-1, :, -1]
        same(end/end[0], 1-2*(pop%2))
    fits = np.ptp(parity[path, 1:], axis=1) == 0
    same(fits.sum(1), 1)
    pattern = parity[fits.argmax(1)+1]
    legal = pattern == pattern[i, path[:, 0], None]
    same(legal, key["valid"])
    seen = (path[:, :, None] == ids).any(1)
    same(seen.sum(1), 17)
    holes = np.where(legal & ~seen)[1].reshape(len(i), 15)
    actual = holes == key["hole"][:, None]
    same(actual.sum(1), 1)

    def perm(tag, size):
        return np.stack([np.random.default_rng([tag, j]).permutation(size) for j in i])

    def take(x, cols):
        return np.take_along_axis(x, cols, axis=-1)

    tie, owner = perm(1091, 15), perm(1093, 15)
    bins = np.arange(1, 7)

    def history(x):
        dist = pop[x[:, :-1, None] ^ ids]
        moves = pop[x[:, 1:] ^ x[:, :-1]]
        pool = legal[:, None] & ~np.maximum.accumulate(x[:, :-1, None] == ids, axis=1)
        counts = np.stack([(pool & (dist == d)).sum(2) for d in bins], axis=2)
        arrival = (moves[:, :, None] == bins).astype(float)
        unit = np.full((*moves.shape, 1), 1/16)
        signals = np.concatenate([arrival, counts/counts.sum(2, keepdims=True), unit, unit*0], 2)
        return signals, counts, take(dist, holes[:, None])-1, pool, dist, moves

    intact = history(path)
    shuffled = history(take(path, perm(1092, 17)))
    signal, counts, _, pool, dist, moves = intact
    same(raw("ordered")["signals"], signal)
    same(raw("shuffled_view")["signals"], shuffled[0])

    def bank(stage, mode, drive):
        name = stage+"_"+mode
        state = raw(name)
        assert min(state["write"].min(), state["end"].min()) > 0
        assert raw(name+"_energy")["gain"].min() >= -1e-9
        if mode == "fine":
            for k, live in raw(stage+"_live").items():
                assert np.max(abs(live-state[k])) < 1e-6
        spot_check(drive, state, mode == "frozen")
        return state["probe"]

    profile, labels, shares, pulses = {}, {}, {}, {}
    for mode in ("live", "fine", "shuffled", "frozen"):
        probe = bank("preference", mode, (shuffled if mode == "shuffled" else intact)[0])
        a, b, unit, empty = np.split(probe, (6, 12, 13), axis=1)
        if mode == "frozen":
            same(probe, empty+np.zeros_like(probe))
            profile[mode] = np.ones_like(a)
        else:
            assert (empty > unit).all()
            profile[mode] = ((empty-a)+(empty-unit))/((empty-b)+(empty-unit))
    freq = signal[:, :, :6].sum(1)+1
    profile.update(frequency=freq, count=freq/(1+signal[:, :, 6:12].sum(1)))
    for mode, h in profile.items():
        same(h, raw("profiles")[mode])
        first = counts[:, 0]
        shift = np.average(np.broadcast_to(bins, h.shape), 1, weights=h*first) - first@bins/31
        labels[mode] = np.select([shift < -.5, shift > .5], [0, 1], 2)
        same(labels[mode], raw("directions")[mode])
    saved_shares = raw("shares")
    for mode, h in dict(profile, transfer=profile["shuffled"]).items():
        _, c, d, *_ = shuffled if mode == "shuffled" else intact
        q = take(h[:, None], d)/(c*h[:, None]).sum(2, keepdims=True)
        same(q, saved_shares[mode])
        shares[mode] = q
        if mode != "frequency":
            name = "count_bank" if mode == "count" else mode
            pulses[name] = bank("candidate", name, q)
    pulses["scrambled"] = take(pulses["live"], owner)
    pulses["restored"] = take(pulses["scrambled"], owner.argsort(1))
    scores = {m: np.round(p, 9) for m, p in pulses.items()}
    scores.update(count=-shares["count"].sum(1), frequency=-shares["frequency"].sum(1),
                  live_sum=-shares["live"].sum(1), count_log=np.log1p(-shares["count"]).sum(1))
    plans = {m: np.lexsort((tie, y), axis=1) for m, y in scores.items()}
    for m, saved in raw("requests").items():
        same(plans[m], saved)

    # Multiply the probabilities of the observed draws directly in each possible world.
    likelihood = []
    for exponent in (-1, 1, 0):
        weights = pool * base**(exponent*dist)
        total = weights.sum(2, keepdims=True)
        denom = total - take(weights, holes[:, None])
        likelihood.append((base**(exponent*moves[:, :, None])/denom).prod(1)/31)
    likelihood = np.stack(likelihood, axis=1)
    exact = raw("exact")
    same(np.log(likelihood), exact["logp"])
    joint = likelihood / likelihood.sum((1, 2), keepdims=True)
    marginal = joint.sum(1)
    p = likelihood[i, source]
    p /= p.sum(1, keepdims=True)
    same(p, raw("answers")["posterior"])
    same(marginal, exact["marginal"])
    same(joint.sum(2), exact["source_mass"])
    labels["mixture"] = joint.sum(2).argmax(1)
    budget = np.arange(1, 16)
    informed = (np.sort(joint, axis=2) @ budget[::-1]).sum(1)
    hidden = np.sort(marginal) @ budget[::-1]
    gap = hidden - informed
    assert gap.min() >= -1e-11
    for k, v in dict(informed=informed, hidden=hidden, gap=gap).items():
        same(v, raw("information")[k])
        same(v.mean(), report["information"][k])

    # Use recorded tie order for benchmarks with numerically indistinguishable likelihoods.
    for m, mass in dict(near=likelihood[:, 0], far=likelihood[:, 1],
                        mixture=marginal, privileged=p).items():
        order = exact[m] if m != "privileged" else raw("ask_privileged")["proposals"].argsort(1).argsort(1)
        same(np.sort(order), np.broadcast_to(np.arange(15), order.shape))
        assert np.diff(take(np.log(mass), order), axis=1).max() < 1e-11
        plans[m] = order

    costs, sampled, recall = {}, {}, {}
    for m, prediction in labels.items():
        matrix = np.bincount(source*3+prediction, minlength=9).reshape(3, 3)
        recall[m] = matrix.diagonal()/n
        summary = report["direction"][m]
        same(matrix, summary["matrix"])
        same(recall[m], summary["recall"])
        same(recall[m].mean(), summary["balanced"])
    for m, order in plans.items():
        log, saved = raw("ask_"+m), raw("cost_"+m)
        ranks = order.argsort(1)+1
        stops = np.column_stack((ranks, np.full(len(i), 15)))
        same(take(holes, order), log["proposals"])
        same(stops, log["stop"])
        same(np.column_stack((holes, np.full(len(i), -1))), log["decision"])
        replies = np.sign(stops[:, :, None]-budget)
        replies[:, -1] = 1
        same(replies, log["replies"])
        paid = ranks[actual]
        same(paid, log["actual"])
        expected = (p*ranks).sum(1)
        same(expected[source == 2], 8)
        rows = dict(conditional=expected, sampled=paid, hidden=(marginal*ranks).sum(1),
                    discovery=take(p, order).cumsum(1), hits=paid[:, None] <= budget,
                    abstain=(stops[:, :, None] > np.arange(16)).sum(1))
        for k, v in rows.items():
            same(v, saved[k])
            for j, arm in enumerate(("near", "far", "uniform", "all")):
                block = v[source == j] if j < 3 else v
                value = block.sum(0) if k in ("hits", "abstain") else block.mean(0)
                same(value, report["policies"][m][arm][k])
        costs[m] = np.array([expected.mean(), expected[source == 0].mean(), expected[source == 1].mean()])
        sampled[m] = paid.mean()
    same(plans["live"], plans["restored"])
    same((plans["live"] != plans["fine"]).any(1).sum(), report["changed_orders"])
    for m in ("live", "fine"):
        c, near, far = costs[m]
        search = (max(near, far) < 8 and sampled[m] < min(sampled["near"], sampled["far"])
                  and all(c < costs[j][0] for j in ("near", "far", "frozen", "scrambled", "shuffled")))
        direction = recall[m].min() >= .60 and recall[m].mean() >= .75
        order = c < costs["transfer"][0] and recall[m].mean() > recall["shuffled"].mean()
        added = (search and direction and order and c+.05 <= min(costs["count"][0], costs["count_log"][0])
                 and np.all(costs[m][1:] <= costs["count"][1:]))
        assert dict(search=search, direction=direction, order=order, added=added) == report["passed"]
    print("PASS independent audit", lock["source"], len(i), "histories", report["passed"])
    print("Live recall", recall["live"], "mean value of source", gap.mean())
    for m, cost in costs.items():
        print(m, "conditional (all, near, far)", cost, "sampled", sampled[m])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--weak", action="store_true")
    audit(parser.parse_args().weak)
