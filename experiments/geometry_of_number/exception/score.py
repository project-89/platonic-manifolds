"""Open the world only after requests are fixed. Compare matched possible answers."""
import numpy as np

from ..living.study import require
from ..unknown_rules.chain import inputs


def open_world(key, view):
    valid, unseen = view["valid"], view["unseen"]
    require(np.array_equal(valid, key["valid"]), "rule mismatch")
    require(((unseen == key["hole"][:, None]).sum(axis=1) == 1).all(), "held out")
    # 15 compatible exceptions and the full table in the final column.
    options = np.concatenate((unseen, np.full((len(valid), 1), -1)), axis=1)
    legal = valid[:, None] & (np.arange(64) != options[:, :, None])
    addresses = view["addresses"]
    compatible = np.take_along_axis(legal, addresses[:, None], axis=2).all(axis=2)
    require(compatible.all() and np.array_equal(inputs(6)[addresses], key["examples"]),
            "positive bit transcript")
    # Reconstruct the exact walk likelihood independently from the key,
    # including the first draw. All observed numerators are common.
    pool = legal.copy()
    logp = -np.log(pool.sum(axis=2))
    for t, addr in enumerate(addresses.T[:-1]):
        pool[np.arange(len(pool)), :, addr] = False
        if key["arm"][0]:
            delta = np.count_nonzero(inputs(6)[None] != key["examples"][:, t, None], axis=2)
            w = 4.**(1-delta)
        else:
            w = np.ones(valid.shape)
        logp += np.log(w[np.arange(len(pool)), addresses[:, t+1], None])
        logp -= np.log((pool*w[:, None]).sum(axis=2))
    lr = logp[:, :-1]-logp[:, -1:]
    expected = (np.log(32/31)-np.log1p(-view["q"]).sum(axis=1)
                if key["arm"][0] else np.full_like(lr, np.log(32/15)))
    require(np.max(np.abs(lr-expected)) < 1e-10, "likelihood")
    posterior = np.exp(expected)
    posterior /= posterior.sum(axis=1, keepdims=True)
    return dict(options=options, legal=legal, compatible=compatible, logp=logp,
                posterior=posterior, actual=(unseen == key["hole"][:, None]).argmax(axis=1))


def ask(unseen, order, worlds):
    require((np.sort(order, axis=1) == np.arange(15)).all(), "unique queries")
    addresses = np.take_along_axis(unseen, order, axis=1)
    reply = np.take_along_axis(worlds["legal"], addresses[:, None], axis=2)
    rejected = (~reply).any(axis=2)
    stop = np.where(rejected, (~reply).argmax(axis=2)+1, 15)
    decision = np.where(rejected, np.take_along_axis(addresses, stop-1, axis=1), -1)
    require(np.array_equal(decision, worlds["options"]), "false certification")
    paid = np.arange(15) < stop[:, :, None]
    return dict(proposals=addresses, replies=np.where(paid, reply, -1).astype(np.int8),
                stop=stop, decision=decision,
                actual=stop[np.arange(len(stop)), worlds["actual"]])


def summarize(log, worlds):
    ranks = log["stop"][:, :-1]
    paid = log["actual"]
    weight = worlds["posterior"]
    expected = np.sum(weight*ranks, axis=1)
    best = np.sort(weight, axis=1)[:, ::-1] @ np.arange(1, 16)
    require((expected >= best-1e-10).all(), "posterior bound")
    # A declaration before budget 15 is possible only via an observed rejection.
    return dict(conditional=float(expected.mean()), sampled=float(paid.mean()),
                conditional_hit=[float((weight*(ranks <= b)).sum(axis=1).mean())
                                 for b in range(1, 16)],
                actual_hits=[int((paid <= b).sum()) for b in range(1, 16)],
                full_questions=int(log["stop"][:, -1].sum()),
                matched_abstentions=[int((log["stop"] > b).sum()) for b in range(16)])


def verdict(arm, worlds, plans, logs):
    results = {m: summarize(r, worlds) for m, r in logs.items()}
    conditional = {k: r["conditional"] for k, r in results.items()}
    require(np.array_equal(plans["live"], plans["restored"]), "restoration")
    require(np.array_equal(plans["common"], plans["frozen"]), "common ties")
    if not arm:
        require(all(abs(y-8) < 1e-10 for y in conditional.values()), "uniform limit")
    else:
        require(all(y >= conditional["local"]-1e-10 for y in conditional.values()), "optimum")

    def benefit(m):
        return (conditional[m] < min(7, *(conditional[v] for v in ("frozen", "common", "scrambled")))
                and results[m]["sampled"] < 8)

    search = benefit("live") and benefit("fine") and benefit("restored")
    added = search and all(conditional["live"]+.05 <= conditional[v]
                           for v in ("proximity", "mass", "reverse"))
    return dict(policies=results, histories=len(worlds["actual"]),
                compatible=int(worlds["compatible"].sum()),
                changed_orders=int((plans["live"] != plans["fine"]).any(axis=1).sum()),
                all_resolved=True, search=search, added=added)
