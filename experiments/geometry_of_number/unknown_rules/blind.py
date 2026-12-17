"""No profile IDs, family predicates, latent tag positions or channel key."""
import numpy as np
from . import chain
from ..living.study import require

BUDGETS = (1, 4, 6, 8, 12, 16, 17)
POLICIES = ("live", "fine", "frozen", "direct", "low_order")


def discover(examples, readings):
    subsets = chain.inputs(6)[1:]
    result = {}
    for budget in BUDGETS:
        sample = examples[:budget]
        # Each selected observation bit becomes the sign on just its own link.
        codes = chain.address(sample[:, None, :] * subsets[None])
        trial = dict(codes=codes)
        for name, terminal in readings.items():
            mean = terminal[codes].mean(axis=0)
            trial[name+"_mean"] = mean
            trial[name] = np.where(np.abs(mean) >= 1-chain.TOL, (mean < 0).astype(int), -1)
        require(np.array_equal(trial["live"], trial["fine"]), "B refinement")
        result[budget] = trial

    # Direct and low-order controls cannot influence the physical choice.
    for budget, trial in result.items():
        parity = examples[:budget] @ subsets.T % 2
        trial["direct"] = np.where((parity == parity[0]).all(axis=0), parity[0], -1)
        trial["low_order"] = np.where(subsets.sum(axis=1) <= 3, trial["live"], -1)
    return {f"{budget}_{key}": value for budget, trial in result.items()
            for key, value in trial.items()}


def observe(examples, readings):
    observations = [discover(row, readings) for row in examples]
    return {k: np.stack([r[k] for r in observations]) for k in observations[0]}


def challenge(tests, sample, tables, budget):
    """One unique proposed parity buys only its support, else buys nothing."""
    masks = chain.inputs(6)[1:]
    use = tests >= 0
    unique = use.sum(axis=1) == 1
    index = use.argmax(axis=1)
    questions = masks[index].astype(bool) & unique[:, None]
    trials = np.ones(tables.shape[:2], bool)
    trials[np.arange(len(sample))[:, None], sample[:, :budget]] = False
    decisions = np.full(trials.shape, -1, np.int8)
    for i in np.flatnonzero(unique):
        subset = tables[i][trials[i]][:, questions[i]]
        decisions[i, trials[i]] = (subset.sum(axis=1) % 2 == tests[i, index[i]])
    return dict(request=questions, unseen=trials, accepts=decisions)


def branches(raw, observed):
    return {f"{budget}_{key}": value for budget in BUDGETS
            for key, value in challenge(observed[f"{budget}_live"], raw["train"],
                                        raw["encoded"], budget).items()}


def verdict(raw, observations, outcomes):
    # Label 0 means reject the rule, 1 means consistent with this test, -1 no test.
    supports = chain.inputs(6)[1:].astype(bool)
    groups = {}
    for name, f in (("tags", 0), ("nonempty", 1), ("free", 2), ("boundary", -1)):
        rows = (raw["family"] == f) & ~raw["boundary"] if f >= 0 else raw["boundary"]
        expected = np.full((int(rows.sum()), len(supports)), -1, np.int8)
        if f != 2:
            pos = (raw["support"][rows, None, :] == supports[None]).all(axis=2)
            expected[pos] = raw["expected"][rows]
        records = {}
        for budget in BUDGETS:
            x = {m: observations[f"{budget}_{m}"][rows] for m in POLICIES}
            counts = (x["live"] >= 0).sum(axis=1)
            exact = {m: int((v == expected).all(axis=1).sum()) for m, v in x.items()}
            unseen, accepts, request = [outcomes[f"{budget}_{k}"][rows]
                                         for k in ("unseen", "accepts", "request")]
            actual = raw["valid"][rows]
            require(np.all(accepts[~unseen] == -1), "held-out challenge overlap")
            rows_encoded = raw["encoded"][rows]
            odd = ((rows_encoded * raw["support"][rows, None]).sum(axis=2) % 2
                   != raw["expected"][rows, None])
            tested = accepts >= 0
            records[str(budget)] = dict(exact=exact, candidates=counts.tolist(),
                selected=int((counts == 1).sum()), examples_cost=budget*6,
                challenge_bits=int((unseen.sum(axis=1)*request.sum(axis=1)).sum()),
                requests=request.sum(axis=1).tolist(),
                valid=int((unseen & actual).sum()), invalid=int((unseen & ~actual).sum()),
                valid_pass=int(((accepts == 1) & actual).sum()),
                false_permission=int(((accepts == 1) & ~actual).sum()),
                false_rejection=int(((accepts == 0) & actual).sum()),
                untested=int((unseen & ~tested).sum()),
                parity_violations=int((odd & unseen).sum()) if f != 2 else None,
                parity_rejected=int((odd & (accepts == 0)).sum()) if f != 2 else None,
                frozen_tie=bool(np.array_equal(x["live"], x["frozen"])),
                direct_tie=bool(np.array_equal(x["live"], x["direct"])))
        a = records["17"]
        passed = a["exact"]["live"] == int(rows.sum())
        if f != 2:
            passed &= (a["valid"] == a["valid_pass"] and
                       a["parity_violations"] == a["parity_rejected"])
        if f == -1:
            passed &= records["16"]["candidates"][0] > 1
        groups[name] = dict(passed=passed, budgets=records)
    four = supports[supports.sum(axis=1) == 4]
    hits = (raw["support"][:, None, :] == four[None, :, :]).all(axis=-1).sum(axis=1)
    require((hits == 1).all(), "uniform support baseline")
    return dict(groups=groups, passed=all(item["passed"] for item in groups.values()),
                permission_exact=all(groups[k]["budgets"]["17"]["false_permission"] == 0
                                     for k in ("tags", "nonempty")),
                # A fixed correct location is hit by exactly one of 15 uniform choices.
                uniform_hits=int(hits[0]),
                uniform_total=len(four))
