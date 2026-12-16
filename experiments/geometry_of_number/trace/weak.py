"""Prospective support for one weakening product row. See WEAK.md."""
import numpy as np

from ..living import flow, free, study
from ..living.study import require
from ..living.worlds import incidence

CASES = [(3, 95103), (5, 95105), (6, 95106)]
BRANCHES = ("live", "target", "other", "matched")
ARMS = (*BRANCHES, "fixed1")
FORK = 2.
HORIZONS = (24, 48)
SUPPORT = 1.5
REFINE = 2
TIMES = np.array([FORK, *HORIZONS])


def _inputs(period, seed, dev):
    if dev:
        require(seed not in {s for _, s in CASES}, "Assessment seed in development")
    else:
        require((period, seed) in CASES, "Unregistered assessment case")
    table = free._inputs(period, seed)
    raw = {key: table[key] for key in ("period", "seed", "train", "held", "key")}
    n = 8 if dev else 256
    initial = np.random.default_rng([seed, 1]).uniform(-np.pi, np.pi, (n, period))
    offset = np.random.default_rng([seed, 2]).integers(1, len(raw["train"]), n)
    return dict(**raw, dev=np.array(dev), initial=initial, offset=offset)


def _bond(delta, k):
    """One-row capital using the same maintenance integral as the simulator."""
    return flow.capital(np.ones((1, 1)), delta[:, None], k[:, None], study.R)


def _match(delta, k, jump):
    """Positive support matching a negative jump, or equal displacement otherwise."""
    amount = np.full_like(k, SUPPORT)
    mask = jump < 0
    d, base, goal = delta[mask], k[mask], jump[mask]
    if goal.size:
        before = _bond(d, base)
        lo, hi = np.zeros_like(base), np.full_like(base, 16.)
        require(np.all(_bond(d, base + hi) - before <= goal), "Unbracketed jump")
        for _ in range(50):
            mid = (lo + hi) / 2
            above = _bond(d, base + mid) - before > goal
            lo, hi = np.where(above, mid, lo), np.where(above, hi, mid)
        amount[mask] = (lo + hi) / 2
    return amount


def _fork(B, x, k, offset):
    """Selection and amounts use only the common early state and prior draws."""
    i = np.arange(len(x))
    target = k.argmin(axis=1)
    other = (target + offset) % len(B)
    delta = x @ B.T
    d, base = delta[i, target], k[i, target]
    risk = (base < 1.) & (np.cos(d) < 0.)
    jump = _bond(d, base + SUPPORT) - _bond(d, base)
    amount = _match(delta[i, other], k[i, other], jump)
    plan = dict(target_row=target, other_row=other, risk=risk, match=jump < 0,
                matched_amount=amount)
    require(np.all(plan["match"][risk]), "Risk stratum requires exact matching")
    starts = {name: k.copy() for name in BRANCHES}
    starts["target"][i, target] += SUPPORT
    starts["other"][i, other] += SUPPORT
    starts["matched"][i, other] += amount
    return plan, starts


def simulate(period, seed, *, dev=False):
    return _simulate(period, seed, dev, refine=REFINE)


def _simulate(period, seed, dev, refine):
    raw = _inputs(period, seed, dev)
    B = incidence(period, raw["train"])
    x0 = raw["initial"]
    k0 = np.ones((len(x0), len(B)))
    pre = study.evolve(B, x0, k0, [0., FORK], refine=refine)
    study.put(raw, "pre", pre)
    x, k = pre["x"][-1], pre["k"][-1]
    plan, starts = _fork(B, x, k, raw["offset"])
    raw.update(plan)
    # Batch independent clones. Every branch receives exactly the same time.
    post = study.evolve(B, np.tile(x, (len(BRANCHES), 1)), np.vstack([starts[a] for a in BRANCHES]),
                        TIMES - FORK, refine=refine)
    for j, name in enumerate(BRANCHES):
        batch = slice(j * len(x), (j + 1) * len(x))
        arm = {key: v[:, batch] for key, v in post.items() if v.ndim > 1}
        arm["times"] = TIMES.copy()
        arm["steps"] = post["steps"] + pre["steps"][-1]
        arm["tau"] = arm["tau"] + pre["tau"][-1]
        arm["jump"] = arm["F"][0] - pre["F"][-1]
        study.put(raw, name, arm)
    study.put(raw, "fixed1", study.evolve(B, x0, k0, np.r_[0., TIMES], eta=0., refine=refine))
    return raw


def _validate(raw):
    p, seed = int(raw["period"]), int(raw["seed"])
    expected = _inputs(p, seed, bool(raw["dev"]))
    require(all(np.array_equal(raw[k], v) for k, v in expected.items()), "Weak case inputs")
    require(all(np.isfinite(v).all() for v in raw.values()), "Nonfinite weak trial")
    B = incidence(p, raw["train"])
    x, k = raw["pre_x"][-1], raw["pre_k"][-1]
    plan, starts = _fork(B, x, k, raw["offset"])
    require(all(np.array_equal(raw[k], v) for k, v in plan.items()), "Changed early plan")
    n = len(raw["initial"])
    for name in ("pre", *ARMS):
        times = {"pre": [0., FORK], "fixed1": np.r_[0., TIMES]}.get(name, TIMES)
        trace = {k: raw[name + "_" + k] for k in ("times", "x", "k", "F", "rate", "tau", "steps")}
        require(np.array_equal(trace["times"], times), "Checkpoint times")
        shape = (len(times), n)
        require(trace["x"].shape == (*shape, p) and trace["k"].shape == (*shape, len(B))
                and all(trace[k].shape == shape for k in ("F", "rate", "tau"))
                and trace["steps"].shape == (len(times),), "Trace shape")
        require(np.all(trace["k"] > 0) and np.all(trace["rate"] >= 0)
                and np.diff(trace["F"], axis=0).min() >= -1e-9, "Autonomous balance")
        if name in BRANCHES:
            require(np.array_equal(trace["x"][0], x) and np.array_equal(trace["k"][0], starts[name]),
                    "Fork state")
            require(np.array_equal(raw[name + "_jump"], trace["F"][0] - raw["pre_F"][-1]),
                    "Capital jump")
        else:
            require(np.array_equal(trace["x"][0], raw["initial"]) and np.all(trace["k"][0] == 1.),
                    "Initial state")
    require(np.all(raw["fixed1_k"] == 1.), "Fixed control moved")
    require(np.all(np.abs(raw["live_jump"]) < 1e-10), "Unassisted jump")
    errors = np.abs(raw["matched_jump"] - raw["target_jump"])[raw["match"]]
    require(np.all(errors < 1e-10), "Mismatched capital")
    return B


def _outcomes(raw, B, arm, t):
    """Per-start scores. Only the grader sees the key and withheld product."""
    x = raw[arm + "_x"][t]
    label = free._classify(x, raw["key"])
    full = (label > 0) & (np.gcd(label, len(raw["key"])) == 1)
    choice = free._choice(x, raw["held"][:2])
    hit = choice == raw["held"][2]
    agreement = np.cos(x @ B.T)
    i = np.arange(len(x))
    return dict(resolved=label >= 0, full=full, short=(label > 0) & ~full,
                collapse=label == 0, unresolved=label < 0, hits=hit, ties=choice < 0,
                wrong=(choice >= 0) & ~hit, agreement=agreement.mean(axis=1),
                target_agreement=agreement[i, raw["target_row"]])


def _compare(scores, subset):
    arms, paired = {}, {}
    for name, scores_arm in scores.items():
        arms[name] = {}
        for key, values in scores_arm.items():
            selected = values[subset]
            if key.endswith("agreement"):
                arms[name][key] = float(selected.mean()) if selected.size else None
            else:
                arms[name][key] = int(selected.sum())
        if name in ("live", "other", "matched"):
            a = scores["target"]["resolved"][subset]
            b = scores_arm["resolved"][subset]
            rescued, harmed = int((a & ~b).sum()), int((b & ~a).sum())
            paired[name] = dict(rescued=rescued, harmed=harmed, net=rescued - harmed,
                                full_net=int(scores["target"]["full"][subset].sum()
                                             - scores_arm["full"][subset].sum()))
    return dict(draws=int(subset.sum()), arms=arms, paired=paired)


def _report(raws):
    matrices = [_validate(raw) for raw in raws]

    def join(field):
        return np.concatenate([raw[field] for raw in raws])

    risk, match = join("risk"), join("match")
    errors = np.abs(join("target_jump") - join("matched_jump"))[match]
    horizons = {}
    for t, horizon in enumerate(HORIZONS, start=-len(HORIZONS)):
        scores = {}
        for arm in ARMS:
            rows = [_outcomes(raw, B, arm, t) for raw, B in zip(raws, matrices)]
            scores[arm] = {k: np.concatenate([row[k] for row in rows]) for k in rows[0]}
        horizons[str(horizon)] = dict(all=_compare(scores, np.ones_like(risk)),
                                      risk=_compare(scores, risk))
    leads = {h: all(v["net"] > 0 for v in s["risk"]["paired"].values())
             for h, s in horizons.items()}
    count_correct = all(free._count_completion(int(r["period"]), r["train"]) == r["held"][2]
                        for r in raws)
    require(count_correct, "Count shortcut")
    return dict(tier="PRELIMINARY / EXPLORATORY", dev=bool(raws[0]["dev"]),
                draws=len(risk), risk_draws=int(risk.sum()), count_correct=count_correct,
                matched_draws=int(match.sum()), fallback_draws=int((~match).sum()),
                max_match_error=float(errors.max(initial=0.)),
                max_matched_amount=float(join("matched_amount").max()),
                mean_jump={a: float(join(a + "_jump").mean()) for a in BRANCHES},
                risk_mean_jump={a: float(join(a + "_jump")[risk].mean()) if risk.any() else None
                                for a in BRANCHES},
                min_capital_step={a: float(min(np.diff(r[a + "_F"], axis=0).min() for r in raws))
                                  for a in ("pre", *ARMS)},
                horizons=horizons, decision=dict(lead_24=leads["24"], lead_48=leads["48"],
                                                persistent=all(leads.values())))


def summarize(raw):
    return dict(period=int(raw["period"]), seed=int(raw["seed"]),
                count_completion=free._count_completion(int(raw["period"]), raw["train"]),
                **_report([raw]))


def pooled(raws):
    require(raws and len({bool(raw["dev"]) for raw in raws}) == 1, "Mixed or missing batches")
    cases = [(int(raw["period"]), int(raw["seed"])) for raw in raws]
    require(len(set(s for _, s in cases)) == len(cases), "Duplicate seeds")
    if not raws[0]["dev"]:
        require(sorted(cases) == CASES, "Incomplete assessment")
    return _report(raws)
