"""R-U10 observations. The estimator gets only y and z."""
from itertools import combinations, product

import numpy as np

from ..living.study import require
from ..strength_time import study as prior
from ..strength_time.quiet import flow
from ..turn_code import study as u

WAITS = (2, 26, 58, 90, 122, 158, 206)
BIRTH = {"weak": .72, "strong": 1.32}
ERRORS = {"primary": .001, "precise": .0001, "clean": 0.}
TOL = .1
GUARD = 1e-12


def design():
    require(set(WAITS).isdisjoint((0, 32, *prior.WAITS, *prior.base.WAITS, *u.WAITS)), "time reuse")
    ids = u.tables.make(16, 97010)
    sites = ids["ids"][[[3, 12, 15]]]
    remote = ids["ids"][[6]]
    require(ids["xor"][tuple(sites[0, :2])] == sites[0, 2] and remote[0] not in sites, "address")
    return dict(table=ids["xor"], sites=sites, remote=remote, patterns=np.array(u.PATTERNS),
                waits=np.array(WAITS), birth=np.array(list(BIRTH.values())))


def arms():
    for mode in ("fine", "live"):
        for name, start in BIRTH.items():
            yield mode, name, start, WAITS
    for mode, start in (("frozen", 1.), ("double", 2.)):
        yield mode, "control", start, WAITS[:1]


def estimate(y, z, eps, fixed=False):
    """Nominal value, attainable corner extremes, conservative response interval."""
    rate = float(flow(z))
    spread = 0 if fixed else .75*eps
    require(rate > spread, "uncertain rate touches zero")
    y_range = [y-eps, y+eps]
    rates = [rate] if fixed else [float(flow(z-eps)), float(flow(z+eps))]
    actual = [v/f for v, f in product(y_range, rates)]
    outer = [v/f for v, f in product(y_range, (rate-spread, rate+spread))]
    return dict(value=y/rate, corners=[min(actual), max(actual)], outer=[min(outer), max(outer)])


def score(obs, target):
    clean = abs(obs["value"]-target)
    witness = max(abs(v-target) for v in obs["corners"])
    bound = max(abs(v-target) for v in obs["outer"])
    require(witness <= bound+GUARD, "rate bound")
    require(abs(target) > GUARD, "relative target")
    status = ("protected" if bound/abs(target) < TOL-GUARD else
              "miss" if witness/abs(target) > TOL+GUARD else "unresolved")
    return dict(clean=clean, witness=witness, bound=bound, status=status,
                relative=clean/abs(target), lower=witness/abs(target), upper=bound/abs(target))


def oracle(rows, target, eps, use_z):
    """The tight hindsight error over this finite set only. No reader uses this data."""
    rel = gap = 0.
    pair = apart = None
    overlaps = 0
    for a, b in combinations(rows, 2):
        if abs(a["y"]-b["y"]) > 2*eps or (use_z and abs(a["z"]-b["z"]) > 2*eps):
            continue
        overlaps += 1
        diff = abs(a[target]-b[target])
        ratio = diff/(abs(a[target])+abs(b[target]))
        if ratio > rel:
            rel, pair = ratio, [a["id"], b["id"]]
        if diff > gap:
            gap, apart = diff, [a["id"], b["id"]]
    return dict(relative=rel, pair=pair, absolute=gap/2, absolute_pair=apart,
                feasible=rel <= TOL, overlaps=overlaps)


def panel(rows, target, level):
    arms = {}
    for arm in ("local", "outside", "fixed", "mean"):
        records = [score(r["read"][level][arm], r[target]) for r in rows]
        arms[arm] = {key: max(x[key] for x in records)
                     for key in ("clean", "relative", "bound", "witness", "lower", "upper")}
        arms[arm].update({key: sum(x["status"] == key for x in records)
                          for key in ("protected", "miss", "unresolved")})
    raw = oracle(rows, target, ERRORS[level], False)
    both = oracle(rows, target, ERRORS[level], True)
    local = arms["local"]
    passed = local["protected"] == len(rows)
    return dict(n=len(rows), arms=arms, raw=raw, both=both,
                verdict="pass" if passed else "fail" if local["miss"] else "unresolved",
                beats_raw=passed and raw["relative"] > TOL+GUARD,
                local_clean_advantage=local["relative"]+GUARD < arms["outside"]["relative"])


def evaluate(rows):
    groups = [("early", "early", "H"), ("late", "late", "H"),
              ("active", "active", "H"), ("retrospective", "active", "H0")]
    results = {}
    for key, kind, target in groups:
        selected = [r for r in rows if r["kind"] == kind]
        results[key] = {level: panel(selected, target, level) for level in ERRORS}
        results[key]["max_change_H"] = max(abs(r["H"]-r["H0"]) for r in selected)
        results[key]["max_change_y"] = max(abs(r["y"]-r["y0"]) for r in selected)
    silent = [r for r in rows if r["kind"] == "silence"]
    results["silence"] = {level: max(abs(v-r["H"]) for r in silent
                                      for v in r["read"][level]["local"]["outer"]) for level in ERRORS}
    return results
