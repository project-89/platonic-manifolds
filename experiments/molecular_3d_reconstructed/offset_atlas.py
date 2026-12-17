"""M3D-15. A single starting resistance is used only after each map has voted."""

import numpy as np

from . import opposed_atlas as old
from .adapter import require
from .opposed_run import read as archive
from .opposed_score import GROUPS, LIBRARIES
from .opposed_atlas import (ARMS, BUDGET, LEVELS, METHODS, N, SEED, SHUFFLE, TEST,
                            derangement, displaced, libraries, paired_features, solve)
from .readout import EFFECTIVE, concentration
from .response_force import LARGE, SMALL, frame
from .response_observations import audit_log, check_force, stress, visible, withheld
from .tension_atlas import seals
from .tension_paths import fixed_value
from .tension_score import vector

SHIFTS = (-.15, .15, -.25, .25)


def queries():
    return [displaced(g, TEST[g], d, "opposed") for g in GROUPS for d in SHIFTS]


def starts():
    return [frame(g, TEST[g]) for g in GROUPS]


def split():
    q = queries()
    refs = libraries()
    prior = old.split()
    previous = prior["previous"] + prior["libraries"]["opposed"]["test"]
    rows = {key: seals(ref, q) for key, ref in refs.items()}
    require({p[1] for p in previous}.isdisjoint(p[1] for p in rows["opposed"]["test"]),
            "Earlier test geometry reused")
    require(starts() == [r for r in old.previous_test() if r["id"].endswith("-100")],
            "Wrong starting design")
    for i, c in enumerate(q):
        baseline = starts()[i//4]
        x, x0 = (np.array(r["xyz"]) for r in (c, baseline))
        require(c["Z"] == baseline["Z"] and c["charge"] == baseline["charge"] and
                c["group"] == baseline["group"] and
                np.max(abs(np.diff((x-x0)[:, 0])-np.array([1., -1.])*SHIFTS[i % 4])) < 1e-12,
                "Unmatched calibration")
    return dict(libraries=rows, prior_geometries=previous, starts=starts())


def reference_rows():
    """Ignore old query inputs. The earlier test bend records are never opened."""
    axial, small, large = old.archive()
    new = old.additions()
    rows = (axial+archive("axial")[:len(new)], small+archive("ref_small"),
            large+archive("ref_large"))
    expected = [r["case"] for r in axial]+new
    require(all([r["case"] for r in batch] == expected for batch in rows) and
            all(a["center"] == b["center"] for a, b in zip(*rows[:2], strict=True)),
            "Reference records changed")
    return rows


def describe(pre):
    """The first four queries are unshifted. No stressed labels are available."""
    axial, small, large = reference_rows()
    q = starts()+queries()
    data = axial+pre["axial"]
    full = [r["case"] for r in axial]+q
    require([r["case"] for r in data] == full and [r["case"] for r in pre["centers"]] == q
            and all(r["basis"] == SMALL for r in data)
            and all(r["basis"] == LARGE for r in large+pre["centers"])
            and all("side" not in r for r in data+pre["centers"]), "Unexpected observations")
    audit = audit_log()
    obs = []
    for r in data:
        o = visible(r, audit)
        obs.append(dict(**o, paired=paired_features(r, o)))
    labels, tensions = {}, {}
    for level, ref, straight in (("large", large, pre["centers"]), ("small", small, pre["axial"])):
        for r in ref+straight:
            check_force(r["center"], audit)
        labels[level] = [withheld(r, audit)[0] for r in ref]
        tensions[level] = [stress(r["center"]) for r in ref+straight]
    idx = {c["id"]: i for i, c in enumerate(full)}
    views = {}
    for lib, refs in libraries().items():
        ids = [idx[c["id"]] for c in refs+q]
        require([full[i] for i in ids] == refs+q, "Wrong slot alignment")
        views[lib] = dict(obs=[obs[i] for i in ids],
                          labels={l: [v[i] for i in ids[:N]] for l, v in labels.items()},
                          tensions={l: [v[i] for i in ids] for l, v in tensions.items()})
    b0 = {l: [] for l in LEVELS}
    checks = []
    for i, (case, cold, low) in enumerate(zip(starts(), pre["nominal"], pre["nominal_small"], strict=True)):
        require(cold["case"] == low["case"] == case and low["basis"] == SMALL and
                low["center"] == pre["axial"][i]["center"], "Changed starting center")
        diag = fixed_value(cold, pre["centers"][i]["center"])
        checks.append(diag)
        b0["large"].append(diag["b"])
        b0["small"].append(withheld(low, audit)[0] - stress(low["center"]))
    return dict(views=views, b0=b0, nominal_checks=checks, maxima={k: max(v) for k, v in audit.items()})


def features(view, level, arm):
    rows = []
    for o, t in zip(view["obs"], view["tensions"][level], strict=True):
        if arm == "paired":
            row = o["paired"]
        else:
            extra = {"base": [0.]*3, "response": o["stretch"], "static": o["static"]}[arm]
            row = o["base"] + extra
        rows.append(row+[t])
    x = np.asarray(rows)
    require(x.shape == (45, 19) and np.isfinite(x).all(), "Input drift")
    return np.repeat(x[:, None, :], 2, axis=1)


def fit(views, reverse=False):
    perm = derangement(N, SHUFFLE)
    prior = archive("maps")
    require(prior["perm"] == perm.tolist(), "Permutation changed")
    fits = {l: {k: {} for k in LIBRARIES} for l in LEVELS}
    jobs = [(l, k, a) for l in LEVELS for k in LIBRARIES for a in ARMS]
    for level, key, arm in (reversed(jobs) if reverse else jobs):
        x = features(views[key], level, arm)
        result = solve(x[:N], x[N:], perm, budget=BUDGET)
        prev = prior["fits"][level][key][arm]
        require(all(result[k] == prev[k] for k in ("anchors", "scale")), "Reference fit changed")
        fits[level][key][arm] = result
    return dict(perm=perm.tolist(), fits=fits)


def tension_slope(t, b):
    """Outer slots 3 and 4 relative to slot 1, independently within each identity."""
    def change(v):
        a = vector(v, N).reshape(5, 5)
        return (a[:, 3:]-a[:, 1:2]).ravel()
    dt, db = change(t), change(b)
    require(dt @ dt > 0, "Constant reference tension")
    return float(dt @ db / (dt @ dt))


def forecasts(t, k, b0, weights):
    """Inputs are 25 reference k, 4 measured starting B, and 45 straight T."""
    t = vector(t, N+20)
    b = vector(k, N)-t[:N]
    baseline = vector(b0, 4)
    t0, tq = t[N:N+4], t[N+4:]
    beta = tension_slope(t[:N], b)
    constant = tq + baseline.repeat(4)
    pred = dict(constant=constant.tolist(), linear=(constant+beta*(tq-t0.repeat(4))).tolist())
    nominal = {}
    for name, w in weights.items():
        w = np.asarray(w)
        require(w.shape == (20, N) and w.min() >= 0 and np.max(abs(w.sum(1)-1)) < 1e-12 and
                np.min(concentration(w)) >= EFFECTIVE-1e-8, "Invalid votes")
        p = w @ b
        nominal[name] = p[:4].tolist()
        delta = baseline-p[:4]
        uncal = tq+p[4:]
        pred[name+"/uncal"] = uncal.tolist()
        pred[name+"/cal"] = (uncal+delta.repeat(4)).tolist()
        if name == "response/live":
            for shift in (1, 2, 3):
                pred[f"rotate{shift}"] = (uncal+np.roll(delta, shift).repeat(4)).tolist()
    return dict(t=tq.tolist(), t0=t0.tolist(), b0=baseline.tolist(), p0=nominal, beta=beta, pred=pred)


def blind(views, maps, b0):
    out = {}
    for level in LEVELS:
        out[level] = {}
        for lib in LIBRARIES:
            f = maps["fits"][level][lib]
            v = views[lib]
            w = {a+"/"+m: f[a]["weights"][m] for a in ARMS for m in METHODS}
            caps = sum(sum(row["caps"].values()) for row in f.values())
            pred = forecasts(v["tensions"][level], v["labels"][level], b0[level], w)
            out[level][lib] = dict(**pred, caps=caps)
    return out
