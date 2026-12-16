"""M3D-13. Same identities and slots, replacing geometry before observing test bends."""

import gzip
import json

import numpy as np

from .adapter import RESULTS, digest, require
from .readout import EFFECTIVE, concentration
from .response_atlas import METHODS, derangement, solve
from .response_force import LARGE, SMALL, SPECIES, cases, frame
from .response_observations import audit_log, check_force, stress, visible, withheld
from .spread_score import GROUPS, LIBRARIES, SCALES, interval
from .tension_atlas import (LEVELS, N, SEED, SHUFFLE, arm_data, fresh_cases, ordered_refs,
                            prior, seals)
from .tension_score import PRIMARY, forecast

ARMS = ("response", "static", "base")
TEST = {
    "FCN": ((9, 6, 7), 0, 2.40, 2.19),
    "FCO": ((9, 6, 8), 1, 2.40, 2.12),
    "HCC": ((1, 6, 6), -1, 2.02, 2.35),
    "NNH": ((7, 7, 1), 1, 2.10, 1.95),
}


def queries():
    return [frame(g, TEST[g], s) for g in GROUPS for s in SCALES]


def additions():
    return [frame(g, spec, s) for g, spec in SPECIES.items() for s in (.84, 1.16)]


def libraries():
    pool = {r["id"]: r for r in cases()+additions()}
    rows = {}
    for lib in LIBRARIES:
        low = 84 if lib in ("compressed", "wide") else 96
        high = 116 if lib in ("stretched", "wide") else 104
        rows[lib] = [pool[f"{g}-{s}"] for g in SPECIES for s in (92, low, 100, high, 108)]
    return rows


def split():
    q = queries()
    rows = {key: seals(ref, q) for key, ref in libraries().items()}
    old = seals(cases(), fresh_cases())["test"]
    require(all(set(v[i] for v in old).isdisjoint(x[i] for x in rows["wide"]["test"])
                for i in (0, 1)), "Previous test overlap")
    return dict(libraries=rows, previous_test=old)


def references():
    """Read only the old reference solves, never the previous query labels."""
    axial, small, known = prior()
    folder = RESULTS/"tension01"
    extra = json.loads(gzip.decompress((folder/"reference_large.json.gz").read_bytes()))
    require(extra["pre_run_bundle_sha256"] == digest(folder/"lock.json"), "Reference lock")
    return axial, small, ordered_refs(known, extra["data"])


def describe(pre):
    axial, small, large = references()
    data = axial + pre["axial"]
    refs = cases()+additions()
    full = refs+queries()
    require([r["case"] for r in data] == full and all(r["basis"] == SMALL for r in data)
            and all("side" not in r for r in data+pre["centers"]), "Changed blind inputs")
    audit = audit_log()
    obs = [visible(r, audit) for r in data]
    labels, tensions = {}, {}
    for level, basis, known, straight in (("large", LARGE, large, pre["centers"]),
                                          ("small", SMALL, small, data[len(refs):])):
        ref = known + pre["ref_"+level]
        rows = ref + straight
        require([r["case"] for r in rows] == full and len(ref) == len(refs)
                and all(r["basis"] == basis for r in rows), "Response rows changed")
        if level == "small":
            require(all(x["center"] == y["center"] for x, y in zip(data, rows, strict=True)),
                    "Small center changed")
        for r in rows:
            check_force(r["center"], audit)
        labels[level] = [withheld(r, audit)[0] for r in ref]
        tensions[level] = [stress(r["center"]) for r in rows]

    index = {r["id"]: i for i, r in enumerate(full)}
    views = {}
    for key, library in libraries().items():
        ids = [index[c["id"]] for c in library+queries()]
        views[key] = dict(obs=[obs[i] for i in ids],
                          labels={l: [v[i] for i in ids[:N]] for l, v in labels.items()},
                          tensions={l: [v[i] for i in ids] for l, v in tensions.items()})
    return dict(views=views, maxima={k: max(v) for k, v in audit.items()})


def fit(views, reverse=False):
    perm = derangement(N, SHUFFLE)
    fits = {l: {k: {} for k in LIBRARIES} for l in LEVELS}
    jobs = [(l, k, a) for l in LEVELS for k in LIBRARIES for a in ARMS]
    for level, key, arm in (reversed(jobs) if reverse else jobs):
        v = views[key]
        x = arm_data(v["obs"], v["tensions"][level], arm)
        fits[level][key][arm] = solve(x[:N], x[N:], SEED, perm)
    return dict(perm=perm.tolist(), fits=fits)


def blind(views, maps):
    out = {}
    for level in LEVELS:
        fits = maps["fits"][level]
        rows, labels = {}, {}
        tq = np.array(views["original"]["tensions"][level][N:])
        for key in LIBRARIES:
            v = views[key]
            y = v["labels"][level]
            t = v["tensions"][level]
            require(np.array_equal(t[N:], tq), "Query tension changed across libraries")
            labels[key] = np.subtract(y, t[:N])
            iv = interval(labels[key], tq)
            w = {a+"/"+m: np.array(fits[key][a]["weights"][m]) for a in ARMS for m in METHODS}
            p = forecast(w, y, t[:N], tq)
            for method, wt in w.items():
                pred = np.array(p[method+"/split"])
                require(np.min(concentration(wt)) >= EFFECTIVE-1e-8 and
                        np.all(pred >= iv["lower"]) and np.all(pred <= iv["upper"]),
                        "Invalid concentrated vote")
            caps = sum(sum(f["caps"].values()) for f in fits[key].values())
            rows[key] = dict(pred=p, interval=iv, caps=caps)
        old, wide = (np.array(fits[k]["response"]["weights"]["live"])
                     for k in ("original", "wide"))
        b = labels["wide"]
        substitute = tq + old @ b
        a, z = (np.array(rows[k]["pred"][PRIMARY]) for k in ("original", "wide"))
        replace, redistribute = old @ (b-labels["original"]), (wide-old) @ b
        require(np.max(abs(substitute-a-replace)) < 1e-12 and
                np.max(abs(z-substitute-redistribute)) < 1e-12, "Replacement identity")
        rows["wide"]["pred"]["substitute"] = substitute.tolist()
        out[level] = rows
    return out
