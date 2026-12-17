"""M3D-14. Pair the same bond lengths differently and test both directions of a squeeze."""

from dataclasses import replace
import gzip
import json

import numpy as np
from scipy.special import i0e, i1e

from . import native_atlas as native
from .adapter import RESULTS, digest, require
from .dimension_atlas import BUDGET, insert_queries, start
from .opposed_score import GROUPS, LIBRARIES
from .readout import EFFECTIVE, concentration, continuous_weights
from .response_atlas import METHODS as ORIGINAL, P, Q, WIDTH, derangement
from .response_force import LARGE, PAIRS, SMALL, SPECIES, cases, frame
from .response_observations import audit_log, check_force, slope, stress, visible, withheld
from .spread_atlas import TEST, libraries as previous_libs, queries as previous_test, references
from .spread_score import interval
from .tension_atlas import IONS, LEVELS, N, SEED, SHUFFLE, arm_data, fresh_cases, seals
from .tension_score import forecast

ARMS = ("response", "base", "static", "paired")
METHODS = (*ORIGINAL, "matched")
REFS = {g: (SPECIES | IONS)[g] for g in ("N2O", "HCN", "HNC", "OCN", "HCO")}
SHIFTS = (-.10, .10, -.20, .20)


def displaced(g, spec, d, mode):
    z, charge, a, b = spec
    second = -d if mode == "opposed" else d
    c = frame(g, (z, charge, a+d, b+second))
    return dict(c, id=f"{g}-{mode}-{round(100*d):+d}")


def queries():
    return [displaced(g, TEST[g], d, "opposed") for g in GROUPS for d in SHIFTS]


def shared():
    previous = {r["id"]: r for r in cases()+fresh_cases()}
    result = {}
    for g, spec in REFS.items():
        rows = [frame(g, spec, scale) for scale in (.92, 1., 1.08)]
        result[g] = [previous.get(r["id"], r) for r in rows]
    return result


def libraries():
    common = shared()
    return {mode: [c for g, spec in REFS.items() for c in
                   common[g]+[displaced(g, spec, d, mode) for d in (-.26, .26)]]
            for mode in LIBRARIES}


def additions():
    previous = {r["id"] for r in cases()+fresh_cases()}
    new = {r["id"]: r for lib in libraries().values() for r in lib if r["id"] not in previous}
    require(len(new) == 22, "Wrong reference budget")
    return list(new.values())


def split():
    q, libs = queries(), libraries()
    rows = {key: seals(ref, q) for key, ref in libs.items()}
    # Include all prior standard scales and both extended endpoints, with shared rows once.
    archive = seals(cases(), previous_test())
    old_hashes = sorted(set(archive["reference"]+archive["test"]+
                            seals(cases(), fresh_cases())["test"]+
                            seals(previous_libs()["wide"], previous_test())["reference"]))
    require(len(old_hashes) == 67 and
            {v[1] for v in old_hashes}.isdisjoint(v[1] for v in rows["opposed"]["test"]),
            "Reused test geometry")
    for start_idx in range(0, N, 5):
        def lengths(lib):
            return np.array([np.diff(np.array(c["xyz"])[:, 0])
                             for c in lib[start_idx:start_idx+5]])
        common, opposed = (lengths(libs[k]) for k in LIBRARIES)
        require(np.array_equal(np.sort(common, axis=0), np.sort(opposed, axis=0)) and
                np.ptp(opposed[-2:].sum(axis=1)) < 1e-12, "Unmatched bond lengths")
    for row in q:
        a, b = TEST[row["group"]][2:]
        require(abs(row["xyz"][2][0]-row["xyz"][0][0]-a-b) < 1e-12, "Changed mean length")
    return dict(libraries=rows, previous=old_hashes)


def archive():
    """Pool only the 13 retained common-scale rows from the sealed reference sources."""
    folder = RESULTS/"tension01"

    def read(key):
        row = json.loads(gzip.decompress((folder/(key+".json.gz")).read_bytes()))
        require(row["pre_run_bundle_sha256"] == digest(folder/"lock.json"), "Archive drift")
        return row["data"]

    wanted = {c["id"] for group in shared().values() for c in group}
    result = []
    for old, extra in zip(references(), ("stretch", "small", "large"), strict=True):
        result.append([r for r in old+read(extra) if r["case"]["id"] in wanted])
    expect = [c for c in cases()+fresh_cases() if c["id"] in wanted]
    require(len(expect) == 13 and all([x["case"] for x in rs] == expect for rs in result),
            "Reference mismatch")
    return result


def paired_features(row, sorted_obs):
    """Preserve all six measurements of a pair when moving it to its distance slot."""
    z = row["case"]["Z"]
    center = row["center"]
    x = np.array(center["xyz"])
    records = []
    for (i, j), pair, steps in zip(PAIRS, row["pairs"], row["axial"], strict=True):
        records.append((np.linalg.norm(x[i]-x[j]), z[i]+z[j], pair["c_AB"], pair["BW"],
                        np.sum(np.multiply(steps[0]["u"], center["force"])),
                        slope(center, steps, audit_log())))
    ordered = np.array(sorted(records)).T
    require(np.array_equal(np.sort(ordered, axis=1).ravel(),
                           sorted_obs["base"]+sorted_obs["stretch"]), "Unmatched pair fields")
    return ordered.ravel().tolist()


def describe(pre):
    axial, small, large = archive()
    data = axial + pre["axial"]
    refs = [r["case"] for r in axial]+additions()
    full = refs+queries()
    require([r["case"] for r in data] == full and all(r["basis"] == SMALL for r in data)
            and all("side" not in r for r in data+pre["centers"]), "Changed blind inputs")
    audit = audit_log()
    obs = []
    for r in data:
        o = visible(r, audit)
        obs.append(dict(**o, paired=paired_features(r, o)))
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
        require([full[i] for i in ids] == library+queries(), "Misaligned slots")
        views[key] = dict(obs=[obs[i] for i in ids],
                          labels={l: [v[i] for i in ids[:N]] for l, v in labels.items()},
                          tensions={l: [v[i] for i in ids] for l, v in tensions.items()})
    return dict(views=views, maxima={k: max(v) for k, v in audit.items()})


def solve(ref, query, perm, *, budget=BUDGET):
    """Keep the previous insertion rule, retaining its final strength for a matched control."""
    kernel, edges, direct, scale = native.affinity(ref, query)
    _, bath = native.settle(kernel, dim=WIDTH, p=P, steps=budget, seed=SEED, tol=1e-6,
                            Z_init=start(N, WIDTH, SEED))
    require(bath.monotone_legal and bath.n_accepted_steps <= budget, "Invalid reference solve")
    anchors = bath.Z_anchors.copy()
    field = replace(bath, gamma_self=bath.gamma_self * (Q / bath.p))
    fixed = native.insert(edges, field)
    k = edges.copy()
    for i in range(8):
        state = fixed if i == 0 else native.insert(k, field)
        k += ((state @ anchors.T) * i1e(k) / i0e(k) - 2*k/25) / 8
    live = native.insert(k, field)
    gain = k.sum(1) / edges.sum(1)
    matched = edges * gain[:, None]
    scale_only = native.insert(matched, field)
    motion = np.linalg.norm(k-edges, axis=1)/np.linalg.norm(edges, axis=1)
    require(k.min() > 0 and motion.min() > 0 and
            np.max(abs(matched.sum(1)-k.sum(1))) < 1e-12, "Strength match failed")
    shuffled = np.ascontiguousarray(edges[:, perm])
    require(np.array_equal(shuffled[:, np.argsort(perm)], edges), "Shuffle restoration failed")
    _, control, ctrl_motion = insert_queries(shuffled, bath, Q)
    require(np.array_equal(bath.Z_anchors, anchors), "Query moved anchors")
    sims = dict(live=live @ anchors.T, direct=direct, fixed=fixed @ anchors.T,
                matched=scale_only @ anchors.T, shuffled=control @ anchors.T)
    weights, beta, caps = {}, {}, {}
    for name, sim in sims.items():
        w, b, cap = continuous_weights(sim)
        weights[name], beta[name], caps[name] = w.tolist(), b.tolist(), int(cap.sum())
    return dict(scale=scale.tolist(), anchors=anchors.tolist(), edges=edges.tolist(),
                final=k.tolist(), gain=gain.tolist(), pr=float(bath.pr),
                steps=int(bath.n_accepted_steps), stop=bath.stop_reason,
                converged=bool(bath.converged), gradient=float(bath.final_rel_grad),
                monotone=bool(bath.monotone_legal), capital=list(bath.capital_history),
                motion=dict(live=motion.tolist(), shuffled=ctrl_motion), weights=weights,
                similarity={m: v.tolist() for m, v in sims.items()}, beta=beta, caps=caps)


def fit(views, reverse=False, *, budget=BUDGET):
    perm = derangement(N, SHUFFLE)
    fits = {l: {k: {} for k in LIBRARIES} for l in LEVELS}
    jobs = [(l, k, a) for l in LEVELS for k in LIBRARIES for a in ARMS]
    for level, key, arm in (reversed(jobs) if reverse else jobs):
        v = views[key]
        t = v["tensions"][level]
        if arm == "paired":
            fields = [r["paired"]+[s] for r, s in zip(v["obs"], t, strict=True)]
            x = np.repeat(np.array(fields)[:, None, :], 2, axis=1)
        else:
            x = arm_data(v["obs"], t, arm)
        fits[level][key][arm] = solve(x[:N], x[N:], perm, budget=budget)
    return dict(perm=perm.tolist(), fits=fits)


def blind(views, maps):
    out = {}
    for level in LEVELS:
        fits = maps["fits"][level]
        tq = np.array(views["together"]["tensions"][level][N:])
        out[level] = {}
        for key in LIBRARIES:
            v = views[key]
            y = v["labels"][level]
            t = v["tensions"][level]
            require(np.array_equal(t[N:], tq), "Query tension changed across libraries")
            iv = interval(np.subtract(y, t[:N]), tq)
            w = {a+"/"+m: np.array(fits[key][a]["weights"][m]) for a in ARMS for m in METHODS}
            p = forecast(w, y, t[:N], tq)
            for name, wt in w.items():
                pred = np.array(p[name+"/split"])
                require(np.min(concentration(wt)) >= EFFECTIVE-1e-8 and
                        np.all(pred >= iv["lower"]) and np.all(pred <= iv["upper"]),
                        "Invalid concentrated vote")
            caps = sum(sum(f["caps"].values()) for f in fits[key].values())
            out[level][key] = dict(pred=p, interval=iv, caps=caps)
    return out
