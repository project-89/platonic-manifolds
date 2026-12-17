"""Read-only R-P3 audit from archived checkpoints and proposals. No production imports."""
from collections import Counter, defaultdict
from hashlib import sha256
from itertools import combinations_with_replacement, product
from pathlib import Path
import gzip
import json

import numpy as np
from scipy.linalg import expm, null_space
from scipy.optimize import nnls
from scipy.special import i0, i1

ROOT = Path(__file__).resolve().parents[4]
PRIMES = ROOT / "results/geometry_of_number/primes"
RUN = PRIMES / "rescue/run"
LOCK = "76974b885340ddcc5a99dd2355b9839c91c5858d"
MANIFEST = "b3015ab896a63b9ee86ddbca3ded081fba26cecca61657441179eee188af9c29"
ARMS = ["live", "fixed", "matched", "strong", "projector"]
LEVELS = [0, 60, 90, 200, 320]
FIXTURE = [2, 2, "masked", 316999]
CASES = [[d, c, kind, 317000 + 100*i + 10*j + k]
         for i, (d, c) in enumerate([(2, 3), (3, 2), (4, 1)])
         for j, kind in enumerate(["masked", "sparse"]) for k in range(8)]
CASES.extend([4, 1, "twins", 317300 + k] for k in range(8))


def check(condition, label):
    if not condition:
        raise ValueError(label)


def close(x, y, label, tol=1e-10):
    check(np.allclose(x, y, rtol=0, atol=tol), label)


def digest(data):
    return sha256(data).hexdigest()


def provenance():
    sidecar = (RUN / "receipts.sha256").read_bytes()
    check(digest(sidecar) == MANIFEST, "raw commit b301557 manifest")
    for line in sidecar.decode().splitlines():
        expected, name = line.split()
        check(digest((RUN / name).read_bytes()) == expected, name)
    header = json.loads((RUN / "lock.json").read_bytes())
    bundle = dict(files=header["files"], fixture=FIXTURE, cases=CASES, arms=ARMS,
                  parent_study="6c2020505272b2248971c1d1f05376e9bf7015f6",
                  paths=2, levels=LEVELS, domain=16121603)
    check(header["commit"] == LOCK and bundle.items() <= header.items(), "study design")
    encoded = (json.dumps(bundle, sort_keys=True, indent=2) + "\n").encode()
    check(digest(encoded) == header["pre_run_bundle_sha256"], "bundle")
    for name, expected in bundle["files"].items():
        check(digest((ROOT / name).read_bytes()) == expected, name)


def fingerprint(key, rows):
    triples = [sorted([key[a].tolist(), key[b].tolist()]) + [key[c].tolist()]
               for a, b, c in rows]
    return digest(np.array(sorted(triples), dtype="<i8").tobytes())


def old_masks():
    archived = list((PRIMES / "run").glob("*.npz"))
    check(len(archived) == 73, "R-P1 panel count")
    ids = [case[-1] for case in [FIXTURE, *CASES]] + [int(p.stem) for p in archived]
    check(len(ids) == len(set(ids)), "seed reuse")
    seen = set()
    for path in archived:
        with np.load(path) as original:
            seen.add(fingerprint(original["key"], original["visible"]))
    return seen


def products(key):
    lookup = {tuple(v): i for i, v in enumerate(key)}
    pairs = combinations_with_replacement(range(len(key)), 2)
    return [(a, b, lookup[v]) for a, b in pairs if (v := tuple(key[a]+key[b])) in lookup]


def split(case, raw, seen):
    d, cap, kind, seed = case
    rng = np.random.default_rng([seed, 0])
    key = rng.permutation(list(product(range(cap+1), repeat=d))[1:])
    check(np.array_equal(key, raw["key"]), "permutation")
    full = products(key)
    m = len(full)
    n = len(key)
    choices = defaultdict(list)
    for i, (_, _, c) in enumerate(full):
        choices[c].append(i)
    available = set(range(m))
    if kind == "sparse":
        keep = set(rng.permutation(m)[:3*n//5])
    elif kind == "masked":
        operands = {x for row in full for x in row[:2]}
        eligible = [i for i, (_, _, c) in enumerate(full) if c in operands and len(choices[c]) == 1]
        available.remove(rng.choice(eligible))
        keep = available - set(rng.choice(sorted(available), len(available)-4*m//5, replace=False))
    else:
        cover = {rng.choice(choices[c]) for c in sorted(choices)}
        keep = cover | set(rng.choice(sorted(available-cover), 10, replace=False))
        check(m == 25 and len(keep) == 21 and len(np.unique(raw["visible"])) == 15, "twins")
    visible = raw["visible"]
    check(visible.tolist() == [list(full[i]) for i in sorted(keep)], "mask")
    keys = {kind: key}
    if kind == "twins":
        packed = key @ np.array([[1, 0], [2, 0], [0, 1], [0, 2]])
        check(np.array_equal(packed, raw["packed"]) and len(products(packed)) == 36, "packing")
        keys = {"bits": key, "packed": packed}
    tags = []
    for label, truth in keys.items():
        hidden = raw["other" if label == "packed" else "hidden"]
        rows = np.vstack((visible, hidden))
        check(sorted(map(tuple, rows)) == products(truth), "visible/hidden partition")
        check(len({tuple(sorted(r[:2])) for r in rows}) == len(rows), "pair reuse")
        tag = fingerprint(truth, visible)
        check(tag not in seen, "mask reuse")
        seen.add(tag)
        tags.append(tag)
    return keys, tags


def capital(B, x, k, live):
    delta = x @ B.T
    rate = np.sum(((k * np.sin(delta)) @ B)**2, axis=-1)
    if live:
        ratio = i1(k)/i0(k)
        rate += np.sum((ratio*np.cos(delta) - k/4)**2 / ratio, axis=-1)
    # Integrate the bond cost once per distinct saved strength.
    levels, index = np.unique(k.ravel(), return_inverse=True)
    nodes, weights = np.polynomial.legendre.leggauss(12)
    t = 1 + (levels[:, None]-1)*(nodes+1)/2
    cost = (levels-1) * ((t*i0(t)/i1(t)) @ weights) / 8
    return np.sum(k*np.cos(delta) - cost[index].reshape(k.shape), axis=-1), rate


def signals(raw, health):
    n = len(raw["key"])
    a, b, c = raw["visible"].T
    I = np.eye(n)
    B = I[a] + I[b] - I[c]
    basis = null_space(B)
    matrices = {"projector": basis @ basis.T}
    kick = np.vstack([np.zeros(n), .02*I, -.02*I, .01*I, -.01*I])
    pull = raw["live_tau"][:, 0]
    derivatives = {}
    peaks = Counter()
    for arm in ARMS[:-1]:
        x, k, tau, times, F, rate, steps = [raw[f"{arm}_{name}"] for name in
                                            ("x", "k", "tau", "times", "F", "rate", "steps")]
        check(np.array_equal(x[0], kick) and np.min(k) > 0, "initial phases or strength")
        close(times, pull if arm == "matched" else [0, .25, 2], "clock")
        strength = 2 if arm == "strong" else 1
        if arm == "live":
            check(np.all(k[0] == 1) and np.min(k[-1]-1) > .1, "living gain")
        else:
            check(np.all(k == strength), "frozen drift")
            close(tau, times[:, None]*strength, "constant pull")
        check(np.max(abs(x[:, 0])) <= 1e-12 and np.max(abs(x)) <= .021, "phases")
        check(np.min(np.diff(F, axis=0)) >= -1e-9 and np.min(rate) >= 0, "capital health")
        energy, predicted = capital(B, x, k, arm == "live")
        close(energy, F, "capital")
        close(predicted, rate, "rate")
        plus, minus, p, m = np.split(x[:, 1:], 4, axis=1)
        big, small = (plus-minus)/.04, (p-m)/.02
        matrices[arm] = big[-1].T
        derivatives[arm] = (4*small-big)/3
        linear = [expm(-s*(B.T@B)) for s in tau[:, 0]]
        peaks["tangent_gap"] = max(peaks["tangent_gap"], np.max(abs(derivatives[arm]-linear)))
        peaks["halving_gap"] = max(peaks["halving_gap"], np.max(abs(small-big)))
        if health:
            check(steps[-1] == health["steps"][arm], "steps")
    peaks["matched_gap"] = np.max(abs(derivatives["live"]-derivatives["matched"]))
    peaks["clock_gap"] = np.max(abs(pull - raw["matched_tau"][:, 0]))
    for label, limit in zip(("tangent_gap", "halving_gap", "matched_gap", "clock_gap"),
                            (1e-5, 1e-4, 1e-5, 1e-10)):
        check(peaks[label] <= limit, label)
        if health:
            close(peaks[label], health[label], label)
    if health:
        check(health["valid"] and health["trajectories_per_arm"] == len(kick), "panel health")
        close(np.min(raw["live_k"][-1]-1), health["live_min_gain"], "gain")
    return matrices, basis.shape[1]


def verify_reader(signal, pred):
    """Change linear algebra and cone solver. Compare decisions and all saved fits."""
    values, vectors = np.linalg.eigh(signal @ signal.T)
    X = vectors[:, values >= .9**2]
    r = X.shape[1]
    check(r == pred["rank"], "observed rank")
    close(np.sqrt(values[-r]), pred["last"], "last singular value")
    close(np.sqrt(max(0., values[-r-1])), pred["next"], "next singular value", 1e-7)
    lengths = np.linalg.norm(X, axis=1)
    check(lengths.min() > 1e-8, "silent site")
    unit = X / lengths[:, None]
    near = unit @ unit.T >= 1 - .04**2/2
    groups = {tuple(np.where(row)[0]) for row in near}
    if sum(map(len, groups)) != len(X):
        check(pred["reason"] == "angular overlap" and not pred["axes"]
              and pred["counts"] is None, "angular rejection")
        return
    groups = sorted(groups)
    centers = np.stack([unit[list(g)].sum(axis=0) for g in groups])
    centers /= np.linalg.norm(centers, axis=1, keepdims=True)
    axes = []
    for i, group in enumerate(groups):
        others = centers[np.arange(len(groups)) != i].T
        weights, _ = nnls(others, centers[i], maxiter=1000)
        if np.linalg.norm(others @ weights - centers[i]) > .05:
            order = sorted(group, key=lengths.__getitem__)
            check(len(order) == 1 or lengths[order[1]] > 1.1*lengths[order[0]], "scale")
            axes.append(order[0])
    axes.sort()
    check(axes == pred["axes"], "axes")
    if len(axes) != r:
        check(pred["reason"] == "axis count" and pred["counts"] is None, "axis rejection")
        return
    G = X[axes]
    close(np.linalg.svd(G, compute_uv=False)[-1], pred["smin"], "smallest basis value")
    coef = np.linalg.solve(G.T, X.T).T
    close(coef, pred["coef"], "coefficients")
    nearest = np.rint(coef)
    error = np.linalg.norm(nearest @ G - X, axis=1) / lengths
    close(error, pred["relative"], "relative fit")
    issue = ((abs(coef-nearest) <= .2).all(axis=1) & (error <= .05)
             & (nearest >= 0).all(axis=1) & (nearest > 0).any(axis=1))
    check(np.array_equal(np.where(issue[:, None], nearest, -1), pred["counts"]), "guard")
    check(pred["reason"] == ("ok" if issue.all() else "rounding"), "refusal")


def decisions(pred, visible, n):
    none = np.zeros(n, dtype=bool)
    if pred["counts"] is None:
        check(pred["violations"] is None, "unsolved")
        return None, dict.fromkeys(("guard", "round", "check", "rescue"), none)
    rounded = np.rint(pred["coef"]).astype(int)
    guard = (np.array(pred["counts"]) >= 0).all(axis=1)
    check(np.array_equal(rounded[guard], np.array(pred["counts"])[guard]), "guard changed")
    a, b, c = visible.T
    failures = np.any(rounded[a]+rounded[b] != rounded[c], axis=1).sum()
    check(failures == pred["violations"], "visible veto")
    accepted = np.full(n, failures == 0)
    return rounded, dict(guard=guard, round=~none, check=accepted, rescue=accepted | guard)


def score(key, axes, rounded, issued):
    n = len(key)
    primitive = set(axes) == set(np.where(key.sum(axis=1) == 1)[0])
    hits = np.zeros(n, dtype=bool)
    if primitive and rounded is not None:
        # Map all proposed columns back to true coordinates in one operation.
        hits = (rounded @ key[axes] == key).all(axis=1)
    counts = Counter(axes=int(primitive), solved=int(rounded is not None))
    for name, mask in issued.items():
        correct = int(mask.all() and hits.all())
        wrong = int(mask.all()) - correct
        row_hits = int((mask & hits).sum())
        row_wrong = int(mask.sum()) - row_hits
        values = dict(correct=correct, wrong=wrong, abstain=int(not mask.all()),
                      row_hits=row_hits, row_wrong=row_wrong, row_abstain=n-row_hits-row_wrong)
        counts.update({(name, k): v for k, v in values.items()})
    added = issued["rescue"] & ~issued["guard"]
    new_table = issued["rescue"].all() and added.any()
    blocked = issued["round"].all() and not issued["check"].all()
    check(not (blocked and hits.all()), "lost correct table")
    counts.update(new_correct=int(new_table and hits.all()), new_wrong=int(new_table and not hits.all()),
                  new_row_hits=int((added & hits).sum()), new_row_wrong=int((added & ~hits).sum()),
                  round_wrong_blocked=int(blocked))
    return counts


def assess(case, raw, answers, seen, panel, totals):
    d, cap, kind, seed = case
    keys, tags = split(case, raw, seen)
    n = len(raw["key"])
    matrices, nullity = signals(raw, panel and panel["health"])
    check(answers["nullity"] == nullity, "algebra")
    if kind == "twins":
        check(nullity == 4, "twin kernel")
    if kind == "sparse":
        check(nullity > d, "sparse kernel")
    if panel:
        meta = dict(seed=seed, d=d, cap=cap, kind=kind, facts=len(raw["visible"]), n=n,
                    nullity=nullity, mask_sha256=tags)
        check(meta.items() <= panel.items(), "panel")
    noise = [np.random.default_rng([16121603, seed, j]).normal(size=(2, n, n)) for j in range(2)]
    check(np.array_equal(raw["noise"], noise), "noise stream")
    paths = [(-1, 0), *product(range(2), LEVELS[1:])]
    for (j, level), reading in zip(paths, answers["readings"], strict=True):
        check((reading["path"], reading["level"]) == (j, level), "reading plan")
        error = (noise[j][0]-noise[j][1]) * (level / 40000.)
        close(np.linalg.norm(error, ord=2), reading["perturbation"], "noise norm")
        check(set(reading["predictions"]) == set(ARMS), "controls")
        for arm, pred in reading["predictions"].items():
            verify_reader(matrices[arm]+error, pred)
            rounded, issued = decisions(pred, raw["visible"], n)
            for name, key in keys.items():
                row = score(key, pred["axes"], rounded, issued)
                if panel:
                    groups = [(name, str(level))]
                    if level:
                        groups.append((name, "positive"))
                    if name == "masked" and level == 90:
                        groups.append(("dimension", str(d)))
                    for group in groups:
                        total = totals[group, arm]
                        total.update(row)
                        total.update(readings=1, sites=n, minimal=int(nullity == key.shape[1]))


def compare(report, totals):
    for (group, arm), total in totals.items():
        name, index = group
        cell = (report["masked_90_by_dimension"][index] if name == "dimension"
                else report["groups"][name][index])
        for k in ("readings", "sites", "minimal"):
            check(total.pop(k) == cell[k], (group, k))
        result = {}
        for k, v in total.items():
            if isinstance(k, tuple):
                result.setdefault(k[0], {})[k[1]] = v
            else:
                result[k] = v
        check(cell["arms"][arm] == result, (group, arm))
    check(len(totals) == 27*5, "cell count")
    primary = totals[("masked", "90"), "live"]
    correct = primary["rescue", "correct"]
    useful = (correct >= 36 and primary["new_correct"] >= 10 and
              primary["new_wrong"] == primary["new_row_wrong"] == 0)
    broad = useful and all(t["new_wrong"] == t["new_row_wrong"] == 0
                           for (_, arm), t in totals.items() if arm == "live")
    advantage = useful and all(correct - totals[("masked", "90"), a]["rescue", "correct"] >= 3
                               for a in ARMS[1:])
    veto = totals[("masked", "positive"), "live"]["round_wrong_blocked"] > 0
    tests = dict(masked_90=useful, all_strata=broad, advantage=advantage, visible_veto=veto)
    verdict = {k: "PASS" if v else "HONEST NULL" for k, v in tests.items()}
    check(dict(instrument=True, **verdict) == report["decisions"], "decisions")
    print(json.dumps(verdict, sort_keys=True))


def main():
    provenance()
    seen = old_masks()
    report = json.loads((RUN / "report.json").read_bytes())
    totals = defaultdict(Counter)
    for case, panel in zip([FIXTURE, *CASES], [None, *report["panels"]], strict=True):
        with np.load(RUN / f"{case[-1]}.npz") as archive:
            raw = dict(archive)
        with gzip.open(RUN / f"{case[-1]}.json.gz") as f:
            answers = json.load(f)
        assess(case, raw, answers, seen, panel, totals)
    compare(report, totals)


if __name__ == "__main__":
    main()
