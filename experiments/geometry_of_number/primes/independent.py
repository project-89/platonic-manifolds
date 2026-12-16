"""Read-only independent R-P1 audit of committed receipts, without simulation.

Run from the repository root with ordinary Python (assertions enabled).
This script imports no production code. It checks the supplied traces and
scores, not intermediate RK4 stages or bit-exact replay of trajectories.
"""
from collections import Counter
from fractions import Fraction
from hashlib import sha256
from itertools import combinations_with_replacement, product
import json
from pathlib import Path
import struct
import subprocess
import sys

import numpy as np
from scipy.linalg import expm, qr, svd
from scipy.optimize import lsq_linear
from scipy.spatial.distance import cdist

if not __debug__:
    sys.exit("Audit requires assertions enabled")

LOCK = "453bc57c8c75fc0b741a8a5fc1e4a52954633dab"
RAW = "d671a89475ef5f06c4915a51eaff77ea0d4777d9"
folder = Path("results/geometry_of_number/primes/run")


def read_at(commit, path):
    blob = subprocess.check_output(["git", "show", f"{commit}:{path}"])
    assert Path(path).read_bytes() == blob
    return blob


def digest(blob):
    return sha256(blob).hexdigest()


assert subprocess.check_output(["git", "rev-parse", RAW+"^"], text=True).strip() == LOCK
header = json.loads(read_at(RAW, folder / "lock.json"))
log = json.loads(read_at(RAW, folder.parent / "run-run.json"))
assert header["commit"] == log["commit"] == LOCK
sources = header["files"]
assert len(sources) == 12
for path, expected in sources.items():
    assert digest(read_at(LOCK, path)) == expected
bundle = digest((json.dumps(sources, sort_keys=True, indent=2)+"\n").encode())
assert bundle == header["pre_run_bundle_sha256"]
manifest = read_at(RAW, folder / "receipts.sha256")
assert digest(manifest) == log["receipts_sha256"]
masks = ("complete", "masked", "sparse")
cases = [[d, c, m, 1612000+100*i+10*j+k]
         for i, (d, c) in enumerate([(2, 3), (3, 2), (4, 1)])
         for j, m in enumerate(masks) for k in range(8)]
assert cases == header["cases"] and header["fixture"] == [2, 2, "masked", 1611999]
cases.insert(0, header["fixture"])
files = {f"{s}.npz" for d, c, m, s in cases} | {"lock.json", "report.json"}
assert len(files) == len(manifest.splitlines()) == 75
for line in manifest.decode().splitlines():
    expected, name = line.split()
    files.remove(name)
    assert digest(read_at(RAW, folder/name)) == expected
report = json.loads((folder/"report.json").read_bytes())
print("bundle", bundle, "manifest", digest(manifest), "report", digest((folder/"report.json").read_bytes()))


def split(d, cap, mask, seed, raw):
    rng = np.random.default_rng([seed, 0])
    roster = list(product(range(cap+1), repeat=d))[1:]
    key = [roster[i] for i in rng.permutation(len(roster))]
    n = len(key)
    assert np.array_equal(key, raw["key"])
    rows = []
    for a, b in combinations_with_replacement(range(n), 2):
        v = tuple(x+y for x, y in zip(key[a], key[b]))
        if v in key:
            rows.append((a, b, key.index(v)))
    m = len(rows)
    keep = set(range(m))
    if mask == "masked":
        outputs = Counter(t for a, b, t in rows)
        inputs = {i for a, b, t in rows for i in (a, b)}
        eligible = [i for i, (_, _, t) in enumerate(rows) if outputs[t] == 1 and t in inputs]
        keep.remove(rng.choice(eligible))
        keep.difference_update(rng.choice(sorted(keep), m-1-4*m//5, replace=False))
    if mask == "sparse":
        keep = set(rng.permutation(m)[:3*n//5])
        assert len(keep) < n-d
    hashes = set()
    for name, visible in [("visible", True), ("hidden", False)]:
        expected = [row for i, row in enumerate(rows) if (i in keep) == visible]
        assert expected == list(map(tuple, raw[name]))
        for a, b, _ in expected:
            hashes.add(digest(struct.pack("<qq", min(a, b), max(a, b))))
    assert len(hashes) == m
    z = np.random.default_rng([seed, 1]).standard_normal((2, 2, n, n))
    assert np.array_equal(z, raw["noise"])
    eye = np.eye(n, dtype=int)
    B = np.array([eye[a]+eye[b]-eye[t] for a, b, t in raw["visible"]])
    assert not (B @ raw["key"]).any()
    return B, (z[:, 0]-z[:, 1]) * (2e-5/.04)


def exact_rank(B):
    pivots = {}
    for row in B.tolist():
        x = list(map(Fraction, row))
        for i, y in pivots.items():
            if x[i]:
                x = [a-x[i]*b for a, b in zip(x, y)]
        for i, value in enumerate(x):
            if value:
                pivots[i] = [v/value for v in x]
                break
    return len(pivots)


def decode(chart, rank):
    n = len(chart)

    def reject(reason, axes=(), rays=()):
        return reason, list(axes), sorted(rays), np.full((n, len(axes)), -1)

    size = np.linalg.norm(chart, axis=1)
    if min(size) <= 1e-8:
        return reject("silent")
    u = chart/size[:, None]
    close = cdist(u, u) <= .04
    # Boolean matrix multiplication tests transitivity of near-neighbor pairs.
    if np.any((close @ close) != close):
        return reject("angular overlap")
    groups = sorted(set(tuple(np.flatnonzero(row)) for row in close))
    centers = np.array([u[list(g)].sum(0) for g in groups])
    centers /= np.linalg.norm(centers, axis=1, keepdims=True)
    axes, rays = [], []
    for i, g in enumerate(groups):
        if len(groups) > 1:
            others = centers[np.arange(len(groups)) != i]
            # Independent bounded least-squares solution of the same cone test.
            fit = lsq_linear(others.T, centers[i], method="bvls", bounds=(0, np.inf), max_iter=20*n)
            assert fit.success
            if np.linalg.norm(fit.fun) <= .05:
                continue
        rays.extend(g)
        order = sorted(g, key=size.__getitem__)
        if len(g) > 1 and size[order[1]] <= 1.1*size[order[0]]:
            axes.append(None)
        else:
            axes.append(order[0])
    if None in axes:
        return reject("ambiguous scale", rays=rays)
    axes.sort()
    if not axes or rank not in (None, len(axes)):
        return reject("axis count", axes, rays)
    basis = chart[axes]
    s = svd(basis, compute_uv=False)
    if len(s) < len(axes) or min(s) <= 1e-8*max(s):
        return reject("dependent", axes, rays)
    weights = chart @ np.linalg.pinv(basis, rcond=1e-8)
    counts = np.rint(weights).astype(int)
    invalid = ((np.abs(weights-counts).max(1) > .2) | (counts.min(1) < 0)
               | (counts.max(1) <= 0) | (np.linalg.norm(counts@basis-chart, axis=1) > .05*size))
    counts[invalid] = -1
    return "rounding" if any(invalid) else "ok", axes, sorted(rays), counts


def score(name, response, raw):
    rank = None
    chart = response
    if name != "unfiltered":
        u, s, _ = svd(response, lapack_driver="gesvd")
        np.testing.assert_allclose(s, raw[name+"_spectrum"], atol=1e-12, rtol=0)
        chart = u[:, s >= .9]
        rank = chart.shape[1]
        assert rank == raw[name+"_rank"]
    reason, axes, rays, counts = decode(chart, rank)
    for attr, result in [("axes", axes), ("rays", rays), ("counts", counts)]:
        assert np.array_equal(result, raw[name+"_"+attr]), (name, attr, result, raw[name+"_"+attr])
    E = raw["key"]
    units = {i for i, row in enumerate(E) if sum(row) == 1}
    exact = set(axes) == units
    hits = 0
    if exact:
        # Every proposed unit labels an entire count column, even on failed tables.
        hits = sum(np.all(counts @ E[axes] == E, axis=1))
    return dict(primitive=exact, table=exact and hits == len(E), rows=hits,
                abstained=sum(not len(row) or min(row) < 0 for row in counts),
                reason=reason, rank=rank, axis_total=len(axes), all_rays=set(rays) == units,
                missing=len(units-set(axes)), extra=len(set(axes)-units),
                decoys=len((set(axes)-units) & set(raw["absent"])))


def panel(case, saved):
    d, cap, mask, seed = case
    with np.load(folder/f"{seed}.npz", allow_pickle=False) as archive:
        raw = dict(archive)
    assert all(np.isfinite(a).all() for a in raw.values())
    B, noise = split(*case, raw)
    m, n = B.shape
    rank = exact_rank(B)
    Q = qr(B.T, pivoting=True)[0][:, rank:]
    projector = Q @ Q.T
    assert np.max(np.abs(B@projector)) < 1e-12
    absent = set(range(n))-set(raw["visible"][:, 2])
    assert sorted(absent) == list(raw["absent"])
    units = set(np.where(raw["key"].sum(axis=1) == 1)[0])
    scalars = dict(d=d, cap=cap, mask=mask, seed=seed, n=n, visible=m, hidden=len(raw["hidden"]),
                   disguised=len(absent-units), no_output_exact=absent == units)
    assert all(saved[k] == v for k, v in scalars.items())
    # Initial states, saved health and slope convergence. No integration.
    responses = {"direct": projector}
    tangent = {}
    maxerr = half = 0.
    min_rate = min_strength = min_gain = np.inf
    max_angle = 0.
    steps = {}
    live_clock = raw["live_tau"][:, 0]
    for a in ("live", "fixed", "matched", "strong"):
        X, K, F, rate, tau, times = [raw[a+"_"+suffix] for suffix in ("x", "k", "F", "rate", "tau", "times")]
        assert np.array_equal(times, live_clock if a == "matched" else [0., .25, 2.])
        assert np.all(X[:, 0] == 0) and np.max(np.abs(X)) <= .021
        min_rate = min(min_rate, rate.min())
        min_strength = min(min_strength, K.min())
        min_gain = min(min_gain, np.diff(F, axis=0).min())
        max_angle = max(max_angle, np.abs(X).max())
        assert min_strength > 0 and min_rate >= 0 and min_gain >= -1e-9
        steps[a] = int(raw[a+"_steps"][-1])
        if a == "live":
            assert np.all(K[0] == 1) and np.min(K[-1]-K[0]) > .1
        else:
            strength = 2 if a == "strong" else 1
            assert np.all(K == strength) and np.max(np.abs(tau-strength*times[:, None])) <= 1e-10
        kicks = X[:, 1:].reshape(3, 4, n, n)
        assert np.array_equal(kicks[0], np.array([.02, -.02, .01, -.01])[:, None, None]*np.eye(n))
        large, small = [(kicks[:, i]-kicks[:, i+1]).swapaxes(1, 2)/step for i, step in [(0, .04), (2, .02)]]
        tangent[a] = small+(small-large)/3
        half = max(half, np.max(np.abs(large-small)))
        for slope, pull in zip(tangent[a], tau[:, 0]):
            maxerr = max(maxerr, np.max(np.abs(slope-expm(-pull*(B.T@B)))))
        responses[a+"_early"] = large[1]+noise[0]
        responses[a] = large[2]+noise[1]
        if a == "live":
            responses.update(clean=large[2], stress=large[2]+10*noise[1], unfiltered=responses[a])
    matched = np.max(np.abs(tangent["live"]-tangent["matched"]))
    assert maxerr <= 1e-5 and half <= 1e-4 and matched <= 1e-5 and saved["health"]["valid"]
    kick = raw["live_F"][0, 1:]-raw["live_F"][0, 0]
    health = dict(tangent_gap=maxerr, halving_gap=half, matched_gap=matched, angle=max_angle,
                  clock_gap=np.abs(live_clock-raw["matched_tau"][:, 0]).max(),
                  frozen=0, quiet=0, kick_max=kick.max(), kick_min=kick.min(),
                  live_min_gain=raw["live_k"][-1].min()-1, min_capital_increment=min_gain,
                  min_rate=min_rate, min_strength=min_strength, pull=live_clock[-1],
                  trajectories_per_arm=4*n+1)
    assert saved["health"]["steps"] == steps
    assert all(abs(saved["health"][k]-v) < 1e-12 for k, v in health.items())
    s = svd(B, compute_uv=False)
    assert np.count_nonzero(s >= 1e-7) == np.count_nonzero(s > 1e-10) == rank
    clean = responses["clean"]
    diagnostics = dict(nullity=n-rank, gap=s[rank-1]**2,
                       noise_norm=max(np.linalg.norm(M, 2) for M in noise),
                       conserved_gap=np.linalg.norm(projector@clean-projector, 2),
                       endpoint_gap=np.max(np.abs(clean-projector)),
                       paired_gap=np.max(np.abs(responses["live"]-responses["matched"])))
    assert all(abs(saved["diagnostics"][k]-v) < 1e-12 for k, v in diagnostics.items())
    scores = {a: score(a, matrix, raw) for a, matrix in responses.items()}
    assert scores.keys() == saved["scores"].keys()
    for a, s in scores.items():
        assert s == saved["scores"][a], (seed, a, s, saved["scores"][a])
    return dict(**scalars, scores=scores, **diagnostics)


def summarize(rows):
    result = dict(panels=len(rows), sites=sum(r["n"] for r in rows),
                  disguised=sum(r["disguised"] for r in rows),
                  no_output_exact=sum(r["no_output_exact"] for r in rows),
                  minimal_nullity=sum(r["nullity"] == r["d"] for r in rows), scores={})
    for a in rows[0]["scores"]:
        scores = [r["scores"][a] for r in rows]
        columns = ("abstained", "all_rays", "decoys", "extra", "missing", "primitive", "rows", "table")
        totals = {k: sum(int(s[k]) for s in scores) for k in columns}
        totals["rank_exact"] = None if a == "unfiltered" else sum(s["rank"] == r["d"] for r, s in zip(rows, scores))
        totals["reasons"] = dict(Counter(s["reason"] for s in scores))
        result["scores"][a] = totals
    return result


entries = [report["fixture"], *report["panels"]]
assert len(entries) == len(cases)
fixture, *panels = [panel(c, entry) for c, entry in zip(cases, entries)]
complete = recovery = advantage = True
for d in (2, 3, 4):
    for m in masks:
        group = summarize([p for p in panels if p["d"] == d and p["mask"] == m])
        assert group == report["groups"][f"{d}_{m}"]
        s = group["scores"]
        if m == "complete":
            complete &= s["live"]["table"] == s["direct"]["table"] == group["no_output_exact"] == 8
        if m == "masked":
            live = s["live"]
            recovery &= min(live["primitive"], live["table"]) >= 6 and live["primitive"]-group["no_output_exact"] >= 4
            advantage &= all(live["table"]-s[a]["table"] >= 2 for a in ("fixed", "strong", "matched", "direct"))
for m in masks:
    group = summarize([p for p in panels if p["mask"] == m])
    assert group == report["pooled"][m]
    print(m, group["minimal_nullity"], group["disguised"], group["no_output_exact"])
    print({a: (s["primitive"], s["table"], s["rows"], s["abstained"]) for a, s in group["scores"].items()})
verdicts = dict(complete=complete, recovery=complete and recovery, advantage=complete and recovery and advantage)
decisions = {k: "PASS" if v else "HONEST NULL" for k, v in verdicts.items()}
assert dict(instrument=True, **decisions) == report["decisions"] == log["decisions"]
print("peak noise, QR conserved gap", max(p["noise_norm"] for p in panels), max(p["conserved_gap"] for p in panels))
print("masked losses", [(p["seed"], a, p["scores"][a]["reason"]) for p in panels
                        for a in ("live", "unfiltered") if p["mask"] == "masked" and not p["scores"][a]["table"]])
print("sparse excess nullity", Counter(p["nullity"]-p["d"] for p in panels if p["mask"] == "sparse"))
print(decisions)
