"""Post-run R-P2 audit. Read committed evidence only. No production imports or simulation."""
from collections import Counter, defaultdict
import gzip
from hashlib import sha256
from itertools import combinations_with_replacement, product
import json
from pathlib import Path
from subprocess import check_output

import numpy as np
from scipy.linalg import svd
from scipy.optimize import nnls
from scipy.spatial.distance import cdist

ROOT = Path(__file__).resolve().parents[4]
BASE = Path("results/geometry_of_number/primes")
PRIOR = BASE / "run"
SWEEP = BASE / "robustness/sweep"
P1 = "d671a89475ef5f06c4915a51eaff77ea0d4777d9"
LOCK = "a2750eb525be779f0a152fea5842fb8e2a4dbc1e"
RAW = "a4199bbb633ce8e0d09002766b25b0e854241db5"
LEVELS = [0, 20, 30, 40, 50, 60, 70, 80, 90, 100, 120, 140, 160, 180, 200, 240, 320]
ARMS = ["live", "fixed", "matched", "strong", "projector"]
MASKS = ["complete", "masked", "sparse"]
CASES = [[d, 5-d, m, 1612000 + 100*(d-2) + 10*i + k]
         for d in range(2, 5) for i, m in enumerate(MASKS) for k in range(8)]
FIXTURE = [2, 2, "masked", 1611999]


def check(ok, why):
    if not ok:
        raise ValueError(why)


def git(*args):
    return check_output(["git", *args], cwd=ROOT)


def digest(data):
    return sha256(data).hexdigest()


def verify():
    p1hash = "0e23a905122a4d85157e1b984ecb0297a20af165c9260a6b724031a21c4101aa"
    check(git("rev-parse", RAW+"^").decode().strip() == LOCK, "lock parent")
    for folder, rev, source, expected in (
        (PRIOR, P1, "453bc57c8c75fc0b741a8a5fc1e4a52954633dab",
         p1hash),
        (SWEEP, RAW, LOCK, "31c6f7ab9c75ff1e332557b832d4eb9863b7ccc2735164196d06e182a63b0381"),
    ):
        git("diff", "--quiet", rev, "--", str(folder))
        manifest = (ROOT/folder/"receipts.sha256").read_bytes()
        check(digest(manifest) == expected and len(manifest.splitlines()) == 75, folder)
        for line in manifest.decode().splitlines():
            h, name = line.split()
            check(digest((ROOT/folder/name).read_bytes()) == h, name)
        header = json.loads((ROOT/folder/"lock.json").read_bytes())
        check(header["commit"] == source and header["cases"] == CASES
              and header["fixture"] == FIXTURE, "seeds")
        files = header["files"]
        for name, h in files.items():
            check(digest(git("show", source+":"+name)) == h, name)
        bundle = files
        if folder == SWEEP:
            bundle = dict(files=files, source_commit=P1, source_manifest_sha256=p1hash,
                          cases=CASES, fixture=FIXTURE, levels=LEVELS, paths=3,
                          domain=16121602, arms=ARMS)
            check(all(header[k] == v for k, v in bundle.items()), "parameters")
        encoded = json.dumps(bundle, sort_keys=True, indent=2) + "\n"
        check(digest(encoded.encode()) == header["pre_run_bundle_sha256"], "bundle")
        print(folder, len(files), "sources", expected)


def inputs(case, z):
    d, cap, mask, seed = case
    rng = np.random.default_rng([seed, 0])
    key = rng.permutation(list(product(range(cap+1), repeat=d))[1:])
    check(np.array_equal(key, z["key"]), "answer key")
    n = len(key)
    indices = {tuple(x): i for i, x in enumerate(key)}
    facts = [(i, j, indices[t]) for i, j in combinations_with_replacement(range(n), 2)
             if (t := tuple(key[i]+key[j])) in indices]
    m = len(facts)
    keep = set(range(m))
    if mask == "masked":
        products = Counter(t for _, _, t in facts)
        factors = {x for a, b, _ in facts for x in (a, b)}
        hide = rng.choice([i for i, (_, _, t) in enumerate(facts)
                           if products[t] == 1 and t in factors])
        keep.remove(hide)
        keep.difference_update(rng.choice(sorted(keep), len(keep)-4*m//5, replace=False))
    if mask == "sparse":
        keep = set(rng.permutation(m)[:3*n//5])
    for name, visible in (("visible", True), ("hidden", False)):
        expected = [f for j, f in enumerate(facts) if (j in keep) == visible]
        check(z[name].tolist() == [list(f) for f in expected], name)

    eye = np.eye(n)
    a, b, c = z["visible"].T
    B = eye[a] + eye[b] - eye[c]
    signals = {"projector": eye - np.linalg.pinv(B) @ B}
    for arm in ARMS[:-1]:
        phases = z[arm+"_x"]
        times = z[arm+"_times"]
        end = z["live_tau"][-1, 0] if arm == "matched" else 2
        check(abs(times[-1] - end) < 1e-10, "time")
        positive, negative = [np.where((phases[0] == kick).any(axis=1))[0]
                              for kick in (.02, -.02)]
        check(np.array_equal(phases[0, positive], eye*.02)
              and np.array_equal(phases[0, negative], -eye*.02), "tap ordering")
        signals[arm] = (phases[-1, positive].T - phases[-1, negative].T) * 25
    return key, signals, n - np.linalg.matrix_rank(B)


def chart(signal, pred, inspect_axes):
    # Alternate LAPACK driver. Left-chart rotation cancels in contrasts and distances.
    u, s, _ = svd(signal, lapack_driver="gesvd")
    r = np.count_nonzero(s >= .90)
    check(pred["rank"] == r and np.allclose(s[r-1:r+1], [pred["last"], pred["next"]],
                                            atol=1e-11, rtol=0), "spectrum")
    x = u[:, :r]
    lengths = np.linalg.norm(x, axis=1)
    check(min(lengths) > 1e-8, "silent site")
    unit = x / lengths[:, None]
    links = cdist(unit, unit) <= .04
    overlap = np.any((links @ links) & ~links)
    check(overlap == (pred["reason"] == "angular overlap"), "clique test")
    if overlap:
        check(pred["axes"] == [], "overlap axes")
    elif inspect_axes:
        groups = sorted({tuple(np.flatnonzero(row)) for row in links})
        centers = np.array([unit[list(g)].sum(axis=0) for g in groups])
        centers /= np.linalg.norm(centers, axis=1)[:, None]
        outer = []
        for i, members in enumerate(groups):
            others = np.delete(centers, i, axis=0).T
            weights, _ = nnls(others, centers[i], maxiter=20*len(x))
            if np.linalg.norm(centers[i] - others @ weights) > .05:
                order = sorted(members, key=lengths.__getitem__)
                check(len(order) == 1 or lengths[order[1]] > 1.1*lengths[order[0]], "tie")
                outer.append(order[0])
        check(sorted(outer) == pred["axes"], "primitive reconstruction")
    return x


def rescore(key, pred, x):
    n, d = key.shape
    axes = pred["axes"]
    rank = x.shape[1] == d
    primitive = sorted(axes) == np.flatnonzero(key.sum(axis=1) == 1).tolist()
    score = dict(rank=int(rank), primitive=int(primitive), eligible=0, hits=0, table=0,
                 refused=0, wrong=0, rejected_correct=0, rounded=0)
    if len(axes) != x.shape[1]:
        check(pred["counts"] is None and pred["reason"] in ("angular overlap", "axis count"),
              "unsolved")
    else:
        basis = x[axes]
        singular = np.linalg.svd(basis, compute_uv=False)
        check(singular[-1] > 1e-8*singular[0] and abs(singular[-1]-pred["smin"]) < 1e-10,
              "unit matrix")
        coef = np.array(pred["coef"])
        check(np.allclose(x @ np.linalg.inv(basis), coef, atol=1e-9, rtol=1e-9), "contrast")
        nearest = coef.round()
        fit = np.linalg.norm(x - nearest @ basis, axis=1) / np.linalg.norm(x, axis=1)
        check(np.allclose(fit, pred["relative"], atol=1e-10, rtol=1e-10), "residual")
        gap = np.abs(coef-nearest).max(axis=1)
        refused = (gap > .20) | (fit > .05) | (nearest < 0).any(axis=1) | ~nearest.any(axis=1)
        counts = nearest.copy()
        counts[refused] = -1
        check(np.array_equal(counts, pred["counts"]) and
              pred["reason"] == ("rounding" if refused.any() else "ok"), "guard")
        if rank and primitive:
            # The key rows at the predicted sites form one permutation matrix for all sites.
            truth = key @ key[axes].T
            correct = (nearest == truth).all(axis=1)
            hits = np.count_nonzero(correct & ~refused)
            score.update(eligible=n, hits=hits, table=int(hits == n), rounded=int(correct.all()),
                         refused=np.count_nonzero(refused), wrong=np.count_nonzero(~correct & ~refused),
                         rejected_correct=np.count_nonzero(correct & refused))
            err = np.linalg.norm(x - truth @ basis, axis=1)
            displacement = np.abs(coef - truth).max(axis=1)
            check(np.all(displacement <= err / singular[-1] + 1e-9), "row error bound")
            if score["table"]:
                return score, "exact"
            if displacement.max() >= .5:
                return score, "half_boundary"
            if fit.max() > .05:
                return score, "both" if gap.max() > .20 else "fit"
            return score, "coefficient"
    return score, ("rank" if not rank else "axes" if not primitive else "solve")


def readings(case):
    seed = case[-1]
    with np.load(ROOT/PRIOR/f"{seed}.npz", allow_pickle=False) as z:
        key, signals, nullity = inputs(case, z)
    raw = json.loads(gzip.decompress((ROOT/SWEEP/f"{seed}.json.gz").read_bytes()))
    check(raw["seed"] == seed and raw["nullity"] == nullity and
          (nullity == case[0]) == (case[2] != "sparse"), "nullity")
    n = len(key)
    check(raw["clean"]["level"] == 0 and len(raw["paths"]) == 3, "design")
    samples = [(raw["clean"], np.zeros((n, n)))]
    for j, path in enumerate(raw["paths"]):
        pair = np.random.default_rng([16121602, seed, j]).standard_normal((2, n, n))
        check(path["path"] == j and np.array_equal(pair, path["normal"]), "paired draws")
        check([v["level"] for v in path["samples"]] == LEVELS[1:], "grid")
        for point in path["samples"]:
            samples.append((point, (pair[0]-pair[1]) * (point["level"]/40000)))

    for point, noise in samples:
        level = point["level"]
        norm = point["perturbation"]
        check(abs(svd(noise, compute_uv=False)[0]-norm) < 1e-12, "noise scaling")
        scores = {}
        check(set(point["predictions"]) == set(ARMS), "arms")
        for arm in ARMS:
            pred = point["predictions"][arm]
            inspect = arm == "live" and case[2] == "masked" and level == 60
            x = chart(signals[arm]+noise, pred, inspect)
            scores[arm], stage = rescore(key, pred, x)
            if arm == "live":
                reason = stage
            else:
                delta = scores["live"]["table"] - scores[arm]["table"]
                scores[arm].update(live_wins=int(delta > 0), live_losses=int(delta < 0))
        yield level, n, norm, scores, reason


def summarize(rows):
    curve = []
    for level in LEVELS:
        cells = rows[level]
        totals = {arm: Counter() for arm in ARMS}
        causes = Counter()
        for n, norm, scores, stage in cells:
            for arm in ARMS:
                totals[arm].update(scores[arm])
            causes[stage] += 1
        totals["live"]["stages"] = dict(causes)
        curve.append(dict(level=level, n=len(cells), sites=sum(r[0] for r in cells),
                          norm_max=max(r[1] for r in cells),
                          scores={a: dict(t) for a, t in totals.items()}))
    bounds = {a: {} for a in ARMS}
    grid = [None] + LEVELS + [None]
    for arm in ARMS:
        for metric in ("rank", "primitive", "rounded", "table"):
            i = next((i for i, point in enumerate(curve)
                      if point["scores"][arm][metric]/point["n"] < .9), len(curve))
            bounds[arm][metric] = grid[i:i+2]
    return dict(curve=curve, bounds=bounds)


def main():
    verify()
    rows = defaultdict(lambda: defaultdict(list))
    for case in [FIXTURE, *CASES]:
        d, _, mask, seed = case
        for level, *row in readings(case):
            if level == 0:
                check(all(bool(s["table"]) == (mask != "sparse") for s in row[2].values()),
                      "clean pattern")
            if case != FIXTURE:
                rows[mask][level].append(row)
                if mask == "masked":
                    rows[str(d)][level].append(row)
    groups = {m: summarize(rows[m]) for m in MASKS}
    shapes = {str(d): summarize(rows[str(d)]) for d in (2, 3, 4)}
    masked = groups["masked"]
    end = masked["bounds"]["live"]
    table, axes, rank = [end[k][1] for k in ("table", "primitive", "rank")]
    breach = rows["masked"][table]
    misses = [r[-1] for r in breach if r[-1] != "exact"]
    guarded = sum(s in ("fit", "coefficient", "both") for s in misses)
    positive = [r[2] for level in LEVELS[1:] for r in rows["masked"][level]]
    wins = {a: sum(r[a]["table"] for r in positive) for a in ARMS}
    advantage = wins["live"] - max(wins[a] for a in ARMS[1:]) >= .05*len(positive)
    ordered = table is not None and axes is not None and table < axes and (rank is None or axes < rank)

    def verdict(ok):
        return "PASS" if ok else "HONEST NULL"

    decisions = dict(clean=True, ordered=verdict(ordered), rejection_first=verdict(
        guarded > len(misses)/2), advantage=verdict(advantage))
    report = dict(groups=groups, masked_by_dimension=shapes, decisions=decisions,
                  tier="PRELIMINARY / EXPLORATORY")
    check(report == json.loads((ROOT/SWEEP/"report.json").read_bytes()), "full report")
    print("Matched full report", decisions)
    print("Masked living", end, "breach failures", Counter(misses))
    print("Positive grid", len(positive), wins)
    for a in ARMS[1:]:
        print(a, "paired live wins/losses",
              [sum(r[a][k] for r in positive) for k in ("live_wins", "live_losses")])


if __name__ == "__main__":
    main()
