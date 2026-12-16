"""Independent, post-unblinding order and scale replay.

Use the disclosed exponent coordinates to certify the span of allowed scores,
then clip integer rays one comparison at a time. No production imports. Only
normalization, summary statistics and comparisons to saved floats use floats.
"""

from collections import defaultdict
import hashlib
import json
from math import gcd
from pathlib import Path

import numpy as np


ARCHIVE = Path(__file__).resolve().parents[3] / "results/geometry_of_number/order_clues"
LEVELS = (0, 4, 16, 64, 256)
TOL = 1e-8


def require(ok, reason):
    if not ok:
        raise ValueError(reason)


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def rank2(facts):
    """Rank modulo two lower-bounds rational rank by the minor criterion."""
    pivots = {}
    for a, b, c in facts.tolist():
        x = (1 << a) ^ (1 << b) ^ (1 << c)
        while x:
            i = x.bit_length()
            if i not in pivots:
                pivots[i] = x
                break
            x ^= pivots[i]
    return len(pivots)


def advance(rays, faces, h):
    """Intersect the pointed cone with the halfspace h.w >= 0."""
    y = rays @ h
    if min(y) >= 0:
        return rays, faces
    require(max(y) > 0, "Lost strict feasible point")
    keep = set(map(tuple, rays[y >= 0].tolist()))
    incidence = (rays @ faces.T) == 0
    # A crossing edge gives a new ray. Two rays are adjacent exactly
    # when the smallest common face contains no other extreme rays.
    for i in np.flatnonzero(y > 0):
        for j in np.flatnonzero(y < 0):
            common = incidence[i] & incidence[j]
            if common.sum() < rays.shape[1] - 2:
                continue
            if np.all(incidence[:, common], axis=1).sum() != 2:
                continue
            v = (int(y[i]) * rays[j] - int(y[j]) * rays[i]).tolist()
            q = gcd(*v)
            keep.add(tuple(x // q for x in v))
    new = np.array(sorted(keep), dtype=np.int64)
    inequalities = np.vstack([faces, h])
    slack = inequalities @ new.T
    # For this archive d <= 5, |h_i| <= 4. With this bound, even
    # intermediate unreduced edge intersections fit in signed int64.
    require(np.min(slack) == 0 and np.max(new) < 10_000_000, "Invalid ray")
    return new, inequalities[slack.min(1) == 0]


def metrics(rays, codes, pairs, reverse, direction, target, saved):
    left, right = pairs.T
    ids = np.unique(pairs)
    vertices = codes @ rays.T
    vertices = vertices / vertices.mean(0)
    require(vertices.shape == saved.shape, "Vertex count")
    error = np.max(np.abs(vertices.T[:, None, :] - saved.T[None, :, :]), axis=2)
    peak = max(error.min(0).max(), error.min(1).max())
    require(peak < TOL, "Vertex mismatch")

    # Integers suffice to classify signs. A zero endpoint in the closure
    # can force a strict sign in the interior without a positive margin.
    signed = ((codes[right] - codes[left]) @ rays.T) * direction[:, None]
    require((signed.max(1) > 0).all(), "No feasible correct strict sign")
    forced = signed.min(1) >= 0
    strict = signed.min(1) > 0
    observed = (saved[right] - saved[left]) * direction[:, None]
    require(np.array_equal(forced, observed.min(1) >= -TOL), "Forced sign")
    require(np.array_equal(strict, observed.min(1) > TOL), "Positive margin")

    gap = vertices[right] - vertices[left]
    pred = gap.mean(1)
    truth = target[right] - target[left]
    out = dict(
        forced=forced[reverse].mean(),
        margin=strict[reverse].mean(),
        contrast_width=np.ptp(gap[reverse], axis=1).mean(),
        vertices=vertices.shape[1],
        score_width=np.ptp(vertices[ids], axis=1).mean(),
        rmse=np.square(vertices[ids].mean(1) - target[ids]).mean() ** 0.5,
        stress=(np.square(abs(pred) - abs(truth)).sum() / np.square(truth).sum()) ** 0.5,
        additive=np.where(abs(pred) <= TOL, 0.5, pred * truth > 0)[reverse].mean(),
    )
    return out, peak


def replay(path):
    def get(name):
        with np.load(ARCHIVE / "panels" / name / path.name) as f:
            return dict(f)

    t = get("truth")
    c = get("clues")["order"]
    facts = get("products")["facts"]
    pairs = get("probes")["pairs"]
    codes = t["codes"]
    n, d = codes.shape
    primes = np.array([2, 3, 5, 7, 11])[:d]
    # Each unit generator occurs. The d independent additive columns
    # give an upper bound n-d on rank, matched by the modular lower bound.
    a, b, p = facts.T
    require(np.all(codes[a] + codes[b] == codes[p]), "Product equations")
    require(all((codes == x).all(1).any() for x in np.eye(d, dtype=int)), "Axes")
    require(rank2(facts) == n - d, "Span not certified")
    require(not np.isin(pairs, c).any(), "Clue and probe overlap")
    require((codes[c[0, :, :, 1]].sum(2) != codes[c[0, :, :, 0]].sum(2)).all(), "Transfer filter")
    left, right = pairs.T
    sizes = np.stack([(primes**codes).prod(1), (primes[::-1] ** codes).prod(1)])
    require(np.array_equal(sizes, t["sizes"]), "Sizes")
    directions = np.sign(sizes[:, right] - sizes[:, left])
    require(not (directions == 0).any(), "Tied truth")
    orbit = np.sort(codes, axis=1)
    reverse = (directions[0] != directions[1]) & (orbit[left] == orbit[right]).all(1)
    require(np.array_equal(reverse, t["reverse"]), "Reversal panel")

    with np.load(ARCHIVE / "scores" / path.name) as z:
        for tr, track in enumerate(("transfer", "unrestricted")):
            for w in range(2):
                rays = faces = np.eye(d, dtype=np.int64)
                raw = np.log(sizes[w])
                target = raw / raw.mean()
                for k in range(max(LEVELS) + 1):
                    if k:
                        i, j = c[tr, w, k - 1]
                        require(sizes[w, j] > sizes[w, i], "Inconsistent clue")
                        rays, faces = advance(rays, faces, codes[j] - codes[i])
                    if k in LEVELS:
                        saved = z[f"vertices_{tr}_{w}_{k}"]
                        out, error = metrics(
                            rays, codes, pairs, reverse, directions[w], target, saved
                        )
                        yield f"{track}_{k}", out, len(pairs), rays.max(), error


def main():
    report = ARCHIVE / "scores/report.json"
    r = json.loads(report.read_bytes())
    print("report digest", digest(report))
    for bank in ["panels", "scores"]:
        folder = ARCHIVE / bank
        lock = json.loads((folder / "lock.json").read_bytes())
        require(lock["pre_run_bundle_sha256"] == digest(folder / "pre.json"), "Pre-run digest")
        for name, h in lock["files"].items():
            require(digest(folder / name) == h, name)

    peak = diff = sets = pairs = max_v = 0
    averages = defaultdict(list)
    for tag, mask in r["masks"].items():
        stats = defaultdict(list)
        for key, row, count, largest, error in replay(Path(tag + ".npz")):
            stats[key].append(row)
            sets += 1
            pairs += count
            max_v = max(max_v, largest)
            peak = max(peak, error)
        for key, records in stats.items():
            for metric in records[0]:
                val = np.mean([q[metric] for q in records])
                averages[key, metric].append(val)
                diff = max(diff, abs(val - mask[key][metric]))
    for (key, metric), xs in averages.items():
        diff = max(diff, abs(np.mean(xs) - r["mean"][key][metric]))
        if key in ("transfer_0", "transfer_256"):
            print(key, metric, np.mean(xs))
    require(diff < TOL, "Summary discrepancy")
    print(
        "panels",
        len(r["masks"]),
        "vertex sets",
        sets,
        "pair instances",
        pairs,
        "largest integer primitive entry",
        max_v,
        "vertex peak error",
        peak,
        "summary peak error",
        diff,
    )


if __name__ == "__main__":
    main()
