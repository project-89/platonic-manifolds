"""Independent post-run check of R-E dynamics, reversal readouts and sampling.

Uses archived tie choices and permutations. Reconstructs each star in the
original feature space with unscaled Bessel functions. No production imports.
Does not check polytope enumeration or secondary product predictions.
"""
from hashlib import sha256
import json
from pathlib import Path

import numpy as np
from scipy.sparse import csr_matrix
from scipy.special import i0, i1


HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2] / "results/geometry_of_number/order_clues"
ARMS = ("live", "fixed", "reassigned", "direct", "degree", "control")


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def load(path):
    with np.load(path) as data:
        return dict(data)


def require(ok, label):
    if not ok:
        raise ValueError(label)


def check(errors, key, observed, saved):
    delta = float(np.max(abs(np.asarray(observed) - np.asarray(saved))))
    require(delta < 1e-11, f"{key} error {delta}")
    errors[key] = max(errors.get(key, 0.), delta)


def unit(x):
    return x / np.linalg.norm(x, axis=1)[:, None]


def charts(facts, n, z, errors):
    a, b, c = facts.T
    counts = np.zeros((n, 4*n))
    for u, v, output in facts:
        for i, j in ((u, v), (v, u)):
            counts[i, j] += 1
            counts[i, n+output] += 1
            counts[output, 2*n+i] += 1
    ids = np.arange(n)
    counts[ids, 3*n+ids] = 1
    direct = unit(counts)
    degree = unit(np.c_[np.ones(n), np.log1p(np.bincount(np.r_[a, b], minlength=n)),
                        np.log1p(np.bincount(c, minlength=n))])
    near = z["neighbors"]
    gram = direct @ direct.T
    np.fill_diagonal(gram, -1.)
    check(errors, "top", gram[ids[:, None], near], np.sort(gram, axis=1)[:, -1:-26:-1])

    def state(k):
        field = csr_matrix((np.log(i0(k)).ravel(), near.ravel(), np.arange(n+1)*25),
                           shape=(n, n))
        return unit(field @ direct)

    weights = np.ones((n, 25))
    fixed = state(weights)
    for step in range(17):
        live = state(weights)
        align = (live @ direct.T)[ids[:, None], near]
        capital = np.sum(np.log(i0(weights))*align - weights**2/25, axis=1)
        check(errors, "capital", capital, z["capital"][step])
        gradient = align*i1(weights)/i0(weights) - 2*weights/25
        if step == 16:
            break
        check(errors, "motion", np.linalg.norm(gradient, axis=1)/8, z["movement"][step])
        weights += gradient/8
    check(errors, "gradient", gradient, z["residual"])
    check(errors, "weight", weights, z["weights"])
    check(errors, "response", np.linalg.norm(live-fixed, axis=1), z["fixed_response"])
    shuffled = state(weights[ids[:, None], z["order"]])
    features = (live, fixed, shuffled, direct, degree, live[z["relabel"]])
    kernels = np.stack([f @ f.T for f in features])
    check(errors, "gram", kernels, z["grams"])
    return kernels


def mask(file, row, errors):
    z = load(file)
    x, y, q, t = [load(ROOT/"panels"/group/file.name)
                  for group in ("products", "clues", "probes", "truth")]
    n = int(x["n"])
    facts = x["facts"]
    kernels = charts(facts, n, z, errors)
    a, b, c = facts.T
    codes = t["codes"]
    primes = np.array([2, 3, 5, 7, 11])[:codes.shape[1]]
    sizes = np.array([(p**codes).prod(1) for p in (primes, primes[::-1])])
    check(errors, "sizes", sizes, t["sizes"])
    check(errors, "add", codes[a]+codes[b], codes[c])
    used = set(map(tuple, np.sort(facts[:, :2], axis=1)))
    require(used.isdisjoint(map(tuple, np.sort(q["operands"], axis=1))), "Product overlap")
    check(errors, "add", codes[q["operands"]].sum(1), codes[t["products"]])

    i, j = q["pairs"].T
    require(len(np.unique(q["pairs"])) == n-3*n//5, "Probe count")
    signs = np.sign(sizes[:, i] - sizes[:, j])
    same = (np.sort(codes[i], 1) == np.sort(codes[j], 1)).all(1)
    rev = same & (signs[0] != signs[1])
    require(np.array_equal(rev, t["reverse"]) and np.array_equal(same, t["same_orbit"]), "Strata")
    require(set(q["pairs"].flat).isdisjoint(y["order"].flat), "Clue overlap")
    lo, hi = y["order"][0, 0].T
    require(np.all(codes[lo].sum(1) != codes[hi].sum(1)), "Transfer filter")

    def score(value, world):
        diff = value[..., i] - value[..., j]
        votes = np.where(abs(diff) > 1e-8, np.sign(diff)*signs[world], 0)
        return .5*(1 + votes[..., rev].mean(-1))

    for index, name in enumerate(("transfer", "unrestricted")):
        track = y["order"][index]
        require(np.array_equal(np.sort(track[0], 1), np.sort(track[1], 1)), "Unpaired clues")
        for budget in (0, 4, 16, 64, 256):
            both = []
            saved = row[f"{name}_{budget}"]
            for w, clues in enumerate(track):
                low, high = clues[:budget].T
                require(np.all(sizes[w, high] > sizes[w, low]), "Clue orientation")
                values = (np.mean(kernels[:, :, high] - kernels[:, :, low], axis=2)
                          if budget else np.zeros((6, n)))
                check(errors, "reader", values, z[f"reader_{index}_{w}_{budget}"])
                both.append(score(values, w))
                suffix = "_original" if w == 0 else "_swapped_on_original"
                check(errors, "orig", score(values, 0), [saved[k+suffix] for k in ARMS])
            paired = np.mean(both, axis=0)
            check(errors, "paired", paired, [saved[k] for k in ARMS])
            if name == "transfer" and budget == 256:
                primary = paired

    cut, uniform = [], []
    for w in range(2):
        keep = np.argsort(sizes[w, c], kind="stable")[:len(c)//2]
        check(errors, "keep", keep, y["keep"][w])
        for idx, dest, key in ((keep, cut, f"cut_{w}"), (np.arange(len(keep)), uniform, "uniform")):
            value = -np.bincount(facts[idx, :2].ravel(), minlength=n)
            check(errors, "count", value, z[key])
            dest.append(score(value, w))
    check(errors, "cut", np.mean(cut), row["cutoff"]["cut"])
    check(errors, "uniform", np.mean(uniform), .5)
    return int(rev.sum()), np.r_[primary, np.mean(cut)]


def main():
    for directory in (ROOT/"panels", ROOT/"scores"):
        lock = json.loads((directory/"lock.json").read_bytes())
        require(digest(directory/"pre.json") == lock["pre_run_bundle_sha256"], "Pre-run seal")
        for filename, signature in lock["files"].items():
            require(digest(directory/filename) == signature, filename)
    scores = ROOT/"scores"
    pre = json.loads((scores/"pre.json").read_bytes())
    report = json.loads((scores/"report.json").read_bytes())
    require(digest(ROOT/"panels/lock.json") == pre["panels"], "Input seal")
    require(digest(scores/"lock.json") == report["lock"], "Output seal")
    require(digest(HERE/"PROTOCOL.md") == pre["protocol"], "Protocol")
    errors, boxes, total = {}, {}, 0
    for file in sorted(scores.glob("*.npz")):
        count, value = mask(file, report["masks"][file.stem], errors)
        total += count
        boxes.setdefault(file.stem.split("_")[0], []).append(value)
    require(len(boxes) == 4 and all(len(rows) == 8 for rows in boxes.values()), "Missing masks")
    rows = np.array([np.mean(v, axis=0) for v in boxes.values()])
    overall = rows.mean(0)
    for name, values in [*zip(boxes, rows), ("mean", overall)]:
        result = report["mean"] if name == "mean" else report["groups"][name]
        expected = [result["transfer_256"][a] for a in ARMS] + [result["cutoff"]["cut"]]
        check(errors, "summary", values, expected)

    def beats(indices, gap):
        return all(overall[0]-overall[k] >= gap and np.all(rows[:, 0] > rows[:, k]) for k in indices)

    transfer = overall[0] > .60 and np.all(rows[:, 0] > .5) and beats((4, 5), .02)
    plasticity = transfer and beats((1, 2, 3), .01)
    cutoff = overall[-1] > .60 and np.all(rows[:, -1] > .5)
    for name, passed in (("transfer", transfer), ("plasticity", plasticity), ("cutoff", cutoff)):
        require(passed == report["decisions"][name], name)
    print("PASS", total, "reversals", digest(scores/"report.json"))
    print("Maximum errors", errors)
    print(dict(zip((*ARMS, "cutoff"), overall.tolist())))


if __name__ == "__main__":
    main()
