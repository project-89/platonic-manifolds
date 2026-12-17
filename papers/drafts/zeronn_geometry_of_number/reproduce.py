"""Offline evidence replay from saved token vectors and anonymous tables."""
import argparse
from collections import Counter, defaultdict
from hashlib import sha256
from itertools import combinations
import json
from math import comb
from pathlib import Path

import numpy as np
from scipy.special import i0e, i1e

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
DATA = ROOT / "results/geometry_of_number"
PROOFS = ROOT / "experiments/geometry_of_number/lean"
EPS = 1e-12


def require(ok, reason):
    if not ok:
        raise ValueError(reason)


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def load(name):
    return json.loads((DATA / name).read_bytes())


def arrays(name):
    with np.load(DATA / name, allow_pickle=False) as source:
        data = dict(source)
    require(all(np.all(np.isfinite(v)) for v in data.values()), name)
    return data


def rotation_receipt():
    """The manuscript adds these isometry statements to the original study archive."""
    directory = PROOFS.parent / "ring_rotation"
    path = directory / "receipt.json"
    require(digest(path) == "2fa002a0f1dc48e91aae4eab64df379daf4effe91d35be886072ce5bfdf3304f",
            "rotation receipt")
    receipt = json.loads(path.read_bytes())
    require(digest(directory / "Rotation.lean") == receipt["sha256"], "rotation source")
    for name in ("ring_isometry", "nearer_isometry"):
        axioms = receipt["dependencies"]["GeometryOfNumber." + name]
        require(set(axioms) <= {"propext", "Classical.choice", "Quot.sound"}, name)


def sources():
    manifest = DATA / "receipts.sha256"
    for line in manifest.read_text().splitlines():
        expected, name = line.split()
        require(digest(DATA / name) == expected, name)
    receipt = PROOFS / "receipt.json"
    files = json.loads(receipt.read_bytes())["proofs"]
    cited = {"RingContrast.lean": ["matched_ring_cancel"],
             "Position.lean": ["pooled_permutation", "pooled_error_bound", "hundreds_units_error"],
             "PrimeSymmetry.lean": ["invariant_prime_pairs"]}
    for file, names in cited.items():
        require(digest(PROOFS / file) == files[file]["sha256"], file)
        for name in names:
            axioms = files[file]["dependencies"]["GeometryOfNumber." + name]
            require(set(axioms) <= {"propext", "Classical.choice", "Quot.sound"}, name)
    stages = {s: load(s + "/pre.json")["commit"] for s in ("anonymous", "inputs", "language", "position", "order")}
    return dict(empirical_manifest_sha256=digest(manifest), lean_receipt_sha256=digest(receipt),
                lean_sources=cited, locks=stages, atlas_sha256=load("inputs/pre.json")["atlas"])


def anonymous():
    """Primary budget only. Use the Gram eigenspace in place of the original SVD."""
    results = {}
    for arm in ("observed", "shuffled"):
        dims, hits = [], 0
        for seed in range(890101, 890109):
            d = arrays(f"anonymous/{seed}.npz")
            triples = d["triples"]
            require(len(set(map(tuple, np.sort(triples[:, :2], axis=1)))) == len(triples) == 4752, "split")
            held, train = triples[:512], triples[512:4608]
            i, j, k = train.T
            if arm == "shuffled":
                require(Counter(k) == Counter(d["control_4096"]), "output counts")
                k = d["control_4096"]
            eye = np.eye(255)
            matrix = eye[i] + eye[j] - eye[k]
            vals, vecs = np.linalg.eigh(matrix.T @ matrix)
            require(np.all((abs(vals) < 1e-9) | (vals > 1e-6)), "ambiguous rank")
            z = vecs[:, abs(vals) < 1e-9]
            dims.append(z.shape[1])
            query = z[held[:, 0]] + z[held[:, 1]]
            match = np.linalg.norm(query[:, None] - z[None], axis=2) < 1e-9
            count = match.sum(axis=1)
            answer = np.where(count == 1, match.argmax(axis=1), -1)
            np.testing.assert_array_equal(count, d[arm + "_4096_count"])
            np.testing.assert_array_equal(answer, d[arm + "_4096_answer"])
            hits += int((answer == held[:, 2]).sum())
        results[arm] = dict(nullities=dims, correct=hits, total=8 * len(held))
    return dict(design="Separate supplied additive law", training_rows=4096, **results)


def unit(x):
    return x / np.linalg.norm(x, axis=-1, keepdims=True)


def sign_screen(x):
    n = int((abs(x) > EPS).sum())
    wins = int((x > EPS).sum())
    tail = sum(comb(n, i) for i in range(wins, n + 1)) / (2 ** n)
    return dict(mean=float(x.mean()), wins=wins, ties=len(x)-n, n=len(x),
                reference_tail=tail, passed=bool(x.mean() > EPS and tail <= .05))


def star(gram, trace):
    """Rebuild the adaptive trajectory on the archived neighbor support."""
    ids = trace["neighbors"]
    threshold = np.partition(gram, -26, axis=1)[:, -26]
    require(np.all(ids != np.arange(900)[:, None]), "self edge")
    require(np.all(np.diff(np.sort(ids, axis=1)) > 0), "repeated neighbor")
    require(np.all(np.take_along_axis(gram, ids, axis=1) >= threshold[:, None] - EPS), "support")
    local = gram[ids[:, :, None], ids[:, None, :]]
    k = np.ones(ids.shape)
    for tick in range(17):
        field = np.log(i0e(k)) + k
        dots = (local @ field[:, :, None])[:, :, 0]
        size = np.sqrt((field * dots).sum(axis=1))
        capital = size - np.square(k).sum(axis=1)/25
        np.testing.assert_allclose(capital, trace["capital"][tick], atol=1e-10, rtol=0)
        if tick < 16:
            k += (dots/size[:, None]*i1e(k)/i0e(k) - 2*k/25) / 8
    np.testing.assert_allclose(k, trace["weights"], atol=1e-10, rtol=0)
    order = trace["order"]
    require(np.all(np.sort(order, axis=1) == np.arange(25)), "weight permutation")
    return field, np.ones_like(k), np.take_along_axis(field, order, axis=1)


def ring_scores(r, trace, book, counts, freq, lengths, p):
    """Regenerate edges, then fit the nuisance model without any ring endpoints."""
    first, second = r.ravel(), np.roll(r, -1, axis=1).ravel()
    outside = np.setdiff1d(np.arange(900), first)
    require(len(outside) == 504, "calibration split")
    l, u = outside[np.array(np.triu_indices(len(outside), 1))]
    tokens = unit(counts)
    overlap = tokens @ tokens.T
    digits = np.array([list(str(i)) for i in range(100, 1000)])

    def covariates(i, j):
        x, y = i + 100, j + 100
        ratio, gap = abs(np.log(x/y)), abs(x-y)/100
        same = digits[i] == digits[j]
        a, b = freq[i], freq[j]
        return np.column_stack((np.ones(len(i)), ratio, ratio**2, gap, gap**2, np.log(gap),
                                x+y, abs(a-b), (a-b)**2, a*b, abs(lengths[i]-lengths[j]),
                                same, same.sum(axis=1)**2, overlap[i, j]))

    direct = unit(counts @ book)
    gram = direct @ direct.T
    fields = star(gram, trace)
    targets = []

    def collect(g):
        targets.append(g[l, u])
        edges = g[first, second].reshape(r.shape)
        np.testing.assert_allclose(edges, trace["edges"][len(targets)-1], atol=1e-10, rtol=0)

    collect(gram)
    for field in fields:
        read = np.zeros_like(gram)
        np.put_along_axis(read, trace["neighbors"], field, axis=1)
        v = unit(read @ direct)
        collect(v @ v.T)
    collect(overlap)
    permutation_order = np.argsort(p, kind="stable")
    for seed in range(891801, 891809):
        rng = np.random.default_rng(seed)
        indexes = np.arange(len(book))
        for i in range(0, len(book), 32):
            block = permutation_order[i:i + 32]
            indexes[block] = rng.permutation(block)
        permuted = unit(counts @ book[indexes])
        collect(permuted @ permuted.T)
    coef = np.linalg.lstsq(covariates(l, u), np.column_stack(targets), rcond=1e-10)[0]
    fitted = (covariates(first, second) @ coef).T.reshape(trace["edges"].shape)
    np.testing.assert_allclose(fitted, trace["prediction"], atol=1e-9, rtol=0)
    return gram


def factors(panel, data, book, views):
    rings = np.vstack([panel["panels"][k] for k in ("both", "plain", "rest")])
    right = np.roll(rings, -1, axis=1)
    gcd, gaps = np.gcd(rings, right), right-rings
    require(rings.shape == (66, 6) and np.unique(rings).size == rings.size, "ring identity reuse")
    require(np.all(gaps[:, :3] == -gaps[:, 3:]), "signed steps")
    require(np.all(gcd[:, ::2] >= 7) and np.all(np.gcd(gcd[:, ::2], 30) == 1)
            and np.all(gcd[:, 1::2] == 1), "factor labels")
    lens = data["lengths"][0]
    require(np.all(lens[rings[:50]-100] == 1), "single token")
    counts = np.zeros((900, len(book)))
    freq = []
    for i, ids in enumerate(views[0]):
        p = data["p"][ids]
        np.add.at(counts[i], ids, 1e-4/(p+1e-4))
        freq.append(np.log(p).mean())
    z = arrays("language/plain.npz")
    gram = ring_scores(rings-100, z, book, counts, np.array(freq), lens, data["p"])
    summaries = {}
    for kind, edges in (("raw", z["edges"]), ("adjusted", z["edges"] - z["prediction"])):
        delta = edges[:, :50, ::2].mean(axis=2) - edges[:, :50, 1::2].mean(axis=2)
        groups = dict(zip(("direct", "live", "frozen", "reassigned", "overlap"), delta[:5]))
        groups["permuted"] = delta[5:].mean(axis=0)
        for a, b in [("direct", "permuted"), ("live", "direct"), ("live", "frozen"), ("live", "reassigned")]:
            groups[a + "_over_" + b] = groups[a] - groups[b]
        summaries[kind] = {k: sign_screen(x) for k, x in groups.items()}
    direct = all(result[k]["passed"] for result in summaries.values() for k in ("direct", "direct_over_permuted"))
    live = all(v["passed"] for result in summaries.values() for k, v in result.items() if k.startswith("live"))
    first = z["edges"][0, 0]
    cap = z["capital"]
    return gram, dict(design="Plain single-token rings, primary", **summaries,
        first=dict(nodes=rings[0].tolist(), gcd=gcd[0].tolist(), gap=abs(gaps[0]).tolist(),
                   cosines=first.tolist(), delta=float(first[::2].mean()-first[1::2].mean())),
        capital=dict(initial=float(cap[0].mean()), final=float(cap[-1].mean()),
                     minimum_increment=float(np.diff(cap, axis=0).min())),
        screens=dict(shared_factor=direct, adaptive_gain=live))


def credit(x):
    return np.where(abs(x) <= EPS, .5, (x > 0).astype(float))


def boundary(name, g, triplets):
    a, b, c = np.moveaxis(triplets-100, -1, 0)
    cosine = np.stack([g[a, b], g[a, c]], axis=-1)
    margin = cosine[:, :, 0] - cosine[:, :, 1]
    archived = arrays(f"language/{name}.npz")["margins"][0]
    np.testing.assert_allclose(margin, archived, atol=1e-12, rtol=0)
    return dict(cross_and_inside=credit(archived).sum(axis=0).tolist(),
                by_boundary=credit(archived).reshape(8, 20, 2).sum(axis=1).tolist(),
                first_cosines=cosine[0].round(12).tolist(), first_margins=archived[0].tolist())


def grid(cases):
    gap, sign, kind, a, b, c = cases.T
    require(np.all((gap >= 1) & (gap <= 33) & (abs(sign) == 1)), "gap or side")
    require(np.all((b-a == gap*sign) & (a-c == 2*gap*sign)), "distance")
    require(np.all((cases[:, 3:] >= 100) & (cases[:, 3:] < 1000)), "range")
    # Each direction permits 900 - 3g anchors at gap g.
    require(len(set(zip(a, sign, gap))) == len(a) == 2*sum(900-3*g for g in range(1, 34)), "grid")
    np.testing.assert_array_equal(kind, (a//100 != b//100) + 2*(a//100 != c//100))


def score_grid(cases, lengths, margins):
    gap, sign, kind, a, b, c = cases.T
    rates = []
    for k in range(3):
        ix = kind == k
        membership = gap[ix, None] == np.arange(1, 34)
        rates.append((credit(margins[:, ix]) @ membership) / membership.sum(axis=0))
    cells = defaultdict(lambda: [[], []])
    same = (lengths[a-100] == lengths[b-100]) & (lengths[a-100] == lengths[c-100])
    for i in np.flatnonzero(same & (kind < 2)):
        cells[gap[i], sign[i], a[i]//100, lengths[a[i]-100]][kind[i]].append(i)
    kept = {k: v for k, v in cells.items() if all(v)}
    matched = np.mean([[credit(margins[:, ids]).mean(axis=1) for ids in pair]
                       for pair in kept.values()], axis=0).T
    strata = dict(n=len(kept), gaps=sorted({int(k[0]) for k in kept}),
                  cases=[sum(len(pair[i]) for pair in kept.values()) for i in range(2)])
    scores = np.column_stack([*(r.mean(axis=1) for r in rates), matched])
    return scores, strata, (rates[0] > rates[1]).sum(axis=1)


def positions(panel, data, book, views, plain):
    cases = np.array(panel["cases"])
    require(cases.shape == (160, 2, 3), "translation count")
    a, b, c = cases[:, 0].T
    require(np.all((abs(b-a) == 10) & (c-a == 2*(a-b)) & (b//100 != a//100)), "boundary")
    np.testing.assert_array_equal(cases[:, 1]-cases[:, 0], np.tile((4*(a-b))[:, None], (1, 3)))
    pos, order = arrays("position/raw.npz"), arrays("order/raw.npz")
    grid(pos["cases"])
    np.testing.assert_array_equal(pos["cases"], order["cases"])
    np.testing.assert_array_equal(pos["lengths"], data["lengths"])
    lens = order["lengths"]
    np.testing.assert_array_equal(lens, pos["lengths"][2])
    lengths = lens[cases-100]
    require(np.all(lengths[:, 0, 0] != lengths[:, 0, 1])
            and np.all(lengths[:, 1, 0] == lengths[:, 1, 1]), "English boundary lengths")
    bags, examples = defaultdict(list), {}
    slots = np.zeros((900, 4, 1024))
    for i, ids in enumerate(views[2]):
        bag = tuple(sorted(ids))
        bags[bag].append(i+100)
        slots[i, :len(ids)] = book[ids] / (1 + 10000*data["p"][ids, None])
        if i+100 in (123, 321):
            examples[str(i+100)] = dict(text=panel["texts"][2][i], ids=data["vocab"][ids].tolist())
    require(sorted(examples["123"]["ids"]) == sorted(examples["321"]["ids"]), "permutation")
    pairs = np.array(sorted(ij for row in bags.values() for ij in combinations(row, 2)))
    np.testing.assert_array_equal(pairs, order["pairs"])
    np.testing.assert_allclose(order["margins"][0], pos["margins"][2], atol=1e-12, rtol=0)
    anchor, near, far = pos["cases"][:, 3:].T - 100
    original = dict(design="Original secondary boundary check", first_cases=cases[0].tolist(),
                    plain=boundary("plain", plain, cases))
    distinct = []
    for i in range(10):
        x = slots
        if i >= 2:
            x = slots.copy()
            rng = np.random.default_rng(891899+i)
            for row, k in zip(x, lens):
                row[:k] = row[rng.permutation(k)]
        v = unit(x.sum(axis=1) if i == 0 else x.reshape(900, -1))
        gram = v @ v.T
        if i == 0:
            original["words"] = boundary("words", gram, cases)
        margins = gram[anchor, near] - gram[anchor, far]
        np.testing.assert_allclose(margins, order["margins"][i], atol=1e-12, rtol=0)
        np.testing.assert_array_equal(credit(margins), credit(order["margins"][i]))
        d2 = 2-2*gram
        np.testing.assert_allclose(d2[tuple((pairs-100).T)], order["distances"][i], atol=1e-12, rtol=0)
        distinct.append(bool((d2[np.triu_indices(900, 1)] > 1e-10).all()))
    np.testing.assert_array_equal(distinct, order["distinct"])
    np.testing.assert_allclose(plain[anchor, near]-plain[anchor, far], pos["margins"][0], atol=1e-12, rtol=0)
    numeric, matched_digits, worse_digits = score_grid(pos["cases"], pos["lengths"][0], pos["margins"][:1])
    scores, matched, worse = score_grid(order["cases"], lens, order["margins"])
    controls = scores[2:].mean(axis=0)
    cols = ["inside", "near_crosses", "far_crosses", "matched_inside", "matched_near_crosses"]
    required = [0, 1, 3, 4]
    gain = np.all(scores[1, required] > np.maximum(.5, np.maximum(scores[0, required], controls[required])))
    results = dict(design="Post hoc near/far grid and order intervention", cases=len(anchor),
                   case_counts=np.bincount(pos["cases"][:, 2]).tolist(), gaps=33,
                   strata=dict(words=matched, plain=matched_digits),
                   plain=dict(zip(cols, numeric[0].tolist())), words=dict(zip(cols, scores[0].tolist())),
                   ordered=dict(zip(cols, scores[1].tolist())), scrambled_mean=dict(zip(cols, controls.tolist())),
                   lower_on_crossing=dict(plain=int(worse_digits[0]), words=int(worse[0]), ordered=int(worse[1])),
                   magnitude_repaired=bool(gain), scramble_scores=scores[2:].tolist(), columns=cols,
                   multisets=len(bags), size_histogram=dict(sorted(Counter(map(len, bags.values())).items())),
                   identity_ceiling=len(bags)/900, pairs=len(pairs), examples=examples,
                   resolved=(order["distances"] > 1e-10).sum(axis=1).tolist(), all_distinct=distinct)
    return original, results


def reproduce():
    rotation_receipt()
    archive = sources()
    panel, data = load("inputs/panel.json"), arrays("inputs/rows.npz")
    require(panel["views"][:3] == ["plain", "leading", "words"], "view order")
    seq = np.split(data["indices"], data["lengths"].ravel().cumsum()[:-1])
    views = [seq[i:i+900] for i in range(0, len(seq), 900)]
    book = unit(data["vectors"].astype(float).reshape(-1, 2, 512)).reshape(-1, 1024)/np.sqrt(2)
    plain, rings = factors(panel, data, book, views)
    original, extended = positions(panel, data, book, views, plain)
    return dict(tier="PRELIMINARY / EXPLORATORY", sources=archive, R_A=anonymous(),
                R_B=rings, R_C=original, post_hoc_R_C_D=extended)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--write", action="store_true", help="Create new evidence and sidecar once")
    args = parser.parse_args()
    encoded = json.dumps(reproduce(), indent=2, sort_keys=True, allow_nan=False) + "\n"
    path, seal = HERE / "evidence.json", HERE / "evidence.sha256"
    checksum = sha256(encoded.encode()).hexdigest() + "  evidence.json\n"
    if args.write:
        with path.open("x") as f:
            f.write(encoded)
        with seal.open("x") as f:
            f.write(checksum)
    require(path.read_bytes() == encoded.encode() and seal.read_text() == checksum, "evidence differs")
    print("PASS", checksum.strip())
