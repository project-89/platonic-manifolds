"""Independent CPU check of M2D-I5 raw scores. Use --seven for the partial report."""
import argparse
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
from zipfile import ZipFile

import numpy as np
from scipy.special import stdtr

FAMILY = [
    ("7", "state", "live", ("live_wrong", "live_shuffle", "fixed", "fp")),
    ("7", "residual", "live", ("live_wrong", "live_shuffle")),
    ("14", "raw_name", "zeronn", ("zeronn_wrong", "zeronn_shuffle", "fixed", "fp", "live", "gaussian")),
]


def credits(arms, scores, tol):
    # Each donor contributes 48 units, divisible by every tie and control count.
    top = scores >= scores.max(-1, keepdims=True) - tol
    units = 48 // top.sum(-1)
    v = dict(zip(arms, sum(top[..., j, j] * units[..., j] for j in range(3)), strict=True))
    for arm in ("live", "zeronn"):
        v[arm + "_wrong"] = (144 - v[arm]) // 2
        v[arm + "_shuffle"] = sum(v[f"{arm}_shuffle{i}"] for i in range(4)) // 4
    v["gaussian"] = sum(v[f"gaussian{i}"] for i in range(8)) // 8
    return v


def switches(before, after):
    def strict(scores):
        return [int(np.argmax(s)) if sum(s >= max(s) - 1e-6) == 1 else -1 for s in scores]

    out = dict(changed=0, improved=0, harmed=0, wrong_to_wrong=0, transition_ties=0,
               constant_triples=0, fully_correct_triples=0, triples_with_ties=0)
    for host, patch in zip(before, after):
        choices = strict(patch)
        out["fully_correct_triples"] += choices == [0, 1, 2]
        out["triples_with_ties"] += -1 in choices
        out["constant_triples"] += -1 not in choices and len(set(choices)) == 1
        for j, (a, b) in enumerate(zip(strict(host), choices)):
            if -1 in (a, b):
                out["transition_ties"] += 1
            elif a != b:
                out["changed"] += 1
                out["improved" if b == j else "harmed" if a == j else "wrong_to_wrong"] += 1
    return out


def check(root, seven=False):
    errors = []

    def compare(actual, expected, label):
        np.testing.assert_allclose(actual, expected, atol=1e-13, rtol=0, equal_nan=False, err_msg=label)
        errors.append(float(np.max(np.abs(np.subtract(actual, expected)))))

    folder = root / "seven" if seven else root
    report = json.loads((folder / "report.json").read_bytes())
    panel = (root / "panel/panel.json").read_bytes()
    triples = json.loads(panel)["triples"]
    with ZipFile(root / "i5.zip") as z, np.load(BytesIO(z.read("inputs.npz"))) as inputs:
        lock, ids = z.read("bundle.json"), inputs["ids"]
    np.testing.assert_equal(sha256(panel).hexdigest(), json.loads(lock)["panel"])
    np.testing.assert_equal(sha256(lock).hexdigest(), report["bundle_sha256"])
    values, choices = {}, {}
    for size in (("7",) if seven else ("7", "14")):
        with ZipFile(root / f"qwen-{size}.zip") as z:
            meta, data = json.loads(z.read("run.json")), z.read("scores.npz")
        np.testing.assert_equal(meta["scores_sha256"], sha256(data).hexdigest())
        np.testing.assert_equal(meta["bundle_sha256"], report["bundle_sha256"])
        with np.load(BytesIO(data)) as d:
            np.testing.assert_array_equal(ids, d["ids"])
            arms = d["arms"].tolist()
            raw = np.mean(d["token_logp"], axis=-1, where=ids[:, None] >= 0, dtype=float)
            host = raw[arms.index("unpatched")]
            values[size, "state"] = credits(arms[:-2], d["scores"][:-2], 1e-10)
            values[size, "residual"] = credits(arms[:-2], d["residual"], 1e-10)
            values[size, "raw_name"] = credits(arms, raw, 1e-6)
            values[size, "gain"] = credits(arms, raw - host, 1e-6)
            arm = "live" if size == "7" else "zeronn"
            choices[size, arm] = host, raw[arms.index(arm)]
    rows = {f"{s}_{e}_{a}": v for (s, e), block in values.items() for a, v in block.items()}
    tests = [(s, e, a, c) for s, e, a, controls in FAMILY if (s, e) in values for c in controls]
    m = len(tests)
    for s, e, a, c in tests:
        rows[f"delta_{s}_{e}_{a}_{c}"] = values[s, e][a] - values[s, e][c]
    with np.load(folder / "triples.npz") as saved:
        for key, v in rows.items():
            compare(v / 144, saved[key], key)

    for kind in ("stem", "atc"):
        part = report["strata"][kind]
        idx = [i for i, r in enumerate(triples) if r["kind"] == kind]
        for (size, arm), (host, patch) in choices.items():
            np.testing.assert_equal(switches(host[idx], patch[idx]), report["switches"][size][kind][arm])
        records = {(r["size"], r["endpoint"], r["arm"], r["control"]): r for r in part["contrasts"]}
        summary = [part["models"][s][e][a] for (s, e), block in values.items() for a in block]
        summary.extend(records[t] for t in tests)
        n = len(idx)
        x = np.column_stack(list(rows.values()))[idx]
        draws = np.random.default_rng(891685).integers(n, size=(10000, n))
        counts = np.array([np.bincount(d, minlength=n) for d in draws], dtype=float)
        bounds = np.percentile(counts @ x, [2.5, 97.5], axis=0)
        compare(np.vstack([x.sum(0), bounds]) / (144 * n),
                [[r[k] for r in summary] for k in ("mean", "low", "high")], kind)
        if kind == "atc":
            continue
        # Sum integer residuals before dividing to retain exact zero variance.
        labels = np.array([triples[i]["label"] for i in idx])
        delta = x[:, -m:]
        centered = n * delta - delta.sum(0)
        totals = np.array([centered[labels == k].sum(0) for k in np.unique(labels)])
        g = len(totals)
        se = np.linalg.norm(totals, axis=0) * np.sqrt(g / (g - 1)) / (144 * n**2)
        p = np.ones(m)
        nz = se > 0
        p[nz] = stdtr(g - 1, -delta[:, nz].mean(0) / (144 * se[nz]))
        order = p.argsort()
        holm = np.empty_like(p)
        # Missing tests rank last at p=1 for adjustment only.
        holm[order] = np.minimum(1, np.maximum.accumulate(p[order] * (12 - np.arange(m))))
        for k, v in (("df", g - 1), ("se", se), ("p", p), ("p_holm", holm)):
            compare(v, [records[t][k] for t in tests], k)
        passed = holm <= .05
        np.testing.assert_array_equal(passed, [records[t]["reject"] for t in tests])
        state, fixed, residual, *other = passed.reshape(-1, 2).all(1).tolist()
        decisions = dict(state_7=state, living_state_7=state and fixed, residual_7=state and residual)
        if not seven:
            name, direct, atlas = other
            decisions.update(raw_name_14=name, combined_beats_direct_baselines_14=name and direct,
                             zeronn_name_14=name and atlas)
        np.testing.assert_equal(report["decisions"], decisions)
    return dict(tier=report["tier"], triple_series=len(rows), contrasts_per_stratum=len(tests),
                max_abs_error=max(errors), decisions=report["decisions"])


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("root", type=Path)
    cli.add_argument("--seven", action="store_true")
    args = cli.parse_args()
    print(json.dumps(check(args.root, args.seven), indent=2))
