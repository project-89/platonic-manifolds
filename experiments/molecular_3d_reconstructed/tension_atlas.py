"""M3D-12. Build both readouts and their limits before seeing fresh bend labels."""

from hashlib import sha256
import gzip
import json

import numpy as np

from .adapter import RESULTS, require
from .native_run import encode
from .readout import EFFECTIVE, concentration
from .response_atlas import METHODS, derangement, solve
from .response_force import LARGE, SMALL, cases, frame
from .response_observations import audit_log, check_force, stress, visible, withheld
from .tension_paths import axial_value
from .tension_score import GROUPS, bounds, forecast, metrics, score

N = 25
SEED, SHUFFLE = 20261223, 20261233
SCALES = (.90, .96, 1., 1.08)
IONS = {
    "N3": ((7, 7, 7), -1, 2.23, 2.23),
    "OCN": ((8, 6, 7), -1, 2.32, 2.22),
    "NO2": ((8, 7, 8), 1, 2.18, 2.18),
    "HCO": ((1, 6, 8), 1, 2.07, 2.10),
}
ARMS = ("response", "original", "static", "base")
LEVELS = ("large", "small")


def fresh_cases():
    return [frame(g, IONS[g], s) for g in GROUPS for s in SCALES]


def seals(ref, queries):
    def row(c):
        z, x = c["Z"], np.array(c["xyz"])
        a = sha256(encode(sorted(z))).hexdigest()
        distances = sorted([*sorted([z[i], z[j]]), float(np.linalg.norm(x[i]-x[j]))]
                           for i in range(3) for j in range(i))
        return a, sha256(encode(distances)).hexdigest()

    a, b = [list(map(row, rows)) for rows in (ref, queries)]
    require(len(a) == N and len(b) == 16 and len(set(a+b)) == 41 and
            {x[0] for x in a}.isdisjoint(x[0] for x in b) and
            len({x[0] for x in b}) == 4 and len({x["id"] for x in ref+queries}) == 41,
            "Reference and query split drift")
    return dict(reference=a, test=b)


def prior():
    def get(folder, file):
        return json.loads(gzip.decompress((RESULTS/folder/(file+".json.gz")).read_bytes()))

    axial, side, larger = (get("response01", k)["data"] for k in ("axial", "side", "larger"))
    known = get("response01_sign", "raw")["rows"]
    known.update({r["case"]["id"]: r for r in larger})
    require([r["case"] for r in axial] == [r["case"] for r in side] == cases()
            and len(known) == 15, "Reference case mismatch")
    return axial, side, known


def ordered_refs(old, extra):
    expect = cases()
    new = {r["case"]["id"]: r for r in extra}
    require(len(new) == 10 and new.keys().isdisjoint(old), "Duplicated reference")
    all_rows = {**old, **new}
    return [all_rows[c["id"]] for c in expect]


def describe(data, ref, centers, along):
    """Test inputs contain straight observations only. Labels here are reference-only."""
    all_cases = cases()+fresh_cases()
    require([r["case"] for r in data] == all_cases and [r["case"] for r in along] == all_cases[:N]
            and all(r["basis"] == SMALL for r in data), "Changed small basis rows")
    audit = audit_log()
    obs = [visible(row, audit) for row in data]
    labels, tensions = {}, {}
    require([r["center"] for r in data[:N]] == [r["center"] for r in ref["small"]],
            "Reference center changed")
    for level, basis in zip(LEVELS, (LARGE, SMALL)):
        refs = ref[level]
        full = refs + centers[level]
        require([r["case"] for r in full] == all_cases and all(r["basis"] == basis for r in full)
                and len(refs) == N and all("side" not in r for r in centers[level]),
                "Changed reference or target contamination")
        for row in full:
            check_force(row["center"], audit)
        labels[level] = [withheld(row, audit)[0] for row in refs]
        tensions[level] = [stress(row["center"]) for row in full]
    longitudinal = [axial_value(row, c["center"]) for row, c in zip(along[:N], data[:N], strict=True)]
    return dict(obs=obs, labels=labels, tensions=tensions, longitudinal=longitudinal)


def arm_data(rows, t, arm):
    values = []
    for r, v in zip(rows, t, strict=True):
        extra = {"base": [0.]*3, "static": r["static"],
                 "response": r["stretch"], "original": r["stretch"]}[arm]
        values.append(r["base"] + extra + ([] if arm == "original" else [v]))
    x = np.array(values)
    require(x.shape == (41, 18 if arm == "original" else 19) and np.isfinite(x).all(), "Feature drift")
    return np.repeat(x[:, None, :], 2, axis=1)


def fit(view, reverse=False):
    perm = derangement(N, SHUFFLE)
    result = {level: {} for level in LEVELS}
    jobs = [(level, arm) for level in LEVELS for arm in ARMS]
    for level, arm in (reversed(jobs) if reverse else jobs):
        x = arm_data(view["obs"], view["tensions"][level], arm)
        result[level][arm] = solve(x[:N], x[N:], SEED, perm)
    require(result["large"]["original"] == result["small"]["original"], "Unchanged map drift")
    return dict(perm=perm.tolist(), fits=result)


def blind(view, atlas):
    report = {}
    for level in LEVELS:
        fits = atlas["fits"][level]
        w = {a+"/"+m: np.asarray(fits[a]["weights"][m]) for a in ARMS for m in METHODS}
        k, t = view["labels"][level], view["tensions"][level]
        pred = forecast(w, k, t[:N], t[N:])
        # The numeric endpoints depend only on references and known local tension.
        limits = bounds(k, t[:N], t[N:], np.zeros(16), EFFECTIVE)
        intervals = {a: {b: limits[a][b] for b in ("lower", "upper")} for a in limits}
        for key, wt in w.items():
            require(np.min(concentration(wt)) >= EFFECTIVE-1e-8, "Concentration changed")
            for a, iv in intervals.items():
                p = np.array(pred[key+"/"+a])
                require(np.all(p >= iv["lower"]) and np.all(p <= iv["upper"]), "Vote outside bound")
        caps = sum(sum(r["caps"].values()) for r in fits.values())
        report[level] = dict(pred=pred, intervals=intervals, caps=caps)
    # No axial stiffness inputs are available to this separate set of votes.
    ref = np.asarray(view["longitudinal"])
    along = {m: (np.array(atlas["fits"]["small"]["static"]["weights"][m]) @ ref).tolist()
             for m in METHODS}
    report["along"] = dict(**along, zero=[0.]*16, mean=[float(ref.mean())]*16)
    return report


def assess(view, forecast_rows, tests):
    groups = [c["group"] for c in fresh_cases()]
    result = {}
    for key, level in (("large", "large"), ("fixed_length", "large"), ("small", "small")):
        row = forecast_rows[level]
        k, t = view["labels"][level], view["tensions"][level]
        y = tests[key]
        limits = bounds(k, t[:N], t[N:], y, EFFECTIVE)
        require(all(r[k2] == limits[a][k2] for a, r in row["intervals"].items() for k2 in r),
                "Forecast interval changed after revelation")
        result[key] = dict(**score(row["pred"], y, groups, row["caps"]), truth=y, bounds=limits)
    result["along"] = dict(truth=tests["along"], scores={
        m: metrics(np.array(p), np.array(tests["along"])) for m, p in forecast_rows["along"].items()})
    return result
