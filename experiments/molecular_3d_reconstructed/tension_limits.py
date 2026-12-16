"""Descriptive M3D-12 error accounting on sealed votes. No retuning or fits."""

from fractions import Fraction
import gzip
import json

import numpy as np

from .adapter import digest, require
from .native_run import TIER, check, encode
from .tension_run import OUT
from .tension_score import PRIMARY, RAW


def diagnostic():
    check(OUT)
    summary = json.loads((OUT/"summary.json").read_bytes())

    def data(key):
        return json.loads(gzip.decompress((OUT/(key+".json.gz")).read_bytes()))["data"]

    maps, inputs = data("maps"), data("forecasts")
    ids = summary["ids"]
    result = dict(tier=TIER, supplementary=True, manifest=digest(OUT/"receipts.sha256"))
    for level in ("large", "small"):
        section = summary[level]
        p = inputs["predictions"][level]["pred"]
        t = inputs["view"]["tensions"][level]
        ref = inputs["view"]["labels"][level]
        y = np.array(section["truth"])
        b = np.subtract(ref, t[:25])
        bq = y-t[25:]
        outside = [i for i, value in zip(ids, bq, strict=True) if value < b.min() or value > b.max()]
        report = dict(resistance_range=[float(b.min()), float(b.max())], outside=outside)
        for kind, key in (("raw", RAW), ("split", PRIMARY)):
            iv = section["bounds"][kind]
            unavoidable = np.square(y-np.clip(y, iv["lower"], iv["upper"]))
            error = np.square(y-p[key])
            require(np.all(error+1e-12 >= unavoidable), "Inconsistent readout bound")
            report[kind] = dict(rmse_floor=float(unavoidable.mean()**.5),
                                mse_floor_fraction=float(unavoidable.sum()/error.sum()),
                                error_share_by_scale=(error.reshape(4, 4).sum(0)/error.sum()).tolist())
        result[level] = report

    # Binary64 inputs treated as exact rationals here, with exact renormalization.
    v = inputs["view"]
    t = list(map(Fraction, v["tensions"]["large"]))
    b = [Fraction(k)-u for k, u in zip(v["labels"]["large"], t[:25], strict=True)]
    mu = sum(b)/25
    ss = sum((z-mu)**2 for z in b)
    i = ids.index("NO2-90")
    tq = t[25+i]
    require(mu <= Fraction("0.10268") and ss <= Fraction("0.1176")
            and tq <= Fraction("-0.21530"), "Ceiling premises")
    norms, errors = [], []
    for arm, fit in maps["fits"]["large"].items():
        for method, votes in fit["weights"].items():
            raw = list(map(Fraction, votes[i]))
            weights = [w/sum(raw) for w in raw]
            norms.append(sum(w*w for w in weights))
            vote = tq+sum(w*z for w, z in zip(weights, b, strict=True))
            p = inputs["predictions"]["large"]["pred"][arm+"/"+method+"/split"][i]
            errors.append(abs(vote-Fraction(p)))
    require(max(norms) <= Fraction("0.100001") and max(errors) < Fraction("1e-12"),
            "Readout normalization error")
    result["NO2-90"] = dict(mean=float(mu), centered_sum_squares=float(ss), tension=float(tq),
                            max_weight_square_sum=float(max(norms)), votes=len(norms),
                            max_absolute_rounding=float(max(errors)))
    return result


if __name__ == "__main__":
    print(encode(diagnostic()).decode(), end="")
