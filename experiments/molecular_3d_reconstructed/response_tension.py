"""Exploratory M3D-11 accounting. Transfer the bend residual with exactly the frozen votes."""

import gzip
import json

import numpy as np

from .adapter import digest, require
from .native_run import check, encode, TIER
from .response_run import FOLDER
from .response_observations import audit_log, stress, withheld
from .response_score import score, PRIMARY


def parts(row):
    step = row["side"][-1]
    u, h = np.array(step["u"]), step["h"]
    a, b = step["points"]
    terms = {name: float(np.sum(u*np.subtract(a[name], b[name]))/(2*h))
             for name in ("nuclear", "electronic")}
    k = withheld(row, audit_log())[0]
    require(abs(k-sum(terms.values())) < 1e-10, "Total force split failed")
    t = stress(row["center"])
    return dict(**terms, k=k, tension=t, residual=k-t)


def transfer(folds, rows):
    labels = {r["case"]["id"]: dict(group=r["case"]["group"], **parts(r)) for r in rows}
    # Stress is zero on the residual scale. Thus both residual baselines
    # 'stress' and 'zero' recover the same T when restored to absolute units.
    residual = {i: dict(k=x["residual"], stress=0., group=x["group"]) for i, x in labels.items()}
    fit = score(folds, residual)
    groups = {}
    for name, group in fit["groups"].items():
        test = group["ids"]
        pred = {m: [v+labels[i]["tension"] for i, v in zip(test, values, strict=True)]
                for m, values in group["predictions"].items() if m != "zero"}
        for m, values in pred.items():
            losses = [(x-labels[i]["k"])**2 for i, x in zip(test, values, strict=True)]
            require(abs(np.mean(losses)-group["scores"][m]["mse"]) < 1e-12, "Residual loss mismatch")
        groups[name] = dict(ids=test, restored=pred,
                            rmse={m: group["scores"][m]["rmse"] for m in pred})
        for i, p in zip(test, pred[PRIMARY], strict=True):
            labels[i]["restored_live"] = p
    return dict(rows=labels, groups=groups,
                rmse={m: v["rmse"] for m, v in fit["overall"].items() if m != "zero"})


def diagnostic():
    check(FOLDER)

    def read(key):
        return json.loads(gzip.decompress((FOLDER/(key+".json.gz")).read_bytes()))["data"]

    data = transfer(read("maps")["folds"], read("side"))
    summary = json.loads((FOLDER/"summary.json").read_bytes())["force"]
    for group in summary["groups"].values():
        for i, label, pred in zip(group["ids"], group["target"], group["predictions"][PRIMARY], strict=True):
            require(label == data["rows"][i]["k"], "Different target")
            data["rows"][i]["original_live"] = pred
    for key in ("original_live", "restored_live"):
        y, p = np.array([(x["k"], x[key]) for x in data["rows"].values()]).T
        data[key] = dict(negative=int(sum(y < 0)), detected=int(sum((y < 0) & (p < 0))),
                         false_negative_stiffness=int(sum((y > 0) & (p < 0))))
    return dict(tier=TIER, supplementary=True, manifest=digest(FOLDER/"receipts.sha256"), **data)


if __name__ == "__main__":
    print(encode(diagnostic()).decode(), end="")
