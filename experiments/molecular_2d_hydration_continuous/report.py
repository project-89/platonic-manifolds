"""Recompute I5O screens, per-format controls and triplet decisions from archived draws."""
import json
from pathlib import Path
import sys

import numpy as np

from experiments.molecular_2d_hydration_multi.report import describe
from .measure import (AXES, FORMATS, GROUPS, HERE, TIER, LINKS, NUMERIC, blocks,
                      check_prior, digest, save)


def link(raw,residual):
    def family(v):
        return dict(atlas=v[0],counts=v[1],gaussian=v[2:10].mean(0),permute=v[10:18].mean(0))
    scores = family(raw.mean(1))
    checks = {k:describe(scores["atlas"]-v) for k,v in scores.items() if k!="atlas"}
    units = np.vstack([scores_by_unit.mean(1) for scores_by_unit in
                       (raw[:1,::2],raw[:1,1::2])])
    return dict(raw={k:describe(v) for k,v in scores.items()},against=checks,
                formats={name:describe(v) for name,v in zip(FORMATS,raw[0])},
                adjusted=describe(residual.mean(0)),
                units={k:describe(v) for k,v in zip(("native","converted"),units)})


def axis_report(z,groups):
    numeric = {k:describe(v) for k,v in zip(NUMERIC,z["numeric"])}
    links = {k:link(v,r) for k,v,r in zip(LINKS,z["raw"],z["adjusted"])}
    full = z["unrestricted"]
    whole = dict(live_value=float(full[0]),live_band=float(full[1]),
                 **{k:float(v.mean()) for k,v in zip(("language_value","molecule_language",
                    "counts_value","molecule_counts"),full[2:].reshape(4,4))})
    c = z["choice"]
    choice = dict(anchors=c.shape[1],live=float(c[0].mean()),band=float(c[1].mean()),
                  mass=float(c[2].mean()),atlas=float(c[3:7].mean()),counts=float(c[7:].mean()),
                  formats=dict(zip(FORMATS,c[3:7].mean(1).tolist())))
    terms = z["per_cell"]
    np.testing.assert_allclose(terms.sum(1),[numeric["live"]["actual"],
          *(links[k]["raw"]["atlas"]["actual"] for k in LINKS)],atol=1e-11,rtol=0)
    largest = int(np.argmax(list(map(len,groups))))
    rest = terms.sum(1)-terms[:,largest]
    raw = numeric["live"]["passed"] and all(v["raw"]["atlas"]["passed"] for v in links.values())
    beyond = raw and numeric["both_adjusted"]["passed"] and all(
        v["adjusted"]["passed"] and all(a["passed"] for a in v["against"].values())
        and all(a["actual"]>0 for a in v["units"].values()) for v in links.values())
    return dict(numeric=numeric,links=links,unrestricted=whole,choices=choice,
        per_cell=terms.tolist(),without_largest=rest.tolist(),raw_chain=raw,beyond=beyond)


def summarize(folder):
    check_prior()
    lock = json.loads((folder/"lock.json").read_bytes())
    if lock["pre_run_bundle_sha256"]!=digest(folder/"pre.json") or any(
            digest(folder/f)!=v for f,v in lock["files"].items()):
        raise ValueError("Measurement seal")
    out = dict(tier=TIER,seal=digest(folder/"lock.json"),samples={})
    for name in GROUPS:
        with np.load(folder/(name+".npz")) as z:
            cells,orders = z["cells"],z["orders"]
        if not np.all(cells[orders]==cells):
            raise ValueError("Out-of-cell permutation")
        groups = blocks(cells)
        record = dict(total=len(cells),eligible=sum(map(len,groups)),
                     cells=[int(cells[ix[0]]) for ix in groups],sizes=list(map(len,groups)),axes={})
        for axis in AXES:
            with np.load(folder/(name+"_"+axis+".npz")) as z:
                record["axes"][axis] = axis_report(z,groups)
        out["samples"][name] = record
    out["primary"] = {key:all(d[key] for d in out["samples"]["direct"]["axes"].values())
                      for key in ("raw_chain","beyond")}
    return out


if __name__=="__main__":
    folder = Path(sys.argv[1]) if len(sys.argv)>1 else HERE/"scores"
    result = summarize(folder)
    path = folder/"report.json"
    if "--write" in sys.argv:
        save(path,result)
    elif json.loads(path.read_bytes())!=result:
        raise ValueError("Summary changed")
    print(digest(path))
