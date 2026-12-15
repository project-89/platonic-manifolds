"""Recompute the paired contrasts from saved scores and source coverage."""
import argparse
import csv
from io import BytesIO, StringIO
import json
from pathlib import Path

import numpy as np

from experiments.molecular_2d_anchors.bundle import ROOT, TIER
from experiments.molecular_2d_anchors.measure import HISTORY, MANIFEST, checked, panel
from experiments.molecular_2d_anchors.projection import PATHS, SIZES, select
from experiments.molecular_2d_anchors.report import cluster_weights, credited, interval, rows
from .run import ANCHORS, PRIOR, pins

METRICS = ("energy", "nearest", "tanimoto", "state", "atlas")


def coverage(arrays):
    return {key:arrays[key].reshape(-1,301,3).mean(-1) for key in METRICS[:3]}


def selected(arrays):
    out = coverage(arrays)
    for key,value in arrays.items():
        if value.shape[-3:] == (301,3,3):
            out[key] = credited(value).reshape(-1,301).mean(0,keepdims=True)
    for k in ("state","atlas"):
        out[k+"_retained"] = (arrays[k+"_length"]**2).reshape(1,301,3).mean(-1)
    return out


def random_arms():
    # I5A stores per-path predictions. Recompute credit without importing its rounded tables.
    prior = pins(PRIOR,ANCHORS)
    for kind in ("state","atlas"):
        checked(PRIOR/kind/"lock.json",prior[kind+"/lock.json"])
    res = {n:{} for n in SIZES}
    for kind in ("state","atlas"):
        for n,cols,_ in rows(PRIOR,kind):
            for k,v in cols.items():
                if k in ("refit_shuffle","ties","refit_ties"):
                    continue
                key = kind if k == "live" else k if k.startswith(("residual","gaussian")) else kind+"_"+k
                res[n][key] = v
    return res


def unpack(root):
    lock = json.loads((root/"lock.json").read_text())
    if lock["i5"] != MANIFEST or lock["i5a"] != ANCHORS:
        raise ValueError("Input manifests")
    def read(file):
        return checked(root/file, lock["files"][file])
    def load(key):
        with np.load(BytesIO(read(key+".npz"))) as z:
            vals = dict(z)
        if not all(np.isfinite(v).all() for v in vals.values()):
            raise ValueError(key)
        return vals

    plan = json.loads(read("selection.json"))
    controls = random_arms()
    for n, c in controls.items():
        a = load(f"random_{n}")
        np.testing.assert_array_equal(a["index"],[select(j,n)[0] for j in range(len(c["state"]))])
        c.update(coverage(a))
        c["pool"] = a["pool"]
    policies, subsets = {}, []
    for name,ids in plan["indices"].items():
        a = load(name)
        np.testing.assert_array_equal(a["index"],ids)
        if "swap" in a:
            for alt in a["swap"]:
                np.testing.assert_array_equal(np.sort(alt), np.sort(ids))
                if np.any(alt == ids):
                    raise ValueError("Unshuffled pair")
        cols = selected(a)
        if name.startswith("subset"):
            j = int(name[6:8])
            if j != len(subsets) or not set(ids) <= set(select(j,576)[0]):
                raise ValueError(name)
            subsets.append(cols)
        else:
            policies[name] = dict(**cols,pool=a["pool"].reshape(1))
    if len(subsets) != PATHS:
        raise ValueError("Missing subset")
    stability = {k:np.concatenate([r[k] for r in subsets]) for k in METRICS}
    for key in (*METRICS,"state_fixed","atlas_fixed","state_fp","atlas_fp","gaussian","residual"):
        np.testing.assert_allclose(policies["full_768"][key],controls[768][key],atol=1e-12,rtol=0)
    return lock, plan, controls, policies, stability


def summarize(root):
    lock, plan, controls, policies, stability = unpack(root)
    triples = panel()["triples"]
    opt = plan["optimization"]["exchange_96"]
    result = dict(tier=TIER, commit=lock["commit"], swaps=len(opt["swaps"]),
                  best_remaining=opt["best_remaining"], groups={})
    for group in ("stem","atc"):
        ids = np.flatnonzero([t["kind"]==group for t in triples])
        labels = [triples[i]["label"] for i in ids]
        weights = cluster_weights(labels)
        g = dict(triples=len(ids),clusters=len(set(labels)),random={},selected={},stability={})
        result["groups"][group] = g

        def summarize_arm(cols):
            return {k:float(v.mean() if k=="pool" else v[:,ids].mean()) for k,v in cols.items()}

        def paired(a,b):
            return interval(weights, (a.mean(0)-b.mean(0))[ids])

        def spread(v):
            means = v[:,ids].mean(1)
            return dict(paths=means.tolist(),low=float(means.min()),high=float(means.max()),
                        sd=float(means.std(ddof=1)) if len(means)>1 else None)

        for n,c in controls.items():
            g["random"][str(n)] = dict(means=summarize_arm(c),spread={k:spread(c[k]) for k in METRICS})
        for name, cols in policies.items():
            n = int(name.split("_")[1])
            diffs = {k:paired(cols[k],controls[n][k]) for k in METRICS}
            checks = {}
            for k in ("state","atlas"):
                for arm in (k+"_shuffle",k+"_fp",k+"_fixed",
                            "gaussian" if k=="atlas" else "residual"):
                    if arm in cols:
                        checks[arm] = paired(cols[k],cols[arm])
            g["selected"][name] = dict(means=summarize_arm(cols),vs_random=diffs,contrasts=checks)
        for k,v in stability.items():
            delta = v - controls[96][k]
            dist = spread(delta)
            paths = np.asarray(dist["paths"])
            g["stability"][k] = dict(selected=spread(v),delta=dist,vs_random=paired(v,controls[96][k]),
                                     wins=int(sum(paths>1e-12)),ties=int(sum(abs(paths)<=1e-12)))
    return result


def roster(root):
    """Resolve frozen indices to ChEMBL labels after measurement for reuse."""
    path = ROOT/"experiments/r3d_v1_molecular_resonance/cache/r3d_v1_1_cohort_dataset.json"
    records = json.loads(checked(path,HISTORY))["items"]
    train = panel()["train"]
    chosen = json.loads((root/"selection.json").read_text())["indices"]["exchange_96"]
    buf = StringIO()
    writer = csv.writer(buf,lineterminator="\n")
    writer.writerow(["i5_reference_index","cohort_index","chembl_id","name","connectivity_key"])
    for i in chosen:
        j = train[i]
        record = records[j]
        writer.writerow([i,j,record["chembl_id"],record["subject"],record["ik14"]])
    return buf.getvalue()


def curves(report):
    buf = StringIO()
    keys = ["pool",*METRICS,"state_shuffle","atlas_shuffle","state_refit","atlas_refit","state_fixed",
            "state_fp","atlas_fixed","atlas_fp","residual","residual_shuffle","gaussian",
            "state_retained","atlas_retained"]
    writer = csv.writer(buf,lineterminator="\n")
    writer.writerow(["tier","group","pairs","policy",*keys])
    for group,g in report["groups"].items():
        for n in SIZES:
            group_rows = {"random":g["random"][str(n)]}
            group_rows.update({key.split("_")[0]:v for key,v in g["selected"].items()
                               if key.endswith("_"+str(n))})
            for policy,row in group_rows.items():
                writer.writerow([TIER,group,n,policy,*[row["means"].get(k,"") for k in keys]])
    return buf.getvalue()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("root",type=Path)
    parser.add_argument("--write",action="store_true")
    args = parser.parse_args()
    report = summarize(args.root)
    for name, body in (("report.json",json.dumps(report,indent=1,allow_nan=False)+"\n"),
                       ("curves.csv",curves(report)), ("anchors_96.csv",roster(args.root))):
        path = args.root/name
        if args.write:
            with path.open("x") as f:
                f.write(body)
        elif path.read_text() != body:
            raise SystemExit(f"Mismatch in {name}")
    print("Saved" if args.write else "Reproduced", "I5B raw-score summaries")
