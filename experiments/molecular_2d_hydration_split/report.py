"""Recompute the paired I5N decisions, training diagnostics and molecule-level switches."""
import csv
import io
import json
from pathlib import Path
import sys

import numpy as np

from experiments.molecular_2d_hydration_balance.report import collect, credit, describe, CONTROLS
from .measure import (BASE, HERE, NAMES, DIAGNOSTICS, TASKS, TIER, digest, save,
                      previous, verify)


def paired(split,shared):
    diff = split-shared
    row = describe(diff.mean(1))
    row.update(wins=int((diff[0]>0).sum()),losses=int((diff[0]<0).sum()),
               unchanged=int((diff[0]==0).sum()))
    return row


def compare(raw,ix,sign):
    margins = []
    decisions = []
    for mode in raw:
        margins.append(collect({k:v[:,ix].mean(1) for k,v in mode.items()}))
        decisions.append(collect({k:credit(v[:,ix]) for k,v in mode.items()}))
    out = {}
    for k in decisions[0]:
        s,t = (v[k] for v in decisions)
        effect = paired(t,s)
        change = describe(margins[1][k]-margins[0][k])
        row = dict(accuracy_delta=effect,margin_delta=change)
        for index,(label,v) in enumerate((("shared",s),("split",t))):
            row[label] = dict(credit=float(v[0].sum()),accuracy=float(v[0].mean()),
                 agree=float(v[0,sign==1].sum()),reverse=float(v[0,sign==-1].sum()),
                 margin=describe(margins[index][k]),swap_accuracy=float(v[1:].mean()))
        if k=="atlas":
            row["controls"] = {c:paired(t,decisions[1][c]) for c in CONTROLS}
            row["over_joint_ordinal"] = paired(t,decisions[0]["ordinal"])
            row["transfer"] = (row["split"]["margin"]["passed"] and
               min(row["split"]["agree"],row["split"]["reverse"])>len(sign)/4+1e-10)
            row["improvement"] = (row["transfer"] and effect["passed"] and
                                    row["split"]["reverse"]>row["shared"]["reverse"])
            row["over_controls"] = (row["improvement"] and row["over_joint_ordinal"]["passed"] and
                                     all(v["passed"] for v in row["controls"].values()))
        out[k] = row
    return out


def diagnostics(aux,ix):
    out = {}
    for key in ("other_swaps","random_split"):
        m = aux[key][:,ix]
        row = {}
        for name,d in (("accuracy",credit(m)),("margin",m)):
            v = d.mean(1)
            row[name] = dict(observed=float(v[0]),control_mean=float(v[1:].mean()),
                lower_tail=float((v<=v[0]+1e-12).mean()),upper_tail=float((v>=v[0]-1e-12).mean()))
        out[key] = row
    return out


def summarize(folder):
    verify()
    lock = json.loads((folder/"lock.json").read_bytes())
    if lock["pre_run_bundle_sha256"]!=digest(folder/"pre.json") or any(
            digest(folder/k)!=v for k,v in lock["files"].items()):
        raise ValueError("I5N archive")
    with np.load(folder/"setup.npz") as z:
        n = z["swaps"].shape[1]
        tasks,signs,pairs = z["tasks"],z["signs"],z["pairs"][n:]-2*n
    raw = [{},{}]
    fits,retained = {},{}
    for name in NAMES:
        with np.load(BASE/(name+".npz")) as base, np.load(folder/(name+".npz")) as split:
            for i,z in enumerate((base,split)):
                raw[i][name] = z["margins"]
                np.testing.assert_allclose(raw[i][name][0],z["routes"].mean((0,1)),atol=1e-12,rtol=0)
            if name in DIAGNOSTICS:
                fits[name] = {}
                retained[name] = split["lengths"]
                for i,task in enumerate(TASKS):
                    a,b = split["train"][:,:,tasks[:n]==task].mean((1,2))
                    fits[name][task] = dict(shared=float(a),split=float(b),gain=float(b-a),
                        rank_shared=base["ranks"][:,0].tolist(),rank_split=split["ranks"][i,:,0].tolist())
    # One varying axis per pair makes these two specialist solutions equivalent.
    np.testing.assert_allclose(raw[1]["scalar"],raw[1]["ordinal"],atol=1e-10,rtol=0)
    with np.load(folder/"interference.npz") as z:
        aux = {k:z[k] for k in ("other_swaps","random_split")}
        masks = z["partitions"]
        if not np.all(masks.sum(1)==28):
            raise ValueError("Partition sizes")
    body = previous.panel()
    original = json.loads((BASE/"report.json").read_bytes())
    out = dict(tier=TIER,seal=digest(folder/"lock.json"),fit=fits,panels={})
    table = io.StringIO()
    writer = csv.writer(table,lineterminator="\n")
    writer.writerow(["group","task","index","row_a","row_b","key_a","key_b","mass_order",
                     "shared_margin","split_margin","shared_credit","split_credit","change"])
    start = 0
    for group,task,local in previous.panel_indices(body):
        ix = np.arange(start,start+len(local))
        start += len(local)
        np.testing.assert_array_equal(pairs[ix],local)
        if not np.all(tasks[n+ix]==task) or signs[ix].sum():
            raise ValueError("Panel index")
        comp = compare(raw,ix,signs[ix])
        for k,row in comp.items():
            if row["shared"]["credit"]!=original["panels"][group][task]["assignment"][k]["credit"]:
                raise ValueError("Shared baseline changed")
        length = {k:dict(zip(("shared","split"),v[:,:,:,ix].mean((1,2,3)).tolist()))
                  for k,v in retained.items()}
        entry = dict(n=len(ix),arms=comp,diagnostics=diagnostics(aux,ix),retained_length=length)
        out["panels"].setdefault(group,{})[task] = entry
        for j,(a,b) in zip(ix,local):
            ma,mb = [v["atlas"][0,j] for v in raw]
            ca,cb = credit(np.array([ma,mb]))
            writer.writerow([group,task,int(j),a,b,body["rows"][a]["ik14"],body["rows"][b]["ik14"],
                             "agree" if signs[j]==1 else "reverse",ma,mb,ca,cb,
                             "gain" if cb>ca else "loss" if cb<ca else "unchanged"])
    if start!=len(pairs):
        raise ValueError("Panel coverage")
    direct = out["panels"]["direct"]
    out["primary"] = {k:all(direct[t]["arms"]["atlas"][k] for t in TASKS)
                      for k in ("transfer","improvement","over_controls")}
    return out,table.getvalue()


if __name__=="__main__":
    folder = Path(sys.argv[1]) if len(sys.argv)>1 else HERE/"scores"
    result,csv_text = summarize(folder)
    report,switches = folder/"report.json",folder/"switches.csv"
    if "--write" in sys.argv:
        save(report,result)
        switches.write_text(csv_text)
    elif json.loads(report.read_bytes())!=result or switches.read_text()!=csv_text:
        raise ValueError("Summary replay")
    print(digest(report))
