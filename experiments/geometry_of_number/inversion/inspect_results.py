"""Post hoc inspection only. Keep all original reports and locks untouched."""
import argparse
import json
from pathlib import Path

import numpy as np

from ..capacity import study as capacity
from ..dimensions.study import PROBE
from ..living.run import read, encode
from ..living.study import require
from .run import report


def trace_errors(raw):
    t,w = raw["table"], raw["seq"]
    n, (h,length) = len(t), w.shape
    records = []
    for index,bank in enumerate(capacity.slope(raw["live_velocity"])):
        k = index+1
        single = bank[h:-1].reshape(h,length,n,n)[:,:k]
        summed = bank[-1] + (single-bank[-1]).sum(axis=1)
        for row,seq in enumerate(w[:,:k]):
            for b in range(n):
                if b in seq or b == raw["ids"][0]:
                    continue
                best,group,_ = capacity.read(bank[row,b],b,k)
                other,additive,_ = capacity.read(summed[row,b],b,k)
                wanted = t[seq,b]
                extra = sorted(set(group.tolist())-set(wanted.tolist()))
                missing = [slot+1 for slot,j in enumerate(wanted) if j not in group]
                records.append(dict(load=k,history=capacity.NAMES[row],cue=b,
                                    first_write=int(seq[0]), first_choice=best, extra=extra,
                                    omitted_slots=missing, additive_set=set(group)==set(additive),
                                    additive_first=best==other))
    errors = [r for r in records if r["extra"]]
    return dict(tier="PRELIMINARY / EXPLORATORY",scope="post hoc", queries=len(records),
                set_errors=len(errors), extra_is_first_write=sum(
                    r["extra"]==[r["first_write"]] for r in errors),
                omitted_by_position=[sum(slot in r["omitted_slots"] for r in errors)
                                     for slot in range(1,length+1)],
                same_additive_set=sum(r["additive_set"] for r in records),
                same_additive_first=sum(r["additive_first"] for r in records), rows=records)


def display(root):
    def load(name):
        text = report(root/name,name)
        require(text==(root/name/"report.json").read_text(),name)
        return json.loads(text)
    inversions, capacity_report, mirrors = map(load,("inversion","capacity","dimensions"))
    errors = trace_errors(read(root/"capacity","capacity"))
    points = read(root/"dimensions","dimensions")
    # First positive / negative pair for every gap. Scores count all permutations.
    data = {"gaps":{}, "loads":[], "inversion":{}}
    for idx,gap in enumerate(points["gaps"]):
        arms = {}
        for name,arm in mirrors["gaps"][str(gap)]["metrics"].items():
            obs = points[name+"_v"][idx,:2,points["sites"][0,2]] / np.sin(PROBE)**2
            arms[name] = dict(values=obs.tolist(),correct=arm["correct"],ties=arm["ties"])
        data["gaps"][str(gap)] = arms
    for size,row in capacity_report["loads"].items():
        stats = row["live"]
        data["loads"].append([int(size),stats["correct"],stats["ordered"],stats["questions"]])
    for name,panel in inversions["panels"].items():
        f = panel["forecast"]
        results = {"forecast":[f["both"]+f["forward"], f["inverse"], f["tie"]]}
        for key in ("reset","edited","natural"):
            a = panel["observed"][key]
            results[key] = [a["products"],a["selected_inverse_only"],a["ties"]]
        data["inversion"][name] = results
    html = Path(__file__).with_name("comparison.html.in").read_text()
    return {"memory_errors.json":encode(errors),
            "comparison.html":html.replace("DATA",json.dumps(data,sort_keys=True,allow_nan=False))}


if __name__=="__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("folder",type=Path)
    cli.add_argument("--write",action="store_true")
    args = cli.parse_args()
    for name,text in display(args.folder).items():
        path = args.folder/name
        if args.write:
            path.write_text(text)
        require(path.read_text()==text,name)
        print("PASS",name)
