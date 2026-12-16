"""Descriptive mechanism checks and figure from immutable trials."""
import argparse
import json
from pathlib import Path

import numpy as np

from ..living.free import _classify
from ..living.run import encode, read
from ..living.worlds import incidence


def outcomes(r):
    key = r["key"]
    states = {}
    for a in ("live", "target", "other", "matched"):
        v = _classify(r[a+"_x"][-1],key)
        full = (v>0) & (np.gcd(v,len(key))==1)
        states[a] = np.select([v<0,v==0,full],[0,1,3],default=2)
    matrix = np.zeros((4,4),dtype=int)
    mask = r["risk"]
    np.add.at(matrix, (states["live"][mask],states["target"][mask]),1)
    return matrix


def mechanism(r):
    rows, u = r["rows"], r["pulses"]
    B = incidence(len(rows)*2+1,rows)
    cue = np.sign(u[0,:,0]*u[1,:,0])
    # Measured after the split kick but before autonomous evolution resumes.
    agreement = np.cos(r["live_event_x"][1,0] @ B.T)
    align = cue*(agreement[:,1]-agreement[:,0])
    def strength(k):
        v = cue*(k[:,1]-k[:,0])
        return dict(weaker_above_1e_9=int((v>1e-9).sum()), min_gap=float(v.min()),
                    median_gap=float(np.median(v)), max_gap=float(v.max()))
    return dict(streams=len(cue), lower_agreement=int((align>0).sum()), min_agreement_gap=float(align.min()),
                before_split=strength(r["live_event_k"][1,0]),
                before_reversal=strength(r["live_event_k"][1,1]),
                at_end=strength(r["live_wash_k"][0]),
                at_primary=strength(r["live_wash_k"][2]))


def output(path,write):
    raw = path/"run"
    g = json.loads((raw/"weak.json").read_text())
    h = json.loads((raw/"memory.json").read_text())
    transition = sum(outcomes(read(raw,f"weak_{n}")) for n in (3,5,6))
    extra = dict(tier="PRELIMINARY / EXPLORATORY", scope="post hoc, descriptive",
                 weak_order=["unresolved","collapsed","short","full"],
                 risk_48_live_rows_target_columns=transition.tolist(),
                 memory={str(n):mechanism(read(raw,f"memory_{n}")) for n in (4,8)})
    chart = dict(weak=g["pooled"]["horizons"],
                 memory={str(c["legs"]):[
                     dict(t=w["wait"], pairs=c["pairs"], **{a:vals[1] for a,vals in w["read"].items()
                          if a in ("reset","natural")}) for w in c["washes"]] for c in h["cases"]})
    template = Path(__file__).with_name("comparison.html.in").read_text()
    for name, data in (("diagnostic.json",encode(extra)),
                       ("comparison.html",template.replace("data=DATA", "data="+json.dumps(chart,sort_keys=True)))):
        file = path/name
        if write:
            with file.open("x") as out:
                out.write(data)
        if file.read_text() != data:
            raise ValueError("Changed "+name)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("folder",type=Path)
    ap.add_argument("--write",action="store_true")
    args = ap.parse_args()
    output(args.folder,args.write)
