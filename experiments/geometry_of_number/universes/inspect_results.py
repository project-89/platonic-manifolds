"""Post hoc division errors and chart. Never used by the locked scorer."""
import json
from pathlib import Path
import argparse
import numpy as np

from ..living.run import encode, read
from . import probe


def inspect(r, name):
    n = int(r["n"])
    ids = r["ids"]
    label = np.argsort(ids)
    table = r[name]
    gap = probe.slope(r[name+"_reset_velocity"])
    rows = []
    profiles = {}
    for a in ids[1:]:
        for b in ids[1:]:
            if a == b:
                continue
            c = table[a,b]
            q, margin = probe.pick(gap[a,b][None,:],np.array([b]))
            v = int(q[0])
            back = np.flatnonzero(table[a]==b)
            u = int(back[0]) if len(back)==1 else -1
            ab = bool(table[a,c]==b)
            ba = bool(table[b,c]==a)
            kind = ("tie" if v<0 else "correct" if v==c else
                    "division" if v==u else "other")
            k = f"{int(ab)}{int(ba)}"
            counts = profiles.setdefault(k, dict(tie=0,correct=0,division=0,other=0))
            counts[kind] += 1
            if kind!="correct":
                def orig(i):
                    return int(label[i]) if i>=0 else None
                rows.append(dict(a=orig(a),b=orig(b),target=orig(c),selected=orig(v),
                                 division=orig(u),outcome=kind,margin=float(margin[0])))
    return dict(profiles=profiles,misses=rows)


def output(folder, write):
    def get(key):
        return json.loads((folder/key/"report.json").read_text())
    chart = {}
    extra = {}
    for joint, memory in zip(get("joint"),get("memory")):
        n = joint["n"]
        r = read(folder/"memory",f"memory_{n}")
        chart[n] = {}
        extra[n] = {}
        for k in ("xor","trade","two","closed","cyclic","broken"):
            a,b,t = joint["scores"][k],memory["scores"][k],memory["tables"][k]
            detail = inspect(r,k)
            if len(detail["misses"]) != b["reset"]["questions"] - b["reset"]["correct"]:
                raise ValueError("Changed score")
            extra[n][k] = detail
            chart[n][k] = dict(joint=a["live"], simultaneous_fixed=a["frozen"],
                               memory=b["reset"], natural=b["natural"], shuffled=b["shuffle"],
                               fixed=b["frozen"], assoc=t["associativity_failures"],
                               undo=t["undo_failures"], gram=t["gram_max_abs"])
    rendered = Path(__file__).with_name("comparison.html.in").read_text().replace(
        "data=DATA", "data="+json.dumps(chart,sort_keys=True))
    post = dict(tier="PRELIMINARY / EXPLORATORY",scope="post hoc, standard labels",
                profiles="two flags: a*c=b then b*c=a for c=a*b", tables=extra)
    for name,s in (("comparison.html",rendered), ("reverse.json", encode(post))):
        path = folder/name
        if write:
            with path.open("x") as f:
                f.write(s)
        if s != path.read_text():
            raise ValueError(name)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("folder",type=Path)
    ap.add_argument("--write",action="store_true")
    a=ap.parse_args()
    output(a.folder,a.write)
