"""Post hoc. Which primary answers follow from a single clue plus positivity?"""
import json
from pathlib import Path
import sys
import numpy as np

from .panel import OUT,TIER,LEVELS,sha,inputs,require,write,schedule
from .cone import TOL


def sufficient(h,b):
    """For each target and clue, is h >= lambda b coordinatewise for some lambda >= 0?

    Rows h have both positive and negative entries and the strict clues b are
    feasible with positive weights. A negative h_i requires b_i < 0 and a
    lower bound h_i / b_i. Compare to every upper bound h_j / b_j with b_j > 0.
    """
    ok = np.ones((len(h),len(b)),bool)
    for i in range(h.shape[1]):
        ni = h[:,i,None]<0
        ok &= ~ni | (b[:,i]<0)
        for j in range(h.shape[1]):
            ok &= ~ni | (b[:,j]<=0) | (h[:,i,None]*b[:,j] >= h[:,j,None]*b[:,i])
    return ok


def summarize():
    root = OUT/"scores"
    seals = json.loads((root/"lock.json").read_bytes())
    rows = {}
    for tag,_,_,_ in schedule():
        d = inputs(tag,("clues","probes","truth"))
        a,c = d["probes"]["pairs"][d["truth"]["reverse"]].T
        codes = d["truth"]["codes"]
        path = root/(tag+".npz")
        require(sha(path)==seals["files"][path.name],"Archive mismatch")
        with np.load(path) as z:
            for w,order in enumerate(d["clues"]["order"][0]):
                sizes = d["truth"]["sizes"][w]
                sign = np.sign(sizes[c]-sizes[a])
                h = (codes[c]-codes[a])*sign[:,None]
                b = codes[order[:,1]]-codes[order[:,0]]
                ok = sufficient(h,b)
                first = np.where(ok.any(1),ok.argmax(1)+1,-1)
                fractions = {}
                for k in LEVELS:
                    scores = z[f"vertices_0_{w}_{k}"]
                    gaps = (scores[c]-scores[a])*sign[:,None]
                    forced = (gaps.min(1)>=-TOL)&(gaps.max(1)>TOL)
                    one = (first>0)&(first<=k)
                    require(np.all(~one|forced),"Inconsistent witness")
                    fractions[str(k)] = dict(single=float(one.mean()),
                          joint=float((forced&~one).mean()),open=float((~forced).mean()))
                rows[f"{tag}_{w}"] = dict(fractions=fractions,first=first.tolist())
    mean = {str(k):{v:float(np.mean([r["fractions"][str(k)][v] for r in rows.values()]))
                    for v in ("single","joint","open")} for k in LEVELS}
    return dict(tier=TIER,post_hoc=True,archive=sha(root/"lock.json"),source=sha(Path(__file__)),
                mean=mean,rows=rows)


if __name__=="__main__":
    record = summarize()
    if len(sys.argv)==2:
        write(Path(sys.argv[1]),record)
    else:
        require(json.loads((OUT/"single.json").read_bytes())==record,"Post hoc discrepancy")
    print(record["mean"])
