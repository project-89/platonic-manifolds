"""Post hoc accounting for where the exchange lemma applies and what happens after masking."""
import json
from pathlib import Path
import sys
import numpy as np

from .panel import OUT,TIER,sha,inputs,require,write,schedule


def tally(facts,n,lo,hi):
    count = np.bincount(facts[:,:2].ravel(),minlength=n)
    delta = count[lo]-count[hi]
    return {name:int(test.sum()) for name,test in [
        ("correct",delta>0),("tie",delta==0),("wrong",delta<0)]}


def summarize():
    rows = {}
    for tag,_,_,_ in schedule():
        parts = inputs(tag,("products","clues","probes","truth"))
        x,y,q,t = [parts[k] for k in ("products","clues","probes","truth")]
        observed = x["facts"]
        complete = np.vstack([observed,np.c_[q["operands"],t["products"]]])
        pairs = q["pairs"][t["reverse"]]
        # The reversal filter already requires equality of sorted exponent multisets.
        same = (t["codes"][pairs[:,0]]!=t["codes"][pairs[:,1]]).sum(1)==2
        for w,sizes in enumerate(t["sizes"]):
            kept = observed[y["keep"][w]]
            cap = int(sizes[kept[:,2]].max())
            row = dict(cap=cap)
            for group,subset in (("swap",same),("other",~same)):
                a,b = pairs[subset].T
                lo = np.where(sizes[a]<sizes[b],a,b)
                hi = np.where(sizes[a]<sizes[b],b,a)
                for k,facts in (("complete",complete),("masked",observed),("actual",kept)):
                    data = facts[sizes[facts[:,2]]<=cap]
                    row[f"{group}_{k}"] = tally(data,len(sizes),lo,hi)
            require(row["swap_complete"]["wrong"]==0,"Single-swap counterexample")
            rows[f"{tag}_{w}"] = row
    total = {k:{v:sum(r[k][v] for r in rows.values()) for v in t}
             for k,t in row.items() if k!="cap"}
    return dict(tier=TIER,post_hoc=True,panels=sha(OUT/"panels/lock.json"),source=sha(Path(__file__)),
                instances=total,rows=rows)


if __name__=="__main__":
    result = summarize()
    if len(sys.argv)==2:
        write(Path(sys.argv[1]),result)
    else:
        require(json.loads((OUT/"bridge.json").read_bytes())==result,"Bridge mismatch")
    print(result["instances"])
