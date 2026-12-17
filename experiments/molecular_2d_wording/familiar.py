"""Numerical check against historical L8 scores, without using L9 test molecules."""
from pathlib import Path
import sys
import numpy as np

from .score import (GRID,L8,TIER,AXES,NAMES,credit,digest,physical_chart,run,
                    save,table,tag,rows,verify)
from experiments.molecular_2d_positions.structure import layout as historical


def check(pack, output):
    verify(pack)
    verify(L8/"raw")
    refs,pairs,groups,test,_ = historical(L8/"panel")
    q = len(refs)+(2*test[:,None]+[0,1]).ravel()
    element = np.array([r["element"] for r in refs])
    with np.load(L8/"panel/physical.npz") as z:
        physical = physical_chart(z["live"][:len(refs)],z["live"][q],z["fixed"][q],AXES)
    with np.load(pack/"weights.npz") as x:
        weights = x["x"]
    observations = {}
    with np.load(L8/"raw/prose_original.npz") as original:
        for cfg in [("","counts"),*GRID]:
            key = tag(*cfg)
            y = weights
            if cfg[1]!="counts":
                with np.load(pack/(key+".npz")) as z:
                    y = weights@table(z["code"],4096)
            v = run(rows(y),physical,element,groups[test],False)["margins"][:,NAMES.index("familiar")]
            old = original[key+"/words_role"]
            assert v.shape==old.shape
            observations[key] = dict(max_abs_change=float(abs(v-old).max()),
                individual_credit_changes=int((credit(v)!=credit(old)).sum()),
                assignment_credit_changes=int((credit(v.sum(-1))!=credit(old.sum(-1))).sum()))
    save(output,dict(tier=TIER,scope="Replay L8 only. Includes fixed edges and shuffled reference controls.",
         pack=digest(pack/"manifest.json"),historical=digest(L8/"raw/manifest.json"),comparisons=observations))


if __name__=="__main__":
    check(*map(Path,sys.argv[1:]))
