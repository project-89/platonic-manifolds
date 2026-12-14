"""Offline check of the primary contrasts from the committed per-panel records."""
import argparse
from pathlib import Path
import json

import numpy as np

from experiments.molecular_2d_matrix.graph import verify
from .geometry import draws, holm, paired, isometry_gate
from .oracle import best_possible
from .prepare import SEED,TASKS


def check(root):
    base=root/"analysis"
    verify(base)
    summary=json.loads((base/"summary.json").read_bytes())
    oracle=json.loads((root/"oracle.json").read_bytes())["panels"]
    pvals, gate, margin = [],[],[]
    for i in range(6):
        name=TASKS[i//2]+"_"+"AB"[i%2]
        data=summary["panels"][name]
        native, proj=data["native"], data["projection"]
        with np.load(base/(name+".npz")) as z:
            observed=z["x"]@z["contrasts"]
            np.testing.assert_allclose(observed,native["delta"],rtol=0,atol=1e-12)
            null=draws(z["x"],z["contrasts"],z["strata"],SEED+1000+i)
            np.testing.assert_allclose(null,z["null"],rtol=0,atol=1e-12)
            p=(1+(null>=observed-1e-12).sum(0))/(1+len(null))
            np.testing.assert_array_equal(p,native["p"])
            if i<2:
                pvals.extend(p)
                margin.extend(observed)
            for arm in ("atlas","fixed","counts","shuffled"):
                x,y,ex,ey=[z[arm+"_"+key] for key in ("x","y","ex","ey")]
                result=paired(x,y,ex,ey)
                for k,v in result.items():
                    np.testing.assert_allclose(v,proj["arms"][arm]["32"][k],rtol=0,atol=1e-11)
                for k,v in best_possible(x,y).items():
                    np.testing.assert_allclose(v,oracle[name][arm][k],rtol=0,atol=1e-11)
                if arm=="atlas" and i<2:
                    gate.append(isometry_gate(result))
    adj=holm(pvals)
    for s,v in zip("AB",adj.reshape(2,3)):
        np.testing.assert_array_equal(v,summary["panels"]["description_"+s]["native"]["holm"])
    if (summary["gates"]["native"]!=bool(min(margin)>0 and max(adj)<=.05) or
            summary["gates"]["isometry"]!=all(gate)):
        raise ValueError("Decision mismatch")
    print("PASS six panels, all null draws, primary Holm family, 24 projected fits and ceilings")


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("root",type=Path)
    check(parser.parse_args().root)
