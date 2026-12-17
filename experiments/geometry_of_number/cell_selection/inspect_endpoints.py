"""Post hoc. Read the original unweighted graph separately from what the bonds rewarded."""
import argparse
from hashlib import sha256
import json
from pathlib import Path

import numpy as np
from ..cell_reference.cell import vertices

BASE = Path(__file__).resolve().parents[3]/"results/geometry_of_number/cell_selection"


def inspect():
    run = BASE/"run"
    with np.load(run/"inputs.npz") as data:
        order = data["order"]
        cell = data["cell"]
        swaps = data["swaps"]
    x,y = vertices()
    phi = (1+np.sqrt(5))/2
    corner = (x+phi*y)[order]/2
    gram = corner@corner.T
    other = np.triu(cell==0,1)
    out = {}
    for graph,adj in (("cell",cell),("swaps",swaps)):
        i,j = np.where(np.triu(adj,1))
        for mode in ("free","balanced","opposed"):
            for arm in ("live","shared","frozen"):
                tag = "_".join([graph,mode,arm])
                with np.load(run/(tag+".npz")) as trial:
                    q = trial["x"][-1]
                    k = trial["k"][-1]
                dot = np.einsum("bni,bni->bn",q[:,i],q[:,j])
                c = -dot if mode=="opposed" else dot
                gram_delta = q@q.transpose(0,2,1)-gram
                # No registration or target fit. All Gram entries are invariant under global O(4).
                diagnostics = dict(
                    mean_signed_alignment=c.mean(1),
                    weighted_signed_alignment=(k*c).mean(1)/k.mean(1),
                    mean_neighbor_dot=dot.mean(1),
                    fraction_bonds_below_1e_3=(k<.001).mean(1),
                    gain_on_intact_T=(q*(cell@q)).sum((1,2))/(6*(q*q).sum((1,2))),
                    max_nonedge_error=np.max(np.abs(gram_delta[:,other]),axis=1),
                    max_gram_error=np.max(np.abs(gram_delta),axis=(1,2)),
                    rms_gram_error=np.sqrt(np.mean(gram_delta**2,axis=(1,2))))
                out[tag] = {key:dict(mean=float(v.mean()),max=float(v.max()),
                                     min=float(v.min()),by_start=v.tolist()) for key,v in diagnostics.items()}
    return dict(tier="PRELIMINARY / EXPLORATORY",scope="post hoc on the saved endpoints",
                receipts_sha256=sha256((run/"receipts.sha256").read_bytes()).hexdigest(),cases=out)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--write",action="store_true")
    args=parser.parse_args()
    output = json.dumps(inspect(),indent=2,allow_nan=False,sort_keys=True)+"\n"
    path = BASE/"endpoints.json"
    if args.write:
        path.write_text(output)
    if path.read_text()!=output:
        raise ValueError("Post hoc replay mismatch")
    print("PASS graph and strength measurements")
