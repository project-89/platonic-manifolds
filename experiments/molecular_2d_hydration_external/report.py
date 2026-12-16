"""I5P. Recompute comparisons from the cell by reassignment arrays."""
import json
from pathlib import Path
import sys

import numpy as np

from experiments.molecular_2d_hydration_multi.report import describe
from .measure import ARMS, GEOM, SAMPLES, HERE, TIER, digest, distance, save


def aggregate(matrix):
    out = {k:v for k,v in zip(ARMS,matrix) if not k[-1].isdigit()}
    for family in ("gaussian","permute"):
        out[family] = np.mean([matrix[i] for i,k in enumerate(ARMS) if k.startswith(family)],axis=0)
    return out


def section(z):
    cells = z["cells"]
    groups = distance.blocks(cells)
    if not np.all(cells[z["orders"]]==cells):
        raise ValueError("Cross-cell shuffle")
    geom = {k:describe(x) for k,x in zip(GEOM,z["cka"])}
    np.testing.assert_allclose(z["terms"].sum(1),z["cka"][:,0],atol=1e-11,rtol=0)
    scores = aggregate(z["credit"].mean(0))
    rank = {k:describe(x) for k,x in scores.items()}
    ref = describe(z["ref_credit"].mean(0))
    np.testing.assert_allclose(ref["actual"],rank["atlas"]["actual"],atol=1e-11,rtol=0)
    paired = {k:describe(scores["atlas"]-scores[k]) for k in ("ordinal","counts","gaussian","permute")}
    kept = z["counts"][:,1]>0
    high = .5+.5*(z["gap_net"][kept]/z["counts"][kept,1:]).mean(0)
    groups_out = []
    for j,g in enumerate(groups):
        groups_out.append(dict(cell=str(z["names"][cells[g[0]]]),size=len(g),
            pairs=int(z["counts"][j,0]),large=int(z["counts"][j,1]),
            contribution=float(z["terms"][0,j]),accuracy=float(z["credit"][j,0,0]),
            ordinal=float(z["credit"][j,1,0]),without_cka=float(np.delete(z["terms"][0],j).sum()),
            without_rank=float(np.delete(z["credit"][:,0,0],j).mean())))
    geometry = geom["live"]["passed"] and min(row["without_cka"] for row in groups_out)>0
    ranking = (rank["atlas"]["passed"] and rank["atlas"]["actual"]>.5 and ref["passed"]
               and min(row["without_rank"] for row in groups_out)>.5)
    return dict(total=len(cells),eligible=sum(map(len,groups)),groups=groups_out,
        pairs=int(z["counts"][:,0].sum()),large_pairs=int(z["counts"][:,1].sum()),
        large_cells=int(kept.sum()),geometry=geom,ordering=rank,reference_swaps=ref,paired=paired,
        large={k:float(v) for k,v in aggregate(high).items()},agreement=float(z["agreement"].mean()),
        decisions=dict(geometry=geometry,ranking=ranking,joint=geometry and ranking,
                       added=geometry and ranking and all(v["passed"] for v in paired.values())))


def summarize(folder):
    lock = json.loads((folder/"lock.json").read_bytes())
    if (lock["pre_run_bundle_sha256"]!=digest(folder/"pre.json") or
            any(digest(folder/f)!=v for f,v in lock["files"].items())):
        raise ValueError("Measurement seal")
    with np.load(folder/"predictions.npz") as z:
        a,b = z["atlas_direction"],z["ordinal_direction"]
        cosine = float(a@b/(np.linalg.norm(a)*np.linalg.norm(b)))
    samples = {}
    for name in SAMPLES:
        with np.load(folder/(name+".npz")) as z:
            samples[name] = section(z)
    return dict(tier=TIER,seal=digest(folder/"lock.json"),direction_cosine=cosine,
                primary=samples["strict"]["decisions"],samples=samples)


if __name__=="__main__":
    folder = Path(sys.argv[1]) if len(sys.argv)>1 else HERE/"scores"
    result = summarize(folder)
    path = folder/"report.json"
    if "--write" in sys.argv:
        save(path,result)
    elif json.loads(path.read_bytes())!=result:
        raise ValueError("Report changed")
    print(digest(path))
