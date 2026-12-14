"""Descriptive within-sample upper bound for a single orthogonal change of frame."""
from argparse import ArgumentParser
import json
from pathlib import Path

import numpy as np
from scipy.linalg import svd
from experiments.molecular_2d_matrix.views import unit
from experiments.molecular_2d_matrix.prepare import clean, digest, save
from experiments.molecular_2d_matrix.graph import verify
from .prepare import TIER


def best_possible(x,y):
    x,y = unit(x),unit(y)
    # max tr(Qᵀ XᵀY) over orthogonal Q. With XᵀY=UΣVᵀ, every diagonal entry
    # of Uᵀ Q V is ≤1 and Q=UVᵀ attains one on the whole diagonal.
    u,s,vt = svd(x.T@y,full_matrices=False)
    q = u@vt
    np.testing.assert_allclose(q.T@q,np.eye(q.shape[1]),atol=1e-12)
    opt = s.sum()/len(x)
    err = np.sqrt(np.sum((x@q-y)**2)/len(x))
    np.testing.assert_allclose(err*err,2*(1-opt),atol=1e-12)
    return dict(best_cosine=float(opt),min_rms=float(err))


def main(root,dest):
    stamp=clean()
    verify(root)
    rows = {}
    for panel in json.loads((root/"summary.json").read_bytes())["panels"]:
        with np.load(root/(panel+".npz")) as data:
            rows[panel] = {a:best_possible(data[a+"_x"],data[a+"_y"])
                           for a in ("atlas","counts","fixed","shuffled")}
    save(dest,dict(tier=TIER,commit=stamp,analysis_sha256=digest(root/"manifest.json"),
                   width=32,uses_test_pairs=True,panels=rows))


if __name__=="__main__":
    parser=ArgumentParser()
    parser.add_argument("root",type=Path)
    parser.add_argument("dest",type=Path)
    args=parser.parse_args()
    main(args.root,args.dest)
