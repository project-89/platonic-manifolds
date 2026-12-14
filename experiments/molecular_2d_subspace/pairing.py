"""Post hoc within-panel comparison. Preserve each fitted map exactly."""
import argparse
import json
from pathlib import Path

import numpy as np
from experiments.molecular_2d_matrix.prepare import digest,save
from experiments.molecular_2d_matrix.graph import verify
from experiments.molecular_2d_matrix.views import unit
from .prepare import TIER


def compare(x,y):
    x,y = unit(x),unit(y)
    similarity = x@y.T
    correct = similarity.diagonal()
    wrong = (similarity.sum(1)-correct)/(len(x)-1)
    mean_wrong = wrong.mean()
    # Average over the full panel cross product, then remove the correct pairs.
    np.testing.assert_allclose(mean_wrong,
        (len(x)*x.mean(0)@y.mean(0)-correct.mean())/(len(x)-1),atol=1e-13)
    return dict(correct=float(correct.mean()),mismatch=float(mean_wrong),
                excess=float((correct-wrong).mean()))


def main(root,out):
    verify(root)
    rows = {}
    for name,panel in json.loads((root/"summary.json").read_bytes())["panels"].items():
        with np.load(root/(name+".npz")) as z:
            rows[name]={}
            for arm in ("atlas","counts","fixed","shuffled"):
                result=compare(z[arm+"_x"],z[arm+"_y"])
                np.testing.assert_allclose(result["correct"],panel["projection"]["arms"][arm]["32"]["cosine"],
                                           atol=1e-13,rtol=0.)
                rows[name][arm]=result
    save(out,dict(tier=TIER,post_hoc=True,analysis_sha256=digest(root/"manifest.json"),
                  width=32,panels=rows))


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("root",type=Path)
    parser.add_argument("out",type=Path)
    args=parser.parse_args()
    main(args.root,args.out)
