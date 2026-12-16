"""Post hoc projection of normalized pair similarities on the weighted-count direction."""
import json
from pathlib import Path
import sys

import numpy as np

from experiments.molecular_2d_matrix.prepare import SOURCES,clean,digest,save
from experiments.molecular_2d_matrix.graph import verify
from experiments.molecular_2d_subspace.geometry import normalized
from . import score


def split(x,y,c):
    # x, y and c are unit vectors of off-diagonal U-centered similarities.
    a,b = x@c,y@c
    parallel = float(a*b)
    orthogonal = float((x-c*a)@(y-c*b))
    np.testing.assert_allclose(parallel+orthogonal,x@y,atol=1e-12,rtol=0)
    return dict(chem_text=float(x@y),chem_count=float(a),text_count=float(b),
                along_counts=parallel,orthogonal=orthogonal)


def main(banks,old,panel,l4,tok,raw,out):
    stamp = clean()
    for root in (banks,old,panel,l4,raw):
        verify(root)
    if (digest(tok)!=SOURCES["gpt2_tokenizer.json"] or
        digest(banks/"manifest.json")!=json.loads((raw/"lock.json").read_text())["banks"]):
        raise ValueError("Mismatched inputs")
    shared,p = score.masks(banks,l4)
    vocab,_,mat,_,_,metrics = score.prepare(old,panel,tok,p)
    results = {}
    for n,r,d in score.GRID:
        key = score.tag(n,r,d)
        locked = json.loads((raw/("literature_"+key+".json")).read_text())
        with np.load(banks/(key+".npz")) as z:
            ids,code = z["ids"],z["code"]
        cases = [("ladder",1024)]
        if n==100:
            cases.extend(("common",dim) for dim in score.DIMS)
        for label,k in cases:
            support = shared[100 if label=="common" else "ladder"][vocab]
            idx = np.searchsorted(ids,vocab[support])
            np.testing.assert_array_equal(ids[idx],vocab[support])
            dictionary = score.table(code[idx],k)
            run = f"{label}_{k}"
            for name in score.FRESH:
                rows,x,*_ = metrics[name]
                counts = mat[rows][:,support]
                y = score.rows(counts@dictionary)
                a = (counts@counts.T).toarray()
                b = np.sqrt(np.diag(a))
                c = normalized(a/b[:,None]/b[None,:])
                report = split(x,normalized(y@y.T),c)
                info = locked[run][name]
                np.testing.assert_allclose([report["chem_text"],report["chem_count"]],
                                           [info["cka"],info["count_cka"]],atol=1e-11,rtol=0)
                results[key+"/"+run+"/"+name] = report
    save(out,dict(tier=score.TIER,post_hoc=True,commit=stamp,raw=digest(raw/"manifest.json"),rows=results))


if __name__=="__main__":
    main(*map(Path,sys.argv[1:]))
