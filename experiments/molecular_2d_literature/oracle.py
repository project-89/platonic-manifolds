"""Optimistic geometry check. Never use the test-fitted map for retrieval."""
import json
from pathlib import Path
import sys

import numpy as np
from scipy.linalg import svd

from experiments.molecular_2d_matrix.views import unit
from experiments.molecular_2d_matrix.prepare import SOURCES,clean,digest,save
from experiments.molecular_2d_matrix.graph import verify
from . import score


def optimum(x,y,*,directions):
    """x has unit rows. y can be a projection of unit directions with length below one."""
    if len(x)!=len(y) or x.shape[1]>y.shape[1]:
        raise ValueError("Expected paired rows with at least as many target dimensions")
    u,s,vt = svd(x.T@y,full_matrices=False)
    q = u@vt
    np.testing.assert_allclose(q@q.T,np.eye(len(q)),atol=1e-11,rtol=0)
    aligned = x@q
    paired = (aligned*y).sum(1)
    best = float(s.sum()/len(x))
    np.testing.assert_allclose(paired.mean(),best,atol=1e-11,rtol=0)
    report = dict(best=best)
    if directions:
        err = float(np.sqrt(np.sum((aligned-y)**2)/len(x)))
        np.testing.assert_allclose(err*err,2*(1-best),atol=1e-11,rtol=0)
        report["min_rms"] = err
    return report,s,paired


def main(banks,old,panel,l4,tok,raw,out):
    stamp = clean()
    for root in (banks,old,panel,l4,raw):
        verify(root)
    if (digest(tok)!=SOURCES["gpt2_tokenizer.json"] or
        digest(banks/"manifest.json")!=json.loads((raw/"lock.json").read_text())["banks"] or
        digest(panel/"manifest.json")!=json.loads((banks/"lock.json").read_text())["panel"]):
        raise ValueError("Mismatched inputs")
    out.mkdir()
    save(out/"lock.json",dict(commit=stamp,tier=score.TIER,raw=digest(raw/"manifest.json"),
         note=digest(Path(__file__).with_name("ORACLE.md")),uses_all_test_answers=True))
    shared,p = score.masks(banks,l4)
    vocab,_,mat,_,groups,metrics = score.prepare(old,panel,tok,p)
    chart,ref,names,k = groups[0]
    ids = np.concatenate([metrics[name][0] for name in names])
    x = unit(chart[1][-512:].astype(float))
    with np.load(old/"physical.npz") as a,np.load(panel/"physical.npz") as b:
        full = unit(b["live"]-a["prose"].mean(0,dtype=float))
    summary,payload = {},{}
    for n,r,d in score.GRID+[(100,"","counts")]:
        key = score.tag(n,r,d)
        for label in (["common"] if d=="counts" else ["common","ladder"] if n==100 else ["ladder"]):
            support = shared[100 if label=="common" else "ladder"][vocab]
            weights = mat[:,support]
            if d=="counts":
                y = score.rows(weights.toarray())
            else:
                with np.load(banks/(key+".npz")) as z:
                    idx = np.searchsorted(z["ids"],vocab[support])
                    np.testing.assert_array_equal(z["ids"][idx],vocab[support])
                    y = score.rows(weights@score.table(z["code"][idx],1024))
            pred,target = score.project(chart,y[ref],y[ids],k)
            y_full = unit(y[ids[-512:]]-y[ref].mean(0))
            y_score = target[-512:].astype(float)
            pred = pred[0][-512:].astype(float)
            run = label+"_1024"
            with np.load(raw/("literature_"+key+".npz")) as a:
                truth = np.concatenate([a[run+"/"+p][0,:,2] for p in score.FRESH])
            np.testing.assert_allclose((pred*y_score).sum(1),truth,atol=1e-10,rtol=0)
            tag = key+"/"+run
            result = {}
            for mode,a,b in (("full",full,y_full),("projected",x,unit(y_score)),("scoring",x,y_score)):
                row,s,fitted = optimum(a,b,directions=mode!="scoring")
                prefix = tag+"/"+mode
                payload[prefix+"/singular"] = s
                payload[prefix+"/test_oracle"] = fitted
                if mode!="full":
                    predicted = ((pred if mode=="scoring" else unit(pred))*b).sum(1)
                    payload[prefix+"/reference_fit"] = predicted
                    row["fitted"] = float(predicted.mean())
                    if row["fitted"]>row["best"]+1e-6:
                        raise ValueError("Fitted agreement above maximum")
                result[mode] = row
            summary[tag] = result
            print(tag,flush=True)
    np.savez_compressed(out/"rows.npz",**payload)
    save(out/"summary.json",dict(tier=score.TIER,pre_run_bundle_sha256=digest(out/"lock.json"),
        n=512,uses_all_test_answers=True,rows=summary))
    save(out/"manifest.json",{p.name:digest(p) for p in sorted(out.iterdir())})


if __name__=="__main__":
    main(*map(Path,sys.argv[1:]))
