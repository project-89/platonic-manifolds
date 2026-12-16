"""Post hoc. Does the same frozen direction survive a change of property words?"""
import json
from pathlib import Path
import sys

import numpy as np
from scipy.linalg import svd

from experiments.molecular_2d_hydration.report import credit
from .measure import HERE, TIER, TASKS, clean, digest, save, inputs, contrast


def diagnostics():
    body,_,words = inputs()
    folder = HERE/"scores"
    files = json.loads((folder/"lock.json").read_bytes())["files"]
    if digest(folder/"setup.npz")!=files["setup.npz"]:
        raise ValueError("Setup pin")
    with np.load(folder/"setup.npz") as z:
        cells,x = z["cells"],z["charts"][0]
    n = len(body["pairs"]["fit"])
    m = len(body["pairs"]["melting"])
    stop = n+m+len(body["pairs"]["hydration"])
    output = {}
    for key in ("atlas","qwen","ordinal","counts"):
        d = np.stack([contrast(table,cells[:stop]) for table in words[key]])
        # A direct ambient-space polar fit gives the same predictions as the training-span fit.
        scores = []
        for train in d[:3]:
            u,s,vt = svd(x[:n].T@train[:n],full_matrices=False,lapack_driver="gesvd")
            use = s>max(s[0]*1e-10,1e-12)
            pred = x[n:stop]@(u[:,use]@vt[use])
            scores.append(np.einsum("ij,kij->ki",pred,d[:,n:]))
        scores = np.stack(scores)
        file = folder/(key+".npz")
        if digest(file)!=files[file.name]:
            raise ValueError("Primary results pin")
        with np.load(file) as z:
            np.testing.assert_allclose(scores[:,3:],z["routes"][0,:,:,:stop-n],atol=1e-9,rtol=0)
        # No molecular vectors or fitted rotation enter these directional cosines.
        output[key+"_cosines"] = np.einsum("ipd,jpd->ijp",d[:3,n:],d[3:,n:])
        output[key+"_scores"] = scores
    output["split"] = np.array(m)
    return output


def summarize(path):
    with np.load(path) as z:
        split = int(z["split"])
        summary = {}
        for key in ("atlas","qwen","ordinal","counts"):
            scores = z[key+"_scores"]
            cosines = z[key+"_cosines"]
            out = {}
            for task,ix in zip(TASKS,(slice(None,split),slice(split,None))):
                v = scores[:,:,ix]
                c = cosines[:,:,ix]
                same = v[:,:3][np.eye(3,dtype=bool)]
                cross = v[:,:3][~np.eye(3,dtype=bool)]
                new = v[:,3:].reshape(9,-1)
                out[task] = dict(mean_cosine=float(c.mean()),by_route=c.mean(-1).tolist(),
                    positive_route_means=int((c.mean(-1)>1e-10).sum()),
                    credit={name:float(credit(a.mean(0)).sum()) for name,a in
                            (("same",same),("cross",cross),("new",new))})
            summary[key] = out
    return summary


if __name__=="__main__":
    if len(sys.argv)>1:
        dest = Path(sys.argv[1])
        dest.mkdir()
        save(dest/"pre.json",dict(tier=TIER,post_hoc=True,commit=clean(),primary=digest(HERE/"scores/lock.json")))
        np.savez_compressed(dest/"wording.npz",**diagnostics())
        save(dest/"report.json",dict(tier=TIER,post_hoc=True,pre_run_bundle_sha256=digest(dest/"pre.json"),
             scores=digest(dest/"wording.npz"),results=summarize(dest/"wording.npz")))
    else:
        dest = HERE/"wording"
        report = json.loads((dest/"report.json").read_bytes())
        if report["scores"]!=digest(dest/"wording.npz") or report["results"]!=summarize(dest/"wording.npz"):
            raise ValueError("Post hoc report")
    print(digest(dest/"report.json"))
