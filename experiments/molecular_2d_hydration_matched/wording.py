"""Post hoc. Cross every original and new wording, holding either side fixed."""
import argparse
import json
from pathlib import Path

import numpy as np
from scipy.linalg import svd

from .measure import HERE, N, SCALES, TIER, clean, digest, inputs, old, save, weights, strata
from .report import credit


def cross(x,y,bands):
    # Single full-space fit per verbal scale, no fitting to the alternate scale.
    targets = np.stack([old.contrast(text,bands) for text in y])
    predictions = []
    for train in targets:
        u,s,vh = svd(x[:N].T@train[:N],full_matrices=False,lapack_driver="gesvd")
        if (s>1e-10*s[0]).sum()!=4:
            raise ValueError("Expected four directions")
        predictions.append((x[N:]@u[:,:4])@vh[:4])
    return np.einsum("ipd,jpd->ijp",np.stack(predictions),targets[:,N:])


def measure(dest):
    stamp = clean()
    groups,x,langs,bands = inputs()
    n = len(groups["henry"])//2
    z = old.chart(x["live"],32,n=2*N)
    pairs = old.normalized(z[::2]-z[1::2])[:N+n]
    dest.mkdir()
    save(dest/"pre.json",dict(tier=TIER,post_hoc=True,commit=stamp,
         original_report=digest(HERE/"scores/report.json")))
    results = dict(weights=weights(strata(groups["henry"])))
    for name in old.MAIN:
        y = np.stack([v for code in SCALES for v in np.split(langs[code][name],2)])
        score = cross(pairs,y,bands[:N+n])
        for i,code in enumerate(SCALES):
            ix = slice(i*2,i*2+2)
            with np.load(HERE/"scores"/(code+"_"+name+".npz")) as raw:
                expected = raw["scores"][:,0,:n].reshape(2,2,n)
            np.testing.assert_allclose(score[ix,ix],expected,rtol=0,atol=1e-11)
        results[name] = score
    np.savez_compressed(dest/"scores.npz",**results)


def report(dest):
    body = dict(tier=TIER,post_hoc=True,order="ABCD",pre_run_bundle_sha256=digest(dest/"pre.json"),
                raw=digest(dest/"scores.npz"))
    with np.load(dest/"scores.npz") as z:
        for k in old.MAIN:
            body[k] = dict(accuracy=(credit(z[k])@z["weights"]).tolist(),
                           correct=credit(z[k]).sum(-1).tolist(),
                           mean_margin=(z[k]@z["weights"]).tolist())
    return body


if __name__=="__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("--run",type=Path)
    path = cli.parse_args().run
    if path is not None:
        measure(path)
        save(path/"report.json",report(path))
    else:
        path = HERE/"wording"
    result = report(path)
    if path.joinpath("report.json").read_text()!=json.dumps(result,sort_keys=True,allow_nan=False,indent=1)+"\n":
        raise ValueError("Recomputation changed")
    for key in old.MAIN:
        print(key,np.array(result[key]["correct"]),np.round(result[key]["mean_margin"],4))
